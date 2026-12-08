# -*- coding: utf-8 -*-
"""HTDemucs (demucs 4.1.0, mã MIT; TRỌNG SỐ GIẤY PHÉP KHÔNG RÕ: MUSDB có dữ liệu chỉ dùng nghiên cứu, README repo gốc mục License).
Huấn duyệt 07/12 (NHAT_KY_P1 2.142): CHỈ NGHIÊN CỨU, làm phép đo độc lập hàng 14; không phân phối lại, không đưa vào sản phẩm.
Chạy bằng D:\\venv_gpu (-I), tắt TF32. Nạp bằng weights_only=True + safe_globals đúng 4 lớp cần (không dùng weights_only=False).
  thu <wav>...   : tách 4 nguồn, in tỉ lệ năng lượng vocals / phần còn lại, sai số dựng lại, thời gian CPU (4 luồng) và GPU.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio

TEP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".tmp_research", "models", "htdemucs", "955717e8-8726e21a.th")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def nap(dev: str):
    from fractions import Fraction
    from demucs.htdemucs import HTDemucs
    from demucs.states import load_model
    with torch.serialization.safe_globals([HTDemucs, Fraction, np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        goi = torch.load(os.path.normpath(TEP), "cpu", weights_only=True)
    return load_model(goi).eval().to(dev)


def tach(m, y16: np.ndarray, dev: str) -> dict:
    """Năng lượng (tổng bình phương ở 44,1 kHz) của hỗn hợp, từng nguồn, và phần dư (hỗn hợp − tổng nguồn)."""
    from demucs.apply import apply_model
    x = torchaudio.functional.resample(torch.from_numpy(np.asarray(y16, np.float32)), 16000, m.samplerate)
    x = x[None].repeat(2, 1)
    with torch.no_grad():
        s = apply_model(m, x[None], device=dev, split=True, overlap=0.25, shifts=0, progress=False)[0].cpu()
    E = {ten: float((s[i] ** 2).sum()) for i, ten in enumerate(m.sources)}
    return {"mix": float((x ** 2).sum()), "du": float(((x - s.sum(0)) ** 2).sum()), **E}


BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build_cond")


def nen_a(m, y16: np.ndarray, dev: str) -> dict:
    """Thước `nen_A_pct` của dung_bo_v3: tách ở 44,1 kHz, đưa 4 nguồn (mono) về 16 kHz, lọc A (do_tram.LOC['a']);
    nền = tổng drums + bass + other; nen_A_pct = 100 · E_A(nền) / (E_A(nền) + E_A(vocals))."""
    from demucs.apply import apply_model
    if BUILD not in sys.path:
        sys.path.insert(0, BUILD)
    from do_tram import LOC
    x = torchaudio.functional.resample(torch.from_numpy(np.asarray(y16, np.float32)), 16000, m.samplerate)[None].repeat(2, 1)
    with torch.no_grad():
        s = apply_model(m, x[None], device=dev, split=True, overlap=0.25, shifts=0, progress=False)[0].cpu().mean(1)
    s16 = torchaudio.functional.resample(s, m.samplerate, 16000).numpy().astype(np.float64)
    iv = m.sources.index("vocals")
    ev = float(np.sum(LOC["a"](s16[iv]) ** 2))
    en = float(np.sum(LOC["a"](np.delete(s16, iv, 0).sum(0)) ** 2))
    return {"vocals_A": ev, "nen_A": en, "nen_A_pct": 100 * en / max(en + ev, 1e-30)}


def do_ds(ds: str, out: str) -> None:
    """Mỗi dòng của `ds` = đường dẫn wav 16 kHz → một dòng jsonl {tep, nen_A_pct, ...} ở `out`; chạy tiếp được (bỏ tệp đã có)."""
    import json
    xong = {json.loads(x)["tep"] for x in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    m = nap("cuda")
    tep = [x.strip() for x in open(ds, encoding="utf-8") if x.strip() and x.strip() not in xong]
    with open(out, "a", encoding="utf-8") as fo:
        for i, f in enumerate(tep):
            y, sr = sf.read(f, dtype="float32", always_2d=True)
            assert sr == 16000, (f, sr)
            fo.write(json.dumps({"tep": f, **nen_a(m, y.mean(1), "cuda")}) + "\n")
            fo.flush()
            if i % 100 == 0:
                print(i, len(tep), flush=True)


def thu(tep: list, tb: tuple = ("cpu", "cuda")) -> None:
    torch.set_num_threads(4)
    for dev in tb:
        m = nap(dev)
        for f in tep:
            y, sr = sf.read(f, dtype="float32", always_2d=True)
            assert sr == 16000, (f, sr)
            t = time.perf_counter()
            E = tach(m, y.mean(1), dev)
            dt = time.perf_counter() - t
            ngoai = sum(v for k, v in E.items() if k not in ("mix", "du", "vocals"))
            print(f"{dev:4s} {os.path.basename(f)[:40]:40s} dài {len(y) / sr:5.1f}s  RTF {dt / (len(y) / sr):.3f}  "
                  f"vocals {E['vocals'] / E['mix']:.3f}  khác {ngoai / E['mix']:.3f}  dư {E['du'] / E['mix']:.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["thu"]:
        thu(sys.argv[2:])
    elif sys.argv[1:2] == ["gpu"]:                                        # chỉ GPU (đo hàng loạt; CPU chậm, RTF ~1,5)
        thu(sys.argv[2:], ("cuda",))
    elif sys.argv[1:2] == ["do"]:                                         # do <danh_sach.txt> <ra.jsonl>
        do_ds(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
