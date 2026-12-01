# -*- coding: utf-8 -*-
"""Hàng 20: ước tỉ lệ nói chồng bằng TÁCH NGUỒN + VAD năng lượng từng nguồn (luật chốt trước: NHAT_KY_P1 2.109). Chỉ dev 138 hỗn hợp cùng giới.

  D:/venv_gpu/Scripts/python.exe -I experts/P1/coverage/do20_tach_0112.py sep    → .tmp_v6/tach20/sep/<id>.npy   (SepFormer WSJ0-2mix, 8 kHz)
  D:/venv_gpu/Scripts/python.exe -I experts/P1/coverage/do20_tach_0112.py moss   → .tmp_v6/tach20/moss/<id>.npy  (MossFormer2_SS_16K)
  .venv/Scripts/python.exe experts/P1/coverage/do20_tach_0112.py bang              → .tmp_v6/results/DO20_TACH_0112.md (+ .jsonl)
  .venv/Scripts/python.exe experts/P1/coverage/do20_tach_0112.py selftest

Bước GPU chỉ lưu 2 nguồn tách (float16, 16 kHz). Mặt nạ lời và tỉ lệ chồng tính ở bước «bang» bằng đúng hàm đã dựng nhãn
(`dung_bo.normalize` → `bo_sung_hang.mat_na`; `ti_le_chong(ma, mb, 0)`).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = "D:/VoiceAudit"
TRAIN = os.path.join(ROOT, "data", "p1_train", "noichong_ft_v1")
OUTD = os.path.join(ROOT, ".tmp_v6", "tach20")
RES = os.path.join(ROOT, ".tmp_v6", "results")
MOD = {"sep": os.path.join(ROOT, ".tmp_research", "models", "sepformer-wsj02mix"),
       "moss": os.path.join(ROOT, ".tmp_research", "models", "MossFormer2_SS_16K")}
SR, NGUONG = 16000, 10.0


def man() -> list:
    return json.load(open(os.path.join(TRAIN, "manifest_dev.json"), encoding="utf-8"))


def _torch():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("không thấy cuda")
    torch.backends.cuda.matmul.allow_tf32 = False             # P1_QUY_TRINH §6
    torch.backends.cudnn.allow_tf32 = False
    return torch


def chay(ten: str, tach) -> None:
    """tach(x16: float32 [T]) → [2, T] float32 ở 16 kHz."""
    import soundfile as sf
    d = os.path.join(OUTD, ten)
    os.makedirs(d, exist_ok=True)
    ms = man()
    for i, m in enumerate(ms):
        p = os.path.join(d, m["id"] + ".npy")
        if os.path.exists(p):
            continue
        x, sr = sf.read(os.path.join(TRAIN, m["file"]), dtype="float32")
        if sr != SR or x.ndim != 1:
            raise SystemExit(f"{m['file']}: sr={sr} shape={x.shape}")
        s = tach(x)
        if s.shape != (2, len(x)) or not np.isfinite(s).all():
            raise SystemExit(f"{m['id']}: đầu ra lỗi {s.shape}")
        np.save(p, s.astype(np.float16))
        if (i + 1) % 20 == 0:
            print(f"  {ten} {i + 1}/{len(ms)}", flush=True)
    print("xong", d, flush=True)


def _vua(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def sep() -> None:
    torch = _torch()
    from hyperpyyaml import load_hyperpyyaml
    from scipy.signal import resample_poly
    hp = load_hyperpyyaml(open(os.path.join(MOD["sep"], "hyperparams.yaml"), encoding="utf-8"))
    if hp["sample_rate"] != 8000 or hp["num_spks"] != 2:
        raise SystemExit("hyperparams SepFormer khác dự kiến")
    mods = {}
    for k in ("encoder", "masknet", "decoder"):
        m = hp["modules"][k]
        m.load_state_dict(torch.load(os.path.join(MOD["sep"], f"{k}.ckpt"), map_location="cpu", weights_only=True), strict=True)
        mods[k] = m.to("cuda").eval()

    def tach(x: np.ndarray) -> np.ndarray:
        x8 = resample_poly(x, 1, 2).astype(np.float32)
        with torch.no_grad():
            w = mods["encoder"](torch.from_numpy(x8)[None].cuda())
            h = torch.stack([w] * 2) * mods["masknet"](w)
            s = [mods["decoder"](h[i])[0].cpu().numpy() for i in range(2)]
        return np.stack([_vua(resample_poly(_vua(si, len(x8)), 2, 1), len(x)) for si in s]).astype(np.float32)

    chay("sep", tach)


CODE_MOSS = os.path.join(ROOT, ".tmp_research", "code")
PKG_MOSS = "clearvoice_mossformer2_ss_6b3774dc"                  # ClearerVoice-Studio @6b3774dc (Apache-2.0), chỉ các tệp mô hình


def moss() -> None:
    """Một lượt cả tệp (không chia cửa sổ 2 s như decode.py gốc: cửa sổ không căn thứ tự người nói → đổi chỗ A / B giữa các đoạn)."""
    import types
    torch = _torch()
    import yaml
    cfg = yaml.safe_load(open(os.path.join(CODE_MOSS, PKG_MOSS, "MossFormer2_SS_16K.yaml"), encoding="utf-8"))
    if (cfg["sampling_rate"], cfg["num_spks"]) != (SR, 2):
        raise SystemExit("cấu hình MossFormer2 khác dự kiến")
    sys.modules.setdefault("torchinfo", types.SimpleNamespace(summary=None))      # chỉ để in tóm tắt; không cài
    sys.path.insert(0, CODE_MOSS)
    from importlib import import_module
    net = import_module(PKG_MOSS + ".mossformer2").MossFormer2_SS_16K(types.SimpleNamespace(**cfg)).model
    ck = torch.load(os.path.join(MOD["moss"], "last_best_checkpoint.pt"), map_location="cpu", weights_only=True)
    sd = ck.get("model", ck)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    thieu, thua = net.load_state_dict(sd, strict=False)
    if thieu or thua:
        raise SystemExit(f"checkpoint không khớp: thiếu {thieu[:5]} ({len(thieu)}), thừa {thua[:5]} ({len(thua)})")
    net = net.to("cuda").eval()

    def tach(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            s = [o[0].cpu().numpy().astype(np.float64) for o in net(torch.from_numpy(x)[None].cuda())]
        r_in = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        return np.stack([si / max(float(np.sqrt(np.mean(si ** 2))), 1e-12) * r_in for si in s]).astype(np.float32)   # như decode.py

    chay("moss", tach)


def bang() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [here, os.path.join(here, "..", "build_cond")]
    import bo_sung_hang as B
    import cham20_bien_0112 as C
    import dung_bo as DB
    ms = man()
    L = ["# Hàng 20: tách nguồn + VAD năng lượng từng nguồn (luật 2.109; dev 138 cùng giới)", "",
         "- Ước = khung cả hai nguồn tách có lời / khung ít nhất một nguồn có lời (`bo_sung_hang.mat_na`, đúng hàm dựng nhãn). Cảnh báo khi ước > 10 %.", ""]
    out = []
    for ten in ("sep", "moss"):
        d = os.path.join(OUTD, ten)
        if not all(os.path.exists(os.path.join(d, m["id"] + ".npy")) for m in ms):
            L += [f"## {ten}", "", "- chưa đủ đầu ra tách, bỏ qua", ""]
            continue
        rows = []
        for m in ms:
            s = np.load(os.path.join(d, m["id"] + ".npy")).astype(np.float64)
            ma, mb = (B.mat_na(DB.normalize(si)[0]) for si in s)
            est = 100 * B.ti_le_chong(ma, mb, 0)
            rows.append({"ca": m["ca"], "lang": m["lang"], "r": m["noi_chong_pct_do"], "cb": est > NGUONG, "est": round(est, 2)})
            out.append({"mo_hinh": ten, "id": m["id"], **rows[-1]})
        mae = np.mean([abs(r["est"] - r["r"]) for r in rows])
        x, ok, _ = C.cham(rows, f"{ten} (MAE {mae:.2f} điểm %)")
        L += x
    L += ["# Mốc (cùng thước ±2, từ `OVFT_DEV_3011.jsonl`)", ""]
    for m, rows in C.dev().items():
        L += C.cham(rows, f"seg-3.0 {m}")[0]
    open(os.path.join(RES, "DO20_TACH_0112.jsonl"), "w", encoding="utf-8").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    open(os.path.join(RES, "DO20_TACH_0112.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    ms = man()
    assert len(ms) == 138 and len({m["id"] for m in ms}) == 138, len(ms)
    assert all(os.path.exists(os.path.join(TRAIN, m["file"])) for m in ms)
    assert _vua(np.ones(3), 5).tolist() == [1, 1, 1, 0, 0] and _vua(np.ones(5), 3).tolist() == [1, 1, 1]
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"sep": sep, "moss": moss, "bang": bang, "selftest": selftest}[sys.argv[1]]()
