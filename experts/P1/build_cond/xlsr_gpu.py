"""Vector gộp XLS-R (như v6/product/pipeline.Product.encode) trên GPU cho E (NHAT_KY 2.34 / 2.36).
Product dùng int8 trên CPU; ở đây fp32 trên GPU, TF32 tắt. Trước khi dùng phải đối chiếu quyết định cond.py với bản CPU (`so`).
Bước 1 (D:\\venv_gpu): tính vector → <bộ>/_kiem/xlsr_pooled_gpu_2611.npz (files, X).
Bước 2 (.venv, CPU): cond.assess trên vector → <bộ>/_kiem/cond_nhom_gpu_2611.jsonl; `so` so với cond_nhom_2611.jsonl (CPU int8).

  D:\\venv_gpu\\Scripts\\python.exe -I experts/P1/build_cond/xlsr_gpu.py vec
  .venv/Scripts/python.exe experts/P1/build_cond/xlsr_gpu.py cham | so
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
V6 = os.path.join(ROOT, "data_labels", "v6")
DS = os.path.join(V6, "p1_dieukien_v4", "_kiem", "e_ds_tep_2611.json")      # danh sách tệp (ghi bằng .venv: `ds`)
NAME = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
SR, LAYERS, CHUNK_S, OVL_S, DT = 16000, (8, 12, 16), 32.0, 2.0, 0.02    # như pipeline.py


def ds() -> None:
    """Ghi danh sách tệp của thu_cond_nhom.bo_tep (cần .venv vì đọc bộ chấm cũ)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import thu_cond_nhom as T
    json.dump(T.bo_tep(), open(DS, "w", encoding="utf-8"))


def tin_hieu(path: str) -> np.ndarray:
    """Như thu_cond_nhom.tin_hieu (k1.decode PCM16 → float32 = x / 32768), đọc thẳng bằng soundfile; chỉ nhận wav mono 16 kHz."""
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SR and y.shape[1] == 1, (path, sr, y.shape)
    y = y[:, 0]
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    if pk > 1.0:
        y = (y * (0.999 / pk)).astype(np.float32)
    dc = float(y.mean()) if y.size else 0.0
    return (y - dc).astype(np.float32) if abs(dc) > 1e-3 else y


def encode(m, fx, y: np.ndarray, dev: str) -> np.ndarray:
    """Chép logic gộp của Product.encode (khúc 32 s chồng 2 s, bỏ nửa phần chồng ở chỗ nối; lớp 8 / 12 / 16: TB và độ lệch)."""
    import torch
    n, L, ov = len(y), int(CHUNK_S * SR), int(OVL_S * SR)
    starts = list(range(0, max(1, n - ov), L - ov)) or [0]
    sums, sq, cnt = {k: 0.0 for k in LAYERS}, {k: 0.0 for k in LAYERS}, 0
    for ci, s0 in enumerate(starts):
        seg = y[s0:s0 + L]
        if len(seg) < SR // 2:
            break
        x = fx(seg.astype(np.float32), sampling_rate=SR, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            hs = m(x, output_hidden_states=True).hidden_states
        T = hs[12].shape[1]
        a = 0 if ci == 0 else int(round(ov / 2 / SR / DT))
        b = T if ci == len(starts) - 1 or s0 + L >= n else (L - ov) // (SR // 50) + int(round(ov / 2 / SR / DT))
        for k in LAYERS:
            h = hs[k][0, a:b].double().cpu().numpy()
            sums[k] = sums[k] + h.sum(0)
            sq[k] = sq[k] + (h * h).sum(0)
        cnt += b - a
    pooled = []
    for k in LAYERS:
        mu = sums[k] / cnt
        pooled += [mu, np.sqrt(np.maximum(sq[k] / cnt - mu * mu, 0.0))]
    return np.concatenate(pooled).astype(np.float32)


def vec() -> None:
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda"
    fx = AutoFeatureExtractor.from_pretrained(NAME)
    m = AutoModelForAudioClassification.from_pretrained(NAME).wav2vec2.eval()
    m.encoder.layers = m.encoder.layers[:max(LAYERS)]
    m = m.to(dev)
    for bo, files in json.load(open(DS, encoding="utf-8")).items():
        out = os.path.join(V6, bo, "_kiem", "xlsr_pooled_gpu_2611.npz")
        if os.path.exists(out):
            print("đã có", out)
            continue
        X = np.stack([encode(m, fx, tin_hieu(os.path.join(V6, bo, f)), dev) for f in files])
        np.savez(out, files=np.array(files), X=X)
        print(bo, X.shape, flush=True)


def cham() -> None:
    sys.path.insert(0, ROOT)
    from vaudit import cond
    for bo in json.load(open(DS, encoding="utf-8")):
        out = os.path.join(V6, bo, "_kiem", "cond_nhom_gpu_2611.jsonl")
        if os.path.exists(out):
            raise SystemExit(f"Đã có {out}; không ghi đè")
        z = np.load(os.path.join(V6, bo, "_kiem", "xlsr_pooled_gpu_2611.npz"))
        with open(out, "w", encoding="utf-8") as fh:
            for f, v in zip(z["files"], z["X"]):
                m, w, r = cond.assess(v)
                fh.write(json.dumps({"file": str(f), "diem": m["diem_dieu_kien"], "canh_bao": w, "ly_do": r}, ensure_ascii=False) + "\n")


def so() -> None:
    """Đối chiếu GPU fp32 với CPU int8 trên tệp đã có cả hai. Luật (2.36): khớp quyết định «ồn quá» ≥ 99 % thì dùng GPU cho mọi tệp."""
    for bo in json.load(open(DS, encoding="utf-8")):
        p = os.path.join(V6, bo, "_kiem", "cond_nhom_2611.jsonl")
        if not os.path.exists(p):
            continue
        c = {r["file"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
        g = {r["file"]: r for r in map(json.loads, open(os.path.join(V6, bo, "_kiem", "cond_nhom_gpu_2611.jsonl"), encoding="utf-8"))}
        ch = [f for f in c if f in g]
        on = lambda r: any("ồn quá" in x for x in r["ly_do"])  # noqa: E731
        k = sum(on(c[f]) == on(g[f]) for f in ch)
        d = np.array([g[f]["diem"]["snr"] - c[f]["diem"]["snr"] for f in ch])
        print(f"{bo}: {len(ch)} tệp chung · khớp «ồn quá» {k}/{len(ch)} = {100 * k / max(len(ch), 1):.2f} % · "
              f"CPU chặn {sum(on(c[f]) for f in ch)} / GPU chặn {sum(on(g[f]) for f in ch)} · lệch điểm snr |TB| {np.abs(d).mean():.4f}, max {np.abs(d).max():.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 2:          # danh sách tệp khác (vd test v5: mo_test_v5.py ds), không ghi đè DS của dev
        DS = sys.argv[2]
    {"ds": ds, "vec": vec, "cham": cham, "so": so}[sys.argv[1]]()
