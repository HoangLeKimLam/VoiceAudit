# -*- coding: utf-8 -*-
"""Hàng 13 (NHAT_KY 2.58): SNR phần dư GTCRN (MIT; ONNX `gtcrn_simple` của sherpa-onnx, tải 30/11) — cùng công thức với `snr_dfn_db`
(do_dieu_kien.energy_split: 10·log10(E(giọng lọc) / E(tệp − giọng lọc)) toàn tệp). Tiền / hậu xử lý theo metadata ONNX:
STFT n_fft 512, hop 256, cửa sổ √hann; chạy từng khung với cache (mô hình streaming), iSTFT cùng cửa sổ.
  python do_gtcrn_3011.py <bộ> <dieu_kien.jsonl của bộ>   → .tmp_v6/results/q3011_gtcrn_<bộ>.jsonl (bỏ qua tệp đã đo)
  python do_gtcrn_3011.py selftest
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
V6 = os.path.join(ROOT, "data_labels", "v6")
RES = os.path.join(ROOT, ".tmp_v6", "results")
ONNX = os.path.join(ROOT, ".tmp_research", "models", "gtcrn", "gtcrn_simple.onnx")
_S = {}


def _sess():
    if "s" not in _S:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = 1
        _S["s"] = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
    return _S["s"]


def lam_sach(y: np.ndarray) -> np.ndarray:
    import torch
    s = _sess()
    m = s.get_modelmeta().custom_metadata_map
    w = torch.hann_window(512).pow(0.5)
    X = torch.stft(torch.from_numpy(np.asarray(y, np.float32)), 512, 256, 512, w, return_complex=True).numpy()   # (257, T)
    cache = {k: np.zeros([int(v) for v in m[f"{k}_shape"].split(",")], np.float32) for k in ("conv_cache", "tra_cache", "inter_cache")}
    out = np.empty_like(X)
    for t in range(X.shape[1]):
        mix = np.stack([X[:, t].real, X[:, t].imag], -1)[None, :, None, :].astype(np.float32)
        enh, cache["conv_cache"], cache["tra_cache"], cache["inter_cache"] = s.run(None, {"mix": mix, **cache})
        out[:, t] = enh[0, :, 0, 0] + 1j * enh[0, :, 0, 1]
    return torch.istft(torch.from_numpy(out), 512, 256, 512, w, length=len(y)).numpy()


def snr_du(y: np.ndarray, c: np.ndarray) -> float:
    r = y - c
    return float(10 * np.log10(max(float(np.sum(c ** 2)), 1e-20) / max(float(np.sum(r ** 2)), 1e-20)))


def do(bo: str, dk: str) -> None:
    import soundfile as sf
    out = os.path.join(RES, f"q3011_gtcrn_{bo}.jsonl")
    xong = {json.loads(x)["file"] for x in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    fs = [json.loads(x)["file"] for x in open(dk, encoding="utf-8") if x.strip()]
    loi = 0
    with open(out, "a", encoding="utf-8") as fo:
        for i, f in enumerate(fs):
            if f in xong:
                continue
            y, sr = sf.read(os.path.join(V6, bo, f), dtype="float32", always_2d=True)
            if sr != 16000:
                loi += 1
                print("BỎ (không phải 16 kHz)", f, sr, flush=True)
                continue
            y = y.mean(1)
            fo.write(json.dumps({"file": f, "snr_gtcrn_db": round(snr_du(y, lam_sach(y)), 2)}, ensure_ascii=False) + "\n")
            fo.flush()
            if i % 100 == 0:
                print(i, len(fs), f, flush=True)
    print("xong", bo, "bỏ", loi)


def selftest() -> None:
    import soundfile as sf
    y, _ = sf.read(os.path.join(V6, "p1_dieukien_v5", "vang", "p1xv5_vang_vi_0450.wav"), dtype="float32")
    c = lam_sach(y)
    assert c.shape == y.shape and np.isfinite(c).all()
    rng = np.random.default_rng(0)
    n = rng.normal(size=len(y)).astype(np.float32)
    n *= np.sqrt(np.mean(y ** 2) / np.mean(n ** 2))                  # trắng, SNR 0 dB
    s0, s1 = snr_du(y, c), snr_du(y + n, lam_sach(y + n))
    print(f"tệp vang: SNR phần dư {s0:.1f} dB · thêm ồn trắng 0 dB: {s1:.1f} dB")
    assert s1 < s0, "thêm ồn mà SNR phần dư không giảm"
    print("do_gtcrn selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "selftest":
        selftest()
    else:
        do(sys.argv[1], sys.argv[2])
