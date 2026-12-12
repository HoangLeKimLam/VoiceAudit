# -*- coding: utf-8 -*-
"""P5 · 05/12: do RTF CPU (4 luong) cua cac backbone ung vien khi CAT o lop K (ngan sach lane 0,06; moc XLS-R-300M L12 = 0,44).
  HF_HOME=... OMP_NUM_THREADS=4 taskset -c a-b .venv/bin/python experts/P5/phan_tich/bench_rtf.py <wav 60 s> > bench_rtf.md"""
from __future__ import annotations

import sys
import time

import numpy as np
import soundfile as sf
import torch

torch.set_num_threads(4)
CANDS = [  # (ten HF, [lop K])
    ("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", [4]),
    ("facebook/wav2vec2-xls-r-300m", [12]),
    ("microsoft/wavlm-base-plus", [3, 6]),
    ("utter-project/mHuBERT-147", [4, 8]),
    ("nguyenvulebinh/wav2vec2-base-vi", [4, 8]),
    ("ntu-spml/distilhubert", [2]),
    ("openai/whisper-tiny", [4]),
    ("openai/whisper-base", [4, 6]),
    ("vinai/PhoWhisper-base", [6]),
    ("vinai/PhoWhisper-tiny", [4]),
]


def rtf_ssl(name: str, K: int, y: np.ndarray) -> float:
    from transformers import AutoModel
    m = AutoModel.from_pretrained(name).eval()
    m.encoder.layers = m.encoder.layers[:K]
    x = torch.from_numpy((y - y.mean()) / (y.std() + 1e-7))[None]
    with torch.inference_mode():
        m(x[:, :16000 * 4])                                   # khoi dong
        t = time.time()
        for a in range(0, len(y), 32 * 16000):                # khuc 32 s nhu san pham
            m(x[:, a:a + 32 * 16000], output_hidden_states=True)
        return (time.time() - t) / (len(y) / 16000)


def rtf_whisper(name: str, K: int, y: np.ndarray) -> float:
    from transformers import WhisperFeatureExtractor, WhisperModel
    fe = WhisperFeatureExtractor.from_pretrained(name)
    enc = WhisperModel.from_pretrained(name).encoder.eval()
    enc.layers = enc.layers[:K]
    with torch.inference_mode():
        t = time.time()
        for a in range(0, len(y), 30 * 16000):                # whisper: khuc 30 s co dinh (ke ca trich mel)
            f = fe(y[a:a + 30 * 16000], sampling_rate=16000, return_tensors="pt").input_features
            enc(f)
        return (time.time() - t) / (len(y) / 16000)


def main() -> None:
    y, sr = sf.read(sys.argv[1], dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    assert sr == 16000
    y = np.tile(y, int(np.ceil(60 * 16000 / len(y))))[: 60 * 16000]
    print("| mo hinh | cat o lop | RTF CPU 4 luong |\n|---|---|---|", flush=True)
    import os
    chon = [x for x in os.environ.get("CHON", "").split(",") if x]
    for name, Ks in ([c for c in CANDS if any(k in c[0] for k in chon)] if chon else CANDS):
        for K in Ks:
            try:
                r = min((rtf_whisper if "whisper" in name.lower() else rtf_ssl)(name, K, y) for _ in range(int(os.environ.get("LAP", "1"))))
                print(f"| {name} | {K} | {r:.3f} |", flush=True)
            except Exception as e:
                print(f"| {name} | {K} | LOI {repr(e)[:120]} |", flush=True)


if __name__ == "__main__":
    main()
