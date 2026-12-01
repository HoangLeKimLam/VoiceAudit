# -*- coding: utf-8 -*-
"""VoiceAudit P5 · E6 sach — suy luan diem giong may moi khung 20 ms cho mot tep am thanh.
  python infer.py <tep.wav> [--fold all|0..4] [--dev cuda|cpu]
Ra: in so khung, diem lon nhat, va luu <tep>.p5.npy = diem moi khung (sau lam muot 25 khung = 0,5 s).
Quy trinh (giong luc hoc, experts/P5/e6_l4/train.py):
  1. am thanh 16 kHz mono; tep > 20 s cat khuc 16 s chong 2 s.
  2. dac trung: Gustking/wav2vec2-large-xlsr-deepfake-audio-classification hidden_states[4] (AutoFeatureExtractor)
     + facebook/wav2vec2-xls-r-300m hidden_states[12] (song chuan hoa z-score) -> noi (T, 2048).
  3. tru trung binh theo tep; trung binh truot 5 khung.
  4. MLP moi fold: (x - mu) / sd -> Linear(2048,256)-GELU-Linear(256,1) -> sigmoid; trung binh 5 fold.
  5. trung binh truot 25 khung (0,5 s) -> diem quyet dinh (nguong: xem README)."""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model

HERE = os.path.dirname(os.path.abspath(__file__))
CHUNK, OVL = 16.0, 2.0


def n_frames(n: int) -> int:
    for k, s in ((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)):
        n = (n - k) // s + 1
    return n


def mav(z: np.ndarray, k: int) -> np.ndarray:
    if len(z) < k:
        return np.repeat(z.mean(0, keepdims=True), len(z), 0)
    c = np.cumsum(np.pad(z, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge"), 0)
    return (c[k - 1:] - np.vstack([np.zeros((1, z.shape[1]), np.float32), c[:-k]]))[: len(z)] / k


class Loi:
    def __init__(self, name: str, layer: int, gust: bool, dev: str):
        self.m = Wav2Vec2Model.from_pretrained(name); self.m.encoder.layers = self.m.encoder.layers[:layer + 1]
        self.m = self.m.eval().to(dev); self.layer, self.dev = layer, dev
        self.fe = AutoFeatureExtractor.from_pretrained(name) if gust else None

    def one(self, z: np.ndarray) -> np.ndarray:
        if self.fe is not None:
            x = self.fe(z, sampling_rate=16000, return_tensors="pt").input_values
        else:
            x = torch.from_numpy(((z - z.mean()) / (z.std() + 1e-7)).astype(np.float32))[None]
        with torch.inference_mode():
            return self.m(x.to(self.dev), output_hidden_states=True).hidden_states[self.layer][0].float().cpu().numpy()

    def __call__(self, y: np.ndarray) -> np.ndarray:
        if len(y) <= 20 * 16000:
            return self.one(y)
        T = n_frames(len(y)); H = np.zeros((T, 1024), np.float32); hop = CHUNK - OVL; k = 0
        while True:
            a = k * hop; z = y[int(a * 16000):int((a + CHUNK) * 16000)]
            h = self.one(z); last = a + CHUNK >= len(y) / 16000
            lo = 0.0 if k == 0 else OVL / 2; hi = (len(z) / 16000) if last else CHUNK - OVL / 2
            f0, f1 = int(round(lo * 50)), min(len(h), int(round(hi * 50)))
            g0 = int(round((a + lo) * 50)); n = max(0, min(f1 - f0, T - g0))
            H[g0:g0 + n] = h[f0:f0 + n]
            if last:
                return H
            k += 1


def dac_trung(y: np.ndarray, dev: str) -> np.ndarray:
    a = Loi("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", 4, True, dev)(y)
    b = Loi(os.environ.get("XLSR", "facebook/wav2vec2-xls-r-300m"), 12, False, dev)(y)
    T = min(len(a), len(b)); z = np.concatenate([a[:T], b[:T]], 1)
    z -= z.mean(0, keepdims=True)
    return mav(z, 5) if len(z) >= 5 else z


def diem(z: np.ndarray, folds: list[int]) -> np.ndarray:
    P = []
    for f in folds:
        ck = torch.load(os.path.join(HERE, "e6_sach", f"e6_sach_f{f}.pt"), map_location="cpu", weights_only=False)
        net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))
        net.load_state_dict(ck["net"]); net.eval()
        with torch.inference_mode():
            P.append(torch.sigmoid(net(torch.from_numpy((z - ck["mu"]) / ck["sd"]).float()))[:, 0].numpy())
    return np.mean(P, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav"); ap.add_argument("--fold", default="all"); ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--feats", default="", help="bo qua trich: dung san (T, 2048) .npy chua tru trung binh")
    a = ap.parse_args()
    folds = list(range(5)) if a.fold == "all" else [int(a.fold)]
    if a.feats:
        z = np.load(a.feats).astype(np.float32); z -= z.mean(0, keepdims=True); z = mav(z, 5) if len(z) >= 5 else z
    else:
        y, sr = sf.read(a.wav, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
        assert sr == 16000, "can am thanh 16 kHz"
        z = dac_trung(y, a.dev)
    p = diem(z, folds)
    q = mav(p[:, None].astype(np.float32), 25)[:, 0]
    np.save(os.path.splitext(a.wav)[0] + ".p5.npy", q.astype(np.float16))
    print(f"khung {len(q)} · diem lon nhat {q.max():.3f} · vi tri {q.argmax() * 0.02:.2f} s")


if __name__ == "__main__":
    main()
