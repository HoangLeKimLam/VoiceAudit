# -*- coding: utf-8 -*-
"""P5 · e1m_v1 — cham mot tep: kenh khung giong_may (ttsr) + dau ca tep tts_file (ttsf).

Dau vao: ctx["z"] = dac trung khung XLS-R L12 da nen PCA 64 (T, 64), 20 ms / khung — CUNG dac trung voi
data_labels/realistic_v4/xlsr_frames/<id>.npy (bo trich v6.boundary.xlsr_frames cua P0; khong nam trong bo gui P5).
Lane khong tu trich tu wav: tham so wav chi de dung giao dien chung (wav, ctx).
Ra: {"ttsr": (T,) float32 trong [0, 1], "ttsf": float}
  ttsr = trung binh truot 25 khung (0,5 s) cua xac suat khung HGB (de vung vuot nguong du dai cho decode_regions 0,4-8 s)
  ttsf = phan vi 90 % cua ttsr
Trong so: weights/frame_hgb.pkl (hoc tren MOI tep cua detect.load_items, khong tep trai chinh sach) — tao bang hoc_cuoi.py."""
from __future__ import annotations

import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

from v6.boundary import detect as D  # noqa: E402

W_SMOOTH = 25
HEAD_Q = 0.9
_MODEL = None


def mav(x: np.ndarray, w: int) -> np.ndarray:
    """Trung binh truot cua so w, giu do dai (dem bien bang gia tri mep)."""
    if w <= 1:
        return x
    p = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge")
    c = np.cumsum(np.r_[0.0, p])
    return (c[w:] - c[:-w]) / w


def load_model(path: str | None = None):
    global _MODEL
    if _MODEL is None or path:
        with open(path or os.path.join(HERE, "weights", "frame_hgb.pkl"), "rb") as f:
            _MODEL = pickle.load(f)
    return _MODEL


def frame_prob(z: np.ndarray, model=None) -> np.ndarray:
    m = model or load_model()
    return D.smooth(m.predict_proba(D.feats(np.asarray(z)))[:, 1]).astype(np.float32)


def from_prob(p: np.ndarray) -> dict:
    """Hau xu ly chung cho OOF va trien khai: xac suat khung (da lam tron 3 khung) -> {ttsr, ttsf}."""
    q = mav(np.asarray(p, np.float32), W_SMOOTH).astype(np.float32)
    return {"ttsr": q, "ttsf": float(np.quantile(q, HEAD_Q)) if len(q) else 0.0}


def score(wav, ctx: dict) -> dict:
    if "z" not in ctx:
        raise KeyError("P5 e1m_v1 can ctx['z'] = dac trung XLS-R L12 PCA64 (T, 64) cua tep (bo trich v6.boundary.xlsr_frames)")
    return from_prob(frame_prob(ctx["z"]))
