# -*- coding: utf-8 -*-
"""VERIFY (P3 v4) — cong kiem chung doc lap (hop dong K7 / V5) cho dong 02 bang dac trung VAT LY thuan (KHAC hoan toan mang noron LoRA/CNN/WavLM!).

API:
  verify(wav_path, seg, ctx=None) -> {"quyet_dinh": "xac_nhan"|"nghi_ngo"|"bac", "tin_cay": float, "bang_chung": list[dict]}
CLI:
  python experts/P3/p3_v4/verify.py selftest"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
V2 = os.path.join(os.path.dirname(HERE), "p3_v2")
for p in (HERE, SRC, V2):
    if p not in sys.path:
        sys.path.insert(0, p)

import rich_physics as RP  # noqa: E402
import signs as S4  # noqa: E402


def verify(wav_path: str, seg: dict, ctx: dict | None = None) -> dict:
    """Kiem chung doc lap 1 dong 02 (global hoac segment) bang tin hieu vat ly thuan."""
    ctx = dict(ctx or {})
    if ctx.get("ff") is None and wav_path:
        from feats import frame_feats, n_frames, read_wav
        x = read_wav(wav_path)
        ctx["ff"] = frame_feats(x, n_frames(len(x)))
    dec, sc = RP.verify_segment(wav_path, seg, ctx)
    ev = S4.signs(wav_path, seg, ctx)
    return {"quyet_dinh": dec, "tin_cay": float(sc), "bang_chung": ev}


def selftest() -> None:
    import numpy as np
    from feats import frame_feats, n_frames
    sr = 16000
    rng = np.random.default_rng(2)
    t = np.arange(sr * 5) / sr
    x = (0.25 * np.sin(2 * np.pi * 170 * t) + rng.normal(0, 0.02, len(t))).astype(np.float32)
    x[sr:2 * sr] = (0.25 * np.sin(2 * np.pi * 220 * t[sr:2 * sr]) + rng.normal(0, 0.02, sr)).astype(np.float32)
    ff = frame_feats(x, n_frames(len(x)))
    r = verify("", {"level2": "02_giong_cuc_bo", "kind": "segment", "start": 1.0, "end": 2.0}, {"ff": ff, "lang": "vi"})
    assert r["quyet_dinh"] == "xac_nhan" and r["tin_cay"] > 0.6 and len(r["bang_chung"]) >= 2
    print("p3_v4 verify selftest dat", r["quyet_dinh"], r["tin_cay"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    selftest()
