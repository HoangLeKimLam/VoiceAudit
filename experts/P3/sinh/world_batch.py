# -*- coding: utf-8 -*-
"""Dich cao do bang WORLD (pyworld 0.3.5) theo lo — chay bang Python 3.13 cua .venv (pyworld khong dung duoc tren 3.14).
CLI: .venv/Scripts/python.exe experts/P3/sinh/world_batch.py <jobs.json>   jobs = [{"in", "out", "st"}]  (bo qua job da co "out")"""
from __future__ import annotations

import json
import os
import sys
import wave

import numpy as np

SR = 16000


def read_wav(p: str) -> np.ndarray:
    with wave.open(p, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768


def write_wav(p: str, x: np.ndarray) -> None:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with wave.open(p, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def shift(x: np.ndarray, st: float) -> np.ndarray:
    import pyworld as pw
    f0, sp, ap = pw.wav2world(x, SR)
    y = pw.synthesize(f0 * 2 ** (st / 12), sp, ap, SR)
    return y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def main() -> None:
    jobs = json.load(open(sys.argv[1], encoding="utf-8"))
    for j in jobs:
        if not os.path.exists(j["out"]):
            write_wav(j["out"], shift(read_wav(j["in"]), float(j["st"])))
    print(f"world: {len(jobs)} job")


if __name__ == "__main__":
    main()
