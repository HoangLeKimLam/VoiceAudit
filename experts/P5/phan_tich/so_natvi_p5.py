# -*- coding: utf-8 -*-
"""P5 · So DOAN GIONG MAY cua natvi (P0 dung, viXTTS) voi du lieu P5 tu sinh (03/12): vi sao giau XTTS thi natvi chi bat 10 % ma du lieu
P5 van 79-83 %. Do tren tep 'goc' (chua qua kenh), doan mot phan: do dai, CER cua TTS, chenh do lon doan - nen, chenh san on
(phan vi 10 nang luong khung), tan so cat 95 % nang luong (rolloff) cua doan va nen.
  .venv/bin/python experts/P5/phan_tich/so_natvi_p5.py"""
import collections
import json
import os
import sys

import numpy as np
import soundfile as sf

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
TTS = "03_chen_giong_may"


def dac(y: np.ndarray, sr: int = 16000) -> dict:
    """Dac trung mot doan (ham thuan): dB trung binh, san on dB (phan vi 10 khung 20 ms), rolloff 95 % (Hz)."""
    f = 320; n = max(1, len(y) // f)
    e = np.array([np.mean(y[i * f:(i + 1) * f] ** 2) for i in range(n)]) + 1e-12
    S = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2 if len(y) > 64 else np.ones(33)
    c = np.cumsum(S) / S.sum(); ro = float(np.searchsorted(c, 0.95)) / len(S) * sr / 2
    return {"db": 10 * np.log10(e.mean()), "san": 10 * np.log10(np.quantile(e, 0.1)), "ro": ro}


def main() -> None:
    R = collections.defaultdict(list)
    for s, ten in (("natvi", "natvi (P0)"), ("ttsmulti_vi", "P5 ttsmulti_vi"), ("p5tts2_vi", "P5 p5tts2_vi"), ("p5tts3_vi", "P5 p5tts3_vi")):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            if e.get("cfg", "goc") != "goc":
                continue
            ed = [x for x in m.get("edits", []) if x.get("level2") == TTS and x.get("kind") == "segment" and x.get("start") is not None]
            if not ed:
                continue
            tier = m.get("muc_che_giau") or ed[0].get("tier") or "goc"
            x = ed[0]
            try:
                y, sr = sf.read(os.path.normpath(os.path.join(V4, e["wav"])), dtype="float32")
            except Exception:
                continue
            y = y.mean(1) if y.ndim > 1 else y
            a, b = int(x["start"] * sr), int(x["end"] * sr)
            if b - a < 0.3 * sr or len(y) - (b - a) < 0.5 * sr:
                continue
            d, h = dac(y[a:b], sr), dac(np.r_[y[:a], y[b:]], sr)
            R[f"{ten} · {tier}"].append([x["end"] - x["start"], x.get("tts_cer", (x.get("qa") or {}).get("parts", {}).get("0", {}).get("cer", np.nan)) or np.nan,
                           d["db"] - h["db"], d["san"] - h["san"], d["ro"], h["ro"], d["ro"] - h["ro"]])
    cot = ["dai (s)", "CER TTS", "chenh do lon dB", "chenh san on dB", "rolloff doan Hz", "rolloff nen Hz", "chenh rolloff Hz"]
    print("| nguon | n | " + " | ".join(cot) + " |\n|---|---|" + "---|" * len(cot))
    for k, v in sorted(R.items()):
        v = np.array(v, float)
        print(f"| {k} | {len(v)} | " + " | ".join(f"{np.nanmedian(v[:, j]):.2f} [{np.nanpercentile(v[:, j], 25):.1f}, {np.nanpercentile(v[:, j], 75):.1f}]" for j in range(v.shape[1])) + " |")


if __name__ == "__main__":
    main()
