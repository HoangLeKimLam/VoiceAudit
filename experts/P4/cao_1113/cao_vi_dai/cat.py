# -*- coding: utf-8 -*-
"""cao_vi_dai buoc 5: moi video qua loc lay TOI DA MOT khuc lien mach (theo luat long_sets: khong ghep doan roi):
khoang keep_span dai nhat, cat toi da 600 s (giu tep trong dai 1-10 phut), bien dau / cuoi don vao khung khong loi gan nhat (+-4 s, trong span).
Khuc < 60 s bo. Ra wav/yt_<vid>_l00.wav (16 kHz mono PCM16, ffmpeg -threads 1) + meta/cat.jsonl.
  taskset -c 33-39 nice -n 10 .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/cat.py"""
import json, os, subprocess

import numpy as np

from chung import OUT

MAX_S, MIN_S, FR_S = 600.0, 60.0, 0.1


def chon_khuc(spans, speech) -> tuple:
    """(a, b) giay: span dai nhat, cat <= MAX_S, mep don vao khung khong loi trong +-4 s ma van nam trong span (ham thuan)."""
    a, b = max(spans, key=lambda s: s[1] - s[0])
    b = min(b, a + MAX_S)

    def don(t, lo, hi):
        i0, i1 = int(max(lo, t - 4) / FR_S), int(min(hi, t + 4) / FR_S)
        ns = [i for i in range(i0, min(i1, len(speech))) if not speech[i]]
        return min(ns, key=lambda i: abs(i * FR_S - t)) * FR_S + FR_S / 2 if ns else t
    a2, b2 = don(a, a, b), don(b, a, b)
    return round(a2, 2), round(b2, 2)


def main():
    out = os.path.join(OUT, "meta", "cat.jsonl")
    done = {json.loads(l)["video_id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    os.makedirs(os.path.join(OUT, "wav"), exist_ok=True)
    for l in open(os.path.join(OUT, "meta", "loc.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if not r.get("ok") or r["id"] in done:
            continue
        speech = np.load(os.path.join(OUT, "frames", r["id"] + ".npz"))["speech"].astype(bool)
        a, b = chon_khuc(r["keep_spans"], speech)
        if b - a < MIN_S:
            continue
        f = f"yt_{r['id']}_l00"
        subprocess.run(["taskset", "-c", "33-39", "nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "1", "-ss", str(a), "-t", str(round(b - a, 3)),
                        "-i", os.path.join(OUT, r["raw"]), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", os.path.join(OUT, "wav", f + ".wav")], check=True)
        row = {"file": f, "video_id": r["id"], "start": a, "end": b, "dur": round(b - a, 2), "span_max": max(s[1] - s[0] for s in r["keep_spans"]),
               "pool": r.get("pool"), "cut_mode": r.get("cut_mode"), "cuts_per_hour": r.get("cuts_per_hour"), "flags": r.get("flags"),
               "n_spk_est": r.get("n_spk_est"), "dominant_share": r.get("dominant_share"), "bw_p90": r.get("bw_p90"),
               "noise_floor_db": r.get("noise_floor_db"), "lufs_approx": r.get("lufs_approx"), "clip_ratio": r.get("clip_ratio"),
               "music_ratio": r.get("music_ratio"), "speech_ratio": r.get("speech_ratio"), "conf_call": r.get("conf_call")}
        with open(out, "a", encoding="utf-8") as fo:
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f, row["dur"], flush=True)


if __name__ == "__main__":
    sp = np.array([0] * 50 + [1] * 1000 + [0] * 3 + [1] * 2000, bool)
    a, b = chon_khuc([[2.0, 200.0]], sp)
    assert a == 2.05 and b == 200.0, (a, b)
    main()
