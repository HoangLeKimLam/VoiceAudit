# -*- coding: utf-8 -*-
"""Ap WebRTC NS THAT (aec_audio_processing = WebRTC APM, cung thu vien v6/phone/channels.py cua P5) theo lo — chay bang Python 3.13
cua .venv (goi co ban dung san cho cp313; Python 3.14 khong dung duoc). Doc / ghi wav PCM 16 bit mono 16 kHz bang thu vien chuan `wave`.

CLI: .venv/Scripts/python.exe experts/P3/sinh/webrtc_ns_batch.py <jobs.json>
     jobs.json = [{"in": duong_dan_wav, "out": duong_dan_wav, "level": 0..3}, ...]  (bo qua job da co "out")"""
from __future__ import annotations

import json
import os
import sys
import wave

import numpy as np

SR = 16000


def read_wav(p: str) -> np.ndarray:
    with wave.open(p, "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def write_wav(p: str, x: np.ndarray) -> None:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with wave.open(p, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.asarray(x, np.int16).tobytes())


def ns(x: np.ndarray, level: int) -> np.ndarray:
    """WebRTC APM: chi NS (khong AEC / AGC / VAD), khung 10 ms (nhu channels.webrtc cua P5)."""
    import aec_audio_processing as apm
    p = apm.AudioProcessor(enable_aec=False, enable_ns=True, ns_level=int(level), enable_agc=False, agc_mode=1, enable_vad=False)
    p.set_stream_format(SR, 1, SR, 1)
    n = SR // 100
    pad = (-len(x)) % n
    xp = np.pad(x, (0, pad))
    out = np.concatenate([np.frombuffer(p.process_stream(xp[i:i + n].tobytes()), np.int16) for i in range(0, len(xp), n)])
    return out[:len(x)]


def main() -> None:
    jobs = json.load(open(sys.argv[1], encoding="utf-8"))
    done = 0
    for j in jobs:
        if os.path.exists(j["out"]):
            continue
        write_wav(j["out"], ns(read_wav(j["in"]), j["level"]))
        done += 1
    print(f"webrtc: {done} tep moi / {len(jobs)}")


if __name__ == "__main__":
    main()
