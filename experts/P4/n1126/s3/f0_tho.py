# -*- coding: utf-8 -*-
"""26/11: worker SACH cho _p4._f0 (chi nap numpy + librosa): doc pickle mang tu stdin, tra (median f0, ty le f0 < 390) qua stdout. Xem cham_ngoai.py."""
import pickle, struct, sys
import numpy as np
import librosa
i, o = sys.stdin.buffer, sys.stdout.buffer
while True:
    h = i.read(4)
    if len(h) < 4:
        break
    x = pickle.loads(i.read(struct.unpack("<I", h)[0]))
    f0 = librosa.yin(x, fmin=70, fmax=400, sr=16000, frame_length=1024, hop_length=160)
    b = pickle.dumps((float(np.median(f0)), float((f0 < 390).mean()))); o.write(struct.pack("<I", len(b)) + b); o.flush()
