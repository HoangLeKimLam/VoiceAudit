# -*- coding: utf-8 -*-
"""nghe_may: sinh TTS CHUNG (giong mac dinh cua mo hinh, KHONG nhai giong ai) lam duong tinh cho cau hoi «giong may».
Chi de do (hieu chinh), khong hoc. Loi doc = orig_text cua nguyen_ban natvi / naten (chi lay chu, khong lay giong).
  <venv nghe_may>/bin/python sinh_tts.py mms        (facebook/mms-tts-vie + mms-tts-eng, CC BY-NC 4.0, chi do noi bo)
  <venv kokoro P5>/bin/python sinh_tts.py kokoro    (hexgrad/Kokoro-82M, Apache-2.0; 8 giong mac dinh af_* / am_*)
-> experts/P4/cache/thay_nguoi_nghe_may/tts_chung/<lang>/<may>_<i>.wav (tan so goc cua mo hinh)"""
import json
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.join(BASE, "experts/P4/cache/thay_nguoi_nghe_may/tts_chung")
N = 60
torch.set_num_threads(1)


def cau(ds):
    m = json.load(open(os.path.join(BASE, "data_labels/v6", ds, "manifest.json"), encoding="utf-8"))
    t = [r["meta"].get("orig_text", "").replace("<unk>", "").strip() for r in m if r["kind"] == "nguyen_ban" and r["cfg"] == "goc"]
    t = sorted({x for x in t if 12 <= len(x.split()) <= 40})
    random.Random(15).shuffle(t)
    return t[:N]


def ghi(lang, ten, y, sr):
    os.makedirs(os.path.join(OUT, lang), exist_ok=True)
    y = np.asarray(y, dtype="float32")
    y = y / (np.abs(y).max() + 1e-9) * 0.5
    sf.write(os.path.join(OUT, lang, ten + ".wav"), y, sr, subtype="PCM_16")   # tan so goc; dung_bo.doc() doi ve 16 kHz


if sys.argv[1] == "mms":
    from transformers import AutoTokenizer, VitsModel
    for lang, rid, ds in (("vi", "facebook/mms-tts-vie", "natvi"), ("en", "facebook/mms-tts-eng", "naten")):
        tok, mdl = AutoTokenizer.from_pretrained(rid), VitsModel.from_pretrained(rid).eval()
        for i, t in enumerate(cau(ds)):
            torch.manual_seed(i)
            with torch.no_grad():
                y = mdl(**tok(t, return_tensors="pt")).waveform[0].numpy()
            ghi(lang, f"mms_{i:03d}", y, mdl.config.sampling_rate)
        print(lang, "mms xong")
elif sys.argv[1] == "kokoro":
    from kokoro import KPipeline
    pl = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    voices = ["af_bella", "af_heart", "af_nicole", "af_sarah", "am_echo", "am_fenrir", "am_michael", "am_puck"]
    for i, t in enumerate(cau("naten")):
        y = np.concatenate([np.asarray(a) for _, _, a in pl(t, voice=voices[i % len(voices)])])
        ghi("en", f"kokoro_{i:03d}", y, 24000)
    print("kokoro xong")
