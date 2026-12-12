# -*- coding: utf-8 -*-
"""P5 · trich Gustking LOP 4 day du (T, 1024) float16 cho mot manifest, DUNG cach k_l4 (Kaggle): feature extractor do_normalize,
ca tep mot luot, giu 5 lop dau, hidden_states[4], fp32. Ra data_labels/realistic_v4/xlsr_l4full_p5/<id>.npy (bo qua tep da co).
  CUDA_VISIBLE_DEVICES=0 HF_HOME=... .venv_gpu/bin/python experts/P5/du_lieu/trich_l4.py <manifest.json>"""
import json, os, sys, time
import numpy as np, soundfile as sf, torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
V4 = os.path.join(BASE, "data_labels", "realistic_v4"); OUT = os.path.join(V4, "xlsr_l4full_p5")
name = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
dev = "cuda" if torch.cuda.is_available() else "cpu"
fe = AutoFeatureExtractor.from_pretrained(name); m = Wav2Vec2Model.from_pretrained(name)
m.encoder.layers = m.encoder.layers[:5]; m = m.eval().to(dev)
M = json.load(open(sys.argv[1], encoding="utf-8")); t0 = time.time(); n = 0
for e in M:
    p = os.path.join(OUT, e["id"] + ".npy")
    if os.path.exists(p):
        continue
    y, sr = sf.read(os.path.normpath(os.path.join(V4, e["wav"])), dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    assert sr == 16000, (e["id"], sr)
    x = fe(y, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
    with torch.inference_mode():
        h = m(x, output_hidden_states=True).hidden_states[4][0].float().cpu().numpy()
    np.save(p, h.astype(np.float16)); n += 1
print("XONG trich", n, "tep", round(time.time() - t0), "s", flush=True)
