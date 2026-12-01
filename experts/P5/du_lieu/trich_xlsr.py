# -*- coding: utf-8 -*-
"""P5 · tu trich dac trung XLS-R khung (tai tao bo trich cua P0, xem kaggle k_feat/run.py): Gustking xlsr deepfake,
feature extractor (do_normalize) -> hidden_states[12] -> @ _pca64.W -> float16 (T, 64). Khop .npy cua P0 sau khi tru
trung binh theo tep (mo hinh P5 hoc tren z - mean(z)). CPU duoc (it tep).
  HF_HOME=... OMP_NUM_THREADS=4 .venv/bin/python experts/P5/du_lieu/trich_xlsr.py data_labels/v6/<bo>/manifest.json"""
import json, os, sys
import numpy as np, soundfile as sf, torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
OUT = os.path.join(V4, "xlsr_frames_p5")
name = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
fe = AutoFeatureExtractor.from_pretrained(name); m = Wav2Vec2Model.from_pretrained(name).eval()
W = torch.tensor(np.load(os.path.join(V4, "xlsr_frames", "_pca64.npz"))["W"], dtype=torch.float32)
os.makedirs(OUT, exist_ok=True)
M = json.load(open(sys.argv[1], encoding="utf-8"))
for k, e in enumerate(M):
    p = os.path.join(OUT, e["id"] + ".npy")
    if os.path.exists(p):
        continue
    y, sr = sf.read(os.path.normpath(os.path.join(V4, e["wav"])), dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    assert sr == 16000
    with torch.inference_mode():
        h = m(fe(y, sampling_rate=16000, return_tensors="pt").input_values, output_hidden_states=True).hidden_states[12][0]
    np.save(p, (h @ W).numpy().astype(np.float16))
    if (k + 1) % 50 == 0:
        print(k + 1, "/", len(M), flush=True)
print("xong", len(M))
