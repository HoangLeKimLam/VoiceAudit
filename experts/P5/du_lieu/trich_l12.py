# -*- coding: utf-8 -*-
"""P5 · trich Gustking LOP 12 chieu PCA64 (h12 @ W cua P0, CHUA tru TB, float16) cho tep cua mot manifest con thieu - DUNG cach
Kaggle va-p5-kl12 (khuc 32 s, feature extractor do_normalize). Ra data_labels/realistic_v4/xlsr_l12pca_p5/<id>.npy (bo qua tep da co).
Truoc khi trich: tinh lai 5 tep DA CO (tu Kaggle) va in sai so tuong doi sau tru TB theo tep -> phai ~0.
  CUDA_VISIBLE_DEVICES=0 HF_HOME=... .venv_gpu/bin/python experts/P5/du_lieu/trich_l12.py <manifest.json> [<manifest.json> ...]"""
import json, os, sys, time
import numpy as np, soundfile as sf, torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
V4 = os.path.join(BASE, "data_labels", "realistic_v4"); OUT = os.path.join(V4, "xlsr_l12pca_p5")
name = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
dev = "cuda" if torch.cuda.is_available() else "cpu"
fe = AutoFeatureExtractor.from_pretrained(name); m = Wav2Vec2Model.from_pretrained(name)
m.encoder.layers = m.encoder.layers[:13]; m = m.eval().to(dev)
W = torch.from_numpy(np.load(os.path.join(V4, "xlsr_frames", "_pca64.npz"))["W"]).to(dev)
CH = 32 * 16000


def pj(wav: str) -> np.ndarray:
    y, sr = sf.read(os.path.normpath(os.path.join(V4, wav)), dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    assert sr == 16000, (wav, sr)
    out = []
    for a in range(0, max(1, len(y)), CH):
        seg = y[a:a + CH]
        if len(seg) < 400:
            continue
        x = fe(seg, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        with torch.inference_mode():
            out.append(m(x, output_hidden_states=True).hidden_states[12][0].float())
    return (torch.cat(out) @ W).cpu().numpy()


ref = json.load(open(os.path.join(BASE, "data_labels", "v6", "p5_voc_doan", "manifest.json"), encoding="utf-8"))[:5]
for e in ref:
    a = np.load(os.path.join(OUT, e["id"] + ".npy")).astype(np.float64); b = pj(e["wav"]).astype(np.float64)
    T = min(len(a), len(b)); a = a[:T] - a[:T].mean(0); b = b[:T] - b[:T].mean(0)
    print("kiem", e["id"], "sai so", round(float(np.linalg.norm(a - b) / np.linalg.norm(a)), 5), flush=True)
t0 = time.time(); n = 0
for mf in sys.argv[1:]:
    for e in json.load(open(mf, encoding="utf-8")):
        p = os.path.join(OUT, e["id"] + ".npy")
        if os.path.exists(p):
            continue
        np.save(p, pj(e["wav"]).astype(np.float16)); n += 1
print("XONG trich", n, "tep", round(time.time() - t0), "s", flush=True)
