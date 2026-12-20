# quet mu bang nhung CAM++: cua so 1 s buoc 0,25 s; diem cua so = 1 - cos(e_k, tam cac cua so cach > 1,5 s); diem tep = max.
import pickle, os, time, numpy as np, soundfile as sf, librosa, sherpa_onnx
from sklearn.metrics import roc_auc_score

OUT = os.path.dirname(os.path.abspath(__file__))
V4 = "/data/work/longvnm/local/VoiceAudit_longvnm/data_labels/realistic_v4"
SR, W, H, EX = 16000, 1.0, 0.25, 1.5
EXT = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=f"{OUT}/models/campplus.onnx", num_threads=2))
R = [r for r in pickle.load(open(f"{OUT}/res.pkl", "rb")) if r["cond"] == "goc"]
d = lambda r: r["seg"][1] - r["seg"][0]  # noqa: E731
rng = np.random.default_rng(1)
pick = lambda L, n: [L[i] for i in rng.permutation(len(L))[:n]]  # noqa: E731
J = [r for r in R if r["g"] == "nat_khac" and d(r) >= 1] + pick([r for r in R if r["g"] == "nat_cung" and d(r) >= 1], 30) \
    + [r for r in R if r["g"] == "kn" and d(r) >= 1] + pick([r for r in R if r["g"] == "neg" and r["lang"] == "vi"], 60) \
    + pick([r for r in R if r["g"] == "neg" and r["lang"] == "en"], 60)
man = {}
import json
for s in ("natvi", "naten", "p4_khacnguoi_mophong"):
    for e in json.load(open(f"/data/work/longvnm/local/VoiceAudit_longvnm/data_labels/v6/{s}/manifest.json", encoding="utf-8")):
        man[e["id"]] = e["wav"]


def emb(x):
    st = EXT.create_stream(); st.accept_waveform(SR, x); st.input_finished()
    v = np.array(EXT.compute(st)); return v / (np.linalg.norm(v) + 1e-9)


t0, nsec, out = time.time(), 0.0, []
for r in J:
    x, sr = sf.read(os.path.normpath(os.path.join(V4, man[r["id"]])), dtype="float32", always_2d=True); x = x.mean(1)
    if sr != SR: x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    nsec += len(x) / SR
    st = np.arange(0, max(len(x) / SR - W, 0) + 1e-9, H)
    E = np.stack([emb(x[int(s * SR):int((s + W) * SR)]) for s in st]); c = st + W / 2
    sc = np.zeros(len(st))
    for k in range(len(st)):
        far = np.abs(c - c[k]) > EX
        if far.sum() < 2: continue
        m = E[far].mean(0); sc[k] = 1 - E[k] @ m / (np.linalg.norm(m) + 1e-9)
    k = int(sc.argmax())
    out.append(dict(r=r, s=float(sc.max()), loc=r["seg"][0] - 0.5 <= c[k] <= r["seg"][1] + 0.5))
dt = time.time() - t0
print(f"{len(J)} tep, {nsec:.0f} s am thanh, {dt:.0f} s CPU (2 luong) -> RTF quet {dt / nsec:.3f}")
for g in ("nat_khac", "nat_cung", "kn"):
    for lang in ("vi", "en"):
        p = [o for o in out if o["r"]["g"] == g and o["r"]["lang"] == lang]; n = np.array([o["s"] for o in out if o["r"]["g"] == "neg" and o["r"]["lang"] == lang])
        if len(p) < 5: continue
        ps = np.array([o["s"] for o in p])
        print(f"{g} {lang} (doan >= 1 s): n {len(p)}/{len(n)} AUC tep {roc_auc_score(np.r_[np.ones(len(ps)), np.zeros(len(n))], np.r_[ps, n]):.2f} "
              f"TPR@5% {100 * (ps > np.quantile(n, .95)).mean():.0f} % TPR@max-am {100 * (ps > n.max()).mean():.0f} %, argmax trong doan±0,5 s {100 * np.mean([o['loc'] for o in p]):.0f} %")
pickle.dump(out, open(f"{OUT}/quet_mu.pkl", "wb"))
