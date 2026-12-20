"""h09 tham do B: tang hai 'manh' tai ung vien = trang thai an XLS-R DAY DU (1024 chieu, tang 2..12, cua so 2 s, int8)
co them thong tin ngoai verify_v1 (HGB 44 dac trung, dung PCA64 L12) khong? natvi/naten goc, ung vien fuse1 (cache verify_feats),
duong = moc that (<=100 ms), am = ung vien tren TEP THAT (phia vu oan). CV 5 fold theo fold nguoi noi."""
import os, sys, time, pickle, json
import numpy as np, torch, soundfile as sf
torch.set_num_threads(2)
REPO = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from experts.P4 import common as C
TMAX = float(os.environ.get("TMAX", 260))
rng = np.random.default_rng(0)
F = pickle.load(open(f"{REPO}/experts/P4/cache/verify_feats.pkl", "rb"))
O = pickle.load(open(f"{REPO}/experts/P4/verify_v1/oof_verify_v1.pkl", "rb"))
it = C.items_nat()
rows = []
for i, o in F.items():
    v = it.get(i)
    if v is None or not v.get("wav") or i not in O:
        continue
    for t, c, y in zip(o["t"], o["c"], o["y"]):
        if y == 1 or v["real"]:
            rows.append((i, int(t), int(c), int(y), v["fold"], v["meta"]["lang"], v["kind"], bool(v["real"])))
rows = np.array(rows, dtype=object)
pick = []
for c, npos in ((1, 130), (0, 70)):
    for y in (1, 0):
        idx = np.where((rows[:, 2] == c) & (rows[:, 3] == y))[0]
        pick += list(rng.choice(idx, min(npos, len(idx)), replace=False))
rng.shuffle(pick)
print("ung vien chon", len(pick), "tong co", len(rows), flush=True)
from transformers import AutoModelForAudioClassification
xl = AutoModelForAudioClassification.from_pretrained("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", cache_dir="/data/work/longvnm/local/VoiceAudit_dl/.cache/hf/hub").wav2vec2.eval()
xl.encoder.layers = xl.encoder.layers[:12]
xl = torch.quantization.quantize_dynamic(xl, {torch.nn.Linear}, dtype=torch.qint8)
LAY = (2, 4, 6, 8, 10, 12)
recs, t0, tx = [], time.time(), []
for j in pick:
    i, t, c, y, fold, lang, kind, real = rows[j]
    x, sr = sf.read(it[i]["wav"], dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    cs = t * 320 + 200
    s0 = int(min(max(0, cs - 16000), max(0, len(x) - 32000)))
    w = x[s0:s0 + 32000]
    w = (w - w.mean()) / (w.std() + 1e-7)
    ta = time.perf_counter()
    with torch.no_grad():
        hs = xl(torch.from_numpy(w)[None], output_hidden_states=True).hidden_states
    tx.append(time.perf_counter() - ta)
    T = hs[0].shape[1]
    k = int(np.clip(round((cs - s0 - 200) / 320), 13, T - 14))
    f, vec = [], []
    for L in LAY:
        h = hs[L][0].numpy()
        a, b = h[k - 11:k - 1].mean(0), h[k + 2:k + 12].mean(0)
        d = np.linalg.norm(np.diff(h, axis=0), axis=1)
        f += [1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-9),
              d[k - 2:k + 2].max() / (np.median(d) + 1e-9)]
        if L in (4, 8, 12):
            vec.append(np.abs(a - b).astype(np.float16))
    z = C.frames(i)
    kz = int(np.clip(t, 11, len(z) - 13))
    za, zb = z[kz - 10:kz].mean(0), z[kz + 2:kz + 12].mean(0)
    dz = np.linalg.norm(np.diff(z, axis=0), axis=1)
    fz = [1 - za @ zb / (np.linalg.norm(za) * np.linalg.norm(zb) + 1e-9), np.linalg.norm(za - zb) / (np.linalg.norm(za) + np.linalg.norm(zb) + 1e-9),
          dz[max(0, kz - 2):kz + 2].max() / (np.median(dz) + 1e-9)]
    recs.append(dict(i=i, t=t, c=c, y=y, fold=fold, lang=lang, kind=kind, real=real, pv=float(O[i][t, c]), f=np.array(f, np.float32),
                     fz=np.array(fz, np.float32), vec=np.concatenate(vec)))
    if time.time() - t0 > TMAX:
        break
print(f"xong {len(recs)} cua so trong {time.time()-t0:.0f}s; XLS-R L12 int8 2 s/cua so: trung vi {np.median(tx):.3f}s", flush=True)
pickle.dump(recs, open(f"{OUT}/probe_recs.pkl", "wb"))
