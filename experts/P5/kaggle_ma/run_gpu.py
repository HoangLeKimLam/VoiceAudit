# Trich Gustking lop 4 (du 1024 chieu, float16) tren GPU may chu, cung cong thuc k_l4/run.py (ban 2).
# B = thu muc co list.json + wav/; OUTW/feats/<id>.npy. Bo qua tep da co (chay tiep duoc).
import json, os, sys, time
import numpy as np, soundfile as sf, torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model
B = os.environ.get("B", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), "kaggle") + "/l4b_stage")
O = os.environ.get("OUTW", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), "kaggle") + "/out_l4b") + "/feats"
os.makedirs(O, exist_ok=True)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
name, LAYER = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", 4
fe = AutoFeatureExtractor.from_pretrained(name)
m = Wav2Vec2Model.from_pretrained(name)
m.encoder.layers = m.encoder.layers[:LAYER + 1]
m = m.eval().cuda()
if os.environ.get("MANS"):                       # doc thang manifest (duong wav tuong doi realistic_v4)
    V4 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "data_labels", "realistic_v4")
    L = {"items": [{"id": e["id"], "p": os.path.normpath(os.path.join(V4, e["wav"]))}
                   for mp in os.environ["MANS"].split(",") for e in json.load(open(mp))]}
else:
    L = json.load(open(f"{B}/list.json"))
t0 = time.time(); bad = []
CHUNK, OVL = 16.0, 2.0                               # 29/11: tep dai -> khuc 16 s chong 2 s (nhu san pham), giu phan giua moi khuc


def n_frames(n):
    for k, s_ in ((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)): n = (n - k) // s_ + 1
    return n


def feat(y):
    def one(z):
        x = fe(z, sampling_rate=16000, return_tensors="pt").input_values.cuda()
        with torch.inference_mode():
            return m(x, output_hidden_states=True).hidden_states[LAYER][0].float().cpu().numpy()
    if len(y) <= 20 * 16000:
        return one(y)
    T = n_frames(len(y)); H = np.zeros((T, 1024), np.float32); hop = CHUNK - OVL; k = 0
    while True:
        a = k * hop; z = y[int(a * 16000):int((a + CHUNK) * 16000)]
        h = one(z); last = a + CHUNK >= len(y) / 16000
        lo = 0.0 if k == 0 else OVL / 2; hi = (len(z) / 16000) if last else CHUNK - OVL / 2
        f0, f1 = int(round(lo * 50)), min(len(h), int(round(hi * 50)))
        g0 = int(round((a + lo) * 50)); n = max(0, min(f1 - f0, T - g0))
        H[g0:g0 + n] = h[f0:f0 + n]
        if last: break
        k += 1
    return H
for k, it in enumerate(L["items"]):
    out = f"{O}/{it['id']}.npy"
    if os.path.exists(out): continue
    try:
        p = it.get("p") or f"{B}/wav/{it['id']}.{it['f']}"
        y = np.load(p).astype(np.float32) if p.endswith(".npy") else sf.read(p, dtype="float32")[0]
        y = y.mean(1) if y.ndim > 1 else y
        np.save(out, feat(y).astype(np.float16))
    except Exception as e:
        bad.append([it["id"], repr(e)[:200]])
    if (k + 1) % 500 == 0: print(k + 1, "/", len(L["items"]), round(time.time() - t0), "s", flush=True)
json.dump({"n": len(L["items"]), "bad": bad, "sec": round(time.time() - t0)}, open(os.path.dirname(O) + "/summary.json", "w"))
print("XONG", len(L["items"]) - len(bad), "ok", len(bad), "loi", round(time.time() - t0), "s", flush=True)
