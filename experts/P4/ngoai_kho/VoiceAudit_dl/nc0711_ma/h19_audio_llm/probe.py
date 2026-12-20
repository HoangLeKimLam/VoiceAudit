# Tham do h19: Whisper-small encoder (13 tang) tai moc noi that (p4_xoakhop_mophong, moc dau tien)
# so voi CUNG vi tri tren tep goc nguyen_ban (cung ngu canh trai). So voi XLS-R L12 PCA64 va verify_v1.
import json, os, pickle, sys, time
import numpy as np, soundfile as sf, torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

torch.set_num_threads(2)
R = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.join(R, "data_labels/realistic_v4")
FR = os.path.join(V4, "xlsr_frames")
BO = sys.argv[1] if len(sys.argv) > 1 else "p4_xoakhop_mophong"
NMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9

nat = {}
for s in ("natvi", "naten"):
    for e in json.load(open(f"{R}/data_labels/v6/{s}/manifest.json")):
        nat[e["id"]] = e
man = json.load(open(f"{R}/data_labels/v6/{BO}/manifest.json"))
assert not any(e["meta"].get("lockbox") for e in man)
oof_e = pickle.load(open(f"{R}/experts/P4/oof/fcombo_{BO}.pkl", "rb"))
oof_o = pickle.load(open(f"{R}/experts/P4/verify_v1/oof_verify_v1.pkl", "rb"))

from transformers import WhisperFeatureExtractor, WhisperModel
os.environ.setdefault("HF_HOME", "/data/work/longvnm/local/VoiceAudit_dl/.cache/hf")
fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small", local_files_only=True)
enc = WhisperModel.from_pretrained("openai/whisper-small", local_files_only=True).encoder.eval()
W = 1.2; NF = int(round(W * 50))                       # 1,2 s -> 60 khung encoder (20 ms)
emb = torch.nn.Embedding(NF, enc.embed_positions.weight.shape[1])
emb.weight.data = enc.embed_positions.weight.data[:NF].clone()
enc.embed_positions = emb; enc.config.max_source_positions = NF


def wav(rel):
    x, sr = sf.read(os.path.normpath(os.path.join(V4, rel)), dtype="float32")
    assert sr == 16000
    return x if x.ndim == 1 else x.mean(1)


def cut(x, t):
    a = int(round((t - W / 2) * 16000)); n = int(W * 16000)
    seg = np.zeros(n, np.float32); lo, hi = max(a, 0), min(a + n, len(x))
    seg[lo - a:hi - a] = x[lo:hi]
    return seg


def stats(H, c):
    """H (T,d); c = khung tam. jump: 1-cos(mean trai 200 ms, mean phai 200 ms); trace: max 1-cos ke nhau quanh c tru trung vi cua so."""
    H = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-8)
    L, Rr = H[max(c - 10, 0):c - 1].mean(0), H[c + 1:c + 10].mean(0)
    j = 1 - L @ Rr / (np.linalg.norm(L) * np.linalg.norm(Rr) + 1e-8)
    adj = 1 - (H[1:] * H[:-1]).sum(1)
    tr = adj[max(c - 5, 0):c + 5].max() - np.median(adj)
    return j, tr


tt = []
def whisper_feats(seg):
    f = fe(seg, sampling_rate=16000, return_tensors="pt", padding="longest").input_features[:, :, :2 * NF]
    t0 = time.time()
    with torch.no_grad():
        o = enc(f, output_hidden_states=True)
    tt.append(time.time() - t0)
    return np.concatenate([stats(h[0].numpy(), NF // 2) for h in o.hidden_states])   # 13 tang x 2


def xlsr_feats(i, t):
    F = np.load(os.path.join(FR, i + ".npy")).astype(np.float32)
    c = int(round(t / 0.02))
    return np.array(stats(F[max(c - 50, 0):c + 50], min(c, 50)))


def v1(o, t):
    c = int(round(t / 0.02)); s = np.asarray(o, np.float32)[max(c - 12, 0):c + 13]
    return float(s.max()) if len(s) else 0.0


rows = []
t_start = time.time()
rng = np.random.default_rng(0)
en = [e for e in man if e["meta"]["lang"] == "en"]; rng.shuffle(en)
sel = [e for e in man if e["meta"]["lang"] == "vi"] + en[:75]
for e in sel[:NMAX]:
    m = e["meta"]; ed = m["edits"][0]
    t = ed["joint"] if ed["op"].startswith("xoa") else ed["start"]
    h = nat.get(m["host_file"])
    if h is None or e["id"] not in oof_e or h["id"] not in oof_o:
        continue
    if not (W / 2 <= t <= min(len(wav(h["wav"])), len(wav(e["wav"]))) / 16000 - W / 2):
        continue
    for lab, ii, w, o in ((1, e["id"], e["wav"], oof_e[e["id"]]), (0, h["id"], h["wav"], oof_o[h["id"]])):
        rows.append(dict(y=lab, id=ii, op=ed["op"], lang=m["lang"], person=m["person"], pair=e["id"],
                         fade=ed.get("fade_ms"), wh=whisper_feats(cut(wav(w), t)).tolist(),
                         xl=xlsr_feats(ii, t).tolist(), v1x=v1(np.asarray(o)[:, 1], t), v1g=v1(np.asarray(o)[:, 0], t)))
    if len(rows) % 100 == 0:
        print(len(rows), f"{time.time() - t_start:.0f}s", flush=True)

json.dump(rows, open(f"{OUT}/rows_{BO}.json", "w"))
print("n", len(rows), "whisper-small enc", W, "s: mean", np.mean(tt[1:]), "median", np.median(tt), "s/cua so (2 luong)")
