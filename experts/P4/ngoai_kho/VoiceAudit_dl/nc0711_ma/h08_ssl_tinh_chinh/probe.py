# h08 tham do: thong tin moi noi XOA con lai o tang nao cua XLS-R (Gustking, 12 tang dau nhu san pham) khi sach / vang03 / noi khop?
# Cua so 1,6 s quanh moc xoa that (duong) vs quanh cho ngung tu nhien nang luong thap trong tep that (am). Probe tuyen tinh
# (scale -> PCA32 -> logistic) GroupKFold theo nguoi noi. CPU, OMP 2. Chi doc du lieu; ghi vao thu muc nay.
import json, os, pickle, sys, time
import numpy as np, soundfile as sf, torch, librosa
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)
R = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.dirname(os.path.abspath(__file__))
V6 = f"{R}/data_labels/v6"
SR, W = 16000, 1.6
rng = np.random.default_rng(0)
N_X, N_R, N_K = 30, 60, 40     # xoa moi loai (xoa_loi, xoa_loi_ky), that, xoa noi khop


def joints_xoa(meta):
    return [e["joint"] for e in meta["edits"] if e.get("op", "").startswith("xoa") and e.get("joint") is not None]


def pause_point(x):
    """cho ngung tu nhien: cuc tieu RMS (20 ms) thap hon trung vi >= 6 dB, co tieng noi hai ben trong 100-400 ms."""
    rms = librosa.feature.rms(y=x, frame_length=640, hop_length=320, center=False)[0]
    db = 20 * np.log10(rms + 1e-6)
    med, hi = np.median(db), np.percentile(db, 60)
    c = [k for k in range(40, len(db) - 40) if db[k] == db[k - 5:k + 6].min() and db[k] < med - 6
         and db[k - 20:k - 5].max() > hi and db[k + 5:k + 21].max() > hi]
    return (rng.choice(c) * 320 + 320) / SR if c else None


def db_rel(x, t):
    rms = librosa.feature.rms(y=x, frame_length=640, hop_length=320, center=False)[0]
    db = 20 * np.log10(rms + 1e-6)
    k = int(np.clip(round(t * SR / 320 - 1), 0, len(db) - 1))
    return float(db[k] - np.median(db))


# ---- chon mau ----
dk = [e for e in json.load(open(f"{V6}/p4_dieukien/manifest.json")) if e["meta"]["cond"]["truc"] == "vang" and e["meta"]["cond"]["gia_tri"] == 0.3
      and "vss" not in str(e["meta"].get("source", "")).lower() and not e["meta"].get("lockbox")]
sel = []
for kind, n in (("xoa_loi", N_X), ("xoa_loi_ky", N_X), ("nguyen_ban", N_R)):
    for lang in ("vi", "en"):
        c = [e for e in dk if e["kind"] == kind and e["meta"]["lang"] == lang]
        sel += [c[i] for i in rng.permutation(len(c))[:n // 2]]
xk = [e for e in json.load(open(f"{V6}/p4_xoakhop_mophong/manifest.json")) if e["kind"] == "xoa_loi" and not e["meta"].get("lockbox")]
xsel = []
for lang in ("vi", "en"):
    c = [e for e in xk if e["meta"]["lang"] == lang]
    xsel += [c[i] for i in rng.permutation(len(c))[:N_K // 2]]

# windows: (cond, wav, t_center, label, kind, person, lang, id_for_v2a)
wins, info = [], []
for e in sel:
    m = e["meta"]
    gw, vw = e["_wav"], os.path.normpath(f"{R}/data_labels/realistic_v4/{e['wav']}")
    xg, _ = sf.read(gw, dtype="float32")
    if e["kind"] == "nguyen_ban":
        t = pause_point(xg)
        if t is None:
            continue
        ts, lab = [t], 0
    else:
        ts, lab = joints_xoa(m)[:1], 1
        if not ts:
            continue
    for t in ts:
        info.append((e["kind"], db_rel(xg, t)))
        for cond, w, vid in (("goc", gw, e["src"]), ("vang03", vw, e["id"])):
            wins.append((cond, w, t, lab, e["kind"], m["person"], m["lang"], vid))
for e in xsel:
    m = e["meta"]
    w = os.path.normpath(f"{R}/data_labels/realistic_v4/{e['wav']}")
    for t in joints_xoa(m)[:1]:
        xg, _ = sf.read(w, dtype="float32")
        info.append(("xoakhop", db_rel(xg, t)))
        wins.append(("xoakhop", w, t, 1, "xoakhop", m["person"], m["lang"], None))
print(len(wins), "cua so", flush=True)
for k in ("xoa_loi", "xoa_loi_ky", "nguyen_ban", "xoakhop"):
    v = [d for kk, d in info if kk == k]
    print(f"  dB tai moc so trung vi tep: {k} n={len(v)} trung vi {np.median(v):.1f} dB", flush=True)

# ---- dac trung ----
from transformers import Wav2Vec2Model
mdl = Wav2Vec2Model.from_pretrained("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification",
                                    cache_dir=os.environ["HF_HOME"] + "/hub").eval()
mdl.encoder.layers = mdl.encoder.layers[:12]
LAY = ("cnn", "L0", "L1", "L3", "L6", "L9", "L12")
NS = int(W * SR)


def crop(w, t):
    x, sr = sf.read(w, dtype="float32")
    assert sr == SR
    x = x.mean(1) if x.ndim > 1 else x
    s0 = int(np.clip(round((t - W / 2) * SR / 320) * 320, 0, max(len(x) - NS, 0)))
    seg = np.pad(x[s0:s0 + NS], (0, max(0, NS - len(x[s0:s0 + NS]))))
    k = int(round((t - s0 / SR - 0.0125) / 0.02))
    return (seg - seg.mean()) / (seg.std() + 1e-7), seg, k, s0


def contrast(H, k):
    """[mean phai 5 khung - mean trai 5 khung, tam 3 khung - nen +-10 khung] va buoc nhay cosine trai/phai (vo huong)."""
    T = len(H)
    k = int(np.clip(k, 10, T - 11))
    L, Rr = H[k - 5:k].mean(0), H[k + 1:k + 6].mean(0)
    c = H[k - 1:k + 2].mean(0) - H[k - 10:k + 11].mean(0)
    cos = 1 - float(L @ Rr / (np.linalg.norm(L) * np.linalg.norm(Rr) + 1e-8))
    return np.r_[Rr - L, c], cos


F = {l: [] for l in LAY + ("mel",)}
J = {l: [] for l in LAY + ("mel",)}
t0 = time.time()
B = 8
for b in range(0, len(wins), B):
    bt = [crop(w[1], w[2]) for w in wins[b:b + B]]
    with torch.inference_mode():
        o = mdl(torch.tensor(np.stack([c[0] for c in bt])), output_hidden_states=True)
    for j, (xn, seg, k, s0) in enumerate(bt):
        hs = {"cnn": o.extract_features[j].numpy(), **{f"L{i}": o.hidden_states[i][j].numpy() for i in (0, 1, 3, 6, 9, 12)}}
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=seg, sr=SR, n_fft=640, hop_length=320, n_mels=64, center=False)).T
        hs["mel"] = mel
        for l, H in hs.items():
            f, c = contrast(H, k)
            F[l].append(f); J[l].append(c)
    if b % 80 == 0:
        print(f"  {b + len(bt)}/{len(wins)} {time.time() - t0:.0f}s", flush=True)

cond = np.array([w[0] for w in wins]); y = np.array([w[3] for w in wins]); grp = np.array([w[5] for w in wins])
kind = np.array([w[4] for w in wins])
pickle.dump({"wins": wins, "F": F, "J": J}, open(f"{OUT}/feats.pkl", "wb"))

# v2a (L12 PCA64 dong bang + dau hoc co tang cuong, OOF) tai cung cua so: max cot xoa +-3 khung
v2a = {**pickle.load(open(f"{R}/experts/P4/oof/bien_v2a.pkl", "rb")), **pickle.load(open(f"{R}/experts/P4/oof/bien_v2a_p4_dieukien.pkl", "rb")),
       **pickle.load(open(f"{R}/experts/P4/oof/bien_v2a_p4_xoakhop_mophong.pkl", "rb"))}
sv = []
for w in wins:
    key = w[7] if w[7] else os.path.basename(w[1])[:-4]
    p = v2a.get(key)
    if p is None:
        sv.append(np.nan); continue
    k = int(round((w[2] - 0.0125) / 0.02))
    sv.append(float(np.max(p[max(k - 3, 0):k + 4, 1])))
sv = np.array(sv)


def auc(yy, ss):
    ok = ~np.isnan(ss)
    return roc_auc_score(yy[ok], ss[ok]) if len(set(yy[ok])) == 2 else np.nan


def cv_scores(X, tr_mask, te_mask):
    """GroupKFold theo nguoi tren tap goc/vang (cung id ca hai cond -> cung nhom). Diem du doan cho cac cua so te_mask (nguoi khong trong tap hoc)."""
    out = np.full(len(y), np.nan)
    persons = np.unique(grp)
    gkf = GroupKFold(5)
    for _, tep in gkf.split(persons, groups=persons):
        tp = set(persons[tep])
        trm = tr_mask & ~np.isin(grp, list(tp))
        tem = te_mask & np.isin(grp, list(tp))
        if tem.sum() == 0:
            continue
        clf = make_pipeline(StandardScaler(), PCA(32, random_state=0), LogisticRegression(C=0.05, max_iter=2000))
        clf.fit(X[trm], y[trm])
        out[tem] = clf.decision_function(X[tem])
    return out


neg_g, neg_v = (cond == "goc") & (y == 0), (cond == "vang03") & (y == 0)
rows = []
for l in LAY + ("mel",):
    X = np.array(F[l]); jj = np.array(J[l])
    g, v = cond == "goc", cond == "vang03"
    s_gg = cv_scores(X, g, g)                     # hoc goc, cham goc
    s_gv = cv_scores(X, g, v)                     # hoc goc, cham vang03
    s_vv = cv_scores(X, v, v)                     # hoc vang, cham vang
    s_av = cv_scores(X, g | v, v)                 # hoc goc+vang (tang cuong), cham vang
    s_ag = cv_scores(X, g | v, g)                 # hoc goc+vang, cham goc
    xkm = cond == "xoakhop"
    s_xk = cv_scores(X, g, xkm | neg_g)          # hoc goc (xoa bo sinh nhom), cham noi khop vs am goc, nguoi khong trong tap hoc
    y_xk = y[xkm | neg_g]; s_xk = s_xk[xkm | neg_g]
    ky = lambda s, c: auc(y[(cond == c) & ((kind == "xoa_loi_ky") | (y == 0))], s[(cond == c) & ((kind == "xoa_loi_ky") | (y == 0))])
    rows.append((l, auc(y[g], s_gg), ky(s_gg, "goc"), auc(y[v], s_gv), auc(y[v], s_vv), auc(y[v], s_av), auc(y[g], s_ag),
                 auc(y_xk, s_xk), auc(y[g], jj[g]), auc(y[v], jj[v])))
g, v = cond == "goc", cond == "vang03"
xkm = cond == "xoakhop"
rows.append(("v2a (L12pca64+dau hoc, aug, OOF)", auc(y[g], sv[g]), auc(y[g & ((kind == "xoa_loi_ky") | (y == 0))], sv[g & ((kind == "xoa_loi_ky") | (y == 0))]),
             auc(y[v], sv[v]), np.nan, np.nan, np.nan, auc(np.r_[np.ones(xkm.sum()), np.zeros(neg_g.sum())], np.r_[sv[xkm], sv[neg_g]]), np.nan, np.nan))
hdr = "| dac trung | goc→goc | goc→goc (chi xoa_ky) | goc→vang03 | vang→vang | goc+vang→vang | goc+vang→goc | goc→noi khop | buoc nhay cos goc | buoc nhay cos vang |"
L = [f"# h08 tham do — AUC cua so moc xoa vs cho ngung tu nhien (n duong/am moi cond: {int(((cond=='goc')&(y==1)).sum())}/{int(neg_g.sum())}; noi khop {int(xkm.sum())})", "",
     hdr, "|" + "---|" * 10]
for r in rows:
    L.append("| " + r[0] + " | " + " | ".join("—" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x:.3f}" for x in r[1:]) + " |")
L.append(f"\nthoi gian dac trung {time.time() - t0:.0f} s")
open(f"{OUT}/KET_QUA.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
