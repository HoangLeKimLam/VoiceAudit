# h08 tham do 2: them am "khop nang luong" (khung giua loi, dB so trung vi tep trong [-6, 0] nhu moc xoa bo sinh nhom) de go nhieu
# "moc o giua loi vs cho ngung". Dung lai feats.pkl cua probe.py; chay lai phan tich cho 2 tap am. CPU, OMP 2.
import os, pickle, time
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
SR, W = 16000, 1.6
NS = int(W * SR)
rng = np.random.default_rng(1)
d = pickle.load(open(f"{OUT}/feats.pkl", "rb"))
wins, F, J = d["wins"], d["F"], d["J"]
LAY = list(F)

# am moi: moi cap (goc, vang03) cua tep that -> mot diem giua loi
neg = [w for w in wins if w[3] == 0]
pairs = {}
for w in neg:
    pairs.setdefault((w[5], w[2]), []).append(w)
new = []
for (_, t_old), ws in pairs.items():
    g = [w for w in ws if w[0] == "goc"]; v = [w for w in ws if w[0] == "vang03"]
    if not g or not v:
        continue
    x, _ = sf.read(g[0][1], dtype="float32")
    rms = librosa.feature.rms(y=x, frame_length=640, hop_length=320, center=False)[0]
    db = 20 * np.log10(rms + 1e-6) - np.median(20 * np.log10(rms + 1e-6))
    ks = [k for k in range(40, len(db) - 40) if -6 <= db[k] <= 0 and abs((k * 320 + 320) / SR - t_old) > 0.3]
    if not ks:
        continue
    t = (rng.choice(ks) * 320 + 320) / SR
    for w in (g[0], v[0]):
        new.append((w[0], w[1], t, 0, "giua_loi", w[5], w[6], w[7]))
print(len(new), "cua so am giua loi", flush=True)

from transformers import Wav2Vec2Model
mdl = Wav2Vec2Model.from_pretrained("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", cache_dir=os.environ["HF_HOME"] + "/hub").eval()
mdl.encoder.layers = mdl.encoder.layers[:12]


def crop(w, t):
    x, sr = sf.read(w, dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    s0 = int(np.clip(round((t - W / 2) * SR / 320) * 320, 0, max(len(x) - NS, 0)))
    seg = np.pad(x[s0:s0 + NS], (0, max(0, NS - len(x[s0:s0 + NS]))))
    k = int(round((t - s0 / SR - 0.0125) / 0.02))
    return (seg - seg.mean()) / (seg.std() + 1e-7), seg, k


def contrast(H, k):
    T = len(H); k = int(np.clip(k, 10, T - 11))
    L, Rr = H[k - 5:k].mean(0), H[k + 1:k + 6].mean(0)
    c = H[k - 1:k + 2].mean(0) - H[k - 10:k + 11].mean(0)
    return np.r_[Rr - L, c], 1 - float(L @ Rr / (np.linalg.norm(L) * np.linalg.norm(Rr) + 1e-8))


t0 = time.time()
for b in range(0, len(new), 8):
    bt = [crop(w[1], w[2]) for w in new[b:b + 8]]
    with torch.inference_mode():
        o = mdl(torch.tensor(np.stack([c[0] for c in bt])), output_hidden_states=True)
    for j, (xn, seg, k) in enumerate(bt):
        hs = {"cnn": o.extract_features[j].numpy(), **{f"L{i}": o.hidden_states[i][j].numpy() for i in (0, 1, 3, 6, 9, 12)}}
        hs["mel"] = librosa.power_to_db(librosa.feature.melspectrogram(y=seg, sr=SR, n_fft=640, hop_length=320, n_mels=64, center=False)).T
        for l, H in hs.items():
            f, c = contrast(H, k); F[l].append(f); J[l].append(c)
print(f"dac trung {time.time() - t0:.0f}s", flush=True)
wins = wins + new
pickle.dump({"wins": wins, "F": F, "J": J}, open(f"{OUT}/feats2.pkl", "wb"))

cond = np.array([w[0] for w in wins]); y = np.array([w[3] for w in wins]); grp = np.array([w[5] for w in wins]); kind = np.array([w[4] for w in wins])
lang = np.array([w[6] for w in wins])
v2a = {**pickle.load(open(f"{R}/experts/P4/oof/bien_v2a.pkl", "rb")), **pickle.load(open(f"{R}/experts/P4/oof/bien_v2a_p4_dieukien.pkl", "rb")),
       **pickle.load(open(f"{R}/experts/P4/oof/bien_v2a_p4_xoakhop_mophong.pkl", "rb"))}
sv = []
for w in wins:
    p = v2a.get(w[7] if w[7] else os.path.basename(w[1])[:-4])
    k = int(round((w[2] - 0.0125) / 0.02))
    sv.append(np.nan if p is None else float(np.max(p[max(k - 3, 0):k + 4, 1])))
sv = np.array(sv)


def auc(yy, ss):
    ok = ~np.isnan(ss)
    return roc_auc_score(yy[ok], ss[ok]) if len(set(yy[ok])) == 2 else np.nan


def cv(X, use, trm0, tem0):
    out = np.full(len(y), np.nan)
    persons = np.unique(grp)
    for _, tep in GroupKFold(5).split(persons, groups=persons):
        tp = np.isin(grp, persons[tep])
        trm, tem = trm0 & use & ~tp, tem0 & use & tp
        if tem.sum() == 0:
            continue
        clf = make_pipeline(StandardScaler(), PCA(32, random_state=0), LogisticRegression(C=0.05, max_iter=2000)).fit(X[trm], y[trm])
        out[tem] = clf.decision_function(X[tem])
    return out


def bang(negkind, title):
    use = (y == 1) | (kind == negkind)
    g, v, xk = (cond == "goc") & use, (cond == "vang03") & use, cond == "xoakhop"
    ng = g & (y == 0)
    rows = []
    for l in LAY + ["v2a"]:
        if l == "v2a":
            s = sv
            r = [auc(y[g], s[g]), auc(y[g & ((kind == "xoa_loi_ky") | (y == 0))], s[g & ((kind == "xoa_loi_ky") | (y == 0))]), auc(y[v], s[v]),
                 np.nan, np.nan, np.nan, auc(y[xk | ng], s[xk | ng]), np.nan, np.nan, np.nan]
        else:
            X, jj = np.array(F[l]), np.array(J[l])
            s_gg, s_gv, s_vv = cv(X, use | xk, g, g), cv(X, use | xk, g, v), cv(X, use | xk, v, v)
            s_av, s_ag, s_xk = cv(X, use | xk, g | v, v), cv(X, use | xk, g | v, g), cv(X, use | xk, g, xk | ng)
            s_kk = cv(X, use | xk, xk | ng, xk | ng)
            kym = g & ((kind == "xoa_loi_ky") | (y == 0))
            r = [auc(y[g], s_gg[g]), auc(y[kym], s_gg[kym]), auc(y[v], s_gv[v]), auc(y[v], s_vv[v]), auc(y[v], s_av[v]), auc(y[g], s_ag[g]),
                 auc(y[xk | ng], s_xk[xk | ng]), auc(y[xk | ng], s_kk[xk | ng]), auc(y[g], jj[g]), auc(y[v], jj[v])]
        rows.append([l] + r)
    L = [f"## {title} (duong / am moi cond: {int(((cond == 'goc') & (y == 1)).sum())} / {int(ng.sum())}; noi khop {int(xk.sum())})", "",
         "| dac trung | goc→goc | goc→goc chi xoa_ky | goc→vang03 | vang→vang | goc+vang→vang | goc+vang→goc | goc→noi khop | noi khop→noi khop | buoc nhay cos goc | cos vang |",
         "|" + "---|" * 11]
    for r in rows:
        L.append("| " + r[0] + " | " + " | ".join("—" if np.isnan(x) else f"{x:.3f}" for x in r[1:]) + " |")
    return L


L = ["# h08 tham do — AUC cua so moc xoa that vs am (tep that cung bo); probe scale→PCA32→logistic C 0,05, GroupKFold 5 theo nguoi", ""]
L += bang("nguyen_ban", "Am = cho ngung tu nhien (cuc tieu RMS, < trung vi − 6 dB, co loi hai ben)") + [""]
L += bang("giua_loi", "Am = khung giua loi khop nang luong (dB so trung vi trong [−6, 0])") + [""]
L.append("v2a = detector bien L12 PCA64 dong bang + dau hoc co tang cuong (§19.G), OOF, max cot xoa ±3 khung; '—' = khong ap dung.")
open(f"{OUT}/KET_QUA2.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
