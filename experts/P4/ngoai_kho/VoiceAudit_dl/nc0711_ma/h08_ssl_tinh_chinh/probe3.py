import os, pickle
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(f"{OUT}/feats2.pkl", "rb"))
keep = [i for i, w in enumerate(d["wins"]) if not w[5].startswith("ami:")]   # bo AMI (xa mic, 28/120 am nhung 2/60 duong) -> go nhieu mien
wins = [d["wins"][i] for i in keep]
F = {l: [d["F"][l][i] for i in keep] for l in d["F"]}; J = {l: [d["J"][l][i] for i in keep] for l in d["J"]}
LAY = list(F)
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


L = ["# h08 tham do (BO AMI) — AUC cua so moc xoa that vs am (tep that cung bo); probe scale→PCA32→logistic C 0,05, GroupKFold 5 theo nguoi", ""]
L += bang("nguyen_ban", "Am = cho ngung tu nhien (cuc tieu RMS, < trung vi − 6 dB, co loi hai ben)") + [""]
L += bang("giua_loi", "Am = khung giua loi khop nang luong (dB so trung vi trong [−6, 0])") + [""]
L.append("v2a = detector bien L12 PCA64 dong bang + dau hoc co tang cuong (§19.G), OOF, max cot xoa ±3 khung; '—' = khong ap dung.")
open(f"{OUT}/KET_QUA3_khong_ami.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
