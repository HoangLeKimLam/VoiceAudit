# -*- coding: utf-8 -*-
"""11/12 Z: chan doan sau khi cong trượt (khong dat truoc, khong duoc chon): AUC trong tep, top-1, vi tri diem duong so voi max tep that."""
import os, pickle, numpy as np
from sklearn.metrics import roc_auc_score
CD = "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/cache/n1211_z"
F = pickle.load(open(os.path.join(CD, "feat.pkl"), "rb")); S = pickle.load(open(os.path.join(CD, "oof.pkl"), "rb"))
ed = [i for i in S if F[i]["y"].any()]; real = [i for i in S if F[i]["real"]]
wa = [roc_auc_score(F[i]["y"], S[i]) for i in ed if 0 < F[i]["y"].sum() < len(F[i]["y"])]
top1 = np.mean([F[i]["y"][S[i].argmax()] == 1 for i in ed])
print(f"tep co xoa {len(ed)}; AUC trong tep TB {np.mean(wa):.3f} (trung vi {np.median(wa):.3f}); top-1 trung xoa {top1:.1%}; so ranh gioi TB/tep co xoa {np.mean([len(F[i]['y']) for i in ed]):.1f}")
rm = np.array([S[i].max() for i in real]); pos = np.concatenate([S[i][F[i]["y"] == 1] for i in ed])
for q in (0.5, 0.9, 0.99, 0.995):
    t = np.quantile(rm, q); print(f"  max tep that q{q}: {t:.2f}; ranh gioi duong vuot {np.mean(pos > t):.1%} ({int((pos > t).sum())}/{len(pos)})")
neg_ed = np.concatenate([S[i][F[i]["y"] == 0] for i in ed]); neg_re = np.concatenate([S[i] for i in real])
print(f"AUC duong vs am trong tep sua {roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg_ed))], np.r_[pos, neg_ed]):.3f}; duong vs ranh gioi tep that {roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg_re))], np.r_[pos, neg_re]):.3f}")
print(f"so ranh gioi tep that {len(neg_re)} tren {len(real)} tep (TB {len(neg_re) / len(real):.1f}/tep)")
