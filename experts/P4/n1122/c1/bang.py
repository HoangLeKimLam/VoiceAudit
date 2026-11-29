# -*- coding: utf-8 -*-
"""C1 (lanes/P4/moi_1116/BAO_C1.md): tam_g6n = tam_g6 + nhom d2 (y 0): <= 3 dinh cao nhat / tep cua diem DAY _g6 tren p4_hoc_am_mien (en) + tep VI cua p4_hoc_am_ngoai (cach >= 0,3 s; luat N2 cua B2).
  python experts/P4/n1122/c1/bang.py -> cache/n1122_c1/tam_g6n.pkl"""
import os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1118", "b2"))
from experts.P4 import common as C  # noqa: E402
import b2 as B2  # noqa: E402
import tt  # noqa: E402

if __name__ == "__main__":
    T = pickle.load(open(os.path.join(C.P4, "cache", "n1122_g6", "tam_g6.pkl"), "rb")); n0 = len(T["id"])
    rows = []; nd = 0
    for bo, chi_vi in (("p4_hoc_am_mien", False), ("p4_hoc_am_ngoai", True)):   # 22/11 22:20 (truoc moi so): am_mien toan en -> them tep VI cua am_ngoai
     D = pickle.load(open(os.path.join(C.P4, "cache", "n1116_thuc_te", "ft", f"day_ft_g6_{bo}.pkl"), "rb")); tb = tt.tep_bo(bo)
     for i, s in D.items():
        if chi_vi and str(tb[i][1].get("lang", ""))[:2] != "vi":
            continue
        nd += 1
        s = np.asarray(s, np.float32).ravel(); o = []
        for t in np.argsort(-s):
            if all(abs(int(t) - q) >= 15 for q in o):
                o.append(int(t))
            if len(o) == 3:
                break
        wav, meta = tb[i][0], tb[i][1]
        for t in o:
            rows.append((i, (t + 0.5) * C.DT, B2.fold_nguoi(str(meta.get("person"))), str(meta.get("lang", ""))[:2] == "vi", wav))
    m = len(rows)
    new = {"id": np.array([r[0] for r in rows]), "tc": np.array([r[1] for r in rows]), "nhom": np.array(["d2"] * m), "y": np.zeros(m, T["y"].dtype),
           "fold": np.array([r[2] for r in rows], T["fold"].dtype), "vi": np.array([r[3] for r in rows]), "real": np.ones(m, bool), "vss": np.zeros(m, bool), "x1": np.full(m, np.nan)}
    T2 = {k: (np.concatenate([T[k], new[k]]) if k != "wav" else {**T["wav"], **{r[0]: r[4] for r in rows}}) for k in T}
    assert (T2["id"][:n0] == T["id"]).all() and set(T2) == set(T)
    od = os.path.join(C.P4, "cache", "n1122_c1"); os.makedirs(od, exist_ok=True); p = os.path.join(od, "tam_g6n.pkl")
    pickle.dump(T2, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"tam_g6n: {n0} + d2 {m} tu {nd} tep (vi {int(new['vi'].sum())}, fold {np.bincount(new['fold'], minlength=5).tolist()}) = {len(T2['id'])}")
