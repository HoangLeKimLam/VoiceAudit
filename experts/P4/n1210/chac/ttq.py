# -*- coding: utf-8 -*-
"""10/12 TTCUR (CONTEXT #579) buoc A (kho goc, GPU): luoi codec + su kien LEN cho MOI tep 18 bo thuc te cua mot ngon ngu.
vi = LEN7V (troi D 12, theta = max tep that natvi fold khac); en = LEN2 (theta phan vi 0,995).
  python ttq.py --lg vi|en --dev cuda   -> experts/P4/cache/n1210_ttcur/ev_<lg>.pkl {id: {"zg", "lam", "fold", "ev": [(typ, t1, t2)]}}"""
import argparse, os, pickle, sys, time
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--lg", required=True); ap.add_argument("--dev", default="cuda"); a = ap.parse_args()
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
sys.argv = sys.argv[:1]
if a.lg == "vi":
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len5")); import len7 as L7
    L = L7.L; L7.L5.L4.D = 12; QTH = 1.0
else:
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len2")); import len2 as L; QTH = 0.995
L.LG = a.lg
for q in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1"):
    sys.path.insert(0, os.path.join(KHO, q))
import tt, score
from experts.P4 import common as C
it = C.items_nat(); Q = pickle.load(open(os.path.join(L.CD, f"q_{a.lg}.pkl"), "rb"))
rs0 = pickle.load(open("/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1206_bac1/rec_mulcqg_vft4v.pkl", "rb"))[a.lg]
real = [r["id"] for r in rs0 if r["expected"] == "01"]
ls = {i: (L.lam_sao(Q[i][1].astype(np.float64)) if i in Q and Q[i][0] >= L.G0 else 0.0) for i in real}
th = {k: float(np.quantile([ls[i] for i in real if it[i]["fold"] != k], QTH, method="higher")) for k in range(5)}
print(a.lg, "theta", {k: round(v, 1) for k, v in th.items()}, flush=True)
BO = ("p4_tepdai_dev_vi p4_tepdai_dev_en p4_vangtruoc p4_that_ngoai_icsi p4_that_ngoai_cven p4_that_ngoai_vlsp p4_that_ngoai_vlsp2 p4_that_ngoai_fosd "
      "p4_that_ngoai_fosd2 p4_that_ngoai_yodas2 p4_that_ngoai_cvvi p4_that_ngoai_datahive p4_suatay_claude p4_suatay_mophong p4_dieukien_kenh p4_catlang_B "
      "p4_xoakhop_mophong p4_tachkenh").split()
F = {}
for b in BO:
    for bb in ((b, b + "__goc") if b == "p4_dieukien_kenh" else (b,)):
        for i, v in tt.tep_bo(bb).items():
            if str(v[1].get("lang", ""))[:2] == a.lg:
                F[i] = (v[0], int(v[2]))
print(a.lg, len(F), "tep", flush=True)
CD = os.path.join(KHO, "experts/P4/cache/n1210_ttcur"); os.makedirs(CD, exist_ok=True); out, t0 = {}, time.time()
for k, (i, (w, f)) in enumerate(sorted(F.items())):
    zg, u, hop = L.tot(score.doc_wav(w).astype(np.float64), a.dev)
    lam = L.lam_sao(u) if zg >= L.G0 else 0.0
    ev = L.su_kien(L.vit(u, th[f]), u, hop) if zg >= L.G0 else []
    out[i] = {"zg": float(zg), "lam": float(lam), "fold": f, "ev": [(t, float(x), float(y)) for t, x, y in ev]}
    if k % 200 == 0:
        print(f"  {k}/{len(F)} {time.time() - t0:.0f} s", flush=True)
p = os.path.join(CD, f"ev_{a.lg}.pkl"); pickle.dump({"theta": th, "tep": out}, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
print(a.lg, "xong", len(out), "co su kien", sum(bool(v["ev"]) for v in out.values()), f"{time.time() - t0:.0f} s", flush=True)
