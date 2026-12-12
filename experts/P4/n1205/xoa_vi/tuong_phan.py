# -*- coding: utf-8 -*-
"""05/12 brainstorm D2: CHUAN HOA TUONG PHAN THEO TEP cho diem day LoRA xoa W6B2 (TB 3 seed, OOF). Gia thuyet: tep that giu nguong la video dung nhieu
(nhieu vet cat cua nguoi lam video) -> nhieu dinh cao; tep bi xoa loi thuong 1-2 moi. Bien doi dat TRUOC (khong khop tham so tren nhan):
  T0 = L (moc = DM3);  T1 = L - trung vi cac dinh cua tep;  T2 = L - dinh cao nhat o cach >= 1 s (do co lap);  T3 = L - phan vi 90 cua L ca tep.
Ti le bat THO (khong phai 7b) nhu khe_day.py; vi goc khong VSS."""
import os, pickle, sys
import numpy as np
from scipy.signal import find_peaks
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1122", "day_tb"))
from experts.P4 import common as C  # noqa: E402
import dm  # noqa: E402
items = C.items_nat(); O = pickle.load(open(os.path.join(C.OOF_DIR, "h6w6b2m3_vft4v.pkl"), "rb")); D = [dm.nap_day(t) for t in ("_w6b2", "_w6b2_s1", "_w6b2_s2")]
ids = sorted(i for i, it in items.items() if it["set"] == "v6natvi" and it["cfg"] == "goc" and str(it["meta"].get("source")) != "vss" and i in O)
R = {t: {"mx": [], "moi": []} for t in ("T0", "T1", "T2", "T3")}; npk = {"that": [], "xoa": []}
for i in ids:
    it = items[i]; xo = C.joints2(it["meta"])[1]
    if not it["real"] and not xo:
        continue
    v = [np.asarray(d[i], np.float32) for d in D]; n = min(len(x) for x in v); L = np.mean([x[:n] for x in v], 0)
    pk = find_peaks(np.r_[-np.inf, L, -np.inf], distance=15)[0] - 1; pv = L[pk]
    npk["that" if it["real"] else "xoa"].append(int((pv > 0).sum()))
    def co_lap(f):                                               # L[f] - dinh cao nhat cach >= 50 khung (1 s); khong co -> tru min tep
        m = np.abs(pk - f) >= 50
        return L[f] - (pv[m].max() if m.any() else L.min())
    sc = {"T0": lambda f: L[f], "T1": lambda f: L[f] - np.median(pv), "T2": co_lap, "T3": lambda f: L[f] - np.quantile(L, 0.9)}
    for t, fn in sc.items():
        if it["real"]:
            R[t]["mx"].append(max(fn(int(f)) for f in pk))
        for j in xo:
            f0 = int(j / 0.02); near = pk[np.abs(pk - f0) <= 15]
            R[t]["moi"].append(max((fn(int(f)) for f in near), default=-np.inf))
print("so dinh L > 0 moi tep: that TB %.2f (p90 %d), tep xoa TB %.2f (p90 %d)" % (np.mean(npk["that"]), np.quantile(npk["that"], .9), np.mean(npk["xoa"]), np.quantile(npk["xoa"], .9)))
for t in R:
    mx, s = np.asarray(R[t]["mx"]), np.asarray(R[t]["moi"])
    print(t, " | ".join(f"{b:.1%}: {np.mean(s >= np.quantile(mx, 1 - b, method='higher')):.3f}" for b in (0.005, 0.01, 0.02, 0.05)))
