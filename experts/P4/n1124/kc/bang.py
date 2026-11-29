# -*- coding: utf-8 -*-
"""KC (lanes/P4/moi_1116/BAO_KC.md): bang hoc tang kiem chung thu hai = moi dinh cua cot xoa cham day DM3.
  python experts/P4/n1124/kc/bang.py           -> cache/n1124_kc/tam_kc.pkl
  python experts/P4/n1124/kc/bang.py selftest"""
import json, os, pickle, sys
import numpy as np
from scipy.signal import find_peaks
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("", "experts/P4/n1122/day_tb", "experts/P4/n1116/thuc_te", "experts/P4/n1118/b2"):
    sys.path.insert(0, os.path.join(KHO, p))
TAGS = ("_w6b2", "_w6b2_s1", "_w6b2_s2"); DT, TOL, SLACK, CD = 0.02, 0.5, 1.0, os.path.join(KHO, "experts", "P4", "cache", "n1124_kc")
TT = os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "ft")


def dinh(L: np.ndarray, th: float, top: int = 0) -> list:
    """khung cac cuc dai cuc bo (cach >= 15 khung) co L >= th; top > 0: chi giu top cao nhat."""
    pk, _ = find_peaks(np.r_[-np.inf, L, -np.inf], distance=15, height=th); pk = pk - 1
    return sorted(pk[np.argsort(-L[pk])][:top].tolist()) if top else pk.tolist()


def tb(D: list, i) -> np.ndarray:
    v = [np.asarray(d[i], np.float32) for d in D]; n = min(map(len, v)); return np.mean([x[:n] for x in v], 0)


def selftest():
    L = np.full(200, -9.0); L[[20, 30, 100, 150]] = [1.0, 2.0, 0.5, -1.0]
    assert dinh(L, 0.0) == [20, 100] or dinh(L, 0.0) == [30, 100], dinh(L, 0.0)
    assert dinh(L, -2.0, top=2) == [30, 100], dinh(L, -2.0, top=2)
    print("selftest dat")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest(); sys.exit()
    from experts.P4 import common as C
    import dm, tt, b2
    Q = json.load(open(os.path.join(KHO, "experts", "P4", "oof", "dm3_q75.json"))); TH = {lg: min(Q[f"{lg}|{f}"] for f in range(5)) - SLACK for lg in ("vi", "en")}
    items = C.items_nat(); D = [dm.nap_day(t) for t in TAGS]; R = []                              # (id, tc, y, fold, vi, real, nhom, wav)
    for i in D[0]:
        v = items[i]; lg = v["meta"]["lang"]
        if v["meta"].get("source") == "vss" or lg not in TH:
            continue
        js = C.joints2(v["meta"])[1]
        for p in dinh(tb(D, i), TH[lg]):
            R.append((i, (p + 0.5) * DT, int(any(abs(p * DT - j) <= TOL for j in js)), int(v["fold"]), lg == "vi", bool(v["real"]), "a", v["wav"]))
    na = len(R)
    for bo, chi_vi in (("p4_hoc_am_mien", False), ("p4_hoc_am_ngoai", True)):
        Dd = [pickle.load(open(os.path.join(TT, f"day_ft{t}_{bo}.pkl"), "rb")) for t in TAGS]; T = tt.tep_bo(bo)
        for i in set(Dd[0]).intersection(*Dd[1:]):
            lg = str(T[i][1].get("lang", ""))[:2]
            if lg not in TH or (chi_vi and lg != "vi"):
                continue
            for p in dinh(tb(Dd, i), TH[lg], top=3):
                R.append((i, (p + 0.5) * DT, 0, b2.fold_nguoi(str(T[i][1].get("person"))), lg == "vi", True, "d2", T[i][0]))
    m = len(R); col = lambda k, dt=None: np.array([r[k] for r in R], dt)  # noqa: E731
    T2 = {"id": col(0), "tc": col(1, np.float64), "y": col(2, np.int64), "fold": col(3, np.int64), "vi": col(4, bool), "real": col(5, bool), "nhom": col(6),
          "vss": np.zeros(m, bool), "x1": np.full(m, np.nan), "wav": {r[0]: r[7] for r in R}}
    os.makedirs(CD, exist_ok=True); p = os.path.join(CD, "tam_kc.pkl"); pickle.dump(T2, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    for nh in ("a", "d2"):
        for lg in (True, False):
            k = (T2["nhom"] == nh) & (T2["vi"] == lg)
            print(f"{nh} {'vi' if lg else 'en'}: {k.sum()} hang, duong {T2['y'][k].sum()}, dinh tep that {(k & T2['real'] & (T2['y'] == 0)).sum()}, fold {np.bincount(T2['fold'][k], minlength=5).tolist()}")
    print(f"tam_kc: {na} hang nhom a + {m - na} hang d2 = {m}; {len(T2['wav'])} tep; nguong {TH}")
