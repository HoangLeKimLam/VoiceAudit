# -*- coding: utf-8 -*-
"""k10_nguong (11/11) — CONG fold 0 cua FT-4v + am kho vi (tag k10ft4vy) so voi FT-4v (ft4v) fold 0, FT DUNG RIENG (chua verify).
Nguong NOI fold 0 (chi co fold 0 cua mo hinh moi): phan vi 1 - q max cot ghep tren tep that goc fold 0 (vi: bo VSS = dong (b); en: moi nguon),
q = 1 / 2 / 3 / 5 % (150 tep that vi -> 0,4 % khong phan giai duoc). Duong = moi ghep (03_ghep*), max ±0,1 s quanh 2 mep >= nguong.
Vu oan tep that vi KHONG dung de hoc: p4_that_ngoai_yodas2 (nhanh FT khong hoc bo nay; am them = dung_am.py tu p4_hoc_tepdai_vi), p4_tepdai_dev_vi,
p4_that_ngoai_datahive (cham_ngoai.py, moi tep that, mo hinh fold 0) — ti le tep vuot nguong vi q 2 %.
LUAT (khoa 11/11 truoc khi co so): tb dai TPR ghep vi >= +0,02 VA TPR ghep en >= -0,02 VA vu oan tb 3 bo that vi khong tang qua +2 diem.
  python experts/P4/n1011/k10_nguong/ft_cong0.py     -> in bang + dong 'CONG QUA' / 'CONG TRUOT'"""
import json
import os
import pickle
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, BASE)
QS = (0.01, 0.02, 0.03, 0.05)
TAG, REF = "k10ft4vy", "ft4v"
THAT = ("p4_that_ngoai_yodas2", "p4_tepdai_dev_vi", "p4_that_ngoai_datahive")
LUAT = {"d_vi": 0.02, "d_en": -0.02, "d_fa": 0.02}


def mx(P, t=None):
    P = np.asarray(P, np.float32)[:, 0]
    if t is None:
        return float(P.max())
    k = int(t / 0.02)
    return float(P[max(0, k - 5):k + 6].max()) if k < len(P) else float("nan")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from v6.boundary.detect import person_fold
    oo = {t: pickle.load(open(os.path.join(BASE, ".tmp_v6", "cache", f"boundary_oof_{t}_f0.pkl"), "rb")) for t in (TAG, REF)}
    L, res = ["| bộ | OOF | " + " / ".join(f"TPR@{q:.0%}" for q in QS) + " | tb | n mối / n thật |", "|---|---|---|---|---|"], {}
    for s, lg in (("natvi", "vi"), ("naten", "en")):
        that, moi = [], []
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            if e["cfg"] != "goc" or m.get("lockbox") or m.get("ngoai_pham_vi") or m.get("tam_loai") or m.get("chinh_sach") or person_fold(m) != 0:
                continue
            if lg == "vi" and m.get("source") == "vss":
                continue
            if not m.get("level2"):
                that.append(e["id"])
            moi += [(e["id"], ed["start"], ed["end"]) for ed in m.get("edits", []) if str(ed.get("level2", "")).startswith("03_ghep")]
        for t, o in oo.items():
            th = [float(np.quantile([mx(o[i]) for i in that if i in o], 1 - q)) for q in QS]
            sc = [max(mx(o[i], a), mx(o[i], b)) for i, a, b in moi if i in o]
            tpr = [float(np.mean([x >= h for x in sc])) for h in th]
            res[(lg, t)] = (float(np.mean(tpr)), th[1])
            L.append(f"| {lg} | {t} | " + " / ".join(f"{x:.3f}" for x in tpr) + f" | {np.mean(tpr):.3f} | {len(sc)} / {len(that)} |")
    L += ["", "| bộ thật vi (KHÔNG học) | OOF | vượt ngưỡng q 2 % fold 0 (vi) |", "|---|---|---|"]
    fa = {t: [] for t in oo}
    for b in THAT:
        for t in oo:
            p = os.path.join(BASE, "experts", "P4", "cache", "n1011_k10_nguong", f"ngoai_{t}_f0_{b}.pkl")      # cham_ngoai.py: moi tep that, mo hinh fold 0
            if not os.path.exists(p):
                L.append(f"| {b} | {t} | thiếu |"); continue
            o = pickle.load(open(p, "rb"))
            r = [mx(v) >= res[("vi", t)][1] for v in o.values()]
            fa[t].append(float(np.mean(r)))
            L.append(f"| {b} | {t} | {sum(r)}/{len(r)} = {100 * np.mean(r):.1f} % |")
    dv, de = res[("vi", TAG)][0] - res[("vi", REF)][0], res[("en", TAG)][0] - res[("en", REF)][0]
    dfa = float(np.mean(fa[TAG]) - np.mean(fa[REF])) if fa[TAG] and len(fa[TAG]) == len(fa[REF]) else float("nan")
    ok = dv >= LUAT["d_vi"] and de >= LUAT["d_en"] and not (dfa > LUAT["d_fa"])
    L += ["", f"Δ TPR vi {dv:+.3f}, Δ TPR en {de:+.3f}, Δ vu oan bộ thật vi {dfa:+.3f}; luật {LUAT} → **{'CONG QUA' if ok else 'CONG TRUOT'}**"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
