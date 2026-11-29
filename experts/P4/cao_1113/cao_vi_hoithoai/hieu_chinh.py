# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: hieu chinh bo tach nguoi (phan_nguoi) tren DataHive — luot uoc luong tu ban TRON mono vs luot THAT tu 2 kenh stereo.
Bao: so nguoi, noi chong uoc / that, do dung nguoi tren khung chi 1 nguoi that (anh xa nhan -> kenh theo trung lap lon nhat),
va do dung word_spk (nhan nguoi cua tu theo luot uoc vs theo luot that, tren tu ca hai deu ro). -> meta/hieu_chinh.json + in bang.
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/hieu_chinh.py"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datahive_that import do_chong_np  # noqa: E402
from xay_host import gan_nguoi  # noqa: E402

S = "/data/work/longvnm/local/VoiceAudit_longvnm/data/scrape/cao_vi_hoithoai"
ST = 0.02


def mat(turns, n):
    out = {}
    for k, a, b in turns:
        out.setdefault(k, np.zeros(n, bool))[int(a / ST):int(b / ST)] = True
    return out


def main():
    rows = []
    for f in sorted(glob.glob(f"{S}/xu_ly/dh_*.that.json")):
        rid = os.path.basename(f)[:-10]
        if not os.path.exists(f"{S}/xu_ly/{rid}.json"):
            continue
        X = json.load(open(f"{S}/xu_ly/{rid}.json"))
        T = json.load(open(f))["turns"]
        n = int(X["dur"] / ST) + 1
        A, U = mat(T, n), mat(X["turns"], n)
        mp = {k: max(A, key=lambda c: (u & A[c]).sum()) for k, u in U.items()}
        one = (A.get("kenh0", np.zeros(n, bool)) ^ A.get("kenh1", np.zeros(n, bool)))
        ok = sum(((U[k] & A[mp[k]]) & one).sum() for k in U)
        o1, s1 = do_chong_np(T, X["dur"])
        o2, s2 = do_chong_np(X["turns"], X["dur"])
        w_t, w_u = gan_nguoi(X["words"], T), gan_nguoi(X["words"], X["turns"])
        both = [(a, b) for a, b in zip(w_t, w_u) if a and b]
        wacc = sum(mp[b] == a for a, b in both) / max(len(both), 1)
        rows.append({"id": rid, "nguoi_uoc": len(U), "chong_that": round(o1 / s1, 4), "chong_uoc": round(o2 / max(s2, 1), 4),
                     "dung_nguoi_khung_1_nguoi": round(ok / max(one.sum(), 1), 4), "tu_ro_ca_hai": len(both), "tu_dung_nguoi": round(wacc, 4),
                     "tu_ro_uoc_trong_tong": round(sum(b is not None for b in w_u) / max(len(w_u), 1), 4)})
        print(rows[-1])
    if rows:
        c = np.array([[r["chong_that"], r["chong_uoc"]] for r in rows])
        summ = {"n": len(rows), "corr_chong": round(float(np.corrcoef(c.T)[0, 1]), 3) if len(rows) > 2 else None,
                "mae_chong": round(float(np.abs(c[:, 0] - c[:, 1]).mean()), 4),
                "tb_dung_nguoi_khung": round(float(np.mean([r["dung_nguoi_khung_1_nguoi"] for r in rows])), 4),
                "tb_tu_dung_nguoi": round(float(np.mean([r["tu_dung_nguoi"] for r in rows])), 4)}
        print(summ)
        json.dump({"rows": rows, "tong": summ}, open(f"{S}/meta/hieu_chinh.json", "w"), indent=1)


if __name__ == "__main__":
    main()
