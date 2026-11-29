# -*- coding: utf-8 -*-
"""r5_vuoan phan_ra: o muc TEP / KHUNG tren cot REF (ghep = q02_zwx_<s>:0, xoa = q03x0_<s>:1), nguong (b) = phan vi 1 - 0,5 %
max diem tep that natvi khong VSS fold khac (DK.nguong, nhu E4 / q09_sach). Xuat out/tep_<s>.pkl:
  {id: lang, set, src, fold, real, dur, m0, m1 (max cot), t1 (giay dinh xoa), th0, th1 (nguong (b) cua fold), xj / gj (moc that), x1 (cot xoa), wav}
  python -m experts.P4.n1112.r5_vuoan.phan_ra --seeds vft4v vft4vs1 vft4vs2"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
from experts.P4 import common as C  # noqa: E402
from experts.P4 import do_dieu_kien as DK  # noqa: E402

OUT = os.path.join(HERE, "out")


def ld(n):
    return pickle.load(open(os.path.join(C.OOF_DIR, n + ".pkl"), "rb"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", default=["vft4v", "vft4vs1", "vft4vs2"])
    a = ap.parse_args()
    it = C.items_nat()
    for s in a.seeds:
        c0, c1 = ld(f"q02_zwx_{s}"), ld(f"q03x0_{s}")
        sc = {i: np.c_[np.asarray(c0[i], np.float32)[:, :1], np.asarray(c1[i], np.float32)[:, 1:2]] for i in c0 if i in c1 and i in it}
        realb = {i: (v["meta"]["lang"], v["fold"]) for i, v in it.items() if i in sc and v["set"] in C.NAT and v["cfg"] == "goc" and v["real"]
                 and str(v["meta"].get("source")) != "vss"}
        th = DK.nguong(sc, realb, 0.005)
        out = {}
        for i, P in sc.items():
            v = it[i]; lg = v["meta"]["lang"]; t0, t1 = th[(lg, v["fold"])]
            g, x = C.joints2(v["meta"])
            out[i] = {"lang": lg, "set": v["set"], "cfg": v["cfg"], "src": str(v["meta"].get("source")), "fold": v["fold"], "real": bool(v["real"]),
                      "dur": len(P) * C.DT, "m0": float(P[:, 0].max()), "m1": float(P[:, 1].max()), "t1": float(P[:, 1].argmax() * C.DT),
                      "t0": float(P[:, 0].argmax() * C.DT), "th0": t0, "th1": t1, "xj": x, "gj": g,
                      "x1": P[:, 1].astype(np.float16), "wav": v.get("wav")}
        pickle.dump(out, open(os.path.join(OUT, f"tep_{s}.pkl"), "wb"))
        nr = [o for o in out.values() if o["real"] and o["cfg"] == "goc"]
        for lg in ("vi", "en"):
            for nm, f in (("(b)", lambda o: o["src"] != "vss"), ("VSS", lambda o: o["src"] == "vss")):
                z = [o for o in nr if o["lang"] == lg and f(o)]
                if z:
                    print(f"{s} {lg} {nm}: n {len(z)} ghep>th {sum(o['m0'] >= o['th0'] for o in z)} xoa>th {sum(o['m1'] >= o['th1'] for o in z)}", flush=True)


if __name__ == "__main__":
    main()
