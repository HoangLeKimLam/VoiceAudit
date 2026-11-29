# -*- coding: utf-8 -*-
"""r5_vuoan ngoai (CHI BAO, khong chon): dac trung ngat tai dinh xoa tren bo ngoai vlsp2 / fosd2 voi cot NEN <s>:1 (giai ma v1, nhu q09_sach «nen»),
nguong (b) = DK.nguong tren cot nen natvi; tep chia fold theo person_fold. In: so vuot, vi tri / do dai / lang / nhay cua tep vuot vs toan bo.
  python -m experts.P4.n1112.r5_vuoan.ngoai"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
from experts.P4 import common as C  # noqa: E402
from experts.P4 import do_dieu_kien as DK  # noqa: E402
from experts.P4.n1112.r5_vuoan.ngat import dac_trung, rms_db  # noqa: E402

OUT = os.path.join(HERE, "out")


def main() -> None:
    import soundfile as sf
    it = C.items_nat()
    realb = {i: (v["meta"]["lang"], v["fold"]) for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v["real"]
             and str(v["meta"].get("source")) != "vss"}
    res = {}
    for s in ("vft4v", "vft4vs1", "vft4vs2"):
        nat = pickle.load(open(os.path.join(C.OOF_DIR, f"{s}.pkl"), "rb"))
        th = DK.nguong(nat, realb, 0.005)
        for bo in ("p4_that_ngoai_vlsp2", "p4_that_ngoai_fosd2"):
            sc = pickle.load(open(os.path.join(C.OOF_DIR, f"{s}_{bo}.pkl"), "rb"))
            man = {e["id"]: e for e in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))}
            for i, P in sc.items():
                e = man.get(i)
                if e is None or e["meta"].get("lockbox"):
                    continue
                P = np.asarray(P, np.float32); t1 = th[("vi", C.D.person_fold(e["meta"]))][1]
                x = P[:, 1]; k = int(x.argmax())
                res[(s, bo, i)] = {"vuot": bool(x[k] >= t1), "t": k * C.DT, "dur": len(x) * C.DT, "m1": float(x[k]), "th1": t1,
                                   "wav": os.path.normpath(os.path.join(C.D.V4, e["wav"]))}
    cache = {}
    for r in res.values():
        if r["vuot"] or r["dur"] > 0:
            w = r["wav"]
            if w not in cache and os.path.exists(w):
                x, sr = sf.read(w, dtype="float32", always_2d=True); cache[w] = rms_db(x.mean(1), sr)
            if w in cache:
                r.update(dac_trung(cache[w], r["t"]))
    pickle.dump(res, open(os.path.join(OUT, "ngoai.pkl"), "wb"))
    for bo in ("p4_that_ngoai_vlsp2", "p4_that_ngoai_fosd2"):
        for nm, f in (("vuot", lambda r: r["vuot"]), ("tat ca", lambda r: True)):
            v = [r for (s, b, i), r in res.items() if b == bo and f(r) and "lang" in r]
            if v:
                print(f"{bo} {nm}: n {len(v)} (3 seed) | lang>=0,1s {np.mean([r['lang'] >= 0.1 for r in v]):.2f} >=0,3s {np.mean([r['lang'] >= 0.3 for r in v]):.2f} "
                      f"| nhay TB {np.nanmean([r['nhay'] for r in v]):.1f} dB | muc-p95 TB {np.mean([r['rel'] for r in v]):.1f} dB | t/dur TB {np.mean([r['t'] / r['dur'] for r in v]):.2f} "
                      f"| dur TB {np.mean([r['dur'] for r in v]):.1f}s", flush=True)


if __name__ == "__main__":
    main()
