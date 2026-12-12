# -*- coding: utf-8 -*-
"""DUR1 06/12 (cong: CONTEXT #528): tru c * ln(T / 8 s) vao logit cot xoa cua ca tep; dinh gia muc cot (khong thuoc cuoi).
Nguong fold k = max-theo-tep cao thu 3 cua tep that cung ngon ngu thuoc fold != k; moi bat neu max cot trong +-0,5 s >= nguong.
  .venv/bin/python experts/P4/n1206/dur1/dur1.py [--cot h6w6b2m3] [--c 1.0]"""
import argparse, collections, os, pickle, sys
import numpy as np
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
DU = "/data/work/longvnm/local/VA_i8du/experts/P4"; DT, TOL, T0 = 0.02, 0.5, 8.0
EPS = 2.44e-4                                              # nua buoc fp16 sat 1,0


def lg(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - EPS); return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cot", default="h6w6b2m3"); ap.add_argument("--c", type=float, default=1.0); a = ap.parse_args()
    from experts.P4 import common as C
    from v6.natural import req_check as RC
    it = {i: v for i, v in C.items_nat().items() if v["set"] in C.NAT and v["cfg"] == "goc" and str(v["meta"].get("source")) != "vss"}
    tong = collections.defaultdict(list)
    for s in ("vft4v", "vft4vs1", "vft4vs2"):
        O = pickle.load(open(os.path.join(DU, "oof", f"{a.cot}_{s}.pkl"), "rb"))
        for lang in ("vi", "en"):
            ids = [i for i, v in it.items() if v["meta"].get("lang") == lang and i in O]
            L = {i: lg(np.asarray(O[i])[:, 1]) for i in ids}
            dur = {i: len(L[i]) * DT for i in ids}
            for c in (0.0, a.c):
                sh = {i: c * np.log(dur[i] / T0) for i in ids}
                mx = {i: float(L[i].max()) - sh[i] for i in ids if it[i]["real"]}
                thr = {}
                for k in range(5):
                    v = sorted((m for i, m in mx.items() if it[i]["fold"] != k), reverse=True); thr[k] = v[2]
                bat = n = vo = 0; theo = collections.Counter(); dai = []
                for i in ids:
                    k = it[i]["fold"]
                    if it[i]["real"]:
                        vo += mx[i] >= thr[k]; continue
                    for e in it[i]["meta"].get("edits", []):
                        if not (RC.is_segment(e) and RC.edit_type(e) == "xoa"):
                            continue
                        f = int(RC.joint_of(e) / DT + 1e-6); w = int(TOL / DT)
                        b = float(L[i][max(0, f - w):f + w + 1].max(initial=-99.0)) - sh[i] >= thr[k]
                        n += 1; bat += b; g = "ky" if it[i]["kind"].endswith("_ky") else "da" if it[i]["kind"].startswith("da_") else "vung" if it[i]["kind"].endswith("_vung") else "tb"
                        theo[g, b] += 1; dai.append((dur[i], b))
                top = sorted(((m, i) for i, m in mx.items()), reverse=True)[:5]
                print(f"{s} {lang} c={c:.1f}: bat {bat}/{n}  tep that >= nguong fold minh {vo}/{len(mx)}  nguong {[round(thr[k], 2) for k in range(5)]}  "
                      f"bac {{{', '.join(f'{g}: {theo[g, True]}/{theo[g, True] + theo[g, False]}' for g in ('vung', 'tb', 'ky', 'da'))}}}  "
                      f"top tep that (max, dai s): {[(round(m, 2), round(dur[i], 1), i[-8:]) for m, i in top]}", flush=True)
                tong[lang, c].append(bat)
            if s == "vft4v":
                d_that = np.array([dur[i] for i in ids if it[i]["real"]]); d_sua = np.array([dur[i] for i in ids if not it[i]["real"]])
                print(f"  do dai (s) {lang}: tep that p10/p50/p90 {np.percentile(d_that, [10, 50, 90]).round(1)}; tep sua {np.percentile(d_sua, [10, 50, 90]).round(1)}")
    for lang in ("vi", "en"):
        b0, b1 = np.mean(tong[lang, 0.0]), np.mean(tong[lang, a.c])
        print(f"TB 3 nen {lang}: c=0 {b0:.1f}  c={a.c} {b1:.1f}  delta {b1 - b0:+.1f}  (theo nen {tong[lang, 0.0]} -> {tong[lang, a.c]})")


if __name__ == "__main__":
    main()
