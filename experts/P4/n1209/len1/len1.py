# -*- coding: utf-8 -*-
"""09/12 LEN1 (CONTEXT #542): kenh luoi en RIENG tren thang z (z_cat n1206_luoimuke), hau xu ly records thuoc cuoi BAC1 (A2X + A1R), khong hoc.
  len1.py [--ten mulcqg] -> experts/P4/n1209/len1/out/len1_<ten>.{json,md}  (kho goc, CPU vai phut)"""
import argparse, json, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem"))
from v6.natural import req_check as RC  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD  # noqa: E402
import s5b  # noqa: E402
REC = "/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1206_bac1/rec_{t}_{s}.pkl"
S3, Q, WG = ("vft4v", "vft4vs1", "vft4vs2"), 0.005, 0.15
KEYS = ("7a", "7b", "10g", "10x", "11g", "4", "p0_10P4", "p0_11P4", "vg", "v03")
GH, XO = {"level2": "03_ghep_giong_that", "kind": "segment", "p": 1.0, "via": "ranh_gioi_ghep"}, {"level2": "03_ghep_giong_that", "kind": "segment", "p": 1.0, "via": "ranh_gioi_xoa"}


def cao_nguyen(z, hop):
    k = int(np.argmax(z)); s = float(z[k]); a = b = k
    while a > 0 and z[a - 1] >= 0.5 * s:
        a -= 1
    while b < len(z) - 1 and z[b + 1] >= 0.5 * s:
        b += 1
    return s, k * hop, a * hop, b * hop


def them(r, z, hop, th):
    if r.get("final") == "04" or z is None or not len(z):
        return r, None
    s, t, t1, t2 = cao_nguyen(np.asarray(z, float), hop)
    if s <= th:
        return r, None
    rows = list(r.get("rows") or [])
    if t2 - t1 >= WG:
        if any(RC.row_type(x) == "ghep" and RC.is_segment(x) and float(x["start"]) <= t2 + 0.5 and float(x["end"]) >= t1 - 0.5 for x in rows):
            return r, None
        new, k = {**GH, "start": t1, "end": t2}, "ghep"
    else:
        if any(RC.row_type(x) == "xoa" and RC.is_segment(x) and RC.joint_dist(t, x) <= 0.5 for x in rows):
            return r, None
        new, k = {**XO, "start": max(0.0, t - 0.25), "end": t + 0.25}, "xoa"
    r2 = {**r, "rows": sorted(rows + [new], key=lambda x: float(x["start"]) if x.get("start") is not None else -1), "final": "03" if r.get("final") in ("01", "02") else r.get("final")}
    return (r, None) if RC.constraint_reasons(r2) is not None and RC.constraint_reasons(r) is None else (r2, k)


def chi(rs):
    m = {k: float(v) for k, v in KCD._chi(rs).items() if isinstance(v, (int, float, np.number))}
    m.update({f"p0_{k}": v for k, v in s5b.chi(rs).items()}); return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ten", default="mulcqg"); a = ap.parse_args()
    Z = pickle.load(open(os.path.join(KHO, "experts", "P4", "cache", "n1206_luoimuke", "all.pkl"), "rb"))
    it = C.items_nat(); out = {}
    for s in S3:
        rs = pickle.load(open(REC.format(t=a.ten, s=s), "rb"))["en"]
        zs = {r["id"]: (np.asarray(Z[r["id"]][0][3], float), Z[r["id"]][0][2]) if Z.get(r["id"]) else (None, 0.0) for r in rs}
        sm = {i: float(z.max()) if z is not None and len(z) else 0.0 for i, (z, _) in zs.items()}
        real = [r["id"] for r in rs if r["expected"] == "01"]
        th = {k: float(np.quantile([sm[i] for i in real if it[i]["fold"] != k], 1 - Q, method="higher")) for k in range(5)}
        new, dem = [], {"ghep": 0, "xoa": 0, "that": 0}
        for r in rs:
            r2, k = them(r, *zs[r["id"]], th[it[r["id"]]["fold"]]); new.append(r2)
            if k:
                dem[k] += 1; dem["that"] += r["expected"] == "01"
        out[s] = {"GOC": chi(rs), "LEN1": chi(new), "theta": th, "them": dem}
        print(s, {k: round(out[s][v]["p0_10P4"], 4) for v in ("GOC", "LEN1") for k in [v]}, dem, {k: round(v, 2) for k, v in th.items()}, flush=True)
    od = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, f"len1_{a.ten}.json"), "w"), indent=1)
    L = [f"# LEN1 ({a.ten}, en) — A2X + A1R, TB 3 nền (cổng #542)", "", "| bản | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for v in ("GOC", "LEN1"):
        L.append(f"| {v} | " + " | ".join(f"{np.mean([out[s][v][k] for s in S3]):.4f}" if k not in ("vg", "v03") else f"{sum(out[s][v][k] for s in S3):.0f}" for k in KEYS) + " |")
    L += ["", "Theo nền: " + "; ".join(f"{s}: Req 10 P4 en {out[s]['GOC']['p0_10P4']:.4f} → {out[s]['LEN1']['p0_10P4']:.4f}, Req 4 {100 * out[s]['LEN1']['4']:.2f} %, 7b {out[s]['LEN1']['7b']:.4f}, thêm {out[s]['them']}" for s in S3)]
    open(os.path.join(od, f"len1_{a.ten}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
