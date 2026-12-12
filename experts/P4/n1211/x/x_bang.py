# -*- coding: utf-8 -*-
"""Luong X 11/12 (BAO_X.md §3): ban du A3 -> records -> LEN -> cong chung G1-G4 (HUONG_NGOAI_1112 §2).
  rec                (TRONG CAY VA_i8du) records A2X + A1R tren gt_p4_w6b2m3mulcqg_x_<s>_ns005, f03 0,5 % -> cache/n1211_x/rec_x_<s>.pkl
  cham --lg vi|en    (kho goc) them LEN nhu chac.py cham: vi LEN7V-R1 (QTH 1,0), en LEN2 (QTH 0,995) -> cache/n1211_x/rec_<lg>_x_<R>_<s>.pkl
  bang --B 500       nen (cache/n1210_chac/rec_vi_f5_R1 / rec_en_f5_R0) vs X, TB 3 nen + bootstrap theo tep, cong G1-G4"""
import argparse, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts/P4/n1210/chac"))
CD = os.path.join(KHO, "experts/P4/cache/n1211_x"); S3 = ("vft4v", "vft4vs1", "vft4vs2"); PAT = "gt_p4_w6b2m3mulcqg_x_{s}_ns005"
NEN = {"vi": "R1", "en": "R0"}


def rec(a):
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1126/kiem")); import on_dinh as OD
    os.makedirs(CD, exist_ok=True)
    for s in a.s:
        b = PAT.format(s=s); o = OD.ghi_rec(b, OD.za1(b)); d = {lg: [o[0.005][i] for i in ids] for lg, ids in o["sets"].items()}
        p = os.path.join(CD, f"rec_x_{s}.pkl"); pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(s, {lg: len(v) for lg, v in d.items()}, flush=True)


def cham(a):
    import chac as C
    C.CD = CD
    C.variants = lambda lg: [("x", 1.0 if lg == "vi" else 0.995, (NEN[lg],), lambda s: os.path.join(CD, f"rec_x_{s}.pkl"))]
    C.cham(a)


GT = {"vi": {"7b": "G2", "7a": "G3", "10P4": "G3", "11P4": "G3"}, "en": {"7b": "G4", "10P4": "G4"}}


def bang(a):
    import chac as C
    rng = np.random.default_rng(0); L = [f"# X (A3) — cổng chung G1–G4, TB 3 nền, bootstrap theo tệp {a.B} lần (Δ = X − nền)", ""]; G = {}
    for lg in ("vi", "en"):
        R = NEN[lg]; base = {s: pickle.load(open(os.path.join(KHO, f"experts/P4/cache/n1210_chac/rec_{lg}_f5_{R}_{s}.pkl"), "rb")) for s in S3}
        ids = [r["id"] for r in base[S3[0]]]; real = np.array([r["expected"] == "01" for r in base[S3[0]]]); ir, ie = np.where(real)[0], np.where(~real)[0]
        X = {}
        for nm in ("nen", "x"):
            Xs = []
            for s in S3:
                d = {r["id"]: r for r in (base[s] if nm == "nen" else pickle.load(open(os.path.join(CD, f"rec_{lg}_x_{R}_{s}.pkl"), "rb")))}; Xs.append(C.vec([d[i] for i in ids]))
            X[nm] = np.stack(Xs)
        W = np.zeros((a.B, len(ids)))
        for b in range(a.B):
            np.add.at(W[b], rng.choice(ir, len(ir)), 1); np.add.at(W[b], rng.choice(ie, len(ie)), 1)
        per = {nm: [C.chi(X[nm][s].sum(0)) for s in range(3)] for nm in X}; bs = {nm: [C.chi(W @ X[nm][s]) for s in range(3)] for nm in X}
        that = {nm: [float(X[nm][s][:, 0].sum()) for s in range(3)] for nm in X}
        L += [f"## {lg} ({len(ir)} tệp thật, {len(ie)} tệp sửa)", "", "| số | nền TB | X TB | Δ | Δ KTC 90 % | P(Δ > 0) | X theo nền |", "|---|---|---|---|---|---|---|"]
        tb = {}
        for k in ("7a", "7b", "10P4", "11P4", "4"):
            t0, t1 = (float(np.mean([p[k] for p in per[nm]])) for nm in ("nen", "x")); tb[k] = (t0, t1)
            d = np.mean([q[k] for q in bs["x"]], 0) - np.mean([q[k] for q in bs["nen"]], 0)
            L.append(f"| {k} | {t0:.4f} | {t1:.4f} | {t1 - t0:+.4f} | [{np.quantile(d, .05):+.4f}; {np.quantile(d, .95):+.4f}] | {np.mean(d > 0):.2f} | {' / '.join('%.4f' % p[k] for p in per['x'])} |")
        t0, t1 = np.mean(that["nen"]), np.mean(that["x"])
        L += [f"| tệp thật bị báo / nền | {t0:.1f} | {t1:.1f} | {t1 - t0:+.1f} | | | {' / '.join('%.0f' % v for v in that['x'])} |", ""]
        G[f"G1 {lg}"] = t1 <= t0 + 1
        if lg == "vi":
            G["G2"] = tb["7b"][1] >= 0.5688 + 0.010
            G["G3"] = all(tb[k][1] >= tb[k][0] - 0.005 for k in ("7a", "10P4", "11P4"))
        else:
            G["G4"] = tb["7b"][1] >= 0.65 and tb["10P4"][1] >= 0.78 and all(tb[k][1] >= tb[k][0] - 0.005 for k in ("7b", "10P4"))
    L += ["## Cổng", "", " · ".join(f"{k} {'QUA' if v else 'TRƯỢT'}" for k, v in G.items()), "", f"**{'QUA cả bốn' if all(G.values()) else 'TRƯỢT'}**"]
    s = "\n".join(L); print(s); open(a.md, "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["rec", "cham", "bang"]); ap.add_argument("--lg", default="vi"); ap.add_argument("--s", nargs="+", default=list(S3))
    ap.add_argument("--B", type=int, default=500); ap.add_argument("--md", default=os.path.join(KHO, "experts/P4/n1211/x/out/bang_x.md"))
    a = ap.parse_args(); {"rec": rec, "cham": cham, "bang": bang}[a.cmd](a)
