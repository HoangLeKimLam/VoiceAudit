# -*- coding: utf-8 -*-
"""10/12 CHAC (CONTEXT #564): lam «chac» Req 4 (vi + en) va Req 11 P4 (vi).
  rec                    (TRONG CAY VA_i8du) records MULCQG o ngan sach kenh 03 f = 0,4 / 0,3 / 0,2 % -> n1210_chac/rec_f{4,3,2}_<s>.pkl
  cham --lg vi|en        (kho goc) them LEN (vi LEN7V / en LEN2) len moi nen f; vi them 3 kieu dong ghep mot lan doi R0 / R1 / R2
  bang --B 500 --md M    bootstrap theo tep (that / sua rieng, cung chi muc 3 nen), cong #564"""
import argparse, json, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
VA = "/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1210_chac"     # records cay i8du (khong bi sed)
CD = os.path.join(KHO, "experts/P4/cache/n1210_chac")
S3 = ("vft4v", "vft4vs1", "vft4vs2"); FS = (5, 4, 3, 2); RS = ("R0", "R1", "R2")
SRC = "/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1206_bac1/rec_mulcqg_{s}.pkl"


def nen(f, s):
    return SRC.format(s=s) if f == 5 else os.path.join(VA, f"rec_f{f}_{s}.pkl")


def rec(a):
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1126/kiem")); import on_dinh as OD
    os.makedirs(CD, exist_ok=True); fs = tuple(f / 1000 for f in FS[1:])
    for s in S3:
        b = f"gt_p4_w6b2m3mulcqg_{s}_ns005"; o = OD.ghi_rec(b, OD.za1(b), f03s=fs)
        for f in fs:
            d = {lg: [o[f][i] for i in ids] for lg, ids in o["sets"].items()}; p = os.path.join(CD, f"rec_f{round(f * 1000)}_{s}.pkl")
            pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(s, f, {lg: len(v) for lg, v in d.items()}, flush=True)


def variants(lg):
    """[(ten, QTH LEN, kieu dong 1 doi, duong records nen theo s)] — CHAC2 ghi de."""
    return [(f"f{f}", 1.0 if lg == "vi" else 1 - f / 1000, RS if lg == "vi" else ("R0",), lambda s, f=f: nen(f, s)) for f in FS]


def cham(a):
    if a.lg == "vi":
        sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len5")); import len7 as L7
        L = L7.L; L7.L5.L4.D = 12; loai = L7.L5.loai
    else:
        sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len2")); import len2 as L; loai = None
    from v6.natural import req_check as RC
    from experts.P4 import common as C
    import len1 as L1
    L.LG = a.lg; Q = pickle.load(open(os.path.join(L.CD, f"q_{a.lg}.pkl"), "rb")); it = C.items_nat()
    rs0 = pickle.load(open(nen(5, S3[0]), "rb"))[a.lg]; real = [r["id"] for r in rs0 if r["expected"] == "01"]
    ls = {i: (L.lam_sao(Q[i][1].astype(np.float64)) if i in Q and Q[i][0] >= L.G0 else 0.0) for i in real}
    ev = {}
    for tag, qth, Rs, pth in variants(a.lg):
        th = {k: float(np.quantile([ls[i] for i in real if it[i]["fold"] != k], qth, method="higher")) for k in range(5)}
        key = tuple(sorted(th.items()))
        if key not in ev:
            E = {}
            for r in rs0:
                i = r["id"]
                if i in Q and Q[i][0] >= L.G0:
                    u = Q[i][1].astype(np.float64); E[i] = L.su_kien(L.vit(u, th[it[i]["fold"]]), u, Q[i][2] if len(Q[i]) > 2 else L.HOP)
            ev[key] = E
        print(a.lg, tag, "theta", {k: round(v, 1) for k, v in th.items()}, flush=True)
        EV = ev[key]
        for R in Rs:
            for s in S3:
                rs = pickle.load(open(pth(s), "rb"))[a.lg]; new = []
                for r in rs:
                    if r.get("final") == "04" or not EV.get(r["id"]):
                        new.append(r); continue
                    e0 = EV[r["id"]]; e1 = loai(s, r["id"], e0) if loai else e0; evs = []
                    for (t0, *_), (typ, t1, t2) in zip(e0, e1):
                        if t0 == "xoa" and typ == "ghep":              # dong ghep MOT lan doi
                            if R == "R1":
                                continue
                            if R == "R2":
                                c = t2 - 0.25; t1, t2 = max(0.0, c - 0.125), c + 0.125
                        evs.append((typ, t1, t2))
                    rows, k = list(r.get("rows") or []), []
                    for typ, t1, t2 in evs:
                        if typ == "ghep":
                            if any(RC.row_type(x) == "ghep" and RC.is_segment(x) and float(x["start"]) <= t2 + 0.5 and float(x["end"]) >= t1 - 0.5 for x in rows):
                                continue
                            rows.append({**L1.GH, "start": t1, "end": t2})
                        else:
                            if any(RC.row_type(x) == "xoa" and RC.is_segment(x) and RC.joint_dist(t1, x) <= 0.5 for x in rows):
                                continue
                            rows.append({**L1.XO, "start": max(0.0, t1 - 0.25), "end": t1 + 0.25})
                        k.append(typ)
                    r2 = {**r, "rows": sorted(rows, key=lambda x: float(x["start"]) if x.get("start") is not None else -1), "final": "03" if k and r.get("final") in ("01", "02") else r.get("final")}
                    new.append(r2 if k and not (RC.constraint_reasons(r2) is not None and RC.constraint_reasons(r) is None) else r)
                os.makedirs(CD, exist_ok=True); pickle.dump(new, open(os.path.join(CD, f"rec_{a.lg}_{tag}_{R}_{s}.pkl"), "wb"))
            print(" ", a.lg, tag, R, "xong", flush=True)


# ---------------- bang ----------------
def vec(rs):
    """moi tep: [k4 n4 | tp fp hr nr ghep | tp fp hr nr xoa | k10 n10 s11 n11 (phan P4)] — ham P0, bo tep Constraint."""
    from v6.natural import req_check as RC
    X = np.zeros((len(rs), 16))
    for j, r in enumerate(rs):
        if RC.constraint_reasons(r) is not None:
            continue
        c = RC.contrib(r); X[j, :2] = c["k4"], c["n4"]
        X[j, 2:6] = [c[f"{p}_ghep"] for p in ("tp", "fp", "hr", "nr")]; X[j, 6:10] = [c[f"{p}_xoa"] for p in ("tp", "fp", "hr", "nr")]
        rows = RC.live_rows(r); rt = [RC.row_type(x) for x in rows]
        for e in (r.get("_m") or {}).get("edits") or []:
            t = RC.edit_type(e)
            if t not in ("ghep", "xoa") or not RC.is_segment(e):
                continue
            same = [x for x, tt in zip(rows, rt) if tt == t and RC.is_segment(x)]
            X[j, 11] += 1; X[j, 10] += any(RC.edge_ok(e, x, t) for x in same)
            if t == "ghep":
                ov = [q for q in (RC.iou((x["start"], x["end"]), (e["start"], e["end"])) for x in same) if q > 0]
                if ov:
                    X[j, 12] += max(ov); X[j, 13] += 1
    return X


def chi(S):   # S [..., 16] tong
    def f1(tp, fp, hr, nr):
        P = tp / np.maximum(tp + fp, 1e-9); R = hr / np.maximum(nr, 1e-9); return np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-9), 0)
    return {"4": S[..., 0] / S[..., 1], "7a": f1(*np.moveaxis(S[..., 2:6], -1, 0)), "7b": f1(*np.moveaxis(S[..., 6:10], -1, 0)),
            "10P4": S[..., 10] / S[..., 11], "11P4": S[..., 12] / S[..., 13]}


CT = {"4": (0.03, -1), "7a": (0.80, 1), "7b": (0.65, 1), "10P4": (0.78, 1), "11P4": (0.80, 1)}


def bang(a):
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len1")); import len1 as L1
    rng = np.random.default_rng(0); J = {}; L = ["# CHAC (#564) — Req 4 / Req 11 chắc: TB 3 nền, bootstrap theo tệp " + str(a.B) + " lần", ""]
    for lg in ("vi", "en"):
        V = [(f, R) for f in FS for R in (RS if lg == "vi" else ("R0",))]
        ids = [r["id"] for r in pickle.load(open(nen(5, S3[0]), "rb"))[lg]]
        X = {}
        for v in V:
            Xs = []
            for s in S3:
                rs = {r["id"]: r for r in pickle.load(open(os.path.join(CD, f"rec_{lg}_f{v[0]}_{v[1]}_{s}.pkl"), "rb"))}; rs = [rs[i] for i in ids]
                Xs.append(vec(rs))
                if v == (5, "R0"):
                    m = L1.chi(rs); g = chi(Xs[-1].sum(0))
                    assert all(abs(m[k] - g[k]) < 1e-9 for k in ("4", "7a", "7b")) and abs(m["p0_10P4"] - g["10P4"]) < 1e-9 and abs(m["p0_11P4"] - g["11P4"]) < 1e-9, (m, g)
            X[v] = np.stack(Xs)                                                  # [3, N, 16]
        real = np.array([r["expected"] == "01" for r in pickle.load(open(nen(5, S3[0]), "rb"))[lg]]); ir, ie = np.where(real)[0], np.where(~real)[0]
        W = np.zeros((a.B, len(ids)))
        for b in range(a.B):
            np.add.at(W[b], rng.choice(ir, len(ir)), 1); np.add.at(W[b], rng.choice(ie, len(ie)), 1)
        L += [f"## {lg} ({len(ir)} tệp thật, {len(ie)} tệp sửa)", "", "| f03 | dòng 1 đổi | " + " | ".join(f"{k} TB [KTC 90 %] P" for k in CT) + " | Req 4 theo nền | tệp thật báo / nền | cổng |",
              "|---|---|" + "---|" * (len(CT) + 3)]
        for v in V:
            per = [chi(X[v][s].sum(0)) for s in range(3)]; bs = [chi(W @ X[v][s]) for s in range(3)]
            row = []; ok = {}
            for k, (c, sg) in CT.items():
                tb = float(np.mean([p[k] for p in per])); x = np.mean([q[k] for q in bs], 0); p = float(np.mean(sg * (x - c) >= 0))
                J[f"{lg}|{v[0]}|{v[1]}|{k}"] = {"tb": tb, "nen": [float(q[k]) for q in per], "q05": float(np.quantile(x, .05)), "q95": float(np.quantile(x, .95)), "p": p}
                fm = (lambda z: f"{100 * z:.2f} %") if k == "4" else (lambda z: f"{z:.4f}")
                row.append(f"{fm(tb)} [{fm(np.quantile(x, .05))}; {fm(np.quantile(x, .95))}] {p:.2f}"); ok[k] = p
            n4 = [round(float(X[v][s][:, 0].sum()), 1) for s in range(3)]; r4 = " / ".join("%.2f" % (100 * q["4"]) for q in per)
            g4 = ok["4"] >= 0.95 and max(q["4"] for q in per) <= 0.03
            gk = all(ok[k] >= 0.95 for k in ("7a",)) and (lg == "vi" or all(ok[k] >= 0.95 for k in ("7b", "10P4")))
            g11 = ok["11P4"] >= 0.99
            L.append(f"| {v[0] / 10:.1f} % | {v[1]} | " + " | ".join(row) + f" | {r4} | {' / '.join(map(str, n4))} | G4 {'✓' if g4 else '✗'} G11 {'✓' if g11 else '✗'} GK {'✓' if gk else '✗'} |")
            J[f"{lg}|{v[0]}|{v[1]}|cong"] = {"G4": bool(g4), "G11": bool(g11), "GK": bool(gk)}
        L.append("")
    s = "\n".join(L); print(s); open(a.md, "w", encoding="utf-8").write(s + "\n"); json.dump(J, open(a.md.replace(".md", ".json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["rec", "cham", "bang"]); ap.add_argument("--lg", default="vi")
    ap.add_argument("--B", type=int, default=500); ap.add_argument("--md", default=os.path.join(KHO, "experts/P4/n1210/chac/out/chac.md"))
    a = ap.parse_args(); {"rec": rec, "cham": cham, "bang": bang}[a.cmd](a)
