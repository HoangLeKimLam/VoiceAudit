# -*- coding: utf-8 -*-
"""09/12 LEN2 (CONTEXT #544): phan doan do lech luoi theo khung (Viterbi 128 trang thai) cho en, tach ghep (doan giua co lech rieng) khoi xoa (mot lan doi).
  trich [--dev cuda]  -> experts/P4/cache/n1209_len2/q_en.pkl {id: (zg, u f16 (128, n))}   (GPU)
  cham                -> experts/P4/n1209/len2/out/len2_mulcqg.{json,md}                       (CPU, kho goc)"""
import argparse, os, pickle, sys, time
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
sys.path.insert(0, os.path.join(KHO, "experts/P4/n1206/a3k")); sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len1"))
CD = os.path.join(KHO, "experts/P4/cache/n1209_len2"); G0, BMAX, HOP = 10.0, 5.0, 512 / 16000
HS = {"en": ("16000/512/kbd@128",), "vi": ("48000/576/sin", "44100/1024/sk")}   # LEN2V (#550): vi lay gia thuyet zg lon nhat
LG = "en"
KAPPA = None                              # LEN3 (#547): 1.0
QTH, LOAI = 0.995, None                   # LEN5 (#555): QTH 1.0 (= max), LOAI(s, id, ev) -> ev


def chuan(q):
    med = np.median(q, 0); mad = 1.4826 * np.median(np.abs(q - med), 0)
    u = np.where(mad > 1e-6, (q - med) / (mad + 1e-6), 0.0)
    return u, float(u.sum(1).max() / np.sqrt(max(int((mad > 1e-6).sum()), 1)))


def tot(x, dev):
    """-> (zg, u, hop) cua gia thuyet co zg lon nhat trong HS[LG]."""
    import aac as A
    b = None
    for h in HS[LG]:
        g = A.hgt(h); u, zg = chuan(A.q_of(x, g, dev))
        if b is None or zg > b[0]:
            b = (zg, u, g[1] / g[0])
    return b


def trich(a):
    import soundfile as sf
    import aac as A
    os.makedirs(CD, exist_ok=True); D = A.ds(LG, True); out, t0 = {}, time.time()
    for k, (i, w, *_) in enumerate(D):
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000
        zg, u, hop = tot(x, a.dev); out[i] = (zg, u.astype(np.float16), hop)
        if k % 200 == 0:
            print(f"  {k}/{len(D)} {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(CD, f"q_{LG}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(len(out), "->", p)


def vit(u, lam):
    """-> duong trang thai (n,) toi da sum u[o_t, t] - lam * so lan doi."""
    N, n = u.shape; V = u[:, 0].astype(np.float64); stay = np.ones((n, N), bool); bp = np.zeros(n, np.int64)
    for t in range(1, n):
        b = int(np.argmax(V)); sw = V[b] - lam; st = V >= sw
        stay[t] = st; bp[t] = b; V = np.where(st, V, sw) + u[:, t]
    o = int(np.argmax(V)); path = np.empty(n, np.int64)
    for t in range(n - 1, -1, -1):
        path[t] = o
        if not stay[t, o]:
            o = int(bp[t])
    return path


def giu(u, path):
    """-> (seg, o, keep) ; keep[j] = diem doi truoc doan j duoc GIU (LEN3: hai luoi khong chong)."""
    cp = np.flatnonzero(np.diff(path) != 0) + 1; seg = np.split(np.arange(len(path)), cp); o = [int(path[s[0]]) for s in seg]
    keep = [False] + [KAPPA is None or max(u[o[j], seg[j - 1]].mean(), u[o[j - 1], seg[j]].mean()) <= KAPPA for j in range(1, len(seg))]
    return seg, o, keep


def nsw(u, lam):
    return int(sum(giu(u, vit(u, lam))[2]))


def lam_sao(u):
    lo, hi = 0.0, 5.0                      # log10 lambda
    if nsw(u, 10 ** lo) == 0:
        return 1.0
    if nsw(u, 10 ** hi) > 0:
        return 10 ** hi
    for _ in range(14):
        m = (lo + hi) / 2; lo, hi = (lo, m) if nsw(u, 10 ** m) == 0 else (m, hi)
    return 10 ** hi


def su_kien(path, u=None, HOP=HOP):
    """-> [("ghep", t1, t2) | ("xoa", t, t)]"""
    seg, o, keep = giu(u, path) if u is not None else giu(np.zeros((int(path.max()) + 1, len(path))), path); ev, j = [], 1
    while j < len(seg):
        if not keep[j]:
            j += 1; continue
        if j + 1 < len(seg) and keep[j + 1] and len(seg[j]) * HOP <= BMAX and o[j - 1] != o[j] != o[j + 1]:
            ev.append(("ghep", seg[j][0] * HOP, (seg[j][-1] + 1) * HOP)); j += 2
        else:
            ev.append(("xoa", seg[j][0] * HOP, seg[j][0] * HOP)); j += 1
    return ev


def cham(a):
    import json
    import len1 as L1
    from v6.natural import req_check as RC
    from experts.P4 import common as C
    Q = pickle.load(open(os.path.join(CD, f"q_{LG}.pkl"), "rb")); it = C.items_nat(); S3 = L1.S3
    rs0 = pickle.load(open(L1.REC.format(t="mulcqg", s=S3[0]), "rb"))[LG]
    real = [r["id"] for r in rs0 if r["expected"] == "01"]
    ls = {i: (lam_sao(Q[i][1].astype(np.float64)) if i in Q and Q[i][0] >= G0 else 0.0) for i in real}
    th = {k: float(np.quantile([ls[i] for i in real if it[i]["fold"] != k], QTH, method="higher")) for k in range(5)}
    print("theta lambda", {k: round(v, 1) for k, v in th.items()}, "top real", sorted(((round(v, 1), i) for i, v in ls.items()), reverse=True)[:5], flush=True)
    EV = {}
    for r in rs0:
        i = r["id"]
        if i in Q and Q[i][0] >= G0:
            u = Q[i][1].astype(np.float64); EV[i] = su_kien(vit(u, th[it[i]["fold"]]), u, Q[i][2] if len(Q[i]) > 2 else HOP)
    out = {"theta": th, "lam_that": ls}
    for s in S3:
        rs = pickle.load(open(L1.REC.format(t="mulcqg", s=s), "rb"))[LG]; new, dem = [], {"ghep": 0, "xoa": 0, "that": 0}
        for r in rs:
            if r.get("final") == "04" or not EV.get(r["id"]):
                new.append(r); continue
            rows, k = list(r.get("rows") or []), []
            for typ, t1, t2 in (LOAI(s, r["id"], EV[r["id"]]) if LOAI else EV[r["id"]]):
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
            if k and not (RC.constraint_reasons(r2) is not None and RC.constraint_reasons(r) is None):
                new.append(r2)
                for t in k:
                    dem[t] += 1
                dem["that"] += r["expected"] == "01"
            else:
                new.append(r)
        out[s] = {"GOC": L1.chi(rs), "LEN2": L1.chi(new), "them": dem}; pickle.dump(new, open(os.path.join(CD, f"rec_{a.ten}_{s}.pkl"), "wb"))   # BAC4 (#552)
        print(s, round(out[s]["GOC"]["p0_10P4"], 4), "->", round(out[s]["LEN2"]["p0_10P4"], 4), dem, flush=True)
    od = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, f"{a.ten}_mulcqg.json"), "w"), indent=1)
    K = L1.KEYS; M = [f"# {a.ten.upper()} (mulcqg, {LG}, κ = {KAPPA}) — A2X + A1R, TB 3 nền", "", "| bản | " + " | ".join(K) + " |", "|---|" + "---|" * len(K)]
    for v in ("GOC", "LEN2"):
        M.append(f"| {v} | " + " | ".join(f"{np.mean([out[s][v][k] for s in S3]):.4f}" if k not in ("vg", "v03") else f"{sum(out[s][v][k] for s in S3):.0f}" for k in K) + " |")
    M += ["", "θλ theo fold: " + ", ".join(f"{k}: {v:.1f}" for k, v in th.items()), "",
          "Theo nền: " + "; ".join(f"{s}: Req 10 P4 {LG} {out[s]['GOC']['p0_10P4']:.4f} → {out[s]['LEN2']['p0_10P4']:.4f}, Req 4 {100 * out[s]['LEN2']['4']:.2f} %, 7b {out[s]['LEN2']['7b']:.4f}, 7a {out[s]['LEN2']['7a']:.4f}, thêm {out[s]['them']}" for s in S3)]
    open(os.path.join(od, f"{a.ten}_mulcqg.md"), "w").write("\n".join(M) + "\n"); print("\n".join(M))


def tt_(a):
    """6b bo thuc te (#545): tep THAT LG cua bat_w6b2m3du_a2x.json -> LEN2 co bao them khong."""
    import json, collections
    for q in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1"):
        sys.path.insert(0, os.path.join(KHO, q))
    import tt, score, aac as A
    B = json.load(open("/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1205_tt_du/bat_w6b2m3du_a2x.json"))
    th = json.load(open(os.path.join(KHO, f"experts/P4/n1209/len2/out/{a.ten}_mulcqg.json")))["theta"]
    en = {k: v for k, v in B.items() if v["lang"] == LG}; V = {}; out = {}
    for bo in sorted({v["bo"].split(":")[0] for v in en.values()}):
        for b in (bo, bo + "__goc") if bo == "p4_dieukien_kenh" else (bo,):
            V.update({i: w[0] for i, w in tt.tep_bo(b).items()})
    for k, v in en.items():
        i = k.split("|", 1)[1]; w = V[i]
        zg, u, _ = tot(score.doc_wav(w).astype(np.float64), a.dev)
        ls = lam_sao(u) if zg >= G0 else 0.0
        out[k] = {"bo": v["bo"], "nen": bool(v["bao"]), "zg": zg, "lam": ls, "len2": ls > th[str(v["fold"])]}
    C = collections.Counter(); n = collections.Counter()
    for r in out.values():
        n[r["bo"]] += 1; C[(r["bo"], "nen")] += r["nen"]; C[(r["bo"], "them")] += r["len2"] and not r["nen"]; C[(r["bo"], "zg10")] += r["zg"] >= G0
    od = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); json.dump(out, open(os.path.join(od, f"{a.ten}_tt.json"), "w"), indent=1)
    N, T0, T1 = sum(n.values()), sum(C[(b, "nen")] for b in n), sum(C[(b, "them")] for b in n)
    M = [f"# {a.ten.upper()} (κ = {KAPPA}) — cổng 6b bộ thực tế, tệp THẬT {LG}", "", "| bộ | tệp thật | zg ≥ 10 | nền báo | LEN2 báo THÊM |", "|---|---|---|---|---|"]
    M += [f"| {b} | {n[b]} | {C[(b, 'zg10')]} | {C[(b, 'nen')]} | {C[(b, 'them')]} |" for b in sorted(n)]
    M += ["", f"Tổng {LG}: {N} tệp thật; nền {T0} ({100 * T0 / N:.2f} %) → {T0 + T1} ({100 * (T0 + T1) / N:.2f} %), +{100 * T1 / N:.2f} điểm %; bộ thêm nhiều nhất {max(C[(b, 'them')] for b in n)}.",
          f"Cổng: +≤ 1 điểm % {'ĐẠT' if 100 * T1 / N <= 1 else 'TRƯỢT'}; không bộ nào ≥ 3 {'ĐẠT' if max(C[(b, 'them')] for b in n) < 3 else 'TRƯỢT'}."]
    open(os.path.join(od, f"{a.ten}_tt.md"), "w").write("\n".join(M) + "\n"); print("\n".join(M))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich", "cham", "thu", "tt"]); ap.add_argument("--dev", default="cuda"); ap.add_argument("--ten", default="len2"); ap.add_argument("--kappa", type=float, default=None); ap.add_argument("--lg", default="en"); a = ap.parse_args(); KAPPA, LG = a.kappa, a.lg
    if a.cmd == "thu":                      # tu kiem Viterbi: hai luoi noi tiep + doan giua
        rng = np.random.default_rng(0); u = rng.standard_normal((128, 300)); u[5, :100] += 3; u[40, 100:130] += 3; u[77, 130:] += 3
        print(su_kien(vit(u, 20.0)), "nsw lam lon", nsw(u, 1e5))
    else:
        {"trich": trich, "cham": cham, "tt": tt_}[a.cmd](a)
