# -*- coding: utf-8 -*-
"""Luong W 11/12 (lanes/P4/moi_0612/BAO_W.md, cong khoa truoc so): dinh gia CPU 5 huong cua ban phan tich ngoai tren nen MULCQG + LEN.
  w5   phan ra Req 10 P4 vi (bo sot / lech mep / sai loai) + can tren «mep kia»
  w4   thao tac ghep vi bi cong g = 0,1 chan + can tren
  w3   NMS co dieu kien LOAI: tran oracle + AUC r (buoc 0); --cham: ban theta long fold + G1-G4
  w12  thuoc cot buoc 0 cho W1 (gop cong log-odds day + KC + LOAI) va W2 (L - Q90 noi tep)
Chi doc records / OOF / diem day co san; khong ghi ra ngoai experts/P4/n1211/w/out."""
import argparse, os, pickle, sys
import numpy as np
from scipy.signal import find_peaks
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path[:0] = [KHO, os.path.join(KHO, "experts/P4/n1210/chac")]
import chac as CH  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402
S3 = CH.S3; DT = 0.02; TOL = 0.5
REC = os.path.join(KHO, "experts/P4/cache/n1210_chac/rec_{lg}_f5_{R}_{s}.pkl")
DUO = "/data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqg_{s}.pkl"
FT8 = os.path.join(KHO, "experts/P4/cache/n1118_vong/ft8")
OUT = os.path.join(KHO, "experts/P4/n1211/w/out")
BASE = {"vi": {"7b": 0.5688, "10P4": 0.6609}}


def rec(lg, s):
    return pickle.load(open(REC.format(lg=lg, R="R1" if lg == "vi" else "R0", s=s), "rb"))


def p4_edits(r):
    return [(e, t) for e in (r.get("_m") or {}).get("edits") or [] for t in [RC.edit_type(e)] if t in ("ghep", "xoa") and RC.is_segment(e)]


def same(rows, t):
    return [x for x in rows if RC.row_type(x) == t and RC.is_segment(x)]


def joints(r):
    return [RC.joint_of(e) for e, t in p4_edits(r) if t == "xoa"]


def scored(rs):
    return [r for r in rs if RC.constraint_reasons(r) is None]


# ---------------------------------------------------------------- W5
def w5(a):
    L = ["## W5 — phân rã Req 10 P4 vi trên nền MULCQG + LEN (vi R1)", "",
         "| nền | n10 | đạt | lệch mép (ghép / xoá) | sai loại (ghép / xoá) | bỏ sót (ghép / xoá) | cận «mép kia» | cận lỏng (mọi lệch mép) |", "|---|---|---|---|---|---|---|---|"]
    acc = []
    for s in S3:
        rs = scored(rec("vi", s)); n = dict(n10=0, ok=0, lg=0, lx=0, sg=0, sx=0, bg=0, bx=0, mk=0)
        for r in rs:
            rows = RC.live_rows(r)
            for e, t in p4_edits(r):
                n["n10"] += 1; sm = same(rows, t)
                if any(RC.edge_ok(e, x, t) for x in sm):
                    n["ok"] += 1; continue
                if t == "ghep":
                    ov = [x for x in sm if RC.iou((x["start"], x["end"]), (e["start"], e["end"])) > 0]
                    if ov:
                        n["lg"] += 1
                        n["mk"] += any(min(abs(float(x["start"]) - float(e["start"])), abs(float(x["end"]) - float(e["end"]))) <= TOL for x in ov)
                    elif any(float(x["end"]) >= float(e["start"]) - TOL and float(x["start"]) <= float(e["end"]) + TOL for x in same(rows, "xoa")):
                        n["sg"] += 1
                    else:
                        n["bg"] += 1
                else:
                    j = RC.joint_of(e)
                    if any(RC.joint_dist(j, x) <= 1.0 for x in sm):
                        n["lx"] += 1
                    elif any(RC.joint_dist(j, x) <= TOL for x in same(rows, "ghep")):
                        n["sx"] += 1
                    else:
                        n["bx"] += 1
        X = CH.vec(rs).sum(0); assert int(X[11]) == n["n10"] and int(X[10]) == n["ok"], (X[10:12], n)
        acc.append(n); N = n["n10"]
        L.append(f"| {s} | {N} | {n['ok']} ({n['ok'] / N:.4f}) | {n['lg'] + n['lx']} ({n['lg']} / {n['lx']}) | {n['sg'] + n['sx']} ({n['sg']} / {n['sx']}) | "
                 f"{n['bg'] + n['bx']} ({n['bg']} / {n['bx']}) | +{n['mk'] / N:.4f} ({n['mk']}) | +{(n['lg'] + n['lx']) / N:.4f} |")
    m = {k: np.mean([n[k] for n in acc]) for k in acc[0]}; N = m["n10"]
    L.append(f"| **TB** | {N:.1f} | {m['ok']:.1f} ({m['ok'] / N:.4f}) | {m['lg'] + m['lx']:.1f} | {m['sg'] + m['sx']:.1f} | {m['bg'] + m['bx']:.1f} | **+{m['mk'] / N:.4f}** | +{(m['lg'] + m['lx']) / N:.4f} |")
    ub = m["mk"] / N; bs, lm = m["bg"] + m["bx"], m["lg"] + m["lx"]
    L += ["", f"Cổng W5-0 (cận «mép kia» ≥ +0,020): **{'QUA' if ub >= 0.02 else 'TRƯỢT'}** (+{ub:.4f}). #446(b) (bỏ sót ≥ 5 × lệch mép): bỏ sót {bs:.1f} vs lệch mép {lm:.1f} = {bs / max(lm, 1e-9):.1f}× ⇒ **{'XÁC NHẬN' if bs >= 5 * lm else 'BÁC'}**.", ""]
    return L


# ---------------------------------------------------------------- W4
def dinh(c):
    c = np.asarray(c, np.float32); l = np.r_[-1, c[:-1]]; r = np.r_[c[1:], -1]
    return np.where((c > 2e-4) & (c >= l) & (c >= r))[0]


def w4(a, g=0.1):
    L = ["## W4 — thao tác ghép vi bị cổng gộp muộn g = 0,1 chặn (cột 0 MULCQG_DU sau gộp)", "",
         "| nền | n10 P4 | ghép vi | ghép chưa đạt | đỉnh < g / mọi đỉnh (tệp vi) | bị chặn (lỏng) | bị chặn (chặt) | cận ΔReq 10 P4 lỏng / chặt | cận Δ10g |", "|---|---|---|---|---|---|---|---|---|"]
    ubs = []
    for s in S3:
        rs = scored(rec("vi", s)); O = pickle.load(open(DUO.format(s=s), "rb")); n = dict(n10=0, ng=0, miss=0, lo=0, ch=0, pk=0, pb=0)
        for r in rs:
            c = np.asarray(O[r["id"]], np.float32)[:, 0]; pk = dinh(c); tp = (pk + 0.5) * DT; blk = c[pk] < g
            n["pk"] += len(pk); n["pb"] += int(blk.sum()); rows = RC.live_rows(r)
            for e, t in p4_edits(r):
                n["n10"] += 1
                if t != "ghep":
                    continue
                n["ng"] += 1
                if any(RC.edge_ok(e, x, t) for x in same(rows, t)):
                    continue
                n["miss"] += 1; a0, a1 = float(e["start"]), float(e["end"])
                n0, n1 = np.abs(tp - a0) <= TOL, np.abs(tp - a1) <= TOL
                n["lo"] += bool((blk & (n0 | n1)).any()); n["ch"] += bool(n0.any() and n1.any() and (blk & (n0 | n1)).any())
        N = n["n10"]; ubs.append((n["lo"] / N, n["ch"] / N, n["lo"] / n["ng"]))
        L.append(f"| {s} | {N} | {n['ng']} | {n['miss']} | {n['pb']} / {n['pk']} | {n['lo']} | {n['ch']} | +{n['lo'] / N:.4f} / +{n['ch'] / N:.4f} | +{n['lo'] / n['ng']:.4f} |")
    u = np.mean(ubs, 0)
    L += [f"| **TB** | | | | | | | **+{u[0]:.4f}** / +{u[1]:.4f} | +{u[2]:.4f} |", "", f"Cổng W4-0 (cận lỏng ≥ +0,020): **{'QUA' if u[0] >= 0.02 else 'TRƯỢT'}**.", ""]
    return L


# ---------------------------------------------------------------- W3
def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def ung_vien(r, LO):
    """[(chi so dong, r LOAI, dung?)] cho dong xoa thuoc C (tam <= 0,5 s tu mep mot dong ghep)."""
    rows = r.get("rows") or []; g = [x for x in rows if x.get("via") == "ranh_gioi_ghep" and RC.is_segment(x)]
    if not g:
        return []
    J = joints(r); lo = np.asarray(LO[r["id"]], np.float32); out = []
    for k, x in enumerate(rows):
        if x.get("via") != "ranh_gioi_xoa" or not RC.is_segment(x):
            continue
        c = (float(x["start"]) + float(x["end"])) / 2
        if any(min(abs(c - float(y["start"])), abs(c - float(y["end"]))) <= TOL for y in g):
            out.append((k, float(sig(lo[min(int(round(c / DT)), len(lo) - 1)])), any(RC.joint_dist(j, x) <= TOL for j in J)))
    return out


def bo(r, drop):
    if not drop:
        return r
    return {**r, "rows": [x for k, x in enumerate(r.get("rows") or []) if k not in drop]}


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])) if len(pos) and len(neg) else float("nan")


TH = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


def w3(a):
    from experts.P4 import common as C
    LO = pickle.load(open(os.path.join(FT8, "day_ft_loai_tatca.pkl"), "rb")); it = C.items_nat()
    L = ["## W3 — NMS có điều kiện LOAI (tập C = dòng xoá tâm ≤ 0,5 s mép dòng ghép dự đoán)", "",
         "| ngôn ngữ | nền | \\|C\\| (đúng / sai) | AUC r | 7b nền | 7b oracle (bỏ mọi dòng sai của C) | 7b bỏ mù C |", "|---|---|---|---|---|---|---|"]
    res = {}
    for lg in ("vi", "en"):
        R = {s: rec(lg, s) for s in S3}; U = {s: {r["id"]: ung_vien(r, LO) for r in R[s]} for s in S3}; o = []
        for s in S3:
            rs = R[s]; u = U[s]; ok = [v for r in rs for v in u[r["id"]] if v[2]]; ng = [v for r in rs for v in u[r["id"]] if not v[2]]
            b0 = CH.chi(CH.vec(rs).sum(0))["7b"]
            orc = CH.chi(CH.vec([bo(r, {k for k, _, d in u[r["id"]] if not d}) for r in rs]).sum(0))["7b"]
            mu = CH.chi(CH.vec([bo(r, {k for k, _, _ in u[r["id"]]}) for r in rs]).sum(0))["7b"]
            A = auc([v[1] for v in ok], [v[1] for v in ng]); o.append((A, b0, orc, mu))
            L.append(f"| {lg} | {s} | {len(ok) + len(ng)} ({len(ok)} / {len(ng)}) | {A:.3f} | {b0:.4f} | {orc:.4f} | {mu:.4f} |")
        m = np.mean(o, 0); res[lg] = m
        L.append(f"| {lg} | **TB** | | **{m[0]:.3f}** | {m[1]:.4f} | **{m[2]:.4f}** | {m[3]:.4f} |")
        if lg == "vi":
            q = m[2] >= BASE["vi"]["7b"] + 0.02 and m[0] >= 0.75
            L += ["", f"Cổng W3-0 vi: (a) oracle {m[2]:.4f} ≥ {BASE['vi']['7b'] + 0.02:.4f} {'✓' if m[2] >= BASE['vi']['7b'] + 0.02 else '✗'}; (b) AUC {m[0]:.3f} ≥ 0,75 {'✓' if m[0] >= 0.75 else '✗'} ⇒ **{'QUA' if q else 'TRƯỢT'}**", ""]
            res["qua"] = q
    L.append("")
    if a.cham:
        L += w3_cham(LO, it)
    return L


def w3_cham(LO, it):
    """ban theta long fold -> records moi + G1-G4 (bootstrap tep 500 lan)."""
    L = ["### W3 bản θ lồng fold", ""]; NEW = {}
    for lg in ("vi", "en"):
        R = {s: rec(lg, s) for s in S3}; U = {s: {r["id"]: ung_vien(r, LO) for r in R[s]} for s in S3}
        fo = np.array([it[r["id"]]["fold"] for r in R[S3[0]]])
        V = {th: np.stack([CH.vec([bo(r, {k for k, p, _ in U[s][r["id"]] if p < th}) for r in R[s]]) for s in S3]) for th in TH}   # [3, N, 16]
        th_k = {}
        for k in range(5):
            m = fo != k; sc = {th: np.mean([CH.chi(V[th][j][m].sum(0))["7b"] for j in range(3)]) for th in TH}
            th_k[k] = max(TH, key=lambda t: (round(sc[t], 9), -t))
        L.append(f"- {lg}: θ theo fold {th_k}")
        NEW[lg] = np.stack([sum(V[th_k[k]][j] * (fo == k)[:, None] for k in range(5)) for j in range(3)])
        NEW[lg + "0"] = V[0.0]
        NEW[lg + "_real"] = np.array([r["expected"] == "01" for r in R[S3[0]]])
    L += [""] + bang_g(NEW)
    return L


def bang_g(NEW, B=500, g2="7b"):
    """G1-G4 tren ma tran vec [3, N, 16] (nen vs moi)."""
    rng = np.random.default_rng(0); L = ["| ngôn ngữ | chỉ tiêu | nền TB | mới TB | Δ | theo nền (mới) | P(Δ > 0) |", "|---|---|---|---|---|---|---|"]; R = {}
    for lg in ("vi", "en"):
        X0, X1, real = NEW[lg + "0"], NEW[lg], NEW[lg + "_real"]; ir, ie = np.where(real)[0], np.where(~real)[0]
        W = np.zeros((B, len(real)))
        for b in range(B):
            np.add.at(W[b], rng.choice(ir, len(ir)), 1); np.add.at(W[b], rng.choice(ie, len(ie)), 1)
        for k in ("7a", "7b", "10P4", "11P4"):
            p0 = [CH.chi(X0[j].sum(0))[k] for j in range(3)]; p1 = [CH.chi(X1[j].sum(0))[k] for j in range(3)]
            d = np.mean([CH.chi(W @ X1[j])[k] - CH.chi(W @ X0[j])[k] for j in range(3)], 0)
            R[(lg, k)] = (np.mean(p0), np.mean(p1)); L.append(f"| {lg} | {k} | {np.mean(p0):.4f} | {np.mean(p1):.4f} | {np.mean(p1) - np.mean(p0):+.4f} | {' / '.join('%.4f' % v for v in p1)} | {np.mean(d > 0):.2f} |")
        t0 = np.mean([X0[j][:, 0].sum() for j in range(3)]); t1 = np.mean([X1[j][:, 0].sum() for j in range(3)]); R[(lg, "that")] = (t0, t1)
        L.append(f"| {lg} | tệp thật bị báo | {t0:.1f} | {t1:.1f} | {t1 - t0:+.1f} | | |")
    g1 = all(R[(lg, "that")][1] <= R[(lg, "that")][0] + 1 for lg in ("vi", "en")); g2s = g2; g2 = R[("vi", g2s)][1] >= BASE["vi"][g2s] + 0.010
    g3 = all(R[("vi", k)][1] >= R[("vi", k)][0] - 0.005 for k in ("7a", "10P4", "11P4"))
    g4 = R[("en", "7b")][1] >= 0.65 and R[("en", "10P4")][1] >= 0.78 and all(R[("en", k)][1] >= R[("en", k)][0] - 0.005 for k in ("7b", "10P4"))
    L += ["", f"G1 {'✓' if g1 else '✗'} · G2 ({'7b vi ≥ 0,5788' if g2s == '7b' else '10P4 vi ≥ 0,6709'}) {'✓' if g2 else '✗'} · G3 {'✓' if g3 else '✗'} · G4 {'✓' if g4 else '✗'} ⇒ **{'QUA' if g1 and g2 and g3 and g4 else 'TRƯỢT'}**", ""]
    return L


# ---------------------------------------------------------------- W5 MK1 (mep kia)
GW = (1.0, 2.0, 3.0); GM = (0.0, 1.0, 2.0, 4.0)


def mk1(r, g, W, m):
    """doi toi da mot mep moi dong ghep toi dinh G6 manh hon (0,5 < |t - E| <= W, loi >= m)."""
    pk, _ = find_peaks(np.r_[-np.inf, g, -np.inf], distance=15); pk = pk - 1; tp = (pk + 0.5) * DT; rows = []
    for x in r.get("rows") or []:
        if x.get("via") != "ranh_gioi_ghep" or not RC.is_segment(x):
            rows.append(x); continue
        a0, a1 = float(x["start"]), float(x["end"]); best = None
        for E, ok in ((a0, tp < a1 - 0.2), (a1, tp > a0 + 0.2)):
            sE = float(g[max(0, int((E - 0.1) / DT)):int((E + 0.1) / DT) + 1].max(initial=-np.inf))
            c = ok & (np.abs(tp - E) > TOL) & (np.abs(tp - E) <= W)
            if c.any():
                k = int(np.argmax(np.where(c, g[pk], -np.inf))); gain = float(g[pk[k]]) - sE
                if gain >= m and (best is None or gain > best[0]):
                    best = (gain, E == a0, float(tp[k]))
        rows.append(x if best is None else {**x, ("start" if best[1] else "end"): best[2]})
    return {**r, "rows": rows}


def w5b(a):
    from experts.P4 import common as C
    G6 = nap("_g6"); it = C.items_nat(); R = {s: rec("vi", s) for s in S3}; fo = np.array([it[r["id"]]["fold"] for r in R[S3[0]]])
    P = [None] + [(W, m) for W in GW for m in GM]
    V = {p: np.stack([CH.vec([r if p is None else mk1(r, np.asarray(G6[r["id"]], np.float64), *p) for r in R[s]]) for s in S3]) for p in P}
    ch = {}
    for k in range(5):
        msk = fo != k; sc = {p: np.mean([CH.chi(V[p][j][msk].sum(0))["10P4"] for j in range(3)]) for p in P}
        ch[k] = max(P, key=lambda p: (round(sc[p], 9), p is None, -1 if p is None else p[1], 0 if p is None else -p[0]))
    L = ["## W5 bản MK1 (mép kia theo G6, (W, m) lồng fold)", "", f"- (W, m) theo fold: {ch}", "",
         "| (W, m) | 10P4 vi TB (cả tập, chỉ mô tả, KHÔNG dùng để chọn) |", "|---|---|"] + [f"| {p} | {np.mean([CH.chi(V[p][j].sum(0))['10P4'] for j in range(3)]):.4f} |" for p in P] + [""]
    NEW = {"vi": np.stack([sum(V[ch[k]][j] * (fo == k)[:, None] for k in range(5)) for j in range(3)]), "vi0": V[None], "vi_real": np.array([r["expected"] == "01" for r in R[S3[0]]])}
    E = [rec("en", s) for s in S3]; X = np.stack([CH.vec(e) for e in E]); NEW.update(en=X, en0=X, en_real=np.array([r["expected"] == "01" for r in E[0]]))
    return L + bang_g(NEW, g2="10P4")


# ---------------------------------------------------------------- W1 / W2
def nap(tag):
    return pickle.load(open(os.path.join(FT8, f"day_ft{tag}_tatca.pkl"), "rb")) if os.path.exists(os.path.join(FT8, f"day_ft{tag}_tatca.pkl")) else \
        {**pickle.load(open(os.path.join(FT8, f"day_ft{tag}.pkl"), "rb")), **pickle.load(open(os.path.join(FT8, f"day_ft{tag}_con.pkl"), "rb"))}


def prox(col, ids, real, fo, J):
    """thuoc cot buoc 0 -> (F1, P, R, so tep that co dong). col: id -> (T,) ; J: id -> [moc xoa]."""
    mx = {i: float(np.max(col[i])) for i in ids}; tp = fp = hit = nj = nr = 0
    for k in range(5):
        th = float(np.quantile([mx[i] for i in ids if real[i] and fo[i] != k], 0.995, method="higher"))
        for i in ids:
            if fo[i] != k:
                continue
            c = np.asarray(col[i], np.float64); pk, _ = find_peaks(np.r_[-np.inf, c, -np.inf], distance=15); pk = pk - 1
            t = (pk[c[pk] >= th] + 0.5) * DT; j = np.asarray(J.get(i, []), np.float64); nj += len(j)
            if real[i]:
                nr += bool(len(t))
            if len(t):
                ok = (np.abs(t[:, None] - j[None, :]) <= TOL).any(1) if len(j) else np.zeros(len(t), bool); tp += int(ok.sum()); fp += int((~ok).sum())
            if len(j):
                hit += int((np.abs(j[:, None] - t[None, :]) <= TOL).any(1).sum()) if len(t) else 0
    P = tp / max(tp + fp, 1); R = hit / max(nj, 1)
    return (2 * P * R / max(P + R, 1e-9), P, R, nr, tp, fp, hit, nj)


def q90_cal(L, lam=1.0, w=50):
    """L_cal tai moi khung (vector hoa theo dinh): L(t) - lam * Q90(L ngoai [t - 1 s, t + 1 s])."""
    out = np.full(len(L), -np.inf); pk, _ = find_peaks(np.r_[-np.inf, L, -np.inf], distance=15); pk = pk - 1   # ponytail: chi tai dinh cua L
    q_all = np.quantile(L, 0.9)
    for t in pk:
        m = np.r_[L[:max(0, t - w)], L[t + w + 1:]]
        out[t] = L[t] - lam * (np.quantile(m, 0.9) if len(m) >= 25 else q_all)
    return out


def w12(a):
    from sklearn.linear_model import LogisticRegression
    from experts.P4 import common as C
    it = C.items_nat(); D = [nap(t) for t in ("_w6b2", "_w6b2_s1", "_w6b2_s2")]; KC = nap("_kc"); LO = nap("_loai")
    L = ["## W1 / W2 — thước cột bước 0", "", "| ngôn ngữ | cột | F1 | P | R | tệp thật có dòng | dòng đúng / sai | mối bắt / mối |", "|---|---|---|---|---|---|---|---|"]; G = {}
    for lg in ("vi", "en"):
        rs = rec(lg, S3[0]); ids = [r["id"] for r in rs]; real = {r["id"]: r["expected"] == "01" for r in rs}; fo = {i: it[i]["fold"] for i in ids}
        J = {r["id"]: joints(r) for r in rs}
        Ld = {}
        for i in ids:
            v = [np.asarray(d[i], np.float64) for d in D]; n = min(len(x) for x in v + [np.asarray(KC[i]), np.asarray(LO[i])]); Ld[i] = np.mean([x[:n] for x in v], 0)
        kc = {i: np.asarray(KC[i], np.float64)[:len(Ld[i])] for i in ids}; lo = {i: np.asarray(LO[i], np.float64)[:len(Ld[i])] for i in ids}
        # nen 3 nen
        bs = []
        for s in S3:
            O = pickle.load(open(DUO.format(s=s), "rb")); bs.append(prox({i: np.asarray(O[i], np.float32)[:, 1] for i in ids}, ids, real, fo, J))
            L.append(f"| {lg} | nền {s} | {bs[-1][0]:.4f} | {bs[-1][1]:.4f} | {bs[-1][2]:.4f} | {bs[-1][3]} | {bs[-1][4]} / {bs[-1][5]} | {bs[-1][6]} / {bs[-1][7]} |")
        b = np.mean(bs, 0); L.append(f"| {lg} | **nền TB** | {b[0]:.4f} | {b[1]:.4f} | {b[2]:.4f} | {b[3]:.1f} | | |")
        pd = prox(Ld, ids, real, fo, J); L.append(f"| {lg} | L_dày | {pd[0]:.4f} | {pd[1]:.4f} | {pd[2]:.4f} | {pd[3]} | {pd[4]} / {pd[5]} | {pd[6]} / {pd[7]} |")
        # W1: alpha, beta long fold
        tab = []
        for i in ids:
            pk, _ = find_peaks(np.r_[-np.inf, Ld[i], -np.inf], distance=15); pk = pk - 1; j = np.asarray(J[i])
            y = (np.abs((pk + 0.5)[:, None] * DT - j[None, :]) <= TOL).any(1) if len(j) else np.zeros(len(pk), bool)
            tab += [(fo[i], Ld[i][p], kc[i][p], lo[i][p], int(yy)) for p, yy in zip(pk, y)]
        T = np.array(tab); ab = {}
        for k in range(5):
            m = T[:, 0] != k; w = LogisticRegression(C=1.0, max_iter=2000).fit(T[m, 1:4], T[m, 4]).coef_[0]; ab[k] = (w[1] / w[0] if w[0] > 0 else np.nan, w[2] / w[0] if w[0] > 0 else np.nan, w[0])
        S = {i: Ld[i] + ab[fo[i]][0] * kc[i] + ab[fo[i]][1] * lo[i] for i in ids}
        p1 = prox(S, ids, real, fo, J) if all(v[2] > 0 for v in ab.values()) else (np.nan,) * 8
        L.append(f"| {lg} | W1 S = L_dày + α L_KC + β L_LOAI | {p1[0]:.4f} | {p1[1]:.4f} | {p1[2]:.4f} | {p1[3]} | {p1[4]} / {p1[5]} | {p1[6]} / {p1[7]} |")
        p2 = prox({i: q90_cal(Ld[i]) for i in ids}, ids, real, fo, J)
        L.append(f"| {lg} | W2 L − Q90 | {p2[0]:.4f} | {p2[1]:.4f} | {p2[2]:.4f} | {p2[3]} | {p2[4]} / {p2[5]} | {p2[6]} / {p2[7]} |")
        G[lg] = dict(b=b, d=pd, w1=p1, w2=p2, ab=ab); print(lg, "alpha beta theo fold", {k: tuple(round(float(x), 3) for x in v) for k, v in ab.items()}, flush=True)
    L += ["", "α, β (w_dày) theo fold: " + "; ".join(f"{lg} " + ", ".join(f"f{k} ({v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f})" for k, v in G[lg]["ab"].items()) for lg in ("vi", "en")), ""]
    for nm in ("w1", "w2"):
        vi, en = G["vi"], G["en"]; ref = max(vi["b"][0], vi["d"][0])
        c1 = vi[nm][0] >= ref + 0.02; c2 = en[nm][0] >= en["b"][0] - 0.01; c3 = vi[nm][3] <= vi["b"][3] + 1 and en[nm][3] <= en["b"][3] + 1
        L.append(f"Cổng {nm.upper()}-0: F1 vi {vi[nm][0]:.4f} ≥ max(nền {vi['b'][0]:.4f}, L_dày {vi['d'][0]:.4f}) + 0,020 {'✓' if c1 else '✗'}; F1 en {en[nm][0]:.4f} ≥ nền {en['b'][0]:.4f} − 0,010 {'✓' if c2 else '✗'}; "
                 f"tệp thật vi {vi[nm][3]} / en {en[nm][3]} ≤ nền + 1 ({vi['b'][3]:.1f} / {en['b'][3]:.1f}) {'✓' if c3 else '✗'} ⇒ **{'QUA' if c1 and c2 and c3 else 'TRƯỢT'}**")
    L.append("")
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["w5", "w4", "w3", "w12", "w5b"]); ap.add_argument("--cham", action="store_true"); a = ap.parse_args()
    L = {"w5": w5, "w4": w4, "w3": w3, "w12": w12, "w5b": w5b}[a.cmd](a); s = "\n".join(L); print(s)
    os.makedirs(OUT, exist_ok=True); open(os.path.join(OUT, f"{a.cmd}{'_cham' if a.cham else ''}.md"), "w", encoding="utf-8").write(s + "\n")
