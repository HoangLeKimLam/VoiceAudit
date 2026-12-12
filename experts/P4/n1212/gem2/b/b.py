# -*- coding: utf-8 -*-
"""12/12 GEM2-B — KHO GOC (chi doc cay VA_i8du). Cach do khoa: lanes/P4/moi_0612/BAO_GEM2_B.md.
  nen                   tai lap W45 (records W4 + MK1) so N1211_WG.md
  q2a                   cau 2a: copy-paste hay cut-move (cm_twin Gemini tren thao tac ghep vs null tep that)
  m2len --lg vi|en      them LEN cho records M2 (cay rec_m2_<s>) nhu w4b.cham
  m2bang                M2 + MK1 -> cong #600 M2 (+ G1-G4 neu qua)
  m5 [--cm 0|1]         M5 tren W45 -> cong #600 M5 (+ G1-G4 neu qua)"""
import argparse, importlib.util, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path[:0] = [KHO, os.path.join(KHO, "experts/P4/n1210/chac"), os.path.join(KHO, "experts/P4/n1211/w")]
import chac as CH  # noqa: E402
import w as Wm  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402
VA = "/data/work/longvnm/local/VA_i8du/experts/P4"
CD = os.path.join(KHO, "experts/P4/cache/n1212_gem2b"); OUT = os.path.join(KHO, "experts/P4/n1212/gem2/b/out"); S3 = CH.S3; DT = 0.02
W4R = os.path.join(KHO, "experts/P4/cache/n1211_w/rec_{lg}_w4_{R}_{s}.pkl"); RR = {"vi": "R1", "en": "R0"}
MK = {0: (2.0, 4.0), 1: (3.0, 2.0), 2: (2.0, 2.0), 3: (2.0, 4.0), 4: (2.0, 4.0)}       # = n1211/wg/wg.py (W45)
WG = {"vi": {"7a": 0.8357, "7b": 0.5691, "10P4": 0.6746, "11P4": 0.8364, "that": 13.7}, "en": {"7a": 0.8806, "7b": 0.7094, "10P4": 0.8135, "11P4": 0.8675, "that": 17.3}}


def gem(n):
    f = {"m2": "step0_v2_m2_a1r_listwise_ranker.py", "m5": "step0_v2_m5_copymove_g6_disambiguator.py"}[n]
    sp = importlib.util.spec_from_file_location("gem_" + n, os.path.join(KHO, "experts/P4/n1212/gem2/goc", f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def ghi(ten, L):
    s = "\n".join(L); print(s); os.makedirs(OUT, exist_ok=True); open(os.path.join(OUT, ten), "w", encoding="utf-8").write(s + "\n")


def w45():
    """{lg: [records 3 nen]} nen hien hanh: vi W4 + MK1, en W4 (thu tu id = records W4 vft4v)."""
    from experts.P4 import common as C
    it = C.items_nat(); G6 = Wm.nap("_g6"); R = {}
    for lg in ("vi", "en"):
        d = [pickle.load(open(W4R.format(lg=lg, R=RR[lg], s=s), "rb")) for s in S3]; ids = [r["id"] for r in d[0]]
        d = [[{r["id"]: r for r in x}[i] for i in ids] for x in d]
        R[lg] = [[Wm.mk1(r, np.asarray(G6[r["id"]], np.float64), *MK[it[r["id"]]["fold"]]) for r in x] for x in d] if lg == "vi" else d
    return R, it, G6


def so(R, lg):
    X = np.stack([CH.vec(x) for x in R[lg]]); p = {k: [CH.chi(X[j].sum(0))[k] for j in range(3)] for k in ("7a", "7b", "10P4", "11P4")}
    p["that"] = [float(X[j][:, 0].sum()) for j in range(3)]; p["k10"] = [float(X[j][:, 10].sum()) for j in range(3)]; p["n10"] = [float(X[j][:, 11].sum()) for j in range(3)]
    return X, p


def nen(a):
    R, _, _ = w45(); L = ["## Tái lập W45 (records W4 + MK1) so `dem/N1211_WG.md`", "", "| ngôn ngữ | chỉ tiêu | vft4v / vft4vs1 / vft4vs2 | TB | WG | khớp |", "|---|---|---|---|---|---|"]; ok = True
    for lg in ("vi", "en"):
        _, p = so(R, lg)
        for k in ("7a", "7b", "10P4", "11P4", "that"):
            m = float(np.mean(p[k])); g = abs(m - WG[lg][k]) <= (0.05 if k == "that" else 5e-5); ok &= g
            L.append(f"| {lg} | {k} | {' / '.join('%.4f' % v for v in p[k])} | {m:.4f} | {WG[lg][k]} | {'✓' if g else '✗'} |")
        L.append(f"| {lg} | k10 / n10 | {' / '.join('%d/%d' % (u, v) for u, v in zip(p['k10'], p['n10']))} | | | |")
    L += ["", f"**TÁI LẬP {'ĐẠT' if ok else 'HỎNG'}**"]; ghi("nen.md", L)
    assert ok


# ---------------------------------------------------------------- q2a
def q2a(a):
    from sklearn.metrics import roc_auc_score
    from experts.P4 import common as C
    G = gem("m5"); R, it, _ = w45(); rng = np.random.default_rng(0)
    ops = []; donor = {}
    for r in R["vi"][0]:
        for e in (r.get("_m") or {}).get("edits") or []:
            if RC.edit_type(e) == "ghep" and RC.is_segment(e):
                ops.append((r["id"], float(e["start"]), float(e["end"]))); donor[e.get("donor_where")] = donor.get(e.get("donor_where"), 0) + 1
    real = [r["id"] for r in R["vi"][0] if r["expected"] == "01"]; dur = {i: os.path.getsize(it[i]["wav"]) / 32000 for i in real}
    pos = np.array([G.compute_copy_move_twin_corr(it[i]["wav"], t1, t2) for i, t1, t2 in ops])
    neg = []
    for i, t1, t2 in ops:
        d = t2 - t1; cand = [j for j in real if dur[j] >= 3 * d + 1.0]; j = cand[rng.integers(len(cand))]; s0 = rng.uniform(0, dur[j] - d - 0.1)
        neg.append(G.compute_copy_move_twin_corr(it[j]["wav"], s0, s0 + d))
    neg = np.array(neg); q99 = float(np.quantile(neg, 0.99)); fr = float(np.mean(pos > q99))
    auc = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
    bat = fr > 0.5
    L = ["## Câu 2a — ghép natvi (không VSS, records W45): copy-paste hay cut-move", "",
         f"- donor_where: {donor}", f"- {len(ops)} thao tác ghép; cm_twin (hàm Gemini) TB {pos.mean():.3f} trung vị {np.median(pos):.3f}; null (đoạn ngẫu nhiên cùng độ dài trong tệp thật) TB {neg.mean():.3f}, q99 {q99:.3f}",
         f"- thao tác ghép có cm_twin = 0 (đoạn < 0,3 s hoặc ≥ nửa tệp): {int((pos == 0).sum())}; null = 0: {int((neg == 0).sum())}",
         f"- **tỉ lệ «có bản sao» (cm_twin > q99 null) = {fr:.3f}**; AUC thao tác vs null {auc:.3f}; tỉ lệ > q95 null {float(np.mean(pos > np.quantile(neg, 0.95))):.3f}",
         f"- Luật khoá (BAO_GEM2_B): > 0,5 ⇒ copy-paste đa số ⇒ M5 BẬT cm_twin. **Quyết: cm_twin {'BẬT' if bat else 'TẮT'}**"]
    ghi("q2a.md", L); json_ = {"cm": int(bat), "fr": fr, "auc": auc}; pickle.dump(json_, open(os.path.join(OUT, "q2a.pkl"), "wb"))


# ---------------------------------------------------------------- m2
def m2len(a):
    CH.CD = CD; VAc = os.path.join(VA, "cache/n1212_gem2b")
    CH.variants = lambda lg: [("m2", 1.0 if lg == "vi" else 0.995, (RR[lg],), lambda s: os.path.join(VAc, f"rec_m2_{s}.pkl"))]
    CH.cham(a)


def m2bang(a):
    from experts.P4 import common as C
    R, it, G6 = w45(); ids = [r["id"] for r in R["vi"][0]]; N = []
    for s in S3:
        d = {r["id"]: r for r in pickle.load(open(os.path.join(CD, f"rec_vi_m2_R1_{s}.pkl"), "rb"))}
        N.append([Wm.mk1(d[i], np.asarray(G6[i], np.float64), *MK[it[i]["fold"]]) for i in ids])
    en_m2 = [pickle.load(open(os.path.join(VA, f"cache/n1212_gem2b/rec_m2_{s}.pkl"), "rb"))["en"] for s in S3]
    en_w4 = [pickle.load(open(os.path.join(VA, f"cache/n1211_w/rec_w4_{s}.pkl"), "rb"))["en"] for s in S3]
    en_same = all(CH.vec(x).tolist() == CH.vec(y).tolist() for x, y in zip(en_m2, en_w4))
    X0, p0 = so(R, "vi"); X1, p1 = so({"vi": N}, "vi")
    dk = np.mean(p1["k10"]) - np.mean(p0["k10"]); d10 = np.mean(p1["10P4"]) - np.mean(p0["10P4"]); d11 = np.mean(p1["11P4"]) - np.mean(p0["11P4"])
    t_ok = np.mean(p1["that"]) <= np.mean(p0["that"]) and all(b <= a for a, b in zip(p0["that"], p1["that"]))
    c1, c2, c3 = dk >= 16 and d10 >= 0.0115, d11 >= -0.004, t_ok; q = c1 and c2 and c3
    L = ["## M2 — A1R xếp hạng nhóm (cổng #600), vi sau LEN + MK1, TB 3 nền", "",
         "| chỉ tiêu vi | W45 (theo nền) | M2 (theo nền) | Δ TB |", "|---|---|---|---|"]
    for k in ("7a", "7b", "10P4", "11P4", "that", "k10"):
        L.append(f"| {k} | {' / '.join('%.4f' % v for v in p0[k])} | {' / '.join('%.4f' % v for v in p1[k])} | {np.mean(p1[k]) - np.mean(p0[k]):+.4f} |")
    L += ["", f"- en: records trước LEN M2 trùng W4 (vec từng tệp): {'✓' if en_same else '✗'} ⇒ en = W45",
          f"- (i) gỡ ròng ≥ +16 dòng / nền: Δk10 TB {dk:+.1f} ({' / '.join('%+d' % (b - a) for a, b in zip(p0['k10'], p1['k10']))}) và Δ10P4 vi {d10:+.4f} ≥ +0,0115 ⇒ {'✓' if c1 else '✗'}",
          f"- (ii) Δ11P4 vi {d11:+.4f} ≥ −0,004 ⇒ {'✓' if c2 else '✗'}", f"- (iii) tệp 01 vi {' / '.join('%d' % v for v in p0['that'])} → {' / '.join('%d' % v for v in p1['that'])} ⇒ {'✓' if c3 else '✗'}",
          f"", f"**M2 bước 0: {'QUA' if q else 'TRƯỢT'}**", ""]
    if q:
        E = np.stack([CH.vec(x) for x in R["en"]]); real = lambda lg: np.array([r["expected"] == "01" for r in R[lg][0]])  # noqa: E731
        L += ["### G1–G4 (#581) so W45", ""] + Wm.bang_g({"vi0": X0, "vi": X1, "en0": E, "en": E, "vi_real": real("vi"), "en_real": real("en")}, g2="10P4")
    ghi("m2.md", L)


# ---------------------------------------------------------------- m5
def m5(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    G = gem("m5"); R, it, G6 = w45(); cm = bool(pickle.load(open(os.path.join(OUT, "q2a.pkl"), "rb"))["cm"]) if a.cm is None else bool(a.cm)
    ids = [r["id"] for r in R["vi"][0]]; fo = {i: it[i]["fold"] for i in ids}
    pure = {r["id"] for r in R["vi"][0] if (lambda t: t and all(x == "xoa" for x in t))([RC.edit_type(e) for e in (r.get("_m") or {}).get("edits") or [] if RC.edit_type(e) in ("ghep", "xoa") and RC.is_segment(e)])}
    tw = {}
    NEW = []; L = [f"## M5 — phân định ghép–xoá copy-move (cổng #600), cm_twin {'BẬT' if cm else 'TẮT'} (luật câu 2a)", ""]; per = []
    for j, s in enumerate(S3):
        O = pickle.load(open(os.path.join(VA, f"oof/w4g0_{s}.pkl"), "rb")); XO = pickle.load(open(os.path.join(VA, f"oof/h6w6b2m3mulcqg_{s}.pkl"), "rb"))
        gl, xl = [], []
        for n, r in enumerate(R["vi"][j]):
            i = r["id"]; ed = [(e, RC.edit_type(e)) for e in (r.get("_m") or {}).get("edits") or [] if RC.is_segment(e)]
            for k, x in enumerate(RC.live_rows(r)):
                if not RC.is_segment(x):
                    continue
                t = RC.row_type(x)
                if t == "ghep":
                    gl.append((n, k, i, float(x["start"]), float(x["end"]), any(tt == "ghep" and RC.seg_match(e, x, "ghep") for e, tt in ed)))
                elif t == "xoa":
                    xl.append((n, k, i, (float(x["start"]) + float(x["end"])) / 2, any(tt == "xoa" and RC.seg_match(e, x, "xoa") for e, tt in ed)))
        # 8 dac trung (= extract_ghep_island_features; score_ghep = max cot ghep bound W4 trong [i0 - 2, i1 + 2])
        F = np.zeros((len(gl), 8), np.float32)
        for q, (n, k, i, t1, t2, _) in enumerate(gl):
            c = np.asarray(O[i], np.float32)[:, 0]; i0 = max(0, int(round(t1 / DT))); i1 = max(i0 + 1, int(round(t2 / DT)))
            sg = float(c[max(0, i0 - 2):min(len(c), i1 + 3)].max()) if i0 - 2 < len(c) else 0.0; dur = max(0.02, t2 - t1)
            g6 = np.asarray(G6[i], np.float32); j0, j1 = min(len(g6) - 1, i0), min(len(g6), i1); seg = g6[j0:j1]; gm = float(np.mean(seg)) if len(seg) else 0.0
            m0 = j0 + (j1 - j0) // 4; m1 = max(m0 + 1, j1 - (j1 - j0) // 4); gmin = float(np.min(g6[m0:m1])) if m1 <= len(g6) else gm
            xo = np.asarray(XO[i], np.float32)[:, 1]
            xs = float(np.max(xo[max(0, i0 - 6):min(len(xo), i0 + 7)])) if i0 - 6 < len(xo) else 0.0; xe = float(np.max(xo[max(0, i1 - 6):min(len(xo), i1 + 7)])) if i1 - 6 < len(xo) else 0.0
            em = min(xs, xe); es = em / (max(xs, xe) + 1e-4) if max(xs, xe) > 0 else 0.0
            if cm and (i, t1, t2) not in tw:
                tw[(i, t1, t2)] = G.compute_copy_move_twin_corr(it[i]["wav"], t1, t2)
            F[q] = [sg, dur, gm, gmin, gm * dur, em, es, tw.get((i, t1, t2), 0.0) if cm else 0.0]
        F = np.nan_to_num(F, nan=0.0, posinf=20.0, neginf=-20.0)
        gy = np.array([g[5] for g in gl], int); gf = np.array([fo[g[2]] for g in gl]); p = np.full(len(gl), np.nan)
        for k in range(5):
            tr, va = gf != k, gf == k
            if len(np.unique(gy[tr])) < 2:
                p[va] = 0.5; continue
            sc = StandardScaler(); p[va] = LogisticRegression(C=0.5, max_iter=500).fit(sc.fit_transform(F[tr]), gy[tr]).predict_proba(sc.transform(F[va]))[:, 1]
        drop = {}; sup = np.zeros(len(xl), bool); xf = np.array([fo[x[2]] for x in xl]); tl = []
        xy0 = np.array([x[4] for x in xl], bool); ea = {}
        for g in gl:
            ea.setdefault(g[2], []).extend([g[3], g[4]])
        near = np.array([any(abs(x[3] - v) <= 0.25 for v in ea.get(x[2], [])) for x in xl], bool)
        from sklearn.metrics import roc_auc_score
        for k in range(5):
            fg = p[(gf != k) & (gy == 0)]; tau = max(0.85, float(np.quantile(fg, 0.98))) if len(fg) > 5 else 0.90
            tl.append(f"f{k} τ {tau:.3f} dòng ≥ τ {int(((gf == k) & (p >= tau)).sum())}/{int((gf == k).sum())}")
            edg = {}
            for q in np.where((gf == k) & (p >= tau))[0]:
                edg.setdefault(gl[q][2], []).extend([gl[q][3], gl[q][4]])
            for q in np.where(xf == k)[0]:
                e = edg.get(xl[q][2])
                if e and any(abs(xl[q][3] - v) <= 0.25 for v in e):
                    sup[q] = True; drop.setdefault(xl[q][0], set()).add(xl[q][1])
        xy = np.array([x[4] for x in xl], bool); sfp, stp = int((sup & ~xy).sum()), int((sup & xy).sum())
        pd_ = 0
        for i in pure:
            m = np.array([x[2] == i for x in xl], bool)
            if (m & xy).any() and not (m & xy & ~sup).any():
                pd_ += 1
        # bo dong: chi so k cua live_rows == chi so trong r["rows"] khi final != 04 (live_rows = rows)
        NEW.append([Wm.bo(r, drop.get(n, set())) if r.get("final") != "04" else r for n, r in enumerate(R["vi"][j])])
        per.append((sfp, stp, sfp / max(1, stp), pd_, len(gl), int(gy.sum()), len(xl), int(xy.sum())))
        L.append(f"- {s}: dòng ghép {len(gl)} (TP {int(gy.sum())}), dòng xoá {len(xl)} (TP {int(xy.sum())}); dập FP {sfp} / TP {stp} (tỉ số {sfp / max(1, stp):.2f}); tệp thuần xoá rớt {pd_}")
        L.append(f"  - chẩn đoán (không phải cổng): AUC OOF p(ghép đúng) {roc_auc_score(gy, p):.3f}; {'; '.join(tl)}; dòng xoá ≤ 0,25 s mép MỌI dòng ghép đã giải mã: FP {int((near & ~xy0).sum())} / TP {int((near & xy0).sum())}")
    X0, p0 = so(R, "vi"); X1, p1 = so({"vi": NEW}, "vi")
    d7b = np.mean(p1["7b"]) - np.mean(p0["7b"]); d10 = np.mean(p1["10P4"]) - np.mean(p0["10P4"]); rat = float(np.mean([x[2] for x in per])); pdm = max(x[3] for x in per)
    t_ok = np.mean(p1["that"]) <= np.mean(p0["that"]) and all(b <= a for a, b in zip(p0["that"], p1["that"]))
    c = [d7b >= 0.015, d10 >= 0.0, rat >= 6.0, pdm <= 1, t_ok]; q = all(c)
    L += ["", "| chỉ tiêu vi | W45 (theo nền) | M5 (theo nền) | Δ TB |", "|---|---|---|---|"]
    for k in ("7a", "7b", "10P4", "11P4", "that"):
        L.append(f"| {k} | {' / '.join('%.4f' % v for v in p0[k])} | {' / '.join('%.4f' % v for v in p1[k])} | {np.mean(p1[k]) - np.mean(p0[k]):+.4f} |")
    L += ["", f"- 7b vi Δ {d7b:+.4f} ≥ +0,015 {'✓' if c[0] else '✗'} · 10P4 vi Δ {d10:+.4f} ≥ 0 {'✓' if c[1] else '✗'} · FP/TP dập {rat:.2f} ≥ 6,0 {'✓' if c[2] else '✗'} · "
          f"tệp thuần xoá rớt max {pdm} ≤ 1 {'✓' if c[3] else '✗'} · tệp 01 vi {' / '.join('%d' % v for v in p0['that'])} → {' / '.join('%d' % v for v in p1['that'])} {'✓' if c[4] else '✗'}", "",
          f"**M5 bước 0: {'QUA' if q else 'TRƯỢT'}**", ""]
    if q:
        E = np.stack([CH.vec(x) for x in R["en"]]); real = lambda lg: np.array([r["expected"] == "01" for r in R[lg][0]])  # noqa: E731
        L += ["### G1–G4 (#581) so W45", ""] + Wm.bang_g({"vi0": X0, "vi": X1, "en0": E, "en": E, "vi_real": real("vi"), "en_real": real("en")}, g2="7b")
    ghi(f"m5{'' if a.cm is None else '_cm%d' % a.cm}.md", L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["nen", "q2a", "m2len", "m2bang", "m5"]); ap.add_argument("--lg", default="vi"); ap.add_argument("--cm", type=int)
    a = ap.parse_args(); {"nen": nen, "q2a": q2a, "m2len": m2len, "m2bang": m2bang, "m5": m5}[a.cmd](a)
