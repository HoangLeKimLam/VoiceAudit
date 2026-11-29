# -*- coding: utf-8 -*-
"""P4 25/10 (CONTEXT §19.2) — giai ma CAP cho ghep + nguong theo do dai tep bang thong ke cuc tri (EVT). Chi doc OOF.
  cap  : OOF natvi / naten goc. Thong ke tep = max_{15 <= j-i <= 250 khung} min(dinh_i, dinh_j) tren cot ghep (dinh cach >= 0,3 s, cao >= 0,02);
         nguong = phan vi 99,5 % tren tep THAT cung ngon ngu, fold khac (= ngan sach 0,5 % nhu DK.nguong) -> 1 dong ghep [t_i, t_j].
         So voi giai ma chuan (detect.decode_file o nguong DK.nguong): % ghep bat dung, vu oan tep that, Req 10 (2 mep <= 500 ms), IoU.
  dai  : bo dev tep dai (amilong, p4_tepdai_dev_en, p4_tepdai_dev_vi). Ba cach nguong cho moi cot:
         (s)  nguong chuan tu tep ngan (khong theo do dai);
         (c1) EVT toan cuc: GPD tren dinh (logit) cua tep THAT ngan cung ngon ngu fold khac (vuot phan vi 95 %); tep co n dinh dung nguong t_n
              voi 1 - (1 - q(t_n))^n = 0,005  (q = xac suat mot dinh vuot t)  -> tu dong tang theo do dai;
         (c2) p-value theo duoi CUA CHINH TEP (kieu DSPOT): logit tru trung vi truot 3 s, GPD tren dinh vuot phan vi 85 % (bo 2 cum cao nhat),
              p_tep = 1 - (1 - p_dinh_cao_nhat)^N < 0,005 -> bao dinh cao nhat; < 20 dinh vuot (hoac < 60 dinh) -> dung (c1).
         Bao: % thao tac ghep / xoa bat dung, vu oan tep that dai; kem kiem (c1) giu ~0,5 % tren tep NGAN (OOF fold khac).
  uoc  : beta = do doc logit(max tep that) theo ln T; theta (Ferro-Segers) tren khoang cach giua cac khung vuot.
  PYTHONPATH=. python -X utf8 experts/P4/do_cuc_tri.py cap | dai | uoc     -> experts/P4/dem/CUC_TRI_{CAP,DAI,UOC}.md"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import genpareto

from experts.P4 import common as C

ALPHA, LO, HI, FLOOR = 0.005, 15, 250, 0.02
EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def dinh(col: np.ndarray, floor: float = FLOOR) -> tuple[np.ndarray, np.ndarray]:
    pk, pr = find_peaks(np.asarray(col, float), height=floor, distance=C.D.MAXD)
    return pk, pr["peak_heights"]


def cap(col: np.ndarray) -> tuple[float, tuple | None]:
    """(min cao nhat cua cap dinh cach LO..HI khung, (i, j)) (ham thuan)."""
    pk, h = dinh(col)
    best, ij = -1.0, None
    for a in range(len(pk)):
        for b in range(a + 1, len(pk)):
            d = pk[b] - pk[a]
            if d > HI:
                break
            if d >= LO and min(h[a], h[b]) > best:
                best, ij = float(min(h[a], h[b])), (int(pk[a]), int(pk[b]))
    return best, ij


def nguong_tep(vals: dict, real: dict, q: float = ALPHA) -> dict:
    """{(lang, fold): phan vi 1-q cua vals tren tep that cung ngon ngu fold khac}."""
    out = {}
    for lg in {v[0] for v in real.values()}:
        for f in range(5):
            v = [vals[i] for i, (l, fo) in real.items() if i in vals and l == lg and fo != f]
            out[(lg, f)] = float(np.quantile(v, 1 - q))
    return out


def nap_arm(arm: str):
    if arm == "fuse1":
        return {i: v[:, :2].astype(np.float32) for i, v in C.fuse1().items()}
    return {i: np.asarray(v, np.float32) for i, v in pickle.load(open(os.path.join(C.OOF_DIR, "fcombo_v_vbal.pkl"), "rb")).items()}


def ghep_edits(meta: dict) -> list:
    from v6.natural import req_check as RC
    return [e for e in meta.get("edits", []) if str(e.get("level2", "")).startswith("03") and RC.is_segment(e) and RC.edit_type(e) == "ghep"]


def danh_gia_dong(rows_by: dict, items: dict, ids: list) -> dict:
    """{lang: [bat, n, req10, iou_sum, vu_oan, n_that]} cho cot ghep."""
    from v6.natural import req_check as RC
    out = defaultdict(lambda: [0, 0, 0, 0.0, 0, 0])
    for i in ids:
        it = items[i]; lg = it["meta"]["lang"][:2]; rows = rows_by.get(i, [])
        g = [x for x in rows if RC.row_type(x) == "ghep"]
        if it["real"]:
            out[lg][5] += 1; out[lg][4] += bool(g)
            continue
        for e in ghep_edits(it["meta"]):
            out[lg][1] += 1
            m = [x for x in g if RC.seg_match(e, x, "ghep")]
            out[lg][0] += bool(m)
            out[lg][2] += any(RC.edge_ok(e, x, "ghep") for x in m)
            out[lg][3] += max([RC.iou((x["start"], x["end"]), (e["start"], e["end"])) for x in m], default=0.0)
    return out


def bang_cap() -> None:
    from experts.P4 import do_dieu_kien as DK
    items = C.items_nat()
    real = {i: (it["meta"]["lang"][:2], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    L = ["# Giai ma CAP cho ghep — OOF natvi / naten goc, ngan sach 0,5 % (CONTEXT §19.2)", "",
         "| arm | lang | cach | ghep bat dung | Req 10 ghep | IoU TB (bat duoc) | vu oan ghep tep that |", "|---|---|---|---|---|---|---|"]
    for arm in ("fuse1", "verify_v1"):
        P = nap_arm(arm)
        ids = [i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and i in P]
        th = DK.nguong(P, {i: (items[i]["meta"]["lang"], items[i]["fold"]) for i in real if i in P})
        std = {i: C.D.decode_file(P[i], th[(items[i]["meta"]["lang"], items[i]["fold"])], len(P[i]) * C.DT) for i in ids}
        cs = {i: cap(P[i][:, 0]) for i in ids}
        thc = nguong_tep({i: cs[i][0] for i in ids}, {i: v for i, v in real.items() if i in P})
        pr = {}
        for i in ids:
            s, ij = cs[i]
            t = thc[(items[i]["meta"]["lang"][:2], items[i]["fold"])]
            pr[i] = [{"level2": "03_ghep_giong_that", "kind": "segment", "start": (ij[0] + 0.5) * C.DT, "end": (ij[1] + 0.5) * C.DT, "via": "ranh_gioi_ghep"}] if ij and s >= t else []
        for lab, rb in (("chuan", std), ("cap", pr)):
            for lg, (k, n, r10, iou, fa, nt) in sorted(danh_gia_dong(rb, items, ids).items()):
                L.append(f"| {arm} | {lg} | {lab} | {k}/{n} = {k / max(n, 1):.1%} | {r10 / max(n, 1):.3f} | {iou / max(k, 1):.3f} | {fa}/{nt} = {fa / max(nt, 1):.1%} |")
        L.append(f"| {arm} | | nguong cap trung vi | {np.median(list(thc.values())):.3f} (chuan cot ghep {np.median([v[0] for v in th.values()]):.3f}) | | | |")
    p = os.path.join(C.DEM, "CUC_TRI_CAP.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L)); print("->", p)


# ---------------- EVT ----------------
def duoi(real_ids: list, P: dict, c: int):
    """GPD tren dinh logit cua tep that: (u, ty le vuot, c, scale); n dinh moi tep."""
    H = np.concatenate([logit(dinh(P[i][:, c])[1]) for i in real_ids] + [np.zeros(0)])
    u = float(np.quantile(H, 0.95))
    ex = H[H > u] - u
    sh, _, sc = genpareto.fit(ex, floc=0)
    return u, len(ex) / len(H), sh, sc


def nguong_n(n: int, tail) -> float:
    """t (logit) sao cho tep n dinh co xac suat vu oan ALPHA (ham thuan)."""
    u, r, sh, sc = tail
    qs = 1 - (1 - ALPHA) ** (1 / max(n, 1))
    if qs >= r:
        return u
    return float(u + genpareto.ppf(1 - qs / r, sh, scale=sc))


def p_tep(col: np.ndarray) -> tuple[float, int] | None:
    """(p-value tep, khung dinh cao nhat) theo duoi cua chinh tep; None neu < 60 dinh hoac < 20 dinh vuot (ham thuan)."""
    from scipy.ndimage import median_filter
    z = logit(col)
    r = z - median_filter(z, size=151, mode="nearest")
    pk, pr = find_peaks(r, distance=C.D.MAXD)
    if len(pk) < 60:
        return None
    h = pr["peaks"] if "peaks" in pr else r[pk]
    u = np.quantile(h, 0.85)
    order = np.argsort(-h)
    top = int(pk[order[0]])
    ex = np.sort(h[h > u] - u)[::-1][2:]
    if len(ex) < 20:
        return None
    sh, _, sc = genpareto.fit(ex, floc=0)
    p1 = (len(ex) + 2) / len(h) * (1 - genpareto.cdf(h[order[0]] - u, sh, scale=sc))
    return float(1 - (1 - p1) ** len(h)), top


def bang_dai() -> None:
    from experts.P4 import do_dieu_kien as DK
    from v6.natural import req_check as RC
    items = C.items_nat()
    realS = {i: (it["meta"]["lang"][:2], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    L = ["# Nguong theo do dai tep (EVT) — bo dev tep dai, KHONG lencal (CONTEXT §19.2)", "",
         "(s) nguong chuan tep ngan · (c1) GPD dinh tep that ngan, nguong theo so dinh cua tep · (c2) p-value theo duoi cua chinh tep (DSPOT).", ""]
    for arm in ("fuse1", "verify_v1"):
        P = nap_arm(arm)
        rS = {i: v for i, v in realS.items() if i in P}
        th = DK.nguong(P, {i: (items[i]["meta"]["lang"], items[i]["fold"]) for i in rS})
        tails = {(lg, f, c): duoi([i for i, (l, fo) in rS.items() if l == lg and fo != f], P, c) for lg in ("vi", "en") for f in range(5) for c in (0, 1)}
        # kiem (c1) tren tep NGAN: vu oan theo cot o fold khac
        fa = defaultdict(lambda: [0, 0])
        for i, (lg, f) in rS.items():
            for c in (0, 1):
                n = len(dinh(P[i][:, c])[0])
                t = nguong_n(n, tails[(lg, f, c)])
                fa[(lg, c)][1] += 1; fa[(lg, c)][0] += bool(n) and logit(P[i][:, c].max()) >= t
        L.append(f"## {arm}\n\nKiem (c1) tren tep NGAN that (OOF fold khac, muc tieu 0,5 %/cot): " + ", ".join(f"{lg} {'ghep' if c == 0 else 'xoa'} {k}/{n} = {k / n:.2%}" for (lg, c), (k, n) in sorted(fa.items())))
        L += ["", "| bo | cach | ghep bat dung | xoa bat dung | vu oan tep that dai | nguong logit TB (ghep / xoa) |", "|---|---|---|---|---|---|"]
        for bo in ("amilong", "p4_tepdai_dev_en", "p4_tepdai_dev_vi"):
            recs = [r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("lockbox")]
            S = pickle.load(open(os.path.join(C.OOF_DIR, f"{'fuse1' if arm == 'fuse1' else 'fcombo'}_{bo}.pkl"), "rb"))
            for cach in ("s", "c1", "c2"):
                cnt = defaultdict(lambda: [0, 0]); ths = defaultdict(list)
                for r in recs:
                    if r["id"] not in S:
                        continue
                    Q = np.asarray(S[r["id"]], np.float32)[:, :2]
                    lg, f = r["meta"]["lang"][:2], C.D.person_fold(r["meta"])
                    tt = []
                    for c in (0, 1):
                        if cach == "s":
                            t = th[(r["meta"]["lang"], f)][c]
                        else:
                            t1 = 1 / (1 + np.exp(-nguong_n(len(dinh(Q[:, c])[0]), tails[(lg, f, c)])))
                            t = t1
                            if cach == "c2":
                                pv = p_tep(Q[:, c])
                                if pv is not None:
                                    t = float(Q[pv[1], c]) - 1e-6 if pv[0] < ALPHA else 1.01
                        tt.append(t); ths[c].append(logit(min(t, 1 - EPS)))
                    rows = [{**x, "kind": "segment"} for x in C.D.decode_file(Q, tuple(tt), len(Q) * C.DT)]
                    e03 = [e for e in r["meta"].get("edits", []) if str(e.get("level2", "")).startswith("03")]
                    if not e03:
                        cnt["vu_oan"][1] += 1; cnt["vu_oan"][0] += bool(rows)
                    for e in e03:
                        typ = RC.edit_type(e); cnt[typ][1] += 1; cnt[typ][0] += RC.edit_detected(e, rows)
                cell = lambda k: f"{cnt[k][0]}/{cnt[k][1]} = {cnt[k][0] / max(cnt[k][1], 1):.0%}"   # noqa: E731
                L.append(f"| {bo} | {cach} | {cell('ghep')} | {cell('xoa')} | {cell('vu_oan')} | {np.mean(ths[0]):.2f} / {np.mean(ths[1]):.2f} |")
        L.append("")
    p = os.path.join(C.DEM, "CUC_TRI_DAI.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L)); print("->", p)


def bang_uoc() -> None:
    items = C.items_nat()
    L = ["# Uoc beta (logit max tep that ~ ln T) va theta (Ferro-Segers) (CONTEXT §19.2)", "",
         "| arm | cot | lang | n tep | beta (OLS) | beta (phan vi 90 % theo bin ln T) | theta |", "|---|---|---|---|---|---|---|"]
    longs = []
    for bo in ("amilong", "p4_tepdai_dev_en", "p4_tepdai_dev_vi"):
        longs += [(bo, r) for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
                  if not r["meta"].get("lockbox") and not [e for e in r["meta"].get("edits", []) if str(e.get("level2", "")).startswith("03")]]
    for arm in ("fuse1", "verify_v1"):
        P = nap_arm(arm)
        S = {bo: pickle.load(open(os.path.join(C.OOF_DIR, f"{'fuse1' if arm == 'fuse1' else 'fcombo'}_{bo}.pkl"), "rb")) for bo in ("amilong", "p4_tepdai_dev_en", "p4_tepdai_dev_vi")}
        for c in (0, 1):
            for lg in ("vi", "en"):
                xs, ys, gaps = [], [], []
                cols = [P[i][:, c] for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"] and i in P and it["meta"]["lang"][:2] == lg]
                cols += [np.asarray(S[bo][r["id"]], np.float32)[:, c] for bo, r in longs if r["id"] in S[bo] and r["meta"]["lang"][:2] == lg]
                allf = np.concatenate(cols)
                u = np.quantile(allf, 0.99)
                for col in cols:
                    xs.append(np.log(len(col))); ys.append(logit(col.max()))
                    w = np.flatnonzero(col > u)
                    if len(w) > 1:
                        gaps += list(np.diff(w))
                xs, ys = np.array(xs), np.array(ys)
                b_ols = float(np.polyfit(xs, ys, 1)[0])
                bins = np.quantile(xs, np.linspace(0, 1, 6))
                qx, qy = [], []
                for a, b in zip(bins[:-1], bins[1:]):
                    m = (xs >= a) & (xs <= b)
                    if m.sum() >= 20:
                        qx.append(xs[m].mean()); qy.append(np.quantile(ys[m], 0.9))
                b_q = float(np.polyfit(qx, qy, 1)[0]) if len(qx) >= 2 else float("nan")
                g = np.array(gaps, float)
                if len(g) > 1:
                    th_ = min(1, 2 * g.sum() ** 2 / ((len(g) - 1) * (g ** 2).sum())) if g.max() <= 2 else \
                        min(1, 2 * (g - 1).sum() ** 2 / ((len(g) - 1) * ((g - 1) * (g - 2)).sum()))
                else:
                    th_ = float("nan")
                L.append(f"| {arm} | {'ghep' if c == 0 else 'xoa'} | {lg} | {len(xs)} | {b_ols:.3f} | {b_q:.3f} | {th_:.3f} |")
    p = os.path.join(C.DEM, "CUC_TRI_UOC.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L)); print("->", p)


def selftest() -> None:
    col = np.zeros(400, np.float32); col[100] = 0.9; col[200] = 0.7; col[390] = 0.95
    s, ij = cap(col)
    assert abs(s - 0.7) < 1e-6 and ij == (100, 200), (s, ij)            # (200, 390) cach 190 -> min 0,7 cung bang; giu cap dau
    tail = (0.0, 0.05, 0.1, 1.0)
    assert nguong_n(100, tail) > nguong_n(10, tail)                   # nhieu dinh hon -> nguong cao hon
    rng = np.random.default_rng(0)
    x = 1 / (1 + np.exp(-rng.normal(-4, 1, 6000)))
    assert p_tep(x.astype(np.float32)) is not None
    print("do_cuc_tri selftest dat")


if __name__ == "__main__":
    {"cap": bang_cap, "dai": bang_dai, "uoc": bang_uoc, "selftest": selftest}[sys.argv[1] if sys.argv[1:] else "selftest"]()
