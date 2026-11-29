# -*- coding: utf-8 -*-
"""P4 - KENH CAP DINH cong them (OR) cho cot ghep, chia ngan sach (h04 y 1 + h08 I1; NGHIEN_CUU_0911 Pha A2, Long duyet 09/11).
Cau hinh KHOA TRUOC (ban 5/5 fold cua h04): ngan sach kenh ghep f03 chia = DON DINH o f03 - q2 + CAP DINH o q2 = 0,1 %; kenh xoa giu f03.
  diem cap 'B' = sqrt(min(h1, h2) * trung binh cot 4 «doan ghep» giua hai dinh), xet 8 dinh cot ghep cao nhat (cach >= 0,3 s), cap cach 0,3-5 s;
  'A' = min(h1, h2) (khong cot 4; ban h08 dung min logit - cung thu hang).
  Nguong cap = phan vi 1 - q2 cua max diem cap tren tep THAT cung ngon ngu, fold KHAC (= Ctx9.th, ton trong drop_real_src).
  Dong cap [t1, t2] chi them khi khong chong > 30 % dong ghep co san; nm = nguong don + bien vuot -> cap_rows xep chung.
  Ap cho MOI do dai tep (gop luat «don HOAC cap» tep > 30 s cua h08: cung co che; nguong dat tren tep that ngan, fold khac).
patch(q2, diem) va Ctx9.rows03 (goi rows03 DANG CO - vd giai_ma_v3.patch - voi nguong ghep f03 - q2, roi them dong cap); tra ham undo.
  python -m experts.P4.kenh_cap bao [--bounds gt_p4_t5 gt_p4_fcombo t2n] [--f03 0.004] [--oof-dir <thu muc tam>]  -> experts/P4/dem/KENH_CAP.md
     (bound khong co trong .tmp_v6/cache: ghep tu experts/P4/oof/<ten>.pkl vao fuse1, ghi vao --oof-dir - KHONG ghi .tmp_v6)
  python -m experts.P4.kenh_cap selftest"""
from __future__ import annotations

import argparse
import gc
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.signal import find_peaks

from experts.P4 import common as C

DT = C.DT
Q2, DIEM = 0.001, "B"
TOP, DMIN, DMAX, OVL = 8, 15, 250, 0.3            # 8 dinh; cap cach 15-250 khung (0,3-5 s); chong > 30 % -> khong them
V3 = (0.15, 0.5, 0.2, 0.2, False, 0.1, None)     # giai_ma_v3 dang dung (tau, cap, bam, gan, lech, rong, capho)


# ---------------- ham thuan ----------------
def diem_cap(P: np.ndarray, diem: str = DIEM) -> tuple:
    """(diem cap tot nhat, (i, j) khung | None) cua mot tep. P: (T, >= 1) - cot 0 ghep, cot 4 doan ghep (can cho 'B')."""
    pk, pr = find_peaks(np.asarray(P[:, 0], float), height=0.02, distance=15)
    o = np.argsort(-pr["peak_heights"])[:TOP]
    pk, h = pk[o], pr["peak_heights"][o]
    best = (0.0, None)
    for a in range(len(pk)):
        for b in range(a + 1, len(pk)):
            i, j = sorted((int(pk[a]), int(pk[b])))
            if not DMIN <= j - i <= DMAX:
                continue
            s = float(min(h[a], h[b]))
            if diem == "B":
                s = float(np.sqrt(s * float(np.mean(P[i:j + 1, 4], dtype=np.float64))))
            if s > best[0]:
                best = (s, (i, j))
    return best


def them_cap(rows: list, cap: tuple, tv: float, tg: float, dur: float) -> list:
    """Them dong cap vao rows (dong 03) neu diem >= nguong cap tv va khong chong > 30 % dong ghep san co. tg = nguong don (cho nm)."""
    from v6.boundary import detect as D
    s, ij = cap
    if ij is None or s < tv:
        return rows
    a, b = ij[0] * DT, min(dur, (ij[1] + 1) * DT)
    if any(x.get("via") == "ranh_gioi_ghep" and D._ov((a, b), (x["start"], x["end"])) > OVL for x in rows):
        return rows
    return rows + [{"level2": "03_ghep_giong_that", "kind": "segment", "start": a, "end": b, "p": 1.0, "margin": s - tv,
                    "nm": tg + (s - tv), "via": "ranh_gioi_ghep", "cap": True}]


# ---------------- va Ctx9 ----------------
def patch(q2: float = Q2, diem: str = DIEM):
    """Va F9.Ctx9.rows03: rows03 dang co (v1 hoac giai_ma_v3.patch) chay voi nguong GHEP o q - q2 (xoa giu q), roi them dong cap o q2.
    Goi SAU giai_ma_v3.patch. Tra undo (khoi phuc rows03 truoc khi va)."""
    from v6.boundary import fuse9 as F9
    orig = F9.Ctx9.rows03

    def rows03(self, q: float) -> dict:
        key = ("cap", q, q2, diem)
        if key not in self._r3:
            th0, r30 = self.th, self._r3
            self.th = lambda k, v, qq: F9.Ctx9.th(self, k, v, qq - q2 if k == "b0" else qq)   # chi kenh ghep ha ve q - q2
            self._r3 = {}
            try:
                base = orig(self, q)
            finally:
                self.th, self._r3 = th0, r30
            cache = self.__dict__.setdefault("_cap", {})
            if diem not in cache:
                cache[diem] = {i: diem_cap(self.PB[i], diem) for i in self.ids}
            tp = self.th(f"cap{diem}", {i: cache[diem][i][0] for i in self.real}, q2)
            tg = self.th("b0", {i: self.mb[i][0] for i in self.real}, q - q2)
            out = {}
            for i in self.ids:
                rows = [dict(x) for x in base[i]]
                out[i] = them_cap(rows, cache[diem][i], self.t(tp, i), self.t(tg, i), len(self.PB[i]) * DT)
            self._r3[key] = out
        return self._r3[key]
    F9.Ctx9.rows03 = rows03
    return lambda: setattr(F9.Ctx9, "rows03", orig)


# ---------------- do ----------------
def _bound_path(bound: str, oof_dir: str | None) -> str:
    """Tag bound dung duoc cho Ctx9; ten khong co trong .tmp_v6/cache -> ghep experts/P4/oof/<ten>.pkl vao fuse1, ghi vao oof_dir, tra tag."""
    from v6.boundary import detect as D
    if os.path.exists(D.tagged(D.OOFP, bound)):
        return bound
    from v6.product import ghep_thu as GT
    if not oof_dir:
        raise SystemExit(f"{bound}: khong co trong .tmp_v6/cache - can --oof-dir de ghep tu experts/P4/oof")
    tag = "gt_p4_" + bound
    p = os.path.join(oof_dir, f"boundary_oof_{tag}.pkl")
    if not os.path.exists(p):
        src = os.path.join(C.OOF_DIR, f"{bound}.pkl")
        m, _ = GT.merge_frames(C.fuse1(), [("ghep", 0, src, 0), ("xoa", 1, src, 1)], "replace")
        os.makedirs(oof_dir, exist_ok=True)
        pickle.dump(m, open(p, "wb"))
    D.OOFP = os.path.join(oof_dir, "boundary_oof.pkl")            # chi trong tien trinh nay
    return tag


def _edge10(rs: list) -> tuple:
    """(Req 10 ghep, Req 10 xoa, Req 11 ghep) theo mau so req_check (bo tep Constraint)."""
    from experts.P4.do_dinh_vi import contrib1011
    from v6.natural import req_check as RC
    S = sum((contrib1011(r) for r in rs if RC.constraint_reasons(r) is None), np.zeros(6))
    return S[0] / max(S[1], 1), S[2] / max(S[3], 1), S[4] / max(S[5], 1)


def _chi(rs: list) -> dict:
    from v6.natural import req_check as RC
    m = RC.metrics(rs)
    g, x, i11 = _edge10(rs)
    that = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
    t = [{RC.row_type(x) for x in r["rows"]} for r in that]
    return {"7a": m["7a"], "7b": m["7b"], "4": m["4"], "10g": g, "10x": x, "11g": i11,
            "vg": sum("ghep" in s for s in t), "v03": sum(bool(s & {"ghep", "xoa"}) for s in t), "nt": len(that)}


def do_ctx(tag: str, f03: float, band: tuple) -> list:
    """Bang so (b) vi / en tong + theo fold o f03; dai duoi (q2 = f03 / 4). v3 vs v3 + cap tren CUNG Ctx9 (drop VSS)."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4 import giai_ma_v3 as G3
    ctx = F9.Ctx9(tag, tag, "h2", F.NAT_SETS, drop_real_src=("vss",))
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"],
            "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
    L, res = [], {}
    for lab, q2 in [("v3", 0.0), ("v3+cap", Q2)] + [(f"dai {q:g}", q) for q in band]:
        f = f03 if not lab.startswith("dai") else q2
        for cap in ((False, True) if lab.startswith("dai") else (lab == "v3+cap",)):
            u3 = G3.patch(*V3)
            uc = patch(f / 4 if lab.startswith("dai") else q2) if cap else (lambda: None)
            try:
                R = {r["id"]: r for r in ctx.records(f, 0.005, 0.0025, 0.0)}
            finally:
                uc(); u3()
            for lg, ids in sets.items():
                rs = [R[i] for i in ids]
                k = (lab, cap, lg)
                res[k] = {"all": _chi(rs)}
                if not lab.startswith("dai"):
                    res[k].update({fo: _chi([r for r in rs if ctx.fold[r["id"]] == fo]) for fo in range(5)})
    del ctx; gc.collect()
    return res


def tep_dai(bo: str, arm: str, q: float, q2: float, diem: str = DIEM) -> dict:
    """Nhu do_tep_dai.dem_tep (giai ma v1, nguong ngan sach q tu tep that ngan (b) fold khac) + dong cap o q2 (don o q - q2).
    Cot 4 lay tu fuse1 (nat / <bo>). Tra {(che_do, nhom): [k, n]}."""
    import json
    from experts.P4 import do_dieu_kien as DK
    from experts.P4.do_tep_dai import NAT
    from v6.natural import req_check as RC
    items = C.items_nat()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]
            and str(it["meta"].get("source")) != "vss"}
    f1n = C.fuse1()
    nat = {i: v[:, :2] for i, v in f1n.items()} if arm == "fuse1" else pickle.load(open(os.path.join(C.OOF_DIR, f"{NAT.get(arm, arm)}.pkl"), "rb"))
    sc = pickle.load(open(os.path.join(C.OOF_DIR, f"{arm}_{bo}.pkl"), "rb"))
    f1b = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb"))
    th_q, th_1 = DK.nguong(nat, real, q), DK.nguong(nat, real, q - q2)
    capn = {i: diem_cap(np.c_[np.asarray(nat[i], np.float32)[:, :1], np.asarray(f1n[i], np.float32)[:, 1:5]], diem)[0]
            for i in real if i in nat and i in f1n and len(nat[i]) == len(f1n[i])}
    tp = {}
    for lg in {v[0] for v in real.values()}:
        for f in range(5):
            v = [capn[i] for i, (l, fo) in real.items() if i in capn and l == lg and fo != f]
            tp[(lg, f)] = float(np.quantile(v, 1 - q2))
    recs = [r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("lockbox")]
    out = defaultdict(lambda: [0, 0])
    for r in recs:
        i = r["id"]
        if i not in sc:
            continue
        P = np.asarray(sc[i], np.float32)
        key = (r["meta"]["lang"], C.D.person_fold(r["meta"]))
        dur = len(P) * DT
        base = C.D.decode_file(P, th_q[key], dur)
        rows1 = C.D.decode_file(P, (th_1[key][0], th_q[key][1]), dur)
        if i in f1b and len(f1b[i]) == len(P):
            Pc = np.c_[P[:, :1], np.asarray(f1b[i], np.float32)[:, 1:5]]
            rows1 = them_cap(rows1, diem_cap(Pc, diem), tp[key], th_1[key][0], dur)
        e03 = [e for e in r["meta"].get("edits", []) if str(e.get("level2", "")).startswith("03")]
        for mode, rows in (("v1", base), ("v1+cap", rows1)):
            rows = [{**x, "kind": "segment"} for x in rows]
            if not e03:
                out[(mode, "vu_oan")][1] += 1
                out[(mode, "vu_oan")][0] += bool(rows)
            for e in e03:
                t = RC.edit_type(e)
                out[(mode, t)][1] += 1
                out[(mode, t)][0] += RC.edit_detected(e, rows)
    return dict(out)


def _f(v) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:.3f}"


def bao(bounds: list, f03: float, oof_dir: str | None, band: tuple, long_sets: tuple, long_arms: tuple, ngoai: bool = True) -> None:
    from experts.P4 import bao_3_dong as B3
    from experts.P4 import giai_ma_v3 as G3
    from experts.P4.giai_ma_v2 import dinh_vi
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    L = [f"# KENH CAP DINH (OR, chia ngan sach) — {time.strftime('%d/%m %H:%M')}", "",
         f"Cau hinh KHOA TRUOC: f03 tong {f03:.2%}/kenh = don dinh {f03 - Q2:.2%} + cap {Q2:.2%} (diem {DIEM}), kenh xoa {f03:.2%}; giai ma v3 {V3}.",
         "So OOF natvi / naten, CPU. vi (b) = nguong + cham tren tep khong VSS; en = toan bo naten. Req 10 / 11 theo mau so req_check (bo tep Constraint).", ""]
    from v6.boundary import detect as D
    tmp, oofp = oof_dir or C.DEM, D.OOFP
    for b in bounds:
        D.OOFP = oofp
        tag = _bound_path(b, oof_dir)
        L += [f"## {b} (tag {tag})", ""]
        R = do_ctx(tag, f03, band)
        L += ["### Tong (b) / en", "", "| lang | che do | 7a | 7b | Req 4 | Req10 ghep | Req10 xoa | Req11 ghep | vu oan ghep / 03 tren tep that |", "|---|---|---|---|---|---|---|---|---|"]
        for lg in ("vi", "en"):
            for lab, cap in (("v3", False), ("v3+cap", True)):
                s = R[(lab, cap, lg)]["all"]
                L.append(f"| {lg} | {lab} | {_f(s['7a'])} | {_f(s['7b'])} | {_f(s['4'])} | {_f(s['10g'])} | {_f(s['10x'])} | {_f(s['11g'])} | {s['vg']} / {s['v03']} trên {s['nt']} |")
        L += ["", "### Theo fold (Delta v3+cap - v3)", "", "| lang | chi so | f0 | f1 | f2 | f3 | f4 | so fold > 0 |", "|---|---|---|---|---|---|---|---|"]
        for lg in ("vi", "en"):
            for k in ("7a", "10g", "11g", "7b", "v03"):
                d = [R[("v3+cap", True, lg)][fo][k] - R[("v3", False, lg)][fo][k] for fo in range(5)]
                L.append(f"| {lg} | {k} | " + " | ".join(f"{x:+.3f}" if k != "v03" else f"{x:+d}" for x in d) + f" | {sum(x > 0 for x in d)} |")
        L += ["", "### Dai duoi (cap q2 = f03 / 4; don f03 - q2; xoa f03)", "",
              "| f03 | lang | 7a v3 → +cap | Req10 ghep v3 → +cap | vu oan ghep / 03 v3 → +cap |", "|---|---|---|---|---|"]
        for q in band:
            for lg in ("vi", "en"):
                a_, c_ = R[(f"dai {q:g}", False, lg)]["all"], R[(f"dai {q:g}", True, lg)]["all"]
                L.append(f"| {q:.2%} | {lg} | {_f(a_['7a'])} → {_f(c_['7a'])} | {_f(a_['10g'])} → {_f(c_['10g'])} | {a_['vg']}/{a_['v03']} → {c_['vg']}/{c_['v03']} |")
        if ngoai:
            L += ["", "### Thuoc chinh: bao_3_dong (vi a / b / c) va bao_3_dong_en (a / b1 / b2 / c), f03 " + f"{f03:g}", ""]
            from experts.P4 import bao_3_dong_en as B3E
            for lab, cap in (("v3", False), ("v3+cap", True)):
                u3 = G3.patch(*V3)
                uc = patch() if cap else (lambda: None)
                try:
                    for mod, nm in ((B3, "vi"), (B3E, "en")):
                        p = os.path.join(tmp, f".kenh_cap_{b}_{lab}_{nm}.md")
                        sys.argv = [nm, "--bound", tag, "--f03", str(f03), "--out", p]
                        mod.main()
                        L += [f"**{lab} — {nm}**", ""] + [l for l in open(p, encoding="utf-8").read().splitlines() if l.startswith("|")] + [""]
                        os.remove(p)
                    old = C.OP["f03"]; C.OP["f03"] = f03
                    try:
                        dv = dinh_vi(tag)
                    finally:
                        C.OP["f03"] = old
                    L += [f"dinh_vi (dong a, mau so contrib1011) {lab}: " + " · ".join(
                        f"{lg} Req10g {dv[lg][0]:.3f} Req10x {dv[lg][1]:.3f} Req11g {dv[lg][2]:.3f} 7a {dv[lg][3]:.3f} 7b {dv[lg][4]:.3f} Req4 {dv[lg][5]:.3f}" for lg in ("vi", "en")), ""]
                finally:
                    uc(); u3()
                gc.collect()
        print(f"{b} xong {time.time() - t0:.0f}s", flush=True)
    D.OOFP = oofp
    if long_sets:
        L += ["## Tep dai (thuoc do_tep_dai: giai ma v1, ngan sach 0,5 %, nguong tu tep that ngan (b) fold khac, khong lencal)", "",
              f"v1+cap = don {C.OP['f03'] - Q2:.2%} + cap {Q2:.2%} (cot 4 tu fuse1_<bo>); xoa {C.OP['f03']:.2%}.", "",
              "| bo | arm | nhom | v1 | v1+cap |", "|---|---|---|---|---|"]
        for bo in long_sets:
            for arm in long_arms:
                if not os.path.exists(os.path.join(C.OOF_DIR, f"{arm}_{bo}.pkl")):
                    continue
                T = tep_dai(bo, arm, C.OP["f03"], Q2)
                for g in ("ghep", "xoa", "vu_oan"):
                    a_, c_ = T.get(("v1", g), [0, 0]), T.get(("v1+cap", g), [0, 0])
                    if a_[1]:
                        L.append(f"| {bo} | {arm} | {g} | {a_[0]} / {a_[1]} = {a_[0] / a_[1]:.0%} | {c_[0]} / {c_[1]} = {c_[0] / c_[1]:.0%} |")
        print(f"tep dai xong {time.time() - t0:.0f}s", flush=True)
    p = os.path.join(C.DEM, "KENH_CAP.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def selftest() -> None:
    P = np.zeros((500, 6), np.float32)
    P[100, 0] = 0.5; P[180, 0] = 0.4; P[100:181, 4] = 0.9; P[400, 0] = 0.6          # cap 100-180 (1,6 s) co doan ghep; dinh le 400
    s, ij = diem_cap(P, "B")
    assert ij == (100, 180) and abs(s - np.sqrt(0.4 * 0.9)) < 1e-3, (s, ij)
    sa, ija = diem_cap(P, "A")
    assert abs(sa - 0.4) < 1e-6                                                    # A: min(h) = 0,4 (hoa 100-180 / 180-400: A khong biet cot 4)
    rows = them_cap([], (s, ij), 0.5, 0.9, 10.0)
    assert len(rows) == 1 and abs(rows[0]["start"] - 2.0) < 1e-9 and rows[0]["via"] == "ranh_gioi_ghep"
    assert them_cap([], (s, ij), 0.7, 0.9, 10.0) == []                             # duoi nguong cap
    g = {"via": "ranh_gioi_ghep", "start": 1.9, "end": 3.7}
    assert them_cap([g], (s, ij), 0.5, 0.9, 10.0) == [g]                          # chong dong ghep san co -> khong them
    x = {"via": "ranh_gioi_xoa", "start": 1.9, "end": 3.7}
    assert len(them_cap([x], (s, ij), 0.5, 0.9, 10.0)) == 2                       # dong xoa khong chan
    print("kenh_cap selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["bao", "selftest"])
    ap.add_argument("--bounds", nargs="+", default=["gt_p4_t5", "gt_p4_fcombo", "t2n"])
    ap.add_argument("--f03", type=float, default=0.004)
    ap.add_argument("--oof-dir", dest="oof_dir", default=None, help="thu muc tam cho bound ghep tu experts/P4/oof (khong ghi .tmp_v6)")
    ap.add_argument("--band", nargs="*", type=float, default=[0.002, 0.004, 0.01, 0.02])
    ap.add_argument("--tep-dai", dest="tep_dai", nargs="*", default=["p4_tepdai_dev_vi", "p4_tepdai_dev_en", "amilong"])
    ap.add_argument("--arms-dai", dest="arms_dai", nargs="*", default=["fcombo", "vfdt5am"])
    ap.add_argument("--khong-thuoc-chinh", dest="ngoai", action="store_false", help="bo bao_3_dong / bao_3_dong_en / dinh_vi (nhanh)")
    a = ap.parse_args()
    selftest() if a.buoc == "selftest" else bao(a.bounds, a.f03, a.oof_dir, tuple(a.band), tuple(a.tep_dai), tuple(a.arms_dai), a.ngoai)
