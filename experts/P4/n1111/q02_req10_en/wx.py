# -*- coding: utf-8 -*-
"""q02_req10_en (pha chay 11/11 23:05, coordinator: Long «cai nao tot hon va hop le thi nhan»): cham CHINH THUC W + X tren STACK, 3 seed @ 0,5 %.
  W  = mo gop muon thanh vien whisper m01 A1 (DA tinh chinh, mo hinh + OOF ung vien en co san) cho tep EN: tren dinh cot 0,
       s = logit(vft) + 0,5 * (p99 - trung vi)_vft * z(whisper); z theo fold tu ung vien tep THAT en fold khac (nhu a2z.gop, vi -> en).
       Nguon = oof/m01_nen_vi_<s>.pkl (vi da gop = STACK; en = vft4v) -> oof/q02_wx_<s>.pkl.
  Wg = W nhung KHONG doi dinh ma kenh xoa troi (max cot 1 trong +-3 khung >= cot 0) -> oof/q02_wg_<s>.pkl.
  X  = kenh cap A2 (<= 20 s, diem B, q2 0,1 %) lay dinh tren max(cot 0, cot 1) CHI cho tep en; vi giu A2 goc.
  Nen giai ma A1 + A2 <= 20 s (kenh_cap_dai) nhu STACK (N1111_M01_A2_CHONG.md). Tham do: lanes/P4/nghien_cuu_1111b/q02_req10_en.md.
  python -m experts.P4.n1111.q02_req10_en.wx gop [--seeds ...]
  python -m experts.P4.n1111.q02_req10_en.wx bao [--seeds ...] [--limit N] [--smoke] [--khong-3dong] [--khong-dai] --out <md>
  python -m experts.P4.n1111.q02_req10_en.wx selftest"""
from __future__ import annotations

import argparse
import gc
import os
import pickle
import re
import sys
import time

import numpy as np

from experts.P4 import common as C
from experts.P4.n1111.m01_nen_vi import a1 as A1
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD

CD = os.path.join(C.P4, "cache", "n1111_m01_nen_vi")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
LAM, DT = 0.5, C.DT
BAND = (0.002, 0.01, 0.02)
OUT_MD = os.path.join(C.DEM, "N1111_Q02_WX.md")
# arm -> (bound theo seed, giai ma)
ARMS = (("STACK", "gt_p4_m01_nen_vi_{s}_ns005", "A2"), ("X", "gt_p4_m01_nen_vi_{s}_ns005", "A2X"),
        ("W", "gt_p4_q02_wx_{s}_ns005", "A2"), ("W+X", "gt_p4_q02_wx_{s}_ns005", "A2X"),
        ("Wg", "gt_p4_q02_wg_{s}_ns005", "A2"), ("Wg+X", "gt_p4_q02_wg_{s}_ns005", "A2X"))


# ---------------------------------------------------------------- gop (W, Wg)
def _nap(tag: str, n: int) -> np.ndarray:
    p = np.full(n, np.nan)
    for f in range(5):
        a = np.load(os.path.join(CD, f"pred{tag}_f{f}.npy")); p[a[0].astype(int)] = a[1]
    return p


def them(tab: dict, new: np.ndarray, lv: np.ndarray, ok: np.ndarray, lam: float = LAM) -> np.ndarray:
    """add[k] = lam * (p99 - trung vi)(lv) * (new - trung vi) / (p99 - trung vi)(new); hang so theo fold tu ung vien tep that EN fold khac."""
    that = ~tab["vi"] & tab["real"] & ok
    add = np.zeros(len(lv))
    for f in range(5):
        r = that & (tab["fold"] != f); mf = tab["fold"] == f
        add[mf] = lam * (np.percentile(lv[r], 99) - np.median(lv[r])) * (new[mf] - np.median(new[r])) / (np.percentile(new[r], 99) - np.median(new[r]))
    return add


def ap_dung(c0: np.ndarray, c1, i: str, key: dict, lv, add, ok) -> tuple:
    """Doi cot 0 tai dinh (hai khung ke cung ti le, nhu a1.gop). c1 != None -> Wg: bo qua dinh ma max cot 1 trong +-3 khung >= cot 0."""
    nc = c0.copy(); D = A1.dinh(c0); Ds = set(D.tolist()); n = 0
    for t in D:
        k = key.get((i, int(t)))
        if k is None or not ok[k]:
            continue
        if c1 is not None and c1[max(0, t - 3):t + 4].max() >= c0[t]:
            continue
        p = 1 / (1 + np.exp(-(lv[k] + add[k]))); nc[t] = p; n += 1
        for d in (-1, 1):
            if 0 <= t + d < len(nc) and (t + d) not in Ds:
                nc[t + d] = min(c0[t + d] * p / c0[t], p)
    return nc, n


def gop(a) -> None:
    tab = pickle.load(open(os.path.join(CD, "ung.pkl"), "rb")); new = _nap("", len(tab["id"]))
    items = C.items_nat()
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    for s in a.seeds:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"m01_nen_vi_{s}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv = A1._lg(pv); ok = (pv > 2e-4) & ~np.isnan(new) & ~tab["vi"]
        add = them(tab, new, lv, ok)
        for arm in ("wx", "wg"):
            out, nthay, nen = {}, 0, 0
            for i, sc in v.items():
                it = items.get(i); sc = np.asarray(sc, np.float32).copy()
                if it is not None and it["meta"].get("lang") == "en" and it["set"] in C.NAT and it["cfg"] == "goc":
                    sc[:, 0], k = ap_dung(sc[:, 0].copy(), sc[:, 1] if arm == "wg" else None, i, key, lv, add, ok); nthay += k; nen += 1
                out[i] = sc
            p = C.save_oof(f"q02_{arm}_{s}", out)
            print(f"gop {arm} {s}: {nen} tep en, thay {nthay} dinh -> {p}", flush=True)


# ---------------------------------------------------------------- X: kenh cap tren max(c0, c1) chi tep en
def cap_x(P: np.ndarray, lang: str) -> tuple:
    if lang == "en":
        P = np.c_[np.maximum(P[:, 0], P[:, 1]), P[:, 1:]]
    return KCD.diem_cap(P, KCD.DIEM)


def patch_x(q2: float = KCD.Q2, dmax: float = KCD.DMAX):
    """Nhu KCD.patch (goi SAU patch A1) nhung diem cap cua tep en lay dinh tren max(cot 0, cot 1). Nguong cap theo ngon ngu (Ctx9.th) -> vi y nguyen."""
    from v6.boundary import fuse9 as F9
    orig = F9.Ctx9.rows03

    def rows03(self, q: float) -> dict:
        key = ("capdaix", q, q2, dmax)
        if key not in self._r3:
            th0, r30 = self.th, self._r3
            self.th = lambda k, v, qq: F9.Ctx9.th(self, k, v, qq - q2 if k == "b0" else qq)
            self._r3 = {}
            try:
                thap = orig(self, q)
            finally:
                self.th, self._r3 = th0, r30
            goc = orig(self, q)
            cache = self.__dict__.setdefault("_cap", {})
            if "Bx" not in cache:
                cache["Bx"] = {i: cap_x(self.PB[i], self.lang[i]) for i in set(self.ids) | set(self.real)}
            tp = self.th("capBx", {i: cache["Bx"][i][0] for i in self.real}, q2)
            tg = self.th("b0", {i: self.mb[i][0] for i in self.real}, q - q2)
            self._r3[key] = {i: KCD.cap_dai(thap[i], goc[i], cache["Bx"][i], self.t(tp, i), self.t(tg, i), len(self.PB[i]) * DT, dmax)
                             for i in self.ids}
        return self._r3[key]
    F9.Ctx9.rows03 = rows03
    return lambda: setattr(F9.Ctx9, "rows03", orig)


def giai_ma(gm: str, q2: float = KCD.Q2):
    u1 = KCD.patch_a1()
    u2 = KCD.patch(q2) if gm == "A2" else patch_x(q2)
    return lambda: (u2(), u1())


# ---------------------------------------------------------------- do
def do_bound(bound: str, gms: set, limit: int = 0) -> dict:
    """{(gm, f03, lg): _chi} cho bound, giai ma trong gms, f03 0,5 % + dai duoi (q2 = f / 4). vi = (b) khong VSS, en = toan bo naten."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",))
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"],
            "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
    if limit:
        sets = {lg: v[::max(1, len(v) // limit)][:limit] for lg, v in sets.items()}
        ctx.ids = sets["vi"] + sets["en"]
    res = {"fold": dict(ctx.fold)}
    for gm in sorted(gms):
        for f in (0.005,) + BAND:
            ctx._r3.clear()
            u = giai_ma(gm, KCD.Q2 if f == 0.005 else f / 4)
            try:
                R = {r["id"]: r for r in ctx.records(f, 0.005, 0.0025, 0.0)}
            finally:
                u()
            for lg, ids in sets.items():
                res[(gm, f, lg)] = KCD._chi([R[i] for i in ids])
            print(f"  {bound} {gm} {f:.3%}: vi R10g {res[(gm, f, 'vi')]['10g']:.4f} en R10g {res[(gm, f, 'en')]['10g']:.4f} 7b en {res[(gm, f, 'en')]['7b']:.3f}", flush=True)
    del ctx; gc.collect()
    return res


def ba_dong(bound: str, gm: str, f03: float, langs=("vi", "en")) -> tuple:
    """(dong md theo ngon ngu, {nhan dong: [(k, n), ...]}) cua bao_3_dong / bao_3_dong_en duoi A1 + (A2 | A2X)."""
    from experts.P4 import bao_3_dong as B3
    from experts.P4 import bao_3_dong_en as B3E
    out, so = {}, {}
    u = giai_ma(gm)
    try:
        for mod, nm in ((B3, "vi"), (B3E, "en")):
            if nm not in langs:
                continue
            p = os.path.join(C.DEM, f".q02_3dong_{bound}_{gm}_{nm}.md")
            sys.argv = [nm, "--bound", bound, "--f03", str(f03), "--out", p]
            mod.main()
            rows = [l for l in open(p, encoding="utf-8").read().splitlines() if l.startswith("|")]
            os.remove(p)
            out[nm] = rows
            for l in rows:
                m = re.match(r"^\| \((a|b|c|b1|b2)\)", l)
                if m:
                    so[f"{nm} ({m.group(1)})"] = [tuple(map(int, x)) for x in re.findall(r"(\d+)/(\d+)", l.split("|")[2])]
    finally:
        u()
    return out, so


def tep_dai_x(s: str, f03: float) -> list:
    """Tep dai en (thuoc do_tep_dai, giai ma v1, nhu KCD.tep_dai): v1+A2 vs v1+A2X. W khong do duoc (khong co diem whisper tren bo tep dai)."""
    L = []
    for bo in ("p4_tepdai_dev_en", "amilong"):
        if not os.path.exists(os.path.join(C.OOF_DIR, f"{s}_{bo}.pkl")):
            L.append(f"| {s} | {bo} | thiếu {s}_{bo}.pkl | | |"); continue
        T0 = KCD.tep_dai(bo, s, f03)
        orig = KCD.diem_cap
        KCD.diem_cap = lambda P, diem=KCD.DIEM: orig(np.c_[np.maximum(P[:, 0], P[:, 1]), P[:, 1:]], diem)
        try:
            T1 = KCD.tep_dai(bo, s, f03)
        finally:
            KCD.diem_cap = orig
        for g in ("ghep", "xoa", "vu_oan"):
            a_, b_, c_ = T0.get(("v1", g), [0, 0]), T0.get(("v1+cap", g), [0, 0]), T1.get(("v1+cap", g), [0, 0])
            if a_[1]:
                L.append(f"| {s} | {bo} | {g} | {a_[0]}/{a_[1]} | {b_[0]}/{b_[1]} | {c_[0]}/{c_[1]} |")
        ng = T0.get(("ngan", "tep"), [0, 0])
        L.append(f"| {s} | {bo} | tệp ≤ 20 s (có A2) | {ng[0]}/{ng[1]} | | |")
    return L


def _f(v) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:.3f}"


def bao(a) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    L = [f"# N1111 Q02 — W + X chính thức trên STACK, Req 10 ghép en ({time.strftime('%d/%m %H:%M')}{'; SMOKE' if a.smoke or a.limit else ''})", "",
         "Nền **STACK** = bound `gt_p4_m01_nen_vi_<s>_ns005` + giải mã A1 + A2 ≤ 20 s (đúng `N1111_M01_A2_CHONG.md`). "
         "**W** = gộp muộn whisper m01 A1 cho tệp en (λ 0,5, z từ ứng viên tệp thật en fold khác) → `ghep_thu` → `gt_p4_q02_wx_<s>_ns005`. "
         "**Wg** = W nhưng không đổi đỉnh mà kênh xoá trội (±3 khung) → `gt_p4_q02_wg_<s>_ns005`. "
         "**X** = kênh cặp lấy đỉnh trên max(cột ghép, cột xoá), chỉ tệp en. Đều @ 0,5 %/kênh; dải 0,2 / 1 / 2 % (q2 = f/4). "
         "Req 10 / 11 theo mẫu số req_check; vi = (b) không VSS, en = toàn bộ naten. Δ so **STACK cùng seed, cùng ngân sách**, SE bootstrap 2 000 lần theo tệp. "
         "Mã: `experts/P4/n1111/q02_req10_en/wx.py`. Thăm dò: `lanes/P4/nghien_cuu_1111b/q02_req10_en.md`.", ""]
    G = {}
    for s in a.seeds:
        bounds = {}
        for nm, b, gm in ARMS:
            bb = "gt_p4_m01_nen_vi_{s}_ns005".format(s=s) if a.smoke else b.format(s=s)
            bounds.setdefault(bb, set()).add(gm)
        R = {bb: do_bound(bb, gms, a.limit) for bb, gms in bounds.items()}
        fold = R[next(iter(R))]["fold"]
        get = lambda nm, f, lg: R[("gt_p4_m01_nen_vi_{s}_ns005".format(s=s) if a.smoke else dict((x, y) for x, y, _ in ARMS)[nm].format(s=s))][(dict((x, z) for x, _, z in ARMS)[nm], f, lg)]  # noqa: E731
        L += [f"## {s}", "", "| arm | lang | 7a | 7b | Req 4 | Req 10 ghép (Δ, SE, fold +/−) | Req 10 xoá | Req 11 ghép | vu oan ghép / 03 trên tệp thật |", "|---|---|---|---|---|---|---|---|---|"]
        for lg in ("en", "vi"):
            ref = get("STACK", 0.005, lg)
            for nm, _, _ in ARMS:
                x = get(nm, 0.005, lg)
                d = KCD.dsel(x["per"], ref["per"], fold) if nm != "STACK" else None
                G[(s, nm, 0.005, lg)] = (x, d)
                L.append(f"| {nm} | {lg} | {_f(x['7a'])} | {_f(x['7b'])} | {_f(x['4'])} | {_f(x['10g'])}" + (f" ({d[0]:+.4f}, {d[1]:.4f}, {d[2]}/{d[3]})" if d else "")
                         + f" | {_f(x['10x'])} | {_f(x['11g'])} | {x['vg']} / {x['v03']} trên {x['nt']} |")
        L += ["", "Dải đuôi, en — Req 10 ghép (Δ so STACK cùng ngân sách) · 7b · vu oan ghép / 03:", "", "| f03 | " + " | ".join(nm for nm, _, _ in ARMS) + " |", "|---|" + "---|" * len(ARMS)]
        for f in BAND:
            cells = []
            for nm, _, _ in ARMS:
                x, r = get(nm, f, "en"), get("STACK", f, "en")
                G[(s, nm, f, "en")] = (x, None)
                cells.append(f"{_f(x['10g'])} ({x['10g'] - r['10g']:+.3f}) · {_f(x['7b'])} · {x['vg']}/{x['v03']}")
            L.append(f"| {f:.1%} | " + " | ".join(cells) + " |")
        L.append("")
        if a.ba:
            L += [f"**3 dòng @ 0,5 % — {s}** (vi (b): chỉ STACK và W+X vì W / X không đổi tệp vi; en: mọi arm)", ""]
            for nm, b, gm in ARMS:
                bb = "gt_p4_m01_nen_vi_{s}_ns005".format(s=s) if a.smoke else b.format(s=s)
                rows, so = ba_dong(bb, gm, 0.005, ("vi", "en") if nm in ("STACK", "W+X") else ("en",))
                G[(s, nm, "3dong")] = so
                for lg in ("vi", "en"):
                    if lg in rows:
                        L += [f"_{nm} — {lg}_", ""] + rows[lg] + [""]
        if a.dai:
            L += [f"**Tệp dài en — {s}** (thước do_tep_dai, giải mã v1, ngân sách 0,5 %; X chỉ chạm tệp ≤ 20 s; W không đo được vì không có điểm whisper trên bộ tệp dài)", "",
                  "| seed | bộ | nhóm | v1 | v1 + A2 | v1 + A2X |", "|---|---|---|---|---|---|"] + tep_dai_x(s, 0.005) + [""]
        print(f"{s} xong {time.time() - t0:.0f}s", flush=True)
    # ---- tong hop + cong de xuat (q02 §8; ghi SAU tham do, Long quyet) ----
    L += ["## Tổng hợp en @ 0,5 % (TB 3 seed)", "", "| arm | Req 10 ghép s0 / s1 / s2 · TB | seed ≥ 0,78 | Δ − 2SE > 0 | đuôi 0,2 / 1 / 2 % TB Δ | 7b en TB | Req 11 en min | 7a en TB | vu oan en (b1) thô / đã xử lý | vi 7a / R10g TB |", "|---|---|---|---|---|---|---|---|---|---|"]
    S = a.seeds
    for nm, _, _ in ARMS:
        r10 = [G[(s, nm, 0.005, "en")][0]["10g"] for s in S]
        ds = [G[(s, nm, 0.005, "en")][1] for s in S]
        nd = sum(d is not None and d[0] - 2 * d[1] > 0 for d in ds)
        du = [np.mean([G[(s, nm, f, "en")][0]["10g"] - G[(s, "STACK", f, "en")][0]["10g"] for s in S]) for f in BAND]
        b7 = np.mean([G[(s, nm, 0.005, "en")][0]["7b"] for s in S]); r11 = min(G[(s, nm, 0.005, "en")][0]["11g"] for s in S)
        a7 = np.mean([G[(s, nm, 0.005, "en")][0]["7a"] for s in S])
        vi = (np.mean([G[(s, nm, 0.005, "vi")][0]["7a"] for s in S]), np.mean([G[(s, nm, 0.005, "vi")][0]["10g"] for s in S]))
        b1 = "-"
        if a.ba:
            b1 = " · ".join("/".join(str(t[0]) for t in G[(s, nm, "3dong")].get("en (b1)", [(0, 0), (0, 0)])[:2]) for s in S)
        G[(nm, "tom")] = dict(r10=r10, nd=nd, du=du, b7=b7, r11=r11)
        L.append(f"| {nm} | {' / '.join(f'{x:.3f}' for x in r10)} · **{np.mean(r10):.3f}** | {sum(x >= 0.78 for x in r10)}/{len(S)} | {'-' if nm == 'STACK' else f'{nd}/{len(S)}'} | "
                 + " / ".join(f"{x:+.3f}" for x in du) + f" | {b7:.3f} | {r11:.3f} | {a7:.3f} | {b1} | {vi[0]:.3f} / {vi[1]:.3f} |")
    st = G[("STACK", "tom")]
    L += ["", "**Cổng đề xuất (q02 §8, ghi sau thăm dò — Long quyết):** Req 10 en TB ≥ 0,78 và ≥ 2/3 seed ≥ 0,78; Δ − 2SE > 0 ở ≥ 2/3 seed; đuôi 0,2 / 1 % TB Δ ≥ 0; "
          "7b en TB không tụt > 0,01; Req 11 en mọi seed ≥ 0,82; vu oan en (b1) thô 0/53 và đã xử lý ≤ nền + 1 mỗi seed; vi y nguyên.", ""]
    for nm, _, _ in ARMS[1:]:
        g = G[(nm, "tom")]
        k2 = max(1, round(2 * len(S) / 3))
        ok = {"Req10": np.mean(g["r10"]) >= 0.78 and sum(x >= 0.78 for x in g["r10"]) >= k2, "2SE": g["nd"] >= k2, "duoi": g["du"][0] >= 0 and g["du"][1] >= 0,
              "7b": g["b7"] >= st["b7"] - 0.01, "R11": g["r11"] >= 0.82}
        if a.ba:
            v = lambda s, n_, j: G[(s, n_, "3dong")].get("en (b1)", [(0, 0), (0, 0)])[j][0]  # noqa: E731
            ok["vu_oan"] = all(v(s, nm, 0) == 0 and v(s, nm, 1) <= v(s, "STACK", 1) + 1 for s in S)
        G[(nm, "ok")] = all(ok.values())
        L.append(f"- {nm}: " + " · ".join(f"{k} {'✅' if x else '❌'}" for k, x in ok.items()) + f" ⇒ **{'ĐẠT' if all(ok.values()) else 'BẠI'}**")
    L.append("")
    open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", a.out)


def selftest() -> None:
    c0 = np.full(30, 1e-4, np.float32); c0[10] = 0.6; c0[9] = c0[11] = 0.42; c0[20] = 0.3
    c1 = np.zeros(30, np.float32); c1[21] = 0.5
    key = {("x", 10): 0, ("x", 20): 1}; lv = A1._lg(np.array([0.6, 0.3])); ok = np.array([True, True])
    nc, n = ap_dung(c0, None, "x", key, lv, np.array([2.0, 0.0]), ok)
    assert n == 2 and nc[10] > 0.6 and abs(nc[20] - 0.3) < 1e-6 and nc[9] <= nc[10]
    nc, n = ap_dung(c0, c1, "x", key, lv, np.array([2.0, 0.0]), ok)
    assert n == 1                                                         # dinh 20: kenh xoa troi (0,5 >= 0,3) -> giu
    P = np.zeros((300, 6), np.float32); P[50, 1] = 0.5; P[120, 0] = 0.4; P[50:121, 4] = 0.9
    assert cap_x(P, "vi")[1] is None and cap_x(P, "en")[1] == (50, 120)  # mot mep o kenh xoa: chi en ghep cap
    print("q02 wx selftest dat")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["gop", "bao", "selftest"])
    ap.add_argument("--seeds", nargs="+", default=list(SEEDS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="moi arm dung bound STACK (kiem duong ma truoc khi co bound moi)")
    ap.add_argument("--out", default=OUT_MD)
    ap.add_argument("--khong-3dong", dest="ba", action="store_false")
    ap.add_argument("--khong-dai", dest="dai", action="store_false")
    a = ap.parse_args()
    {"gop": gop, "bao": bao, "selftest": lambda a: selftest()}[a.buoc](a)


if __name__ == "__main__":
    main()
