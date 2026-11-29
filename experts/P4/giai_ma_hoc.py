# -*- coding: utf-8 -*-
"""P4 (09/11, Pha A1) - GIAI MA HOC cho dong ghep (Req 11 IoU): chay giai ma v3 roi, voi moi dong ghep nhanh vung / rong / capdp / gan,
sinh ~24 DE CU (vung cot 4 nhieu tau, cap voi dinh phu, dinh +- w, mot phia) va chon de cu co IoU DU DOAN cao nhat (HGB hoi quy IoU,
hoc OOF theo person_fold: tep fold k dung mo hinh hoc tren fold != k). KHONG them / bo dong -> tep bi bao / vu oan KHONG doi; nhanh capP0 giu nguyen.
Cau hinh KHOA TRUOC (lanes/P4/nghien_cuu_0911/h05_req11_iou.md §3, §10): HGB 31 la / min 20 / 300 vong / lr 0,05; tap de cu §3.
Hai bien the: khong_ft (chi t5 c0 + fuse1 c4 trong bound = ban nop duoc) · ft (+ TB c0 / c4 cua 5 thanh vien FT-3r ft2,ft3b,ft3d,ft3bs1,ft3ds1).
  python -m experts.P4.giai_ma_hoc hoc --bound gt_p4_t5 [--f03 0.004]   -> experts/P4/cache/giai_ma_hoc_t5.pkl
  python -m experts.P4.giai_ma_hoc bao --bounds gt_p4_t5,gt_p4_fcombo [--f03 0.004] -> experts/P4/dem/GIAI_MA_HOC.md
  python -m experts.P4.giai_ma_hoc selftest"""
from __future__ import annotations

import argparse
import gc
import os
import pickle
import sys

import numpy as np
from scipy.signal import find_peaks

from experts.P4 import common as C
from experts.P4.giai_ma_thu import vung
from experts.P4.giai_ma_v3 import g3_ghep

DT = C.DT
BASE_V3 = (0.15, 0.5, 0.2, 0.2, False, 0.1, None)            # tau, cap, bam, gan, lech, rong, capho (v3 tot nhat 09/11)
GATE = ("vung", "rong", "capdp", "gan")
BR = {"vung": 0, "capP0": 1, "rong": 2, "capdp": 3, "gan": 4}
FT_TAGS = ("ft2", "ft3b", "ft3d", "ft3bs1", "ft3ds1")
HGB_KW = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=0)
CACHE = os.path.join(C.P4, "cache")
_FT: dict = {}


def ft_sig(ids: list, fold: dict) -> dict:
    """id -> (T_ft, 2) [TB c0, TB c4] cua 5 thanh vien FT, lay OOF dung fold cua tep; tep thieu o mot thanh vien -> bo qua tep."""
    need = [i for i in ids if i not in _FT]
    if need:
        acc = {}
        for tag in FT_TAGS:
            for k in range(5):
                x = pickle.load(open(os.path.join(C.BASE, ".tmp_v6", "cache", f"boundary_oof_{tag}_f{k}.pkl"), "rb"))
                for i in need:
                    if fold[i] == k and i in x:
                        acc.setdefault(i, []).append(x[i][:, [0, 4]].astype(np.float32))
                del x
                gc.collect()
        for i, v in acc.items():
            if len(v) == len(FT_TAGS):
                T = min(len(a) for a in v)
                _FT[i] = np.mean([a[:T] for a in v], 0)
        for i in need:
            _FT.setdefault(i, None)
    return {i: _FT[i] for i in ids}


def _fit(a: np.ndarray | None, T: int) -> np.ndarray | None:
    if a is None:
        return None
    return a[:T] if len(a) >= T else np.pad(a, ((0, T - len(a)), (0, 0)))


def nhanh(row: dict, P: np.ndarray, dur: float, th: float, base: tuple) -> tuple:
    """(dong v3, nhanh, dinh neo t) - nhanh tinh lai bang cach tat tung buoc cua v3."""
    tau, cap, bam, gan, lech, rong, capho = base
    out = g3_ghep(row, P, dur, th, *base)
    a0, b0 = int(row["start"] / DT), max(int(row["start"] / DT) + 1, int(np.ceil(row["end"] / DT)))
    t = a0 + int(np.argmax(P[a0:b0, 0]))
    same = lambda x: abs(x["start"] - row["start"]) < 1e-9 and abs(x["end"] - row["end"]) < 1e-9  # noqa: E731
    if row["end"] - row["start"] > 0.55:
        br = "capP0"
    elif not same(g3_ghep(row, P, dur, th, tau, None, bam, None, lech, None, capho)):
        br = "vung"
    elif not same(g3_ghep(row, P, dur, th, tau, cap, bam, None, lech, None, capho)):
        br = "capdp"
    elif not same(g3_ghep(row, P, dur, th, tau, cap, bam, gan, lech, None, capho)):
        br = "gan"
    else:
        br = "rong"
    return out, br, t


def _g3vung(a: np.ndarray, t: int, tau: float) -> tuple | None:
    m = a >= tau
    for q in range(max(0, t - 15), min(len(m), t + 16)):
        v = vung(m, q)
        if v:
            s, e = min(v[0], t), max(v[1], t + 1)
            return (s, e) if e - s <= 250 else None
    return None


def de_cu(P: np.ndarray, F: np.ndarray | None, x: dict, row0: dict, br: str, t: int, th: float) -> list:
    """[( (start, end) giay, dac trung )] cho mot dong ghep. F None = bien the khong_ft."""
    T = len(P)
    S = {"g": P[:, 0].astype(np.float32) / th, "c4": P[:, 4].astype(np.float32)}
    if F is not None:
        S["f0"], S["f4"] = F[:, 0], F[:, 1]
    vsrc = [k for k in ("f4", "c4") if k in S]
    psrc = [k for k in ("g", "f0") if k in S]
    rf = [x["start"] - t * DT, x["end"] - t * DT, row0["start"] - t * DT, row0["end"] - t * DT, BR[br], S["g"][t]] + ([S["f0"][t]] if F is not None else [])
    C_ = [((x["start"], x["end"]), 0)]
    for k in vsrc:
        for tau in (.1, .2, .3):
            v = _g3vung(S[k], t, tau)
            if v:
                C_.append(((v[0] * DT, v[1] * DT), 1 if k == "f4" else 2))
    for k in psrc:
        a = S[k]
        pk, _ = find_peaks(a, distance=5)
        for side in (-1, 1):
            c = sorted((a[q], q) for q in pk if 3 <= side * (q - t) <= 250)
            for _, q in c[-3:]:
                C_.append(((min(t, q) * DT, (max(t, q) + 1) * DT), 3 if k == "g" else 4))
    for w in (.04, .08, .12, .2):
        C_.append((((t + .5) * DT - w, (t + .5) * DT + w), 5))
    for L in (.1, .2, .3):
        C_ += [((t * DT, t * DT + L), 6), ((t * DT + DT - L, t * DT + DT), 6)]
    out = []
    for (a, b), ty in C_:
        a, b = max(0.0, a), min(T * DT, b)
        if b - a < .03:
            continue
        i0 = int(a / DT)
        i1 = max(i0 + 1, int(round(b / DT)))
        f = [a - t * DT, b - t * DT, b - a, ty]
        for k in vsrc:
            s = S[k]
            f += [s[i0:i1].mean(), s[max(0, i0 - 5):i0].mean() if i0 > 0 else -1, s[i1:i1 + 5].mean() if i1 < T else -1, (s[i0:i1] >= .15).mean()]
        for k in psrc:
            s = S[k]
            f += [s[max(0, i0 - 2):i0 + 3].max(), s[max(0, i1 - 3):i1 + 2].max()]
        out.append(((a, b), f + rf))
    return out


def chon(cands: list, model, khac: list = ()) -> tuple:
    """De cu IoU du doan cao nhat; khac = khoang cua cac dong 03 KHAC trong tep: bo de cu chong > 0,3 (D._ov) len dong nao ma dong v3
    (de cu 0) khong chong -> cap_rows khong gop / bo them dong nao so voi v3."""
    from v6.boundary.detect import _ov
    v3 = cands[0][0]
    ok = [c for c in cands if all(_ov(c[0], o) <= 0.3 or _ov(v3, o) > 0.3 for o in khac)]
    X = np.nan_to_num(np.array([f for _, f in ok], np.float32), nan=-1)
    return ok[int(np.argmax(model.predict(X)))][0]


def _iou(a: tuple, b: tuple) -> float:
    i = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    u = max(a[1], b[1]) - min(a[0], b[0])
    return i / u if u > 0 else 0.0


def _thr(ctx, q: float) -> list:
    return [ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, q) for c in (0, 1)]


# ---------------------------------------------------------------- hoc
def hoc(bound: str, f03: float, base: tuple = BASE_V3) -> str:
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    from v6.boundary import detect as D
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as Fu
    from experts.P4.do_dinh_vi import _edits03
    sys.stdout.reconfigure(encoding="utf-8")
    ctx = F9.Ctx9(bound, bound, "h2", Fu.NAT_SETS)
    t = _thr(ctx, f03)
    ids = [i for i in ctx.ids if any(ty == "ghep" for _, ty in _edits03({"_m": ctx.items[i]["meta"]}))]
    FT = ft_sig(ids, ctx.fold)
    M = {"khong_ft": [], "ft": []}                          # (X, y, fold, lang) theo de cu
    nrow = 0
    for i in ids:
        P = ctx.PB[i]
        dur, tg = len(P) * D.DT, ctx.t(t[0], i)
        E = [(e["start"], e["end"]) for e, ty in _edits03({"_m": ctx.items[i]["meta"]}) if ty == "ghep"]
        F = _fit(FT[i], len(P))
        for r in D.decode_file(P, (tg, ctx.t(t[1], i)), dur):
            if r.get("via") != "ranh_gioi_ghep":
                continue
            x, br, tt = nhanh(r, P, dur, tg, base)
            ov = [_iou((x["start"], x["end"]), e) for e in E]
            j = int(np.argmax(ov))
            if ov[j] <= 0:
                continue                                    # dong khong giao sua nao: khong co nhan
            nrow += 1
            lg = ctx.items[i]["set"] == "v6natvi"
            for v, Fv in (("khong_ft", None), ("ft", F)):
                if v == "ft" and F is None:
                    continue
                for (a, b), f in de_cu(P, Fv, x, r, br, tt, tg):
                    M[v].append((f, _iou((a, b), E[j]), ctx.fold[i], lg))
    out = {"bound": bound, "f03": f03, "base": base, "hgb": HGB_KW, "gate": GATE, "n_dong": nrow, "models": {}}
    rng = np.random.default_rng(1)
    for v, rows in M.items():
        X = np.nan_to_num(np.array([r[0] for r in rows], np.float32), nan=-1)
        y, fo, lg = (np.array([r[k] for r in rows]) for k in (1, 2, 3))
        fit = lambda m: HGB(**HGB_KW).fit(X[m], y[m])                                   # noqa: E731
        md = {"oof": {k: fit(fo != k) for k in range(5)},
              "cheo": {(k, L): fit((fo != k) & (lg != L)) for k in range(5) for L in (True, False)},   # hoc ngon ngu KIA
              "full": fit(np.ones(len(y), bool))}
        xao = {}
        for k in range(5):
            m = fo != k
            ys = y.copy()
            ys[m] = rng.permutation(y[m])
            xao[k] = HGB(**HGB_KW).fit(X[m], ys[m])
        md["xao"] = xao
        out["models"][v] = md
        out.setdefault("n_de_cu", {})[v] = len(y)
        print(f"{v}: {len(y)} de cu tu {nrow} dong co nhan", flush=True)
    p = os.path.join(CACHE, f"giai_ma_hoc_{bound.replace('gt_p4_', '')}.pkl")
    pickle.dump(out, open(p + ".tmp", "wb"))
    os.replace(p + ".tmp", p)
    print("->", p)
    return p


# ---------------------------------------------------------------- patch
def patch(model_pkl: str | dict, bien_the: str = "khong_ft", che_do: str = "oof", base: tuple | None = None):
    """Thay F9.Ctx9.rows03: v3 + chon de cu bang mo hinh fold cua tep. che_do: oof | cheo (hoc ngon ngu kia) | xao (nhan xao tron) | full (nop).
    Tra ham undo."""
    from v6.boundary import detect as D
    from v6.boundary import fuse9 as F9
    Z = pickle.load(open(model_pkl, "rb")) if isinstance(model_pkl, str) else model_pkl
    base = base or Z["base"]
    md = Z["models"][bien_the][che_do]
    orig = F9.Ctx9.rows03

    def mo_hinh(ctx, i):
        if che_do == "full":
            return md
        k = ctx.fold[i]
        return md[(k, ctx.items[i]["set"] == "v6natvi")] if che_do == "cheo" else md[k]

    def rows03(self, q: float) -> dict:
        if q not in self._r3:
            t = _thr(self, q)
            FT = ft_sig(self.ids, self.fold) if bien_the == "ft" else {}
            out = {}
            for i in self.ids:
                P = self.PB[i]
                dur, tg = len(P) * D.DT, self.t(t[0], i)
                r0s = D.decode_file(P, (tg, self.t(t[1], i)), dur)
                info = [nhanh(r, P, dur, tg, base) if r.get("via") == "ranh_gioi_ghep" else (r, None, None) for r in r0s]
                rows = [x for x, _, _ in info]                          # dong v3; thay dan tung dong ghep, kiem chong voi khoang HIEN TAI
                F = _fit(FT.get(i), len(P)) if bien_the == "ft" else None
                for n, (r, (x, br, tt)) in enumerate(zip(r0s, info)):
                    if br in Z["gate"] and (bien_the == "khong_ft" or F is not None):
                        khac = [(o["start"], o["end"]) for m, o in enumerate(rows) if m != n]
                        a, b = chon(de_cu(P, F, x, r, br, tt, tg), mo_hinh(self, i), khac)
                        rows[n] = {**x, "start": a, "end": b}
                for r in rows:
                    c = 0 if r["via"] == "ranh_gioi_ghep" else 1
                    r.update(kind="segment", nm=r["margin"] + self.t(t[c], i))
                out[i] = rows
            self._r3[q] = out
        return self._r3[q]
    F9.Ctx9.rows03 = rows03
    return lambda: setattr(F9.Ctx9, "rows03", orig)


def patch_v3(base: tuple = BASE_V3):
    from experts.P4.giai_ma_v3 import patch as p3
    return p3(*base)


# ---------------------------------------------------------------- do
def do(bound: str, f03: float) -> dict:
    """Ctx vi (b) (nguong tu tep that khong VSS, cham tep khong VSS) + en (a / b1). Tra {lg: dict(chi so, iou theo sua, ...)} cho rows03 HIEN HANH."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as Fu
    from v6.natural import req_check as RC
    from experts.P4.do_dinh_vi import _edits03, _same, contrib1011
    out = {}
    for lg, st, drop in (("vi", "v6natvi", ("vss",)), ("en", "v6naten", ())):
        ctx = F9.Ctx9(bound, bound, "h2", Fu.NAT_SETS, drop_real_src=drop)
        recs = ctx.records(f03, 0.005, 0.0025, 0.0)
        src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
        rs = [r for r in recs if r["set"] == st and (lg == "en" or src[r["id"]] != "vss")]
        S = sum(contrib1011(r) for r in rs)
        m = RC.metrics(rs)
        that = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
        fa = sum(bool({RC.row_type(x) for x in r["rows"]} & {"ghep", "xoa"}) for r in that)
        per = {}
        for r in rs:
            same = _same(RC.live_rows(r), "ghep")
            for j, (e, ty) in enumerate(_edits03(r)):
                if ty == "ghep":
                    ov = [RC.iou((x["start"], x["end"]), (e["start"], e["end"])) for x in same]
                    per[(r["id"], j)] = max(ov) if ov else 0.0
        out[lg] = dict(r10g=S[0] / S[1], r11=S[4] / max(S[5], 1), n11=int(S[5]), a7=float(m.get("7a")), b7=float(m.get("7b")),
                       r4=float(m.get("4")), fa=(fa, len(that)), per=per,
                       sig=tuple(sorted((r["id"], tuple(sorted(RC.row_type(x) for x in RC.live_rows(r)))) for r in rs)))
        del ctx, recs
        gc.collect()
    return out


def delta_se(new: dict, ref: dict, B: int = 2000, seed: int = 0) -> tuple:
    """Delta IoU tb (moi ben tinh tren sua co giao cua chinh no, nhu req_check), bootstrap theo TEP."""
    ids = sorted({k[0] for k in ref})
    ix = {i: n for n, i in enumerate(ids)}
    A = np.zeros((len(ids), 4))
    for k, v in ref.items():
        w = new.get(k, 0.0)
        A[ix[k[0]]] += (w, w > 0, v, v > 0)
    d0 = A[:, 0].sum() / A[:, 1].sum() - A[:, 2].sum() / A[:, 3].sum()
    W = np.random.default_rng(seed).multinomial(len(ids), np.ones(len(ids)) / len(ids), size=B).astype(np.float32)
    S = W @ A
    d = S[:, 0] / S[:, 1] - S[:, 2] / S[:, 3]
    return d0, float(d.std())


def bao(bounds: list, f03: float, out_md: str) -> None:
    from experts.P4 import bao_3_dong as B3
    from experts.P4 import bao_3_dong_en as B3e
    sys.stdout.reconfigure(encoding="utf-8")
    L = [f"# Giải mã học (Pha A1, h05) — OOF natvi / naten, kênh 03 {f03:.2%}/kênh; v3 = {BASE_V3}", "",
         "Đo bằng `python -m experts.P4.giai_ma_hoc bao` (CPU). vi = dòng (b) không VSS; en = (a) / (b1) (cùng ngưỡng). Req 10 ghép / Req 11 IoU ghép theo "
         "`do_dinh_vi.contrib1011` (như `giai_ma_v2.dinh_vi`). Δ, SE = bootstrap 2 000 lần theo TỆP, ghép cặp trên cùng sửa.", ""]
    tmp = os.path.join(CACHE, ".giai_ma_hoc_tmp.md")
    for bound in bounds:
        mp = os.path.join(CACHE, f"giai_ma_hoc_{bound.replace('gt_p4_', '')}.pkl")
        if not os.path.exists(mp):
            hoc(bound, f03)
        Z = pickle.load(open(mp, "rb"))
        modes = [("v3", None, None)] + [(f"hoc {v} {c}", v, c) for v in ("khong_ft", "ft") for c in ("oof", "cheo", "xao")]
        R = {}
        for name, v, c in modes:
            undo = patch_v3() if v is None else patch(Z, v, c)
            try:
                R[name] = do(bound, f03)
            finally:
                undo()
            print(bound, name, {lg: (round(R[name][lg]["r11"], 4), round(R[name][lg]["r10g"], 4)) for lg in R[name]}, flush=True)
        ref = R["v3"]
        L += [f"## {bound} (mô hình học trên {Z['n_dong']} dòng có nhãn, f03 học {Z['f03']})", "",
              "| giải mã | vi Req 11 IoU (n) | en Req 11 IoU (n) | Δ vi (SE) | Δ en (SE) | vi Req 10 ghép | en Req 10 ghép | vi 7a | en 7a | vi 7b | en 7b | vi Req 4 | en Req 4 | vu oan 03 vi (b) | en (a) | dòng / tệp y nguyên |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        cong = {}
        for name, _, _ in modes:
            r = R[name]
            dv, de = delta_se(r["vi"]["per"], ref["vi"]["per"]), delta_se(r["en"]["per"], ref["en"]["per"])
            cong[name] = (dv, de)
            yn = all(r[lg]["sig"] == ref[lg]["sig"] for lg in ("vi", "en"))
            L.append(f"| {name} | {r['vi']['r11']:.4f} ({r['vi']['n11']}) | {r['en']['r11']:.4f} ({r['en']['n11']}) | {dv[0]:+.4f} ({dv[1]:.4f}) | {de[0]:+.4f} ({de[1]:.4f}) | "
                     f"{r['vi']['r10g']:.3f} | {r['en']['r10g']:.3f} | {r['vi']['a7']:.3f} | {r['en']['a7']:.3f} | {r['vi']['b7']:.3f} | {r['en']['b7']:.3f} | "
                     f"{r['vi']['r4']:.3f} | {r['en']['r4']:.3f} | {r['vi']['fa'][0]}/{r['vi']['fa'][1]} | {r['en']['fa'][0]}/{r['en']['fa'][1]} | {'có' if yn else 'KHÔNG'} |")
        L += ["", "### Cổng h05 §10", "", "| biến thể | Δ − 2SE > 0 vi / en | học chéo ≥ 70 % Δ vi / en | xáo nhãn sập (Δ < 0) vi / en | 7a |Δ| ≤ 0,005 · Req 4 · vu oan y nguyên | ĐẠT |",
              "|---|---|---|---|---|---|"]
        for v in ("khong_ft", "ft"):
            (dv, de), (cv, ce), (xv, xe) = cong[f"hoc {v} oof"], cong[f"hoc {v} cheo"], cong[f"hoc {v} xao"]
            r = R[f"hoc {v} oof"]
            g1 = (dv[0] - 2 * dv[1] > 0, de[0] - 2 * de[1] > 0)
            g2 = (cv[0] >= .7 * dv[0], ce[0] >= .7 * de[0])
            g3 = (xv[0] < 0, xe[0] < 0)
            g4 = all(abs(r[lg]["a7"] - ref[lg]["a7"]) <= .005 and r[lg]["r4"] == ref[lg]["r4"] and r[lg]["fa"] == ref[lg]["fa"] for lg in ("vi", "en"))
            ok = all(g1) and all(g2) and all(g3) and g4
            f = lambda b: "✅" if b else "❌"  # noqa: E731
            L.append(f"| {v} | {f(g1[0])} / {f(g1[1])} | {f(g2[0])} {cv[0]:+.4f} / {f(g2[1])} {ce[0]:+.4f} | {f(g3[0])} {xv[0]:+.4f} / {f(g3[1])} {xe[0]:+.4f} | {f(g4)} | **{'ĐẠT' if ok else 'KHÔNG'}** |")
        L.append("")
        for name, v in (("v3", None), ("hoc khong_ft oof", "khong_ft"), ("hoc ft oof", "ft")):
            L += [f"### 3 dòng — {bound} · {name}", ""]
            for mod in (B3, B3e):
                undo = patch_v3() if v is None else patch(Z, v, "oof")
                try:
                    sys.argv = [mod.__name__, "--bound", bound, "--f03", str(f03), "--out", tmp]
                    mod.main()
                finally:
                    undo()
                L += [ln for ln in open(tmp, encoding="utf-8").read().splitlines() if ln.startswith("|")] + [""]
                gc.collect()
        open(out_md, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    if os.path.exists(tmp):
        os.remove(tmp)
    print("\n".join(L))
    print("->", out_md)


def selftest() -> None:
    P = np.zeros((400, 6), np.float32)
    P[100, 0] = 1.0                                              # dinh moi noi dau doan dan 100-110 (0,2 s), cot 4 co 4 khung o giua
    P[103:107, 4] = 0.5
    th = 0.9
    row = {"via": "ranh_gioi_ghep", "start": 100 * DT - .25, "end": 100 * DT + .25, "margin": .1}
    x, br, t = nhanh(row, P, 8.0, th, BASE_V3)
    assert br == "vung" and t == 100, (br, t)
    C0 = de_cu(P, None, x, row, br, t, th)
    C1 = de_cu(P, np.c_[P[:, 0], P[:, 4]], x, row, br, t, th)
    assert C0[0][0] == (x["start"], x["end"]) and len({len(f) for _, f in C0}) == 1 and len({len(f) for _, f in C1}) == 1
    assert len(C1[0][1]) > len(C0[0][1])
    best = max(_iou(c, (100 * DT, 110 * DT)) for c, _ in C0)
    assert best > _iou((x["start"], x["end"]), (100 * DT, 110 * DT)), "tap de cu phai chua de cu tot hon dong v3"

    class Dau:                                                   # mo hinh gia: chon de cu dau = dong v3
        def predict(self, X):
            return -np.arange(len(X), dtype=float)
    assert chon(C0, Dau()) == (x["start"], x["end"])

    class Cuoi:                                                  # mo hinh gia: chon de cu cuoi; dong ke ben chiem cho de cu do -> phai bo
        def predict(self, X):
            return np.arange(len(X), dtype=float)
    last = C0[-1][0]
    assert chon(C0, Cuoi()) == last and chon(C0, Cuoi(), [last]) != last
    print("giai_ma_hoc selftest dat")
    return
    print("giai_ma_hoc selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["hoc", "bao", "selftest"])
    ap.add_argument("--bound", default="gt_p4_t5")
    ap.add_argument("--bounds", default="gt_p4_t5,gt_p4_fcombo")
    ap.add_argument("--f03", type=float, default=0.004)
    ap.add_argument("--out", default=os.path.join(C.DEM, "GIAI_MA_HOC.md"))
    a = ap.parse_args()
    if a.buoc == "hoc":
        hoc(a.bound, a.f03)
    elif a.buoc == "bao":
        bao([b for b in a.bounds.split(",") if os.path.exists(os.path.join(C.BASE, ".tmp_v6", "cache", f"boundary_oof_{b}.pkl"))], a.f03, a.out)
    else:
        selftest()
