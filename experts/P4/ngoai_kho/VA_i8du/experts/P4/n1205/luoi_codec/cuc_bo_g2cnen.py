# -*- coding: utf-8 -*-
"""05/12 buoc 1 huong (b) (lanes/P4/NGHIEN_CUU_0512.md §5): LUOI CUC BO tai dinh ung vien cot xoa co san = bang chung CONG, khong phai kenh bao rieng.
Cot 1 (xoa) cua h6w6b2m3_<s> (ung vien san pham FBGME3_W6B2M3): tai moi ung vien (id, t) cua bang H6 (cache/n1113_h6i8/ung.pkl) thuoc tep co luoi
(natvi goc khong VSS, cache/n1205_luoi): dinh = argmax cot 1 trong t +-2 khung; z = max z luoi trong +-0,5 s quanh dinh;
logit moi = logit cu + LAM * max(0, z - Z0); 2 khung ke nhan ty le nhu h6ft8.cot1. Khong hoc. DAT TRUOC: Z0 = 3, LAM = 1 (chinh); 0,5 / 2 chi bao do nhay.
Cong (dat truoc, NGHIEN_CUU_0512 §5): Req 4 vi khong tang (<= nen), bat them >= 40 moi xoa vi, RTF phan them <= 0,01 (uoc: thoi luong cua so / am x 1,22).
  dung --lam L   -> oof/h6w6b2m3lc<tag>_<s>.pkl (tag: 1 -> "", 0.5 -> "h", 2 -> "x2")
  dem --bound B [B ...] -> bang: moi xoa vi bat, tep that bi bao (moi dong / dong xoa), tren dung tap dinh gia luoi
  rtf            -> uoc RTF phan them
  --z0q Q        : (05/12, DAT TRUOC truoc khi chay) Z0 THEO FOLD = phan vi Q z cuc bo tai ung vien cua TEP THAT o CAC FOLD KHAC (chi dung nhan that/khong,
                   khong dung moc sua); tag them "q". Ly do: Z0 3 cong cho 33 % ung vien tep that -> nguong kenh dang -> 7a / 10g vi tut.
  --mu           : z = max theo 4 gia thuyet codec (cache/n1205_luoimu, luoi_gpu.py trich_mu) — KHONG dung nhan nguon; tag tien to "mu"."""
from __future__ import annotations

import argparse
import collections
import glob
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO); sys.path.insert(0, HERE)
import luoi_moi as LM  # noqa: E402
from experts.P4 import common as C  # noqa: E402

Z0 = 3.0
TAG = {1.0: "", 0.5: "h", 2.0: "x2"}
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")


MU = "--mu" in sys.argv


def nap_luoi():
    S = {}
    if MU:
        for i, hs in pickle.load(open(os.path.join(LM.CD.replace("n1205_luoi", "n1205_luoimu"), "all.pkl"), "rb")).items():
            S[i] = [{"hop": h, "z": z} for _, _, h, z in hs]
        return S
    for p in sorted(glob.glob(os.path.join(LM.CD, "s*of*.pkl"))):
        S.update(pickle.load(open(p, "rb")))
    return {i: [r] for i, r in S.items()}


FOLD = {}


def ung():
    u = pickle.load(open(os.path.join(C.P4, "cache", "n1113_h6i8", "ung.pkl"), "rb")); U = collections.defaultdict(list)
    for i, t, f in zip(u["id"], u["t"], u["fold"]):
        U[i].append(int(t)); FOLD[i] = int(f)
    return U


def z0_fold(S, U, q):
    """{fold: Z0} = phan vi q (higher) cua z cuc bo tai ung vien tep THAT (tap luoi = natvi goc khong VSS) o cac fold khac."""
    items = C.items_nat(); zr = collections.defaultdict(list)
    for i, r in S.items():
        if i in U and items[i]["real"]:
            zr[FOLD[i]] += [zloc(r, t * C.DT - 0.5, t * C.DT + 0.5) for t in set(U[i])]
    return {f: float(np.quantile(sum((v for g, v in zr.items() if g != f), []), q, method="higher")) for f in sorted(zr)}


def zloc(rs, t0, t1):
    best = 0.0
    for r in rs:
        a_, b_ = max(int(t0 / r["hop"]), 0), int(t1 / r["hop"]) + 1; w = np.asarray(r["z"], np.float32)[a_:b_]
        best = max(best, float(w.max()) if len(w) else 0.0)
    return best


def cong(c0, c, d, add, lg) -> bool:
    """logit c0[d] + add; 2 khung ke nhan ty le (nhu h6ft8.cot1). Ghi vao c."""
    if add <= 0 or c0[d] <= 0:
        return False
    p = float(1 / (1 + np.exp(-(lg(c0[d]) + add))))
    if p > c[d]:
        c[d] = p
        for e in (-1, 1):
            if 0 <= d + e < len(c):
                c[d + e] = max(c[d + e], min(c0[d + e] * p / c0[d], p))
    return True


def nguong_ghep(s: str):
    """(--bo_ghep, 05/12 DAT TRUOC sau giai phau N1205_GIAI_PHAU_7A: moc ghep mat = dong ghep bi THAY bang 2 dong xoa o 2 mep doan ghep)
    -> (PB cot ghep cua bound nen, {(lg, fold): nguong kenh ghep b0} dung thuoc cuoi @ 0,5 %, lg / fold cua tep)."""
    from v6.boundary import fuse9 as F9, fusion as F
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    ctx = F9.Ctx9(f"gt_p4_w6b2m3re_{s}_ns005", f"gt_p4_w6b2m3re_{s}_ns005", "h2", F.NAT_SETS, drop_real_src=("vss",))
    th = ctx.th("b0", {i: ctx.mb[i][0] for i in ctx.real}, 0.005)
    return {i: ctx.PB[i][:, 0] for i in ctx.ids}, {i: ctx.t(th, i) for i in ctx.ids}


def dung(a) -> None:
    """--loai (05/12, DAT TRUOC): luoi chi khang dinh CO CAT; diem cong vao cot DANG CAO HON tai dinh (ghep = fbgme3 cot 0, xoa = h6 cot 1)
    -> mo hinh van quyet loai. Ghi ca fbgme3<ra>_<s> lan h6w6b2m3<ra>_<s>."""
    S, U = nap_luoi(), ung(); Z = z0_fold(S, U, a.z0q) if a.z0q else None; print(f"Z0 theo fold: {Z}", flush=True); lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    tag = f"{'mu' if MU else ''}lc{'q' if a.z0q else ''}{'l' if a.loai else ''}{'g' if a.bo_ghep else ''}{TAG[a.lam]}"
    for s in SEEDS:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3g2cnen_{s}.pkl"), "rb")); out = dict(o); n = collections.Counter()
        g = pickle.load(open(os.path.join(C.OOF_DIR, f"fbgme3_{s}.pkl"), "rb")) if a.loai else None; gout = dict(g) if a.loai else None
        PG, TG = nguong_ghep(s) if a.bo_ghep else (None, None)
        for i, r in S.items():
            if i not in o or i not in U:
                continue
            sc = np.asarray(o[i], np.float32).copy(); c0 = sc[:, 1].copy(); c = c0.copy(); T = len(c)
            if a.loai:
                gs = np.asarray(g[i], np.float32).copy(); g0 = gs[:, 0].copy(); gc = g0.copy(); assert len(g0) == T, i
            for t in sorted(set(U[i])):
                lo, hi = max(t - 2, 0), min(t + 3, T)
                if lo >= hi:
                    continue
                d = lo + int(np.argmax(c0[lo:hi])); z = zloc(r, d * C.DT - 0.5, d * C.DT + 0.5); add = a.lam * max(0.0, z - (Z[FOLD[i]] if Z else Z0)); n["ung"] += 1
                if a.bo_ghep and i in PG:
                    w0, w1 = max(d - int(0.5 / C.DT), 0), d + int(0.5 / C.DT) + 1
                    if PG[i][w0:w1].max() >= TG[i]:
                        n["bo_ghep"] += 1; continue
                if a.loai and g0[d] > c0[d]:
                    n["cong_ghep"] += cong(g0, gc, d, add, lg)
                else:
                    n["cong"] += cong(c0, c, d, add, lg)
            sc[:, 1] = c; out[i] = sc.astype(np.float16)
            if a.loai:
                gs[:, 0] = gc; gout[i] = gs.astype(np.float16)
        print(f"h6w6b2m3g2cnen{tag}_{s}: {dict(n)} -> {C.save_oof(f'h6w6b2m3g2cnen{tag}_{s}', out)}", flush=True)
        if a.loai:
            print(f"  fbgme3{tag}_{s} -> {C.save_oof(f'fbgme3{tag}_{s}', gout)}", flush=True)


def dem(a) -> None:
    from v6.boundary import fuse9 as F9, fusion as F
    from v6.natural import req_check as RC
    S = nap_luoi(); items = C.items_nat(); D = [x for x in LM.ds() if x[0] in S]
    print("| bound | moi xoa vi bat / tong | tep that bao (moi dong) | tep that bao (dong xoa) |\n|---|---|---|---|")
    for b in a.bound:
        ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS); REC = {r["id"]: r for r in ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))}
        bat = tong = tf = tx = 0
        for i, _, s, kind in D:
            r = REC.get(i)
            if r is None:
                continue
            rows = r["rows"] or []
            if items[i]["real"]:
                tf += bool(rows); tx += any(RC.row_type(x) == "xoa" for x in rows); continue
            if r["final"] == "04":
                continue
            xs = [x for x in rows if RC.row_type(x) == "xoa" and RC.is_segment(x)]
            for e in r["_m"].get("edits") or []:
                if RC.is_segment(e) and RC.edit_type(e) == "xoa":
                    tong += 1; bat += any(RC.seg_match(e, x, "xoa") for x in xs)
        print(f"| {b} | {bat} / {tong} | {tf} | {tx} |", flush=True)


def rtf(a) -> None:
    S, U = nap_luoi(), ung(); am = cs = 0.0
    for i, r in S.items():
        dur = len(r[0]["z"]) * r[0]["hop"]; am += dur
        iv = sorted((max(t * C.DT - 0.5, 0), min(t * C.DT + 0.5, dur)) for t in set(U.get(i, [])))
        end = -1.0
        for x0, x1 in iv:
            cs += max(0.0, x1 - max(x0, end)); end = max(end, x1)
    print(f"am {am:.0f} s, cua so ung vien +-0,5 s (hop) {cs:.0f} s = {cs / am:.3f}; RTF uoc (ma dinh gia 1,22) {1.22 * cs / am:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dung", "dem", "rtf"]); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--bound", nargs="+", default=[]); ap.add_argument("--mu", action="store_true")
    ap.add_argument("--z0q", type=float, default=0.0); ap.add_argument("--loai", action="store_true")
    ap.add_argument("--bo_ghep", action="store_true")
    a = ap.parse_args(); {"dung": dung, "dem": dem, "rtf": rtf}[a.cmd](a)
