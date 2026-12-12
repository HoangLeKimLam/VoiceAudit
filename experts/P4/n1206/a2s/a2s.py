# -*- coding: utf-8 -*-
"""06/12 A2S (lanes/P4/moi_0612/BAO_A2S.md): MULCQG_DU + cong «trong loi». Bang chung luoi chi duoc CONG tai dinh ung vien t khi nang luong
lon nhat trong [t - 60, t - 10] ms VA trong [t + 10, t + 60] ms deu >= p95(tep) - X dB (khung 10 ms, dB so p95 cua chinh tep). Mot tham so X.
Ham goi lai (cho phien chinh gop): nang_luong(wav | mang mau) -> e; trong_loi(wav | e, t, X) -> bool; tang_s(...) = luoi_tt.tang + cong.
  trich_rl         (GPU, kho goc) z luoi 4 gia thuyet cho ban rut lang B2 (cache/n1120_b2/rl.json) -> cache/n1206_a2s_luoi/rl.pkl
  chon             (CAY) X long theo fold: natvi moi xoa duoc cong (giu >= 98 %) + ban rut lang (chan nhieu nhat) -> cache/n1206_a2s/chon.json
  kiem             (CAY) X = 1e9 (cong tat) phai tai lap h6w6b2m3mulcqg_vft4v
  dung             (CAY) oof/h6w6b2m3mulcqs_<s>.pkl
  dem | a1r --s S | bao --dem LOG   (CAY) nhu luoi_du, 3 nhanh nen DU / MULCQG_DU / MULCQS_DU
  tt               (CAY) bo thuc te = luoi_tt_du + cong trong loi -> cache/n1205_tt_du/{tt_rows,bat}_mulcqs_du.json (can A2S_DU = thu muc du.py)"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
LC = os.path.join(KHO, "experts", "P4", "n1205", "luoi_codec")
sys.path.insert(0, KHO); sys.path.insert(0, LC)
CA = os.path.join(KHO, "experts", "P4", "cache")
RLJ, RLZ, CHON = os.path.join(CA, "n1120_b2", "rl.json"), os.path.join(CA, "n1206_a2s_luoi", "rl.pkl"), os.path.join(CA, "n1206_a2s", "chon.json")
XS = (20, 25, 30, 35, 40)                    # DAT TRUOC
TOL = 0.3                                    # dinh duoc cong «o» moi xoa khi |dinh - moc| <= 0,3 s (DAT TRUOC)
DT = 0.02
S3 = ("vft4v", "vft4vs1", "vft4vs2")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731  (= cuc_bo.dung)


def nang_luong(w) -> np.ndarray:
    """dB moi khung 10 ms so voi p95 cua chinh tep. w = duong dan wav hoac mang mau 16 kHz (mono)."""
    sr = 16000
    if isinstance(w, str):
        w, sr = sf.read(w, dtype="float32")
        w = w.mean(1) if w.ndim > 1 else w
    h = sr // 100; f = np.asarray(w[:len(w) // h * h], np.float64).reshape(-1, h)
    e = 10 * np.log10((f ** 2).mean(1) + 1e-12)
    return e - np.percentile(e, 95)


def trong_loi(w, t: float, X: float) -> bool:
    """w: duong dan wav, hoac mang e = nang_luong(...) (KHONG phai mang mau). True <=> max e trong [t-60, t-10] ms va [t+10, t+60] ms deu >= -X."""
    e = nang_luong(w) if isinstance(w, str) else w
    j = int(round(t * 100)); a, b = e[max(j - 6, 0): max(j - 1, 0)], e[j + 1: j + 6]
    return bool(len(a) and len(b) and a.max() >= -X and b.max() >= -X)


def tang_s(CB, c0, D, rs, z0_, pg, tg, n, e, X) -> np.ndarray:
    """= luoi_tt.tang (= vong cuc_bo.dung lam 1 --bo_ghep) + cong trong loi: dinh co add > 0 ma KHONG trong loi thi khong cong."""
    c = c0.copy(); T = len(c)
    for t in sorted(set(int(x) for x in D)):
        lo, hi = max(t - 2, 0), min(t + 3, T)
        if lo >= hi:
            continue
        d = lo + int(np.argmax(c0[lo:hi])); add = max(0.0, CB.zloc(rs, d * DT - 0.5, d * DT + 0.5) - z0_); n["ung"] += 1
        if pg is not None and pg[max(d - int(0.5 / DT), 0): d + int(0.5 / DT) + 1].max() >= tg:
            n["bo_ghep"] += 1; continue
        if add > 0 and c0[d] > 0 and not trong_loi(e, d * DT, X):
            n["bo_lang"] += 1; continue
        n["cong"] += CB.cong(c0, c, d, add, lg)
    return c


def x_fold() -> dict:
    return {int(k): float(v) for k, v in json.load(open(CHON))["X"].items()}


def trich_rl(a) -> None:
    import time
    import luoi as L
    import luoi_gpu as LG
    import torch
    g = torch.empty(300 << 20, dtype=torch.float32, device="cuda"); del g
    os.makedirs(os.path.dirname(RLZ), exist_ok=True); out, t0, giay = {}, time.time(), 0.0
    R = json.load(open(RLJ))
    for k, r in enumerate(R):
        x, sr = sf.read(r["wav"], dtype="float64"); assert sr == 16000; giay += len(x) / sr
        out[r["id"]] = [(rate, N, N / rate, L.z_cat(LG.ma_tran_gpu(L.len_tan(x, rate), rate, N))["z"].astype(np.float16)) for rate, N in LG.H]
        if k % 200 == 0:
            print(f"  {k}/{len(R)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s; VRAM dinh {torch.cuda.max_memory_reserved() >> 20} MiB", flush=True)
    pickle.dump(out, open(RLZ + ".tmp", "wb")); os.replace(RLZ + ".tmp", RLZ)
    print(f"trich_rl: {len(out)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s -> {RLZ}", flush=True)


def nen():
    """(LD, CB, S, U, Z, items): luoi natvi, bang ung vien DU, Z0 theo fold (= luoi_du / MULCQG_DU)."""
    import luoi_du as LD
    from experts.P4 import common as C
    CB = LD.CB; S, U = CB.nap_luoi(), CB.ung()
    return LD, CB, S, U, CB.z0_fold(S, U, 0.99), C.items_nat()


def chon(a) -> None:
    from experts.P4 import common as C
    LD, CB, S, U, Z, items = nen(); print(f"Z0 theo fold: {Z}", flush=True)
    E = {}; units, that = [], []                                  # units: (fold, [giu o X]); that: (fold, [chan o X]) dinh duoc cong o tep that natvi
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); PG, TG = LD.nguong_ghep(s)
        for i, r in S.items():
            if i not in o or i not in U:
                continue
            xs = C.joints2(items[i]["meta"])[1]
            if not items[i]["real"] and not xs:
                continue
            c0 = np.asarray(o[i], np.float32)[:, 1]; T = len(c0); P = []
            for t in sorted(set(U[i])):
                lo, hi = max(t - 2, 0), min(t + 3, T)
                if lo >= hi:
                    continue
                d = lo + int(np.argmax(c0[lo:hi]))
                if CB.zloc(r, d * DT - 0.5, d * DT + 0.5) - Z[CB.FOLD[i]] <= 0 or c0[d] <= 0:
                    continue
                if i in PG and PG[i][max(d - 25, 0): d + 26].max() >= TG[i]:
                    continue
                P.append(d * DT)
            if not P:
                continue
            e = E.get(i)
            if e is None:
                e = E[i] = nang_luong(items[i]["wav"])
            f = CB.FOLD[i]
            if items[i]["real"]:
                that += [(f, [not trong_loi(e, p, X) for X in XS]) for p in P]
            for x in xs:
                m = [p for p in P if abs(p - x) <= TOL]
                if m:
                    units.append((f, [any(trong_loi(e, p, X) for p in m) for X in XS]))
    R, Zr = json.load(open(RLJ)), pickle.load(open(RLZ, "rb")); neg = []
    for r in R:
        rs = [{"hop": h, "z": z} for _, _, h, z in Zr[r["id"]]]
        if CB.zloc(rs, r["tc"] - 0.5, r["tc"] + 0.5) - Z[r["fold"]] <= 0:
            continue
        nguon = "p4_hoc_am_mien" if r["id"].startswith("p4hm") else ("natvi" if r["vi"] else "naten")
        neg.append((r["fold"], nguon, [not trong_loi(r["wav"], r["tc"], X) for X in XS]))
    Xf, L = {}, ["## Chọn X (tự sinh, `a2s.py chon`)", "", f"Đơn vị natvi = (seed, mối xoá) có ≥ 1 đỉnh được cộng lưới trong ±{TOL} s: {len(units)}. "
                 f"Đỉnh rút lặng được cộng (z ±0,5 s quanh chỗ nối > Z0): {len(neg)} / {len(R)}.", "",
                 "| fold k (X chọn bằng fold khác) | " + " | ".join(f"X={X}: giữ mối / chặn rút lặng" for X in XS) + " | X chọn |", "|---" * (len(XS) + 2) + "|"]
    for k in range(5):
        uk, nk = [u for f, u in units if f != k], [b for f, _, b in neg if f != k]
        giu = [float(np.mean([u[j] for u in uk])) for j in range(len(XS))]; chan = [sum(b[j] for b in nk) for j in range(len(XS))]
        ok = [j for j in range(len(XS)) if giu[j] >= 0.98]
        Xf[k] = XS[max(ok, key=lambda j: (chan[j], XS[j]))] if ok else XS[-1]
        L.append(f"| {k} | " + " | ".join(f"{giu[j]:.3f} / {chan[j]}" for j in range(len(XS))) + f" | {Xf[k]}{'' if ok else ' (KHÔNG X nào giữ ≥ 98 %)'} |")
    L += ["", "Toàn bộ (báo, không dùng để chọn):", "", "| X | mối natvi giữ | đỉnh rút lặng trong lặng: tất cả | p4_hoc_am_mien | natvi | naten | đỉnh tệp thật natvi bị chặn |", "|---|---|---|---|---|---|---|"]
    for j, X in enumerate(XS):
        g = lambda q: f"{sum(b[j] for _, n_, b in neg if q in (None, n_))} / {sum(q in (None, n_) for _, n_, _ in neg)}"  # noqa: E731
        L.append(f"| {X} | {np.mean([u[j] for _, u in units]):.3f} ({sum(u[j] for _, u in units)} / {len(units)}) | {g(None)} | {g('p4_hoc_am_mien')} | {g('natvi')} | {g('naten')} | "
                 f"{sum(b[j] for _, b in that)} / {len(that)} |")
    os.makedirs(os.path.dirname(CHON), exist_ok=True); json.dump({"X": Xf, "XS": XS, "TOL": TOL}, open(CHON, "w"))
    L += ["", f"X theo fold: {Xf}"]; print("\n".join(L), flush=True)


def dung_mot(s, ctx, E, Xf) -> tuple:
    from experts.P4 import common as C
    LD, CB, S, U, Z, items = ctx
    o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); out = dict(o); n = collections.Counter(); PG, TG = LD.nguong_ghep(s)
    for i, r in S.items():
        if i not in o or i not in U:
            continue
        if i not in E:
            E[i] = nang_luong(items[i]["wav"])
        f = CB.FOLD[i]; sc = np.asarray(o[i], np.float32).copy()
        sc[:, 1] = tang_s(CB, sc[:, 1].copy(), U[i], r, Z[f], PG.get(i), TG.get(i), n, E[i], Xf[f]); out[i] = sc.astype(np.float16)
    return out, n


def kiem(a) -> None:
    from experts.P4 import common as C
    out, n = dung_mot("vft4v", nen(), {}, {f: 1e9 for f in range(5)}); ref = pickle.load(open(os.path.join(C.OOF_DIR, "h6w6b2m3mulcqg_vft4v.pkl"), "rb"))
    lech = [i for i in ref if i in out and not np.array_equal(np.asarray(out[i], np.float16), np.asarray(ref[i], np.float16))]
    print(f"kiem X=1e9 vs h6w6b2m3mulcqg_vft4v: {dict(n)}; tep lech {len(lech)} / {len(ref)} {lech[:5]}", flush=True)
    sys.exit(1 if lech else 0)


def dung(a) -> None:
    from experts.P4 import common as C
    ctx, E, Xf = nen(), {}, x_fold(); print(f"X theo fold: {Xf}", flush=True)
    for s in S3:
        out, n = dung_mot(s, ctx, E, Xf); print(f"h6w6b2m3mulcqs_{s}: {dict(n)} -> {C.save_oof(f'h6w6b2m3mulcqs_{s}', out)}", flush=True)


ARM = {"W6B2M3_DU": ("gt_p4_w6b2m3_{s}_ns005", ""), "MULCQG_DU": ("gt_p4_w6b2m3mulcqg_{s}_ns005", "mulcqg"), "MULCQS_DU": ("gt_p4_w6b2m3mulcqs_{s}_ns005", "mulcqs")}


def dem(a) -> None:
    import cuc_bo as CB
    CB.MU = True
    CB.dem(argparse.Namespace(bound=[b.format(s=s) for s in S3 for b, _ in ARM.values()]))


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    b = ARM["MULCQS_DU"][0]; gmh.bnd = lambda s: b.format(s=s); gmh.CD = os.path.join(gmh.CD, "mulcqs")
    print("A1R ->", GH.hoc(b.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def bao(a) -> None:
    import re
    GM, TC = os.path.join(CA, "n1126_gmh"), os.path.join(CA, "n1113_thuoc_cuoi")
    D = {m.group(1): tuple(int(x) for x in m.groups()[1:]) for m in (re.match(r"\| (gt_\S+) \| (\d+) / (\d+) \| (\d+) \| (\d+) \|", ln) for ln in open(a.dem, encoding="utf-8")) if m}
    J = {(arm, nh): [json.load(open(os.path.join(TC, f"cuoi_{b.format(s=s)}.json") if nh == "A2X" else os.path.join(GM, sub, f"cuoi_A1R_{s}.json"))) for s in S3]
         for arm, (b, sub) in ARM.items() for nh in ("A2X", "A2X + A1R")}
    L = ["## Kết quả natvi (tự sinh, `a2s.py bao`)", "", "Đếm trên tập định giá lưới (`cuc_bo.dem`): mối xoá vi bắt / tệp thật bị báo / tệp thật có dòng xoá", "",
         "| seed | " + " | ".join(ARM) + " |", "|---|---|---|---|"]
    for s in S3:
        L.append(f"| {s} | " + " | ".join("{} / {} · {} · {}".format(*D[b.format(s=s)][:2], *D[b.format(s=s)][2:]) for b, _ in ARM.values()) + " |")
    m = lambda arm, nh, lg_, k: float(np.mean([r[lg_][k] for r in J[(arm, nh)]]))  # noqa: E731
    vu = lambda arm, nh, lg_: sum(r[lg_]["vg"] + r[lg_]["v03"] for r in J[(arm, nh)])  # noqa: E731
    for nh in ("A2X + A1R", "A2X"):
        L += ["", f"Thước cuối, {nh}, TB 3 nền (Δ = MULCQS − MULCQG_DU; theo nền)", "", "| lg | chỉ số | " + " | ".join(ARM) + " | Δ vs MULCQG | Δ theo nền |", "|---|---|---|---|---|---|---|"]
        for lg_ in ("vi", "en"):
            for k in ("7a", "7b", "10g", "10x", "11g"):
                d3 = [r1[lg_][k] - r0[lg_][k] for r0, r1 in zip(J[("MULCQG_DU", nh)], J[("MULCQS_DU", nh)])]
                L.append(f"| {lg_} | {k} | " + " | ".join(f"{m(arm, nh, lg_, k):.4f}" for arm in ARM) + f" | {np.mean(d3):+.4f} | {' / '.join(f'{x:+.3f}' for x in d3)} |")
            for k in ("vg", "v03"):
                L.append(f"| {lg_} | {k} (tổng 3 nền) | " + " | ".join(str(sum(r[lg_][k] for r in J[(arm, nh)])) for arm in ARM) + " | | |")
    nh = "A2X + A1R"
    g = [("7b vi ≥ MULCQG_DU − 0,005", m("MULCQS_DU", nh, "vi", "7b"), m("MULCQG_DU", nh, "vi", "7b") - 0.005, ">="),
         ("tệp thật vi bị báo (vg + v03, tổng 3 nền) ≤ MULCQG_DU", vu("MULCQS_DU", nh, "vi"), vu("MULCQG_DU", nh, "vi"), "<="),
         ("7a vi ≥ nền DU − 0,005", m("MULCQS_DU", nh, "vi", "7a"), m("W6B2M3_DU", nh, "vi", "7a") - 0.005, ">="),
         ("10g vi ≥ nền DU − 0,005", m("MULCQS_DU", nh, "vi", "10g"), m("W6B2M3_DU", nh, "vi", "10g") - 0.005, ">=")]
    L += ["", "**Cổng natvi (đặt trước, BAO_A2S.md; A2X + A1R, TB 3 nền):**", ""]
    ok = True
    for ten, x, y, op in g:
        q = x >= y if op == ">=" else x <= y; ok &= q
        L.append(f"- {ten}: {x:.4f} {op} {y:.4f} {'✅' if q else '❌'}")
    L += ["", f"⇒ **MULCQS_DU natvi: {'QUA' if ok else 'TRƯỢT'}**", ""]
    print("\n".join(L))


def tt(a) -> None:
    sys.path.insert(0, os.environ["A2S_DU"])
    import du
    for k, v in du.ENV.items():
        os.environ.setdefault(k, v)
    import bao_kv as B
    import luoi_tt as LT
    import tt as T_
    goc = B.tt.oof; nat = "h6w6b2m3mulcqs_vft4v"
    B.tt.oof = lambda n_: goc(nat if n_ == "h6w6b2m3_vft4v" else n_)         # = luoi_tt_du (1): nguong harness tu OOF natvi cua ban nay
    CB, _, _, Z = LT.z0(); Xf = x_fold(); print(f"Z0 theo fold: {Z}; X theo fold: {Xf}", flush=True); d0 = B.bo_diem

    def bo_diem(ban, bo):                                                   # = luoi_tt_du.bo_diem, tang -> tang_s
        P = d0(ban, bo)
        if ban != "FBG_FTBE" or not P:
            return P
        G, R, tb, th = LT.nap(bo), T_.gop_bo(bo), T_.tep_bo(bo), B.muc_nat("FBGE_FTBE")[0]; n = collections.Counter()
        for i, sc in P.items():
            if str(tb[i][1].get("lang", ""))[:2] != "vi":
                continue
            if i not in G or R[i].get("h6") is None:
                n["vi_thieu_luoi_h6"] += 1; continue
            f = tb[i][2]
            sc[:, 1] = tang_s(CB, sc[:, 1].copy(), R[i]["h6"]["D"], G[i], Z[f], sc[:, 0].copy(), th[("vi", f)][0], n, nang_luong(tb[i][0]), Xf[f])
        print(f"  luoi {bo}: {dict(n)}", flush=True)
        return P
    B.bo_diem = bo_diem
    du.tt_(argparse.Namespace(ten=a.ten, md=a.md, cu=False, ghep="h"))


def _tu_kiem() -> None:
    rng = np.random.default_rng(0); x = np.concatenate([rng.normal(0, 0.1, 8000), rng.normal(0, 1e-4, 4800), rng.normal(0, 0.1, 8000)])  # loi 0,5 s | lang 0,3 s | loi
    e = nang_luong(x)
    assert trong_loi(e, 0.25, 20) and trong_loi(e, 1.05, 20)              # giua loi
    assert not trong_loi(e, 0.65, 20)                                       # giua lang 0,5-0,8 s
    assert not trong_loi(e, 0.52, 20) and trong_loi(e, 0.52, 80)            # vua vao lang: phai lang; X rat lon -> moi thu la loi
    assert not trong_loi(e, 0.0, 1e9)                                       # mep tep: cua so trai rong


if __name__ == "__main__":
    _tu_kiem()
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich_rl", "chon", "kiem", "dung", "dem", "a1r", "bao", "tt", "tu_kiem"])
    ap.add_argument("--s", default="vft4v"); ap.add_argument("--dem"); ap.add_argument("--ten", default="mulcqs_du"); ap.add_argument("--md")
    a = ap.parse_args()
    if a.cmd != "tu_kiem":
        globals()[a.cmd](a)
