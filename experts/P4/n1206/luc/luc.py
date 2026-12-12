# -*- coding: utf-8 -*-
"""06/12 luong LUC «luoi codec tu de cu dinh cho cot xoa» (lanes/P4/moi_0612/BAO_LUC.md). CHAY TRONG CAY VA_i8du (job chep file nay vao cay, cd qua mt.sh).
Chi vi, tep co z luoi (cache/n1205_luoimu, 4 gia thuyet), tung nen s, tren cot xoa MULCQG_DU (h6w6b2m3mulcqg_<s>; cot ghep giu fbgme3_<s>):
  1. buoc nhay mo coi: d = cuc dai cua zg (max z 4 gia thuyet dat len luoi khung DT, khung z j o thoi diem (j + 1) hop nhu a2s2.dinh_vi) trong +-WS,
     zg[d] >= Z0 fold (= MULCQG), KHONG co ung vien H6 trong +-0,5 s, KHONG bo_ghep (cot ghep nen +-0,5 s >= b0 fold).
  2. anh xa khop HANG long theo fold k: tep THAT cua cac fold khac; a_r = max logit cot xoa MULCQG_DU, o_r = max z mo coi (0 neu khong co);
     g_k(z) = quantile({a_r}, F_k(z)) (linear), F_k = CDF thuc nghiem {o_r}; z > max o_r -> max a_r + (z - max o_r).
  3. logit tai d = max(logit cu, g_k(z)); 2 khung ke ty le nhu cuc_bo.cong. Khong doi gi khac.
  dinh_gia            -> bang dinh gia (a) / (b) / (c) + cong dinh gia (a) TB >= 20 / nen -> cache/n1206_luc/QUA_DINH_GIA neu qua
  dung [--phu]        -> oof/h6w6b2m3luc_<s>.pkl ; --phu: nguon z n1206_luoimuk tren cot h6w6b2m3mulcqk_<s> -> oof/h6w6b2m3luck_<s>.pkl
  a1r --s S [--phu]   -> A1R hoc lai tren gt_p4_w6b2m3luc(k)_<S>_ns005 + gmh.do A1R -> cache/n1126_gmh/luc(k)/cuoi_A1R_<S>.json
  soi --s S           -> CHAN DOAN nguong / moi duoc-mat / dong sai gan cho ghi (khong phai cong)
  giai_phau --s S     -> cache/n1206_luc/gp_<S>.json (DU / MULCQG_DU / LUC_DU, A2X + A1R)
  bao                 -> bang thuoc cuoi + giai phau + cong G1-G3"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np

KHO = os.getcwd()                                                  # job cd vao cay (mt.sh) truoc khi goi
for p in ("experts/P4/n1205/luoi_codec", "experts/P4/n1206/a4t", ""):
    sys.path.insert(0, os.path.join(KHO, p))
import cuc_bo as CB  # noqa: E402
import luoi_du as LD  # noqa: E402  (CB.MU = True)
import a4t as A4  # noqa: E402     (recs, a1r_pkl, gan, ghep_edits)
from experts.P4 import common as C  # noqa: E402

S3, DT, Q0 = CB.SEEDS, C.DT, 0.99
K = int(round(0.5 / DT))                     # +-0,5 s (ung vien gan, bo_ghep)
WS = 2.0                                     # cua so cuc dai cuc bo (= a2s2.WS)
GATE = 20.0
NEN, MQG = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3mulcqg_{s}_ns005"
BAN = {False: ("n1205_luoimu", "h6w6b2m3mulcqg", "luc"), True: ("n1206_luoimuk", "h6w6b2m3mulcqk", "luck")}
GM = LD.GM; CD = os.path.join(C.P4, "cache", "n1206_luc")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731


def nap(phu: bool = False):
    """S (z luoi), U (ung vien H6 DU; dien CB.FOLD), Z0 theo fold (= MULCQG tren CHINH nguon z), items."""
    S = {i: [{"hop": h, "z": z} for _, _, h, z in hs] for i, hs in pickle.load(open(os.path.join(C.P4, "cache", BAN[phu][0], "all.pkl"), "rb")).items()}
    U = CB.ung()
    return S, U, CB.z0_fold(S, U, Q0), C.items_nat()


def zluoi(rs, T: int) -> np.ndarray:
    g = np.zeros(T, np.float32)
    for r in rs:
        z = np.asarray(r["z"], np.float32); d = ((np.arange(len(z)) + 1) * r["hop"] / DT).astype(int); m = d < T
        np.maximum.at(g, d[m], z[m])
    return g


def mo_coi(rs, T: int, ts, z0: float, pg, tg, ws: float = WS) -> list:
    """[(d, z)] buoc nhay mo coi (luat 1)."""
    g = zluoi(rs, T); w = int(round(ws / DT)); ts = np.asarray(sorted(set(int(t) for t in ts)), int); out = []
    for d in np.flatnonzero(g >= z0):
        lo = max(d - w, 0)
        if lo + int(np.argmax(g[lo:d + w + 1])) != d:
            continue                                                 # khong phai cuc dai trong +-WS (hoa: khung dau)
        if len(ts) and np.abs(ts - d).min() <= K:
            continue                                                 # co ung vien H6 trong +-0,5 s
        if pg is not None and pg[max(d - K, 0):d + K + 1].max() >= tg:
            continue                                                 # bo_ghep
        out.append((int(d), float(g[d])))
    return out


def mo_coi_tep(S, U, Z, o, PG, TG, it, i, ws: float = WS) -> list:
    T = len(o[i]); f = CB.FOLD.get(i, it[i]["fold"])
    return mo_coi(S[i], T, U.get(i, []), Z[f], PG.get(i), TG.get(i), ws)


def anh_xa(S, U, Z, o, PG, TG, it) -> dict:
    """{fold k: (a sap xep, o sap xep)} tu tep THAT cua cac fold khac (luat 2)."""
    A, O = collections.defaultdict(list), collections.defaultdict(list)
    for i in S:
        if i in o and it[i]["real"]:
            f = it[i]["fold"]; A[f].append(float(lg(np.asarray(o[i], np.float32)[:, 1]).max()))
            O[f].append(max([z for _, z in mo_coi_tep(S, U, Z, o, PG, TG, it, i)], default=0.0))
    return {k: (np.sort(sum((A[f] for f in A if f != k), [])), np.sort(sum((O[f] for f in O if f != k), []))) for k in sorted(A)}


def g_k(z: float, a: np.ndarray, oz: np.ndarray) -> float:
    if z > oz[-1]:
        return float(a[-1] + (z - oz[-1]))
    return float(np.quantile(a, np.searchsorted(oz, z, side="right") / len(oz)))


def ghi(c0, c, d: int, gz: float) -> bool:
    """logit tai d = max(logit cu, gz); 2 khung ke ty le nhu cuc_bo.cong."""
    p = float(1 / (1 + np.exp(-max(float(lg(c0[d])), gz))))
    if p <= c[d]:
        return False
    c[d] = p; b = max(float(c0[d]), 1e-6)
    for e in (-1, 1):
        if 0 <= d + e < len(c):
            c[d + e] = max(c[d + e], min(c0[d + e] * p / b, p))
    return True


def dinh_gia(a) -> None:
    from v6.natural import req_check as RC
    S, U, Z, it = nap(); os.makedirs(CD, exist_ok=True)
    print("# LUC định giá (CPU, chỉ đọc cache cây DU): bước nhảy mồ côi trên MULCQG_DU, thước cuối A2X + A1R, vi (b) không VSS, tập lưới\n")
    print(f"Z0 theo fold: { {f: round(v, 3) for f, v in Z.items()} }; cực đại cục bộ ±{WS} s; tập lưới {len(S)} tệp, thật {sum(it[i]['real'] for i in S)}\n")
    T = collections.Counter(); rows = []
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3mulcqg_{s}.pkl"), "rb")); PG, TG = LD.nguong_ghep(s)
        RB = A4.recs(MQG.format(s=s), A4.a1r_pkl(MQG.format(s=s))); t = collections.Counter(); zr = []
        for i in S:
            if i not in o:
                continue
            M = mo_coi_tep(S, U, Z, o, PG, TG, it, i); M05 = mo_coi_tep(S, U, Z, o, PG, TG, it, i, 0.5)
            t["mo_coi"] += len(M); t["mo_coi_cua_so_0.5s"] += len(M05)
            if it[i]["real"]:
                t["b_tep_that"] += 1; t["b_tep_that_co_mo_coi"] += bool(M); t["b_mo_coi_tep_that"] += len(M)
                if M:
                    zr.append(round(max(z for _, z in M), 1))
                continue
            r = RB.get(i)
            if r is None or RC.constraint_reasons(r) is not None:
                continue
            xs = [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
            xe = [e for e in r["_m"].get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
            edges = [x for e in A4.ghep_edits(r["_m"]) for x in (e["start"], e["end"])]
            tm = [(d + 0.5) * DT for d, _ in M]
            for e in xe:
                bat = any(RC.seg_match(e, x, "xoa") for x in xs); j = RC.joint_of(e); t["a_moi_xoa"] += 1
                if not bat:
                    t["a_sot"] += 1; t["a_sot_co_mo_coi"] += A4.gan(j, tm)
                    t["a_sot_co_mo_coi_cua_so_0.5s"] += A4.gan(j, [(d + 0.5) * DT for d, _ in M05])
                else:
                    t["a_bat_co_mo_coi"] += A4.gan(j, tm)
            xj = [RC.joint_of(e) for e in xe]
            for x in tm:
                t["c_mo_coi_tep_sua"] += 1
                t["c_gan_moi_xoa" if A4.gan(x, xj) else ("c_gan_mep_ghep" if A4.gan(x, edges) else "c_khong_gan_thao_tac")] += 1
        rows.append((s, t, sorted(zr, reverse=True)))
        for k, v in t.items():
            T[k] += v
        print(f"{s}: xong", file=sys.stderr, flush=True)
    keys = sorted(T)
    print("| khoá | " + " | ".join(s for s, _, _ in rows) + " | TB |\n|---|" + "---|" * (len(rows) + 1))
    for k in keys:
        print(f"| {k} | " + " | ".join(str(t[k]) for _, t, _ in rows) + f" | {T[k] / len(rows):.1f} |")
    for s, _, zr in rows:
        print(f"\n{s}: z mồ côi lớn nhất của từng tệp thật có mồ côi ({len(zr)} tệp): {zr}")
    # bang anh xa g_k (nen dau) de bao cao
    s = S3[0]; o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3mulcqg_{s}.pkl"), "rb")); PG, TG = LD.nguong_ghep(s); AX = anh_xa(S, U, Z, o, PG, TG, it)
    zs = (4.5, 6, 8, 10, 15, 20, 30)
    print(f"\nÁnh xạ g_k (logit) theo fold, nền {s}: số tệp thật / top-3 a_r / top-3 o_r / g_k tại z = {zs}\n")
    for k, (av, ov) in AX.items():
        print(f"- fold {k}: {len(av)} tệp; a {np.round(av[-3:][::-1], 2).tolist()}; o {np.round(ov[-3:][::-1], 2).tolist()}; g {[round(g_k(z, av, ov), 2) for z in zs]}")
    g = T["a_sot_co_mo_coi"] / len(rows)
    print(f"\n**Cổng định giá (đặt sẵn): (a) mối xoá vi đang sót có bước nhảy mồ côi ±0,5 s, TB {g:.1f} / nền ≥ {GATE:.0f} ⇒ {'QUA' if g >= GATE else 'TRƯỢT'}**")
    for f in ("QUA_DINH_GIA", "TRUOT_DINH_GIA"):
        if os.path.exists(os.path.join(CD, f)):
            os.remove(os.path.join(CD, f))
    open(os.path.join(CD, "QUA_DINH_GIA" if g >= GATE else "TRUOT_DINH_GIA"), "w").write(f"{g:.2f}\n")


def dung(a) -> None:
    S, U, Z, it = nap(a.phu); goc, tag = BAN[a.phu][1], BAN[a.phu][2]; print(f"{tag}: Z0 {Z}", flush=True)
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"{goc}_{s}.pkl"), "rb")); out = dict(o); PG, TG = LD.nguong_ghep(s)
        AX = anh_xa(S, U, Z, o, PG, TG, it); n = collections.Counter()
        for i in S:
            if i not in o:
                continue
            M = mo_coi_tep(S, U, Z, o, PG, TG, it, i)
            if not M:
                continue
            sc = np.asarray(o[i], np.float32).copy(); c0 = sc[:, 1].copy(); c = c0.copy(); av, ov = AX[it[i]["fold"]]
            for d, z in M:
                w = ghi(c0, c, d, g_k(z, av, ov)); n["mo_coi"] += 1; n["ghi"] += w; n["ghi_tep_that"] += w and bool(it[i]["real"])
            sc[:, 1] = c; out[i] = sc.astype(np.float16)
        print(f"h6w6b2m3{tag}_{s}: {dict(n)} -> {C.save_oof(f'h6w6b2m3{tag}_{s}', out)}", flush=True)


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    tag = BAN[a.phu][2]; b = f"gt_p4_w6b2m3{tag}_{{s}}_ns005"; gmh.bnd = lambda s: b.format(s=s); gmh.CD = os.path.join(GM, tag)
    print("A1R ->", GH.hoc(b.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["A1R"]))


def giai_phau(a) -> None:
    """Mot nen: moi xoa vi bat; dong xoa sai tach mep ghep sot / mep ghep da bat / cho khac / tep that; moc ghep trung — A2X + A1R, vi (b) khong VSS."""
    from v6.natural import req_check as RC
    s = a.s; out = {}; it = C.items_nat()
    for nm, b in (("DU", NEN), ("MULCQG_DU", MQG), ("LUC_DU", "gt_p4_w6b2m3luc_{s}_ns005")):
        R = A4.recs(b.format(s=s), A4.a1r_pkl(b.format(s=s))); t = collections.Counter()
        for i, r in R.items():
            if RC.constraint_reasons(r) is not None:
                continue
            c = RC.contrib(r)
            for k in ("tp_ghep", "fp_ghep", "hr_ghep", "nr_ghep", "tp_xoa", "fp_xoa", "hr_xoa", "nr_xoa"):
                t[k] += c[k]
            ge = A4.ghep_edits(r["_m"]); xe = [e for e in r["_m"].get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
            gr = [x for x in RC.live_rows(r) if RC.row_type(x) == "ghep" and RC.is_segment(x)]
            for x in RC.live_rows(r):
                if RC.row_type(x) != "xoa" or not RC.is_segment(x) or any(RC.seg_match(e, x, "xoa") for e in xe):
                    continue
                tx = (x["start"] + x["end"]) / 2; eg = [e for e in ge if A4.gan(tx, [e["start"], e["end"]])]
                if it[i]["real"]:
                    k = "tep_that"
                elif eg:
                    k = "mep_ghep_bat" if any(RC.seg_match(e, y, "ghep") for e in eg for y in gr) else "mep_ghep_sot"
                else:
                    k = "cho_khac"
                t["xoa_sai_" + k] += 1
        out[nm] = dict(t); print(s, nm, dict(t), flush=True)
    os.makedirs(CD, exist_ok=True); json.dump(out, open(os.path.join(CD, f"gp_{s}.json"), "w"))


def soi(a) -> None:
    """CHAN DOAN (khong phai cong, khong chon gi): nguong kenh xoa vi theo fold MULCQG_DU -> LUC_DU, moi xoa duoc / mat, dong xoa sai moi gan / xa
    cho ghi mo coi (khung cot xoa LUC khac MULCQG) — A2X + A1R, mot nen."""
    from v6.boundary import fuse9 as F9, fusion as F
    from v6.natural import req_check as RC
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    s = a.s; F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = (); goc = KCD.ZA1_PKL; R, TH = {}, {}
    for nm, b in (("MQG", MQG), ("LUC", "gt_p4_w6b2m3luc_{s}_ns005")):
        KCD.ZA1_PKL = A4.a1r_pkl(b.format(s=s)); ctx = F9.Ctx9(b.format(s=s), b.format(s=s), "h2", F.NAT_SETS, drop_real_src=("vss",)); u = wx.giai_ma("A2X")
        try:
            R[nm] = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
        finally:
            u(); KCD.ZA1_PKL = goc
        TH[nm] = {k: {kk: round(float(v), 4) for kk, v in d.items() if kk[0] == "vi"} for k, d in ctx._th.items()}
    for k in TH["MQG"]:
        if TH["MQG"][k] != TH["LUC"].get(k):
            print(f"ngưỡng {k}: MULCQG {TH['MQG'][k]} → LUC {TH['LUC'].get(k)}")
    o0 = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3mulcqg_{s}.pkl"), "rb")); o1 = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3luc_{s}.pkl"), "rb"))
    it = C.items_nat(); t = collections.Counter()
    for i, r1 in R["LUC"].items():
        r0 = R["MQG"].get(i)
        if r0 is None or it.get(i, {}).get("set") != "v6natvi" or str(it[i]["meta"].get("source")) == "vss":
            continue
        dd = np.flatnonzero(np.asarray(o0[i], np.float32)[:, 1] != np.asarray(o1[i], np.float32)[:, 1]) if i in o0 and i in o1 else []
        tg = [(d + 0.5) * DT for d in dd]
        xe = [e for e in r1["_m"].get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
        xs = {nm: [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x)] for nm, r in (("MQG", r0), ("LUC", r1))}
        for e in xe:
            b0, b1 = (any(RC.seg_match(e, x, "xoa") for x in xs[nm]) for nm in ("MQG", "LUC"))
            if b1 and not b0:
                t["moi_duoc" + ("_gan_cho_ghi" if A4.gan(RC.joint_of(e), tg) else "_xa_cho_ghi")] += 1
            elif b0 and not b1:
                t["moi_mat" + ("_tep_co_ghi" if len(dd) else "_tep_khong_ghi")] += 1
        for nm in ("MQG", "LUC"):
            for x in xs[nm]:
                if not any(RC.seg_match(e, x, "xoa") for e in xe):
                    t[f"sai_{nm}" + ("_gan_cho_ghi" if A4.gan((x["start"] + x["end"]) / 2, tg) else "")] += 1
        t["tep_co_ghi" + ("_that" if it[i]["real"] else "")] += bool(len(dd))
        for nm, r in (("MQG", r0), ("LUC", r1)):
            t[f"tep_that_bi_bao_{nm}"] += bool(it[i]["real"] and RC.live_rows(r))
    print(s, dict(sorted(t.items())), flush=True)


def bao(a) -> None:
    nap_j = lambda d: [json.load(open(os.path.join(d, f"cuoi_A1R_{s}.json"))) for s in S3]  # noqa: E731
    R = {"DU": nap_j(GM), "MULCQG_DU": nap_j(os.path.join(GM, "mulcqg")), "LUC_DU": nap_j(os.path.join(GM, "luc"))}
    if all(os.path.exists(os.path.join(GM, "luck", f"cuoi_A1R_{s}.json")) for s in S3):
        R["LUCK_DU (phụ)"] = nap_j(os.path.join(GM, "luck"))
    m = lambda nm, l_, k: float(np.mean([r[l_][k] for r in R[nm]]))  # noqa: E731
    sm = lambda nm, l_, k: int(sum(r[l_][k] for r in R[nm]))  # noqa: E731
    B = list(R)
    L = ["## Thước cuối A2X + A1R, TB 3 nền (tự sinh, `luc.py bao`)", "", "| lg | chỉ số | " + " | ".join(B) + " | Δ LUC vs MULCQG | LUC theo nền |", "|---|---|" + "---|" * (len(B) + 2)]
    for l_ in ("vi", "en"):
        for k in ("7a", "7b", "10g", "10x", "11g", "4"):
            L.append(f"| {l_} | {k} | " + " | ".join(f"{m(nm, l_, k):.4f}" for nm in B) + f" | {m('LUC_DU', l_, k) - m('MULCQG_DU', l_, k):+.4f} | "
                     + " / ".join(f"{r[l_][k]:.3f}" for r in R["LUC_DU"]) + " |")
        for k in ("vg", "v03"):
            L.append(f"| {l_} | {k} (tổng 3 nền) | " + " | ".join(str(sm(nm, l_, k)) for nm in B) + f" | {sm('LUC_DU', l_, k) - sm('MULCQG_DU', l_, k):+d} | "
                     + " / ".join(str(r[l_][k]) for r in R["LUC_DU"]) + " |")
    vu = lambda nm, l_: sm(nm, l_, "vg") + sm(nm, l_, "v03")  # noqa: E731
    d7b = m("LUC_DU", "vi", "7b") - m("MULCQG_DU", "vi", "7b")
    g1 = vu("LUC_DU", "vi") <= vu("DU", "vi") + 1
    g3 = m("LUC_DU", "vi", "7a") >= m("DU", "vi", "7a") - 0.005 and m("LUC_DU", "vi", "10g") >= m("DU", "vi", "10g") - 0.005
    en_k = ("7a", "7b", "10g", "10x", "11g")
    en = max(abs(m("LUC_DU", "en", k) - m("MULCQG_DU", "en", k)) for k in en_k); en_ok = en <= 0.005 and vu("LUC_DU", "en") <= vu("MULCQG_DU", "en")
    G = [("G1 tệp thật vi (vg + v03, tổng 3 nền) ≤ DU + 1", g1, f"DU {vu('DU', 'vi')} / MULCQG_DU {vu('MULCQG_DU', 'vi')} / LUC_DU {vu('LUC_DU', 'vi')}"),
         ("G2 7b vi ≥ MULCQG_DU + 0,015", d7b >= 0.015, f"{m('MULCQG_DU', 'vi', '7b'):.4f} → {m('LUC_DU', 'vi', '7b'):.4f} ({d7b:+.4f})"),
         ("G3 7a vi ≥ DU − 0,005 và 10g vi ≥ DU − 0,005", g3, "; ".join(f"{k} {m('DU', 'vi', k):.4f} → {m('LUC_DU', 'vi', k):.4f}" for k in ("7a", "10g"))),
         ("en không đổi (|Δ| ≤ 0,005 mọi chỉ số so MULCQG_DU, tệp thật en không tăng)", en_ok, f"max |Δ en| {en:.4f}; tệp thật en {vu('MULCQG_DU', 'en')} → {vu('LUC_DU', 'en')}")]
    L += ["", "**Cổng nhận (đặt trước, BAO_LUC.md):**", ""] + [f"- {k}: {v} — {'QUA' if o else 'TRƯỢT'}" for k, o, v in G]
    qua = all(o for _, o, _ in G); nho = not qua and g1 and g3 and en_ok and d7b >= 0.005
    L += ["", f"⇒ **LUC_DU: {'QUA cả 4 cổng' if qua else ('có lãi nhỏ, chưa đủ cổng (không tự nhận)' if nho else 'TRƯỢT')}**", ""]
    L += ["## Giải phẫu A2X + A1R (tổng 3 nền)", "", "| bản | mối xoá bắt (hr / nr) | xoá tp | xoá sai | mép ghép sót | mép ghép đã bắt | chỗ khác | tệp thật | mốc ghép trúng / tổng | ghép fp |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    gp = [json.load(open(os.path.join(CD, f"gp_{s}.json"))) for s in S3 if os.path.exists(os.path.join(CD, f"gp_{s}.json"))]
    for nm in ("DU", "MULCQG_DU", "LUC_DU"):
        t = collections.Counter()
        for x in gp:
            t.update(x[nm])
        xs = sum(t[f"xoa_sai_{k}"] for k in ("mep_ghep_sot", "mep_ghep_bat", "cho_khac", "tep_that"))
        L.append(f"| {nm} | {t['hr_xoa']:.0f} / {t['nr_xoa']:.0f} | {t['tp_xoa']:.0f} | {xs} | {t['xoa_sai_mep_ghep_sot']} | {t['xoa_sai_mep_ghep_bat']} | {t['xoa_sai_cho_khac']} | "
                 f"{t['xoa_sai_tep_that']} | {t['hr_ghep']:.0f} / {t['nr_ghep']:.0f} | {t['fp_ghep']:.0f} |")
    L.append(f"\n({len(gp)} / 3 nền có giải phẫu)")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dinh_gia", "dung", "a1r", "giai_phau", "soi", "bao"]); ap.add_argument("--s", default="vft4v")
    ap.add_argument("--phu", action="store_true")
    a = ap.parse_args(); {"dinh_gia": dinh_gia, "dung": dung, "a1r": a1r, "giai_phau": giai_phau, "soi": soi, "bao": bao}[a.cmd](a)
