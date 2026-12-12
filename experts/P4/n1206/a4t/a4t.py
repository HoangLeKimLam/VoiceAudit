# -*- coding: utf-8 -*-
"""06/12 luong A4T «luoi co kieu» (lanes/P4/moi_0612/BAO_A4T.md). CHAY TRONG CAY VA_i8du (job chep file nay vao cay, cd qua mt.sh).
Mot moi xoa = MOT buoc nhay pha luoi dung rieng; mot doan ghep = HAI buoc nhay kep mot doan. Hai dinh luoi (z - Z0 > 0, nhu MULCQG, truoc bo_ghep)
ke nhau trong tep cach d in [dmin, dmax] (phan vi 1 % / 99 % do dai doan ghep that, LONG theo fold) -> bang chung sang cot GHEP o hai mep,
khong cong cot xoa o hai dinh do; dinh le -> y nhu MULCQG (cuc_bo.dung --mu --z0q 0.99 --bo_ghep --lam 1, nen DU).
  dinh_gia            -> bang dinh gia (a) / (b) / (c) tren MULCQG_DU, 3 nen (stdout, markdown)
  dung                -> oof/h6w6b2m3mulcqt_<s>.pkl (cot xoa), oof/fbgme3t_<s>.pkl (cot ghep)
  a1r --s S           -> A1R hoc lai tren gt_p4_w6b2m3mulcqt_<S>_ns005 + gmh.do GOC / A1R -> cache/n1126_gmh/mulcqt/
  giai_phau           -> dong xoa sai / moc ghep trung (A2X + A1R) nen DU, MULCQG_DU, MULCQT_DU
  bao                 -> bang thuoc cuoi A2X + A1R 3 nen + cong G1-G4 (dat truoc)"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
LC = os.path.join(KHO, "experts", "P4", "n1205", "luoi_codec")
sys.path.insert(0, KHO); sys.path.insert(0, LC)
import cuc_bo as CB  # noqa: E402
import luoi_du as LD  # noqa: E402  (dat CB.MU = True)
from experts.P4 import common as C  # noqa: E402

S3 = CB.SEEDS; DT = C.DT; LAM = 1.0; Q0 = 0.99; MEP = 0.5
NEN, MQG, MQT = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3mulcqg_{s}_ns005", "gt_p4_w6b2m3mulcqt_{s}_ns005"
GM = os.path.join(KHO, "experts", "P4", "cache", "n1126_gmh"); TC = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731


def nap():
    """S (z luoi 4 gia thuyet), U (ung vien H6 DU), Z0 theo fold (= MULCQG), [dmin, dmax] theo fold, items."""
    S, U = CB.nap_luoi(), CB.ung(); Z = CB.z0_fold(S, U, Q0); it = C.items_nat()
    return S, U, Z, khoang(S, it), it


def ghep_edits(m: dict) -> list:
    from v6.natural import req_check as RC
    return [e for e in m.get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "ghep"]


def khoang(S, it) -> dict:
    """{fold: (dmin, dmax)} = phan vi 1 % / 99 % do dai doan ghep that (tep luoi) cua CAC FOLD KHAC."""
    L = collections.defaultdict(list)
    for i in S:
        L[it[i]["fold"]] += [e["end"] - e["start"] for e in ghep_edits(it[i]["meta"])]
    return {f: tuple(float(x) for x in np.quantile(sum((v for g, v in L.items() if g != f), []), [0.01, 0.99])) for f in range(5)}


def dinh(c0, ts, r) -> dict:
    """{d: z}: dinh cot xoa tai ung vien (nhu cuc_bo.dung): d = argmax c0 trong t +-2 khung; z = max z luoi +-0,5 s quanh d."""
    T, P = len(c0), {}
    for t in sorted(set(ts)):
        lo, hi = max(t - 2, 0), min(t + 3, T)
        if lo < hi:
            d = lo + int(np.argmax(c0[lo:hi])); P[d] = CB.zloc(r, d * DT - 0.5, d * DT + 0.5)
    return P


def cap(P: dict, z0: float, dmin: float, dmax: float) -> list:
    """LUAT CAP: dinh luoi (z > Z0) xep theo thoi gian; trai -> phai, dinh chua dung ghep voi dinh luoi KE TIEP neu (d2 - d1) * DT in [dmin, dmax]."""
    L = sorted(d for d, z in P.items() if z > z0); out = []; k = 0
    while k < len(L) - 1:
        if dmin <= (L[k + 1] - L[k]) * DT <= dmax:
            out.append((L[k], L[k + 1])); k += 2
        else:
            k += 1
    return out


def recs(bound: str, a1r_pkl: str | None) -> dict:
    """{id: record} thuoc cuoi (higher + tach xoa), giai ma A2X (+ A1R neu co pkl), vi (b) khong VSS (nhu giai_phau_7a.recs)."""
    from v6.boundary import fuse9 as F9, fusion as F
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = (); goc = KCD.ZA1_PKL
    if a1r_pkl:
        KCD.ZA1_PKL = a1r_pkl
    ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",)); u = wx.giai_ma("A2X")
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        u(); KCD.ZA1_PKL = goc
    return {i: R[i] for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and str(ctx.items[i]["meta"].get("source")) != "vss"}


def a1r_pkl(bound: str) -> str:
    return os.path.join(C.P4, "cache", f"giai_ma_hoc_{bound.replace('gt_p4_', '')}.pkl")


def gan(t: float, es: list) -> bool:
    return any(abs(t - x) <= MEP for x in es)


def dinh_gia(a) -> None:
    from v6.natural import req_check as RC
    S, U, Z, K, it = nap()
    print("# A4T định giá (CPU, chỉ đọc cache cây DU): MULCQG_DU, thước cuối A2X + A1R, vi (b) không VSS, tập lưới\n")
    print(f"Z0 theo fold: { {f: round(v, 3) for f, v in Z.items()} }  \n[dmin, dmax] theo fold (s): { {f: (round(x, 3), round(y, 3)) for f, (x, y) in K.items()} }\n")
    T = collections.Counter(); rows_md = []
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); PG, TG = LD.nguong_ghep(s)
        RA, RB = recs(NEN.format(s=s), a1r_pkl(NEN.format(s=s))), recs(MQG.format(s=s), a1r_pkl(MQG.format(s=s)))
        t = collections.Counter(); zthat = []
        for i, r in S.items():
            if i not in RB or RC.constraint_reasons(RB[i]) is not None:
                continue
            m, f = it[i]["meta"], it[i]["fold"]; z0 = Z[CB.FOLD.get(i, f)]; dmin, dmax = K[f]
            P = dinh(np.asarray(o[i], np.float32)[:, 1], U[i], r) if i in o and i in U else {}; Pl = {d: z for d, z in P.items() if z > z0}
            w0 = int(0.5 / DT); bo = {d for d in Pl if i in PG and PG[i][max(d - w0, 0):d + w0 + 1].max() >= TG[i]}
            t["dinh_luoi"] += len(Pl); t["dinh_luoi_bo_ghep"] += len(bo)
            ge = ghep_edits(m); xj = [RC.joint_of(e) for e in m.get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
            edges = [x for e in ge for x in (e["start"], e["end"])]
            # (a) dong xoa sai (khong trung moi xoa that) co tam cach mep doan ghep that <= 0,5 s
            for nm, R in (("A", RA), ("B", RB)):
                xs = [x for x in RC.live_rows(R[i]) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
                gr = [x for x in RC.live_rows(R[i]) if RC.row_type(x) == "ghep" and RC.is_segment(x)]
                for x in xs:
                    tx = (x["start"] + x["end"]) / 2; kg = any(RC.joint_dist(tx, y) <= MEP for y in gr)   # chan doan: tam dong xoa cach dong GHEP he thong <= 0,5 s
                    if not any(RC.seg_match(e, x, "xoa") for e in m.get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"):
                        t[f"a_xoa_sai_{nm}"] += 1; t[f"a_xoa_sai_mep_ghep_{nm}"] += gan(tx, edges)
                        t[f"a_xoa_sai_tep_that_{nm}"] += bool(it[i]["real"]); t[f"a_xoa_sai_gan_dong_ghep_{nm}"] += kg
                        eg = [e for e in ge if gan(tx, [e["start"], e["end"]])]
                        if eg:
                            t[f"a_xoa_sai_mep_ghep_{'bat' if any(RC.seg_match(e, y, 'ghep') for e in eg for y in gr) else 'sot'}_{nm}"] += 1
                    else:
                        t[f"a_xoa_dung_gan_dong_ghep_{nm}"] += kg
            # (b) thao tac ghep dang SOT tren MULCQG_DU, mep co dinh luoi
            gb = [x for x in RC.live_rows(RB[i]) if RC.row_type(x) == "ghep" and RC.is_segment(x)]
            cp = cap(P, z0, dmin, dmax)
            for e in ge:
                sot = not any(RC.seg_match(e, x, "ghep") for x in gb); k = "sot" if sot else "bat"; t[f"b_ghep_{k}"] += 1
                A = {d for d in Pl if abs((d + 0.5) * DT - e["start"]) <= MEP}; B = {d for d in Pl if abs((d + 0.5) * DT - e["end"]) <= MEP}
                hai = any(p != q for p in A for q in B)
                if hai:
                    t[f"b_{k}_hai_mep"] += 1; t[f"b_{k}_hai_mep_trong_khoang"] += any(p != q and dmin <= abs(q - p) * DT <= dmax for p in A for q in B)
                    t[f"b_{k}_luat_cap_trung"] += any(p in A and q in B or p in B and q in A for p, q in cp)
                elif A or B:
                    t[f"b_{k}_mot_mep" if not (A & B) else f"b_{k}_mot_dinh_ca_hai_mep"] += 1
            # (c) moi cap cua luat CAP: phan loai
            for p, q in cp:
                tp, tq = (p + 0.5) * DT, (q + 0.5) * DT; zm = min(P[p], P[q]) - z0
                if it[i]["real"]:
                    t["c_tep_that"] += 1; zthat.append(round(zm, 2)); continue
                eg = [e for e in ge if abs(tp - e["start"]) <= MEP and abs(tq - e["end"]) <= MEP]
                if eg:
                    t["c_dung_doan_ghep_" + ("sot" if not any(RC.seg_match(e, x, "ghep") for e in eg for x in gb) else "bat")] += 1; continue
                nx = gan(tp, xj) + gan(tq, xj)
                if nx == 2:
                    t["c_hai_dinh_gan_moi_xoa" + ("_cung_moi" if any(gan(tp, [j]) and gan(tq, [j]) for j in xj) else "_khac_moi")] += 1
                elif nx == 1:
                    t["c_mot_dinh_gan_moi_xoa"] += 1
                elif gan(tp, edges) or gan(tq, edges):
                    t["c_mot_dinh_gan_mep_ghep"] += 1
                else:
                    t["c_khac"] += 1
            t["c_tong_cap"] += len(cp)
        rows_md.append((s, t, zthat))
        for k, v in t.items():
            T[k] += v
    keys = sorted(T)
    print("| khoá | " + " | ".join(s for s, _, _ in rows_md) + " | TB |\n|---|" + "---|" * (len(rows_md) + 1))
    for k in keys:
        print(f"| {k} | " + " | ".join(str(t[k]) for _, t, _ in rows_md) + f" | {T[k] / len(rows_md):.1f} |")
    for s, _, zt in rows_md:
        print(f"\n{s}: min(z1, z2) − Z0 của các cặp trên tệp thật: {zt}")
    g = T["b_sot_hai_mep"] / len(rows_md)
    print(f"\n**Cổng định giá (đặt sẵn): (b) sót, cả hai mép có đỉnh lưới, TB {g:.1f} / nền ≥ 30 ⇒ {'QUA' if g >= 30 else 'TRƯỢT'}**")


def dung(a) -> None:
    """LUAT CHINH (BAO_A4T.md): cap -> cot ghep hai mep, khong cong xoa; dinh le -> MULCQG (bo_ghep). Ghi h6w6b2m3mulcqt_<s>, fbgme3t_<s>."""
    S, U, Z, K, it = nap(); print(f"Z0 {Z}\nK {K}", flush=True)
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); g = pickle.load(open(os.path.join(C.OOF_DIR, f"fbgme3_{s}.pkl"), "rb"))
        out, gout = dict(o), dict(g); PG, TG = LD.nguong_ghep(s); n = collections.Counter(); w0 = int(0.5 / DT)
        for i, r in S.items():
            if i not in o or i not in U:
                continue
            sc = np.asarray(o[i], np.float32).copy(); c0 = sc[:, 1].copy(); c = c0.copy()
            gs = np.asarray(g[i], np.float32).copy(); g0 = gs[:, 0].copy(); gc = g0.copy(); T = len(c0); assert len(g0) == T, i
            z0 = Z[CB.FOLD[i]]; P = dinh(c0, U[i], r); cp = cap(P, z0, *K[it[i]["fold"]]); trong = {d for pq in cp for d in pq}
            for p, q in cp:
                add = LAM * max(0.0, min(P[p], P[q]) - z0)
                for d in (p, q):
                    lo, hi = max(d - 2, 0), min(d + 3, T); e = lo + int(np.argmax(g0[lo:hi]))
                    n["cong_ghep"] += CB.cong(g0, gc, e, add, lg_)
                n["cap"] += 1
            for d, z in P.items():
                add = LAM * max(0.0, z - z0)
                if add <= 0 or d in trong:
                    continue
                if i in PG and PG[i][max(d - w0, 0):d + w0 + 1].max() >= TG[i]:
                    n["bo_ghep"] += 1; continue
                n["cong_xoa"] += CB.cong(c0, c, d, add, lg_)
            sc[:, 1] = c; out[i] = sc.astype(np.float16); gs[:, 0] = gc; gout[i] = gs.astype(np.float16)
        print(f"{s}: {dict(n)} -> {C.save_oof(f'h6w6b2m3mulcqt_{s}', out)} , {C.save_oof(f'fbgme3t_{s}', gout)}", flush=True)


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    gmh.bnd = lambda s: MQT.format(s=s); gmh.CD = os.path.join(GM, "mulcqt")
    print("A1R ->", GH.hoc(MQT.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def giai_phau(a) -> None:
    """Moi nen: dong xoa sai (tong, gan mep ghep), moc ghep trung (hr), dong ghep fp, moi xoa trung — A2X + A1R, vi (b) khong VSS, ca tap."""
    from v6.natural import req_check as RC
    it = C.items_nat(); print("| nền | bản | xoá tp | xoá sai | xoá sai ≤ 0,5 s mép ghép | mốc ghép trúng / tổng | ghép fp | mốc xoá trúng |\n|---|---|---|---|---|---|---|---|")
    for s in S3:
        for nm, b in (("DU", NEN), ("MULCQG_DU", MQG), ("MULCQT_DU", MQT)):
            R = recs(b.format(s=s), a1r_pkl(b.format(s=s))); t = collections.Counter()
            for i, r in R.items():
                if RC.constraint_reasons(r) is not None:
                    continue
                c = RC.contrib(r); edges = [x for e in ghep_edits(r["_m"]) for x in (e["start"], e["end"])]
                for k in ("tp_ghep", "fp_ghep", "hr_ghep", "nr_ghep", "tp_xoa", "fp_xoa", "hr_xoa"):
                    t[k] += c[k]
                xe = [e for e in r["_m"].get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
                for x in RC.live_rows(r):
                    if RC.row_type(x) == "xoa" and RC.is_segment(x) and not any(RC.seg_match(e, x, "xoa") for e in xe):
                        t["mep"] += gan((x["start"] + x["end"]) / 2, edges)
            print(f"| {s} | {nm} | {t['tp_xoa']:.0f} | {t['fp_xoa']:.0f} | {t['mep']} | {t['hr_ghep']:.0f} / {t['nr_ghep']:.0f} | {t['fp_ghep']:.0f} | {t['hr_xoa']:.0f} |", flush=True)


def bao(a) -> None:
    """Bang thuoc cuoi A2X + A1R (TB 3 nen) DU / MULCQG_DU / MULCQT_DU + cong G1-G4 dat truoc (BAO_A4T.md)."""
    R = {"DU": [json.load(open(os.path.join(GM, f"cuoi_A1R_{s}.json"))) for s in S3],
         "MULCQG_DU": [json.load(open(os.path.join(GM, "mulcqg", f"cuoi_A1R_{s}.json"))) for s in S3],
         "MULCQT_DU": [json.load(open(os.path.join(GM, "mulcqt", f"cuoi_A1R_{s}.json"))) for s in S3]}
    m = lambda nm, lg, k: float(np.mean([r[lg][k] for r in R[nm]]))  # noqa: E731
    sm = lambda nm, lg, k: int(sum(r[lg][k] for r in R[nm]))  # noqa: E731
    L = ["| lg | chỉ số | DU | MULCQG_DU | MULCQT_DU | Δ vs DU | Δ vs MULCQG | theo nền (MULCQT) |", "|---|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for k in ("7a", "7b", "10g", "10x", "11g", "4"):
            L.append(f"| {lg} | {k} | {m('DU', lg, k):.4f} | {m('MULCQG_DU', lg, k):.4f} | {m('MULCQT_DU', lg, k):.4f} | {m('MULCQT_DU', lg, k) - m('DU', lg, k):+.4f} | "
                     f"{m('MULCQT_DU', lg, k) - m('MULCQG_DU', lg, k):+.4f} | {' / '.join(f'{r[lg][k]:.3f}' for r in R['MULCQT_DU'])} |")
        for k in ("vg", "v03"):
            L.append(f"| {lg} | {k} (tổng 3 nền) | {sm('DU', lg, k)} | {sm('MULCQG_DU', lg, k)} | {sm('MULCQT_DU', lg, k)} | {sm('MULCQT_DU', lg, k) - sm('DU', lg, k):+d} | "
                     f"{sm('MULCQT_DU', lg, k) - sm('MULCQG_DU', lg, k):+d} | |")
    vu = lambda nm, lg: sm(nm, lg, "vg") + sm(nm, lg, "v03")  # noqa: E731
    en_k = ("7a", "7b", "10g", "10x", "11g")
    G = [("G1 tệp thật vi (vg + v03, tổng 3 nền) ≤ DU + 1; en không đổi", vu("MULCQT_DU", "vi") <= vu("DU", "vi") + 1 and vu("MULCQT_DU", "en") == vu("DU", "en"),
           f"vi {vu('DU', 'vi')} → {vu('MULCQT_DU', 'vi')}; en {vu('DU', 'en')} → {vu('MULCQT_DU', 'en')}"),
         ("G2 7b vi ≥ MULCQG_DU + 0,010", m("MULCQT_DU", "vi", "7b") >= m("MULCQG_DU", "vi", "7b") + 0.010,
          f"{m('MULCQG_DU', 'vi', '7b'):.4f} → {m('MULCQT_DU', 'vi', '7b'):.4f} ({m('MULCQT_DU', 'vi', '7b') - m('MULCQG_DU', 'vi', '7b'):+.4f})"),
         ("G3 7a vi và 10g vi ≥ DU − 0,005", all(m("MULCQT_DU", "vi", k) >= m("DU", "vi", k) - 0.005 for k in ("7a", "10g")),
          "; ".join(f"{k} {m('DU', 'vi', k):.4f} → {m('MULCQT_DU', 'vi', k):.4f}" for k in ("7a", "10g"))),
         ("G4 mọi chỉ số en ≥ DU − 0,005", all(m("MULCQT_DU", "en", k) >= m("DU", "en", k) - 0.005 for k in en_k),
          "; ".join(f"{k} {m('MULCQT_DU', 'en', k) - m('DU', 'en', k):+.4f}" for k in en_k))]
    L += ["", "**Cổng nhận (đặt trước, BAO_A4T.md), thước cuối A2X + A1R, TB 3 nền:**", ""] + [f"- {k}: {v} — {'QUA' if o else 'TRƯỢT'}" for k, o, v in G]
    L += ["", f"⇒ **MULCQT_DU: {'QUA cả 4 cổng' if all(o for _, o, _ in G) else 'TRƯỢT'}**"]
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dinh_gia", "dung", "a1r", "giai_phau", "bao"]); ap.add_argument("--s", default="vft4v")
    a = ap.parse_args(); {"dinh_gia": dinh_gia, "dung": dung, "a1r": a1r, "giai_phau": giai_phau, "bao": bao}[a.cmd](a)
