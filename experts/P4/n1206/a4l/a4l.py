# -*- coding: utf-8 -*-
"""06/12 luong A4L «dau LOAI lam bo DINH TUYEN cho bang chung luoi codec» (lanes/P4/moi_0612/BAO_A4L.md).
CHAY TRONG CAY VA_i8du (job chep file nay vao cay, cd qua mt.sh). Tep co z luoi + ung vien H6 (ca 1 305 la vi), tung nen s.
Luat = MULCQG_DU (cuc_bo.dung --mu --z0q 0.99 --bo_ghep --lam 1, bound nen DU) + DUY NHAT: truoc cuc_bo.cong tai d,
  r = sigmoid(L[d]) (diem day LOAI, mo hinh fold cua tep, day_ft_loai_tatca.pkl, nhu ap.py); r < 0,5 -> KHONG cong.
  dinh_gia   -> ty le r < 0,5 theo nhom su kien MULCQG_DU (a) mep ghep SOT / (b) moi xoa that / (c) mep ghep bat / (d) tep that / (e) con lai,
                AUC r (b) vs (a), RTF uoc + CONG_DINH_GIA QUA|TRUOT
  dung       -> oof/h6w6b2m3mulcql2_<s>.pkl (cot xoa) + kiem tai lap MULCQG (bo dieu kien r) max |d| = 0
  a1r --s S  -> A1R hoc lai tren gt_p4_w6b2m3mulcql2_<S>_ns005 + gmh.do GOC / A1R -> cache/n1126_gmh/mulcql2/
  bao        -> giai phau (DU / MULCQG_DU / MULCQL2_DU) + bang thuoc cuoi A2X + A1R 3 nen + cong G1-G3 (dat truoc)
  selftest"""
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
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1205", "luoi_codec"))
import cuc_bo as CB  # noqa: E402
import luoi_du as LD  # noqa: E402  (dat CB.MU = True)
from experts.P4 import common as C  # noqa: E402

S3 = CB.SEEDS; DT = C.DT; Q0 = 0.99; MEP = 0.5; W0 = int(0.5 / DT); RT = 0.5
NEN, MQG, MQL = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3mulcqg_{s}_ns005", "gt_p4_w6b2m3mulcql2_{s}_ns005"
GM = os.path.join(KHO, "experts", "P4", "cache", "n1126_gmh")
LOAI = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong", "ft8", "day_ft_loai_tatca.pkl")
RTF_LOAI, HOP_LOAI = 0.0219, 2.0      # log 9d_20_loai_day: cham day 1 cua so 6 s moi buoc 2 s
lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731


def r_loai(L, d: int) -> float:
    return float(1.0 / (1.0 + np.exp(-float(L[min(d, len(L) - 1)]))))


def vong(c0, ts, r, z0, pg, tg):
    """Dung thu tu cuc_bo.dung: yield (d, add) cho moi ung vien KHONG bi bo_ghep chan."""
    T = len(c0)
    for t in sorted(set(ts)):
        lo, hi = max(t - 2, 0), min(t + 3, T)
        if lo >= hi:
            continue
        d = lo + int(np.argmax(c0[lo:hi])); add = max(0.0, CB.zloc(r, d * DT - 0.5, d * DT + 0.5) - z0)
        if pg is not None and pg[max(d - W0, 0):d + W0 + 1].max() >= tg:
            continue
        yield d, add


def nap():
    S, U = CB.nap_luoi(), CB.ung(); Z = CB.z0_fold(S, U, Q0)
    return S, U, Z, C.items_nat(), pickle.load(open(LOAI, "rb"))


def recs(bound: str) -> dict:
    """{id: record} thuoc cuoi, giai ma A2X + A1R (pkl hoc tren chinh bound), vi (b) khong VSS (nhu a4n.recs)."""
    from v6.boundary import fuse9 as F9, fusion as F
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = (); goc = KCD.ZA1_PKL
    KCD.ZA1_PKL = os.path.join(C.P4, "cache", f"giai_ma_hoc_{bound.replace('gt_p4_', '')}.pkl")
    ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",)); u = wx.giai_ma("A2X")
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        u(); KCD.ZA1_PKL = goc
    return {i: R[i] for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and str(ctx.items[i]["meta"].get("source")) != "vss"}


def gan(t: float, es: list) -> bool:
    return any(abs(t - x) <= MEP for x in es)


def mep_ghep(m: dict, r: dict):
    """(mep thao tac ghep SOT, mep thao tac ghep da BAT) so voi dong ghep cua ban ghi r."""
    from v6.natural import req_check as RC
    gr = [x for x in RC.live_rows(r) if RC.row_type(x) == "ghep" and RC.is_segment(x)]; sot, bat = [], []
    for e in m.get("edits") or []:
        if RC.is_segment(e) and RC.edit_type(e) == "ghep":
            (bat if any(RC.seg_match(e, x, "ghep") for x in gr) else sot).extend((e["start"], e["end"]))
    return sot, bat


def dinh_gia(a) -> None:
    from sklearn.metrics import roc_auc_score
    from v6.natural import req_check as RC
    S, U, Z, it, LR = nap()
    am = sum(len(S[i][0]["z"]) * S[i][0]["hop"] for i in S if i in U)
    print("# A4L định giá (CPU, chỉ đọc cache cây DU): sự kiện MULCQG_DU được cộng (sau bo_ghep); r = sigmoid LOAI tại d; "
          "sót / bắt theo MULCQG_DU thước cuối A2X + A1R; vi (b) không VSS, tập lưới\n")
    print(f"Z0 theo fold: { {f: round(v, 3) for f, v in Z.items()} }; âm tập lưới có ứng viên {am / 3600:.2f} h\n")
    NH = ("a_mep_ghep_sot", "b_moi_xoa", "c_mep_ghep_bat", "d_tep_that", "e_con_lai")
    P, AUC, NEV = {}, {}, {}
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); PG, TG = LD.nguong_ghep(s); RB = recs(MQG.format(s=s))
        t = collections.Counter(); rv = collections.defaultdict(list); nev = 0
        for i, r in S.items():
            if i not in o or i not in U:
                continue
            c0 = np.asarray(o[i], np.float32)[:, 1]; seen = set(); ev = []
            for d, add in vong(c0, U[i], r, Z[CB.FOLD[i]], PG.get(i), TG.get(i)):
                if d not in seen and add > 0 and c0[d] > 0:
                    seen.add(d); ev.append(d)
            nev += len(ev)
            if i not in RB or RC.constraint_reasons(RB[i]) is not None:
                continue
            m = it[i]["meta"]; sot, bat = mep_ghep(m, RB[i]); xj = [RC.joint_of(e) for e in m.get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
            for d in ev:
                td = (d + 0.5) * DT; rr = r_loai(LR[i], d)
                f = {"a_mep_ghep_sot": gan(td, sot), "b_moi_xoa": gan(td, xj), "c_mep_ghep_bat": gan(td, bat), "d_tep_that": bool(it[i]["real"])}
                f["e_con_lai"] = not any(f.values()); f["tong"] = True
                for k, v in f.items():
                    if v:
                        t[(k, "n")] += 1; t[(k, "thap")] += rr < RT; rv[k].append(rr)
                t[("ab", "n")] += f["a_mep_ghep_sot"] and f["b_moi_xoa"]
        P[s], NEV[s] = t, nev
        ya, yb = rv["a_mep_ghep_sot"], rv["b_moi_xoa"]
        AUC[s] = roc_auc_score([0] * len(ya) + [1] * len(yb), ya + yb) if ya and yb else float("nan")
        print(f"{s}: sự kiện được cộng {nev} (trên tập đo vi (b) không VSS {t[('tong', 'n')]}), r < 0,5 {t[('tong', 'thap')]}; (a)∩(b) {t[('ab', 'n')]}; "
              f"AUC r (b) vs (a) {AUC[s]:.3f}; trung vị r: " + ", ".join(f"{k[0]} {np.median(rv[k]):.3f}" for k in NH if rv[k]), flush=True)
    fr = lambda k, s: P[s][(k, "thap")] / max(P[s][(k, "n")], 1)  # noqa: E731
    print("\n| nhóm (không loại trừ) | " + " | ".join(f"{s}: r < 0,5 / n" for s in S3) + " | TB tỉ lệ r < 0,5 | TB tỉ lệ r ≥ 0,5 |")
    print("|---|" + "---|" * (len(S3) + 2))
    for k in NH + ("tong",):
        print(f"| {k} | " + " | ".join(f"{P[s][(k, 'thap')]} / {P[s][(k, 'n')]}" for s in S3) + f" | {np.mean([fr(k, s) for s in S3]):.3f} | {1 - np.mean([fr(k, s) for s in S3]):.3f} |")
    print(f"\nAUC r giữa (b) mối xoá thật (dương) và (a) mép ghép sót: {' / '.join(f'{AUC[s]:.3f}' for s in S3)}; TB {np.mean(list(AUC.values())):.3f}")
    ne = np.mean(list(NEV.values()))
    print(f"Chi phí LOAI trong sản phẩm (ước, không đo): {ne:.0f} sự kiện / {am / 3600:.2f} h âm; mỗi sự kiện 1 cửa sổ 6 s ≈ {RTF_LOAI * HOP_LOAI:.3f} s GPU "
          f"⇒ RTF thêm ≈ {ne * RTF_LOAI * HOP_LOAI / am:.5f} (cận trên nếu chấm dày cả tệp: {RTF_LOAI})")
    ga, gb = np.mean([fr("a_mep_ghep_sot", s) for s in S3]), 1 - np.mean([fr("b_moi_xoa", s) for s in S3])
    ok = ga >= 0.80 and gb >= 0.90
    print(f"\nCổng định giá (đặt sẵn): (a) r < 0,5 TB {ga:.3f} ≥ 0,80 {'QUA' if ga >= 0.80 else 'TRƯỢT'}; (b) r ≥ 0,5 TB {gb:.3f} ≥ 0,90 {'QUA' if gb >= 0.90 else 'TRƯỢT'}")
    print(f"CONG_DINH_GIA {'QUA' if ok else 'TRUOT'}")


def dung(a) -> None:
    """LUAT CHINH (BAO_A4L.md) -> oof/h6w6b2m3mulcql2_<s>.pkl; kiem tai lap MULCQG trong cung vong lap."""
    S, U, Z, it, LR = nap(); print(f"Z0 {Z}", flush=True)
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); q = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3mulcqg_{s}.pkl"), "rb"))
        PG, TG = LD.nguong_ghep(s); out = dict(o); n = collections.Counter(); lech = 0.0
        for i, r in S.items():
            if i not in o or i not in U:
                continue
            sc = np.asarray(o[i], np.float32).copy(); c0 = sc[:, 1].copy(); cq, cl = c0.copy(), c0.copy()
            for d, add in vong(c0, U[i], r, Z[CB.FOLD[i]], PG.get(i), TG.get(i)):
                n["mulcqg"] += CB.cong(c0, cq, d, add, lg_)
                if r_loai(LR[i], d) >= RT:
                    n["cong"] += CB.cong(c0, cl, d, add, lg_)
                else:
                    n["chan_loai"] += 1
            lech = max(lech, float(np.abs(cq.astype(np.float16).astype(np.float32) - np.asarray(q[i], np.float32)[:, 1]).max()))
            sc[:, 1] = cl; out[i] = sc.astype(np.float16)
        print(f"{s}: {dict(n)}; tai lap MULCQG max |d| = {lech:.2e} -> {C.save_oof(f'h6w6b2m3mulcql2_{s}', out)}", flush=True)
        assert lech == 0.0, "khong tai lap MULCQG"


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    gmh.bnd = lambda s: MQL.format(s=s); gmh.CD = os.path.join(GM, "mulcql2")
    print("A1R ->", GH.hoc(MQL.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def giai_phau() -> tuple:
    """A2X + A1R, vi (b) khong VSS, ca tap; sot / bat tinh theo dong ghep cua CHINH ban do. -> (dong bang, {(s, ban): Counter})"""
    from v6.natural import req_check as RC
    it = C.items_nat(); L, K = [], {}
    for s in S3:
        for nm, b in (("DU", NEN), ("MULCQG_DU", MQG), ("MULCQL2_DU", MQL)):
            t = collections.Counter()
            for i, r in recs(b.format(s=s)).items():
                if RC.constraint_reasons(r) is not None:
                    continue
                c = RC.contrib(r); m = r["_m"]
                for k in ("fp_ghep", "hr_ghep", "nr_ghep", "hr_xoa", "nr_xoa"):
                    t[k] += c[k]
                sot, bat = mep_ghep(m, r); t["sot"] += len(sot) // 2
                xe = [e for e in m.get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
                for x in RC.live_rows(r):
                    if RC.row_type(x) == "xoa" and RC.is_segment(x) and not any(RC.seg_match(e, x, "xoa") for e in xe):
                        tx = (x["start"] + x["end"]) / 2; t["sai"] += 1
                        t["that" if it[i]["real"] else "msot" if gan(tx, sot) else "mbat" if gan(tx, bat) else "khac"] += 1
            K[(s, nm)] = t
            L.append(f"| {s} | {nm} | {t['hr_xoa']:.0f} / {t['nr_xoa']:.0f} | {t['sai']} | {t['msot']} | {t['mbat']} | {t['khac']} | {t['that']} | "
                     f"{t['hr_ghep']:.0f} / {t['nr_ghep']:.0f} | {t['sot']} | {t['fp_ghep']:.0f} |")
            print(L[-1], file=sys.stderr, flush=True)
    return ["| nền | bản | mối xoá bắt / tổng | xoá sai | … mép ghép sót | … mép ghép bắt | … chỗ khác | … tệp thật | mốc ghép trúng / tổng | ghép sót | ghép fp |",
            "|---|---|---|---|---|---|---|---|---|---|---|"] + L, K


def bao(a) -> None:
    """Giai phau + bang thuoc cuoi A2X + A1R (TB 3 nen) DU / MULCQG_DU / MULCQL2_DU + cong G1-G3 dat truoc (BAO_A4L.md)."""
    R = {"DU": [json.load(open(os.path.join(GM, f"cuoi_A1R_{s}.json"))) for s in S3],
         "MULCQG_DU": [json.load(open(os.path.join(GM, "mulcqg", f"cuoi_A1R_{s}.json"))) for s in S3],
         "MULCQL2_DU": [json.load(open(os.path.join(GM, "mulcql2", f"cuoi_A1R_{s}.json"))) for s in S3]}
    m = lambda nm, lg, k: float(np.mean([r[lg][k] for r in R[nm]]))  # noqa: E731
    sm = lambda nm, lg, k: int(sum(r[lg][k] for r in R[nm]))  # noqa: E731
    L = ["| lg | chỉ số | DU | MULCQG_DU | MULCQL2_DU | Δ vs DU | Δ vs MULCQG | theo nền (MULCQL2) |", "|---|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for k in ("7a", "7b", "10g", "10x", "11g", "4"):
            L.append(f"| {lg} | {k} | {m('DU', lg, k):.4f} | {m('MULCQG_DU', lg, k):.4f} | {m('MULCQL2_DU', lg, k):.4f} | {m('MULCQL2_DU', lg, k) - m('DU', lg, k):+.4f} | "
                     f"{m('MULCQL2_DU', lg, k) - m('MULCQG_DU', lg, k):+.4f} | {' / '.join(f'{r[lg][k]:.3f}' for r in R['MULCQL2_DU'])} |")
        for k in ("vg", "v03"):
            L.append(f"| {lg} | {k} (tổng 3 nền) | {sm('DU', lg, k)} | {sm('MULCQG_DU', lg, k)} | {sm('MULCQL2_DU', lg, k)} | {sm('MULCQL2_DU', lg, k) - sm('DU', lg, k):+d} | "
                     f"{sm('MULCQL2_DU', lg, k) - sm('MULCQG_DU', lg, k):+d} | {' / '.join(str(r[lg][k]) for r in R['MULCQL2_DU'])} |")
    gp, K = giai_phau()
    vu = lambda nm, lg: sm(nm, lg, "vg") + sm(nm, lg, "v03")  # noqa: E731
    en_k = ("7a", "7b", "10g", "10x", "11g"); dsai = float(np.mean([K[(s, "MULCQG_DU")]["sai"] - K[(s, "MULCQL2_DU")]["sai"] for s in S3]))
    G = {"G1": (vu("MULCQL2_DU", "vi") <= vu("DU", "vi") + 1, f"tệp thật vi (vg + v03, tổng 3 nền) {vu('DU', 'vi')} → {vu('MULCQL2_DU', 'vi')} (≤ {vu('DU', 'vi') + 1})"),
         "G2": (m("MULCQL2_DU", "vi", "7b") >= m("MULCQG_DU", "vi", "7b") + 0.010,
                f"7b vi {m('MULCQG_DU', 'vi', '7b'):.4f} → {m('MULCQL2_DU', 'vi', '7b'):.4f} ({m('MULCQL2_DU', 'vi', '7b') - m('MULCQG_DU', 'vi', '7b'):+.4f}; cần ≥ +0,010)"),
         "G3": (m("MULCQL2_DU", "vi", "7a") >= 0.8188 and m("MULCQL2_DU", "vi", "10g") >= 0.7261,
                f"7a vi {m('MULCQL2_DU', 'vi', '7a'):.4f} (cần ≥ 0,8188); 10g vi {m('MULCQL2_DU', 'vi', '10g'):.4f} (cần ≥ 0,7261)")}
    q = {k: o for k, (o, _) in G.items()}
    ngang = q["G1"] and q["G3"] and m("MULCQL2_DU", "vi", "7b") >= m("MULCQG_DU", "vi", "7b") and dsai >= 30
    kl = "QUA cả 3 cổng" if all(q.values()) else "«ngang, sạch hơn» (trượt G2), không tự nhận" if ngang else "TRƯỢT"
    L += ["", "**Cổng nhận (đặt trước, BAO_A4L.md), thước cuối A2X + A1R, TB 3 nền:**", ""] + [f"- {k}: {v} — {'QUA' if o else 'TRƯỢT'}" for k, (o, v) in G.items()]
    L += [f"- en không đổi (kiểm): " + "; ".join(f"{k} {m('MULCQL2_DU', 'en', k) - m('DU', 'en', k):+.4f}" for k in en_k),
          f"- dòng xoá sai MULCQG_DU − MULCQL2_DU, TB / nền: {dsai:+.1f} (điều kiện «ngang, sạch hơn» cần ≥ 30)", "", f"⇒ **MULCQL2_DU: {kl}**", "",
          "## Giải phẫu (A2X + A1R, vi (b) không VSS)", ""] + gp
    print("\n".join(L))


def selftest() -> None:
    assert r_loai(np.array([0.0, 5.0]), 7) > 0.99 and abs(r_loai(np.zeros(3), 0) - 0.5) < 1e-9
    c0 = np.array([0.1, 0.5, 0.9, 0.5, 0.1], np.float32)
    ev = list(vong(c0, [2], [{"hop": DT, "z": np.full(5, 9.0, np.float32)}], 4.0, None, None)); assert ev == [(2, 5.0)], ev
    assert list(vong(c0, [2], [{"hop": DT, "z": np.zeros(5, np.float32)}], 4.0, np.ones(5), 0.5)) == [], "bo_ghep chan"
    print("a4l selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dinh_gia", "dung", "a1r", "bao", "selftest"]); ap.add_argument("--s", default="vft4v")
    a = ap.parse_args(); {"dinh_gia": dinh_gia, "dung": dung, "a1r": a1r, "bao": bao, "selftest": lambda a: selftest()}[a.cmd](a)
