# -*- coding: utf-8 -*-
"""06/12 luong A4N «gan loai ghep / xoa cho bang chung luoi theo BIEN so voi nguong kenh» (lanes/P4/moi_0612/BAO_A4N.md).
CHAY TRONG CAY VA_i8du (job chep file nay vao cay, cd qua mt.sh). Chi vi, tep co z luoi (cache/n1205_luoimu), tung nen s.
Su kien = dinh d quanh ung vien H6 voi z cuc bo > Z0 cua fold (dung nhu MULCQG), TRUOC bo_ghep:
  m_x = logit h6w6b2m3_<s>[d, 1] - logit(b1),  m_g = max logit fbgme3_<s>[d +- 0,5 s, 0] - logit(b0)
  (b0 / b1 = nguong kenh ghep / xoa thuoc cuoi @ 0,5 % cua (vi, fold tep), tep that fold khac, bound nen DU gt_p4_w6b2m3_<s>_ns005)
  m_g > m_x -> cong LAM * max(0, z - Z0) vao cot GHEP tai argmax cot ghep trong +-0,5 s (cuc_bo.cong), KHONG cong xoa
  nguoc lai -> y nhu MULCQG (bo_ghep roi cong cot xoa).
  dinh_gia   -> bang ty le m_g > m_x theo nhom (a) mep ghep SOT / (b) moi xoa that / (c) mep ghep da bat / (d) tep that / (e) con lai + cong
  dung       -> oof/h6w6b2m3mulcqn_<s>.pkl, oof/fbgme3n_<s>.pkl
  a1r --s S  -> A1R hoc lai tren gt_p4_w6b2m3mulcqn_<S>_ns005 + gmh.do GOC / A1R -> cache/n1126_gmh/mulcqn/
  giai_phau  -> moi xoa bat, dong xoa sai theo mep ghep sot / bat / cho khac / tep that, moc ghep trung, ghep sot: DU / MULCQG_DU / MULCQN_DU
  bao        -> bang thuoc cuoi A2X + A1R 3 nen + cong G1-G4 (dat truoc)"""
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
import luoi_du  # noqa: E402,F401  (dat CB.MU = True)
from experts.P4 import common as C  # noqa: E402

S3 = CB.SEEDS; DT = C.DT; LAM = 1.0; Q0 = 0.99; MEP = 0.5; W0 = int(0.5 / DT)
NEN, MQG, MQN = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3mulcqg_{s}_ns005", "gt_p4_w6b2m3mulcqn_{s}_ns005"
GM = os.path.join(KHO, "experts", "P4", "cache", "n1126_gmh")
lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731


def nguong(s: str):
    """Bound nen DU: ({id: cot ghep bound}, {id: b0}, {id: b1}, {id: lang}) — thuoc cuoi (higher), tep that fold khac, @ 0,5 %."""
    from v6.boundary import fuse9 as F9, fusion as F
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    ctx = F9.Ctx9(NEN.format(s=s), NEN.format(s=s), "h2", F.NAT_SETS, drop_real_src=("vss",))
    t0, t1 = (ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, 0.005) for c in (0, 1))
    return {i: ctx.PB[i][:, 0] for i in ctx.ids}, {i: ctx.t(t0, i) for i in ctx.ids}, {i: ctx.t(t1, i) for i in ctx.ids}, ctx.lang


def su_kien(c0, g0, ts, r, z0, b0, b1) -> list:
    """[(d, z, m_x, m_g, e)] moi dinh d (rieng) co z > Z0; d = argmax c0 trong t +-2 khung (nhu cuc_bo.dung); e = argmax g0 trong d +-0,5 s."""
    T, out, seen = len(c0), [], set()
    for t in sorted(set(ts)):
        lo, hi = max(t - 2, 0), min(t + 3, T)
        if lo >= hi:
            continue
        d = lo + int(np.argmax(c0[lo:hi]))
        if d in seen:
            continue
        seen.add(d); z = CB.zloc(r, d * DT - 0.5, d * DT + 0.5)
        if z <= z0:
            continue
        w0, w1 = max(d - W0, 0), d + W0 + 1; e = w0 + int(np.argmax(g0[w0:w1]))
        out.append((d, z, float(lg_(c0[d]) - lg_(b1)), float(lg_(g0[e]) - lg_(b0)), e))
    return out


def nap():
    S, U = CB.nap_luoi(), CB.ung(); Z = CB.z0_fold(S, U, Q0); return S, U, Z, C.items_nat()


def ghep_edits(m: dict) -> list:
    from v6.natural import req_check as RC
    return [e for e in m.get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "ghep"]


def recs(bound: str) -> dict:
    """{id: record} thuoc cuoi, giai ma A2X + A1R (pkl hoc tren chinh bound), vi (b) khong VSS (nhu a4t.recs)."""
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
    for e in ghep_edits(m):
        (bat if any(RC.seg_match(e, x, "ghep") for x in gr) else sot).extend((e["start"], e["end"]))
    return sot, bat


def dinh_gia(a) -> None:
    from v6.natural import req_check as RC
    S, U, Z, it = nap()
    print("# A4N định giá (CPU, chỉ đọc cache cây DU): sự kiện lưới MULCQG_DU trước bo_ghep; sót / bắt theo MULCQG_DU thước cuối A2X + A1R; vi (b) không VSS, tập lưới\n")
    print(f"Z0 theo fold: { {f: round(v, 3) for f, v in Z.items()} }\n")
    NH = ("a_mep_ghep_sot", "b_moi_xoa", "c_mep_ghep_bat", "d_tep_that", "e_con_lai")
    P = {}
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); g = pickle.load(open(os.path.join(C.OOF_DIR, f"fbgme3_{s}.pkl"), "rb"))
        PG, B0, B1, LG = nguong(s); RB = recs(MQG.format(s=s)); t = collections.Counter(); lech = 0.0; bs = collections.defaultdict(list)
        for i, r in S.items():
            if i not in o or i not in U or i not in RB or RC.constraint_reasons(RB[i]) is not None or LG.get(i) != "vi":
                continue
            m = it[i]["meta"]; c0 = np.asarray(o[i], np.float32)[:, 1]; g0 = np.asarray(g[i], np.float32)[:, 0]
            n_ = min(len(g0), len(PG[i])); lech = max(lech, float(np.abs(g0[:n_] - PG[i][:n_]).max())); bs["b0"].append(B0[i]); bs["b1"].append(B1[i])
            sot, bat = mep_ghep(m, RB[i]); xj = [RC.joint_of(e) for e in m.get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
            for d, z, mx, mg, e in su_kien(c0, g0, U[i], r, Z[CB.FOLD[i]], B0[i], B1[i]):
                td = (d + 0.5) * DT; bo = bool(PG[i][max(d - W0, 0):d + W0 + 1].max() >= B0[i])
                f = {"a_mep_ghep_sot": gan(td, sot), "b_moi_xoa": gan(td, xj), "c_mep_ghep_bat": gan(td, bat), "d_tep_that": bool(it[i]["real"])}
                f["e_con_lai"] = not any(f.values())
                for k, v in f.items():
                    if v:
                        t[(k, "n")] += 1; t[(k, "g")] += mg > mx; t[(k, "n_qua_bo")] += not bo; t[(k, "g_qua_bo")] += (mg > mx) and not bo
                t[("tong", "n")] += 1; t[("tong", "g")] += mg > mx; t[("tong", "bo_ghep")] += bo; t[("ab", "n")] += f["a_mep_ghep_sot"] and f["b_moi_xoa"]
        P[s] = t
        print(f"{s}: lệch tối đa |fbgme3 cột 0 − cột ghép bound DU| = {lech:.2e}; b0 vi (min..max) {min(bs['b0']):.4f}..{max(bs['b0']):.4f}; "
              f"b1 vi {min(bs['b1']):.4f}..{max(bs['b1']):.4f}; sự kiện {t[('tong', 'n')]} (bị bo_ghep chặn {t[('tong', 'bo_ghep')]}), "
              f"m_g > m_x {t[('tong', 'g')]}; (a)∩(b) {t[('ab', 'n')]}", flush=True)
    print("\n| nhóm (không loại trừ) | " + " | ".join(f"{s}: m_g > m_x / n" for s in S3) + " | TB tỉ lệ m_g > m_x | TB tỉ lệ m_x ≥ m_g | chỉ sự kiện qua bo_ghep: TB m_g > m_x |")
    print("|---|" + "---|" * (len(S3) + 3))
    fr = lambda k, s, sfx="": P[s][(k, "g" + sfx)] / max(P[s][(k, "n" + sfx)], 1)  # noqa: E731
    for k in NH + ("tong",):
        print(f"| {k} | " + " | ".join(f"{P[s][(k, 'g')]} / {P[s][(k, 'n')]}" for s in S3) + f" | {np.mean([fr(k, s) for s in S3]):.3f} | "
              f"{1 - np.mean([fr(k, s) for s in S3]):.3f} | {np.mean([fr(k, s, '_qua_bo') for s in S3]):.3f} |")
    ga, gb = np.mean([fr("a_mep_ghep_sot", s) for s in S3]), 1 - np.mean([fr("b_moi_xoa", s) for s in S3])
    ok = ga >= 0.70 and gb >= 0.90
    print(f"\nCổng định giá (đặt sẵn): (a) m_g > m_x TB {ga:.3f} ≥ 0,70 {'QUA' if ga >= 0.70 else 'TRƯỢT'}; (b) m_x ≥ m_g TB {gb:.3f} ≥ 0,90 {'QUA' if gb >= 0.90 else 'TRƯỢT'}")
    print(f"CONG_DINH_GIA {'QUA' if ok else 'TRUOT'}")


def dung(a) -> None:
    """LUAT CHINH (BAO_A4N.md) -> oof/h6w6b2m3mulcqn_<s>.pkl (cot xoa), oof/fbgme3n_<s>.pkl (cot ghep)."""
    S, U, Z, it = nap(); print(f"Z0 {Z}", flush=True)
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); g = pickle.load(open(os.path.join(C.OOF_DIR, f"fbgme3_{s}.pkl"), "rb"))
        out, gout = dict(o), dict(g); PG, B0, B1, LG = nguong(s); n = collections.Counter()
        for i, r in S.items():
            if i not in o or i not in U or LG.get(i) != "vi":
                continue
            sc = np.asarray(o[i], np.float32).copy(); c0 = sc[:, 1].copy(); c = c0.copy()
            gs = np.asarray(g[i], np.float32).copy(); g0 = gs[:, 0].copy(); gc = g0.copy(); assert len(g0) == len(c0), i
            for d, z, mx, mg, e in su_kien(c0, g0, U[i], r, Z[CB.FOLD[i]], B0[i], B1[i]):
                add = LAM * max(0.0, z - Z[CB.FOLD[i]]); n["su_kien"] += 1
                if mg > mx:
                    n["cong_ghep"] += CB.cong(g0, gc, e, add, lg_)
                elif PG[i][max(d - W0, 0):d + W0 + 1].max() >= B0[i]:
                    n["bo_ghep"] += 1
                else:
                    n["cong_xoa"] += CB.cong(c0, c, d, add, lg_)
            sc[:, 1] = c; out[i] = sc.astype(np.float16); gs[:, 0] = gc; gout[i] = gs.astype(np.float16)
        print(f"{s}: {dict(n)} -> {C.save_oof(f'h6w6b2m3mulcqn_{s}', out)} , {C.save_oof(f'fbgme3n_{s}', gout)}", flush=True)


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    gmh.bnd = lambda s: MQN.format(s=s); gmh.CD = os.path.join(GM, "mulcqn")
    print("A1R ->", GH.hoc(MQN.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def giai_phau(a) -> None:
    """A2X + A1R, vi (b) khong VSS, ca tap; sot / bat tinh theo dong ghep cua CHINH ban do."""
    from v6.natural import req_check as RC
    print("| nền | bản | mối xoá bắt / tổng | xoá sai | … mép ghép sót | … mép ghép bắt | … chỗ khác | … tệp thật | mốc ghép trúng / tổng | ghép sót | ghép fp |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for s in S3:
        for nm, b in (("DU", NEN), ("MULCQG_DU", MQG), ("MULCQN_DU", MQN)):
            R = recs(b.format(s=s)); t = collections.Counter(); it = C.items_nat()
            for i, r in R.items():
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
            print(f"| {s} | {nm} | {t['hr_xoa']:.0f} / {t['nr_xoa']:.0f} | {t['sai']} | {t['msot']} | {t['mbat']} | {t['khac']} | {t['that']} | "
                  f"{t['hr_ghep']:.0f} / {t['nr_ghep']:.0f} | {t['sot']} | {t['fp_ghep']:.0f} |", flush=True)


def bao(a) -> None:
    """Bang thuoc cuoi A2X + A1R (TB 3 nen) DU / MULCQG_DU / MULCQN_DU + cong G1-G4 dat truoc (BAO_A4N.md)."""
    R = {"DU": [json.load(open(os.path.join(GM, f"cuoi_A1R_{s}.json"))) for s in S3],
         "MULCQG_DU": [json.load(open(os.path.join(GM, "mulcqg", f"cuoi_A1R_{s}.json"))) for s in S3],
         "MULCQN_DU": [json.load(open(os.path.join(GM, "mulcqn", f"cuoi_A1R_{s}.json"))) for s in S3]}
    m = lambda nm, lg, k: float(np.mean([r[lg][k] for r in R[nm]]))  # noqa: E731
    sm = lambda nm, lg, k: int(sum(r[lg][k] for r in R[nm]))  # noqa: E731
    L = ["| lg | chỉ số | DU | MULCQG_DU | MULCQN_DU | Δ vs DU | Δ vs MULCQG | theo nền (MULCQN) |", "|---|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for k in ("7a", "7b", "10g", "10x", "11g", "4"):
            L.append(f"| {lg} | {k} | {m('DU', lg, k):.4f} | {m('MULCQG_DU', lg, k):.4f} | {m('MULCQN_DU', lg, k):.4f} | {m('MULCQN_DU', lg, k) - m('DU', lg, k):+.4f} | "
                     f"{m('MULCQN_DU', lg, k) - m('MULCQG_DU', lg, k):+.4f} | {' / '.join(f'{r[lg][k]:.3f}' for r in R['MULCQN_DU'])} |")
        for k in ("vg", "v03"):
            L.append(f"| {lg} | {k} (tổng 3 nền) | {sm('DU', lg, k)} | {sm('MULCQG_DU', lg, k)} | {sm('MULCQN_DU', lg, k)} | {sm('MULCQN_DU', lg, k) - sm('DU', lg, k):+d} | "
                     f"{sm('MULCQN_DU', lg, k) - sm('MULCQG_DU', lg, k):+d} | {' / '.join(str(r[lg][k]) for r in R['MULCQN_DU'])} |")
    vu = lambda nm, lg: sm(nm, lg, "vg") + sm(nm, lg, "v03")  # noqa: E731
    en_k = ("7a", "7b", "10g", "10x", "11g")
    G = {"G1": (vu("MULCQN_DU", "vi") <= vu("DU", "vi") + 1, f"tệp thật vi (vg + v03, tổng 3 nền) {vu('DU', 'vi')} → {vu('MULCQN_DU', 'vi')} (≤ {vu('DU', 'vi') + 1})"),
         "G2": (m("MULCQN_DU", "vi", "7b") >= m("MULCQG_DU", "vi", "7b") + 0.010,
                f"7b vi {m('MULCQG_DU', 'vi', '7b'):.4f} → {m('MULCQN_DU', 'vi', '7b'):.4f} ({m('MULCQN_DU', 'vi', '7b') - m('MULCQG_DU', 'vi', '7b'):+.4f}; cần ≥ +0,010)"),
         "G3": (m("MULCQN_DU", "vi", "7a") >= m("DU", "vi", "7a") and m("MULCQN_DU", "vi", "10g") >= m("DU", "vi", "10g") + 0.005,
                f"7a vi {m('DU', 'vi', '7a'):.4f} → {m('MULCQN_DU', 'vi', '7a'):.4f} (cần ≥ DU); 10g vi {m('DU', 'vi', '10g'):.4f} → {m('MULCQN_DU', 'vi', '10g'):.4f} (cần ≥ DU + 0,005)"),
         "G4": (all(m("MULCQN_DU", "en", k) >= m("DU", "en", k) - 0.005 for k in en_k), "; ".join(f"en {k} {m('MULCQN_DU', 'en', k) - m('DU', 'en', k):+.4f}" for k in en_k))}
    L += ["", "**Cổng nhận (đặt trước, BAO_A4N.md), thước cuối A2X + A1R, TB 3 nền:**", ""] + [f"- {k}: {v} — {'QUA' if o else 'TRƯỢT'}" for k, (o, v) in G.items()]
    q = {k: o for k, (o, _) in G.items()}
    kl = ("QUA cả 4 cổng" if all(q.values()) else "«lãi ở ghép, ngang ở xoá» (qua G1, G3, G4; trượt G2 nhưng 7b vi ≥ MULCQG_DU), không tự nhận"
          if q["G1"] and q["G3"] and q["G4"] and m("MULCQN_DU", "vi", "7b") >= m("MULCQG_DU", "vi", "7b") else "TRƯỢT")
    print("\n".join(L + ["", f"⇒ **MULCQN_DU: {kl}**"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dinh_gia", "dung", "a1r", "giai_phau", "bao"]); ap.add_argument("--s", default="vft4v")
    a = ap.parse_args(); {"dinh_gia": dinh_gia, "dung": dung, "a1r": a1r, "giai_phau": giai_phau, "bao": bao}[a.cmd](a)
