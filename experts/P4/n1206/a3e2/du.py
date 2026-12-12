# -*- coding: utf-8 -*-
"""06/12 A3E2: luoi codec en (cache n1206_luoimuke) voi Z0 = 5,0 CO DINH moi fold. CHAY TRONG CAY VA_i8du (job chep file nay bang sed, qua mt.sh).
Chep tu a3k/du.py. Giu nguyen MULCQKE (cuc_bo.dung --mu --bo_ghep --lam 1, dinh ung vien H6, z cuc bo +-0,5 s, nguong ghep / bound nen nhu luoi_du),
CHI DOI Z0: 5,0 moi fold (thay p99 theo fold). Chi en (cache chi co tep naten goc) -> phan vi cua cot giu nguyen nen DU.
  ban chinh: oof h6w6b2m3mulcqe2_<s>,  bound gt_p4_w6b2m3mulcqe2_<s>_ns005
  ban PHU  : oof h6w6b2m3mulcqe2n_<s>, bound gt_p4_w6b2m3mulcqe2n_<s>_ns005 (cung luat tren cot 1 float64 cua D2E, nen p > 0,5 -> sigmoid(l / 3) truoc khi luu fp16;
             chi tep en; khong dung de chon)
  tho --s S | dung | dung_n | a1r --tag T --s S | tom --tag T --s S | bao"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np

KHO = os.getcwd()                                                  # job cd vao cay (mt.sh) truoc khi goi
for p in ("experts/P4/n1205/luoi_codec", "experts/P4/n1126/kiem", ""):
    sys.path.insert(0, os.path.join(KHO, p))
import cuc_bo as CB  # noqa: E402
import luoi_du as LD  # noqa: E402
from experts.P4 import common as C  # noqa: E402

S3 = CB.SEEDS
Z0 = 5.0
TAG = "mulcqe2"
B = {"nen": "gt_p4_w6b2m3_{s}_ns005", "mulcqke": "gt_p4_w6b2m3mulcqke_{s}_ns005", TAG: "gt_p4_w6b2m3mulcqe2_{s}_ns005", TAG + "n": "gt_p4_w6b2m3mulcqe2n_{s}_ns005"}
GM, TC = LD.GM, LD.TC
OUT = os.path.join(C.P4, "cache", "n1206_a3e2")
HAI = ("v6naten_nguyen_ban_0056", "v6naten_nguyen_ban_0268")


def nap() -> dict:
    return {i: [{"hop": h, "z": z} for _, _, h, z in hs] for i, hs in pickle.load(open(os.path.join(C.P4, "cache", "n1206_luoimuke", "all.pkl"), "rb")).items()}


def logit64(p):
    p = np.clip(p, 1e-15, 1 - 1e-15); return np.log(p / (1 - p))


def nen(p, k=3.0):                                                 # = d2e/h6n.nen
    q = p.copy(); h = q > 0.5; q[h] = 1 / (1 + np.exp(-logit64(q[h]) / k)); return q


def quet(i, r, U, c0, PG, TG, lg, c=None, n=None):
    """Vong lap cua cuc_bo.dung cho 1 tep, Z0 co dinh. Tra [(d, z, add, bo_ghep, cong)]; cong vao c neu c khong None."""
    T, out = len(c0), []
    for t in sorted(set(U[i])):
        lo, hi = max(t - 2, 0), min(t + 3, T)
        if lo >= hi:
            continue
        d = lo + int(np.argmax(c0[lo:hi])); z = CB.zloc(r, d * C.DT - 0.5, d * C.DT + 0.5); add = max(0.0, z - Z0)
        bo = bool(i in PG and PG[i][max(d - int(0.5 / C.DT), 0): d + int(0.5 / C.DT) + 1].max() >= TG[i])
        out.append((d, z, add, bo, bool(add > 0 and not bo and c0[d] > 0)))
        if n is not None:
            n["ung"] += 1; n["bo_ghep"] += bo
        if c is not None and not bo:
            n["cong"] += CB.cong(c0, c, d, add, lg)
    return out


def dung(a) -> None:
    CB.MU = True; CB.nap_luoi = nap; CB.nguong_ghep = LD.nguong_ghep; CB.Z0 = Z0; print(f"Z0 = {Z0} moi fold", flush=True)
    goc = C.save_oof; C.save_oof = lambda n, d: goc(n.replace("mulcg", TAG), d)        # z0q = 0 -> cuc_bo dat tag "mulcg"; chi doi hau to
    CB.dung(argparse.Namespace(lam=1.0, z0q=0.0, loai=False, bo_ghep=True))


def dung_n(a) -> None:
    """Ban PHU: cot 1 en = D2E float64 (cache/n1206_d2e/l_<s>.pkl), cong luoi Z0 = 5 tren float64, nen nhu D2E, luu fp16. vi giu nen DU."""
    S, U, it = nap(), CB.ung(), C.items_nat()
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); out = dict(o); n = collections.Counter()
        L = pickle.load(open(os.path.join(C.P4, "cache", "n1206_d2e", f"l_{s}.pkl"), "rb")); PG, TG = LD.nguong_ghep(s)
        for i in o:
            if it.get(i, {}).get("set") not in ("v6naten", "v6amilong"):
                continue
            if i not in L:
                n["thieu_l"] += 1; continue
            c0 = 1 / (1 + np.exp(-np.asarray(L[i], np.float64))); c = c0.copy(); assert len(c0) == len(o[i]), i
            if i in S and i in U:
                quet(i, S[i], U, c0, PG, TG, logit64, c, n)
            sc = np.asarray(o[i], np.float32).copy(); sc[:, 1] = nen(c); out[i] = sc.astype(np.float16); n["tep_en"] += 1
        print(f"h6w6b2m3{TAG}n_{s}: {dict(n)} -> {C.save_oof(f'h6w6b2m3{TAG}n_{s}', out)}", flush=True)


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    b = B[a.tag]; gmh.bnd = lambda s: b.format(s=s); gmh.CD = os.path.join(GM, a.tag)
    print("A1R ->", GH.hoc(b.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def rec(b):
    """= on_dinh.ghi_rec(b, za1(b)) (A2X + A1R, thuoc cuoi, @ 0,5 %), tra them ctx."""
    import on_dinh as OD
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; goc = KCD.ZA1_PKL; KCD.ZA1_PKL = OD.za1(b)
    try:
        ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
        en = [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]
        ctx._r3.clear(); u = wx.giai_ma("A2X", KCD.Q2)
        try:
            R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
        finally:
            u()
        return ctx, [R[i] for i in en]
    finally:
        KCD.ZA1_PKL = goc


def moi_xoa(r):
    """[(k, joint, bat)] moi xoa en cua tep (bat = co dong xoa song khop <= 0,5 s)."""
    from v6.natural import req_check as RC
    xs = [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
    return [(k, RC.joint_of(e), any(RC.seg_match(e, x, "xoa") for x in xs)) for k, e in enumerate((r.get("_m") or {}).get("edits") or [])
            if RC.is_segment(e) and RC.edit_type(e) == "xoa"]


def tom(a, cr=None) -> dict:
    """Tom tat thuoc cuoi A2X + A1R cua bound (tag, s) cho en -> OUT/tom_<tag>_<s>.json."""
    import s5b
    from v6.natural import req_check as RC
    b = B[a.tag].format(s=a.s); ctx, R = cr or rec(b); en_real = [i for i in ctx.real if ctx.lang[i] == "en"]
    th = ctx.th("b1", {i: ctx.mb[i][1] for i in ctx.real}, 0.005)
    o = {"bound": b, "chi": {k: float(v) for k, v in s5b.chi(R).items()}, "th": {f: th[("en", f)] for f in range(5)},
         "top3": {f: sorted(((i, float(ctx.mb[i][1])) for i in en_real if ctx.fold[i] == f), key=lambda x: -x[1])[:3] for f in range(5)},
         "bat": [], "tong": 0, "fp": collections.Counter(), "hai": {}}
    for r in R:
        for k, _, bat in moi_xoa(r):
            o["tong"] += 1
            if bat:
                o["bat"].append(f"{r['id']}|{k}")
        ed = [e for e in (r.get("_m") or {}).get("edits") or [] if RC.is_segment(e)]
        for x in RC.live_rows(r):
            if RC.row_type(x) != "xoa" or not RC.is_segment(x) or RC.contrib({**r, "rows": [x]})["fp_xoa"] == 0:
                continue
            t = (x["start"] + x["end"]) / 2
            o["fp"]["tep_that" if r.get("expected") == "01" else "khong_doan" if not ed else
                    "mep_ghep" if any(RC.edit_type(e) == "ghep" and min(abs(t - e["start"]), abs(t - e["end"])) <= 0.5 for e in ed) else "cho_khac"] += 1
        if r["id"] in HAI:
            o["hai"][r["id"]] = {"fold": ctx.fold[r["id"]], "final": r.get("final"), "mb1": float(ctx.mb[r["id"]][1]), "nguong": th[("en", ctx.fold[r["id"]])],
                                 "dong": [(RC.row_type(x), round(float(x["start"]), 2), round(float(x["end"]), 2)) for x in RC.live_rows(r) if RC.is_segment(x)]}
    os.makedirs(OUT, exist_ok=True); p = os.path.join(OUT, f"tom_{a.tag}_{a.s}.json"); json.dump(o, open(p, "w"), ensure_ascii=False); print("tom ->", p, flush=True)
    return o


def tho(a) -> None:
    """Dem tho (CPU, chua phai thuoc) cho 1 nen: dinh ung vien en duoc cong voi Z0 = 5 (tep that / sua), moi xoa en co ung vien duoc cong,
    tach bat / sot o nen DU (A2X + A1R). Ghi kem tom nen DU (tom_nen_<s>.json)."""
    S, U, it = nap(), CB.ung(), C.items_nat(); s = a.s
    o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); PG, TG = LD.nguong_ghep(s)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    Q = {}; n = collections.Counter(); that = []
    for i, r in S.items():
        if i not in o or i not in U:
            continue
        c0 = np.asarray(o[i], np.float32)[:, 1].copy(); Q[i] = quet(i, r, U, c0, PG, TG, lg, n=n)
        k = "that" if it[i]["real"] else "sua"
        n[f"{k}_dinh"] += len(Q[i]); n[f"{k}_dinh_add"] += sum(q[2] > 0 for q in Q[i]); n[f"{k}_dinh_cong"] += sum(q[4] for q in Q[i])
        if it[i]["real"] and any(q[4] for q in Q[i]):
            that.append((i, CB.FOLD[i], round(max(q[1] for q in Q[i] if q[4]), 1), sum(q[4] for q in Q[i])))
    a.tag = "nen"; ctx, R = rec(B["nen"].format(s=s)); T = tom(a, (ctx, R)); m = collections.Counter()
    for r in R:
        if r.get("expected") == "01":
            continue
        for _, j, bat in moi_xoa(r):
            q = [x for x in Q.get(r["id"], []) if abs(x[0] * C.DT - j) <= 0.5]; k = "bat" if bat else "sot"
            m[f"{k}_tong"] += 1; m[f"{k}_co_add"] += any(x[2] > 0 for x in q); m[f"{k}_co_cong"] += any(x[4] for x in q)
            m[f"{k}_add_bi_bo_ghep"] += any(x[2] > 0 for x in q) and not any(x[4] for x in q)
    res = {"s": s, "dinh": dict(n), "that_duoc_cong": sorted(that, key=lambda x: -x[2]), "moi": dict(m), "tong_moi_tom": T["tong"], "bat_tom": len(T["bat"])}
    p = os.path.join(OUT, f"tho_{s}.json"); json.dump(res, open(p, "w"), ensure_ascii=False); print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)


def bao(a) -> None:
    arms = {"nền DU": ("nen", ""), "MULCQKE": ("mulcqke", "mulcqke"), "MULCQE2": (TAG, TAG), "MULCQE2N (phụ)": (TAG + "n", TAG + "n")}
    J = {}
    for nm, (k, sub) in arms.items():
        try:
            J[nm] = {"A2X": [json.load(open(os.path.join(TC, f"cuoi_{B[k].format(s=s)}.json"))) for s in S3],
                     "A2X + A1R": [json.load(open(os.path.join(GM, sub, f"cuoi_A1R_{s}.json"))) for s in S3]}
        except FileNotFoundError as e:
            print(f"(thieu {nm}: {e.filename})", file=sys.stderr)
    NM = list(J); L = ["## Kết quả (tự sinh, `a3e2/du.py bao`)", ""]
    m = lambda nm, nh, l, k: float(np.mean([r[l][k] for r in J[nm][nh]]))  # noqa: E731
    vu = lambda nm, nh, l: sum(r[l]["vg"] + r[l]["v03"] for r in J[nm][nh])  # noqa: E731
    for nh in ("A2X", "A2X + A1R"):
        L += [f"Thước cuối, giải mã {nh}, TB 3 nền (Δ = MULCQE2 − nền DU):", "", "| lg | chỉ số | " + " | ".join(NM) + " | Δ | Δ theo nền | MULCQE2 theo nền |",
              "|---|---|" + "---|" * len(NM) + "---|---|---|"]
        for l2 in ("vi", "en"):
            for k in ("7a", "7b", "10g", "10x", "11g", "4"):
                x = np.array([r[l2][k] for r in J["nền DU"][nh]]); y = np.array([r[l2][k] for r in J["MULCQE2"][nh]])
                L.append(f"| {l2} | {k} | " + " | ".join(f"{m(nm, nh, l2, k):.4f}" for nm in NM) + f" | {y.mean() - x.mean():+.4f} | {' / '.join(f'{d:+.3f}' for d in y - x)} | {' / '.join(f'{v:.4f}' for v in y)} |")
            L.append(f"| {l2} | vg + v03 (tổng 3 nền) | " + " | ".join(str(vu(nm, nh, l2)) for nm in NM) + " | | | "
                     + " / ".join(str(r[l2]["vg"] + r[l2]["v03"]) for r in J["MULCQE2"][nh]) + " |")
        L.append("")
    nh, K = "A2X + A1R", "MULCQE2"
    g1 = vu(K, nh, "en") <= vu("nền DU", nh, "en") + 1
    g2 = m(K, nh, "en", "10x") >= m("nền DU", nh, "en", "10x") + 0.02 and m(K, nh, "en", "7b") >= m("nền DU", nh, "en", "7b") - 0.005
    g3 = m(K, nh, "en", "7a") >= 0.8664 and m(K, nh, "en", "10g") >= 0.8282
    gv = all(m(K, "A2X", "vi", k) == m("nền DU", "A2X", "vi", k) for k in ("7a", "7b", "10g", "10x", "11g")) and vu(K, "A2X", "vi") == vu("nền DU", "A2X", "vi")
    L += ["**Cổng nhận (đặt trước, BAO_A3E2.md; A2X + A1R, TB 3 nền):**", "",
          f"- G1 tệp thật en bị báo (vg + v03, tổng 3 nền) {vu(K, nh, 'en')} ≤ nền {vu('nền DU', nh, 'en')} + 1: {'ĐẠT' if g1 else 'TRƯỢT'}",
          f"- G2 10x en {m(K, nh, 'en', '10x'):.4f} ≥ {m('nền DU', nh, 'en', '10x') + 0.02:.4f} VÀ 7b en {m(K, nh, 'en', '7b'):.4f} ≥ {m('nền DU', nh, 'en', '7b') - 0.005:.4f}: {'ĐẠT' if g2 else 'TRƯỢT'}",
          f"- G3 7a en {m(K, nh, 'en', '7a'):.4f} ≥ 0,8664 VÀ 10g en {m(K, nh, 'en', '10g'):.4f} ≥ 0,8282: {'ĐẠT' if g3 else 'TRƯỢT'}",
          f"- vi không đổi (chỉ số vi + vg/v03 vi giải mã A2X trùng nền DU; A1R học lại chung nên vi A2X + A1R có thể lắc, xem bảng): {'ĐẠT' if gv else 'TRƯỢT'}",
          "", f"⇒ **MULCQE2 en: {'QUA' if g1 and g2 and g3 and gv else 'TRƯỢT'}**", ""]
    T = {}
    for k in ("nen", TAG, TAG + "n"):
        for s in S3:
            p = os.path.join(OUT, f"tom_{k}_{s}.json")
            if os.path.exists(p):
                T[(k, s)] = json.load(open(p))
    L += ["Req 10 (`s5b.chi`, A2X + A1R, en = naten):", "", "| chỉ tiêu | bản | TB 3 nền | theo nền |", "|---|---|---|---|"]
    for key, ten in (("10P4", "Req 10 phần P4 en"), ("10", "Req 10 hệ thống en")):
        for k in ("nen", TAG, TAG + "n"):
            v = [T[(k, s)]["chi"][key] for s in S3 if (k, s) in T]
            if len(v) == 3:
                L.append(f"| {ten} | {k} | {np.mean(v):.4f}{' (≥ 0,78)' if key == '10P4' and np.mean(v) >= 0.78 else ''} | {' / '.join(f'{x:.4f}' for x in v)} |")
    L += ["", "### Giải phẫu en (A2X + A1R)", ""]
    for k in (TAG, TAG + "n"):
        for s in S3:
            if ("nen", s) not in T or (k, s) not in T:
                continue
            a0, a1 = T[("nen", s)], T[(k, s)]; b0, b1 = set(a0["bat"]), set(a1["bat"])
            L += [f"**{k} / {s}**", "",
                  "- ngưỡng xoá en theo fold (nền → bản): " + "; ".join(f"{f}: {a0['th'][str(f)]:.5f} → {a1['th'][str(f)]:.5f}" for f in range(5)),
                  f"- mối xoá en bắt: {len(b0)} → {len(b1)} / {a1['tong']} (thêm {len(b1 - b0)}, mất {len(b0 - b1)})",
                  f"- dòng xoá sai en (mép đoạn ghép / chỗ khác / tệp thật): nền {a0['fp'].get('mep_ghep', 0)} / {a0['fp'].get('cho_khac', 0)} / {a0['fp'].get('tep_that', 0)}"
                  f" → bản {a1['fp'].get('mep_ghep', 0)} / {a1['fp'].get('cho_khac', 0)} / {a1['fp'].get('tep_that', 0)}"
                  f" (tệp sửa không có thao tác đoạn: {a0['fp'].get('khong_doan', 0)} → {a1['fp'].get('khong_doan', 0)})"]
            for f in range(5):
                L.append(f"- top 3 tệp thật fold {f}: nền " + ", ".join(f"{i[-4:]} {v:.5f}" for i, v in a0["top3"][str(f)]) + " → bản " + ", ".join(f"{i[-4:]} {v:.5f}" for i, v in a1["top3"][str(f)]))
            for i, h in a1["hai"].items():
                h0 = a0["hai"].get(i, {})
                L.append(f"- {i} (fold {h['fold']}): nền final {h0.get('final')} mb1 {h0.get('mb1', float('nan')):.5f} dòng {h0.get('dong')} → bản final {h['final']} mb1 {h['mb1']:.5f} (ngưỡng {h['nguong']:.5f}) dòng {h['dong']}")
            L.append("")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["tho", "dung", "dung_n", "a1r", "tom", "bao"])
    ap.add_argument("--s", default="vft4v"); ap.add_argument("--tag", default=TAG)
    a = ap.parse_args(); {"tho": tho, "dung": dung, "dung_n": dung_n, "a1r": a1r, "tom": tom, "bao": bao}[a.cmd](a)
