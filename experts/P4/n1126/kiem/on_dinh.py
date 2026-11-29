# -*- coding: utf-8 -*-
"""26/11 (lanes/P4/moi_1116/HUONG_FABLE_2611.md, CONTEXT #421-#422): cac viec CPU cua dot «on dinh + nang req».
  bag_cot          : S2 — oof/fbgme3_bag.pkl, oof/h6w6b2m3_bag.pkl = TB xac suat 3 nen (vft4v / s1 / s2)
  a1 --bound B     : hoc lai A1 (giai_ma_hoc.hoc, IoU) tren bound B @ 0,5 % -> cache/giai_ma_hoc_<B bo gt_p4_>.pkl
  rec --bien V     : luu records thuoc cuoi (higher + tach xoa, A2X @ 0,5 %) -> cache/n1126_kiem/rec_<V>.pkl
                     V: A1R_<s> | VSS_<s> | BAG | BAGA1R | G6A1R_<s> | G6A1RT5D_<s>
  bao --md M       : S5 — bang chi tieu kem khoang bootstrap 90 %, P(dat), nen thap nhat cho moi bien the + Wilson tap sua tay
  ngan --md M      : B5 — quet ngan sach f03 cho en (ung vien va A1R): Req 4 en, 7a / 7b / 10g en"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1122", "a1"))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1126_kiem"); OOF = os.path.join(KHO, "experts", "P4", "oof"); C4 = os.path.join(KHO, "experts", "P4", "cache")
S3 = ("vft4v", "vft4vs1", "vft4vs2"); K = ("7a", "7b", "10g", "10x", "11g", "4")
CT = {"7a": (0.80, 1), "7b": (0.65, 1), "10g": (0.78, 1), "10x": (0.78, 1), "11g": (0.80, 1), "4": (0.03, -1)}


def za1(bound: str) -> str:
    return os.path.join(C4, f"giai_ma_hoc_{bound.replace('gt_p4_', '')}.pkl")


def bag_cot(a) -> None:
    for nm in ("fbgme3", "h6w6b2m3"):
        D = [pickle.load(open(os.path.join(OOF, f"{nm}_{s}.pkl"), "rb")) for s in S3]
        out = {i: np.mean([np.asarray(d[i], np.float32) for d in D], 0).astype(np.float16) for i in D[0]}
        p = os.path.join(OOF, f"{nm}_bag.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(nm, "bag", len(out), flush=True)


def a1(a) -> None:
    from experts.P4 import giai_ma_hoc as GH
    p = za1(a.bound)
    if not os.path.exists(p):
        GH.hoc(a.bound, 0.005)
    print("->", p)


def ghi_rec(bound, za1p, drop_vss=True, bo=(), f03s=(0.005,)):
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; goc = KCD.ZA1_PKL; KCD.ZA1_PKL = za1p or goc
    try:
        ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",) if drop_vss else ())
        bo = set(bo); ctx.real = [i for i in ctx.real if i not in bo]; ctx.ids = [i for i in ctx.ids if i not in bo]
        src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
        sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and (src[i] != "vss" or not drop_vss)], "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
        out = {"sets": sets}
        for f in f03s:
            ctx._r3.clear(); u = wx.giai_ma("A2X", KCD.Q2 if f == 0.005 else f / 4)
            try:
                out[f] = {r["id"]: r for r in ctx.records(f, 0.005, 0.0025, 0.0)}
            finally:
                u()
        return out
    finally:
        KCD.ZA1_PKL = goc


def rec(a) -> None:
    import gs
    os.makedirs(CD, exist_ok=True); v = a.bien; p = os.path.join(CD, f"rec_{v}.pkl")
    if v.startswith("A1R_"):
        s = v[4:]; b = f"gt_p4_w6b2m3_{s}_ns005"; o = ghi_rec(b, za1(b), f03s=(0.005, 0.0045, 0.004, 0.0035, 0.003))
    elif v.startswith("VSS_"):
        s = v[4:]; o = ghi_rec(f"gt_p4_w6b2m3_{s}_ns005", None, drop_vss=False)
    elif v == "BAG":
        o = ghi_rec("gt_p4_w6b2m3_bag_ns005", None)
    elif v == "BAGA1R":
        o = ghi_rec("gt_p4_w6b2m3_bag_ns005", za1("gt_p4_w6b2m3_bag_ns005"))
    elif v.startswith("UVN_"):
        s = v[4:]; o = ghi_rec(f"gt_p4_w6b2m3_{s}_ns005", None, f03s=(0.0045, 0.004, 0.0035, 0.003))
    elif v.startswith("G6A1RT5D_") or v.startswith("G6A1R_"):
        t5d = v.startswith("G6A1RT5D_"); s = v.split("_", 1)[1]; b = f"gt_p4_w6b2m3_g6nt_{s}_ns005"
        sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1124", "day_a1")); import gs_g6nt as GG
        o = ghi_rec(b, za1(b), bo=GG.KB["T5D"] if t5d else ())
    else:
        raise SystemExit(f"bien the la: {v}")
    pickle.dump(o, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    for lg, ids in o["sets"].items():
        c = KCD._chi([o[0.005][i] for i in ids]) if 0.005 in o else None
        if c:
            print(v, lg, {k: round(float(c[k]), 4) for k in K}, flush=True)


def _nap(v):
    """-> [ (recs dict, sets) ] cho moi nen cua bien the v"""
    if v == "UV":
        return [(lambda d: (d[0.005], d["sets"]))(pickle.load(open(os.path.join(C4, "n1122_bs", f"rec_{s}.pkl"), "rb"))) for s in S3]
    if v in ("BAG", "BAGA1R"):
        d = pickle.load(open(os.path.join(CD, f"rec_{v}.pkl"), "rb")); return [(d[0.005], d["sets"])]
    out = []
    for s in S3:
        d = pickle.load(open(os.path.join(CD, f"rec_{v}_{s}.pkl"), "rb")); out.append((d[0.005], d["sets"]))
    return out


def bao(a) -> None:
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    chi = lambda rs: KCD._chi(rs)  # noqa: E731
    ten = {"UV": "ứng viên W6B2M3 (thước hiện tại, bỏ VSS)", "A1R": "ứng viên + bộ chọn mép học lại (A1R)", "VSS": "ứng viên, TÍNH CẢ tệp thật VSS",
           "BAG": "bản gộp 3 nền (S2)", "BAGA1R": "bản gộp 3 nền + A1R", "G6A1R": "cột ghép G6NT + A1R", "G6A1RT5D": "G6NT + A1R, giả định loại 24 tệp thật T5D"}
    L = ["# N1126 — Chỉ tiêu kèm độ chắc (S5): bootstrap theo TỆP, thước cuối A2X @ 0,5 %", "",
         f"Lấy lại tệp có hoàn lại ({a.B} lần; tệp thật và tệp sửa lấy riêng; cùng chỉ mục cho mọi nền ⇒ chỉ số = TB các nền). Ngưỡng giữ nguyên. "
         "Không phủ nhiễu học lại mô hình (xem sàn nhiễu thước ±0,05–0,09 ở cột xoá en). «nền thấp nhất» = nền tệ nhất trong 3 nền.", ""]
    rng = np.random.default_rng(0); J = {}
    for v in [x for x in a.bien if x]:
        try:
            D = _nap(v)
        except FileNotFoundError as e:
            L += [f"## {ten.get(v, v)} — thiếu tệp ({e.filename})", ""]; continue
        for lg in ("vi", "en"):
            ids = D[0][1][lg]; R0 = [[d[0][i] for i in ids] for d in D]
            real = np.array([r["expected"] == "01" for r in R0[0]]); ir, ie = np.where(real)[0], np.where(~real)[0]
            g = [chi(r) for r in R0]; bs = {k: np.zeros(a.B) for k in K}
            for b in range(a.B):
                j = np.r_[rng.choice(ir, len(ir)), rng.choice(ie, len(ie))]
                m = [chi([r[x] for x in j]) for r in R0]
                for k in K:
                    bs[k][b] = np.mean([x[k] for x in m])
            L += [f"## {ten.get(v, v)} — {lg} ({len(ir)} tệp thật, {len(ie)} tệp sửa, {len(D)} nền)", "",
                  "| chỉ số | cần | TB | nền thấp nhất | KTC 90 % | P(đạt) | xếp loại |", "|---|---|---|---|---|---|---|"]
            for k, (c, sg) in CT.items():
                x = bs[k]; p = float(np.mean(sg * (x - c) >= 0)); tb = float(np.mean([q[k] for q in g])); lo = (max if sg < 0 else min)(q[k] for q in g)
                fm = (lambda z: f"{100 * z:.2f} %") if k == "4" else (lambda z: f"{z:.4f}")
                xl = "chắc đạt" if p >= 0.95 else "mỏng" if p >= 0.7 else "đồng xu" if p >= 0.3 else "chắc trượt"
                L.append(f"| {k} | {'≤' if sg < 0 else '≥'} {fm(c)} | {fm(tb)} | {fm(lo)} | [{fm(np.quantile(x, .05))}; {fm(np.quantile(x, .95))}] | {p:.2f} | {xl} |")
                J[f"{v}|{lg}|{k}"] = {"tb": tb, "thap": lo, "p": p, "q05": float(np.quantile(x, .05)), "q95": float(np.quantile(x, .95))}
            L.append("")
    from scipy.stats import binomtest
    T = json.load(open(os.path.join(C4, "n1118_vong", "tt_rows_w6b2m3.json"))); O = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]
    L += ["## Tập sửa tay (`p4_suatay_claude`, bộ thực tế nền vft4v) — khoảng Wilson 90 %", "", "| ô | bắt | tỉ lệ | KTC 90 % | so 60 % |", "|---|---|---|---|---|"]
    for j in (0, 1, 2, 4, 5, 6):
        c = T["p4_suatay_claude|FBGE_FTBE"][j]
        if c:
            ci = binomtest(c[0], c[1]).proportion_ci(0.90, "wilson")
            L.append(f"| {O[j]} | {c[0]}/{c[1]} | {c[0] / c[1]:.0%} | [{ci.low:.0%}; {ci.high:.0%}] | {'chắc đạt' if ci.low >= 0.6 else 'chắc trượt' if ci.high < 0.6 else 'chưa phân giải'} |")
    s = "\n".join(L); print(s); open(a.md, "w", encoding="utf-8").write(s + "\n")
    json.dump(J, open(os.path.join(CD, "s5.json"), "w"), indent=1)


def ngan(a) -> None:
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    L = ["# N1126 — B5: quét ngân sách kênh 03 (f03) cho en — Req 4 en đang 20/660 = 3,03 % (thừa 1 tệp)", "",
         "TB 3 nền; vi giữ 0,5 %. Ứng viên (giải mã A1 cũ) và A1R.", "", "| bản | f03 en | Req 4 en | 7a en | 7b en | 10g en | 10x en | 11g en |", "|---|---|---|---|---|---|---|---|"]
    for v, nap in (("ứng viên", lambda s: [pickle.load(open(os.path.join(C4, "n1122_bs", f"rec_{s}.pkl"), "rb")), pickle.load(open(os.path.join(CD, f"rec_UVN_{s}.pkl"), "rb"))]),
                   ("A1R", lambda s: [pickle.load(open(os.path.join(CD, f"rec_A1R_{s}.pkl"), "rb"))])):
        try:
            D = {s: nap(s) for s in S3}
        except FileNotFoundError:
            continue
        for f in (0.005, 0.0045, 0.004, 0.0035, 0.003):
            m = []
            for s in S3:
                d = next((x for x in D[s] if f in x), None)
                if d is None:
                    break
                m.append(KCD._chi([d[f][i] for i in d["sets"]["en"]]))
            if len(m) == 3:
                L.append(f"| {v} | {100 * f:.2f} % | " + " | ".join((f"{100 * np.mean([x[k] for x in m]):.2f} %" if k == "4" else f"{np.mean([x[k] for x in m]):.4f}") for k in ("4", "7a", "7b", "10g", "10x", "11g")) + " |")
    s = "\n".join(L); print(s); open(a.md, "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["bag_cot", "a1", "rec", "bao", "ngan"]); ap.add_argument("--bound"); ap.add_argument("--bien", nargs="*", default=[])
    ap.add_argument("--md"); ap.add_argument("--B", type=int, default=1000); a = ap.parse_args()
    if a.cmd == "rec":
        a.bien = a.bien[0]
    {"bag_cot": bag_cot, "a1": a1, "rec": rec, "bao": bao, "ngan": ngan}[a.cmd](a)
