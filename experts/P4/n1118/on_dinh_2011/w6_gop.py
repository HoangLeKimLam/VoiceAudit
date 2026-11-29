# -*- coding: utf-8 -*-
"""20/11 (Long: «diem on dinh chua ma nhan? bang chung dau?»): W6 - ung vien tren cot xoa, so cap bootstrap, GOP 3 nen.
Cung chi so lay lai cho moi nen va moi ban; Δ gop = TB Δ cua 3 nen. Proxy bat moc xoa trong +-0,5 s (nhu od.py).
(A) lay lai tep that (nhieu nguong); (B) lay lai tep that + tep co moc xoa.
  python experts/P4/n1118/on_dinh_2011/w6_gop.py > experts/P4/dem/N1120_W6_ON_DINH.md"""
import ast
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from v6.boundary import detect as D  # noqa: E402

SEEDS = ("vft4v", "vft4vs1", "vft4vs2"); Q, W, B = 0.005, 25, 3000
ARMS = {"UV": "gt_p4_ge_fbgme3f3_{s}_ns005", "W6": "gt_p4_w6be_{s}_ns005", "W8": "gt_p4_w8be_{s}_ns005"}
items = D.load_items()
lang = lambda it: str(it["meta"].get("lang") or ("en" if it["set"] == "v6naten" else "vi"))[:2]  # noqa: E731
OB = {(a, s): pickle.load(open(D.tagged(D.OOFP, p.format(s=s)), "rb")) for a, p in ARMS.items() for s in SEEDS}
ob0 = OB[("UV", "vft4v")]
IDS = [i for i, it in items.items() if it["set"] in ("v6natvi", "v6naten") and it["cfg"] == "goc" and i in ob0
       and not (it["set"] == "v6natvi" and str(it["meta"].get("source")) == "vss")]
FOLD = {i: items[i]["fold"] for i in IDS}
REAL = {lg: [i for i in IDS if items[i]["real"] and lang(items[i]) == lg] for lg in ("vi", "en")}
MOC = {}
for i in IDS:
    if items[i]["real"]:
        continue
    e = items[i]["meta"].get("edits") or []; e = ast.literal_eval(e) if isinstance(e, str) else e
    fs = [int(round(x["joint"] / 0.02)) for x in e if (str(x.get("op", "")).startswith("xoa") or x.get("sub") == "cat_bo") and x.get("joint") is not None]
    fs = [f for f in fs if 0 <= f < len(ob0[i]) + W]
    if fs:
        MOC[i] = fs
POS = {lg: [i for i in MOC if lang(items[i]) == lg] for lg in ("vi", "en")}


def dac(ob, lg):
    mx = np.array([float(ob[i][:, 1].max()) for i in REAL[lg]])
    pk = np.array([max(float(ob[i][max(0, f - W):f + W + 1, 1].max()) for f in MOC[i] if len(ob[i][max(0, f - W):f + W + 1, 1])) for i in POS[lg]])
    return mx, pk


rng = np.random.default_rng(0)
print("# N1120 — W6 có ổn định không: so cặp bootstrap GỘP 3 nền (cột xoá)\n")
print(f"Proxy bắt mốc xoá (±0,5 s quanh mốc; ngưỡng = thước 0,5 % «higher» theo fold, tính lại trên mỗi mẫu). {B} lần lấy lại: "
      "(A) chỉ tệp thật; (B) tệp thật + tệp có mốc xoá. Cùng chỉ số cho mọi bản / mọi nền ⇒ so cặp. Δ gộp = trung bình Δ của 3 nền.\n")
for lg in ("vi", "en"):
    F_r = np.array([FOLD[i] for i in REAL[lg]]); F_p = np.array([FOLD[i] for i in POS[lg]]); nr, npos = len(REAL[lg]), len(POS[lg])
    DA = {(a, s): dac(OB[(a, s)], lg) for a in ARMS for s in SEEDS}
    RR = rng.integers(0, nr, (B, nr)); RP = rng.integers(0, npos, (B, npos))

    def rate(a, s, wr, wp):
        mx, pk = DA[(a, s)]; th = np.empty(5)
        for k in range(5):
            m = F_r != k; v = mx[m] if wr is None else np.repeat(mx[m], wr[m])
            th[k] = np.quantile(v, 1 - Q, method="higher")
        hit = pk >= th[F_p]
        return hit.mean() if wp is None else (hit * wp).sum() / wp.sum()
    print(f"## {lg} — {nr} tệp thật, {npos} tệp có mốc xoá\n")
    print("| so sánh | Δ gốc (TB 3 nền) | (A) Δ TB ± sd | (A) P(Δ>0) | (A) KTC 90 % | (A) Δ>0 cả 3 nền | (B) Δ TB ± sd | (B) P(Δ>0) | (B) KTC 90 % |\n|---|---|---|---|---|---|---|---|---|")
    for a in ("W6", "W8"):
        goc = np.mean([rate(a, s, None, None) - rate("UV", s, None, None) for s in SEEDS])
        oA, oB, a3 = np.zeros(B), np.zeros(B), np.zeros(B, bool)
        for b in range(B):
            wr = np.bincount(RR[b], minlength=nr); wp = np.bincount(RP[b], minlength=npos)
            dA = [rate(a, s, wr, None) - rate("UV", s, wr, None) for s in SEEDS]
            oA[b], a3[b] = np.mean(dA), min(dA) > 0
            oB[b] = np.mean([rate(a, s, wr, wp) - rate("UV", s, wr, wp) for s in SEEDS])
        q = lambda x: f"[{np.quantile(x, .05):+.3f}; {np.quantile(x, .95):+.3f}]"  # noqa: E731
        print(f"| {a} − ứng viên | {goc:+.3f} | {oA.mean():+.3f} ± {oA.std():.3f} | {np.mean(oA > 0):.3f} | {q(oA)} | {a3.mean():.3f} | "
              f"{oB.mean():+.3f} ± {oB.std():.3f} | {np.mean(oB > 0):.3f} | {q(oB)} |", flush=True)
    print()
print("**Chưa đo được:** dao động theo seed LoRA của W6 (cả 3 nền dùng chung LoRA seed 0) — bootstrap ở đây chỉ phủ nhiễu do chọn tệp thật / tệp sửa, KHÔNG phủ nhiễu học lại.")
