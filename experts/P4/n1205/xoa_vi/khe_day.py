# -*- coding: utf-8 -*-
"""05/12 (thay job GPU 9d7_0*, da huy: diem day W6B2 da co tu 22/11): DINH GIA THO «chi tin diem day LoRA xoa W6B2 (TB logit 3 seed, OOF dung fold)
o khoang giua tu CTC». Tep vi goc khong VSS co CTC. Nguong = phan vi (1 - ngan sach) «higher» cua max-theo-tep tren tep THAT (gop fold, tho).
Bat = max L trong +-0,3 s quanh moi xoa (va trong mat na) >= nguong. «Khong ung vien» = cot xoa ung vien h6w6b2m3 max +-0,5 s < 0,02.
CHI LA TI LE BAT THO (khong phai 7b; memory: ti le bat tho khong du bao 7b) — dung de so mat na voi nhau.
  python experts/P4/n1205/xoa_vi/khe_day.py  -> experts/P4/n1205/xoa_vi/DINH_GIA_KHE_DAY.md"""
import os, pickle, sys
import numpy as np
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1204", "khe_asr")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1122", "day_tb"))
from experts.P4 import common as C  # noqa: E402
import khe as K, dm  # noqa: E402

items = C.items_nat(); O = pickle.load(open(os.path.join(C.OOF_DIR, "h6w6b2m3_vft4v.pkl"), "rb"))
ctc = pickle.load(open(os.path.join(K.CD, "ctc_vi.pkl"), "rb")); D = [dm.nap_day(t) for t in ("_w6b2", "_w6b2_s1", "_w6b2_s2")]
ids = sorted(i for i, it in items.items() if it["set"] == "v6natvi" and it["cfg"] == "goc" and str(it["meta"].get("source")) != "vss" and i in O and i in ctc)
MASK = {"mọi khung (= DM3)": None, "trong khoảng giữa từ k ≥ 2 (±1 khung)": (2, 1), "trong khoảng giữa từ k ≥ 3 (±1 khung)": (3, 1),
        "tâm khoảng giữa từ k ≥ 3 (±2 khung)": (3, "tam")}
R = {m: {"mx": [], "moi": []} for m in MASK}
for i in ids:
    it = items[i]; xo = C.joints2(it["meta"])[1]
    if not it["real"] and not xo:
        continue
    v = [np.asarray(d[i], np.float32) for d in D]; n = min(len(x) for x in v); L = np.mean([x[:n] for x in v], 0)
    c = ctc[i]; c1 = np.asarray(O[i], np.float32)[:, 1]
    for m, cfg in MASK.items():
        if cfg is None:
            ok = np.ones(n, bool)
        else:
            ok = np.zeros(n, bool)
            for a, b in K.khe(c["am"].astype(int), c["blank"], c["ws"], cfg[0]):
                lo, hi = ((a + b) // 2 - 2, (a + b) // 2 + 2) if cfg[1] == "tam" else (a - cfg[1], b + cfg[1])
                ok[max(lo, 0):max(min(hi + 1, n), 0)] = True
        Lm = np.where(ok, L, -np.inf)
        if it["real"]:
            R[m]["mx"].append(Lm.max())
        for j in xo:
            f = int(j / 0.02); w = c1[max(0, f - 25):f + 26]; kh = (w.max() if len(w) else 0) < 0.02
            R[m]["moi"].append((Lm[max(0, f - 15):f + 16].max() if f - 15 < n else -np.inf, kh))
L_ = ["# Định giá thô: điểm dày LoRA xoá W6B2 chỉ tin ở khoảng giữa từ — 05/12", "", __doc__.split("\n", 1)[1].strip().replace("\n", "  \n"), "",
      f"Tệp thật {len(R['mọi khung (= DM3)']['mx'])}, mối xoá {len(R['mọi khung (= DM3)']['moi'])}.", "",
      "| mặt nạ | ngân sách | ngưỡng logit | bắt: mọi mối | bắt: mối không ứng viên | bắt: mối có ứng viên |", "|---|---|---|---|---|---|"]
for m in MASK:
    mx = np.asarray(R[m]["mx"]); s = np.array([x[0] for x in R[m]["moi"]]); kh = np.array([x[1] for x in R[m]["moi"]])
    for b in (0.005, 0.01, 0.02):
        th = np.quantile(mx, 1 - b, method="higher"); h = s >= th
        L_.append(f"| {m} | {b:.1%} | {th:.2f} | {h.mean():.3f} ({h.sum()}/{len(h)}) | {h[kh].mean():.3f} ({h[kh].sum()}/{kh.sum()}) | {h[~kh].mean():.3f} ({h[~kh].sum()}/{(~kh).sum()}) |")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "DINH_GIA_KHE_DAY.md"), "w", encoding="utf-8").write("\n".join(L_) + "\n"); print("\n".join(L_))
