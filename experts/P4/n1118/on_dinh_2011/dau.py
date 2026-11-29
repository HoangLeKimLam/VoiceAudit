# -*- coding: utf-8 -*-
"""20/11: tep THAT luon dung dau (quyet dinh nguong 0,5 %) qua 6 he (UNG_VIEN, W6) x 3 nen — danh sach de NGHE / kiem tay. Chi doc OOF da ghep.
  python experts/P4/n1118/on_dinh_2011/dau.py > experts/P4/dem/N1120_TEP_THAT_DAU.md"""
import os, pickle, sys
import numpy as np
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from v6.boundary import detect as D
items = D.load_items(); SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
PAT = {"UV": "gt_p4_ge_fbgme3f3_{s}_ns005", "W6": "gt_p4_w6be_{s}_ns005"}
OB = {(a, s): pickle.load(open(D.tagged(D.OOFP, p.format(s=s)), "rb")) for a, p in PAT.items() for s in SEEDS}
ob0 = OB[("UV", "vft4v")]
lang = lambda it: str(it["meta"].get("lang") or ("en" if it["set"] == "v6naten" else "vi"))[:2]
REAL = {lg: [i for i, it in items.items() if it["set"] in ("v6natvi", "v6naten") and it["cfg"] == "goc" and i in ob0 and it["real"] and lang(it) == lg
             and not (it["set"] == "v6natvi" and str(it["meta"].get("source")) == "vss")] for lg in ("vi", "en")}
print("# N1120 — tệp THẬT luôn đứng đầu (quyết định ngưỡng 0,5 %): danh sách kiểm tay\n")
print("Hạng = hạng max-theo-tệp trong tệp thật cùng ngôn ngữ (1 = cao nhất), tính trên 6 hệ (UNG_VIEN, W6) × 3 nền. Ngưỡng mỗi fold là tệp hạng 3 của 4 fold còn lại ⇒ tệp hạng ≤ ~5 quyết định điểm.\n")
for c, ten in ((1, "xoá"), (0, "ghép")):
    for lg in ("vi", "en"):
        ids = REAL[lg]; K = list(OB)
        rk = {}
        for k in K:
            v = np.array([OB[k][i][:, c].max() for i in ids], np.float64); o = np.argsort(-v)
            r = np.empty(len(ids), int); r[o] = np.arange(1, len(ids) + 1); rk[k] = dict(zip(ids, r))
        tb = {i: np.mean([rk[k][i] for k in K]) for i in ids}
        top = sorted(ids, key=lambda i: tb[i])[:15]
        v0 = np.array([OB[("UV", "vft4v")][i][:, c].max() for i in ids], np.float64)
        print(f"## Cột {c} ({ten}) — {lg} ({len(ids)} tệp thật)\n")
        print(f"Bão hoà (UNG_VIEN vft4v): số tệp thật có max == 1.0 chính xác: {int((v0 >= 1.0).sum())}; 1 − max của hạng 1..5: " + ", ".join(f"{1 - x:.2e}" for x in np.sort(v0)[::-1][:5]) + "\n")
        print("| # | id | nguồn | người | dài (s) | fold | hạng TB (min–max) | số hệ trong top-5 | giây của đỉnh (UV vft4v / W6 vft4v) | cột kia tại đỉnh |\n|---|---|---|---|---|---|---|---|---|---|")
        for n, i in enumerate(top, 1):
            it = items[i]; rr = [rk[k][i] for k in K]; x = OB[("UV", "vft4v")][i]; t = int(x[:, c].argmax()); t6 = int(OB[("W6", "vft4v")][i][:, c].argmax())
            print(f"| {n} | `{i}` | {it['meta'].get('source')} | {it['meta'].get('person') or it['meta'].get('speaker')} | {len(x) * 0.02:.1f} | {it['fold']} | {np.mean(rr):.1f} ({min(rr)}–{max(rr)}) | {sum(r <= 5 for r in rr)}/6 | {t * 0.02:.2f} / {t6 * 0.02:.2f} | {x[max(0, t - 10):t + 11, 1 - c].max():.3f} |")
        ng = [str(items[i]["meta"].get("person") or items[i]["meta"].get("speaker")) for i in top]
        print(f"\nNgười lặp lại trong top-15: " + (", ".join(f"{p} ×{ng.count(p)}" for p in sorted(set(ng)) if ng.count(p) > 1) or "không") + "\n")
