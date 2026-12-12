# -*- coding: utf-8 -*-
"""TEP1 phu luc: phan vi tung phep do cho tep ghim nguong (o ghim >= 4) + 'muc bat thuong' m* = max phan vi qua phep do, so voi phan bo m* cua nen ngau nhien.
KHONG dat truoc (chi mo ta) — khong dung de xep lop."""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bao_tep1 as B  # noqa: E402  (chay lai bang, in ra; nhe)
MS = [m for m in B.MA if m != "f2"]
def mstar(lg, d):
    return max(B.pv(lg, m, d[m]) for m in MS if m in d and d[m] == d[m])
NM = {lg: np.array([mstar(lg, d) for l, _, _, d in B.D["nen"] if l == lg]) for lg in ("vi", "en")}
out = ["\n## Phụ lục (KHÔNG đặt trước, chỉ mô tả): phân vị từng phép đo tại đỉnh của tệp ghim ≥ 4 ô\n",
       "m* = phân vị cao nhất qua 12 phép đo (bỏ f2, g); cột cuối = m* đứng ở phân vị nào trong phân bố m* của vị trí ngẫu nhiên (≥ 99 mới là bất thường thật). c2 = tỉ lệ khung hữu thanh 0,1 s trước / sau.\n",
       "| nhóm | tệp | ô ghim | t | " + " | ".join(MS) + " | c2 | m* | m* so nền |", "|---|---|---|---|" + "---|" * len(MS) + "---|---|---|"]
seen = set()
for (nen, c, lg, i), v in sorted(B.TAB.items(), key=lambda z: -z[1]["ghim"]):
    if nen != "du" or v["ghim"] < 4:
        continue
    ts = sorted({round(B.N["info"][(nen, s, c, i)]["t"], 2) for s in B.T.S3})
    for t, d in B.ev_tep(i):
        if not any(abs(t - u) <= .21 for u in ts) or (i, t) in seen and False:
            continue
        ms = mstar(lg, d)
        out.append(f"| {'xoá' if c else 'ghép'} {lg} | `{i}` | {v['ghim']} | {t:.2f} | " + " | ".join(f"{B.pv(lg, m, d[m]):.0f}" if m in d and d[m] == d[m] else "–" for m in MS)
                   + f" | {d['c2'][0]:.1f}/{d['c2'][1]:.1f} | {ms:.1f} | {100 * np.mean(NM[lg] <= ms):.0f} |")
grp = {lg: [mstar(lg, d) for (i, t), d in B.D["dinh"].items() if B.N["lang"][i] == lg] for lg in ("vi", "en")}
out.append("\nm* trung vị: " + "; ".join(f"{lg} đỉnh nhóm {np.median(grp[lg]):.1f} (n {len(grp[lg])}) vs ngẫu nhiên {np.median(NM[lg]):.1f}" for lg in ("vi", "en")))
open(os.path.join(B.T.CD, "phu_luc.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
