# -*- coding: utf-8 -*-
"""21/11: so 3 ban tren bo thuc te (nen vft4v, FBGE_FTBE): ung vien (tt_rows_goc18) / W6 (tt_rows_w6) / W6B2 (tt_rows_w6b2) — o vu oan + gop."""
import json, os
CD = "experts/P4/cache/n1118_vong"; O = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]
R = {k: json.load(open(os.path.join(CD, f"tt_rows_{t}.json"))) for k, t in (("ung vien", "goc18"), ("W6", "w6"), ("W6B2", "w6b2"))}
keys = [k for k in R["ung vien"] if k.endswith("|FBGE_FTBE") and all(k in r for r in R.values())]
c = lambda r, k, j: r[k][j] if r[k][j] and r[k][j][1] else None  # noqa: E731
print("\n## So 3 bản: các ô vu oan + gộp mọi bộ\n\n| ô | ứng viên | W6 | W6B2 |\n|---|---|---|---|")
for k in keys:
    for j in (3, 7):
        v = [c(R[a], k, j) for a in R]
        if all(v) and any(x[0] for x in v):
            print(f"| {k.split('|')[0]} {O[j]} | " + " | ".join(f"{x[0]}/{x[1]}" for x in v) + " |")
for j in (2, 3, 6, 7):
    s = []
    for a in R:
        x0 = n = 0
        for k in keys:
            x = c(R[a], k, j)
            if x:
                x0 += x[0]; n += x[1]
        s.append(f"{x0}/{n} = {x0 / n:.1%}" if n else "-")
    print(f"| **gộp {O[j]}** | " + " | ".join(s) + " |")
