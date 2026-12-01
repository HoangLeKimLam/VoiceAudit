# -*- coding: utf-8 -*-
"""Hàng 23 (NHAT_KY 2.69): hệ quả ở tầng K1 khi vi phạm «một lần ghi, một thiết bị, micro ≤ 2 m» trên p1_cachghi_v1.
So mỗi ca với `cachghi.goc_lien_mach` cùng nguồn (base): đổi quyết định, thêm 04, đổi tập cảnh báo. Chỉ đọc.
  python he_qua23_3011.py [uv=k1moi]     → RES/HE_QUA23_<uv>_3011.md
"""
from __future__ import annotations

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cham_chung import RES, V6  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402

DAU_CUOI = "0,3 s đầu và cuối không được soi"


def bang(uv: str = "k1moi") -> str:
    cs = {c["file"]: c for c in json.load(open(os.path.join(V6, "p1_cachghi_v1", "cases.json"), encoding="utf-8"))}
    kq = {}
    for x in open(os.path.join(RES, f"q3011_p1_cachghi_v1_{uv}.jsonl"), encoding="utf-8"):
        if x.strip():
            r = json.loads(x)
            kq[r["file"]] = r
    assert set(kq) == set(cs), f"thiếu kết quả {len(set(cs) - set(kq))} tệp"
    goc = {cs[f]["base"]: kq[f] for f in cs if cs[f]["ca"] == "cachghi.goc_lien_mach"}
    dem = collections.defaultdict(collections.Counter)
    vd = collections.defaultdict(list)
    for f, c in cs.items():
        if c["ca"] == "cachghi.goc_lien_mach":
            continue
        g, r = goc[c["base"]], kq[f]
        d = dem[c["ca"]]
        d["n"] += 1
        d["doi_qd"] += r["decision"] != g["decision"]
        d["them_04"] += r["decision"] == "04" and g["decision"] != "04"
        cb = set(r["warnings"]) - {DAU_CUOI} ^ (set(g["warnings"]) - {DAU_CUOI})
        d["doi_cb"] += bool(cb)
        if r["decision"] != g["decision"] or cb:
            vd[c["ca"]].append(f"{c['base']}: {g['decision']}→{r['decision']} {sorted(cb)} {r['reasons'][:1]}")
    goc_qd = collections.Counter(g["decision"] for g in goc.values())
    L = [f"# Hàng 23 · hệ quả tầng K1 trên `p1_cachghi_v1` · {uv} (NHAT_KY 2.69)", "", f"- Bản gốc liền mạch: {dict(goc_qd)}", "",
         "| ca | n | đổi quyết định | thêm 04 | đổi cảnh báo |", "|---|---|---|---|---|"]
    for ca, d in sorted(dem.items()):
        n = d["n"]
        f_ = lambda k: f"{d[k]}/{n} ({100 * wilson(d[k], n)[0]:.0f}–{100 * wilson(d[k], n)[1]:.0f} %)"  # noqa: E731
        L.append(f"| {ca} | {n} | {f_('doi_qd')} | {f_('them_04')} | {f_('doi_cb')} |")
    L += ["", "## Tệp đổi", ""] + [f"- {ca}: {x}" for ca, xs in sorted(vd.items()) for x in xs]
    out = os.path.join(RES, f"HE_QUA23_{uv}_3011.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return "\n".join(L)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(bang(*sys.argv[1:]))
