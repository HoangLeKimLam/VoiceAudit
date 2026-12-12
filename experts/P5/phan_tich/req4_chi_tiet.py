# -*- coding: utf-8 -*-
"""P5 · 10/12: Req 4 chi tiet - tep that bi gan co khi BAT kenh may (ftts 0.0025) ma khong bi khi TAT (ftts 0). Chay tu goc kho:
  .venv/bin/python experts/P5/phan_tich/req4_chi_tiet.py gt_p5_<ten>_t4 [...]"""
import sys, collections
sys.path.insert(0, ".")
from v6.boundary import fuse9 as F9, fusion as F
for tag in sys.argv[1:]:
    ctx = F9.Ctx9(tag, tag, tag, F.NAT_SETS)
    on = {r["id"]: r for r in ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0025))}
    off = {r["id"]: r for r in ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))}
    print(f"== {tag}")
    for s in ("v6natvi", "v6naten"):
        ids = [i for i, r in on.items() if r["set"] == s and r["expected"] == "01" and r["final"] != "04"]
        fon = {i for i in ids if on[i]["final"] in ("02", "03")}; foff = {i for i in ids if off[i]["final"] in ("02", "03")}
        print(f"{s}: n that {len(ids)} · Req4 bat {len(fon)/len(ids):.4f} ({len(fon)}) · tat {len(foff)/len(ids):.4f} ({len(foff)}) · them {len(fon-foff)} · bot {len(foff-fon)}")
        for i in sorted(fon - foff):
            r = on[i]; m = r.get("_m") or {}
            rows = [(x["level2"][:14], x.get("kind", "")[:3], round(x.get("start") or 0, 1), round(x.get("end") or 0, 1), round(x.get("p", 0), 3), str(x.get("via"))[:10]) for x in r["rows"]]
            print(f"   + {i[-30:]} src {m.get('source')} person {str(m.get('person'))[:18]} · {rows}")
        for i in sorted(foff - fon):
            print(f"   - {i[-30:]}")
