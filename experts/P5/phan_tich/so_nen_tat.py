# -*- coding: utf-8 -*-
"""P5 · so % dung theo kieu cua ban MOI (kenh may BAT, ngan sach 0,25 %) voi NEN KENH MAY TAT (ftts = 0, he thong dang chay)
— ghep_thu so voi nen BAT kenh cu (vu oan 4 %), nen o 'tut' co the chi la tep nen 'dung nho bao nham may' (01/12).
  .venv/bin/python experts/P5/phan_tich/so_nen_tat.py gt_p5_<tag>"""
import collections, json, sys
sys.path.insert(0, ".")
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC
tag = sys.argv[1]
params = json.load(open(".tmp_v6/results/thresholds_v9F.json"))["params"]
bound, heads = params.get("bound", "fuse1"), params.get("heads", "h2")
B = F9.Ctx9(bound, bound, heads, F.NAT_SETS).records(0.005, 0.005, 0.0025, 0.0)
N = F9.Ctx9(tag, tag, tag, F.NAT_SETS).records(0.005, 0.005, 0.0025, 0.0025)
def kieu(rs):
    k = collections.defaultdict(lambda: [0, 0])
    for r in rs:
        if r["final"] != "04": k[(r["set"], r["kind"])][0] += r["correct"]; k[(r["set"], r["kind"])][1] += 1
    return k
kb, kn = kieu(B), kieu(N)
print(f"# {tag}: % dung theo kieu, NEN kenh may TAT vs MOI (bat)\n\n| bo | kieu | n | tat | MOI | |\n|---|---|---|---|---|---|")
for key in sorted(kn):
    b, n = kb.get(key, (0, 1)), kn[key]; pb, pn = b[0] / max(b[1], 1), n[0] / max(n[1], 1)
    if abs(pn - pb) >= 0.02: print(f"| {key[0]} | {key[1]} | {n[1]} | {pb:.2f} | {pn:.2f} | {'!' if pn < pb - 0.05 else ''} |")
for s in ("v6natvi", "v6naten"):
    mb = RC.metrics([r for r in B if r["set"] == s]); mn = RC.metrics([r for r in N if r["set"] == s])
    print(f"\n{s}: Req4 tat {mb['4']:.3f} -> bat {mn['4']:.3f} · Req1 {mb['1']:.3f} -> {mn['1']:.3f} · Req6 {mb.get('6', float('nan')):.3f} -> {mn.get('6', float('nan')):.3f} · 7a {mb['7a']:.3f} -> {mn['7a']:.3f}")
