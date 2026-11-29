# -*- coding: utf-8 -*-
"""26/11 kiem do lac quan: ung vien W6B2M3 tren thuoc cuoi NHUNG KHONG bo tep that VSS khi dat nguong (kich ban P0 phan VSS la sach).
  vi_a = toan bo natvi (ca VSS), nguong tu moi tep that; vi_b_tauA = chi tep khong VSS nhung nguong co VSS. Chi doc bound co san."""
import json, os, sys
import numpy as np
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from v6.boundary import fuse9 as F9
from v6.boundary import fusion as F
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
from experts.P4.n1111.q02_req10_en import wx
F9.PHAN_VI, F.TACH_XOA = "higher", True
out = {}
for s in ("vft4v", "vft4vs1", "vft4vs2"):
    b = f"gt_p4_w6b2m3_{s}_ns005"
    ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS)
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    vi = [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi"]
    u = wx.giai_ma("A2X", KCD.Q2)
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        u()
    o = {}
    for nm, ids in (("vi_a", vi), ("vi_b_tauA", [i for i in vi if src[i] != "vss"]), ("vi_vss", [i for i in vi if src[i] == "vss"])):
        c = KCD._chi([R[i] for i in ids]); c.pop("per", None); o[nm] = {k: float(v) for k, v in c.items()}
    out[s] = o; print(s, json.dumps({k: {m: round(v[m], 4) for m in ("7a", "7b", "10g", "10x", "11g", "4", "nt")} for k, v in o.items()}), flush=True)
os.makedirs(os.path.join(KHO, "experts/P4/cache/n1126_kiem"), exist_ok=True)
json.dump(out, open(os.path.join(KHO, "experts/P4/cache/n1126_kiem/vss_co.json"), "w"), indent=1)
