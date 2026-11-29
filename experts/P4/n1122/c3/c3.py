# -*- coding: utf-8 -*-
"""C3 (TRANG_THAI_2211 §6): phan ra Req 4 (vu oan tep that natvi (b) / naten, HE THONG) theo kenh / level2 cua dong.
Thuoc cuoi (higher + tach xoa, A2X @ 0,5 %), y het tc.py. Chi doc bound da co.
  python experts/P4/n1122/c3/c3.py --bound gt_p4_w6b2m3_{s}_ns005 -> cache/n1122/c3_<s>.json"""
import argparse, collections, json, os, sys
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1122")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bound", required=True); ap.add_argument("--s", default="vft4v"); a = ap.parse_args()
    from v6.boundary import fuse9 as F9, fusion as F
    from v6.natural import req_check as RC
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    b = a.bound.format(s=a.s)
    ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
    u = wx.giai_ma("A2X", KCD.Q2)
    try:
        R = ctx.records(0.005, 0.005, 0.0025, 0.0)
    finally:
        u()
    out = {}
    for lg, st in (("vi", "v6natvi"), ("en", "v6naten")):
        that = [r for r in R if r["set"] == st and r["expected"] == "01" and r["final"] != "04" and str(ctx.items[r["id"]]["meta"].get("source")) != "vss"]
        fa = [r for r in that if r["final"] != "01"]
        per = {r["id"]: sorted({(x["level2"], RC.row_type(x)) for x in r["rows"]}) for r in fa}
        c = collections.Counter(t for v in per.values() for t in {l for l, _ in v})
        chi = collections.Counter("+".join(sorted({l for l, _ in v})) for v in per.values())
        out[lg] = {"nt": len(that), "fa": len(fa), "theo_level2": dict(c), "to_hop": dict(chi),
                   "tep": {i: [list(x) for x in v] for i, v in per.items()},
                   "meta": {i: {k: str(ctx.items[i]["meta"].get(k)) for k in ("source", "speaker", "kind")} | {"fold": int(ctx.fold[i]), "cfg": str(ctx.items[i].get("cfg"))} for i in per}}
        print(lg, len(that), len(fa), dict(c), dict(chi), flush=True)
    json.dump(out, open(os.path.join(CD, f"c3_{a.s}.json"), "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
