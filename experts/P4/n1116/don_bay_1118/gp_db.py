# -*- coding: utf-8 -*-
"""don_bay_1118 CHAN DOAN: chay gp_nat.thu (giai_phau_1118, chi import, ghi vao cache n1118_don_bay) cho cac bound, roi bang nhom
thao tac xoa / dong xoa / thao tac ghep theo bound + ma tran chuyen nhom xoa (bound dau -> moi bound khac), vft4v.
  python experts/P4/n1116/don_bay_1118/gp_db.py --md experts/P4/dem/N1118_DB_GP.md B0 B1 ..."""
import argparse
import collections
import functools
import os
import pickle
import sys

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "giai_phau_1118")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import gp_nat  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--md", required=True); ap.add_argument("bound", nargs="+"); a = ap.parse_args()
    from v6.boundary import detect as D
    D.load_items = functools.lru_cache(maxsize=None)(D.load_items)
    gp_nat.CD = db.CD
    R = {}
    for b in a.bound:
        p = os.path.join(db.CD, f"nat_{b}.pkl")
        R[b] = pickle.load(open(p if os.path.exists(p) else gp_nat.thu(b), "rb"))
    L = [f"# N1118 don_bay_1118 — CHẨN ĐOÁN giải phẫu (gp_nat.thu của giai_phau_1118), seed vft4v", "", "Bound: " + " · ".join(a.bound), ""]
    for lg in ("vi", "en"):
        for key, nm in (("xoa", "thao tác xoá (nhóm)"), ("dong", "dòng xoá (tp / fp)"), ("ghep", "thao tác ghép (nhóm 10g)")):
            C = {b: collections.Counter(o["cat"] for o in R[b][key] if o["lg"] == lg) for b in a.bound}
            ks = sorted(set().union(*C.values()))
            L += [f"**{lg} — {nm}**", "", "| bound | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks)]
            L += [f"| {b} | " + " | ".join(str(C[b][k]) for k in ks) + " |" for b in a.bound] + [""]
        b0 = a.bound[0]
        k0 = {(o["id"], round(o["joint"], 2)): o["cat"] for o in R[b0]["xoa"] if o["lg"] == lg}
        for b in a.bound[1:]:
            T = collections.Counter((k0.get((o["id"], round(o["joint"], 2))), o["cat"]) for o in R[b]["xoa"] if o["lg"] == lg)
            L += [f"{lg} chuyển nhóm xoá {b0} → {b} (chỉ ô khác nhau): " + ", ".join(f"{x}→{y} {n}" for (x, y), n in sorted(T.items(), key=lambda z: -z[1]) if x != y), ""]
            g0 = {(o["id"], round(o["s"], 2)): o["cat"] for o in R[b0]["ghep"] if o["lg"] == lg}
            T = collections.Counter((g0.get((o["id"], round(o["s"], 2))), o["cat"]) for o in R[b]["ghep"] if o["lg"] == lg)
            L += [f"{lg} chuyển nhóm ghép {b0} → {b} (chỉ ô khác nhau): " + ", ".join(f"{x}→{y} {n}" for (x, y), n in sorted(T.items(), key=lambda z: -z[1]) if x != y), ""]
    open(os.path.join(KHO, a.md), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
