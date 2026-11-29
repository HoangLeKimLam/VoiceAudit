# -*- coding: utf-8 -*-
"""27/11 (CONTEXT #433): do do chac 7a vi — ung vien + A1R vs cot ghep G6NT + A1R, hai kich ban: bo VSS (thuoc hien tai) / TINH CA VSS.
Chi CPU, doc bound co san (gt_p4_w6b2m3_<s>_ns005, gt_p4_w6b2m3_g6nt_<s>_ns005) + mo hinh A1R da hoc.
  python experts/P4/n1126/kiem/do_7a.py --B 500 --md experts/P4/dem/N1127_DO_7A.md"""
import argparse, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem"))
import on_dinh as OD  # noqa: E402
import s5b  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402
S3 = OD.S3; CD = OD.CD
BAN = {"A1R": "gt_p4_w6b2m3_{s}_ns005", "G6NT+A1R": "gt_p4_w6b2m3_g6nt_{s}_ns005"}


def rec(ban, s, vss):
    p = os.path.join(CD, f"rec7a_{ban.replace('+', '_')}_{'vss' if vss else 'b'}_{s}.pkl")
    if not os.path.exists(p):
        b = BAN[ban].format(s=s); o = OD.ghi_rec(b, OD.za1(b), drop_vss=not vss); pickle.dump(o, open(p, "wb"))
    o = pickle.load(open(p, "rb")); return [o[0.005][i] for i in o["sets"]["vi"]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=500); ap.add_argument("--md", required=True); a = ap.parse_args()
    rng = np.random.default_rng(0)
    L = ["# N1127 — Độ chắc 7a vi: ứng viên + A1R vs G6NT + A1R, bỏ / tính cả VSS", "",
         f"Thước cuối (A2X + A1R học lại trên đúng bound, phân vị higher, tách dòng xoá, 0,5 %); TB 3 nền; bootstrap tệp {a.B} lần. Hàm `req_check` của P0.", "",
         "| bản | VSS | 7a vi TB | nền thấp nhất | KTC 90 % | P(7a ≥ 0,80) | Req 11 hệ thống | Req 4 vi | 7b vi | Req 10 phần P4 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ban in BAN:
        for vss in (False, True):
            R = [rec(ban, s, vss) for s in S3]
            real = np.array([r["expected"] == "01" for r in R[0]]); ir, ie = np.where(real)[0], np.where(~real)[0]
            g = [s5b.chi(r) for r in R]; x = np.zeros(a.B)
            for b in range(a.B):
                j = np.r_[rng.choice(ir, len(ir)), rng.choice(ie, len(ie))]; x[b] = np.mean([RC.metrics([r[k] for k in j])["7a"] for r in R])
            m = lambda k: float(np.mean([q[k] for q in g]))  # noqa: E731
            L.append(f"| {ban} | {'tính cả' if vss else 'bỏ'} | {m('7a'):.4f} | {min(q['7a'] for q in g):.4f} | [{np.quantile(x, .05):.4f}; {np.quantile(x, .95):.4f}] | "
                     f"**{np.mean(x >= 0.80):.2f}** | {m('11'):.4f} | {100 * m('4'):.2f} % | {m('7b'):.4f} | {m('10P4'):.4f} |")
            print(L[-1], flush=True)
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
