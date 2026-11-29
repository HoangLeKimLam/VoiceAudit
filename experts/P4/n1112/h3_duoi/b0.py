# -*- coding: utf-8 -*-
"""H3 buoc 0 (HUONG_FABLE_1211, CONTEXT #239): TRAN neu N tep "that" vi (b) co diem ghep cao nhat la vet cat hau ky (khong phai 01).
Ban nop REF = q02_zwx (cot ghep) + q03x0 (cot xoa), 3 seed nen. Duong cham = k10 danh_gia.Danh (Ctx9 fuse1 bo VSS, thay cot 0 / 1 nhu
ghep_thu --col; KHONG co giai ma A1 / A2X nen so tuyet doi thap hon bang chinh thuc — chi doc DELTA theo N).
Bo N tep: khoi tap dat nguong VA khoi mau so vu oan (gia dinh tep do la 02 / 03 that). Chon theo diem mo hinh => VONG TRON, chi la tran;
chi phan xu cua nguoi nghe moi dung duoc. N = 0, 3, 5, 8, 10, 15 (co dinh).
  python experts/P4/n1112/h3_duoi/b0.py --md experts/P4/dem/N1112_H3_B0.md   (nang vua ~1-2 GB: chay qua run_serial)"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "experts", "P4", "n1011", "k10_nguong"))
OOF = os.path.join(BASE, "experts", "P4", "oof")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
NS = (0, 3, 5, 8, 10, 15)


def do(D, q: float, bo: set) -> dict:
    from v6.natural import req_check as RC
    recs = D.ctx.records(q, 0.005, 0.0025, 0.0, fspl=0.0, snap=False, typed=False)
    vi = [r for r in recs if r["set"] == "v6natvi" and D.src[r["id"]] != "vss" and r["id"] not in bo]
    m = RC.metrics(vi)
    that = [r for r in vi if r["expected"] == "01" and r["final"] != "04"]
    fa = sum(bool({RC.row_type(x) for x in r["rows"]} & {"ghep", "xoa"}) for r in that)
    return {"7a": float(m["7a"]), "7b": float(m["7b"]), "10": float(m["10"]), "fa": fa, "n": len(that)}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--md", default=""); ap.add_argument("--q", type=float, default=0.005)
    a = ap.parse_args()
    from danh_gia import Danh
    D = Danh()
    L = ["# N1112 H3 bước 0 — trần nếu N tệp «thật» vi (b) điểm ghép cao nhất là vết cắt hậu kỳ (Ctx9, không giải mã A1 / A2X; chỉ đọc Δ)", "",
         f"@ {a.q * 100:g} %/kênh. Bỏ N tệp khỏi tập đặt ngưỡng VÀ khỏi mẫu số vu oan. Chọn theo điểm mô hình ⇒ vòng tròn: CHỈ là trần.", "",
         "| seed | N | 7a vi (b) | Δ | 7b vi | Req 10 vi | vu oan / tệp thật | người nói của N tệp (số người khác nhau) |", "|---|---|---|---|---|---|---|---|"]
    tong = {n: [] for n in NS}
    for s in SEEDS:
        g = pickle.load(open(os.path.join(OOF, f"q02_zwx_{s}.pkl"), "rb")); x = pickle.load(open(os.path.join(OOF, f"q03x0_{s}.pkl"), "rb"))
        cand = {}
        for i in D.ctx.ids:
            if i in g and i in x:
                p, q = np.asarray(g[i], np.float32), np.asarray(x[i], np.float32); n = min(len(p), len(q))
                cand[i] = np.stack([p[:n, 0], q[:n, 1]], 1)
        rv = [i for i in D.real0 if D.ctx.lang[i] == "vi" and i in cand]
        hang = sorted(rv, key=lambda i: -float(cand[i][:, 0].max()))
        base = None
        for n in NS:
            bo = set(hang[:n])
            D.dat(cand, [i for i in D.real0 if i not in bo])
            r = do(D, a.q, bo)
            base = r["7a"] if n == 0 else base
            tong[n].append(r["7a"] - base)
            ps = {str(D.ctx.items[i]["meta"].get("person")) for i in bo}
            L.append(f"| {s} | {n} | {r['7a']:.4f} | {r['7a'] - base:+.4f} | {r['7b']:.4f} | {r['10']:.4f} | {r['fa']} / {r['n']} | {len(ps)} |")
            print(L[-1], flush=True)
        L.append(f"| {s} | top-15 | " + ", ".join(f"{i} ({D.ctx.items[i]['meta'].get('person')}, {cand[i][:, 0].max():.3f})" for i in hang[:15]) + " | | | | | |")
    L += ["", "**Δ 7a vi (b) TB 3 seed theo N:** " + " · ".join(f"N {n}: {np.mean(v):+.4f}" for n, v in tong.items()),
          "", "**Cổng bước 0 (đặt trước):** trần đáng kể khi Δ 7a vi TB ở N = 10 ≥ +0,02 ⇒ dựng bộ nghe mù 15 tệp đuôi + 15 đối chứng gửi P0. "
          + ("⇒ ĐẠT" if np.mean(tong[10]) >= 0.02 else "⇒ BẠI")]
    md = "\n".join(L); print(md)
    if a.md:
        open(os.path.join(BASE, a.md), "w", encoding="utf-8").write(md + "\n")


if __name__ == "__main__":
    main()
