# -*- coding: utf-8 -*-
"""nen_cuc_bo — CHAN DOAN (khong chon tham so): ti le bat / vu oan cua harness thuc_te tach theo fold, va gia dinh "tau khong tinh tep that VSS".
  python experts/P4/n1116/nen_cuc_bo/theo_fold.py --ban FTBE --bo p4_tepdai_dev_vi p4_tepdai_dev_en --md <md>
tau goc = bao.muc_nat (DK.nguong: phan vi 0,995 max tep that natvi / naten goc fold khac, CO VSS). tau_noVSS = cung cong thuc, bo source == 'vss'."""
from __future__ import annotations

import argparse
import collections
import os
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te")); sys.path.insert(0, KHO)
import bao as B  # noqa: E402
import tt  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4 import do_dieu_kien as DK  # noqa: E402

OPS = ("thay", "chen", "xoa", "that")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--ban", default="FTBE"); ap.add_argument("--bo", nargs="+", default=["p4_tepdai_dev_vi"])
    ap.add_argument("--md", default=""); a = ap.parse_args()
    items, S = C.items_nat(), B.nat(a.ban); th0, _ = B.muc_nat(a.ban)
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    th1 = DK.nguong(S, {i: v for i, v in real.items() if items[i]["meta"].get("source") != "vss"})
    L = [f"# Chan doan theo fold — {a.ban}", "", "| tau | " + " | ".join(f"{k[0]} f{k[1]}" for k in sorted(th0)) + " |", "|---" * (len(th0) + 1) + "|"]
    for nm, th in (("goc (co VSS)", th0), ("bo VSS", th1)):
        L.append(f"| {nm} ghep / xoa | " + " | ".join(f"{th[k][0]:.3f} / {th[k][1]:.3f}" for k in sorted(th0)) + " |")
    L += ["", "| bo | tau | nhom fold | lang | thay | chen | xoa | vu oan tep that |", "|---" * 8 + "|"]
    recs_nat = [{"id": i, "meta": it["meta"], "kind": it["kind"]} for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and i in S]
    for nm, th in (("goc", th0), ("boVSS", th1)):
        bos = [("natvi/naten goc", S, recs_nat, lambda r: items[r["id"]]["fold"])]
        for bo in a.bo:
            tb = tt.tep_bo(bo)
            bos.append((bo, B.bo_diem(a.ban, bo), [{"id": i, "meta": v[1], "kind": v[3]} for i, v in tb.items()], lambda r, tb=tb: tb[r["id"]][2]))
        for bo, sc, recs, fo in bos:
            ket = B.ket_tep(sc, th, recs, fo); A = collections.defaultdict(lambda: [0, 0])
            for k in ket:
                if k["op"] != "that" and k["bat"] is None:
                    continue
                for g in ("0" if k["cond"] == 0 else "1-4", "tat ca"):
                    z = A[(g, k["lang"], k["op"])]; z[1] += 1; z[0] += bool(k["bao"] if k["op"] == "that" else k["bat"])
            for g in ("0", "1-4", "tat ca"):
                for lg in ("vi", "en"):
                    if not any(A[(g, lg, o)][1] for o in OPS):
                        continue
                    L.append(f"| {bo} | {nm} | {g} | {lg} | " + " | ".join(f"{A[(g, lg, o)][0]}/{A[(g, lg, o)][1]}={A[(g, lg, o)][0] / max(A[(g, lg, o)][1], 1):.0%}" for o in OPS) + " |")
    s = "\n".join(L); print(s)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    main()
