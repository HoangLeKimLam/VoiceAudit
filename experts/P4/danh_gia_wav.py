# -*- coding: utf-8 -*-
"""P4 - cham arm tren DUNG tap tep goc CO WAV (goi P4 chi co wav cho 5 350 / 9 010 tep goc): nguong tu tep that co wav, cham tep co wav,
ca baseline fuse1 lan arm -> so cong bang cho arm can am thanh (arm_verify giu fuse1 cho tep khong co wav).
Them `combo`: cot ghep tu arm A, cot xoa tu arm B (trung binh logit neu nhieu arm).
  python -m experts.P4.danh_gia_wav fuse1 verify verify_bal ...                         -> experts/P4/dem/LEDGER_WAV.md
  python -m experts.P4.danh_gia_wav --combo ten --ghep verify verify_s1 --xoa verify_bal  (tao oof/<ten>.pkl roi cham)
  python -m experts.P4.danh_gia_wav selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

from experts.P4 import common as C
from experts.P4.arm_stack import ens, load_arm

LEDGER_WAV = os.path.join(C.DEM, "LEDGER_WAV.md")


def combo(ghep: list, xoa: list) -> dict:
    """{id: (T, 2)}: cot 0 = trung binh logit cot 0 cua `ghep`, cot 1 = cua cot 1 cua `xoa` (ham thuan tren dict)."""
    ids = set.intersection(*(set(m) for m in ghep + xoa))
    out = {}
    for i in ids:
        g = ens([m[i].astype(np.float32) for m in ghep])[:, 0]
        x = ens([m[i].astype(np.float32) for m in xoa])[:, 1]
        n = min(len(g), len(x))
        out[i] = np.stack([g[:n], x[:n]], 1)
    return out


def cham(arm: str, items: dict, base: dict, wav: set) -> list:
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    from v6.product import ghep_thu as GT
    if arm == "fuse1":
        tag = "fuse1"
    else:
        p = os.path.join(C.OOF_DIR, f"{arm}.pkl")
        m, _ = GT.merge_frames(base, [("ghep", 0, p, 0), ("xoa", 1, p, 1)], "replace")
        tag = "gt_p4w_" + arm
        pickle.dump(m, open(C.D.tagged(C.D.OOFP, tag), "wb"))
    res = []
    try:
        for drop in ((), ("vss",)):
            ctx = F9.Ctx9(tag, tag, "h2", F.NAT_SETS, drop_real_src=drop)
            ctx.real = [i for i in ctx.real if i in wav]
            ids = [i for i in ctx.ids if i in wav and str(ctx.items[i]["meta"].get("source")) not in drop]
            recs = ctx.records(C.OP["f03"], C.OP["freg"], C.OP["fh"], C.OP["ftts"], ids=ids)
            for s in F.NAT_SETS:
                if drop and s == "v6naten":
                    continue
                rs = [r for r in recs if r["set"] == s]
                m = RC.metrics(rs)
                re_ = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
                fa = sum(any(x["level2"] == "03_ghep_giong_that" for x in r["rows"]) for r in re_)
                res += [f"{m.get('7a', float('nan')):.3f}", f"{m.get('7b', float('nan')):.3f}", f"{fa}/{len(re_)}"]
    finally:
        if arm != "fuse1":
            os.remove(C.D.tagged(C.D.OOFP, tag))
    return res


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="*")
    ap.add_argument("--combo")
    ap.add_argument("--ghep", nargs="+")
    ap.add_argument("--xoa", nargs="+")
    a = ap.parse_args()
    arms = list(a.arms)
    if a.combo:
        C.save_oof(a.combo, combo([load_arm(x) for x in a.ghep], [load_arm(x) for x in a.xoa]))
        arms.append(a.combo)
    items, base = C.items_nat(), C.fuse1()
    wav = {i for i in base if i in items and items[i]["set"] in C.NAT and items[i]["cfg"] == "goc" and items[i]["wav"]}
    if not os.path.exists(LEDGER_WAV):
        open(LEDGER_WAV, "w", encoding="utf-8").write(
            f"# P4 LEDGER_WAV - chi tep goc CO WAV ({len(wav)} tep; nguong tu tep that co wav), ngan sach 0,5 % / kenh\n\n"
            "| gio | arm | vi 7a | vi 7b | vi FA03 | en 7a | en 7b | en FA03 | bo VSS vi 7a | vi 7b | vi FA03 | ghi chu |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for arm in arms:
        note = f"combo ghep={'+'.join(a.ghep)} xoa={'+'.join(a.xoa)}" if arm == a.combo else ""
        row = [time.strftime("%d/%m %H:%M"), arm] + cham(arm, items, base, wav) + [note]
        open(LEDGER_WAV, "a", encoding="utf-8").write("| " + " | ".join(row) + " |\n")
        print("| " + " | ".join(row) + " |", flush=True)


def selftest() -> None:
    g = {"a": np.array([[0.9, 0.1]] * 4, np.float32)}
    x = {"a": np.array([[0.2, 0.8]] * 3, np.float32)}
    c = combo([g], [x])
    assert c["a"].shape == (3, 2) and abs(c["a"][0, 0] - 0.9) < 1e-4 and abs(c["a"][0, 1] - 0.8) < 1e-4
    print("danh_gia_wav selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
