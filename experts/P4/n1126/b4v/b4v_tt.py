# -*- coding: utf-8 -*-
"""B4V 26/11: BAN SAO cua experts/P4/n1116/vong_1118/w6b2m3_tt.py (chi phan chay), them --oof (OOF natvi cot xoa thay h6ftbe_vft4v).
  chay --ten w6b4vm3 --oof h6w6b4vm3_vft4v --md M --bo ... : env FT_CD=.../ft8 FT_TAG=_w6b4vm3 + FT8_* -> cache/n1118_vong/tt_rows_w6b4vm3.json"""
from __future__ import annotations

import argparse
import os
import sys

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1"):
    sys.path.insert(0, os.path.join(KHO, p))


def chay(a) -> None:
    import bao_kv as B
    import ft8_tt
    B.FT = ft8_tt
    goc = B.tt.oof
    B.tt.oof = lambda n: goc(a.oof if n == "h6ftbe_vft4v" else n)
    import v18
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_" + a.ten, cong=[]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["chay"]); ap.add_argument("--ten", required=True); ap.add_argument("--oof", required=True)
    ap.add_argument("--md", required=True); ap.add_argument("--bo", nargs="+", required=True); a = ap.parse_args(); chay(a)
