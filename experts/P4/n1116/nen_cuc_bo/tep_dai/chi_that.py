# -*- coding: utf-8 -*-
"""nen_cuc_bo/tep_dai: chay mot script P4 co san (khong sua) nhung manifest p4_dd_tepdai_vi chi con tep THAT (kind nguyen_ban, khong lockbox).
  python experts/P4/n1116/nen_cuc_bo/tep_dai/chi_that.py <script.py> <tham so ...>
Cach lam: boc json.load — danh sach ban ghi co id 'p4ddv_' bi loc; moi json khac di qua nguyen ven."""
import json
import runpy
import sys

_goc = json.load


def _loc(f, *a, **k):
    r = _goc(f, *a, **k)
    if isinstance(r, list) and r and isinstance(r[0], dict) and str(r[0].get("id", "")).startswith("p4ddv_"):
        r = [x for x in r if x.get("kind") == "nguyen_ban" and not x.get("meta", {}).get("lockbox")]
    return r


json.load = _loc
if __name__ == "__main__":
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
