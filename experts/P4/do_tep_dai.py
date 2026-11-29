# -*- coding: utf-8 -*-
"""P4 - T4.6 TEP DAI: % thao tac 03 loi that (ghep / xoa) bat dung va vu oan dong 03 tren tep dai, nen fuse1 vs arm.
Nguong = ngansach3 dat tren tep that natvi / naten fold khac (KHONG co lencal: tep lencal_v9F.json khong co trong goi P4 -> vu oan tep dai se cao,
day la dung bai toan «diem o cho sua phai vuot diem lon nhat ca tep that dai»). Bo tap khoa (meta.lockbox).
  python -m experts.P4.do_tep_dai --bo amilong --arms fuse1 fcombo        (diem: experts/P4/oof/<arm>_<bo>.pkl; fuse1: fuse1_<bo>.pkl)
      -> experts/P4/dem/TEP_DAI_<bo>.md
  python -m experts.P4.do_tep_dai selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

from experts.P4 import common as C
from experts.P4.do_theo_nguon import wilson

NAT = {"fuse1": None, "fcombo": "fcombo_v_vbal", "acombo": "acombo_v_vbal"}


def dem_tep(recs: list, scores: dict, th: dict) -> dict:
    """{nhom: [k, n]}: 'ghep' / 'xoa' = thao tac bat dung; 'vu_oan' = tep that (khong co thao tac 03) co dong 03 (ham thuan tren dau vao)."""
    from v6.natural import req_check as RC
    out = defaultdict(lambda: [0, 0])
    for r in recs:
        i = r["id"]
        if i not in scores:
            continue
        P = scores[i]
        rows = C.D.decode_file(P, th[(r["meta"]["lang"], C.D.person_fold(r["meta"]))], len(P) * C.DT)
        rows = [{**x, "kind": "segment"} for x in rows]
        e03 = [e for e in r["meta"].get("edits", []) if str(e.get("level2", "")).startswith("03")]
        if not e03:
            out["vu_oan"][1] += 1
            out["vu_oan"][0] += bool(rows)
        for e in e03:
            t = RC.edit_type(e)
            out[t][1] += 1
            out[t][0] += RC.edit_detected(e, rows)
    return out


def main() -> None:
    from experts.P4 import do_dieu_kien as DK
    ap = argparse.ArgumentParser()
    ap.add_argument("--bo", default="amilong")
    ap.add_argument("--arms", nargs="+", default=["fuse1", "fcombo"])
    ap.add_argument("--khong-vss", dest="khong_vss", action="store_true", help="nguong tu tep that KHONG VSS (nhu dong (b) cua bao_3_dong)")
    a = ap.parse_args()
    items = C.items_nat()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]
            and not (a.khong_vss and str(it["meta"].get("source")) == "vss")}
    recs = [r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", a.bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("lockbox")]
    L = [f"# T4.6 tep dai — bo {a.bo} ({len(recs)} tep ngoai tap khoa), ngansach3, KHONG lencal" + (", nguong tu tep that KHONG VSS" if a.khong_vss else ""), "",
         "| arm | nhom | k / n | % | CI 95 % |", "|---|---|---|---|---|"]
    for arm in a.arms:
        nat = {i: v[:, :2] for i, v in C.fuse1().items()} if arm == "fuse1" else pickle.load(open(os.path.join(C.OOF_DIR, f"{NAT.get(arm, arm)}.pkl"), "rb"))
        th = DK.nguong(nat, real)
        sc = pickle.load(open(os.path.join(C.OOF_DIR, f"{arm}_{a.bo}.pkl"), "rb"))
        for k, (kk, n) in sorted(dem_tep(recs, sc, th).items()):
            lo, hi = wilson(kk, n)
            L.append(f"| {arm} | {k} | {kk} / {n} | {kk / max(n, 1):.0%} | [{lo:.0%}, {hi:.0%}] |")
    L += ["", "Chi tieu T4.6: >= 60 % bat dung. Vu oan = tep that dai co dong 03 (khong lencal — san pham dung lencal de ha vu oan tep dai)."]
    p = os.path.join(C.DEM, f"TEP_DAI_{a.bo}{'_khongvss' if a.khong_vss else ''}.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def selftest() -> None:
    import numpy as np
    P = np.zeros((500, 2), np.float32); P[200, 0] = 0.99; P[350, 0] = 0.99
    recs = [{"id": "a", "meta": {"lang": "en", "person": "x", "edits": [{"level2": "03_ghep_giong_that", "kind": "segment", "sub": "thay_that", "start": 4.0, "end": 7.0}]}},
            {"id": "b", "meta": {"lang": "en", "person": "x", "edits": []}}]
    th = {("en", f): (0.5, 0.5) for f in range(5)}
    out = dem_tep(recs, {"a": P, "b": np.zeros((500, 2), np.float32)}, th)
    assert out["ghep"] == [1, 1] and out["vu_oan"] == [0, 1], dict(out)
    print("do_tep_dai selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
