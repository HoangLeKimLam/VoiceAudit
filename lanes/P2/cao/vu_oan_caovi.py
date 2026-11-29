# -*- coding: utf-8 -*-
"""P2 — vu oan cua he thong tren bo p2x_caovi (ban goc 01 «co kha nang», cac nhom kenh moi), so voi phan ban goc cua scrapevi (8 nhom cu).
Cung dinh nghia voi cac bao cao truoc: VU OAN = tep that bi gan 02 / 03; 04 «vung xam» (khong ket luan) dem RIENG.
Chi doc ket qua e2e (.tmp_v6/results/e2e_v9F<tag>.json) + ho so tung tep (.tmp_v6/e2e9/...). Khoang tin cay: bootstrap theo NHOM KENH
(tep cung kenh khong doc lap). Ca hai bo cham bang cung duong GPU fp32 (lech nhe so voi ban phat hanh int8).

  python lanes/P2/cao/vu_oan_caovi.py [--tag _p2_caovi_gpu] [--tag-cu _p2_scrape_all_gpu]
  python lanes/P2/cao/vu_oan_caovi.py selftest"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from typing import Any, Callable

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(BASE, ".tmp_v6", "results")
VU_OAN = ("02", "03")


def doc(tag: str) -> list[dict]:
    with open(os.path.join(RES, f"e2e_v9F{tag}.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    return d["rows"] if isinstance(d, dict) else d


def dong_no(tag: str, rid: str) -> list[str]:
    """Nhan cap 2 cua cac dong thao tac trong ho so mot tep."""
    p = os.path.join(BASE, ".tmp_v6", "e2e9", f"e2e_v9F{tag}_s0of1", rid, "ho_so.json")
    with open(p, encoding="utf-8") as fh:
        oc = json.load(fh)["output_chinh"]
    return [str(t.get("nhan_cap2")) for t in oc.get("thao_tac", [])]


def ci_nhom(rows: list[dict], nhom: Callable[[dict], str], dem: Callable[[dict], bool], n_boot: int = 4000, seed: int = 0) -> tuple[float, float]:
    """Khoang 95 % cua ty le, lay mau lai theo nhom (ham thuan, tat dinh theo seed)."""
    by: dict[str, list[int]] = collections.defaultdict(list)
    for r in rows:
        by[nhom(r)].append(int(dem(r)))
    gs = [by[k] for k in sorted(by)]
    rng = random.Random(seed)
    xs = []
    for _ in range(n_boot):
        pick = [gs[rng.randrange(len(gs))] for _ in gs]
        xs.append(sum(sum(g) for g in pick) / max(1, sum(len(g) for g in pick)))
    xs.sort()
    return xs[int(0.025 * n_boot)], xs[int(0.975 * n_boot) - 1]


def tom_tat(rows: list[dict], nhom: Callable[[dict], str]) -> dict[str, Any]:
    n = len(rows)
    out: dict[str, Any] = {"n": n, "nhom": len({nhom(r) for r in rows}), "nhan": dict(collections.Counter(r["got"] for r in rows))}
    for ten, dem in (("vu_oan", lambda r: r["got"] in VU_OAN), ("vung_xam_04", lambda r: r["got"] == "04"),
                     ("khong_ra_01", lambda r: r["got"] != "01")):
        k = sum(dem(r) for r in rows)
        lo, hi = ci_nhom(rows, nhom, dem)
        by = collections.Counter(nhom(r) for r in rows if dem(r))
        out[ten] = {"k": k, "ti_le": round(k / max(1, n), 4), "ci95_theo_nhom": [round(lo, 4), round(hi, 4)], "so_nhom_dinh": len(by),
                    "nhom_nhieu_nhat": by.most_common(5)}
    return out


def in_ra(ten: str, t: dict) -> None:
    print(f"{ten}: {t['n']} tep, {t['nhom']} nhom; nhan {t['nhan']}")
    for k, nhan in (("vu_oan", "vu oan (gan 02 / 03)"), ("vung_xam_04", "04 vung xam"), ("khong_ra_01", "khong ra 01")):
        x = t[k]
        print(f"  {nhan}: {x['k']}/{t['n']} = {100 * x['ti_le']:.1f} % (95 % theo nhom {100 * x['ci95_theo_nhom'][0]:.1f}–"
              f"{100 * x['ci95_theo_nhom'][1]:.1f}); dinh {x['so_nhom_dinh']}/{t['nhom']} nhom; nhieu nhat {x['nhom_nhieu_nhat'][:3]}")


def selftest() -> None:
    rows = [{"got": g, "g": k} for k, gs in {"a": ["01", "02", "02"], "b": ["01"] * 5, "c": ["04", "01"]}.items() for g in gs]
    t = tom_tat(rows, lambda r: r["g"])
    assert t["vu_oan"]["k"] == 2 and t["vung_xam_04"]["k"] == 1 and t["khong_ra_01"]["k"] == 3 and t["nhom"] == 3
    assert t["vu_oan"]["so_nhom_dinh"] == 1 and 0.0 <= t["vu_oan"]["ci95_theo_nhom"][0] <= 0.2 <= t["vu_oan"]["ci95_theo_nhom"][1]
    assert tom_tat(rows, lambda r: r["g"]) == t
    print("selftest dat")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["selftest"]:
        selftest()
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="_p2_caovi_gpu")
    ap.add_argument("--tag-cu", default="_p2_scrape_all_gpu")
    a = ap.parse_args()
    rows = doc(a.tag)
    with open(os.path.join(BASE, "data_labels", "v6", "p2x_caovi", "manifest.json"), encoding="utf-8") as fh:
        man = {e["id"]: e for e in json.load(fh)}
    out = {"moi": tom_tat(rows, lambda r: r["person"])}
    in_ra("p2x_caovi (nhom kenh moi)", out["moi"])
    kenh_no: collections.Counter = collections.Counter()
    for r in rows:
        if r["got"] in VU_OAN:
            kenh_no[" + ".join(sorted(set(dong_no(a.tag, r["id"])))) or "?"] += 1
    xam = collections.Counter()
    for r in rows:
        if r["got"] == "04":
            xam[", ".join(k for k, v in (r.get("head_prob") or {}).items() if v is not None and 0.4 <= v < 0.6) or "?"] += 1
    print("  dong gay vu oan (to hop / tep):", kenh_no.most_common())
    print("  04 vung xam do dau ca tep nao (xac suat hieu chinh 0,4-0,6):", xam.most_common())
    pool: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        p = pool[man[r["id"]]["meta"]["scrape"]["pool"]]
        p[0] += 1
        p[1] += r["got"] in VU_OAN
        p[2] += r["got"] == "04"
    print("  theo loai ban ghi [tep, vu oan, 04]:", dict(pool))
    out["moi"]["dong_gay_vu_oan"] = dict(kenh_no)
    out["moi"]["vung_xam_theo_dau"] = dict(xam)
    out["moi"]["theo_loai"] = dict(pool)
    cu = [r for r in doc(a.tag_cu) if str(r["id"]).startswith("v6scrapevi_nguyen_ban")]
    out["cu"] = tom_tat(cu, lambda r: r["person"])
    in_ra(f"scrapevi ban goc ({a.tag_cu})", out["cu"])
    gop = rows + cu
    out["gop"] = tom_tat(gop, lambda r: r["person"])
    in_ra("gop cu + moi", out["gop"])
    p = os.path.join(RES, f"p2_vu_oan_caovi{a.tag}.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("->", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
