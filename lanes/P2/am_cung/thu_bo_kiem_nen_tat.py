# -*- coding: utf-8 -*-
"""P2 — THU bo kiem «nen tat»: bac dong khu on doan (kenh den) neu quanh diem bao nen bi tat han (san tep < -75 dBFS va ti le khung tat
trong ± 0,5 s >= theta). Mo phong tren ket qua e2e da co cua scrapevi / scrapeen (ca tep that lan tep da sua), KHONG chay lai mo hinh.

Do: vu oan tren tep that truoc / sau; phat hien tren tep co khu on doan that truoc / sau; dong bi bac la dong dung hay dong nham.
scrape* la TAP KIEM THU: theta KHONG duoc chon o day de cong bo. Bang duoi la THAM DO; cot «nua A / nua B» chia theo nhom kenh
(fold le / chan) de thay ket qua co on dinh khi doi nhom hay khong.

  python lanes/P2/am_cung/thu_bo_kiem_nen_tat.py [--tag _p2_scrape_all_gpu]"""
from __future__ import annotations

import argparse
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import nen_tat as NT  # noqa: E402

RES = os.path.join(BASE, ".tmp_v6", "results")
SETS = ("scrapevi", "scrapeen")
FA = ("02", "03")
C04 = ("04", "tu_choi")
THETAS = (0.02, 0.05, 0.10, 0.20, 0.30, 0.50)


def nhan_tu_dong(l2s: list[str], nhan_cu: str) -> str:
    """Nhan tep sau khi bo bot dong: con dong 03 -> 03, con dong 02 -> 02, het dong -> 01. Tep von khong phai 02 / 03 giu nguyen."""
    if nhan_cu not in FA:
        return nhan_cu
    if any(x.startswith("03") for x in l2s):
        return "03"
    return "02" if l2s else "01"


def trung(a0: float, a1: float, b0: float, b1: float) -> bool:
    return min(a1, b1) - max(a0, b0) > 0


def selftest() -> None:
    assert nhan_tu_dong([], "02") == "01" and nhan_tu_dong(["02_x"], "02") == "02" and nhan_tu_dong(["02_x", "03_y"], "02") == "03" and nhan_tu_dong([], "04") == "04"
    assert trung(1, 2, 1.5, 3) and not trung(1, 2, 2, 3)
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay", choices=("chay", "selftest"))
    ap.add_argument("--tag", default="_p2_scrape_all_gpu")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    import soundfile as sf

    from v6 import common as C
    from v6.boundary import detect as D
    from v6.fusion.common_fx import apply_app_ns
    sys.stdout.reconfigure(encoding="utf-8")
    rows = {r["id"]: r for r in json.load(open(os.path.join(RES, f"e2e_v9F{a.tag}.json"), encoding="utf-8"))["rows"]}
    out_root = os.path.join(BASE, ".tmp_v6", "e2e9", f"e2e_v9F{a.tag}_s0of1")
    files = []
    for s in SETS:
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            r = rows.get(e["id"])
            if r is None or r.get("k1") in C04:
                continue
            hp = os.path.join(out_root, e["id"], "ho_so.json")
            ops = json.load(open(hp, encoding="utf-8"))["output_chinh"].get("thao_tac", []) if os.path.exists(hp) else []
            m = apply_app_ns(e["meta"])
            den_that = [(x["start"], x["end"]) for x in (m.get("edits") or []) if x.get("level2") == "02_nen_cuc_bo" and x.get("kind") == "segment"]
            f = {"id": e["id"], "exp": r["exp"], "got": r["got"], "kind": e["kind"], "nua": D.person_fold(e["meta"]) % 2, "den_that": den_that, "dong": []}
            frac = floor = None
            for t in ops:
                d = {"l2": t.get("nhan_cap2"), "den": (t.get("diem") or {}).get("chuyen_gia") == "den" and t.get("pham_vi") == "một đoạn"}
                if d["den"]:
                    if frac is None:
                        y, _ = sf.read(C.abs_wav(e["wav"]), dtype="float32")
                        frac, floor = NT.ti_le_tat(NT.nang_luong_db(y))
                    i = min(len(frac) - 1, int((t["bat_dau_s"] + t["ket_thuc_s"]) / 2 * 100))
                    d.update(tat=float(frac[i]), san=floor, dung=any(trung(t["bat_dau_s"], t["ket_thuc_s"], s0, s1) for s0, s1 in den_that))
                f["dong"].append(d)
            files.append(f)
    real = [f for f in files if f["exp"] == "01"]
    sua = [f for f in files if f["exp"] != "01"]
    co_den = [f for f in sua if f["den_that"]]
    dd = [d for f in files for d in f["dong"] if d["den"]]
    print(f"tep duoc cham: that {len(real)} · da sua {len(sua)} (co khu on doan that: {len(co_den)}) · dong khu on doan: {len(dd)} "
          f"(tren tep that {sum(d['den'] for f in real for d in f['dong'])}, trung doan khu on that {sum(d['dung'] for d in dd)})")
    print(f"dong khu on doan nam trong tep co san tat (< {NT.SAN_TAT_DB:.0f} dBFS): tren tep that {sum(d['san'] < NT.SAN_TAT_DB for f in real for d in f['dong'] if d['den'])}"
          f" · dong DUNG {sum(d['san'] < NT.SAN_TAT_DB for d in dd if d['dung'])}/{sum(d['dung'] for d in dd)}")

    def do(fs_real, fs_sua, fs_den, theta):
        def moi(f):
            giu = [d["l2"] for d in f["dong"] if not (d["den"] and d["san"] < NT.SAN_TAT_DB and d["tat"] >= theta)]
            return nhan_tu_dong(giu, f["got"])
        bac = [d for f in fs_real + fs_sua for d in f["dong"] if d["den"] and d["san"] < NT.SAN_TAT_DB and d["tat"] >= theta]
        return (sum(f["got"] in FA for f in fs_real), sum(moi(f) in FA for f in fs_real), len(fs_real),
                sum(f["got"] in FA for f in fs_sua), sum(moi(f) in FA for f in fs_sua), len(fs_sua),
                sum(f["got"] in FA for f in fs_den), sum(moi(f) in FA for f in fs_den), len(fs_den), len(bac), sum(d["dung"] for d in bac))

    for ten, sel in (("TAT CA", lambda f: True), ("nua A (fold le)", lambda f: f["nua"] == 1), ("nua B (fold chan)", lambda f: f["nua"] == 0)):
        R, S, Dn = [f for f in real if sel(f)], [f for f in sua if sel(f)], [f for f in co_den if sel(f)]
        print(f"\n== {ten} ==\n  theta | vu oan tep that truoc -> sau | tep da sua bi bat truoc -> sau | tep co khu on doan that bi bat truoc -> sau | dong bi bac (trong do dong DUNG)")
        for th in THETAS:
            a0, a1, n, s0, s1, ns, d0, d1, nd, nb, nbd = do(R, S, Dn, th)
            print(f"  {th:4.2f}  | {a0}/{n} = {a0 / n:.3f} -> {a1}/{n} = {a1 / n:.3f} | {s0}/{ns} = {s0 / ns:.3f} -> {s1}/{ns} = {s1 / ns:.3f} | "
                  f"{d0}/{nd} -> {d1}/{nd} | {nb} ({nbd})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
