# -*- coding: utf-8 -*-
"""P4 - dung chung cho cac arm thu nghiem: tep / fold / nhan moc, dinh ung vien tu fuse1, danh gia theo thuoc ghep_thu (co / bo VSS).

Moi arm xuat OOF H3 {id: (T, 2) float16} (cot 0 ghep, 1 xoa) vao experts/P4/oof/<arm>.pkl, roi `danh_gia(<arm>)` ghi mot dong vao
experts/P4/dem/LEDGER.md: vi / en 7a, 7b, vu oan dong 03 tren tep that, Req 4 - o ngan sach 0,5 % / kenh, ca khi co va khi bo VSS."""
from __future__ import annotations

import os
import pickle
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

from v6.boundary import detect as D  # noqa: E402

P4 = os.path.join(BASE, "experts", "P4")
OOF_DIR, DEM = os.path.join(P4, "oof"), os.path.join(P4, "dem")
LEDGER = os.path.join(DEM, "LEDGER.md")
OP = {"f03": 0.005, "freg": 0.005, "fh": 0.0025, "ftts": 0.0, "fspl": 0.0, "snap": False, "typed": False}
NAT = ("v6natvi", "v6naten")
DT, TOL = D.DT, 0.1          # nhan dinh ung vien: cach moc that <= 100 ms


def items_nat(keep=("edits", "level2", "lang", "source", "person", "speaker"), sets=NAT + ("v6amilong",)) -> dict:
    """Tep cua cac bo `sets` (mac dinh natvi / naten moi cfg + amilong; them "v6benign" neu can) co khung XLS-R; them wav (duong dan tuyet doi hoac None)."""
    import json
    it = {i: v for i, v in D.load_items(keep).items() if v["set"] in sets}
    for s in sets:
        mf = os.path.join(BASE, "data_labels", "v6", s[2:], "manifest.json")
        if not os.path.exists(mf):                                    # bo chua trich (vd amilong) -> bo qua, khong chet
            print(f"items_nat: thieu {mf}, bo qua bo {s}", file=sys.stderr); continue
        for e in json.load(open(mf, encoding="utf-8")):
            if e["id"] in it:
                w = os.path.normpath(os.path.join(D.V4, e["wav"]))
                it[e["id"]]["wav"] = w if os.path.exists(w) else None
    return it


def frames(i: str) -> np.ndarray:
    return np.load(os.path.join(D.FR, i + ".npy")).astype(np.float32)


def joints2(meta: dict) -> tuple[list, list]:
    """(moc ghep, moc xoa) that cua tep (giay)."""
    g, x = [], []
    for t, c in D.joints(meta):
        (g if c == 1 else x if c == 2 else []).append(t)
    return g, x


def fuse1() -> dict:
    return pickle.load(open(D.tagged(D.OOFP, "fuse1"), "rb"))


def peaks(p: np.ndarray, k: int = 8, floor: float = 0.02) -> np.ndarray:
    """Chi so khung cua <= k dinh cao nhat (cach >= 0,3 s, cao >= floor) cua mot cot diem."""
    pk, pr = find_peaks(p.astype(float), height=floor, distance=D.MAXD)
    return pk[np.argsort(-pr["peak_heights"])][:k]


def save_oof(arm: str, oof: dict) -> str:
    os.makedirs(OOF_DIR, exist_ok=True)
    p = os.path.join(OOF_DIR, f"{arm}.pkl")
    pickle.dump({i: np.asarray(v, np.float16) for i, v in oof.items()}, open(p + ".tmp", "wb"))
    os.replace(p + ".tmp", p)
    return p


def danh_gia(arm: str, note: str = "") -> dict:
    """Cam cot ghep / xoa cua experts/P4/oof/<arm>.pkl vao fuse1, cham nhu ghep_thu o ngan sach; ghi LEDGER (co / bo VSS)."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    from v6.product import ghep_thu as GT
    p = os.path.join(OOF_DIR, f"{arm}.pkl")
    base = fuse1()
    merged, miss = GT.merge_frames(base, [("ghep", 0, p, 0), ("xoa", 1, p, 1)], "replace")
    tag = f"gt_p4_{arm}"
    pickle.dump(merged, open(D.tagged(D.OOFP, tag), "wb"))
    out, rows = {}, []
    try:
        for lab, drop in (("co", ()), ("bo", ("vss",))):
            ctx = F9.Ctx9(tag, tag, "h2", F.NAT_SETS, drop_real_src=drop)
            ids = [i for i in ctx.ids if str(ctx.items[i]["meta"].get("source")) not in drop]
            recs = ctx.records(OP["f03"], OP["freg"], OP["fh"], OP["ftts"], ids=ids)
            for s, lg in (("v6natvi", "vi"), ("v6naten", "en")):
                rs = [r for r in recs if r["set"] == s]
                m = RC.metrics(rs)
                re_ = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
                fa = sum(any(x["level2"] == "03_ghep_giong_that" for x in r["rows"]) for r in re_) / max(len(re_), 1)
                out[(lg, lab)] = {"7a": m.get("7a"), "7b": m.get("7b"), "fa03": fa, "4": m.get("4")}
    finally:
        os.remove(D.tagged(D.OOFP, tag))
    f = lambda lg, lab, k: f"{out[(lg, lab)][k]:.3f}" if out[(lg, lab)][k] is not None else "-"       # noqa: E731
    os.makedirs(DEM, exist_ok=True)
    if not os.path.exists(LEDGER):
        open(LEDGER, "w", encoding="utf-8").write(
            "# P4 LEDGER - OOF natvi / naten goc, ngan sach f03 0,005 / kenh (freg 0,005, fh 0,0025). Cot ghep / xoa thay (replace) vao fuse1.\n\n"
            "| gio | arm | thieu | vi 7a | vi 7b | vi FA03 | vi Req4 | en 7a | en 7b | en FA03 | en Req4 | bo VSS: vi 7a | vi 7b | vi FA03 | vi Req4 | ghi chu |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    rows = [time.strftime("%d/%m %H:%M"), arm, str(miss or "-")] + [f(lg, "co", k) for lg in ("vi", "en") for k in ("7a", "7b", "fa03", "4")] \
        + [f("vi", "bo", k) for k in ("7a", "7b", "fa03", "4")] + [note]
    open(LEDGER, "a", encoding="utf-8").write("| " + " | ".join(rows) + " |\n")
    print("| " + " | ".join(rows) + " |", flush=True)
    return out


def selftest() -> None:
    p = np.zeros(200, np.float32)
    p[[20, 25, 100, 150]] = [0.9, 0.95, 0.5, 0.01]
    pk = peaks(p, k=5)
    assert list(pk) == [25, 100], pk                      # 20 va 25 cach nhau < 0,3 s -> giu dinh cao hon; 0,01 < floor
    g, x = joints2({"edits": [{"level2": "03_ghep_giong_that", "kind": "segment", "sub": "cat_bo", "joint": 1.5, "start": 1, "end": 2},
                              {"level2": "03_ghep_giong_that", "kind": "segment", "sub": "thay_that", "start": 3, "end": 4}]})
    assert g == [3, 4] and x == [1.5]
    print("common selftest dat")


if __name__ == "__main__":
    selftest()
