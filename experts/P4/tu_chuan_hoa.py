# -*- coding: utf-8 -*-
"""P4 E1 - TU CHUAN HOA diem kenh ghep / xoa theo nen cua CHINH tep (khong hoc them gi).

Gia thuyet: nguong o ngan sach 0,5 % bi day len boi tep that co diem NEN cao ca tep (on, vang, nguon kho), con moi noi that
la dinh noi bat so voi nen cua tep do. Diem moi = sigmoid(logit p - lam * Q_q(logit p tren tep)) -> dinh "noi" hon nen moi duoc tinh.
lam = 0: giu nguyen fuse1. Chon lam, q tren OOF (luat 2 cho phep), bao ca luoi.
  python -m experts.P4.tu_chuan_hoa make --lam 0.5 --q 0.9 [--bound fuse1]   -> experts/P4/tu_chuan_hoa/oof_tcn_l<lam>_q<q>.pkl (H3, cot 0 ghep, 1 xoa)
  python -m experts.P4.tu_chuan_hoa sweep --lam 0 0.25 0.5 0.75 1 --q 0.5 0.9  -> .tmp_v6/results/p4_tu_chuan_hoa.md (7a, 7b, vu oan kenh 03 o ngan sach)
  python -m experts.P4.tu_chuan_hoa selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

OUT = os.path.join(BASE, "experts", "P4", "tu_chuan_hoa")
RES = os.path.join(BASE, ".tmp_v6", "results")
EPS = 1e-4


def norm_col(p: np.ndarray, lam: float, q: float) -> np.ndarray:
    """p: (T,) diem 0-1 -> sigmoid(logit p - lam * phan vi q cua logit p tren tep) (ham thuan)."""
    z = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    return 1 / (1 + np.exp(-(z - lam * np.quantile(z, q))))


def transform(oof: dict, lam: float, q: float) -> dict:
    return {i: np.stack([norm_col(P[:, c].astype(np.float32), lam, q) for c in (0, 1)], 1).astype(np.float16) for i, P in oof.items()}


def tag_of(lam: float, q: float) -> str:
    return f"p4tch_l{lam:g}_q{q:g}".replace(".", "")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from v6.boundary import detect as D
    from v6.product import ghep_thu as GT
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "sweep"])
    ap.add_argument("--bound", default="fuse1")
    ap.add_argument("--lam", type=float, nargs="+", default=[0.5])
    ap.add_argument("--q", type=float, nargs="+", default=[0.9])
    a = ap.parse_args()
    base = pickle.load(open(D.tagged(D.OOFP, a.bound), "rb"))
    op = {"f03": 0.005, "freg": 0.005, "fh": 0.0025, "ftts": 0.0, "fspl": 0.0, "snap": False, "typed": False}
    os.makedirs(OUT, exist_ok=True)
    L = ["# P4 E1 tu chuan hoa diem ghep / xoa theo nen cua tep - OOF ngan sach " + str(op), "",
         "| lam | q | vi 7a | vi 7b | vi vu oan 03 | vi Req 4 | en 7a | en 7b | en vu oan 03 | en Req 4 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lam in a.lam:
        for q in a.q:
            new = transform(base, lam, q)
            p = os.path.join(OUT, f"oof_{tag_of(lam, q)}.pkl")
            pickle.dump(new, open(p, "wb"))
            if a.step == "make":
                print("->", p)
                continue
            merged, _ = GT.merge_frames(base, [("ghep", 0, p, 0), ("xoa", 1, p, 1)], "replace")
            tag = f"gt_{tag_of(lam, q)}"
            pickle.dump(merged, open(D.tagged(D.OOFP, tag), "wb"))
            ev = GT.evaluate(tag, "h2", op)
            os.remove(D.tagged(D.OOFP, tag))
            row = [f"{lam:g}", f"{q:g}"]
            for s in ("v6natvi", "v6naten"):
                m, fa = ev.get(s, {}), ev["fa_kenh"].get(s, {})
                row += [f"{m.get('7a', float('nan')):.3f}", f"{m.get('7b', float('nan')):.3f}", f"{fa.get('03_ghep_giong_that', 0):.3f}", f"{m.get('4', float('nan')):.3f}"]
            L.append("| " + " | ".join(row) + " |")
            print(L[-1], flush=True)
    if a.step == "sweep":
        p = os.path.join(RES, "p4_tu_chuan_hoa.md")
        open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
        print("->", p)


def selftest() -> None:
    p = np.array([0.1, 0.1, 0.1, 0.9], np.float32)
    assert np.allclose(norm_col(p, 0.0, 0.5), p, atol=1e-5)                          # lam = 0: giu nguyen
    hi = norm_col(np.array([0.6, 0.6, 0.6, 0.95]), 1.0, 0.5)                         # nen cao -> bi keo xuong
    lo = norm_col(np.array([0.05, 0.05, 0.05, 0.95]), 1.0, 0.5)                      # nen thap -> dinh duoc day len
    assert hi[-1] < 0.95 < lo[-1]
    t = transform({"a": np.tile(p[:, None], (1, 6)).astype(np.float16)}, 0.0, 0.9)
    assert t["a"].shape == (4, 2) and t["a"].dtype == np.float16
    print("tu_chuan_hoa selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
