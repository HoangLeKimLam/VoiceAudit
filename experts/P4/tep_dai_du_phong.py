# -*- coding: utf-8 -*-
"""P4 - 13e: DU PHONG TEP DAI cho verify_v1. Tep > 30 s (dai hon moi tep hoc: natvi / naten dai nhat 28 s) -> ngoai phan bo cua kiem chung vien
(T4.6 amilong: xoa 25 % -> 4 %). Thay cot bang diem fuse1 (p6) QUA ANH XA PHAN VI: g(s) = Q_verify(F_fuse1(s)), F / Q tu diem max tep that
natvi / naten goc cung ngon ngu, fold KHAC (cung cach dat nguong) -> o nguong ngan sach, fuse1 da anh xa vuot nguong ~ dung noi fuse1 vuot nguong cua no.
Tep <= 30 s khong doi (so OOF tren natvi / naten giu nguyen). Hai bien the:
  hx : ghep = verify_v1, xoa = g(fuse1)          hf : ca hai cot = g(fuse1)
  python -m experts.P4.tep_dai_du_phong --bo amilong p4_tepdai_dev_en   -> experts/P4/oof/{hx,hf}_<bo>.pkl + {hx,hf}.pkl (= fcombo_v_vbal)
  roi: python -m experts.P4.do_tep_dai --bo <bo> --arms fuse1 fcombo hx hf
  python -m experts.P4.tep_dai_du_phong xuat     -> experts/P4/verify_v1/weights/xoa_dai.json (nut anh xa cot xoa tu MOI tep that, theo vi / en / all; score.py dung)
  python -m experts.P4.tep_dai_du_phong selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys

import numpy as np

from experts.P4 import common as C

DAI = 30.0
QS = np.concatenate([np.linspace(0, 0.95, 96), np.linspace(0.951, 1.0, 50)])


def anh_xa(a: np.ndarray, b: np.ndarray):
    """g: s -> Q_b(F_a(s)), don dieu, tu phan vi QS cua hai mau (ham thuan)."""
    xa, xb = np.quantile(a, QS), np.quantile(b, QS)
    xa = np.maximum.accumulate(xa + np.arange(len(xa)) * 1e-9)          # tranh nut trung -> interp xac dinh
    return lambda s: np.interp(s, xa, xb).astype(np.float32)


def nut(a: np.ndarray, b: np.ndarray) -> list:
    """nut (xa, xb) cua anh_xa(a, b) de luu json (ham thuan)."""
    xa, xb = np.quantile(a, QS), np.quantile(b, QS)
    return [np.maximum.accumulate(xa + np.arange(len(xa)) * 1e-9).round(6).tolist(), xb.round(6).tolist()]


def xuat() -> None:
    """Nut anh xa cot xoa fuse1 -> verify_v1 tu MOI tep that natvi / naten goc (mo hinh cuoi hoc tren ca 5 fold)."""
    items = C.items_nat()
    f1 = C.fuse1()
    vf = pickle.load(open(os.path.join(C.OOF_DIR, "fcombo_v_vbal.pkl"), "rb"))
    real = [i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"] and i in f1 and i in vf]
    out = {"dai_giay": DAI, "nguon": "fuse1 OOF vs experts/P4/oof/fcombo_v_vbal.pkl, diem max cot 1 tren tep that natvi / naten goc"}
    for lg in ("vi", "en", None):
        ids = [i for i in real if lg is None or items[i]["meta"]["lang"][:2] == lg]
        out[lg or "all"] = nut(np.array([f1[i][:, 1].max() for i in ids]), np.array([vf[i][:, 1].max() for i in ids])) + [len(ids)]
    p = os.path.join(C.BASE, "experts", "P4", "verify_v1", "weights", "xoa_dai.json")
    json.dump(out, open(p, "w", encoding="utf-8"))
    print("->", p, {k: v[2] for k, v in out.items() if isinstance(v, list)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bo", nargs="+", default=["amilong", "p4_tepdai_dev_en"])
    a = ap.parse_args()
    items = C.items_nat()
    real = [i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]]
    f1 = C.fuse1()
    vf = pickle.load(open(os.path.join(C.OOF_DIR, "fcombo_v_vbal.pkl"), "rb"))
    real = [i for i in real if i in f1 and i in vf]
    lang = {i: items[i]["meta"]["lang"][:2] for i in real}
    G = {}
    for lg in set(lang.values()):
        for f in range(5):
            ids = [i for i in real if lang[i] == lg and items[i]["fold"] != f]
            G[(lg, f)] = [anh_xa(np.array([f1[i][:, c].max() for i in ids]), np.array([vf[i][:, c].max() for i in ids])) for c in (0, 1)]
    for v in ("hx", "hf"):
        shutil.copy(os.path.join(C.OOF_DIR, "fcombo_v_vbal.pkl"), os.path.join(C.OOF_DIR, f"{v}.pkl"))
    for bo in a.bo:
        recs = {r["id"]: r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))}
        F1 = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb"))
        VF = pickle.load(open(os.path.join(C.OOF_DIR, f"fcombo_{bo}.pkl"), "rb"))
        out = {"hx": {}, "hf": {}}
        nd = 0
        for i, V in VF.items():
            V = V[:, :2].astype(np.float32)
            if len(V) * C.DT <= DAI or i not in F1 or i not in recs:
                out["hx"][i] = out["hf"][i] = V
                continue
            nd += 1
            m = recs[i]["meta"]
            g = G[(m["lang"][:2], C.D.person_fold(m))]
            P = F1[i][: len(V)]
            mx = np.stack([V[:, 0], g[1](P[:, 1])], 1)
            mf = np.stack([g[0](P[:, 0]), g[1](P[:, 1])], 1)
            out["hx"][i], out["hf"][i] = mx, mf
        for v in out:
            pickle.dump(out[v], open(os.path.join(C.OOF_DIR, f"{v}_{bo}.pkl"), "wb"))
        print(f"{bo}: {nd}/{len(VF)} tep > {DAI:g} s thay bang fuse1 anh xa -> oof/hx_{bo}.pkl, hf_{bo}.pkl")


def selftest() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0, 1, 5000), rng.uniform(0, 1, 5000) ** 3
    g = anh_xa(a, b)
    ta, tb = np.quantile(a, 0.995), np.quantile(b, 0.995)
    assert abs(g(np.array([ta]))[0] - tb) < 0.01, (g(np.array([ta])), tb)          # nguong ngan sach cua a -> nguong cua b
    assert np.all(np.diff(g(np.linspace(0, 1, 50))) >= 0)
    print("tep_dai_du_phong selftest dat")


if __name__ == "__main__":
    {"selftest": selftest, "xuat": xuat}.get(sys.argv[1] if sys.argv[1:] else "", main)()
