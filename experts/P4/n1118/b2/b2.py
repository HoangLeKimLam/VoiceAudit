# -*- coding: utf-8 -*-
"""B2 (lanes/P4/moi_1116/BAO_B2.md): mau am kho cho W6.
  rl    : N1 — moi tep THAT natvi (khong VSS) / naten cfg goc, KHONG phai host cua tap chi cham: 1 ban «rut_lang» lanh tinh
          (dung cong thuc e2_sua_thuoc.rut: rut 40-60 % mot khoang lang >= 0,25 s, cat S3; khoang lang tim bang nang luong) -> cache/n1120_b2/rl/*.wav + rl.json
  bang  : tam_b2.pkl = tam_hn.pkl + nhom "d" (y 0) o CUOI: N1 (tam tai diem noi) + N2 (<= 3 dinh cao nhat / tep cua diem DAY W6 tren p4_hoc_am_mien, cach >= 0,3 s)
  python experts/P4/n1118/b2/b2.py rl|bang"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pickle
import random
import sys

import numpy as np
import soundfile as sf

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te"))
from experts.P4 import common as C  # noqa: E402
from experts.P4 import e2_sua_thuoc as E2  # noqa: E402

CD = os.path.join(KHO, "experts", "P4", "cache", "n1120_b2"); RL = os.path.join(CD, "rl")
TAM_HN = os.path.join(KHO, "experts", "P4", "cache", "n1116_ssl_lon", "tam_hn.pkl")
DAY_N2 = os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "ft", "day_ft_w6_p4_hoc_am_mien.pkl")
CHI_CHAM = ("p4_catlang_*", "p4_xoakhop_mophong", "p4_suatay_*", "p4_that_ngoai_*", "p4_tepdai_dev_*", "p4_dieukien*", "p4_vangtruoc", "amilong")
SR = 16000


def host_cam() -> set:
    """moi id tep nguon / host xuat hien trong tap CHI CHAM (src, meta.host_file, meta.src)."""
    out = set()
    for pat in CHI_CHAM:
        for d in glob.glob(os.path.join(KHO, "data_labels", "v6", pat)):
            p = os.path.join(d, "manifest.json")
            if not os.path.exists(p):
                continue
            for r in json.load(open(p, encoding="utf-8")):
                m = r.get("meta") or {}
                out |= {str(x) for x in (r.get("src"), m.get("host_file"), m.get("src"), m.get("goc")) if x}
    return out


def khoang_lang(x: np.ndarray) -> list:
    """[(a, b)] giay: chuoi khung 10 ms < nguong_lang, dai >= 0,25 s, nam GIUA loi (khong cham 0,3 s dau / cuoi tep)."""
    e = E2.db10(x); thr = E2.nguong_lang(e); out = []; j = 0; n = len(e)
    while j < n:
        if e[j] < thr:
            k = j
            while k < n and e[k] < thr:
                k += 1
            a, b = j / 100, k / 100
            if b - a >= 0.25 and a >= 0.3 and b <= n / 100 - 0.3:
                out.append((a, b, (a + b) / 2))
            j = k
        else:
            j += 1
    return out


def rl(a) -> None:
    """natvi / naten: <= 3 ban / tep (moi ban mot khoang lang khac); p4_hoc_am_mien (hoc lam am): 1 ban / tep, fold = bam nguoi."""
    import tt
    os.makedirs(RL, exist_ok=True)
    items = C.items_nat(); cam = host_cam()
    nguon = [(i, it["wav"], int(it["fold"]), it["set"] == "v6natvi", 3) for i, it in items.items()
             if it["set"] in C.NAT and it.get("cfg") == "goc" and it.get("real") and it.get("wav")
             and not (it["set"] == "v6natvi" and str(it["meta"].get("source")) == "vss") and not it["meta"].get("giu_kin") and i not in cam]
    nguon += [(i, v[0], fold_nguoi(str(v[1].get("person"))), False, 1) for i, v in tt.tep_bo("p4_hoc_am_mien").items()]
    out, bo = [], 0
    for i, wav, fold, vi, k in sorted(nguon):
        x = sf.read(wav, dtype="float32")[0]; x = x.mean(1) if x.ndim > 1 else x
        L = khoang_lang(x); rng = random.Random(int(hashlib.md5(i.encode()).hexdigest()[:8], 16))
        if not L:
            bo += 1; continue
        for v, j in enumerate(rng.sample(range(len(L)), min(k, len(L)))):
            o = E2.rut(x, {0: L[j]}, rng)
            if o is None:
                continue
            y, t = o; p = os.path.join(RL, f"{i}_rl{v}.wav"); sf.write(p + ".tmp.wav", y, SR); os.replace(p + ".tmp.wav", p)
            out.append({"id": f"{i}_rl{v}", "src": i, "wav": p, "tc": float(t), "fold": fold, "vi": vi})
    json.dump(out, open(os.path.join(CD, "rl.json"), "w"), ensure_ascii=False)
    print(f"rl: {len(nguon)} tep nguon (natvi/naten sau khi loai {len(cam)} host chi cham + p4_hoc_am_mien), sinh {len(out)} ban, bo {bo} tep (khong co khoang lang >= 0,25 s)")


def fold_nguoi(p: str) -> int:
    return int(hashlib.md5(p.encode()).hexdigest()[:8], 16) % 5


def bang(a) -> None:
    import tt
    T = pickle.load(open(TAM_HN, "rb")); n0 = len(T["id"])
    R = json.load(open(os.path.join(CD, "rl.json")))
    rows = [(r["id"], r["tc"], r["fold"], r["vi"], "rut_lang", r["wav"]) for r in R]
    D = pickle.load(open(DAY_N2, "rb")); tb = tt.tep_bo("p4_hoc_am_mien"); n2 = 0
    for i, s in D.items():
        s = np.asarray(s, np.float32); o = []
        for t in np.argsort(-s):
            if all(abs(int(t) - q) >= 15 for q in o):
                o.append(int(t))
            if len(o) == 3:
                break
        wav, meta = tb[i][0], tb[i][1]
        for t in o:
            rows.append((i, (t + 0.5) * C.DT, fold_nguoi(str(meta.get("person"))), False, "hoc_am_mien", wav)); n2 += 1
    m = len(rows); new = {"id": np.array([r[0] for r in rows]), "tc": np.array([r[1] for r in rows]), "nhom": np.array(["d"] * m),
                         "y": np.zeros(m, T["y"].dtype), "x1": np.full(m, np.nan), "fold": np.array([r[2] for r in rows], T["fold"].dtype),
                         "vi": np.array([r[3] for r in rows]), "real": np.ones(m, bool), "vss": np.zeros(m, bool), "kind": np.array([r[4] for r in rows]),
                         "fade": np.full(m, np.nan), "h6": np.full(m, np.nan), "h6m": np.full(m, np.nan)}
    T2 = {k: (np.concatenate([T[k], new[k]]) if k != "wav" else {**T["wav"], **{r[0]: r[5] for r in rows}}) for k in T}
    assert (T2["id"][:n0] == T["id"]).all() and set(T2) == set(T)
    pickle.dump(T2, open(os.path.join(CD, "tam_b2.pkl.tmp"), "wb")); os.replace(os.path.join(CD, "tam_b2.pkl.tmp"), os.path.join(CD, "tam_b2.pkl"))
    print(f"tam_b2: {n0} + d {m} (N1 rut_lang {len(R)}, N2 hoc_am_mien {n2} tu {len(D)} tep) = {len(T2['id'])}; wav {len(T2['wav'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["rl", "bang"]); a = ap.parse_args()
    {"rl": rl, "bang": bang}[a.cmd](a)
