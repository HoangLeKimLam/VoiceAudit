# -*- coding: utf-8 -*-
"""P5 · 07/12: NOI DIEM QUA KHUNG IM LANG truoc khi lam muot (cho kenh "may mot doan").
Ly do: dau khung hoc voi trong so 0 tren khung IM LANG nam trong doan may (train_tcn.nhan: w[silent & y > 0] = 0) va im lang trong tieng that
la am ban -> diem tren khung im lang luon ~0, KHONG mang thong tin. Thuoc cat dong = khung LIEN TUC >= nguong -> cho ngat nghi giua doan may
cat dong lam doi (natvi Req 10: 0022, 0042 gay dung o cho ngat). Sua: diem THO tren khung im lang = noi suy tuyen tinh giua hai khung co
tieng ke ben (dau / cuoi tep: giu nguyen), roi moi trung binh truot 25 khung nhu cu.
Khung im lang = nhu e6_l4/train.py silent(): RMS 25 ms < -30 dB so voi phan vi 95 cua tep.
  .venv/bin/python experts/P5/e3_moi/im_lang.py <ten luot trong e6_l4, vd g11s4> [bo1,bo2 (mac dinh: moi bo)]   -> cap nhat cache e3_moi/im_lang.pkl
Dung: lam_muot.py _<ten> im=1 · phan_tich/mep_doan.py (cach 'noi im lang')."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); E6D = os.path.join(os.path.dirname(HERE), "e6_l4")
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

CACHE = os.path.join(HERE, "im_lang_db.pkl")       # {id: (T,) int8 muc dB so voi phan vi 95}
V4 = os.path.join(BASE, "data_labels", "realistic_v4")


def muc_db(wav: str, T: int) -> np.ndarray:
    """(T,) int8: muc RMS 25 ms cua tung khung, dB so voi phan vi 95 cua tep (cat [-127, 0])."""
    import soundfile as sf
    y, sr = sf.read(wav, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    hop, win = int(0.02 * sr), int(0.025 * sr); can = (T - 1) * hop + win
    y = np.pad(y, (0, max(0, can - len(y))))[:can]
    r = np.sqrt((y[np.arange(T)[:, None] * hop + np.arange(win)[None]] ** 2).mean(1) + 1e-12)
    return np.clip(np.round(20 * np.log10(r / (np.percentile(r, 95) + 1e-12))), -127, 0).astype(np.int8)


def im_lang(wav: str, T: int, nguong: float = -30.0) -> np.ndarray:
    return muc_db(wav, T) < nguong


def noi(p: np.ndarray, sil: np.ndarray, gmax: int = 50) -> np.ndarray:
    """p (T,) diem tho; sil (T,) bool. Chuoi im lang dai <= gmax khung co tieng o ca hai ben -> noi suy tuyen tinh (lay max voi diem cu)."""
    p = np.asarray(p, np.float32); T = min(len(p), len(sil)); out = p.copy()
    e = np.diff(np.r_[0, sil[:T].astype(np.int8), 0]); A = np.where(e == 1)[0]; B = np.where(e == -1)[0]
    for a, b in zip(A, B):
        if a == 0 or b >= T or b - a > gmax:
            continue
        out[a:b] = np.maximum(p[a:b], np.linspace(p[a - 1], p[b], b - a + 2)[1:-1])
    return out


def tai() -> dict:
    return pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}


def cua(C: dict, i: str, T: int, nguong: float = -30.0) -> np.ndarray | None:
    """mat na im lang (T,) cua tep i tu cache muc dB; None neu chua co."""
    v = C.get(i)
    if v is None:
        return None
    m = np.asarray(v) < nguong
    return m[:T] if len(m) >= T else np.r_[m, np.zeros(T - len(m), bool)]


def _mot(a):
    i, wav, T = a
    try:
        return i, muc_db(wav, T)
    except Exception:                                              # noqa: BLE001
        return i, None


def main() -> None:
    run = sys.argv[1]; bos = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None; t0 = time.time()
    O = pickle.load(open(os.path.join(E6D, f"oof_e6_{run}.pkl"), "rb")); it = json.load(open(os.path.join(E6D, f"items_e6_{run}.json")))
    C = tai(); viec = []
    ten = {"v6natvi": "natvi", "v6naten": "naten"}
    for s in sorted({v["set"] for v in it.values()} - {"v4"}):
        if bos and s not in bos:
            continue
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", ten.get(s, s), "manifest.json"), encoding="utf-8")):
            i = e["id"]
            if i in O and i not in C:
                viec.append((i, os.path.normpath(os.path.join(V4, e["wav"])), len(O[i])))
    print(f"{len(viec)} tep can tinh · cache co {len(C)}", flush=True)
    with Pool(4) as po:
        for n, (i, v) in enumerate(po.imap_unordered(_mot, viec, chunksize=32)):
            if v is not None:
                C[i] = v
            if (n + 1) % 5000 == 0:
                print(f"  {n + 1}/{len(viec)} {time.time() - t0:.0f}s", flush=True)
    pickle.dump(C, open(CACHE, "wb")); print(f"XONG cache {len(C)} tep · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
