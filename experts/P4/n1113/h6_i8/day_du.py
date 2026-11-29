# -*- coding: utf-8 -*-
"""H6 int8 DAY DU (CONTEXT #263): nhu F3 nhung cho KENH XOA — dung lai bang ung vien X0 tren CHINH dinh cot 1 cua 3 nen int8
(q06i8d_zw_<s>q), roi suy lai thanh vien xoa (A1 / A2Z muon cua X0; X1 da nhiem) bang mo hinh DA HOC (khong hoc lai, dung fold).
Moi duong dan doi bang env TRUOC khi import x0 / x1: Q03_CD = <D>, Q03X1_CD = <D>/x1. Mo hinh X1 lay o thu muc goc.
  ung | suy (GPU) | fb | x1suy (GPU) -> roi: Q03_CD=<D> Q03X1_CD=<D>/x1 python experts/P4/n1113/h6_i8/h6i8.py --ra h6i8f --g 0"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
D = os.path.join(KHO, "experts", "P4", "cache", "n1113_h6i8")
X1_GOC = os.path.join(KHO, "experts", "P4", "cache", "n1111_q03_xoa_tvien", "x1")
os.environ["Q03_CD"] = D; os.environ["Q03X1_CD"] = os.path.join(D, "x1")
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.q03_xoa_tvien import x0 as X0, x1 as X1  # noqa: E402

assert X0.CD == D and X1.CD == os.path.join(D, "x1")
NENS_I8 = ("vft4vq", "vft4vs1q", "vft4vs2q")
X0.nap_nen = lambda: {n: pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_zw_{n}.pkl"), "rb")) for n in NENS_I8}


def x1suy() -> None:
    import torch
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tx = pickle.load(open(os.path.join(D, "ung.pkl"), "rb"))
    F = np.load(os.path.join(X1.CD, "fb_x.npy"), mmap_mode="r"); K = np.load(os.path.join(X1.CD, "kz_x.npy")); t0 = time.time()
    for f in range(5):
        m = X1.AZ.mo_hinh(dev, nap=False)
        m.h = torch.nn.Sequential(torch.nn.Linear(3 * 512, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2)).to(dev)
        m.load_state_dict(torch.load(os.path.join(X1_GOC, f"m_f{f}.pt"), map_location=dev, weights_only=True)); m.eval()
        te = np.where(tx["fold"] == f)[0]; out = np.zeros((len(te), 2), np.float32)
        with torch.no_grad():
            for s in range(0, len(te), 64):
                b = te[s:s + 64]
                out[s:s + 64] = m(torch.from_numpy(np.asarray(F[b], np.float32)).to(dev), torch.from_numpy(K[b]).to(dev)).cpu().numpy()
        np.save(os.path.join(X1.CD, f"pred_f{f}.npy"), np.c_[te, out[:, 1], out[:, 0]].astype(np.float64))
        vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
        print(f"x1suy fold {f}: {len(te)} ung vien, {time.time() - t0:.0f}s, VRAM dinh {vram:.0f} MiB", flush=True)
        del m; torch.cuda.empty_cache() if dev == "cuda" else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["ung", "suy", "fb", "x1suy"])
    a = ap.parse_args(); os.makedirs(X1.CD, exist_ok=True)
    if a.buoc == "ung":
        X0.ung(argparse.Namespace(lim=0))
        old = pickle.load(open(os.path.join(KHO, "experts", "P4", "cache", "n1111_q03_xoa_tvien", "ung.pkl"), "rb")); new = pickle.load(open(os.path.join(D, "ung.pkl"), "rb"))
        so, sn = set(zip(old["id"].tolist(), old["t"].tolist())), set(zip(new["id"].tolist(), new["t"].tolist()))
        print(f"bang cu {len(so)}, moi {len(sn)}, trung {len(so & sn)}, moi rieng {len(sn - so)}")
    elif a.buoc == "suy":
        X0.suy(argparse.Namespace())
    elif a.buoc == "fb":
        X1.fb(argparse.Namespace())
    else:
        x1suy()
