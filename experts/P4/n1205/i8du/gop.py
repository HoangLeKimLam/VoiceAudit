# -*- coding: utf-8 -*-
"""05/12 i8du: GOP nen INT8 DU TEP vao cay VA_i8du (CHAY TRONG CAY, xem dung_cay.py). Nguon: boundary_oof_<t><h>_f<k> cua KHO GOC (chi doc,
tim qua lien ket boundary_oof_ft4v_f0.pkl) + diem int8 cua 3 086 tep con fp32 (cache/n1204_int8/<t><h>_f<k>_s*.pkl, trich.py 04/12)
-> .tmp_v6/cache/boundary_oof_<t><h>_f<k>.pkl CUA CAY (cung ten, tep that, khong phai lien ket). t = ft4v / ft4vs1 / ft4vs2, h = q (int8) / h (dau fp32).
Kiem: id moi deu co trong tep cu, cung hinh / kieu; moi shard dung mot lan; tong tep thay = 3 086 moi (t, h).
  python experts/P4/n1205/i8du/gop.py   -> bang markdown ra stdout"""
from __future__ import annotations

import glob
import os
import pickle
import re

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
CACHE = os.path.join(KHO, ".tmp_v6", "cache")
GC = os.path.dirname(os.path.realpath(os.path.join(CACHE, "boundary_oof_ft4v_f0.pkl")))      # .tmp_v6/cache cua kho goc
I8 = os.path.join(KHO, "experts", "P4", "cache", "n1204_int8")
TONG = 3086


def main() -> None:
    assert os.path.realpath(CACHE) != GC, "phai chay trong cay VA_i8du (cache cay trung cache goc)"
    print("| nen | fold | tep thay | tep giu | max|Δ| cot 0 / tep: trung vi | p99 | max | cot 1: trung vi | p99 | max |\n|---|---|---|---|---|---|---|---|---|---|")
    for t in ("ft4v", "ft4vs1", "ft4vs2"):
        for h in "qh":
            tong = 0
            for k in range(5):
                orig = pickle.load(open(os.path.join(GC, f"boundary_oof_{t}{h}_f{k}.pkl"), "rb"))
                fs = sorted(glob.glob(os.path.join(I8, f"{t}{h}_f{k}_s*of*.pkl")))
                m = {re.search(r"of(\d+)\.pkl$", f).group(1) for f in fs}
                assert len(m) == 1 and len(fs) == int(m.pop()), f"{t}{h} f{k}: shard le {fs}"
                new = {}
                for f in fs:
                    d = pickle.load(open(f, "rb")); assert not set(d) & set(new), f"{f}: id lap"
                    new.update(d)
                la = sorted(set(new) - set(orig)); assert not la, f"{t}{h} f{k}: {len(la)} id khong co trong tep cu, vd {la[:3]}"
                D = []
                for i, v in new.items():
                    o = orig[i]; assert v.shape == o.shape and v.dtype == o.dtype, f"{i}: {v.shape} {v.dtype} vs {o.shape} {o.dtype}"
                    D.append(np.abs(v.astype(np.float32) - o.astype(np.float32)).max(0)[:2])
                D = np.array(D) if D else np.zeros((0, 2))
                out = dict(orig); out.update(new)
                p = os.path.join(CACHE, f"boundary_oof_{t}{h}_f{k}.pkl"); assert not os.path.islink(p), p
                pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
                tong += len(new)
                q = lambda c: " | ".join(f"{x:.4f}" for x in (np.median(D[:, c]), np.percentile(D[:, c], 99), D[:, c].max())) if len(D) else "- | - | -"
                print(f"| {t}{h} | {k} | {len(new)} | {len(orig) - len(new)} | {q(0)} | {q(1)} |", flush=True)
            assert tong == TONG, f"{t}{h}: thay {tong} tep, can {TONG}"
    print(f"\nXONG: 6 nen x 5 fold, moi nen thay dung {TONG} tep -> {CACHE}")


if __name__ == "__main__":
    main()
