# -*- coding: utf-8 -*-
"""HN cho THANH VIEN (Zipformer ghep / X1 xoa) — CONTEXT #282: cua so fbank 2 s tai DINH GIA tren tep THAT vi ngoai (data_labels/v6/p4_hn_vi,
1 002 tep), dinh = C.peaks (<= 8 / kenh, cach >= 0,3 s, >= 0,02) cua p6 = fu_ft4vh_p4_hn_vi (cot 0 ghep -> am cho Zipformer; ca 2 cot -> am cho X1).
Nhan: y = 0, yx = 0 (tep that). Ghi theo bo cuc n1113_x1_cao (fb_c.npy, kz_c.npy, lab_c.npz, meta_c.json) de zc.py / x1c.py dung lai qua env.
  python experts/P4/n1115/hn/hn_fb.py --kenh 0 --ra experts/P4/cache/n1115_hn_zip      (Zipformer: chi dinh cot ghep)
  python experts/P4/n1115/hn/hn_fb.py --kenh 0 1 --ra experts/P4/cache/n1115_hn_x1     (X1: dinh ca 2 cot)"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a2z as AZ  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--kenh", type=int, nargs="+", required=True); ap.add_argument("--ra", required=True)
    a = ap.parse_args(); os.makedirs(a.ra, exist_ok=True)
    recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", "p4_hn_vi", "manifest.json"), encoding="utf-8"))
    p6 = pickle.load(open(os.path.join(C.OOF_DIR, "fu_ft4vh_p4_hn_vi.pkl"), "rb"))
    F, K, meta = [], [], []
    for r in recs:
        if r["id"] not in p6:
            continue
        v = np.asarray(p6[r["id"]], np.float32)
        ts = sorted({int(t) for k in a.kenh for t in C.peaks(v[:, k])})
        if not ts:
            continue
        x = AZ.A1.doc_wav(os.path.normpath(os.path.join(C.D.V4, r["wav"])))
        W, st, kk = AZ.cua_so(len(x), np.array(ts))
        if W != AZ.L:
            continue
        Fb = AZ.fbank([x[s:s + W] for s in st]); o = np.zeros((len(ts), 200, 80), np.float16); o[:, : Fb.shape[1]] = Fb[:, :200]
        F.append(o); K.append(AZ.k_ra(kk))
        meta += [{"id": r["id"], "bo": r["meta"].get("bo_goc"), "t": t, "person": r["meta"].get("person"), "fold": C.D.person_fold(r["meta"])} for t in ts]
    n = len(meta)
    np.save(os.path.join(a.ra, "fb_c.npy"), np.concatenate(F)); np.save(os.path.join(a.ra, "kz_c.npy"), np.concatenate(K))
    np.savez(os.path.join(a.ra, "lab_c.npz"), y=np.zeros(n, np.int8), yx=np.zeros(n, np.int8)); json.dump(meta, open(os.path.join(a.ra, "meta_c.json"), "w"))
    print(f"HN fbank: {n} cua so am tu {len({m['id'] for m in meta})} tep, kenh {a.kenh} -> {a.ra}")


if __name__ == "__main__":
    main()
