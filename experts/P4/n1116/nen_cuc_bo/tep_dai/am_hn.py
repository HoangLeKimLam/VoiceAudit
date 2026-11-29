# -*- coding: utf-8 -*-
"""nen_cuc_bo/tep_dai: MAU AM cho X1 = cua so fbank 2 s TAI cac gai gia cot xoa (FTBE, che do san pham) tren tep THAT dai cao p4_dd_tepdai_vi
(du lieu hop le de hoc; khong trung kenh voi tap chi cham — lockbox / kiem_bo). Moi dinh cot xoa >= --san (mac dinh 0,3) -> cua so tai t + {-2, 0, +2} khung,
nhan y = 0 (ghep), yx = 0 (xoa). fold_c = person_fold cua tep (x1c_fold.py: mo hinh fold k khong hoc mau cua tep fold k -> cham p4_dd_tepdai_vi van OOF).
Bo cuc ra nhu x1c / tr_fb: <ra>/{fb_c.npy, kz_c.npy, lab_c.npz, fold_c.npy, meta_c.json}.
  python experts/P4/n1116/nen_cuc_bo/tep_dai/am_hn.py --ra experts/P4/cache/n1118_nen_cuc_bo/x1hn [--san 0.3]"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in (KHO, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te"), os.path.join(KHO, "experts", "P4", "n1116", "nen_cuc_bo")):
    sys.path.insert(0, p)
import bao_kv as B  # noqa: E402
import tt  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a2z as AZ  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--ra", required=True); ap.add_argument("--bo", default="p4_dd_tepdai_vi"); ap.add_argument("--san", type=float, default=0.3)
    a = ap.parse_args(); os.makedirs(a.ra, exist_ok=True)
    tb, P = tt.tep_bo(a.bo), B.bo_diem("FTBE", a.bo); assert P, "thieu diem FTBE (tt.cham + ft.day)"
    F, K, FO, meta = [], [], [], []
    for i in sorted(P):
        if not tb[i][3].startswith("nguyen"):
            continue
        c = np.asarray(P[i], np.float32)[:, 1]; pk = C.peaks(c, k=10 ** 6, floor=a.san)
        if not len(pk):
            continue
        x = AZ.A1.doc_wav(tb[i][0]).astype(np.float32)
        fr = np.array([t + d for t in pk for d in (-2, 0, 2)]); fr = fr[(fr * C.DT > 1.0) & (fr * C.DT < len(x) / 16000 - 1.0)]
        if not len(fr):
            continue
        W, st, kk = AZ.cua_so(len(x), fr)
        if W != AZ.L:
            continue
        Fb = AZ.fbank([x[s:s + W] for s in st]); o = np.zeros((len(fr), 200, 80), np.float16); o[:, : Fb.shape[1]] = Fb[:, :200]
        F.append(o); K.append(AZ.k_ra(kk)); FO += [tb[i][2]] * len(fr)
        meta += [{"id": i, "t": float(t * C.DT), "diem": float(c[min(max(t, 0), len(c) - 1)]), "fold": tb[i][2]} for t in fr]
    n = len(meta)
    np.save(os.path.join(a.ra, "fb_c.npy"), np.concatenate(F)); np.save(os.path.join(a.ra, "kz_c.npy"), np.concatenate(K))
    np.savez(os.path.join(a.ra, "lab_c.npz"), y=np.zeros(n, np.int8), yx=np.zeros(n, np.int8)); np.save(os.path.join(a.ra, "fold_c.npy"), np.array(FO, np.int64))
    json.dump(meta, open(os.path.join(a.ra, "meta_c.json"), "w"))
    print(f"am_hn: {n} cua so am ({n // 3} dinh >= {a.san}, x3 lech khung) tu {len({m['id'] for m in meta})} tep that {a.bo}; fold {np.bincount(FO).tolist()} -> {a.ra}")


if __name__ == "__main__":
    main()
