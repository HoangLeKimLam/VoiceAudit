# -*- coding: utf-8 -*-
"""k01 smoke: tap khung ung vien cua wh.ung_vien == (t) cua cham_bo_moi / arm_verify.file_feats tren N tep (bo, base)."""
import os, pickle, sys
import numpy as np
from experts.P4 import cham_bo_moi as CB, common as C
from experts.P4.n1011.k01_whisper import wh
bo, base, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
uv = wh.ung_vien(base, bo, None)                      # dat ca CB.P6_OV[bo]
p6 = CB.p6_thay(pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb")), bo)
import json
recs = {r["id"]: r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))}
n = 0
for i in list(uv)[:N]:
    r = recs[i]; it = {"wav": os.path.normpath(os.path.join(C.D.V4, r["wav"])), "meta": r["meta"], "fold": 0, "kind": r["kind"]}
    o = CB.V.file_feats(i, it, p6[i].astype(np.float32), None)
    assert set(map(int, o["t"])) == uv[i][2], (i, sorted(set(map(int, o["t"]))), sorted(uv[i][2]))
    n += 1
print(f"kiem ung vien {bo} / {base}: {n} tep khop file_feats")
