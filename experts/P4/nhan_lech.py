# -*- coding: utf-8 -*-
"""P4 (nc0911 h01 / Pha A4) - NHAN LECH: hoc verify_v1 nhu cu nhung o kenh XOA bo khoi tap HOC cac ung vien cach moc xoa that
0,1 < d <= LECH s (mac dinh 0,75 = dinh +- 0,25 s nua dong + 0,5 s TOL cua seg_match: thuoc 7b tinh TRUNG, nhan cu tinh AM).
Cham van moi ung vien (chi doi tap hoc). Khong sua tep co san: vá cham_bo_moi.hoc_fold luc chay roi goi cham_bo_moi.main.
  OMP_NUM_THREADS=8 bash .tmp_v6/wf/run_serial.sh .venv/bin/python -X utf8 -m experts.P4.nhan_lech --ban vnl --cham-nat --bo --jobs 16
  (doi chung: experts/P4/oof/vctl.pkl = cung ma, khong vá)
  NL_SNAP=1 ... --ban vnls : (them) doi moi ung vien XOA ve argmax cot 1 cua FT-2 (OOF) trong +-NL_SNAP_K khung truoc khi tinh dac trung
             -> tinh lai dac trung natvi / naten vao NL_CACHE (mac dinh scratch), nhan theo vi tri moi; kenh ghep giu nguyen
  python -m experts.P4.nhan_lech selftest"""
from __future__ import annotations

import os
import sys

import numpy as np

from experts.P4 import cham_bo_moi as CB
from experts.P4 import common as C

LECH = float(os.environ.get("NL_LECH", "0.75"))


def loc_hoc(o: dict, joints_xoa: list, lech: float = LECH) -> dict:
    """bo hang kenh xoa (c == 1) co 0,1 < d(moc xoa gan nhat) <= lech khoi o (ban sao; ham thuan)."""
    if not joints_xoa or not len(o["t"]):
        return o
    tt = (o["t"].astype(np.float64) + 0.5) * C.DT
    d = np.abs(tt[:, None] - np.asarray(joints_xoa, np.float64)[None]).min(1)
    bo = (o["c"] == 1) & (d > C.TOL) & (d <= lech)
    if not bo.any():
        return o
    k = ~bo
    return {**o, "X": o["X"][k], "y": o["y"][k], "t": o["t"][k], "c": o["c"][k]}


_goc = CB.hoc_fold


def hoc_fold(F, items, f, aug, them=None, fold_them=None):
    n0 = sum(int((o["c"] == 1).sum()) for o in F.values())
    F2 = {i: loc_hoc(o, C.joints2(items[i]["meta"])[1]) for i, o in F.items()}
    n1 = sum(int((o["c"] == 1).sum()) for o in F2.values())
    print(f"  nhan_lech fold {f}: bo {n0 - n1} ung vien xoa lech khoi tap hoc (lech <= {LECH} s)", flush=True)
    return _goc(F2, items, f, aug, them, fold_them)


SNAP_K = int(os.environ.get("NL_SNAP_K", "15"))
_FT2: dict = {}


def snap(t: np.ndarray, s: np.ndarray, k: int = SNAP_K) -> np.ndarray:
    """doi moi chi so khung t ve argmax cua s trong +-k khung, bo trung (ham thuan)."""
    out = [max(0, int(x) - k) + int(np.argmax(s[max(0, int(x) - k):int(x) + k + 1])) for x in t]
    return np.array(sorted(set(out), key=out.index), np.int32)


def snap_feats(i, it, p6, surp):
    """nhu arm_verify.file_feats nhung ung vien xoa doi ve dinh FT-2 gan nhat (+-SNAP_K)."""
    import soundfile as sf
    from experts.P4 import arm_verify as V
    if not _FT2:
        _FT2.update(CB.nap_ft("ft2"))
    x, _ = sf.read(it["wav"], dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    z = C.frames(i); T = min(len(z), len(p6))
    k = 8 * int(np.ceil(T * C.DT / 16)) if T * C.DT > 16 else 8
    rows, lab, idx, ch = [], [], [], []
    for chan in (0, 1):
        tt = C.peaks(p6[:T, chan], k=k)
        if chan == 1 and i in _FT2 and len(tt):
            tt = snap(tt, np.asarray(_FT2[i][:T, 1], np.float32))
        for t in tt:
            rows.append(V.peak_feats(x, z, p6[:T], surp, int(t), chan)); lab.append(V.labels_at(it["meta"], int(t), chan)); idx.append(int(t)); ch.append(chan)
    return {"X": np.array(rows, np.float32).reshape(-1, V.NF), "y": np.array(lab, np.int8), "t": np.array(idx, np.int32), "c": np.array(ch, np.int8), "T": T}


def lam_cache_snap(path: str, jobs: int) -> None:
    import pickle
    if os.path.exists(path):
        return
    ridges = CB.surprise_folds(C.items_nat())
    F = CB.dac_trung_nat(ridges, jobs, snap_feats)
    pickle.dump(F, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)
    print(f"snap: {len(F)} tep -> {path}", flush=True)


def selftest() -> None:
    o = {"X": np.zeros((4, 2)), "y": np.array([1, 0, 0, 0], np.int8), "t": np.array([100, 120, 140, 120], np.int32), "c": np.array([1, 1, 1, 0], np.int8)}
    j = (100 + 0.5) * C.DT                                    # moc tai khung 100
    r = loc_hoc(o, [j])
    assert list(r["t"]) == [100, 140, 120] and list(r["c"]) == [1, 1, 0], r   # khung 120 (0,4 s) kenh xoa bi bo; 140 (0,8 s) giu; kenh ghep giu
    assert loc_hoc(o, []) is o
    s_ = np.zeros(100); s_[[12, 50]] = [1, 1]
    assert list(snap(np.array([5, 20, 48]), s_, 15)) == [12, 50]                      # 5, 20 -> 12 (bo trung)
    print("nhan_lech selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        CB.hoc_fold = hoc_fold
        if os.environ.get("NL_SNAP") == "1":
            from experts.P4 import arm_verify as V
            V.CACHE = os.environ.get("NL_CACHE") or "/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h01/verify_feats_snap.pkl"
            lam_cache_snap(V.CACHE, int(os.environ.get("NL_JOBS", "16")))
        CB.main()
