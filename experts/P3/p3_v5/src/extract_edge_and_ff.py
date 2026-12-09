# -*- coding: utf-8 -*-
"""Trich dac trung CPU cho P3 v5 (da luong):
  1. Bo sung `p3v2_ff` va `p3v4_rphys` cho cac tep moi (`p3nen_tn`).
  2. Trich `p3v5_edge` (10 dac trung vat ly 2-mep vs 1-mep tu `edge_guard.py`) cho TOAN BO tep ngan.
CLI: python experts/P3/p3_v5/src/extract_edge_and_ff.py [--jobs 12]"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["P3_RULE_0112"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
V5_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V5_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
V4_SRC = os.path.join(P3_DIR, "p3_v4", "src")
for p in (BASE, V2_DIR, V4_SRC, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
FF_DIR = os.path.join(CACHE, "p3v2_ff")
RP_DIR = os.path.join(CACHE, "p3v4_rphys")
ED_DIR = os.path.join(CACHE, "p3v5_edge")


def _job(args: tuple) -> str:
    rid, wp = args
    ffp = os.path.join(FF_DIR, rid + ".npy")
    rpp = os.path.join(RP_DIR, rid + ".npy")
    edp = os.path.join(ED_DIR, rid + ".npy")
    need_ff = not os.path.exists(ffp)
    need_rp = not os.path.exists(rpp)
    need_ed = not os.path.exists(edp)
    if not (need_ff or need_rp or need_ed):
        return "co"
    try:
        from feats import frame_feats, n_frames, read_wav
        import rich_physics as RP
        import edge_guard as EG
        x = read_wav(wp)
        T = n_frames(len(x))
        if need_ff:
            ff = frame_feats(x, T).astype(np.float16)
            np.save(ffp, ff)
            ff32 = ff.astype(np.float32)
        else:
            ff32 = np.load(ffp).astype(np.float32)
            T = len(ff32)
        if need_rp:
            rp = RP.extra_frame_physics(x, ff32).astype(np.float16)
            np.save(rpp, rp)
        if need_ed:
            ed = EG.edge_frame_feats(x, T).astype(np.float16)
            np.save(edp, ed)
        return "ok"
    except Exception as ex:  # noqa: BLE001
        return f"err:{ex}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    import data_index as DI
    os.makedirs(FF_DIR, exist_ok=True)
    os.makedirs(RP_DIR, exist_ok=True)
    os.makedirs(ED_DIR, exist_ok=True)
    recs = DI.load_all_records(include_app=True)
    tasks = [(i, r["wav"]) for i, r in sorted(recs.items()) if not r["is_long"]]
    t0 = time.time()
    ok = co = err = 0
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for res in ex.map(_job, tasks, chunksize=64):
            if res == "ok":
                ok += 1
            elif res == "co":
                co += 1
            else:
                err += 1
                if err <= 5:
                    print(" ", res, flush=True)
    print(f"extract_edge_and_ff: ok={ok} co={co} err={err} / {len(tasks)} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
