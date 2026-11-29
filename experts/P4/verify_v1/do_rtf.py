# -*- coding: utf-8 -*-
"""P4 verify_v1 - RTF tren tep 300 s: ghep wav natvi goc (co fuse1 + khung XLS-R) thanh dung 300 s, OMP 4 luong, khong GPU.
Luong: P4_THREADS (mac dinh 4, ghi de OMP cua run_serial). In giay xu ly / 300 cho hai che do: co p6 (fuse1 noi lai) va khong p6 (de cu tu z); bo nho dinh (maxrss). KHONG tinh buoc XLS-R (cua he thong).
  python -m experts.P4.verify_v1.do_rtf [--out <wav>]
  python -m experts.P4.verify_v1.do_rtf selftest"""
from __future__ import annotations

import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = os.environ.get("P4_THREADS", "4")       # run_serial.sh dat OMP 6 -> ep ve 4 (doi bang P4_THREADS)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
DUR = 300


def concat_to(parts: list, n: int) -> np.ndarray:
    """Noi cac mang theo truc 0 toi khi >= n hang roi cat dung n (ham thuan; lap lai neu thieu)."""
    out, k = [], 0
    while k < n:
        for a in parts:
            out.append(a); k += len(a)
            if k >= n:
                break
    return np.concatenate(out)[:n]


def main(out: str | None) -> None:
    import resource
    import tempfile
    import time
    import soundfile as sf
    from experts.P4 import common as C
    from experts.P4.verify_v1 import score as SC
    items, f1 = C.items_nat(), C.fuse1()
    ids = sorted(i for i in items if items[i]["set"] == "v6natvi" and items[i]["cfg"] == "goc" and items[i]["wav"] and i in f1)[:60]
    xs = [SC.load_wav(items[i]["wav"]) for i in ids]
    n = DUR * SC.SR
    x = concat_to(xs, n)
    T = SC.n_frames(n)
    z = concat_to([C.frames(i)[:SC.n_frames(len(w))] for i, w in zip(ids, xs)], T)
    p6 = concat_to([f1[i][:SC.n_frames(len(w))].astype(np.float32) for i, w in zip(ids, xs)], T)
    out = out or os.path.join(tempfile.mkdtemp(prefix="p4rtf_"), "rtf_300s.wav")
    sf.write(out, x, SC.SR, subtype="PCM_16")
    SC.score_file(items[ids[0]]["wav"], {"p6": f1[ids[0]].astype(np.float32), "z": C.frames(ids[0])})   # lam nong (import librosa, nap mo hinh)
    res = {}
    for mode, ctx in (("co_p6", {"p6": p6, "z": z}), ("khong_p6", {"z": z})):
        t0 = time.perf_counter()
        r = SC.score_file(out, ctx)
        s = time.perf_counter() - t0
        res[mode] = {"giay": round(s, 3), "rtf": round(s / DUR, 5), "T": int(len(r["ghep"])), "dinh_ghep": int((r["ghep"] > 0).sum()), "dinh_xoa": int((r["xoa"] > 0).sum())}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"tep {out}: {len(x) / SC.SR:.0f} s, T {T}, OMP {os.environ['OMP_NUM_THREADS']} luong")
    for k, v in res.items():
        print(f"  {k}: {v['giay']} s / {DUR} s -> RTF {v['rtf']}  (khung >0: ghep {v['dinh_ghep']}, xoa {v['dinh_xoa']})")
    print(f"  bo nho dinh tien trinh (ca fuse1 83 MB + kho): {rss:.0f} MB")


def selftest() -> None:
    a = concat_to([np.arange(3), np.arange(4)], 10)
    assert list(a) == [0, 1, 2, 0, 1, 2, 3, 0, 1, 2]
    assert concat_to([np.zeros((5, 2))], 3).shape == (3, 2)
    print("verify_v1.do_rtf selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--out")
        main(ap.parse_args().out)
