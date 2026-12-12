# -*- coding: utf-8 -*-
"""SC W45: tach nguyen nhan lan do luoi LANH 1,33 x am (403 s / 302 s) trong ss.py (score_file 1.2.0) vs 0,37-0,47 do rieng (luoi_tg.py).
MOT tien trinh / che do (bien MODE):
  A  chi luoi.py (khong torch)                 B  import torch + goi score.py (nhu ss.py: torch.set_num_threads(4)), KHONG nap mo hinh
  C  nhu B roi nap(5) (mo hinh trong RAM, torch da chay 1 tep ngan) roi moi do luoi
Moi che do: jit = lan goi dau tren 5 s (bien dich numba), roi truoc() tep vi 302 s 2 lan. In tuong / CPU / loadavg / lop luong numba."""
import importlib.util, os, sys, time
import numpy as np
import soundfile as sf
G = "/data/work/longvnm/local/VoiceAudit_longvnm"; MODE = os.environ["MODE"]; sys.path.insert(0, G)
x, _ = sf.read(f"{G}/data/scrape/cao_dd_vi/wav/yt_Ndzg_k4nRVQ_l00.wav", dtype="float32"); am = len(x) / 16000


def nap(ten, p):
    sp = importlib.util.spec_from_file_location(ten, p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def do(k, f):
    w, c, l0 = time.perf_counter(), time.process_time(), os.getloadavg()[0]; f(); w, c = time.perf_counter() - w, time.process_time() - c
    print(f"{MODE} {k}: tuong {w:.1f} s (RTF {w / am:.3f}), CPU {c:.1f} s (x{c / max(w, 1e-9):.1f} luong), loadavg {l0:.0f}->{os.getloadavg()[0]:.0f}", flush=True)


t0 = time.perf_counter()
if MODE == "A":
    LU = nap("lu", f"{G}/experts/P4/p4_ghep_xoa_v1/luoi.py")
else:
    import torch
    torch.set_num_threads(4)
    SC = nap("sc", f"{G}/experts/P4/p4_ghep_xoa_v1/score.py"); LU = SC.LU
print(f"{MODE} import {time.perf_counter() - t0:.1f} s; NUMBA_NUM_THREADS={os.environ.get('NUMBA_NUM_THREADS')} OMP={os.environ.get('OMP_NUM_THREADS')}", flush=True)
if MODE == "C":
    do("nap(5)", lambda: SC.nap(5))
    from experts.P4 import common as C
    import pickle
    sys.path.insert(0, f"{G}/experts/P4/n1205/rtf"); import do_rtf as DR
    i, lg, w, fu = DR.ds_ngan(1)[0]
    do("score_file tep ngan (bo luoi, g6)", lambda: SC.score_file(w, {"fuse1": fu, "lang": lg}, 5, bo=("mep", "w6_1", "luoi", "g6")))
do("jit (5 s)", lambda: LU.truoc(x[:16000 * 5], "vi"))
import numba as nb  # noqa: E402
print(f"{MODE} numba threading_layer {nb.threading_layer()}, so luong {nb.get_num_threads()}", flush=True)
do("truoc 302 s lan 1", lambda: LU.truoc(x, "vi"))
do("truoc 302 s lan 2", lambda: LU.truoc(x, "vi"))
