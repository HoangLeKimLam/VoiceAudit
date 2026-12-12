# -*- coding: utf-8 -*-
"""11/12 SC: thoi gian luoi.truoc theo khau tren tep vi 302 s (CPU process_time + tuong), sau JIT. python luoi_tg.py"""
import importlib.util, os, time
import numpy as np
import soundfile as sf
G = "/data/work/longvnm/local/VoiceAudit_longvnm"
sp = importlib.util.spec_from_file_location("lu", f"{G}/experts/P4/p4_ghep_xoa_v1/luoi.py"); LU = importlib.util.module_from_spec(sp); sp.loader.exec_module(LU)
x, _ = sf.read(f"{G}/data/scrape/cao_dd_vi/wav/yt_Ndzg_k4nRVQ_l00.wav", dtype="float32"); am = len(x) / 16000
LU.truoc(x[:16000 * 5], "vi")                                                  # JIT
T = {}
def do(k, f, *a):
    w, c = time.perf_counter(), time.process_time(); r = f(*a); T[k] = T.get(k, np.zeros(2)) + (time.perf_counter() - w, time.process_time() - c); return r
for rate, N in LU.H:
    xu = do("len_tan", LU.len_tan, x, rate); q = do("q_sin", LU.ma_tran_nb, xu, rate, N); do("z_cat", LU.z_cat, q)
    if (rate, N) == (44100, 1024):
        q = np.maximum(q, do("q_kbd", LU.ma_tran_fft, xu, rate, N))
    if (rate, N) in ((48000, 576), (44100, 576), (44100, 1024)):
        u, zg = do("chuan", LU.chuan, q)
        if (rate, N) == (44100, 1024):
            U = (u, zg, N / rate)
u, zg, hop = U
p = do("viterbi", LU.vit_vi, u, LU.HS["theta_len"]["vi"]["5"]); do("su_kien", lambda: LU.su_kien(*LU.giu_vi(u, p), hop))
w, c = time.perf_counter(), time.process_time(); L = LU.truoc(x, "vi"); T["truoc_tong"] = np.array([time.perf_counter() - w, time.process_time() - c])
print(f"tep {am:.0f} s, NUMBA_NUM_THREADS={os.environ.get('NUMBA_NUM_THREADS')}, zg {L['zg']:.1f}, su kien {len(L['len'])}; loadavg {os.getloadavg()[0]:.0f}")
for k, (wv, cv) in T.items():
    print(f"  {k}: RTF tuong {wv / am:.4f}, CPU {cv / am:.4f}")
