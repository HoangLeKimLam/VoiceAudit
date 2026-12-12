# -*- coding: utf-8 -*-
"""11/12 luong R, R3 cong (i): = luoi_cd.kiem (cung tep, cung 79 ung vien, cung Z0 theo fold) nhung so mdct_nb voi luoi_cd (fp64) va cache GPU.
Cong (ii): RTF CPU (process_time, moi luong) 4 gia thuyet + z_cat, tep vi 302 s.
  python r3_kiem.py kiem --n 15 --dai 5 ; python r3_kiem.py rtf [--lap 3]"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("", "experts/P4/n1205/luoi_codec", "experts/P4/n1206/a1f", "experts/P4/n1211/r"):
    sys.path.insert(0, os.path.join(KHO, p))
CMD = sys.argv[1]; ARG = dict(zip(sys.argv[2::2], sys.argv[3::2])); sys.argv = sys.argv[:1]
import luoi as L  # noqa: E402
import luoi_cd as CD  # noqa: E402
import mdct_nb as NB  # noqa: E402
H = CD.H


def buoc_nb(x16):
    t = {"len_tan": 0.0, "q": 0.0, "z_cat": 0.0}; out = []; pc = time.process_time
    for rate, N in H:
        c0 = pc(); xu = L.len_tan(x16, rate); c1 = pc(); q = NB.ma_tran_nb(xu, rate, N); c2 = pc(); z = L.z_cat(q)["z"]; c3 = pc()
        t["len_tan"] += c1 - c0; t["q"] += c2 - c1; t["z_cat"] += c3 - c2; t[f"{rate}/{N}"] = c3 - c0; out.append((rate, N, z, q))
    return out, t


def kiem():
    import pickle
    import soundfile as sf
    import cuc_bo as CB
    import luoi_moi as LM
    n, dai = int(ARG.get("--n", 15)), int(ARG.get("--dai", 5))
    ref = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1205_luoimu/all.pkl"), "rb"))
    D = [x for x in LM.ds() if x[0] in ref]; by = {}
    for i, w, s, _ in D:
        by.setdefault(s, []).append((i, w))
    tep = [x for s in sorted(by) for x in by[s][:: max(1, len(by[s]) // max(n, 1))][:n]]
    U = CB.ung(); Z = CB.z0_fold({i: [{"hop": h, "z": z} for _, _, h, z in v] for i, v in ref.items()}, U, 0.99)
    UNG = {i: (sorted(set(U[i])), CB.FOLD[i]) for i, _ in tep if i in U}
    if dai:
        import luoi_tt as LT
        import score as S
        import tt
        R = LT.nap("p4_tepdai_dev_vi"); V = LT.vi_bo("p4_tepdai_dev_vi")
        ds_ = sorted((i for i in R if i in V), key=lambda i: -len(R[i][0]["z"]) * R[i][0]["hop"])[:dai]
        tep += [(i, ("tt", V[i][0], [np.asarray(r["z"], np.float32) for r in R[i]])) for i in ds_]
        RT = tt.gop_bo("p4_tepdai_dev_vi"); UNG.update({i: (sorted(set(int(x) for x in RT[i]["h6"]["D"])), V[i][2]) for i in ds_ if RT.get(i, {}).get("h6") is not None})
    print(f"Z0 theo fold: {Z}\n\n| tep | am s | o q lech nb-cd / tong | max|dz| nb-cd | max|dz| nb-cache | ung vien | cong cache/cd/nb | lat nb-cd, nb-cache | RTF CPU nb / cd |\n|---|---|---|---|---|---|---|---|---|", flush=True)
    NU = 0; NC = np.zeros(3, int); LAT = np.zeros(2, int); NQ = TQ = 0; DZ1 = DZ2 = 0.0; tn = tc = am_t = 0.0
    for i, w in tep:
        if isinstance(w, tuple):
            x = S.doc_wav(w[1]).astype(np.float64); zr = w[2]
        else:
            x, sr = sf.read(w, dtype="float64"); assert sr == 16000; zr = [np.asarray(z, np.float32) for _, _, _, z in ref[i]]
        am = len(x) / 16000; am_t += am
        c0 = time.process_time(); onb, _ = buoc_nb(x); c1 = time.process_time(); ocd, QC = [], []
        for rate, N in H:
            qc = np.ascontiguousarray(CD.ma_tran_cd(L.len_tan(x, rate), rate, N)); QC.append(qc); ocd.append((rate, N, L.z_cat(qc)["z"]))
        c2 = time.process_time(); tn += c1 - c0; tc += c2 - c1
        nq = sum(int((q != qc).sum()) for (_, _, _, q), qc in zip(onb, QC)); tq = sum(q.size for _, _, _, q in onb)
        d1 = max((float(np.abs(z - zc).max()) if len(z) else 0.0) for (_, _, z, _), (_, _, zc) in zip(onb, ocd))
        d2 = max((float(np.abs(z.astype(np.float16).astype(np.float32) - r).max()) if len(r) else 0.0) for (_, _, z, _), r in zip(onb, zr))
        NQ += nq; TQ += tq; DZ1 = max(DZ1, d1); DZ2 = max(DZ2, d2)
        ts, f = UNG.get(i, ([], 0)); nc = np.zeros(3, int); lat = np.zeros(2, int)
        for t_ in ts:
            t0, t1 = t_ * 0.02 - 0.5, t_ * 0.02 + 0.5
            za = CB.zloc([{"hop": N / r_, "z": r} for (r_, N), r in zip(H, zr)], t0, t1)
            zc = CB.zloc([{"hop": N / r_, "z": z} for r_, N, z in ocd], t0, t1)
            zn = CB.zloc([{"hop": N / r_, "z": z} for r_, N, z, _ in onb], t0, t1)
            ca, cc, cn = (v - Z[f] > 0 for v in (za, zc, zn))
            nc += [ca, cc, cn]; lat += [cn != cc, cn != ca]
        NU += len(ts); NC += nc; LAT += lat
        print(f"| {i} | {am:.1f} | {nq} / {tq} | {d1:.2e} | {d2:.4f} | {len(ts)} | {'/'.join(map(str, nc))} | {lat[0]}, {lat[1]} | {(c1 - c0) / am:.4f} / {(c2 - c1) / am:.4f} |", flush=True)
    print(f"\nTONG {len(tep)} tep, {am_t:.0f} s am, {NU} ung vien: cong cache/cd/nb {'/'.join(map(str, NC))}; LAT nb-cd {LAT[0]}, nb-cache {LAT[1]}; "
          f"o q lech nb-cd {NQ} / {TQ}; max|dz| nb-cd {DZ1:.2e}, nb-cache {DZ2:.4f}; RTF CPU nb {tn / am_t:.4f}, cd {tc / am_t:.4f}", flush=True)


def rtf():
    import soundfile as sf
    x, _ = sf.read(os.path.join(KHO, "data/scrape/cao_dd_vi/wav/yt_Ndzg_k4nRVQ_l00.wav"), dtype="float64"); am = len(x) / 16000
    buoc_nb(x[:16000 * 5])                                                             # JIT
    for k in range(int(ARG.get("--lap", 3))):
        w0 = time.perf_counter(); c0 = time.process_time(); _, t = buoc_nb(x); w = time.perf_counter() - w0; c = time.process_time() - c0
        print(f"lap {k} (NUMBA_NUM_THREADS={os.environ.get('NUMBA_NUM_THREADS')}): {am:.0f} s am, RTF CPU {c / am:.4f}, tuong {w / am:.4f}; " +
              ", ".join(f"{a} {b / am:.4f}" for a, b in t.items()) + f"; loadavg {os.getloadavg()[0]:.0f}", flush=True)


{"kiem": kiem, "rtf": rtf}[CMD]()
