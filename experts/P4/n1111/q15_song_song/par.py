# -*- coding: utf-8 -*-
"""q15 (CONTEXT #222): lap lich song song seed cho bag3 (A1 x3 + Zipformer x3) tren 4 nhan.
  do  : micro fold 0, cung tep / cung tai, xen ke seq (4 luong, noi tiep 6 luot) va par (4 worker x 1 luong); kiem dau ra trung -> out/micro.json
  rtf : quan the q14 (cau hinh C4) voi so hang K*(A1+Zip) thay bang chi phi par -> out/rtf.json + in so"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

K = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, K)
OUT = os.path.join(K, "experts", "P4", "n1111", "q15_song_song", "out")
SEEDS = ("", "_s1", "_s2")
NS = (1, 2, 3, 4, 6, 8, 12, 16)


def do(reps: int) -> None:
    import torch
    from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
    from experts.P4.n1111.q12_rtf_bag import do as D
    F = A1.fe()
    M = []
    for t in SEEDS:
        a = A1.mo_hinh("cpu"); a.load_state_dict(torch.load(os.path.join(A1.CD, f"m{t}_f0.pt"), map_location="cpu")); M.append(("a1", a.eval()))
    for t in SEEDS:
        z = AZ.mo_hinh("cpu", nap=False); z.load_state_dict(torch.load(os.path.join(AZ.CD, f"m{t}_f0.pt"), map_location="cpu", weights_only=True))
        M.append(("zf", z.eval()))
    x = D.doc([w for i, lg, f, w in D.pick() if f == 0][0])          # cung tep micro cua q12
    T = int(len(x) / 16000 / 0.02)

    def chay(nm, m, ts):
        with torch.no_grad():                                          # no_grad la theo luong: worker khong ke thua
            return _chay(nm, m, ts)

    def _chay(nm, m, ts):
        if nm == "a1":
            W, st, kk = A1.cua_so(len(x), ts)
            return [m(torch.from_numpy(A1.mel(F, [x[a:a + W] for a in st[s:s + 16]]).astype(np.float32)), torch.from_numpy(kk[s:s + 16])).numpy()
                    for s in range(0, len(ts), 16)]
        W, st, kk = AZ.cua_so(len(x), ts)
        return [m(torch.from_numpy(AZ.fbank([x[a:a + W] for a in st[s:s + 16]]).astype(np.float32)), torch.from_numpy(AZ.k_ra(kk[s:s + 16]))).numpy()
                for s in range(0, len(ts), 16)]

    def seq(ts):
        torch.set_num_threads(4)
        return [chay(nm, m, ts) for nm, m in M]

    def par(ts, pool):
        torch.set_num_threads(1)
        return [f.result() for f in [pool.submit(chay, nm, m, ts) for nm, m in M]]

    R = {"cores": sorted(os.sched_getaffinity(0)), "load": [], "seq": {}, "par": {}, "maxdiff": 0.0}
    with torch.no_grad(), ThreadPoolExecutor(4) as pool:
        seq([50, 100]); par([50, 100], pool)                          # khoi dong
        for n in NS:
            ts = np.linspace(30, T - 30, n).astype(int).tolist()
            R["seq"][n], R["par"][n] = [], []
            for _ in range(reps):
                t = time.perf_counter(); a = seq(ts); R["seq"][n].append(time.perf_counter() - t)
                t = time.perf_counter(); b = par(ts, pool); R["par"][n].append(time.perf_counter() - t)
                d = max(float(np.abs(np.concatenate([np.ravel(u) for u in p]) - np.concatenate([np.ravel(v) for v in q])).max()) for p, q in zip(a, b))
                R["maxdiff"] = max(R["maxdiff"], d)
            R["load"].append(os.getloadavg()[0])
            print(f"n {n}: seq {np.median(R['seq'][n]) * 1000:.0f} ms · par {np.median(R['par'][n]) * 1000:.0f} ms · "
                  f"x{np.median(R['seq'][n]) / np.median(R['par'][n]):.2f} · maxdiff {R['maxdiff']:.2e} · load {R['load'][-1]:.0f}", flush=True)
    os.makedirs(OUT, exist_ok=True); json.dump(R, open(os.path.join(OUT, "micro.json"), "w"), indent=1)


def rtf() -> None:
    from experts.P4.n1111.q14_rtf_cong import q14 as Q
    R = json.load(open(os.path.join(OUT, "micro.json")))
    ks = [int(k) for k in R["par"]]; vp = [float(np.median(R["par"][str(k)])) for k in ks]; vs = [float(np.median(R["seq"][str(k)])) for k in ks]

    def par3(n):                                                       # 6 luot song song, lo 16 nhu q12
        if n <= 0:
            return 0.0
        q, r = divmod(n, 16)
        return q * vp[ks.index(16)] + (np.interp(r, [0] + ks, [0.0] + vp) if r else 0.0)

    B = Q.q12(); x4, t4 = B.nap("xlsr", 4), B.nap("tv", 4); mi = t4["micro"]
    R4 = [B.cau_hinh(x4, t4, 0, l) for l in range(len(x4["laps"]))]
    nen = float(np.mean([np.mean([r[i]["nen"]["S-b"] for i in x4["files"]]) for r in R4]))
    V0 = Q.ld(os.path.join(Q.C.OOF_DIR, "vft4v.pkl")); VS = Q.ld(os.path.join(Q.C.OOF_DIR, "m01_nen_vi_vft4v.pkl"))
    cp = lambda nm, n: B.chiphi(mi, nm, n, 0)  # noqa: E731
    out = {}
    for nm, fil in Q.POP:
        a, b = [], []
        for lang, st in (("vi", "natvi"), ("en", "naten")):
            if not fil(dict(lang=lang, that=True)) and not fil(dict(lang=lang, that=False)):
                continue
            for e in json.load(open(f"{B.K}/data_labels/v6/{st}/manifest.json", encoding="utf-8")):
                m = e["meta"]; i = e["id"]
                if e["cfg"] != "goc" or m.get("source") == "vss" or m.get("lockbox") or i not in V0 or i not in VS:
                    continue
                q = dict(lang=lang, that=not m.get("level2"))
                if not fil(q) or lang != "vi":
                    continue
                c0 = np.asarray(V0[i])[:, 0]; c1 = np.asarray(VS[i])[:, 1]
                D = B.dinh(c0); ng = int((c0[D] >= Q.G).sum()); nx = len(B.dinh(c1, 0.1)); d = len(c0) * 0.02
                a.append((3 * cp("a1", ng) + 3 * cp("zf", ng) + cp("zf", nx)) / d)   # C4 nhu q14 (tai lap)
                b.append((par3(ng) + cp("zf", nx)) / d)                              # C4-par
        if a:
            out[nm] = dict(c4=(nen + np.mean(a), nen + np.percentile(a, 90)), c4par=(nen + np.mean(b), nen + np.percentile(b, 90)), N=len(a))
            print(f"{nm}: C4 {out[nm]['c4'][0]:.4f} ({out[nm]['c4'][1]:.4f}) -> C4-par {out[nm]['c4par'][0]:.4f} ({out[nm]['c4par'][1]:.4f}), N {len(a)}")
    print("seq/par theo n:", " ".join(f"{k}:x{s / p:.2f}" for k, s, p in zip(ks, vs, vp)), "· maxdiff", f"{R['maxdiff']:.2e}")
    json.dump(out, open(os.path.join(OUT, "rtf.json"), "w"), indent=1)


if __name__ == "__main__":
    {"do": lambda: do(int(sys.argv[2]) if len(sys.argv) > 2 else 5), "rtf": rtf}[sys.argv[1]]()
