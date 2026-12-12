# -*- coding: utf-8 -*-
"""05/12 i8du (CHAY TRONG CAY VA_i8du): LoRA «bg» cot ghep (ft_ben, 3 seed) CHAM LAI tren bang ghep MOI (ssl_ghep tam.pkl dung tren dinh TR3
cua nen int8 du tep) bang mo hinh fold CO SAN (khong hoc lai) — y het phan OOF «sach» cua ft_ben.hoc (khoi 0, ban sach):
  cl    : (CPU) doan am SACH cho moi hang bang ghep, dung nhu ft_ben._tang_tep (doc [s0 - PRE, s0 + L + POST), cat [o, o + L), int16;
          s0 / p = ft_ben.dat_s0(T, 1)) -> cache/n1116_ft_ben/cl_ghep.npy      (thay «tang --bang ghep»: ban tang cuong chi dung khi HOC)
  (roi: ft_ben.py cache --src cl_ghep (GPU) -> f12_cl_ghep.npy)
  cham  : (GPU) seed 0 = n1116_ft_ben/m_bg_f{f}.pt, seed 1 / 2 = n1117_ket_hop/m_bg_s{1,2}_f{f}.pt; hang fold f cham bang mo hinh fold f
          (head(cua_so(chay_tren(hs12), p)), autocast fp16, lo 64 nhu ft_ben.oof) -> n1116_ft_ben/oof_ft_bg.npy, n1117_ket_hop/oof_ft_bg_s{1,2}.npy
  python experts/P4/n1205/i8du/bg_sach.py cl|cham"""
from __future__ import annotations

import argparse
import pickle
import os
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ft_ben"))
import ft_ben as FB  # noqa: E402

CDK = os.path.join(FB.C.P4, "cache", "n1117_ket_hop")
SEEDS = {"bg": FB.CD, "bg_s1": CDK, "bg_s2": CDK}


def _doc(arg):
    import soundfile as sf
    w, ks, s0s = arg; n = sf.info(w).frames; out = []
    for k, s0 in zip(ks, s0s):
        a0, b0 = max(int(s0) - FB.PRE, 0), min(int(s0) + FB.L + FB.POST, n)
        x, sr = sf.read(w, start=a0, stop=b0, dtype="float32", always_2d=True); x = x.mean(1); assert sr == FB.SR
        o = int(s0) - a0; z = x[o:o + FB.L]; out.append((int(k), FB.i16(np.pad(z, (0, max(0, FB.L - len(z)))))))
    return out


def cl(a) -> None:
    from multiprocessing import Pool
    T = FB.bang("ghep"); N = len(T["id"]); by = {}
    for k in range(N):
        by.setdefault(T["wav"][k], []).append(k)
    p = os.path.join(FB.CD, "cl_ghep.npy"); assert not os.path.islink(p)
    z = np.lib.format.open_memmap(p + ".tmp", "w+", np.int16, (N, FB.L)); t0 = time.time(); n = 0
    with Pool(a.jobs) as pool:
        for res in pool.imap_unordered(_doc, [(w, ks, T["s0"][ks]) for w, ks in by.items()], chunksize=8):
            for k, x in res:
                z[k] = x
            n += len(res)
    z.flush(); del z; os.replace(p + ".tmp", p)
    print(f"cl_ghep: {N} hang ({n} da doc), {len(by)} tep, {time.time() - t0:.0f}s -> {p}", flush=True)


def cham(a) -> None:
    import torch
    torch.set_num_threads(2); dev = "cuda"
    T = FB.bang("ghep"); N = len(T["id"]); P, fold = T["p"], T["fold"]
    F12 = np.load(os.path.join(FB.CD, "f12_cl_ghep.npy")); assert len(F12) == N, (F12.shape, N)
    layers, head = FB.F.mo_hinh(dev, torch.float16); W = FB.F.trainable(layers, head); layers.eval(); head.eval()
    for tag, cd in SEEDS.items():
        o = np.full(N, np.nan, np.float32); t0 = time.time()
        for f in range(5):
            S = torch.load(os.path.join(cd, f"m_{tag}_f{f}.pt"), map_location=dev); assert set(S) == set(W), tag
            for k, v in S.items():
                W[k].data.copy_(v)
            te = np.where(fold == f)[0]
            with torch.no_grad(), torch.autocast(dev, torch.float16):
                for s in range(0, len(te), 64):
                    b = te[s:s + 64]; x = torch.from_numpy(np.asarray(F12[b])).to(dev).float()
                    o[b] = head(FB.F.cua_so(FB.F.chay_tren(layers, x), P[b]).float()).float().cpu().numpy()
        assert not np.isnan(o).any(), f"{tag}: thieu hang"
        p = os.path.join(cd, f"oof_ft_{tag}.npy"); assert not os.path.islink(p)
        np.save(p + ".tmp.npy", o); os.replace(p + ".tmp.npy", p)
        print(f"cham {tag}: {N} hang, {time.time() - t0:.0f}s, logit TB {np.mean(o):.3f} -> {p}; VRAM dinh {torch.cuda.max_memory_allocated() >> 20} MiB", flush=True)
        # kiem tai lap (KHO GOC, chi doc): hang cung chi so + id + tc + fold voi bang ghep CU -> cung s0 (dat_s0 seed 1) -> phai trung OOF cu
        gcd = os.path.dirname(os.path.realpath(os.path.join(FB.CD, "m_bg_f0.pt"))); gc = os.path.dirname(gcd)
        G = pickle.load(open(os.path.join(gc, "n1116_ssl_ghep", "tam.pkl"), "rb")); m = min(N, len(G["id"]))
        same = np.where((G["id"][:m] == T["id"][:m]) & np.isclose(G["tc"][:m], T["tc"][:m]) & (G["fold"][:m] == fold[:m]))[0]
        old = np.load(os.path.join(gcd if tag == "bg" else os.path.join(gc, "n1117_ket_hop"), f"oof_ft_{tag}.npy"))
        d = np.abs(o[same] - old[same]) if len(same) else np.zeros(1)
        print(f"  kiem {tag}: trung {len(same)} / moi {N} / cu {len(G['id'])}; max|Δ| {d.max():.4f} p99 {np.percentile(d, 99):.4f} trung vi {np.median(d):.5f}", flush=True)
        assert np.percentile(d, 99) < 0.05, f"{tag}: KHONG tai lap duoc OOF cu tren hang trung -> dung lai"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cl", "cham"]); ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args(); {"cl": cl, "cham": cham}[a.cmd](a)
