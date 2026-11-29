# -*- coding: utf-8 -*-
"""TR (CONTEXT #292): mau am «tieng dot ngot tu nhien» (ho / cham micro / va dap) — loai bao nham cua vsasv_0179 (cu no dai rong ~0,15 s).
Tren tep THAT vi ngoai (p4_hn_vi, khac nguoi natvi -> khong ro ri fold): chen 1-2 doan ngan 0,08-0,35 s co he so dinh cao lay tu MUSAN noise
(data/musan_noise, CC BY 4.0) vao vi tri ngau nhien giua loi, muc +0..+12 dB so RMS loi quanh do, fade 5 ms; cua so fbank 2 s TAI cho chen, nhan
y = 0, yx = 0 (khong co sua). Ghi bo cuc n1113_x1_cao de zc.py dung qua HN_XC.
  python experts/P4/n1115/hn/tr_fb.py --ra experts/P4/cache/n1115_tr_zip --n 2500"""
import argparse, glob, json, os, sys
import numpy as np, soundfile as sf
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
from experts.P4 import common as C
from experts.P4.n1111.m01_nen_vi import a2z as AZ

def doan_nho(rng, kho):
    for _ in range(50):
        x = kho[rng.integers(len(kho))]; L = int(rng.uniform(0.08, 0.35) * 16000)
        if len(x) <= L: continue
        s = rng.integers(len(x) - L); y = x[s:s + L].astype(np.float32)
        r = np.sqrt((y ** 2).mean()) + 1e-8
        if np.abs(y).max() / r >= 4.0 and r > 1e-3: return y / r          # he so dinh cao = dot ngot
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ra", required=True); ap.add_argument("--n", type=int, default=2500); a = ap.parse_args()
    os.makedirs(a.ra, exist_ok=True); rng = np.random.default_rng(0)
    kho = []
    for f in sorted(glob.glob(os.path.join(KHO, "data", "musan_noise", "**", "*.wav"), recursive=True)):
        x, sr = sf.read(f, dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
        if sr == 16000: kho.append(x)
    recs = [r for r in json.load(open(os.path.join(KHO, "data_labels", "v6", "p4_hn_vi", "manifest.json")))]
    F, K, meta = [], [], []
    while len(meta) < a.n:
        r = recs[rng.integers(len(recs))]; x = AZ.A1.doc_wav(os.path.normpath(os.path.join(C.D.V4, r["wav"]))).astype(np.float32)
        if len(x) < 4 * 16000: continue
        y = doan_nho(rng, kho)
        if y is None: continue
        t = int(rng.uniform(1.2, len(x) / 16000 - 1.2) * 16000); L = len(y)
        loc = x[max(0, t - 8000):t + 8000]; rl = np.sqrt((loc ** 2).mean()) + 1e-6
        g = rl * 10 ** (rng.uniform(0, 12) / 20); w = np.ones(L, np.float32); k = min(80, L // 4); w[:k] = np.linspace(0, 1, k); w[-k:] = np.linspace(1, 0, k)
        z = x.copy(); z[t:t + L] += y[: len(z[t:t + L])] * g * w[: len(z[t:t + L])]; z = np.clip(z, -1, 1)
        fr = int(round((t + L / 2) / 16000 / C.DT)); W, st, kk = AZ.cua_so(len(z), np.array([fr]))
        if W != AZ.L: continue
        Fb = AZ.fbank([z[s:s + W] for s in st]); o = np.zeros((1, 200, 80), np.float16); o[:, : Fb.shape[1]] = Fb[:, :200]
        F.append(o); K.append(AZ.k_ra(kk)); meta.append({"id": r["id"], "t": t / 16000, "dai": L / 16000})
    n = len(meta)
    np.save(os.path.join(a.ra, "fb_c.npy"), np.concatenate(F)); np.save(os.path.join(a.ra, "kz_c.npy"), np.concatenate(K))
    np.savez(os.path.join(a.ra, "lab_c.npz"), y=np.zeros(n, np.int8), yx=np.zeros(n, np.int8)); json.dump(meta, open(os.path.join(a.ra, "meta_c.json"), "w"))
    print(f"TR: {n} cua so am (tieng dot ngot chen vao tep that vi ngoai), {len(kho)} tep MUSAN noise -> {a.ra}")

if __name__ == "__main__":
    main()
