# -*- coding: utf-8 -*-
"""h03 tham do A (mo phong): xoa kieu nguoi (cat o diem nang luong thap nhat cua khoang lang) tren tep nguyen_ban natvi/naten,
3 bien the: D kho (khong vang), B vang TRUOC khi cat (phong that, roi sua), A vang SAU khi cat (kieu p4_dieukien).
Doi chung: diem min cua cac khoang lang khac trong cung tep (khong bi cat). Chi CPU, ghi vao scratchpad."""
import json, os, sys, pickle, time
import numpy as np, soundfile as sf
from scipy.signal import fftconvolve
sys.path.insert(0, os.path.dirname(__file__))
from feat import env, file_stats, point_feats, gaps, NAMES, SR

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)
bank = np.load(os.path.join(BASE, "experts/P4/cache/rir_bank.npz"), allow_pickle=True)
H, RT = bank["h"], bank["rt"]

files = []
for s, srcs in (("natvi", ("celeb", "vox")), ("naten", ("voxp", "edacc", "ami"))):
    m = json.load(open(os.path.join(BASE, "data_labels/v6", s, "manifest.json")))
    c = [e for e in m if e["cfg"] == "goc" and e["kind"] == "nguyen_ban" and e["meta"]["source"] in srcs and not e["meta"].get("lockbox")]
    rng.shuffle(c)
    files += [(s, e) for e in c[:110]]


def cut(x, a, b, muot):
    ia, ib = int(round(a * SR)), int(round(b * SR))
    L, R = x[:ia].copy(), x[ib:].copy()
    if muot:
        n = min(int(0.010 * SR), len(L), len(R))
        L[-n:] *= np.linspace(1, 0, n); R[:n] *= np.linspace(0, 1, n)
    return np.concatenate([L, R])


def rev(x, h):
    y = fftconvolve(x, h)[:len(x)]
    return (y * np.sqrt(np.mean(x ** 2) / (np.mean(y ** 2) + 1e-12))).astype(np.float32)


rows = []   # (variant, file, label, rt, muot, feats)
t0 = time.time()
for s, e in files:
    x, sr = sf.read(os.path.normpath(os.path.join(V4, e["wav"])), dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    if sr != SR or len(x) < 4 * SR: continue
    E, bb, tc = env(x)
    G = [g for g in gaps(bb, tc) if 0.3 < g[2] < len(x) / SR - 0.3]
    if len(G) < 4: continue
    # chon cap (i, j): 0,4 - 2,5 s
    pairs = [(i, j) for i in range(len(G)) for j in range(i + 1, len(G)) if 0.4 <= G[j][2] - G[i][2] <= 2.5]
    if not pairs: continue
    pairs = [(i, j) for i, j in pairs if G[j][1] < len(x) / SR - 0.4]
    if not pairs: continue
    i, j = pairs[rng.integers(len(pairs))]
    k = rng.integers(len(H)); h = H[k].astype(np.float32); rt = float(RT[k])
    muot = bool(rng.random() < 0.5)
    xr = rev(x, h)
    Er, bbr, tcr = env(xr)
    # min tren ban vang trong cua so [t0, t1 + 30 ms] cua khoang lang (nguoi nhin dang song da vang)
    def rmin(g):
        sel = (tcr >= g[0]) & (tcr <= g[1] + 0.03)
        return float(tcr[sel][np.argmin(bbr[sel])]) if sel.any() else g[2]
    variants = {}
    a, b = G[i][2], G[j][2]
    variants["D"] = (cut(x, a, b, muot), a, b, [g[2] for g in G])
    ar, br = rmin(G[i]), rmin(G[j])
    variants["B"] = (cut(xr, ar, br, muot), ar, br, [rmin(g) for g in G])
    variants["A"] = (rev(cut(x, a, b, muot), h), a, b, [g[2] for g in G])
    for v, (y, a_, b_, mins) in variants.items():
        Ey, bby, tcy = env(y); st = file_stats(Ey, bby)
        rows.append((v, e["id"], 1, rt, muot, point_feats(Ey, bby, tcy, st, a_)))
        for q, tm in enumerate(mins):
            if q in (i, j): continue
            if a_ - 0.3 < tm < b_ + 0.3: continue      # trong vung bi xoa / sat moc
            tt = tm if tm < a_ else tm - (b_ - a_)
            if 0.15 < tt < len(y) / SR - 0.15:
                rows.append((v, e["id"], 0, rt, muot, point_feats(Ey, bby, tcy, st, tt)))
print("files", len(files), "rows", len(rows), "s", round(time.time() - t0, 1))
pickle.dump(rows, open(os.path.join(OUT, "sim_rows.pkl"), "wb"))
