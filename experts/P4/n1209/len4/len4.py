# -*- coding: utf-8 -*-
"""09/12 LEN4 (CONTEXT #554): LEN2 + mo hinh TROI luoi. Tep that: luoi doi pha tung buoc nho (MP3 48k: 4 mau; AAC: 1-10 mau) = troi dong ho,
khong phai cat. Viterbi cho phep troi |d| <= D mau / khung voi gia MU; chi buoc nhay |d| > D (vong tron) la «doi luoi» (gia lambda).
Moi thu khac = len2 (vit / giu bi thay, cham / tt_ dung nguyen).
  that --lg vi           : phan bo lambda* tep that (khong nhan sua)
  cham | tt --lg vi --ten len4v"""
import os, sys
import numpy as np
from scipy.ndimage import maximum_filter1d
sys.argv, ARGV = sys.argv[:1], sys.argv
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1209/len2")
import len2 as L  # noqa: E402
D, MU = 12, 3.0


def cd(a, b, N):
    d = np.abs(a - b) % N; return np.minimum(d, N - d)


def vit(u, lam):
    N, n = u.shape; V = u[:, 0].astype(np.float64); H = np.empty((n, N)); code = np.zeros((n, N), np.int8); bp = np.zeros(n, np.int64)
    for t in range(1, n):
        H[t - 1] = V; M = maximum_filter1d(V, 2 * D + 1, mode="wrap") - MU; b = int(np.argmax(V)); J = V[b] - lam
        c = np.where(V >= M, 0, 1); W = np.maximum(V, M); c = np.where(W >= J, c, 2); W = np.maximum(W, J)
        code[t] = c; bp[t] = b; V = W + u[:, t]
    o = int(np.argmax(V)); path = np.empty(n, np.int64); ks = np.arange(-D, D + 1)
    for t in range(n - 1, -1, -1):
        path[t] = o
        if t == 0:
            break
        if code[t, o] == 1:
            o = int((o + ks[np.argmax(H[t - 1][(o + ks) % N])]) % N)
        elif code[t, o] == 2:
            o = int(bp[t])
    return path


def giu(u, path):
    N = u.shape[0]; cp = np.flatnonzero(cd(path[1:], path[:-1], N) > D) + 1; seg = np.split(np.arange(len(path)), cp)
    return seg, [int(path[s[0]]) for s in seg], [False] + [True] * (len(seg) - 1)


L.vit, L.giu = vit, giu


def that(a):
    import pickle
    from experts.P4 import common as C
    it = C.items_nat(); Q = pickle.load(open(os.path.join(L.CD, f"q_{a.lg}.pkl"), "rb"))
    ls = {i: (L.lam_sao(Q[i][1].astype(np.float64)) if Q[i][0] >= L.G0 else 0.0) for i in Q if it[i]["real"]}
    v = np.array(list(ls.values())); print(f"{a.lg} that {len(v)}; D {D} MU {MU}; " + ", ".join(f">{q}: {(v > q).sum()}" for q in (5, 10, 20, 40, 80)))
    print("top", [(i, round(x, 1)) for i, x in sorted(ls.items(), key=lambda x: -x[1])[:8]])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["that", "cham", "tt"]); ap.add_argument("--dev", default="cuda"); ap.add_argument("--ten", default="len4v")
    ap.add_argument("--lg", default="vi"); ap.add_argument("--D", type=int, default=12); a = ap.parse_args(ARGV[1:]); a.kappa = None; L.LG, D = a.lg, a.D
    {"that": that, "cham": L.cham, "tt": L.tt_}[a.cmd](a)
