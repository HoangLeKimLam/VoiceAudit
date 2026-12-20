"""Tham do B: lech luoi AAC-44,1k tai moi noi that (natvi vss / naten voxp, cfg goc) vs vi tri ngau nhien tren tep nguyen_ban."""
import ast, json, os, sys, time, numpy as np, soundfile as sf
from sklearn.metrics import roc_auc_score
from grid import curve, resample_poly
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm/"
N, U, D, FS = 1024, 441, 160, 44100
W, G = 1.5, 0.06                                   # cua so moi phia (s), bo +-60 ms quanh moi
rng = np.random.default_rng(0)
PLAN = {("natvi", "vss"): {"xoa_loi": 12, "xoa_loi_ky": 8, "ghep_thay": 6, "ghep_chen": 4, "nguyen_ban": 18},
        ("naten", "voxp"): {"xoa_loi": 8, "ghep_thay": 4, "nguyen_ban": 10}}

def side(y, a, b):
    """S(phi) tren y[a:b] (chi so mien 44,1k), tra ve S theo pha TUYET DOI."""
    a = max(0, int(a)); b = min(len(y), int(b))
    if b - a < 2 * N + 4 * N: return None
    S = curve(y[a:b], FS, N, "kbd", 200, 4000)
    return np.roll(S, a % N)                       # S_abs[(a + phi) % N] = S_loc[phi]

def stat(S):
    med = np.median(S); mad = 1.4826 * np.median(np.abs(S - med)) + 1e-9
    return (S - med) / mad                         # am = thua hon

def score(y, t):
    c = t * FS
    L, R = side(y, c - (W + G) * FS, c - G * FS), side(y, c + G * FS, c + (W + G) * FS)
    if L is None or R is None: return None
    zl, zr = stat(L), stat(R)
    pl, pr = int(np.argmin(zl)), int(np.argmin(zr))
    d = abs(pl - pr) % N; d = min(d, N - d)
    cr = zr[pl] - zr.min(); cl = zl[pr] - zl.min()          # lech pha nhin tu moi phia (don vi MAD)
    return dict(zl=float(-zl.min()), zr=float(-zr.min()), d=int(d), s=float(min(cr, cl)))

rows = []; t0 = time.time()
for (bo, src), want in PLAN.items():
    m = json.load(open(f"{BASE}data_labels/v6/{bo}/manifest.json"))
    pools = {k: [] for k in want}
    for e in m:
        me = e["meta"] if isinstance(e["meta"], dict) else ast.literal_eval(e["meta"])
        if e["cfg"] != "goc" or me.get("source") != src or e["kind"] not in want or me.get("lockbox"): continue
        w = os.path.normpath(os.path.join(BASE, "data_labels/realistic_v4", e["wav"]))
        if os.path.exists(w): pools[e["kind"]].append((e["id"], w, me))
    for k, n in want.items():
        for j in rng.permutation(len(pools[k]))[:n]:
            i, w, me = pools[k][j]
            x = sf.read(w, dtype="float32")[0]; y = resample_poly(x, U, D); dur = len(x) / 16000
            if k == "nguyen_ban":
                ts = [rng.uniform(W + G, dur - W - G)] if dur > 2 * (W + G) + 0.2 else []
            elif k.startswith("xoa"):
                ts = [ed["joint"] for ed in me["edits"] if "joint" in ed]
            else:
                ts = [v for ed in me["edits"] for v in (ed.get("start"), ed.get("end")) if v is not None]
            for t in ts:
                r = score(y, t)
                if r: rows.append(dict(src=src, kind=k, id=i, t=float(t), **r))
    print(src, "xong", round(time.time() - t0), "s", flush=True)
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "joints.json"), "w"))
for src in ("vss", "voxp"):
    R = [r for r in rows if r["src"] == src]
    neg = [r["s"] for r in R if r["kind"] == "nguyen_ban"]
    for k in sorted({r["kind"] for r in R} - {"nguyen_ban"}):
        pos = [r["s"] for r in R if r["kind"] == k]
        both = [r for r in R if r["kind"] == k and min(r["zl"], r["zr"]) >= 4]
        auc = roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg)
        print(f"{src} {k:12s} n={len(pos):3d} AUC={auc:.3f}  ca2phia_z>=4: {len(both)}/{len(pos)} lech(d>2) {sum(r['d'] > 2 for r in both)}")
    nb = [r for r in R if r["kind"] == "nguyen_ban"]; nbb = [r for r in nb if min(r["zl"], r["zr"]) >= 4]
    print(f"{src} nguyen_ban   n={len(nb):3d}  ca2phia_z>=4: {len(nbb)}/{len(nb)} lech(d>2) {sum(r['d'] > 2 for r in nbb)}  s p50/p95/max {np.percentile(neg, [50, 95, 100]).round(1)}")
