import runpy, io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('code/ana.py')
seam, neg, auc = g['seam'], g['neg'], g['auc']
rng = np.random.default_rng(1); ids = sorted({r['id'] for r in seam})
for s in ['r2', 'dq', 'sup', 'flux', 'f1']:
    b = []
    for _ in range(500):   # bootstrap theo tep sua (moi noi) va mau lai bien VAD
        pick = set(rng.choice(ids, len(ids)))
        P = [r[s] for r in seam if r['id'] in pick]; N = [neg[k][s] for k in rng.integers(0, len(neg), len(neg))]
        b.append(auc(P, N))
    print(s, np.round(np.percentile(b, [2.5, 50, 97.5]), 3))
