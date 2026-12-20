# -*- coding: utf-8 -*-
"""h02 tham do 3: do ben cua luat 'lo trong nen' (probe2) duoi on / vang / bang hep, nguong tinh lai tren tep that da qua cung bien doi."""
import os, sys, json, pickle
import numpy as np
from scipy.signal import resample_poly, fftconvolve
HERE = os.path.dirname(os.path.abspath(__file__))
s2 = open(os.path.join(HERE, "probe2.py")).read()
exec(s2[:s2.index("man = {b:")])
g = np.random.default_rng(7)
_h = g.standard_normal(int(0.4 * SR)) * np.exp(-6.9 * np.arange(int(0.4 * SR)) / (0.3 * SR)); _h[0] = 3.0; _h /= np.linalg.norm(_h)


def tf(x, kind, seed):
    r = np.random.default_rng(seed)
    if kind == "goc":
        return x
    if kind == "on30":                                   # on hong (pink xap xi) SNR 30 dB so voi RMS tep
        n = np.cumsum(r.standard_normal(len(x))); n -= np.convolve(n, np.ones(400) / 400, "same"); n /= n.std() + 1e-12
        return x + n * np.sqrt(np.mean(x ** 2)) * 10 ** (-30 / 20)
    if kind == "vang03":
        y = fftconvolve(x, _h)[:len(x)]; return y * (np.std(x) / (np.std(y) + 1e-12))
    if kind == "bang8k":
        return resample_poly(resample_poly(x, 1, 2), 2, 1)[:len(x)]


def file_max(x):
    Ps, _ = pauses(x); best = 0.0
    for s0, s1 in Ps:
        c = minpt(x, s0, s1)
        if c is None:
            continue
        f = feats(x, c, s0, s1)
        if f is not None:
            best = max(best, score(f, extra(x, c, s0, s1)))
    return best


man = {b: json.load(open(f"{BASE}/data_labels/v6/{b}/manifest.json")) for b in ("natvi", "naten", "p4_suatay_mophong")}
K = ("goc", "on30", "vang03", "bang8k")
th = {}
for b, lang in (("natvi", "vi"), ("naten", "en")):
    nb = [r for r in man[b] if r["kind"] == "nguyen_ban" and r["cfg"] == "goc"]
    sel = [nb[k] for k in np.random.default_rng(0).permutation(len(nb))[:150]]
    X = [load(r["wav"]) for r in sel]
    for k in K:
        th[(lang, k)] = float(np.quantile([file_max(tf(x, k, i)) for i, x in enumerate(X)], 0.995))
print("nguong p99.5 theo tep (150 tep/ngon ngu):", {f"{a}/{b}": round(v, 1) for (a, b), v in th.items()})
out = {}
for r in man["p4_suatay_mophong"]:
    lang = r["meta"]["lang"]; x0 = load(r["wav"])
    for k in K:
        x = tf(x0, k, 1000 + hash(r["id"]) % 1000); Ps, _ = pauses(x)
        for e in r["meta"]["edits"]:
            js = [e["joint"]] if e.get("sub") == "cat_bo" else [e["start"], e["end"]]
            for t in js:
                c = int(t * SR); pz = find_pause(Ps, c); s = 0.0
                if pz is not None:
                    f = feats(x, c, min(pz[0], c - 1), max(pz[1], c + 1))
                    if f is not None:
                        s = score(f, extra(x, c, min(pz[0], c - 1), max(pz[1], c + 1)))
                out.setdefault((lang, k), []).append(s > th[(lang, k)])
for (lang, k), v in sorted(out.items()):
    print(f"{lang} {k:7s}: bat {sum(v):3d}/{len(v)} moc = {np.mean(v):.1%}")
