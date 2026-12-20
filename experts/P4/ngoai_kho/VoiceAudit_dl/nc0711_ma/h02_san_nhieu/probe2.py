# -*- coding: utf-8 -*-
"""h02 tham do 2: 'lo trong nen' (fade-out/fade-in trong khoang lang) + lien tuc nen tren bo mo phong p4_suatay_mophong /
p4_khacnguoi_mophong / p4_xoakhop_mophong, so voi verify_v1 o nguong theo tep (xap xi ngansach3: p99,5 max diem tep that
nguyen_ban goc cung ngon ngu, gop fold). Am = moi khoang lang cua 300 tep that / ngon ngu (cung seed voi probe.py)."""
import os, sys, pickle, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "probe.py")).read()
exec(src[:src.index("rows = []")])           # chi lay ham cua probe.py (khong chay phan chinh)


def extra(x, c, s0, s1, W=0.15):
    """do rong cho trung (ms, RMS 2,5 ms < trung vi - 15 dB, lien tuc qua diem thap nhat +-12 ms) va chuoi so 0 dai nhat +-20 ms (ms)."""
    w = int(W * SR); lo, hi = max(s0, c - w), min(s1, c + w)
    seg = x[lo:hi]; k = c - lo
    r = 20 * np.log10(np.sqrt(np.convolve(seg ** 2, np.ones(40) / 40, "same") + 1e-14))
    med = np.median(r)
    a, b = max(0, k - 192), min(len(r), k + 192)
    m = a + int(np.argmin(r[a:b])); low = r < med - 15
    if not low[m]:
        wid = 0.0
    else:
        i = m; j = m
        while i > 0 and low[i - 1]: i -= 1
        while j < len(r) - 1 and low[j + 1]: j += 1
        wid = (j - i + 1) / SR * 1000
    z = np.abs(x[max(0, c - 320):c + 320]) < 1.0 / 32768
    run = 0; best = 0
    for v in z:
        run = run + 1 if v else 0; best = max(best, run)
    return wid, best / SR * 1000


def score(f, e):
    """luat khong hoc: diem 'lo trong nen' = -dip neu cho trung hep (< 40 ms) va khong co chuoi so 0 > 1 ms, nguoc lai 0."""
    dip = f[FN.index("dip")]
    return -dip if (e[0] < 40 and e[1] < 1.0) else 0.0


man = {b: json.load(open(f"{BASE}/data_labels/v6/{b}/manifest.json")) for b in ("natvi", "naten", "p4_suatay_mophong", "p4_khacnguoi_mophong", "p4_xoakhop_mophong")}
V = pickle.load(open(f"{BASE}/experts/P4/verify_v1/oof_verify_v1.pkl", "rb"))
thv = {}
for b, lang in (("natvi", "vi"), ("naten", "en")):
    ids = [r["id"] for r in man[b] if r["kind"] == "nguyen_ban" and r["cfg"] == "goc" and r["id"] in V]
    thv[lang] = [float(np.quantile([float(np.asarray(V[i][:, ch], float).max()) for i in ids], 0.995)) for ch in (0, 1)]
print("nguong verify_v1 xap xi (ghep, xoa):", {k: [round(v, 3) for v in t] for k, t in thv.items()})

neg = {"vi": [], "en": []}
for b, lang in (("natvi", "vi"), ("naten", "en")):
    nb = [r for r in man[b] if r["kind"] == "nguyen_ban" and r["cfg"] == "goc"]
    for r in [nb[k] for k in np.random.default_rng(0).permutation(len(nb))[:300]]:
        x = load(r["wav"]); Ps, _ = pauses(x); best = 0.0; n = 0
        for s0, s1 in Ps:
            c = minpt(x, s0, s1)
            if c is None:
                continue
            f = feats(x, c, s0, s1)
            if f is None:
                continue
            best = max(best, score(f, extra(x, c, s0, s1))); n += 1
        neg[lang].append((r["meta"]["source"], best, n))
th = {l: float(np.quantile([v[1] for v in neg[l]], 0.995)) for l in neg}
th5 = {l: float(np.quantile([v[1] for v in neg[l]], 0.95)) for l in neg}
print("nguong 'lo trong nen' theo tep p99.5:", {l: round(v, 1) for l, v in th.items()}, " p95:", {l: round(v, 1) for l, v in th5.items()})
print("tep that co diem > 0:", {l: f"{np.mean([v[1] > 0 for v in neg[l]]):.0%}" for l in neg})

OO = {b: pickle.load(open(f"{BASE}/experts/P4/oof/fcombo_{b}.pkl", "rb")) for b in ("p4_suatay_mophong", "p4_khacnguoi_mophong", "p4_xoakhop_mophong")}
res = {}
for b in ("p4_suatay_mophong", "p4_khacnguoi_mophong", "p4_xoakhop_mophong"):
    for r in man[b]:
        lang = r["meta"]["lang"]; x = load(r["wav"]); Ps, _ = pauses(x)
        for e in r["meta"]["edits"]:
            js = [(e["joint"], 1)] if e.get("sub") == "cat_bo" else [(e["start"], 0), (e["end"], 0)]
            for t, ch in js:
                c = int(t * SR)
                k = int(t / 0.02); col = np.asarray(OO[b][r["id"]][:, ch], float) if r["id"] in OO[b] else None
                v1 = bool(col is not None and col[max(0, k - 25):k + 26].max() > thv[lang][ch])
                pz = find_pause(Ps, c); s = None
                if pz is not None:
                    f = feats(x, c, min(pz[0], c - 1), max(pz[1], c + 1))
                    if f is not None:
                        s = score(f, extra(x, c, min(pz[0], c - 1), max(pz[1], c + 1)))
                res.setdefault((b, r["kind"], lang), []).append((v1, s))
print("\nbo / loai / ngon ngu: n moc | trong lang | v1 bat (moi moc) | 'lo nen' bat @p99.5 theo tep | them ca v1 bo sot | @p95")
for k in sorted(res):
    L = res[k]; n = len(L); inl = [z for z in L if z[1] is not None]
    v1 = sum(z[0] for z in L); lang = k[2]
    hit = [z for z in inl if z[1] > th[lang]]; hit5 = [z for z in inl if z[1] > th5[lang]]
    print(f"{k[0]:22s} {k[1]:10s} {lang}: {n:4d} | {len(inl):4d} ({len(inl) / n:.0%}) | {v1:4d} ({v1 / n:.0%}) | {len(hit):4d} | +{sum(not z[0] for z in hit):3d} | {len(hit5):4d} (+{sum(not z[0] for z in hit5)})")
