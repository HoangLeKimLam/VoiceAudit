# -*- coding: utf-8 -*-
"""h02 tham do: tinh lien tuc tieng nen (room tone) qua moi cat nam trong khoang lang.
Am = diem nang luong thap nhat cua khoang lang tu nhien (tep nguyen_ban goc). Duong = moc xoa that (natvi/naten xoa_loi*,
p4_xoakhop_mophong) nam trong khoang lang + bo tu sinh (cat o diem thap nhat cua 2 khoang lang, 4 kieu noi; chen tu ban ghi khac).
Chi CPU, chi doc kho, chi ghi scratchpad.  python probe.py [n_per_lang]"""
import json, os, sys, pickle, time
import numpy as np
import soundfile as sf
from scipy.signal import lfilter, welch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
V4 = os.path.join(BASE, "data_labels/realistic_v4")
OUT = os.path.dirname(os.path.abspath(__file__))
SR = 16000
rng = np.random.default_rng(0)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def load(rel):
    x, sr = sf.read(os.path.normpath(os.path.join(V4, rel)), dtype="float64")
    x = x.mean(1) if x.ndim > 1 else x
    assert sr == SR
    return x


def edb(x, fr=160, hop=80):
    n = 1 + max(0, (len(x) - fr) // hop)
    idx = np.arange(fr)[None] + hop * np.arange(n)[:, None]
    return 10 * np.log10((x[idx] ** 2).mean(1) + 1e-12)


def pauses(x):
    """[(s0, s1)] mau, khoang lang >= 80 ms: nang luong 10 ms < min(p10 + 6 dB, p95 - 25 dB)."""
    e = edb(x)
    th = min(np.percentile(e, 10) + 6, np.percentile(e, 95) - 25)
    low = np.r_[False, e < th, False]
    d = np.flatnonzero(np.diff(low.astype(int)))
    out = []
    for a, b in zip(d[::2], d[1::2]):
        if (b - a) * 80 >= 0.08 * SR:
            out.append((a * 80, (b - 1) * 80 + 160))
    return out, e


def minpt(x, s0, s1, side=480):
    """diem nang luong thap nhat (5 ms truot) trong khoang lang, chua >= 30 ms moi ben."""
    if s1 - s0 < 2 * side + 80:
        return None
    seg = x[s0:s1] ** 2
    m = np.convolve(seg, np.ones(80) / 80, "same")
    k = side + int(np.argmin(m[side:len(m) - side]))
    return s0 + k


def lpc(s, p=12):
    r = np.correlate(s, s, "full")[len(s) - 1:len(s) + p]
    if r[0] <= 0:
        return np.r_[1, np.zeros(p)]
    from scipy.linalg import solve_toeplitz
    try:
        a = solve_toeplitz(r[:p] + 1e-9 * r[0] * np.r_[1, np.zeros(p - 1)], -r[1:p + 1])
    except Exception:
        return np.r_[1, np.zeros(p)]
    return np.r_[1, a]


def hp(s, fc=3400):
    S = np.fft.rfft(s); f = np.fft.rfftfreq(len(s), 1 / SR); S[f < fc] = 0
    return np.fft.irfft(S, len(s))


def feats(x, c, s0, s1, W=0.15, g=0.012):
    """dac trung tai mau c trong khoang lang [s0, s1). None neu moi ben < 30 ms sau khi bo vung moi +-g."""
    w, gg = int(W * SR), int(g * SR)
    L = x[max(s0, c - w):c - gg]; R = x[c + gg:min(s1, c + w)]
    n = min(len(L), len(R))
    if n < int(0.03 * SR):
        return None
    L, R = L[-n:], R[:n]                                  # cung do dai, sat moc
    db = lambda s: 10 * np.log10(np.mean(s ** 2) + 1e-12)          # noqa: E731
    lvl = db(L) - db(R)
    hb = db(hp(L)) - db(hp(R))
    nps = 128
    fL, PL = welch(L, SR, nperseg=nps); _, PR = welch(R, SR, nperseg=nps)
    band = (fL >= 100) & (fL <= 7500)
    K = max(1, 2 * n // nps - 1)
    dl = np.log10(PL[band] + 1e-14) - np.log10(PR[band] + 1e-14)
    dpsd = float(np.mean(np.abs(dl - dl.mean())) * np.sqrt(K))   # hinh dang pho (bo muc), chuan hoa theo so doan Welch
    flat = lambda P: np.exp(np.mean(np.log(P + 1e-14))) / (np.mean(P) + 1e-14)   # noqa: E731
    dflat = float(np.log(flat(PL[band]) / flat(PR[band])))
    aL, aR = lpc(L), lpc(R)
    eLL = np.mean(lfilter(aL, 1, L)[12:] ** 2); eLR = np.mean(lfilter(aL, 1, R)[12:] ** 2)
    eRR = np.mean(lfilter(aR, 1, R)[12:] ** 2); eRL = np.mean(lfilter(aR, 1, L)[12:] ** 2)
    dis = float(0.5 * (np.log((eLR + 1e-14) / (eRR + 1e-14)) + np.log((eRL + 1e-14) / (eLL + 1e-14))))   # IS-kieu, doi xung
    # vet moi (seam) trong khoang lang: gai du LPC, cho trung 2,5 ms
    a = lpc(np.r_[L, R])
    lo, hi = max(s0, c - w), min(s1, c + w)
    seg = x[lo:hi]; e = lfilter(a, 1, seg); k = c - lo
    sig = np.median(np.abs(np.r_[e[12:max(12, k - gg)], e[k + gg:]])) / 0.6745 + 1e-12
    spike = float(np.max(np.abs(e[max(0, k - 80):k + 80])) / sig)
    r = np.sqrt(np.convolve(seg ** 2, np.ones(40) / 40, "same") + 1e-14)
    dip = float(20 * np.log10(r[max(0, k - 240):k + 240].min() / np.median(r)))
    lv = db(np.r_[L, R])
    return [lvl, abs(lvl), hb, abs(hb), dpsd, abs(dflat), dis, spike, dip, lv, n / SR]


FN = ["lvl", "|lvl|", "hb", "|hb|", "dpsd", "|dflat|", "dIS", "spike", "dip", "nen_dB", "n_s"]


def vdisc(x, c):
    """dac trung gian doan mau cua verify_v1 (arm_verify.peak_feats: max|diff| +-10 ms / trung vi +-300 ms)."""
    d = np.abs(np.diff(x[max(0, c - int(0.3 * SR)):c + int(0.3 * SR)]))
    mid = len(d) // 2
    return float(d[max(0, mid - 160):mid + 160].max() / (np.median(d) + 1e-8)) if len(d) > 400 else 0.0


def find_pause(P, c, tol=320):
    for s0, s1 in P:
        if s0 - tol <= c <= s1 + tol:
            return s0, s1
    return None


rows = []          # (bo, nhan, lang, nhom, feats..., vdisc, vscore)
t0 = time.time()
man = {b: json.load(open(f"{BASE}/data_labels/v6/{b}/manifest.json")) for b in ("natvi", "naten", "p4_xoakhop_mophong")}
V = pickle.load(open(f"{BASE}/experts/P4/verify_v1/oof_verify_v1.pkl", "rb"))
VK = pickle.load(open(f"{BASE}/experts/P4/oof/fcombo_p4_xoakhop_mophong.pkl", "rb"))


def vs(o, i, tsec):
    if i not in o:
        return np.nan
    p = np.asarray(o[i][:, 1], float); k = int(tsec / 0.02)
    return float(p[max(0, k - 25):k + 26].max())


def add(bo, lab, lang, grp, x, c, P, vsc=np.nan):
    pz = find_pause(P, c)
    if pz is None:
        rows.append((bo, lab, lang, grp, None, vdisc(x, c), vsc)); return
    s0, s1 = pz
    f = feats(x, c, min(s0, c - 1), max(s1, c + 1))
    rows.append((bo, lab, lang, grp, f, vdisc(x, c), vsc))


for b, lang in (("natvi", "vi"), ("naten", "en")):
    M = man[b]
    nb = [r for r in M if r["kind"] == "nguyen_ban" and r["cfg"] == "goc"]
    sel = [nb[k] for k in rng.permutation(len(nb))[:N]]
    by_spk = {}
    for r in nb:
        by_spk.setdefault(r["meta"]["speaker"], []).append(r)
    for r in sel:
        x = load(r["wav"]); P, _ = pauses(x)
        src = r["meta"]["source"]
        for s0, s1 in P:                                   # am: khoang lang tu nhien
            c = minpt(x, s0, s1)
            if c is not None:
                add(f"am_{src}", 0, lang, r["id"], x, c, P, vs(V, r["id"], c / SR))
        mp = [(minpt(x, s0, s1), s0, s1) for s0, s1 in P]
        mp = [m for m in mp if m[0] is not None]
        if len(mp) >= 2:                                   # tu sinh: xoa tu diem thap nhat khoang lang A den cua B (0,3-4 s)
            pr = [(i, j) for i in range(len(mp)) for j in range(i + 1, len(mp)) if 0.3 * SR <= mp[j][0] - mp[i][0] <= 4 * SR]
            if pr:
                i, j = pr[rng.integers(len(pr))]
                a, bb = mp[i][0], mp[j][0]
                for kind in ("cung", "xf10", "fio10", "khop"):
                    if kind == "cung":
                        y = np.r_[x[:a], x[bb:]]; c = a
                    elif kind == "fio10":
                        m = 160; l = x[:a].copy(); rr = x[bb:].copy()
                        l[-m:] *= np.linspace(1, 0, m); rr[:m] *= np.linspace(0, 1, m); y = np.r_[l, rr]; c = a
                    else:
                        m = 160
                        if kind == "khop":                 # kieu sox splice: tim b' trong +-5 ms khop dang song nhat
                            ref = x[a - 64:a + 64]
                            cand = [(np.dot(ref, x[q - 64:q + 64]) / (np.linalg.norm(ref) * np.linalg.norm(x[q - 64:q + 64]) + 1e-12), q)
                                    for q in range(bb - 80, bb + 81, 2)]
                            bb2 = max(cand)[1]
                        else:
                            bb2 = bb
                        h = m // 2
                        l = x[:a + h]; rr = x[bb2 - h:]
                        fade = np.linspace(0, 1, m)
                        y = np.r_[l[:-m], l[-m:] * (1 - fade) + rr[:m] * fade, rr[m:]]; c = a
                    Py, _ = pauses(y)
                    add(f"tusinh_{kind}", 1, lang, r["id"], y, c, Py)
        # chen tu ban ghi khac cung speaker: ben trai tu tep nay (khoang lang), ben phai tu tep khac (khoang lang)
        oth = [o for o in by_spk.get(r["meta"]["speaker"], []) if o["id"] != r["id"]]
        if oth and mp:
            o = oth[rng.integers(len(oth))]
            xo = load(o["wav"]); Po, _ = pauses(xo)
            mo = [minpt(xo, s0, s1) for s0, s1 in Po]
            mo = [m for m in mo if m is not None]
            if mo:
                a = mp[rng.integers(len(mp))][0]; bb = mo[rng.integers(len(mo))]
                y = np.r_[x[:a], xo[bb:]]
                Py, _ = pauses(y)
                add("tusinh_khacbanghi_cung", 1, lang, r["id"], y, a, Py)
    # duong co san: xoa_loi / xoa_loi_ky (bo sinh nhom), moc xoa that
    xs = [r for r in M if r["kind"] in ("xoa_loi", "xoa_loi_ky") and r["cfg"] == "goc"]
    for r in [xs[k] for k in rng.permutation(len(xs))[:N]]:
        x = load(r["wav"]); P, _ = pauses(x)
        for e in r["meta"]["edits"]:
            if e.get("op") == "xoa_loi":
                c = int(e["joint"] * SR)
                add(f"{r['kind']}_f{int(e.get('fade_ms', -1))}", 1, lang, r["meta"]["host_file"], x, c, P, vs(V, r["id"], e["joint"]))
    print(lang, "xong", round(time.time() - t0, 1), "s", flush=True)

for r in man["p4_xoakhop_mophong"]:
    if r["kind"] != "xoa_loi":
        continue
    x = load(r["wav"]); P, _ = pauses(x)
    for e in r["meta"]["edits"]:
        c = int(e["joint"] * SR)
        add("xoakhop", 1, r["meta"]["lang"], r["meta"]["host_file"], x, c, P, vs(VK, r["id"], e["joint"]))
print("xoakhop xong", round(time.time() - t0, 1), "s", flush=True)
pickle.dump(rows, open(os.path.join(OUT, "rows.pkl"), "wb"))
