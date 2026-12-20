# -*- coding: utf-8 -*-
"""h01 tham do: khoang lang (VAD nang luong) lam ung vien. CPU, 2 tien trinh. Chi doc kho, chi ghi vao thu muc nay.
  python probe.py feats   -> pauses.pkl (moi khoang lang cua tep natvi/naten goc + xoakhop + suatay_mophong + bo tu sinh)
  python probe.py report  -> in bang
"""
import json, os, pickle, sys
import numpy as np, soundfile as sf
from multiprocessing import Pool

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE)
from experts.P4 import common as C          # noqa: E402
D = C.D
OUT = os.path.dirname(os.path.abspath(__file__))
SR, H = 16000, 160                           # khung 10 ms


def pauses(x):
    """[(s, e, m)] giay: run >= 30 ms duoi nguong nang luong; m = khung nang luong nho nhat (cho nguoi cat)."""
    n = len(x) // H
    if n < 20:
        return []
    db = 10 * np.log10((x[:n * H].reshape(n, H) ** 2).mean(1) + 1e-10)
    nf, sp = np.percentile(db, 10), np.percentile(db, 95)
    lo = db < nf + 0.25 * (sp - nf)
    out, k = [], 0
    while k < n:
        if lo[k]:
            j = k
            while j < n and lo[j]:
                j += 1
            if j - k >= 3 and k * 0.01 > 0.3 and j * 0.01 < len(x) / SR - 0.3:
                m = k + int(np.argmin(db[k:j]))
                out.append((k * 0.01, j * 0.01, (m + 0.5) * 0.01))
            k = j
        else:
            k += 1
    return out


def bandpow(s):
    if len(s) < 256:
        return None
    w = np.lib.stride_tricks.sliding_window_view(s, 256)[::128] * np.hanning(256)
    P = np.log(np.abs(np.fft.rfft(w, axis=1)) ** 2 + 1e-10).mean(0)
    return np.array([b.mean() for b in np.array_split(P, 8)])


def pfeat(x, s, e, m, durs):
    """dac trung cua chinh vung ngung (ham thuan)."""
    a, b, c = int(s * SR), int(e * SR), int(m * SR)
    seg = x[a:b]
    sub = 10 * np.log10((seg[:len(seg) // 40 * 40].reshape(-1, 40) ** 2).mean(1) + 1e-12)        # 2,5 ms
    dip = float(sub.min() - np.median(sub))
    L, R = x[a:c], x[c:b]
    bl, br = bandpow(L), bandpow(R)
    fd = np.full(3, np.nan) if bl is None or br is None else np.array([np.abs(bl - br).mean(), np.abs(bl - br)[5:].mean(), (bl - br).mean()])
    d = np.abs(np.diff(seg)) + 1e-9
    k = c - a
    disc = float(d[max(0, k - 32):k + 32].max() / np.median(d)) if len(d) > 64 else np.nan
    fx = np.nan
    if c - 256 >= 0 and c + 256 <= len(x):
        u = np.abs(np.fft.rfft(x[c - 256:c] * np.hanning(256))); v = np.abs(np.fft.rfft(x[c:c + 256] * np.hanning(256)))
        fx = float(np.linalg.norm(np.log(u + 1e-6) - np.log(v + 1e-6)))
    lv = float(np.median(sub))
    return [e - s, (e - s) / (np.median(durs) + 1e-6), dip, *fd, disc, fx, lv]


FN = ["dur", "dur_rel", "dip", "fdiff", "fdiff_hi", "fsign", "disc", "flux", "level"]


def one(job):
    i, wav, js, extra = job
    try:
        x, sr = sf.read(wav, dtype="float32")
    except Exception:
        return None
    x = x.mean(1) if x.ndim > 1 else x
    if extra is not None:                                  # bo tu sinh: x da sua san
        x = extra
    P = pauses(x)
    if not P:
        return {"id": i, "P": [], "F": np.zeros((0, len(FN))), "dur": len(x) / SR}
    durs = [e - s for s, e, _ in P]
    F = np.array([pfeat(x, s, e, m, durs) for s, e, m in P], np.float32)
    return {"id": i, "P": P, "F": F, "dur": len(x) / SR}


def man(s):
    return json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8"))


def gen_own(real, rng, n=300):
    """bo tu sinh kieu nguoi: xoa = cat tu diem lang nhat cua khoang lang i toi diem lang nhat cua khoang lang j (0,15-2,5 s);
    chen = dan doan [lang -> lang] cua tep that khac CUNG nguoi vao diem lang nhat cua mot khoang lang; 50 % fade 10 ms."""
    by_p = {}
    for i, r in real.items():
        by_p.setdefault(r["person"], []).append(i)
    ids = [i for i in real if real[i]["source"] != "vss"]
    rng.shuffle(ids)
    out = []
    for k, i in enumerate(ids):
        if len(out) >= n:
            break
        x, _ = sf.read(real[i]["wav"], dtype="float32")
        P = pauses(x)
        if len(P) < 3:
            continue
        muot = bool(rng.random() < 0.5)
        fade = lambda y, vao, ra: _fade(y, vao, ra) if muot else y            # noqa: E731
        if k % 2 == 0:
            ok = [(p, q) for p in range(len(P)) for q in range(p + 1, len(P)) if 0.15 <= P[q][2] - P[p][2] <= 2.5]
            if not ok:
                continue
            p, q = ok[rng.integers(len(ok))]
            a, b = int(P[p][2] * SR), int(P[q][2] * SR)
            y = np.concatenate([fade(x[:a], False, True), fade(x[b:], True, False)])
            out.append((f"own_xoa_{len(out):04d}_{'m' if muot else 'c'}", real[i]["wav"], [(a / SR, 2)], y, real[i]))
        else:
            dn = [j for j in by_p[real[i]["person"]] if j != i]
            if not dn:
                continue
            dx, _ = sf.read(real[dn[rng.integers(len(dn))]]["wav"], dtype="float32")
            DP = pauses(dx)
            ok = [(p, q) for p in range(len(DP)) for q in range(p + 1, len(DP)) if 0.3 <= DP[q][2] - DP[p][2] <= 3.0]
            if not ok:
                continue
            p, q = ok[rng.integers(len(ok))]
            seg = dx[int(DP[p][2] * SR):int(DP[q][2] * SR)]
            h = P[rng.integers(len(P))][2]
            a = int(h * SR)
            y = np.concatenate([fade(x[:a], False, True), fade(seg, True, True), fade(x[a:], True, False)])
            out.append((f"own_chen_{len(out):04d}_{'m' if muot else 'c'}", real[i]["wav"], [(a / SR, 1), ((a + len(seg)) / SR, 1)], y, real[i]))
    return out


def _fade(y, vao, ra):
    n = min(len(y) // 2, int(0.01 * SR)); y = y.copy()
    if n and vao:
        y[:n] *= np.linspace(0, 1, n, dtype=np.float32)
    if n and ra:
        y[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return y


def feats():
    f1 = C.fuse1()
    jobs, meta = [], {}
    for s in ("natvi", "naten"):
        for e in man(s):
            m = e["meta"]
            if e["cfg"] != "goc" or e["id"] not in f1 or m.get("lockbox"):
                continue
            k = e["kind"]
            if not (k == "nguyen_ban" or k.startswith("xoa_loi") or k.startswith("ghep_")):
                continue
            w = os.path.normpath(os.path.join(D.V4, e["wav"]))
            js = D.joints(m) if k != "nguyen_ban" else []
            js = [(t, c) for t, c in js if c in (1, 2)]
            meta[e["id"]] = {"set": s, "kind": k, "lang": s[3:], "source": str(m.get("source")), "person": str(m.get("person") or m.get("speaker")),
                             "fold": D.person_fold(m), "js": js, "wav": w, "real": k == "nguyen_ban"}
            jobs.append((e["id"], w, js, None))
    for s, tag in (("p4_xoakhop_mophong", "xk"), ("p4_suatay_mophong", "mt")):
        f = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{s}.pkl"), "rb"))
        for e in man(s):
            m = e["meta"]
            if e["id"] not in f:
                continue
            w = os.path.normpath(os.path.join(D.V4, e["wav"]))
            js = [(t, c) for t, c in D.joints(m) if c in (1, 2)]
            meta[e["id"]] = {"set": tag, "kind": e["kind"], "lang": str(m.get("lang"))[:2], "source": str(m.get("source")), "person": str(m.get("person")),
                             "fold": D.person_fold(m), "js": js, "wav": w, "real": False}
            jobs.append((e["id"], w, js, None))
            f1[e["id"]] = f[e["id"]]
    real = {i: v for i, v in meta.items() if v["real"]}
    own = gen_own(real, np.random.default_rng(7), n=400)
    for i, w, js, y, r in own:
        meta[i] = {**r, "set": "own", "kind": i.split("_")[1], "js": js, "real": False}
        jobs.append((i, w, js, y))
    print(len(jobs), "tep", flush=True)
    with Pool(2) as pool:
        res = [r for r in pool.imap(one, jobs, chunksize=16) if r is not None]
    pk = {}
    for r in res:
        i = r["id"]
        if i in f1:
            p6 = f1[i].astype(np.float32)
            pk[i] = {c: (C.peaks(p6[:, c], k=8) + 0.5) * C.DT for c in (0, 1)}
    pickle.dump({"meta": meta, "res": res, "pk": pk}, open(os.path.join(OUT, "pauses.pkl"), "wb"))
    print("xong", len(res))


if __name__ == "__main__":
    feats() if sys.argv[1] == "feats" else None
