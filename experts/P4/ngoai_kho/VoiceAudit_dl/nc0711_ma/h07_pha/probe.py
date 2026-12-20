# h07 pha - tham do CPU: dau hieu pha tai moi noi that vs cho ngung tu nhien.
# TPE  = loi ngoai suy pha cua thanh phan on dinh (tone) qua moi noi (STFT 2048/256, bo +-30 ms quanh moc -> mien nhiem crossfade)
# MGD  = flux modified group delay (512/160); PA = gia toc pha co trong so bien do (complex-domain onset); HF = flux log-bien do > 3,4 kHz (doi chung bien do)
# ponytail: mot tep, khong cache; chay lai < 5 phut
import json, os, sys, random
import numpy as np, soundfile as sf
from sklearn.metrics import roc_auc_score

B = "/data/work/longvnm/local/VoiceAudit_longvnm"
V4 = f"{B}/data_labels/realistic_v4"
OUT = os.path.dirname(os.path.abspath(__file__))
SR, M, HL = 16000, 480, 512
pc = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def stft(x, N, H):
    T = 1 + (len(x) - N) // H
    fr = np.lib.stride_tricks.as_strided(x, (T, N), (x.strides[0] * H, x.strides[0]))
    w = np.hanning(N)
    return np.fft.rfft(fr * w, axis=1), fr, w


def feats_file(x):
    X, _, _ = stft(x, 2048, HL)
    ph = np.angle(X); K = X.shape[1]
    wk = 2 * np.pi * np.arange(K) / 2048
    d = pc(np.diff(ph, axis=0) - wk * HL)                        # d[t] = chuyen t -> t+1
    lm = np.abs(X) ** 2
    Xs, fr, w = stft(x, 512, 160)
    n = np.arange(512)
    Y = np.fft.rfft(fr * w * n, axis=1)
    c = np.fft.irfft(np.log(np.abs(Xs) + 1e-9), axis=1); c[:, 30:-29] = 0
    S = np.exp(np.fft.rfft(c, axis=1).real)
    tau = (Xs.real * Y.real + Xs.imag * Y.imag) / S ** 1.8
    mgd = np.sign(tau) * np.abs(tau) ** 0.4
    mgdf = np.r_[0, np.abs(np.diff(mgd, axis=0)).mean(1)]
    a = np.abs(Xs); k5 = 2 * np.pi * np.arange(a.shape[1]) / 512
    ds = pc(np.diff(np.angle(Xs), axis=0) - k5 * 160)
    pa = np.r_[0, 0, (a[2:] * np.abs(pc(np.diff(ds, axis=0)))).sum(1) / (a[2:].sum(1) + 1e-9)]
    la = np.log(a + 1e-7)
    hf = np.r_[0, np.abs(np.diff(la[:, 109:], axis=0)).mean(1)]
    z = lambda v: (v - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v))) + 1e-9)
    e10 = 10 * np.log10(np.convolve(x ** 2, np.ones(160) / 160, "same")[::160] + 1e-10)
    return dict(ph=ph, d=d, lm=lm, mgd=z(mgdf), pa=z(pa), hf=z(hf), e10=e10, n=len(x))


def _prom(P):                                                     # do noi pho (dB) so trung vi 15 bin quanh
    from scipy.ndimage import median_filter
    l = 10 * np.log10(P + 1e-12)
    return l - median_filter(l, 15, mode="nearest")


def tpe(F, c, L=8, pmin=8.0):
    ph, d, P = F["ph"], F["d"], F["lm"]
    tL = (c - M - 2048) // HL; tR = -(-(c + M) // HL)
    if tL - L < 0 or tR + L >= ph.shape[0]:
        return None
    zL = np.exp(1j * d[tL - L:tL]).mean(0); zR = np.exp(1j * d[tR:tR + L]).mean(0)
    PL, PR = P[tL - L:tL + 1].mean(0), P[tR:tR + L + 1].mean(0)
    pL, pR = _prom(PL), _prom(PR)
    dlt = np.angle(zL + zR)
    K = ph.shape[1]; wk = 2 * np.pi * np.arange(K) / 2048
    e = pc(ph[tR] - ph[tL] - wk * HL * (tR - tL) - dlt * (tR - tL))
    ok = (pL > pmin) & (pR > pmin) & (np.abs(zL) > 0.8) & (np.abs(zR) > 0.8) & (np.abs(pc(np.angle(zL) - np.angle(zR))) < 0.3) \
        & (np.abs(10 * np.log10((PL + 1e-12) / (PR + 1e-12))) < 6)
    w = ok * np.minimum(pL, pR)
    out = {}
    for nm, sl in (("all", slice(1, K)), ("low", slice(1, 20)), ("high", slice(20, K))):   # low < 150 Hz
        ws = w[sl].sum()
        out["tpe_" + nm] = float((w[sl] * (1 - np.cos(e[sl]))).sum() / ws) if ws > 1e-3 else 0.5
        out["n_" + nm] = int((w[sl] > 0).sum())
    return out


def at(F, t):
    c = int(t * SR)
    r = tpe(F, c)
    if r is None:
        return None
    f = int(round(t * SR / 160)) - 1                              # khung 512/160 chua moc (tam ~ +16 ms)
    for k in ("mgd", "pa", "hf"):
        v = F[k][max(0, f - 3):f + 4]
        r[k] = float(v.max()) if len(v) else 0.0
    i = int(t * 100); e = F["e10"]
    r["edb"] = float(e[max(0, i - 2):i + 3].min() - np.percentile(e, 90))
    return r


def pauses(F, avoid=(), k=4):
    e = np.convolve(F["e10"], np.ones(5) / 5, "same"); p90 = np.percentile(e, 90); dur = F["n"] / SR
    cand = [i for i in range(1, len(e) - 1) if e[i] <= e[i - 1] and e[i] <= e[i + 1] and e[i] < p90 - 15]
    cand.sort(key=lambda i: e[i]); out = []
    for i in cand:
        t = i / 100
        if 0.45 < t < dur - 0.45 and all(abs(t - u) > 0.5 for u in out) and all(abs(t - u) > 1.0 for u in avoid):
            out.append(t)
        if len(out) >= k:
            break
    return out


def load(rec):
    w = os.path.normpath(os.path.join(V4, rec["wav"]))
    x, sr = sf.read(w, dtype="float64")
    if x.ndim > 1: x = x.mean(1)
    assert sr == SR, (w, sr)
    return x


def joints(meta):                                                 # nhu v6.boundary.detect.joints: [(t, typ, fade, la_moc_dau)]
    out = []
    for e in meta.get("edits", []):
        if e.get("kind") != "segment" or not e["level2"].startswith("03"):
            continue
        if e.get("sub") == "cat_bo":
            out.append((e["joint"], "xoa", e.get("fade_ms"), True))
        else:
            out += [(e["start"], "ghep", e.get("fade_ms"), True), (e["end"], "ghep", e.get("fade_ms"), False)]
    return out


def main():
    random.seed(7)
    man = {b: json.load(open(f"{B}/data_labels/v6/{b}/manifest.json")) for b in
           ("natvi", "naten", "p4_xoakhop_mophong", "p4_dieukien", "p4_dieukien_kenh")}
    rows = []
    def go(rec, bo, grp, use_pauses=True, extra=None):
        if rec["meta"].get("lockbox"):
            return
        try:
            x = load(rec)
        except Exception as ex:
            print("skip", rec["id"], ex, file=sys.stderr); return
        if rec["meta"].get("lang") is None: rec["meta"]["lang"] = "?"
        F = feats_file(x)
        J = joints(rec["meta"])
        lang = rec["meta"]["lang"]
        for t, typ, fd, _ in J:
            r = at(F, t)
            if r: rows.append(dict(r, id=rec["id"], bo=bo, grp=grp, lang=lang, y=1, typ=typ, fade=fd, t=t))
        if use_pauses:
            for t in pauses(F, avoid=[j[0] for j in J]):
                r = at(F, t)
                if r: rows.append(dict(r, id=rec["id"], bo=bo, grp=grp, lang=lang, y=0, typ="ngung", t=t))
        if extra:
            for t, tag in extra:
                r = at(F, t)
                if r: rows.append(dict(r, id=rec["id"], bo=bo, grp=grp, lang=lang, y=0, typ=tag, t=t))
    samp = lambda L, n: random.sample(L, min(n, len(L)))
    for b in ("natvi", "naten"):
        m = [r for r in man[b] if r["cfg"] == "goc"]
        for kind, n in (("nguyen_ban", 150), ("xoa_loi", 120), ("xoa_loi_ky", 60), ("xoa_loi_vung", 30), ("ghep_thay", 40), ("ghep_thay_ky", 40)):
            for r in samp([r for r in m if r["kind"] == kind], n):
                go(r, b, kind)
    idx = {r["id"]: r for b in ("natvi", "naten") for r in man[b]}
    for r in man["p4_xoakhop_mophong"]:
        if r["kind"] != "xoa_loi" and random.random() > 0.35:
            continue
        go(r, "xoakhop", r["kind"])
        h = idx.get(r["meta"].get("host_file"))                   # cung vi tri tren tep goc (chua sua)
        if h is not None:
            go(h, "xoakhop", "goc_cungvitri:" + r["kind"], use_pauses=False,
               extra=[(j[0], "cungvitri") for j in joints(r["meta"]) if j[3]])
    for b, pre in (("p4_dieukien", "p4dk_"), ("p4_dieukien_kenh", "p4dk_")):
        by = {}
        for r in man[b]:
            cond = r["id"][len(pre):].split("_v6na")[0]
            by.setdefault((cond, r["kind"]), []).append(r)
        conds = sorted({c for c, _ in by})
        for cond in conds:
            for kind, n in (("nguyen_ban", 30), ("xoa_loi", 30)):
                for r in samp(by.get((cond, kind), []), n):
                    go(r, b, cond + ":" + kind)
    json.dump(rows, open(f"{OUT}/rows.json", "w"))
    print("rows", len(rows))


if __name__ == "__main__":
    main()
