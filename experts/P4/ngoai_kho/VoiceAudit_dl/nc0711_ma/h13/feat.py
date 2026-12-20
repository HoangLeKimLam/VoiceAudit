# h13 tham do: lech giua doan dan va ngu canh hai ben (muc, LTAS, F0, toc do, vang, san nhieu, XLS-R).
# Chi doc du lieu kho; chi ghi vao scratchpad. CPU, OMP_NUM_THREADS=2.
import os, sys, pickle, time, random
import numpy as np, soundfile as sf, librosa, pyworld
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.dirname(os.path.abspath(__file__))
FR = os.path.join(BASE, "data_labels/realistic_v4/xlsr_frames")
SR, HOP = 16000, 160                     # khung 10 ms
W = 2.0                                  # ngu canh moi ben (s)
MEL = librosa.filters.mel(sr=SR, n_fft=512, n_mels=40, fmin=60, fmax=7600)

def base_feats(y):
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=HOP, win_length=400)) ** 2
    lm = 10 * np.log10(MEL @ S + 1e-10)                                   # (40, T)
    e = 10 * np.log10(S.sum(0) + 1e-10)                                  # dB khung
    f0, t = pyworld.dio(y.astype(np.float64), SR, frame_period=10.0, f0_floor=60, f0_ceil=500, speed=2)
    f0 = pyworld.stonemask(y.astype(np.float64), f0, t, SR)
    T = min(lm.shape[1], len(f0)); lm, e, f0 = lm[:, :T], e[:T], f0[:T]
    band = 10 * np.log10(S[16:80].sum(0)[:T] + 1e-10)                    # 500-2500 Hz cho nhan am tiet
    return lm, e, f0, band

def win_stats(lm, e, f0, band, a, b, sp_th):
    a, b = max(0, int(a * 100)), min(len(e), int(b * 100))
    if b - a < 10: return None
    E = e[a:b]; sp = E > sp_th
    if sp.sum() < 5: return None
    L = lm[:, a:b][:, sp].mean(1)
    lev = np.percentile(E[sp], 90)
    v = f0[a:b]; v = v[v > 0]
    st = 12 * np.log2(v / 100.0) if len(v) >= 5 else None
    # toc do: dinh nang luong dai 500-2500 Hz cach >= 100 ms, noi >= 3 dB
    from scipy.signal import find_peaks
    bb = np.convolve(band[a:b], np.ones(5) / 5, mode="same")
    pk, _ = find_peaks(bb, distance=10, prominence=3.0, height=sp_th)
    rate = len(pk) / max(sp.sum() / 100.0, 0.05)
    # vang: do doc giam trung binh 30-120 ms sau dinh nang luong (dB / 10 ms); vang -> giam cham
    dec = []
    for p in pk:
        if p + 12 < len(bb): dec.append((bb[p + 3] - bb[p + 12]) / 9.0)
    nf = np.percentile(E, 10)
    x = np.log10(np.linspace(60, 7600, 40))
    tilt = np.polyfit(x, L, 1)[0]
    return dict(lev=lev, ltas=L - L.mean(), tilt=tilt, f0m=None if st is None else np.median(st),
                f0r=None if st is None else np.percentile(st, 90) - np.percentile(st, 10),
                rate=rate, dec=np.median(dec) if dec else None, nf=nf, spfrac=sp.mean(), n=int(sp.sum()))

def xlsr_mean(i, a, b):
    p = os.path.join(FR, i + ".npy")
    if not os.path.exists(p): return None
    z = np.load(p).astype(np.float32)
    a, b = max(0, int(a / 0.02)), min(len(z), int(b / 0.02))
    return z[a:b].mean(0) if b - a >= 3 else None

def one(i, wav, segs):
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    dur = len(y) / SR
    off = max(0.0, min(a for a, _, _ in segs) - W - 0.05) if segs else 0.0
    end = min(dur, max(b for _, b, _ in segs) + W + 0.05) if segs else dur
    off = int(off * 100) / 100.0
    lm, e, f0, band = base_feats(y[int(off * SR):int(end * SR)])
    sp_th = max(np.percentile(e, 95) - 30, np.percentile(e, 10) + 6)
    out = []
    for (s, t, tag) in segs:
        L = win_stats(lm, e, f0, band, s - W - off, s - off, sp_th); M = win_stats(lm, e, f0, band, s - off, t - off, sp_th); R = win_stats(lm, e, f0, band, t - off, t + W - off, sp_th)
        xs = [xlsr_mean(i, s - W, s), xlsr_mean(i, s, t), xlsr_mean(i, t, t + W)]
        out.append(dict(id=i, s=s, t=t, tag=tag, dur=dur, L=L, M=M, R=R, X=xs))
    return out

def energy_minima(wav):
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    e = 10 * np.log10(np.convolve(y ** 2, np.ones(320) / 320, mode="same")[::HOP] + 1e-10)
    from scipy.signal import find_peaks
    pk, _ = find_peaks(-e, distance=15, prominence=6)
    return pk / 100.0, len(y) / SR

if __name__ == "__main__":
    it = pickle.load(open(os.path.join(OUT, "items.pkl"), "rb"))
    POS = ("ghep_thay", "ghep_chen", "ghep_thay_ky", "ghep_chen_ky", "ghep_thay_vung", "ghep_chen_vung")
    rng = random.Random(0)
    pos = [(i, v) for i, v in it.items() if v["cfg"] == "goc" and v["kind"] in POS and v.get("wav")]
    neg = [(i, v) for i, v in it.items() if v["cfg"] == "goc" and v["kind"] == "nguyen_ban" and v.get("wav")]
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
    rng.shuffle(pos); rng.shuffle(neg)
    pos, neg = pos[:lim], neg[:lim // 2]
    durs = {}
    jobs = []
    for i, v in pos:
        sg = [(x["start"], x["end"], "pos") for x in v["meta"]["edits"] if x.get("kind") == "segment" and str(x.get("op", "")).startswith("ghep")]
        jobs.append((i, v["wav"], sg[:1]))
        durs.setdefault(v["meta"]["lang"], []).append(sg[0][1] - sg[0][0])
    for i, v in neg:                      # 3 doan gia / tep that: hai bien o cuc tieu nang luong, do dai lay tu phan bo doan dan cung ngon ngu
        mins, D = energy_minima(v["wav"])
        mins = mins[(mins > 0.3) & (mins < D - 0.3)]
        sg = []
        for _ in range(30):
            if len(sg) == 3 or len(mins) < 2: break
            d = rng.choice(durs[v["meta"]["lang"]]); a = rng.choice(list(mins))
            c = mins[(mins > a + 0.5 * d) & (mins < a + 1.5 * d)]
            if len(c): sg.append((a, float(c[np.argmin(np.abs(c - a - d))]), "neg"))
        jobs.append((i, v["wav"], sg))
    t0 = time.time(); res = []
    for k, (i, w, sg) in enumerate(jobs):
        try: res += one(i, w, sg)
        except Exception as ex: print("loi", i, ex, file=sys.stderr)
        if k % 200 == 0: print(k, len(jobs), round(time.time() - t0, 1), flush=True)
    pickle.dump(res, open(os.path.join(OUT, f"res_{lim}.pkl"), "wb"))
    print("xong", len(res), round(time.time() - t0, 1))
