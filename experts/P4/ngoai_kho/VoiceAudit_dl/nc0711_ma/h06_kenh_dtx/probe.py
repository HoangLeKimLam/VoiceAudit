"""h06 tham do: (A) tach tung buoc kenh (NS / AGC / AAC32 / AMR-WB co-khong DTX) -> dau hieu seam tay con song?
(B) AMR-WB DTX: mo bitstream .amr xem khung tai moi xoa la SID/NO_DATA (CN thay the) hay speech (click kich VAD).
Doc data, chi ghi vao thu muc nay. CPU, OMP_NUM_THREADS=2."""
import json, os, sys, subprocess, tempfile, pickle
import numpy as np, soundfile as sf
from scipy.signal import stft
from sklearn.metrics import roc_auc_score
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
V4 = BASE + "/data_labels/realistic_v4"
FF = "/data/work/longvnm/local/VoiceAudit_dl/ffmpeg_static/ffmpeg-7.0.2-amd64-static"
os.environ["PATH"] = FF + ":" + os.environ["PATH"]
sys.path.insert(0, BASE)
from v6.phone import channels as CH
OUT = os.path.dirname(os.path.abspath(__file__))
SR, HOP = 16000, 160
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60      # so tep moi (lang, loai)

def wav(rel): return os.path.normpath(os.path.join(V4, rel))
kenh = json.load(open(BASE + "/data_labels/v6/p4_dieukien_kenh/manifest.json"))
src_meta = {}
for s in ("natvi", "naten"):
    for e in json.load(open(f"{BASE}/data_labels/v6/{s}/manifest.json")):
        src_meta[e["id"]] = e
by_src = {}
for r in kenh:
    by_src.setdefault(r["src"], {})[r["meta"]["cond"]["gia_tri"]] = wav(r["wav"])
rng = np.random.default_rng(0)
pick = []
for lang in ("vi", "en"):
    for kind in ("xoa", "nguyen_ban"):
        c = sorted(s for s in by_src if src_meta[s]["meta"]["lang"] == lang and src_meta[s]["kind"].startswith(kind)
                   and "lockbox" not in src_meta[s]["meta"])
        pick += list(rng.choice(c, min(N, len(c)), replace=False))

def amr_dtx(y):
    """AMR-WB 12,65 DTX bat: (song giai ma libopencore, loai khung moi 20 ms: 1 speech / 0 SID-NO_DATA)."""
    with tempfile.TemporaryDirectory() as d:
        y.astype(np.float32).tofile(d + "/i.f32")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", d + "/i.f32",
                        "-c:a", "libvo_amrwbenc", "-b:a", "12.65k", "-dtx", "1", d + "/e.amr"], check=True)
        b = open(d + "/e.amr", "rb").read()[9:]
        size = [18, 24, 33, 37, 41, 47, 51, 59, 61, 6, 1, 1, 1, 1, 1, 1]
        ft, i = [], 0
        while i < len(b):
            t = (b[i] >> 3) & 15; ft.append(t); i += size[t]
        out = subprocess.run(["ffmpeg", "-v", "error", "-c:a", "libopencore_amrwb", "-i", d + "/e.amr", "-f", "f32le",
                              "-ar", "16000", "-ac", "1", "-"], capture_output=True, check=True).stdout
    z = CH.align(np.frombuffer(out, np.float32).copy(), y)
    return z, (np.array(ft) <= 8).astype(int)

VARS = {  # ten -> ham (y) -> z ; kenh co san doc tu p4_dieukien_kenh
    "ns2_agc": lambda y: CH.webrtc(y, 2, True),
    "ns1": lambda y: CH.webrtc(y, 1, False),
    "aac32": lambda y: CH.codec(y, "aac", 32, 16000),
}
KENH = ["amrwb_12", "app_volte_ghi_cuoc_goi", "app_zalo_tin_nhan", "app_whatsapp_telegram", "app_goi_ghi_lai"]

def feats(z):
    """theo khung 10 ms: logE toan dai, logE 3,4-7 kHz, flux duong toan dai."""
    _, _, Z = stft(z, fs=SR, nperseg=320, noverlap=320 - HOP, boundary=None, padded=False)
    P = np.abs(Z) ** 2 + 1e-10; f = np.fft.rfftfreq(320, 1 / SR)
    L = 10 * np.log10(P)
    e = 10 * np.log10(P[(f > 100) & (f < 7000)].sum(0)); hf = 10 * np.log10(P[(f >= 3400) & (f < 7000)].sum(0))
    fl = np.r_[0, np.maximum(0, np.diff(L[(f > 100) & (f < 7000)], axis=1)).mean(0)]
    return e, hf, fl

def marks(e, hf, fl, t):
    """3 dau hieu tai thoi diem t (giay): gai HF, flux, buoc san nhieu."""
    k = int(round(t * SR / HOP)) - 1; T = len(e)
    if k < 60 or k > T - 60: return None
    w = slice(k - 3, k + 4)
    spike = (hf[w] - 0.5 * (hf[np.clip(np.arange(k - 3, k + 4) - 4, 0, T - 1)] + hf[np.clip(np.arange(k - 3, k + 4) + 4, 0, T - 1)])).max()
    flx = fl[w].max() - np.median(fl[k - 30:k + 30])
    nf = abs(np.percentile(e[k - 60:k - 5], 10) - np.percentile(e[k + 5:k + 60], 10))
    return spike, flx, nf

def pauses(e, n=6):
    """cho ngung tu nhien: cuc tieu nang luong (lam muot 50 ms), cach nhau >= 0,4 s, ca hai phia co loi trong 300 ms."""
    s = np.convolve(e, np.ones(5) / 5, "same"); hi = np.percentile(e, 70); out = []
    for k in np.argsort(s):
        if k < 60 or k > len(e) - 60: continue
        if s[k] > hi - 15: break
        if e[k - 30:k].max() < hi or e[k:k + 30].max() < hi: continue
        if all(abs(k - j) >= 40 for j in out): out.append(k)
        if len(out) >= n: break
    return [(k + 1) * HOP / SR for k in out]

rows = []   # (lang, loai pos/neg, im_lang?, bien the, spike, flux, nf, dtx_info)
for s in pick:
    e0 = src_meta[s]; y, sr = sf.read(wav(e0["wav"]), dtype="float32"); assert sr == SR
    E0 = feats(y)
    if e0["kind"].startswith("xoa"):
        pts = [(x["joint"], 1) for x in e0["meta"]["edits"] if x.get("sub") == "cat_bo"]
    else:
        pts = [(t, 0) for t in pauses(E0[0])]
    if not pts: continue
    hi = np.percentile(E0[0], 95)
    zs = {"goc": y}
    for v, fn in VARS.items(): zs[v] = fn(y)
    zs["amrwb_dtx"], act = amr_dtx(y)
    for c in KENH:
        if c in by_src[s]: zs[c] = sf.read(by_src[s][c], dtype="float32")[0]
    F = {v: feats(z) for v, z in zs.items()}
    for t, lab in pts:
        k = int(round(t * SR / HOP)) - 1
        im = int(E0[0][max(0, k - 2):k + 3].min() < hi - 30)       # moi / cho ngung nam o lang (< P95 - 30 dB)
        fi = int(round(t / 0.02)); dtxw = act[max(0, fi - 1):fi + 2]
        for v in F:
            m = marks(*F[v], t)
            if m is not None: rows.append((e0["meta"]["lang"], lab, im, v, *m, int(dtxw.any()), int(act[max(0, fi-10):fi+11].mean() < 0.5)))
pickle.dump(rows, open(OUT + "/rows.pkl", "wb"))
print("n rows", len(rows))
