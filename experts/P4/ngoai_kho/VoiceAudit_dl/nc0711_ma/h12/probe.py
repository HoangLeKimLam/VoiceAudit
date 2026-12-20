# h12 tham do: chu ky kenh (LTAS log-mel) + nhung nguoi noi (CAM++) "trong doan vs phan con lai" tai doan ghep that
# (oracle vi tri) va quet mu (LTAS). Chi doc du lieu, chi ghi vao thu muc nay. CPU, 2 luong.
import json, os, sys, random, time, pickle
import numpy as np, soundfile as sf, librosa
import sherpa_onnx

ROOT = "/data/work/longvnm/local/VoiceAudit_longvnm"
V4 = f"{ROOT}/data_labels/realistic_v4"
OUT = os.path.dirname(os.path.abspath(__file__))
SR = 16000
rng = random.Random(0)
N = dict(nat_khac=10**9, nat_cung=50, tb=80, kn=50, neg=120, dk_pos=20, dk_neg=20)
KEEP = {"0.3", "0.6", "mp3_32k", "app_zalo_tin_nhan", "app_goi_ghi_lai", "amrwb_12"}
if len(sys.argv) > 1 and sys.argv[1] == "smoke":
    N = {k: 4 for k in N}


def man(s):
    return json.load(open(f"{ROOT}/data_labels/v6/{s}/manifest.json", encoding="utf-8"))


def ghep1(e):
    ed = [d for d in e["meta"].get("edits", []) if d.get("op") in ("ghep_thay", "ghep_chen")]
    return ed[0] if len(ed) == 1 and len(e["meta"]["edits"]) == 1 else None


def take(lst, n):
    lst = list(lst); rng.shuffle(lst); return lst[:n]


jobs = []  # (group, lang, cond, id, wav, seg|None)
for s in ("natvi", "naten"):
    m = [e for e in man(s) if e["cfg"] == "goc" and not e["meta"].get("lockbox")]
    pos = [(e, ghep1(e)) for e in m if e["kind"].startswith("ghep_") and ghep1(e)]
    lang = s[-2:]
    for e, d in take([x for x in pos if x[1].get("donor_where") == "ban_ghi_khac"], N["nat_khac"]):
        jobs.append(("nat_khac", lang, "goc", e["id"], e["wav"], (d["start"], d["end"]), e["kind"]))
    for e, d in take([x for x in pos if x[1].get("donor_where") == "cung_ban_ghi"], N["nat_cung"]):
        jobs.append(("nat_cung", lang, "goc", e["id"], e["wav"], (d["start"], d["end"]), e["kind"]))
    for e in take([e for e in m if e["kind"] == "nguyen_ban"], N["neg"]):
        jobs.append(("neg", lang, "goc", e["id"], e["wav"], None, e["kind"]))
for s, g in (("p4_khacthietbi_mophong", "tb"), ("p4_khacnguoi_mophong", "kn")):
    m = [e for e in man(s) if not e["meta"].get("lockbox") and ghep1(e)]
    for e in take(m, N[g]):
        d = ghep1(e); jobs.append((g, e["meta"]["lang"], "goc", e["id"], e["wav"], (d["start"], d["end"]), e["kind"]))
for s in ("p4_dieukien", "p4_dieukien_kenh"):
    m = [e for e in man(s) if not e["meta"].get("lockbox")]
    conds = sorted({str(e["meta"]["cond"]["gia_tri"]) for e in m})
    for c in [c for c in conds if c in KEEP]:
        mc = [e for e in m if str(e["meta"]["cond"]["gia_tri"]) == c]
        p = [e for e in mc if ghep1(e) and ghep1(e).get("donor_where") == "ban_ghi_khac"]
        for e in take(p, N["dk_pos"]):
            d = ghep1(e); jobs.append(("dk_khac", e["meta"]["lang"], c, e["id"], e["wav"], (d["start"], d["end"]), e["kind"]))
        for e in take([e for e in mc if e["kind"] == "nguyen_ban"], N["dk_neg"]):
            jobs.append(("dk_neg", e["meta"]["lang"], c, e["id"], e["wav"], None, e["kind"]))
print("jobs", len(jobs), flush=True)

cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=f"{OUT}/models/campplus.onnx", num_threads=2)
EXT = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)


def emb(x):
    if len(x) < int(0.5 * SR):                       # CAM++ can >= ~0,5 s
        x = np.pad(x, (0, int(0.5 * SR) - len(x)), mode="wrap")
    st = EXT.create_stream(); st.accept_waveform(SR, x.astype(np.float32)); st.input_finished()
    v = np.array(EXT.compute(st)); return v / (np.linalg.norm(v) + 1e-9)


def feats(x):
    M = np.log(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=512, hop_length=160, n_mels=40, fmin=50, fmax=8000) + 1e-8).T
    e = M.mean(1); sp = e > np.quantile(e, 0.4)    # khung "co tieng": 60 % nang luong cao nhat
    return M, sp


def oracle(M, sp, x, seg):
    a, b = int(seg[0] * 100), int(seg[1] * 100)
    a, b = max(0, a), min(len(M), max(b, a + 1))
    inn = np.zeros(len(M), bool); inn[a:b] = True
    i, o = inn & sp, (~inn) & sp
    if i.sum() < 5: i = inn
    if o.sum() < 20: return None
    sd = M[sp].std(0) + 1e-6
    d = (M[i].mean(0) - M[o].mean(0)) / sd
    ltas = float(np.sqrt((d ** 2).mean()))
    ltas_hi = float(np.sqrt((d[28:] ** 2).mean()))            # dai cao (~> 3,5 kHz)
    ltas_z = ltas * np.sqrt(i.sum() * o.sum() / (i.sum() + o.sum()))  # thong ke kieu z (theo so khung)
    xa, xb = int(seg[0] * SR), int(seg[1] * SR)
    ein, eout = emb(x[xa:xb]), emb(np.concatenate([x[max(0, xa - 4 * SR):xa], x[xb:xb + 4 * SR]]))  # ngu canh <= 4 s moi phia
    return dict(ltas=ltas, ltas_hi=ltas_hi, ltas_z=ltas_z, spk=float(1 - ein @ eout), n_in=int(i.sum()))


def scan(M, sp, Lmin=3, Lmax=50):
    """quet mu: moi doan [a, b) tren luoi 100 ms, dai 0,3-5 s; diem = max z-LTAS; tra (diem, a, b) giay."""
    B = len(M) // 10
    if B < Lmin + 3: return (0.0, 0, 0)
    sd = M[sp].std(0) + 1e-6
    Z = (M[:B * 10] - M[sp].mean(0)) / sd * sp[:B * 10, None]
    S = np.concatenate([np.zeros((1, 40)), np.cumsum(Z.reshape(B, 10, 40).sum(1), 0)])
    Nn = np.concatenate([[0], np.cumsum(sp[:B * 10].reshape(B, 10).sum(1))])
    Ntot, Stot = Nn[-1], S[-1]
    best = (0.0, 0, 0)
    for L in range(Lmin, min(Lmax, B - 2) + 1):
        a = np.arange(0, B - L + 1); b = a + L
        ni = Nn[b] - Nn[a]; no = Ntot - ni
        ok = (ni >= 15) & (no >= 50)
        if not ok.any(): continue
        si = S[b] - S[a]
        mi = si / np.maximum(ni, 1)[:, None]; mo = (Stot - si) / np.maximum(no, 1)[:, None]
        z = np.sqrt(((mi - mo) ** 2).mean(1) * ni * no / np.maximum(ni + no, 1)); z[~ok] = 0
        k = int(z.argmax())
        if z[k] > best[0]: best = (float(z[k]), a[k] / 10, b[k] / 10)
    return best


# phan bo (do dai, vi tri tuong doi) cua doan duong de dat doan gia tren tep that, theo ngon ngu
segpool = {}
for g, lang, c, i, w, seg, k in jobs:
    if seg: segpool.setdefault(lang, []).append(seg)

res, t0 = [], time.time()
for n, (g, lang, c, i, w, seg, k) in enumerate(jobs):
    try:
        x, sr = sf.read(os.path.normpath(os.path.join(V4, w)), dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != SR: x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    except Exception as ex:
        print("ERR", i, ex); continue
    dur = len(x) / SR
    fake = seg is None
    if fake:                                           # doan gia: lay do dai + vi tri cua mot doan that cung ngon ngu
        s0, s1 = rng.choice(segpool[lang]); L = min(s1 - s0, 0.5 * dur)
        st = rng.uniform(0.3, max(0.31, dur - L - 0.3)); seg = (st, st + L)
    M, sp = feats(x)
    o = oracle(M, sp, x, seg)
    sc = scan(M, sp)
    res.append(dict(g=g, lang=lang, cond=c, id=i, kind=k, dur=dur, seg=seg, fake=fake, o=o, scan=sc))
    if n % 100 == 0: print(n, round(time.time() - t0, 1), flush=True)
pickle.dump(res, open(f"{OUT}/res{'_smoke' if N['neg'] == 4 else ''}.pkl", "wb"))
print("done", len(res), round(time.time() - t0, 1))
