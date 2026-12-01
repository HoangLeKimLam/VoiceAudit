# P5 VoiceAudit - E7: tinh chinh 4 lop dau XLS-R (Gustking) + MLP khung, 5 fold theo nguoi, TANG CUONG du lieu (RIENG TU).
# Tu chua: B = thu muc co items.json + wav/<id>.flac + noise/*.wav (ban sao experts/P5/e7_ft/train.py, bo phu thuoc v6).
# Tang cuong (ap DEU cho doan may va doan that, p = AUG_P): on nen MUSAN (SNR 5-30 dB) / vang RIR tong hop (RT60 0,15-0,8 s) /
# EQ 3 dai +-6 dB / loc bang thong 3,4-7,5 kHz / doi am luong -> chan duong tat 'da qua xu ly = may' tu goc.
# Ra: /kaggle/working/oof_e7.pkl {id: (T,) float16} (moi tep cham bang mo hinh fold cua no; tep chi cham cung theo fold cua no),
#     log, ckpt fold cuoi khong luu (nang). Chay duoc tai may: B=... OUTW=... python run.py
import json, os, pickle, random, subprocess, sys, tarfile, time
t0 = time.time()
KAGGLE = os.path.exists("/kaggle")
OUTW = os.environ.get("OUTW", "/kaggle/working")
os.makedirs(OUTW, exist_ok=True)
def sh(c): print("$", c, flush=True); subprocess.run(c, shell=True, check=True)
B = os.environ.get("B")
if not B:
    for r, d, f in os.walk("/kaggle/input", followlinks=True):
        if "items.json" in f and "wav" in d: B = r; break
        if "bundle.tar" in f:
            B = "/tmp/B"; os.makedirs(B, exist_ok=True)
            with tarfile.open(os.path.join(r, "bundle.tar")) as t: t.extractall(B)
            break
print("B =", B, flush=True)
# 29/11 luot 2: wav o NHIEU dataset (va-p5-e7 + va-p5-l4c AMI) -> WAVP id -> duong; items.json lay ban NHIEU muc nhat (va-p5-e7x)
WAVP, ITP = {}, None
for root in ([B] if not KAGGLE else []) + (["/kaggle/input"] if KAGGLE else []):
    for r, d, f in os.walk(root, followlinks=True):
        if os.path.basename(r) == "wav":
            for x in f:
                if x.endswith(".flac"): WAVP.setdefault(x[:-5], os.path.join(r, x))
        if "items.json" in f:
            q = os.path.join(r, "items.json")
            if ITP is None or os.path.getsize(q) > os.path.getsize(ITP): ITP = q
print("wav", len(WAVP), "items", ITP, flush=True)
if KAGGLE:
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    sh(f"{sys.executable} -m pip install -q transformers==4.57.6 soundfile")
import numpy as np, soundfile as sf, torch

NAME = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
LAYER, SR, DT = 4, 16000, 0.02
CROP_S = float(os.environ.get("P5_E7_CROP", "4.0"))
BATCH = int(os.environ.get("P5_E7_BS", "16"))
EPOCHS = int(os.environ.get("P5_E7_EP", "12"))
AUG_P = float(os.environ.get("P5_E7_AUG", "0.7"))
FOLDS = [int(x) for x in os.environ.get("P5_E7_FOLDS", "0,1,2,3,4").split(",")]
TTS = "03_chen_giong_may"
IT = json.load(open(ITP)); _miss = [i for i in IT if i not in WAVP]; IT = {i: v for i, v in IT.items() if i in WAVP}; print("items", len(IT), "thieu wav", len(_miss), flush=True)
NOISE = [os.path.join(B, "noise", f) for f in sorted(os.listdir(os.path.join(B, "noise")))] if os.path.isdir(os.path.join(B, "noise")) else []


def is_tts_file(m):
    return TTS in (m.get("level2") or []) or any(e.get("level2") == TTS for e in m.get("edits", []))


def frame_labels(m, T):
    y = np.zeros(T, np.int8); t = (np.arange(T) + 0.5) * DT
    for e in m.get("edits", []):
        if e.get("level2") != TTS: continue
        if e.get("kind") == "global" or e.get("start") is None: y[:] = 1
        else: y[(t >= e["start"]) & (t <= e["end"])] = 1
    if not y.any() and is_tts_file(m): y[:] = 1
    return y


def n_frames(n):
    for k, s in ((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)): n = (n - k) // s + 1
    return n


def regions(m):
    pos, neg = [], []
    for e in m.get("edits", []):
        if e.get("start") is None or e.get("end") is None: continue
        (pos if e.get("level2") == TTS else neg).append((float(e["start"]), float(e["end"])))
    return pos, neg


def norm(y): return (y - y.mean()) / (y.std() + 1e-7)


_noise_cache = {}
def noise_clip(n, rng):
    p = rng.choice(NOISE)
    if p not in _noise_cache:
        z, _ = sf.read(p, dtype="float32"); _noise_cache[p] = z.mean(1) if z.ndim > 1 else z
    z = _noise_cache[p]
    if len(z) < n: z = np.tile(z, n // len(z) + 1)
    s = rng.randrange(0, len(z) - n + 1); return z[s:s + n]


def fft_filter(y, gain_fn):
    Y = np.fft.rfft(y); f = np.fft.rfftfreq(len(y), 1 / SR); return np.fft.irfft(Y * gain_fn(f), len(y)).astype(np.float32)


def augment(y, rng):
    if rng.random() > AUG_P: return y
    ops = rng.sample(["noise", "reverb", "eq", "lowpass", "gain"], rng.choice([1, 1, 2]))
    for op in ops:
        if op == "noise" and NOISE:
            z = noise_clip(len(y), rng); snr = rng.uniform(5, 30)
            y = y + z * (np.sqrt(np.mean(y ** 2) + 1e-9) / (np.sqrt(np.mean(z ** 2)) + 1e-9)) * 10 ** (-snr / 20)
        elif op == "reverb":
            rt = rng.uniform(0.15, 0.8); L = int(min(rt, 0.6) * SR); t = np.arange(L) / SR
            h = np.random.default_rng(rng.randrange(2 ** 31)).standard_normal(L) * np.exp(-6.9 * t / rt); h[0] = 1.0
            w = np.convolve(y, h.astype(np.float32))[:len(y)]; wet = rng.uniform(0.3, 1.0)
            y = (1 - wet) * y + wet * w * (np.std(y) / (np.std(w) + 1e-9))
        elif op == "eq":
            g = [rng.uniform(-6, 6) for _ in range(3)]
            y = fft_filter(y, lambda f: 10 ** (np.interp(f, [0, 300, 2500, 8000], [g[0], g[0], g[1], g[2]]) / 20))
        elif op == "lowpass":
            fc = rng.uniform(3400, 7500); y = fft_filter(y, lambda f: 1 / np.sqrt(1 + (f / fc) ** 8))
        elif op == "gain":
            y = y * 10 ** (rng.uniform(-6, 6) / 20)
    pk = np.abs(y).max()
    return (y / pk * 0.99 if pk > 0.99 else y).astype(np.float32)


def crop(i, rng):
    m = IT[i]["meta"]; path = WAVP[i]
    dur = sf.info(path).frames / SR; L = min(CROP_S, dur)
    pos, neg = regions(m); r = rng.random()
    if pos and r < 0.4: a, b = rng.choice(pos); c = rng.uniform(a, b)
    elif neg and r < 0.7: a, b = rng.choice(neg); c = rng.uniform(a, b)
    else: c = rng.uniform(0, dur)
    s = min(max(0.0, c - L / 2 + rng.uniform(-L / 4, L / 4)), max(0.0, dur - L))
    y, _ = sf.read(path, start=int(s * SR), frames=int(L * SR), dtype="float32")
    y = augment(y.mean(1) if y.ndim > 1 else y, rng)
    T = n_frames(len(y)); yl = frame_labels(m, int(np.ceil((s + L) / DT)) + 2); f0 = int(round(s / DT))
    lab = yl[f0:f0 + T]
    if len(lab) < T: lab = np.pad(lab, (0, T - len(lab)))
    return y, lab.astype(np.float32)


def batch_of(ids, rng):
    ys, ls = zip(*(crop(i, rng) for i in ids))
    n = max(len(y) for y in ys); T = n_frames(n)
    X = np.zeros((len(ys), n), np.float32); Y = np.zeros((len(ys), T), np.float32); M = np.zeros((len(ys), T), np.float32)
    for k, (y, l) in enumerate(zip(ys, ls)):
        X[k, :len(y)] = norm(y); t = min(T, len(l), n_frames(len(y))); Y[k, :t] = l[:t]; M[k, :t] = 1
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)


class BatchDS(torch.utils.data.IterableDataset):
    """Moi worker sinh batch (cat + tang cuong) voi rng rieng; tong so batch = n."""
    def __init__(self, tr, wts, n, seed):
        self.tr, self.wts, self.n, self.seed = tr, wts, n, seed

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        k, nw = (w.id, w.num_workers) if w else (0, 1)
        rng = random.Random(self.seed * 100 + k)
        for _ in range(k, self.n, nw):
            yield batch_of(rng.choices(self.tr, weights=self.wts, k=BATCH), rng)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Wav2Vec2Model
        m = Wav2Vec2Model.from_pretrained(NAME); m.encoder.layers = m.encoder.layers[:LAYER + 1]
        m.feature_extractor._freeze_parameters(); m.config.mask_time_prob = 0.0
        self.ssl = m
        self.head = torch.nn.Sequential(torch.nn.Linear(1024, 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))

    def forward(self, x):
        h = self.ssl(x, output_hidden_states=True).hidden_states[LAYER]
        return self.head(h - h.mean(1, keepdim=True))[..., 0]


CHUNK, OVL = 16.0, 2.0      # 29/11: tep > 20 s -> khuc 16 s chong 2 s (nhu san pham), giu phan giua moi khuc


def score_long(net, y, dev):
    def one(z):
        with torch.autocast("cuda", dtype=torch.float16):
            return torch.sigmoid(net(torch.from_numpy(norm(z))[None].to(dev)))[0].float().cpu().numpy()
    if len(y) <= 20 * SR: return one(y)
    T = n_frames(len(y)); P = np.zeros(T, np.float32); hop = CHUNK - OVL; k = 0
    while True:
        a = k * hop; z = y[int(a * SR):int((a + CHUNK) * SR)]; p = one(z); last = a + CHUNK >= len(y) / SR
        lo = 0.0 if k == 0 else OVL / 2; hi = len(z) / SR if last else CHUNK - OVL / 2
        f0, f1 = int(round(lo / DT)), min(len(p), int(round(hi / DT))); g0 = int(round((a + lo) / DT))
        n = max(0, min(f1 - f0, T - g0)); P[g0:g0 + n] = p[f0:f0 + n]
        if last: return P
        k += 1


def run_fold(f, dev):
    torch.manual_seed(f); rng = random.Random(f)
    tr = [i for i, v in sorted(IT.items()) if v["train"] and v["fold"] != f]
    te = [i for i, v in sorted(IT.items()) if v["fold"] == f]
    wts = [3.0 if is_tts_file(IT[i]["meta"]) else 1.0 for i in tr]
    net = Net().to(dev)
    opt = torch.optim.AdamW([{"params": [p for p in net.ssl.parameters() if p.requires_grad], "lr": 2e-5},
                             {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    steps_ep = len(tr) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-5, 1e-3], total_steps=EPOCHS * steps_ep, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    print(f"[fold {f}] {dev} hoc {len(tr)} cham {len(te)}", flush=True)
    NW = int(os.environ.get("P5_E7_WORKERS", "2"))
    for ep in range(EPOCHS):
        net.train(); tot = 0.0
        dl = torch.utils.data.DataLoader(BatchDS(tr, wts, steps_ep, f * 1000 + ep), batch_size=None, num_workers=NW,
                                         prefetch_factor=4 if NW else None, persistent_workers=False)
        for X, Y, M in dl:
            X, Y, M = X.to(dev, non_blocking=True), Y.to(dev), M.to(dev)
            with torch.autocast("cuda", dtype=torch.float16): lg = net(X)
            T = min(lg.shape[1], Y.shape[1]); lg, Y, M = lg[:, :T].float(), Y[:, :T], M[:, :T]
            pw = (((1 - Y) * M).sum() / ((Y * M).sum() + 1) / 4).clamp(1, 50)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(lg, Y, pos_weight=pw, reduction="none") * M).sum() / M.sum()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss)
        print(f"[fold {f}] ep {ep + 1}/{EPOCHS} loss {tot / steps_ep:.4f} {time.time() - t0:.0f}s", flush=True)
    net.eval(); oof = {}
    with torch.no_grad():
        for i in te:
            y, _ = sf.read(WAVP[i], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
            oof[i] = score_long(net, y, dev).astype(np.float16)
    pickle.dump(oof, open(f"{OUTW}/oof_e7_f{f}.pkl", "wb"))
    print(f"[fold {f}] xong {len(oof)} tep {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fold":            # tien trinh con: python run.py fold <f,f,...> <cuda:k>
        for f in map(int, sys.argv[2].split(",")): run_fold(f, sys.argv[3])
        sys.exit(0)
    ng = max(1, torch.cuda.device_count())
    groups = [FOLDS[g::ng] for g in range(ng)]
    print("GPU", ng, "nhom fold", groups, flush=True)
    env = {**os.environ, "B": B, "OUTW": OUTW}
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "fold", ",".join(map(str, g)), f"cuda:{k}"], env=env)
             for k, g in enumerate(groups) if g]
    rc = [p.wait() for p in procs]
    oof = {}
    for f in FOLDS:
        p = f"{OUTW}/oof_e7_f{f}.pkl"
        if os.path.exists(p): oof.update(pickle.load(open(p, "rb")))
    pickle.dump(oof, open(f"{OUTW}/oof_e7.pkl", "wb"))
    json.dump({"rc": rc, "n": len(oof), "sec": round(time.time() - t0)}, open(f"{OUTW}/summary.json", "w"))
    print("XONG", rc, len(oof), round(time.time() - t0), "s", flush=True)
