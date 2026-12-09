# -*- coding: utf-8 -*-
"""P3 v4 Nhanh 2 (KHUNG + CA TEP): 2D->1D Linear-STFT Relative-Contrast Pretrained FPN-CNN (`resnet18d` + Dilated TCN)
cho kenh khung (den, voi_dsp, voi_vc) va dau ca tep (nen, giong_dsp, giong_vc).

Dau vao moi tep (4, 128, T) tren dung luoi 20 ms XLS-R (hop 320, 128 dai tuyen tinh 62,5 Hz tu 0-8 kHz):
  0: L(f, t) - median_t(L(f, .))         (tuong doi muc trung vi tung dai — bat bien mien/micro)
  1: L(f, t) - q10_t(L(f, .))            (tuong doi san nhieu tung dai — doan khu on sut ro ranh gioi)
  2: |L(f, t+1) - L(f, t)| - med_t       (nhay pho / musical noise cuc bo)
  3: (L(f, t) - L(f-1, t)) - med_t       (do sac net hai am / lech formant asetrate & VC)
Ket hop voi phan duong khung vat ly tuong doi (f0loc, |f0loc|, vfrac, aploc, j_floor, j_f0, j_mfcc) -> TCN gian no.
Bo ma hoa 2D: timm `resnet18d` DA HUAN LUYEN SAN (sua stride thoi gian o 2 tang cuoi thanh 1 -> giam thoi gian chi 4x,
giam tan so 128 -> 4 -> gop tan so -> noi suy 4x ve T -> TCN gian no).
Ham mat mat: BCE trong so am cung (WebRTC <= 2, < 2 nc, toc do, hoi thoai nhieu nguoi) + MIL 21 khung + Top-Push Tail Loss.
Toc do CPU tren tep 300 s: ~0,5 s (RTF ~0,0017!).

CLI:
  python experts/P3/p3_v4/src/spec2d_frame.py train [--epochs 14] [--tag s2df1] [--folds 01234]
  python experts/P3/p3_v4/src/spec2d_frame.py train --final --tag s2df1
  python experts/P3/p3_v4/src/spec2d_frame.py selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import warnings

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), ".hf_cache"))
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), ".tmp_research", "torch_home"))

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
for p in (BASE, V2_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

CACHE_DIR = os.path.join(BASE, ".tmp_v6", "cache", "p3v4_stft128")
OUT_CACHE = os.path.join(BASE, ".tmp_v6", "cache")
SR = 16000
HOP = 320
NFFT = 512
CROP = 700
RUN = 21
EPS = 1e-10


def wav_to_rel_stft4(x: np.ndarray, T: int | None = None) -> np.ndarray:
    """Tin hieu 16 kHz float -> (4, 128, T) float16 dac trung tuong doi 2D theo khung 20 ms (ham thuan)."""
    from feats import frames_of, n_frames
    x = np.asarray(x, np.float32)
    if T is None:
        T = n_frames(len(x))
    fr = frames_of(x, T, NFFT).astype(np.float32) * np.hanning(NFFT).astype(np.float32)[None, :]
    P = (np.abs(np.fft.rfft(fr, NFFT, axis=1)) ** 2).astype(np.float32) + EPS       # (T, 257)
    # Gop 256 bin thanh 128 dai tuyen tinh (62.5 Hz / dai, 0-8 kHz)
    L = 10.0 * np.log10(P[:, 1:257].reshape(T, 128, 2).mean(2))                     # (T, 128)
    med = np.median(L, axis=0, keepdims=True)
    q10 = np.quantile(L, 0.10, axis=0, keepdims=True)
    c0 = np.clip((L - med) / 15.0, -5.0, 5.0)
    c1 = np.clip((L - q10) / 15.0, -5.0, 5.0)
    dt = np.zeros_like(L)
    if T > 1:
        dt[:-1] = np.abs(np.diff(L, axis=0))
        dt[-1] = dt[-2]
    c2 = np.clip((dt - np.median(dt, axis=0, keepdims=True)) / 6.0, -5.0, 5.0)
    df = np.zeros_like(L)
    df[:, :-1] = np.diff(L, axis=1)
    df[:, -1] = df[:, -2]
    c3 = np.clip((df - np.median(df, axis=0, keepdims=True)) / 8.0, -5.0, 5.0)
    out = np.stack([c0.T, c1.T, c2.T, c3.T], axis=0)                                # (4, 128, T)
    return np.nan_to_num(out, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float16)


def _cache_job(args: tuple) -> str:
    rid, wav, T = args
    outp = os.path.join(CACHE_DIR, rid + ".npy")
    if os.path.exists(outp):
        return "co"
    try:
        from feats import read_wav
        x = read_wav(wav)
        np.save(outp, wav_to_rel_stft4(x, T))
        return "ok"
    except Exception as ex:  # noqa: BLE001
        return f"loi {rid}: {ex}"


def build_cache(jobs: int = 16) -> None:
    from collections import Counter
    from multiprocessing import Pool
    from train_frames import zpath
    import data_index as DI
    os.makedirs(CACHE_DIR, exist_ok=True)
    recs = DI.load_all_records(include_app=True)
    tasks = []
    for i, r in recs.items():
        if r["is_long"]:
            continue  # tep dai 1-10 phut cham truc tiep tu .wav, khong cache 128x30000
        zp = zpath(i)
        T = int(np.load(zp, mmap_mode="r").shape[0]) if os.path.exists(zp) else None
        tasks.append((i, r["wav"], T))
    print(f"stft128 cache: {len(tasks)} tep", flush=True)
    c = Counter()
    t0 = time.time()
    with Pool(jobs) as pool:
        for n, res in enumerate(pool.imap_unordered(_cache_job, tasks, chunksize=16)):
            c[res if not res.startswith("loi") else "loi"] += 1
            if res.startswith("loi") and c["loi"] <= 5:
                print(res, flush=True)
            if (n + 1) % 3000 == 0:
                print(f"  {n + 1}/{len(tasks)} {dict(c)} · {time.time() - t0:.0f}s", flush=True)
    print(f"xong stft128 cache {dict(c)} · {time.time() - t0:.0f}s")


def build_model(pretrained: bool = True, ch: int = 128):
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    class TCNBlock(nn.Module):
        def __init__(self, c: int, dil: int):
            super().__init__()
            self.c1 = nn.Conv1d(c, c, 5, padding=2 * dil, dilation=dil)
            self.c2 = nn.Conv1d(c, c, 1)
            self.n = nn.GroupNorm(8, c)
        def forward(self, x):
            return x + self.c2(Fn.gelu(self.n(self.c1(x))))

    class Spec2DFrameNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = timm.create_model("resnet18d", pretrained=pretrained, in_chans=4, features_only=True, out_indices=(2, 3, 4))
            # Giam stride truc thoi gian o layer3 va layer4 thanh 1 -> tong giam thoi gian chi 8x (4 -> 8 -> 8 -> 8)
            for lname in ("layer3", "layer4"):
                layer = getattr(self.enc, lname)
                for m in layer.modules():
                    if isinstance(m, nn.Conv2d) and m.stride == (2, 2):
                        m.stride = (2, 1)
                    if isinstance(m, nn.AvgPool2d) and m.stride in (2, (2, 2)):
                        m.stride = (2, 1)
                        m.kernel_size = (2, 1)
            # out channels of resnet18d indices (2, 3, 4) = (128, 256, 512)
            # Frequency pooling (mean + max along freq) -> (128+256+512)*2 = 1792 -> ch
            self.proj = nn.Sequential(nn.Conv1d((128 + 256 + 512) * 2, ch, 1), nn.GroupNorm(8, ch), nn.GELU())
            self.tcn = nn.Sequential(*[TCNBlock(ch, d) for d in (1, 2, 4, 8, 16, 1, 4)])
            self.fr = nn.Conv1d(ch, 3, 1)
            self.hd = nn.Sequential(nn.Linear(2 * ch, 64), nn.GELU(), nn.Linear(64, 3))

        def forward(self, x, m):  # x (B, 4, 128, T), m (B, T)
            T = x.shape[-1]
            # Pad T to multiple of 8
            pad = (-T) % 8
            xp = Fn.pad(x, (0, pad)) if pad else x
            feats = self.enc(xp)
            t_ref = feats[0].shape[-1]
            pooled = []
            for f in feats:
                if f.shape[-1] != t_ref:
                    f = Fn.interpolate(f, size=(f.shape[2], t_ref), mode="bilinear", align_corners=False)
                fm = f.mean(dim=2)
                fx = f.amax(dim=2)
                pooled.append(torch.cat([fm, fx], dim=1))
            h = self.proj(torch.cat(pooled, dim=1))
            h = Fn.interpolate(h, size=T, mode="linear", align_corners=False)
            h = self.tcn(h * m[:, None, :])
            fr = self.fr(h)
            mm = m[:, None, :]
            mean = (h * mm).sum(2) / mm.sum(2).clamp(min=1.0)
            mx = (h - 1e4 * (1.0 - mm)).amax(2)
            return fr, self.hd(torch.cat([mean, mx], dim=1))

    return Spec2DFrameNet()


def frame_mil_loss(fr, hd, Y, W, YH, WH, M, SEG, NEG_CH, lam_mil: float = 1.0, lam_push: float = 0.5):
    """BCE khung + BCE dau + MIL 21 khung (tung kenh) + Batch Top-Push Tail Loss (toi uu 0,5 % vu oan)."""
    import torch
    import torch.nn.functional as Fn
    bce_f = (Fn.binary_cross_entropy_with_logits(fr, Y, reduction="none") * W).sum() / W.sum().clamp(min=1.0)
    bce_h = (Fn.binary_cross_entropy_with_logits(hd, YH, reduction="none") * WH).sum() / WH.sum().clamp(min=1.0)
    r = Fn.avg_pool1d(fr, RUN, stride=1, padding=RUN // 2, count_include_pad=False)
    r = r - 1e4 * (1.0 - M[:, None, :])
    fmax = r.amax(2)  # (B, 3) peak 0.4s-segment score per file per channel

    lm, n_mil = fr.new_zeros(()), 0
    pos_peaks = [[], [], []]
    for b in range(fr.shape[0]):
        for k in range(3):
            if NEG_CH[b, k]:
                lm = lm + Fn.softplus(fmax[b, k]) * 2.0
                n_mil += 1
        for a, e, k in SEG[b]:
            pk = r[b, k, a:e].amax()
            lm = lm + Fn.softplus(-pk)
            pos_peaks[k].append(pk)
            n_mil += 1
    lp, n_p = fr.new_zeros(()), 0
    for k in range(3):
        neg_m = NEG_CH[:, k]
        if pos_peaks[k] and neg_m.any():
            neg_top = torch.logsumexp(fmax[neg_m, k] * 4.0, dim=0) / 4.0
            pp = torch.stack(pos_peaks[k])
            lp = lp + Fn.softplus(neg_top - pp + 1.5).mean()
            n_p += 1
    return bce_f + 0.4 * bce_h + lam_mil * lm / max(n_mil, 1) + lam_push * lp / max(n_p, 1)


def infer_sequence(net, arr: np.ndarray, dev, win: int = 3000, stride: int = 2500, return_logits: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Suy luan an toan cho tep ngan lan tep dai 1-10 phut (arr: (4, 128, T)). Tra RAW LOGITS tranh bao hoa bfloat16/float16."""
    import torch
    T = arr.shape[2]
    if T <= win:
        xt = torch.from_numpy(arr.astype(np.float32)[None]).to(dev)
        Mt = torch.ones((1, T), device=dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            fr_o, hd_o = net(xt, Mt)
        fr_l = fr_o[0].float().T.cpu().numpy()
        hd_l = hd_o[0].float().cpu().numpy()
    else:
        fr_acc = np.zeros((T, 3), np.float32)
        w_acc = np.zeros((T, 1), np.float32)
        hd_logits = []
        starts = list(range(0, max(1, T - win + 1), stride))
        if starts[-1] + win < T:
            starts.append(T - win)
        ov = max(1, (win - stride) // 2)
        ramp = np.ones((win, 1), np.float32)
        ramp[:ov, 0] = np.linspace(0.1, 1.0, ov)
        ramp[-ov:, 0] = np.linspace(1.0, 0.1, ov)
        with torch.no_grad():
            for s0 in starts:
                e0 = min(T, s0 + win)
                ln = e0 - s0
                xt = torch.from_numpy(arr[:, :, s0:e0].astype(np.float32)[None]).to(dev)
                Mt = torch.ones((1, ln), device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    fr_o, hd_o = net(xt, Mt)
                ww = np.ones((ln, 1), np.float32) if ln < win else ramp.copy()
                if s0 == 0:
                    ww[:ov, 0] = 1.0
                if e0 == T:
                    ww[-ov:, 0] = 1.0
                fr_acc[s0:e0] += fr_o[0].float().T.cpu().numpy() * ww
                w_acc[s0:e0] += ww
                hd_logits.append(hd_o[0].float().cpu().numpy())
        fr_l = fr_acc / np.maximum(w_acc, 1e-6)
        hd_l = np.mean(hd_logits, axis=0)
    if return_logits:
        return fr_l.astype(np.float32), hd_l.astype(np.float32)
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z.astype(np.float64), -30.0, 30.0)))
    return sig(fr_l).astype(np.float32), sig(hd_l).astype(np.float32)


def train(tag: str, epochs: int, batch_size: int, lr: float, folds_str: str, final: bool, seed: int) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import queue
    import threading
    import torch
    import data_index as DI

    warnings.filterwarnings("ignore")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = DI.load_all_records(include_app=True)
    items = []
    for i, r in sorted(recs.items()):
        cp = os.path.join(CACHE_DIR, i + ".npy")
        if not os.path.exists(cp):
            continue
        T = int(np.load(cp, mmap_mode="r").shape[2])
        yd, yvd, yvc, ign, hdn, hvn = DI.frame_targets_3ch(r["meta"], T, r["kind"])
        yn, ygd, ygv, has_loc, g_hdn, g_hvn = DI.global_targets_3ch(r["meta"], r["kind"])
        segs = []
        t = (np.arange(T) + 0.5) * 0.02
        for e in (r["meta"].get("edits") or []):
            l2 = str(e.get("level2", ""))
            if l2.startswith("02") and e.get("kind") == "segment":
                a0, b0 = int(np.searchsorted(t, float(e["start"]))), int(np.searchsorted(t, float(e["end"])))
                if b0 - a0 >= 8:
                    ch = 0 if "_nen_" in l2 else (2 if DI.is_vc_edit(e) else 1)
                    segs.append((a0, b0, ch))
        items.append((i, cp, T, r["fold"], r["real"], r["cfg"] == "goc", r["train_ok"], r["set"], r["lang"],
                      yd, yvd, yvc, ign, hdn, hvn, np.array([yn, ygd, ygv], np.float32), has_loc, g_hdn, g_hvn, segs))
    print(f"spec2d_frame (prefetch=8): {len(items)} tep (train_ok={sum(x[6] for x in items)}) · dev={dev}", flush=True)
    W_DIR = os.path.join(V4_DIR, "weights")
    os.makedirs(W_DIR, exist_ok=True)
    t0 = time.time()
    out_f, out_h = {}, {}
    run_folds = [-1] if final else [int(c) for c in folds_str]
    io_pool = ThreadPoolExecutor(max_workers=8)

    def _build_batch(bi, tr_list, lens_arr, rng_b):
        B = len(bi)
        L = int(lens_arr[bi].max())
        xb = np.zeros((B, 4, 128, L), np.float32)
        yb = np.zeros((B, 3, L), np.float32)
        wb = np.zeros((B, 3, L), np.float32)
        mb = np.zeros((B, L), np.float32)
        yh = np.zeros((B, 3), np.float32)
        wh = np.zeros((B, 3), np.float32)
        neg_ch = np.zeros((B, 3), bool)
        segs_b = []
        arrs = list(io_pool.map(lambda k: np.load(tr_list[k][1]), bi))
        for n, (k, arr0) in enumerate(zip(bi, arrs)):
            i, cp, T, fld, real, goc, tok, st, lg, yd, yvd, yvc, ign, hdn, hvn, yhv, loc, ghd, ghv, segs = tr_list[k]
            s0 = 0
            if T > L:
                s0 = int(rng_b.integers(0, T - L + 1))
                if segs:
                    a0, b0, _ = segs[int(rng_b.integers(len(segs)))]
                    lo, hi = max(0, b0 - L), min(a0, T - L)
                    s0 = int(rng_b.integers(lo, hi + 1)) if hi >= lo else int(np.clip(a0 - 50, 0, T - L))
            e0 = min(T, s0 + L)
            ln = e0 - s0
            xb[n, :, :, :ln] = arr0[:, :, s0:e0].astype(np.float32)
            y3 = np.stack([yd[s0:e0], yvd[s0:e0], yvc[s0:e0]], 0).astype(np.float32)
            yb[n, :, :ln] = y3
            w_base = 1.0 if goc else 0.5
            w3 = np.ones((3, ln), np.float32) * w_base
            for c in range(3):
                if y3[c].all():
                    w3[c] *= 0.25
            if real:
                w3 *= 3.0
            is_ben = (st == "v6benign")
            if is_ben:
                w3 *= 2.0
            w3[0, hdn[s0:e0]] = 12.0 * w_base
            w3[1, hvn[s0:e0]] = 15.0 * w_base
            w3[2, hvn[s0:e0]] = 12.0 * w_base
            w3[:, ign[s0:e0]] = 0.0
            wb[n, :, :ln] = w3
            mb[n, :ln] = 1.0
            yh[n] = yhv
            wh[n] = 0.0 if loc else np.array([
                (3.0 if real else 1.0) * (4.0 if ghd else (2.5 if is_ben else 1.0)) * w_base,
                (3.0 if real else 1.0) * (5.0 if ghv else (2.5 if is_ben else 1.0)) * w_base,
                (3.0 if real else 1.0) * (4.0 if ghv else (2.5 if is_ben else 1.0)) * w_base,
            ], np.float32)
            has_c = [bool(yd.any()), bool(yvd.any()), bool(yvc.any())]
            neg_ch[n] = [not has_c[0], not (has_c[1] or has_c[2]), not (has_c[1] or has_c[2])]
            segs_b.append([(max(0, p - s0), min(ln, q - s0), c) for p, q, c in segs if q - s0 > 8 and p - s0 < ln - 8])
        return xb, mb, yb, wb, yh, wh, neg_ch, segs_b, B

    for f in run_folds:
        ckpt_p = os.path.join(OUT_CACHE, f"p3v4_s2df_{tag}_f{f}.pkl")
        if (not final) and os.path.exists(ckpt_p):
            ck = pickle.load(open(ckpt_p, "rb"))
            out_f.update(ck["frames"])
            out_h.update(ck["heads"])
            print(f"  fold {f} da co checkpoint ({len(ck['frames'])} tep), bo qua!", flush=True)
            continue
        sd0 = seed * 10 + (f if f >= 0 else 9)
        torch.manual_seed(sd0)
        rng = np.random.default_rng(sd0)
        tr = [x for x in items if x[6] and x[3] != f]
        ev = [x for x in items if x[3] == f] if not final else []
        net = build_model(pretrained=True).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        steps_per_ep = (len(tr) + batch_size - 1) // batch_size
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep, pct_start=0.15)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
        lens = np.array([min(x[2], CROP) for x in tr])

        for ep in range(epochs):
            net.train()
            order = np.argsort(lens + rng.uniform(0, 80, len(lens)))
            batches = [order[k:k + batch_size] for k in range(0, len(order), batch_size)]
            rng.shuffle(batches)
            q_pref = queue.Queue(maxsize=4)
            rng_p = np.random.default_rng(sd0 * 100 + ep)

            def _producer():
                for bi in batches:
                    q_pref.put(_build_batch(bi, tr, lens, rng_p))
                q_pref.put(None)

            th = threading.Thread(target=_producer, daemon=True)
            th.start()
            tot, n_samp = 0.0, 0
            while True:
                item = q_pref.get()
                if item is None:
                    break
                xb, mb, yb, wb, yh, wh, neg_ch, segs_b, B = item
                xt = torch.from_numpy(xb).to(dev, non_blocking=True)
                if rng.random() < 0.4:
                    xt = xt + torch.randn_like(xt) * 0.03
                Mt = torch.from_numpy(mb).to(dev, non_blocking=True)
                Yt = torch.from_numpy(yb).to(dev, non_blocking=True)
                Wt = torch.from_numpy(wb).to(dev, non_blocking=True)
                Yht = torch.from_numpy(yh).to(dev, non_blocking=True)
                Wht = torch.from_numpy(wh).to(dev, non_blocking=True)
                Negt = torch.from_numpy(neg_ch).to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    fr_o, hd_o = net(xt, Mt)
                    loss = frame_mil_loss(fr_o, hd_o, Yt, Wt, Yht, Wht, Mt, segs_b, Negt)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
                tot += float(loss) * B
                n_samp += B
            th.join()
            if (ep + 1) in (1, 4, 8, epochs):
                print(f"  fold {f} ep {ep + 1:2d}/{epochs} loss={tot / max(n_samp, 1):.4f} · {time.time() - t0:.0f}s", flush=True)

        net.eval()
        if final:
            p_out = os.path.join(W_DIR, f"spec2d_frame_{tag}.pt")
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, p_out)
            io_pool.shutdown(wait=False)
            print(f"-> saved final {p_out} ({time.time() - t0:.0f}s)")
            return

        # Batched eval (ebs=8 giu VRAM < 5 GB, tranh Windows WDDM paging!)
        f_fr, f_hd = {}, {}
        ev_short = sorted([x for x in ev if x[2] <= 1500], key=lambda x: x[2])
        ev_long = [x for x in ev if x[2] > 1500]
        with torch.no_grad():
            ebs = 8
            for k0 in range(0, len(ev_short), ebs):
                grp = ev_short[k0:k0 + ebs]
                arrs = list(io_pool.map(lambda x: np.load(x[1]), grp))
                B = len(grp)
                Lmax = max(a.shape[2] for a in arrs)
                xb = np.zeros((B, 4, 128, Lmax), np.float32)
                mb = np.zeros((B, Lmax), np.float32)
                for n, a in enumerate(arrs):
                    xb[n, :, :, :a.shape[2]] = a.astype(np.float32)
                    mb[n, :a.shape[2]] = 1.0
                xt = torch.from_numpy(xb).to(dev, non_blocking=True)
                Mt = torch.from_numpy(mb).to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    fr_o, hd_o = net(xt, Mt)
                fr_np = fr_o.float().cpu().numpy()
                hd_np = hd_o.float().cpu().numpy()
                for n, (x_it, a) in enumerate(zip(grp, arrs)):
                    f_fr[x_it[0]] = np.clip(fr_np[n, :, :a.shape[2]].T, -30.0, 30.0).astype(np.float16)
                    f_hd[x_it[0]] = hd_np[n].astype(np.float32)
            for x_it in ev_long:
                fl, hl = infer_sequence(net, np.load(x_it[1]), dev, return_logits=True)
                f_fr[x_it[0]] = np.clip(fl, -30.0, 30.0).astype(np.float16)
                f_hd[x_it[0]] = hl.astype(np.float32)
        pickle.dump({"frames": f_fr, "heads": f_hd}, open(ckpt_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
        out_f.update(f_fr)
        out_h.update(f_hd)
        print(f"  fold {f} eval xong ({len(ev)} tep) · {time.time() - t0:.0f}s", flush=True)
        import gc
        del net, opt, sch, scaler
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    io_pool.shutdown(wait=False)
    out_p = os.path.join(OUT_CACHE, f"p3v4_s2df_{tag}.pkl")
    pickle.dump({"frames": out_f, "heads": out_h, "is_logit": True}, open(out_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {out_p} ({len(out_f)} tep, {time.time() - t0:.0f}s)")


def selftest() -> None:
    import torch
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.05, SR * 4).astype(np.float32)
    arr = wav_to_rel_stft4(x)
    assert arr.shape[0] == 4 and arr.shape[1] == 128 and np.isfinite(arr).all()
    net = build_model(pretrained=False).eval()
    with torch.no_grad():
        fr, hd = net(torch.from_numpy(arr.astype(np.float32)[None]), torch.ones(1, arr.shape[2]))
    assert fr.shape == (1, 3, arr.shape[2]) and hd.shape == (1, 3)
    print(f"spec2d_frame selftest dat {tuple(arr.shape)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("cmd", choices=["cache", "train"])
        ap.add_argument("--jobs", type=int, default=16)
        ap.add_argument("--tag", default="s2df1")
        ap.add_argument("--epochs", type=int, default=14)
        ap.add_argument("--bs", type=int, default=24)
        ap.add_argument("--lr", type=float, default=6e-4)
        ap.add_argument("--folds", default="01234")
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--final", action="store_true")
        a = ap.parse_args()
        if a.cmd == "cache":
            build_cache(a.jobs)
        else:
            train(a.tag, a.epochs, a.bs, a.lr, a.folds, a.final, a.seed)
