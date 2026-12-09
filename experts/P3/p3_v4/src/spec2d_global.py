# -*- coding: utf-8 -*-
"""P3 v4 Nhanh 1 (CA TEP): Energy-Sorted 256x256 2D Spectrogram Pretrained CNN (`timm`) cho dau `nen`, `giong_dsp`, `giong_vc`.

Y tuong vat ly:
  Sap xep cac khung STFT 512-FFT (256 o tan so tuyen tinh 31-8000 Hz) theo thu tu tang dan nang luong khung E(t):
    - Ben trai (cot 0..64): khung khoang lang sau nhat -> lo ro san nhieu, musical noise, cat dai WebRTC NS2 vs NS3, gating.
    - Giua (cot 64..128): chuyen tiep am / duoi vang -> lo ro khu vang WPE va attack/release bo khu on.
    - Ben phai (cot 128..255): khung tieng noi manh -> lo ro meo hai am, lech formant / asetrate, lam muot vocoder VC.
  3 kenh anh (256 x 256):
    0: log-STFT tru muc noi q90 (bat bien am luong, giu nguyen do sau khoang lang va do doc tan so)
    1: |delta theo thoi gian| truoc khi sap xep (nhay nhot musical noise / gating)
    2: delta theo tan so (do sac net hai am / lo pho / lam muot vocoder)
  Mo hinh nen DA HUAN LUYEN SAN (luat cung 1): timm (`convnext_nano` / `resnet34d`), hoc 5 fold theo NGUOI NOI,
  ham mat mat BCE trong so am cung + Top-Push Tail Loss (toi uu truc tiep TPR o phan vi 99,75 % tep that).
  Toc do CPU tren tep 300 s: ~0,04 s (RTF ~0,00013!).

CLI:
  python experts/P3/p3_v4/src/spec2d_global.py cache [--jobs 16]
  python experts/P3/p3_v4/src/spec2d_global.py train [--arch convnext_nano] [--epochs 14] [--tag cnx] [--folds 01234]
  python experts/P3/p3_v4/src/spec2d_global.py train --final --arch convnext_nano --tag cnx
  python experts/P3/p3_v4/src/spec2d_global.py selftest"""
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

CACHE_DIR = os.path.join(BASE, ".tmp_v6", "cache", "p3v4_spec2d")
OUT_CACHE = os.path.join(BASE, ".tmp_v6", "cache")
SR = 16000
NFFT = 512
HOP = 160       # 10 ms de giau khung khoang lang
IMG_W = 256
EPS = 1e-10


def wav_to_sorted_spec(x: np.ndarray, max_sec: float = 60.0) -> np.ndarray:
    """Tin hieu 16 kHz float -> anh (3, 256, 256) float16 sap xep theo nang luong khung (ham thuan)."""
    x = np.asarray(x, np.float32)
    max_n = int(max_sec * SR)
    if len(x) > max_n:
        # Tep dai (1-10 phut): lay 3 khuc deu 20 s (dau, giua, cuoi) -> toc do on dinh, phu du toan tep
        c = max_n // 3
        m0 = (len(x) - c) // 2
        x = np.concatenate([x[:c], x[m0:m0 + c], x[-c:]])
    if len(x) < NFFT + HOP * 4:
        x = np.pad(x, (0, NFFT + HOP * 4 - len(x)))
    T = (len(x) - NFFT) // HOP + 1
    idx = (np.arange(T)[:, None] * HOP) + np.arange(NFFT)[None, :]
    win = np.hanning(NFFT).astype(np.float32)
    fr = x[idx] * win[None, :]
    P = (np.abs(np.fft.rfft(fr, NFFT, axis=1)) ** 2).astype(np.float32) + EPS      # (T, 257)
    L = 10.0 * np.log10(P[:, 1:257])                                               # (T, 256), 31.25..8000 Hz
    E = 10.0 * np.log10(P[:, 3:].mean(1) + EPS)                                    # (T,)
    e90 = float(np.quantile(E, 0.90))
    Ln = np.clip(L - e90, -85.0, 20.0)
    Dt = np.zeros_like(Ln)
    if T > 1:
        Dt[:-1] = np.clip(np.abs(np.diff(L, axis=0)), 0.0, 35.0)
        Dt[-1] = Dt[-2]
    Df = np.zeros_like(Ln)
    Df[:, :-1] = np.clip(np.diff(L, axis=1), -25.0, 25.0)
    Df[:, -1] = Df[:, -2]

    order = np.argsort(E, kind="mergesort")
    Ln, Dt, Df = Ln[order], Dt[order], Df[order]

    # Gom vao dung IMG_W = 256 thung phan vi nang luong (trung binh moi thung)
    if T >= IMG_W:
        splits = np.linspace(0, T, IMG_W + 1, dtype=int)
        # Vectorized via add.reduceat
        starts = splits[:-1]
        counts = np.maximum(splits[1:] - starts, 1)[:, None].astype(np.float32)
        c0 = np.add.reduceat(Ln, starts, axis=0) / counts
        c1 = np.add.reduceat(Dt, starts, axis=0) / counts
        c2 = np.add.reduceat(Df, starts, axis=0) / counts
    else:
        grid = np.linspace(0, T - 1, IMG_W)
        lo = np.floor(grid).astype(int)
        hi = np.minimum(lo + 1, T - 1)
        a = (grid - lo)[:, None].astype(np.float32)
        c0 = Ln[lo] * (1 - a) + Ln[hi] * a
        c1 = Dt[lo] * (1 - a) + Dt[hi] * a
        c2 = Df[lo] * (1 - a) + Df[hi] * a

    # (3, F=256, W=256), chuan hoa ve ~[-2, 2]
    img = np.stack([(c0.T + 30.0) / 20.0, (c1.T - 4.0) / 4.0, c2.T / 6.0], axis=0)
    return np.nan_to_num(img, nan=0.0, posinf=4.0, neginf=-4.0).astype(np.float16)


def _cache_job(args: tuple) -> str:
    rid, wav = args
    outp = os.path.join(CACHE_DIR, rid + ".npy")
    if os.path.exists(outp):
        return "co"
    try:
        from feats import read_wav
        x = read_wav(wav)
        np.save(outp, wav_to_sorted_spec(x))
        return "ok"
    except Exception as ex:  # noqa: BLE001
        return f"loi {rid}: {ex}"


def build_cache(jobs: int = 16) -> None:
    from collections import Counter
    from multiprocessing import Pool
    import data_index as DI
    os.makedirs(CACHE_DIR, exist_ok=True)
    recs = DI.load_all_records(include_app=True)
    tasks = [(i, r["wav"]) for i, r in recs.items()]
    print(f"spec2d cache: {len(tasks)} tep", flush=True)
    c = Counter()
    t0 = time.time()
    with Pool(jobs) as pool:
        for n, res in enumerate(pool.imap_unordered(_cache_job, tasks, chunksize=16)):
            c[res if not res.startswith("loi") else "loi"] += 1
            if res.startswith("loi") and c["loi"] <= 5:
                print(res, flush=True)
            if (n + 1) % 3000 == 0:
                print(f"  {n + 1}/{len(tasks)} {dict(c)} · {time.time() - t0:.0f}s", flush=True)
    print(f"xong cache {dict(c)} · {time.time() - t0:.0f}s")


def build_net(arch: str = "convnext_nano", pretrained: bool = True):
    import timm
    import torch.nn as nn
    m = timm.create_model(arch, pretrained=pretrained, in_chans=3, num_classes=3, drop_rate=0.2)
    return m


def tail_push_loss(logits, targets, weights, neg_mask_per_class, lam_tail: float = 0.6, tau: float = 4.0, margin: float = 1.5):
    """BCE trong so + Batch Top-Push Tail Loss (toi uu truc tiep TPR o duoi vu oan 0,25 %)."""
    import torch
    import torch.nn.functional as Fn
    bce = (Fn.binary_cross_entropy_with_logits(logits, targets, reduction="none") * weights).sum() / weights.sum().clamp(min=1.0)
    lt = logits.new_zeros(())
    cnt = 0
    for k in range(3):
        pos = targets[:, k] > 0.5
        neg = neg_mask_per_class[:, k]
        if pos.any() and neg.any():
            # Smooth max tren cac tep AM (tap trung vao 1-3 tep am cao nhat trong batch)
            nl = logits[neg, k]
            neg_top = torch.logsumexp(nl * tau, dim=0) / tau
            pl = logits[pos, k]
            lt = lt + Fn.softplus((neg_top - pl + margin)).mean()
            cnt += 1
    return bce + lam_tail * (lt / max(cnt, 1))


def augment_spec(x):
    """Tang cuong nhe bao toan vat ly: KHONG dich tan so; chi nhieu nho + che manh nho cot/hang nhe."""
    import torch
    # x: (B, 3, 256, 256)
    if torch.rand(1).item() < 0.6:
        # Dich chuyen nhe muc nen tong the (channel 0) +- 0.15 (~3 dB)
        shift = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5) * 0.3
        x = x.clone()
        x[:, 0:1] = x[:, 0:1] + shift
    if torch.rand(1).item() < 0.5:
        x = x + torch.randn_like(x) * 0.03
    if torch.rand(1).item() < 0.4:
        # SpecAugment cot (che 1 dai phan vi nho <= 16 cot)
        w = int(torch.randint(4, 16, (1,)).item())
        c0 = int(torch.randint(0, 256 - w, (1,)).item())
        x = x.clone()
        x[:, :, :, c0:c0 + w] = 0.0
    return x


class _SpecDS:
    """Dataset top-level (Windows spawn-safe cho DataLoader)."""
    def __init__(self, sub):
        self.sub = sub

    def __len__(self):
        return len(self.sub)

    def __getitem__(self, idx):
        i, cp, f, real, goc, tok, st, lg, yn, ygd, ygv, loc, hdn, hvn = self.sub[idx]
        img = np.load(cp).astype(np.float32)
        y = np.array([yn, ygd, ygv], np.float32)
        w_base = 1.0 if goc else 0.5
        is_ben = (st == "v6benign")
        w0 = (3.0 if real else 1.0) * (4.0 if hdn else (2.5 if is_ben else 1.0)) * w_base
        w1 = (3.0 if real else 1.0) * (5.0 if hvn else (2.5 if is_ben else 1.0)) * w_base
        w2 = (3.0 if real else 1.0) * (4.0 if hvn else (2.5 if is_ben else 1.0)) * w_base
        w = np.array([w0, w1, w2], np.float32)
        neg = np.array([
            real or hdn or is_ben or (not yn and (ygd or ygv)),
            real or hvn or is_ben or bool(yn),
            real or hvn or is_ben or bool(yn),
        ], bool)
        return img, y, w, neg, idx


def train(arch: str, tag: str, epochs: int, batch_size: int, lr: float, folds_str: str, final: bool, seed: int) -> None:
    import torch
    from torch.utils.data import DataLoader
    import data_index as DI

    warnings.filterwarnings("ignore")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = DI.load_all_records(include_app=True)
    rows = []
    for i, r in sorted(recs.items()):
        cp = os.path.join(CACHE_DIR, i + ".npy")
        if not os.path.exists(cp):
            continue
        yn, ygd, ygv, has_loc, hdn, hvn = DI.global_targets_3ch(r["meta"], r["kind"])
        rows.append((i, cp, r["fold"], r["real"], r["cfg"] == "goc", r["train_ok"], r["set"], r["lang"],
                     yn, ygd, ygv, has_loc, hdn, hvn))
    print(f"spec2d_global [{arch}] {len(rows)} tep (train_ok & !loc: {sum(x[5] and not x[11] for x in rows)}) · dev={dev}", flush=True)

    t0 = time.time()
    oof_l = np.zeros((len(rows), 3), np.float32)
    run_folds = [-1] if final else [int(c) for c in folds_str]
    W_DIR = os.path.join(V4_DIR, "weights")
    os.makedirs(W_DIR, exist_ok=True)

    for f in run_folds:
        torch.manual_seed(seed * 10 + (f if f >= 0 else 9))
        np.random.seed(seed * 10 + (f if f >= 0 else 9))
        tr_sub = [x for x in rows if x[5] and (not x[11]) and (x[2] != f)]
        te_idx = [idx for idx, x in enumerate(rows) if x[2] == f] if not final else []
        tr_ld = DataLoader(_SpecDS(tr_sub), batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
        net = build_net(arch, pretrained=True).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-2)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tr_ld), pct_start=0.15)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

        for ep in range(epochs):
            net.train()
            tot, nb = 0.0, 0
            for img, y, w, neg, _ in tr_ld:
                img = augment_spec(img.to(dev, non_blocking=True))
                y, w, neg = y.to(dev, non_blocking=True), w.to(dev, non_blocking=True), neg.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    out = net(img)
                    loss = tail_push_loss(out, y, w, neg)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
                tot += float(loss)
                nb += 1
            if (ep + 1) in (1, 5, 10, epochs):
                print(f"  fold {f} ep {ep + 1:2d}/{epochs} loss={tot / max(nb, 1):.4f} · {time.time() - t0:.0f}s", flush=True)

        net.eval()
        if final:
            p_out = os.path.join(W_DIR, f"spec2d_{tag}.pt")
            torch.save({"arch": arch, "state_dict": {k: v.cpu() for k, v in net.state_dict().items()}}, p_out)
            print(f"-> saved final {p_out} ({time.time() - t0:.0f}s)")
            return

        te_sub = [rows[idx] for idx in te_idx]
        te_ld = DataLoader(_SpecDS(te_sub), batch_size=batch_size * 2, shuffle=False, num_workers=4, pin_memory=True)
        preds_l = []
        with torch.no_grad():
            for img, *_ in te_ld:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    lo = net(img.to(dev, non_blocking=True))
                preds_l.append(lo.float().cpu().numpy())
        oof_l[te_idx] = np.vstack(preds_l)
        # Quick fold AUC diagnostic on natvi/naten goc (dung raw logits, khong bao hoa!)
        for lg in ("vi", "en"):
            mask_r = [k for k in te_idx if rows[k][4] and rows[k][3] and rows[k][7] == lg and rows[k][6] in ("v6natvi", "v6naten")]
            mask_n = [k for k in te_idx if rows[k][4] and rows[k][8] == 1 and rows[k][7] == lg and rows[k][6] in ("v6natvi", "v6naten")]
            mask_g = [k for k in te_idx if rows[k][4] and (rows[k][9] == 1 or rows[k][10] == 1) and rows[k][7] == lg and rows[k][6] in ("v6natvi", "v6naten")]
            if mask_r and mask_n:
                from evalp3 import auc
                an = auc(oof_l[mask_n, 0], oof_l[mask_r, 0])
                ag = auc(np.maximum(oof_l[mask_g, 1], oof_l[mask_g, 2]), np.maximum(oof_l[mask_r, 1], oof_l[mask_r, 2])) if mask_g else float("nan")
                print(f"  fold {f} [{lg}] OOF AUC: nen={an:.4f} · giong={ag:.4f}", flush=True)
        import gc
        del net, opt, sch, scaler
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    oof_p = (1.0 / (1.0 + np.exp(-np.clip(oof_l.astype(np.float64), -30.0, 30.0)))).astype(np.float32)
    out_p = os.path.join(OUT_CACHE, f"p3v4_spec2d_{tag}.pkl")
    pickle.dump({
        "ids": [x[0] for x in rows], "P": oof_p, "L": oof_l, "arch": arch,
        "fold": np.array([x[2] for x in rows], np.int8), "set": np.array([x[6] for x in rows]),
    }, open(out_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {out_p} ({len(rows)} tep, {time.time() - t0:.0f}s)")


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.05, SR * 4).astype(np.float32)
    img = wav_to_sorted_spec(x)
    assert img.shape == (3, 256, 256) and np.isfinite(img).all()
    x_long = rng.normal(0, 0.05, SR * 300).astype(np.float32)
    t0 = time.perf_counter()
    imgL = wav_to_sorted_spec(x_long)
    dt = time.perf_counter() - t0
    assert imgL.shape == (3, 256, 256) and dt < 1.0
    print(f"spec2d_global selftest dat (300s feat time={dt:.3f}s)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("cmd", choices=["cache", "train"])
        ap.add_argument("--jobs", type=int, default=16)
        ap.add_argument("--arch", default="convnext_nano")
        ap.add_argument("--tag", default="cnx")
        ap.add_argument("--epochs", type=int, default=14)
        ap.add_argument("--bs", type=int, default=64)
        ap.add_argument("--lr", type=float, default=3e-4)
        ap.add_argument("--folds", default="01234")
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--final", action="store_true")
        a = ap.parse_args()
        if a.cmd == "cache":
            build_cache(a.jobs)
        else:
            train(a.arch, a.tag, a.epochs, a.bs, a.lr, a.folds, a.final, a.seed)
