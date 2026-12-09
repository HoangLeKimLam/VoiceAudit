# -*- coding: utf-8 -*-
"""P3 v4 Nhanh 3 (CHU LUC — KHUNG + CA TEP): Bo thich nghi LoRA 6 tang (layers 6..11) tren mo hinh nen
`Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` (chay tu tang L6 -> khop dung hop dong `ctx` va RTF <= 0,05 cua CAY_PHAN_RA_V2 §3.6!).

Tai sao manh hon `p3_v3` va `fuse1`:
  1. `fuse1` cua P0 hoc truoc 20/10 khi WebRTC NS <= 2 con la 02 -> day nguong den len cao va lam nhieu LightGBM st2.
  2. `p3_v3` TCN chi thay XLS-R nen thanh 64 chieu PCA; LoRA 6 tang nhin TRUC TIEP 1024 chieu + tu hoc chu y cho:
     - tach WebRTC NS 0-2 (01) vs WebRTC NS 3 / AI denoiser / afftdn / rnnoise / noisereduce / WPE (02)
     - tach dich < 2 nc & doi toc do & doi luot nguoi noi (VietMed/AMI 01) vs dich >= 2 nc & chuyen giong AI VC (02)
  3. Dau ra 3 kenh tach bach (den, voi_dsp, voi_vc) o ca muc khung 20 ms lan dau ca tep (attentive silence/speech pooling)!
  4. Native LoRALinear (khong phu thuoc `peft` luc suy luan, merge W + alpha/r * B@A thanh trong so thuong -> 0 overhead!).
  5. Ham mat mat BCE trong so am cung + MIL 21 khung + Batch Top-Push Tail Loss (toi uu 0,5 % / 0,25 % vu oan).

CLI:
  python experts/P3/p3_v4/src/xlsr_lora.py train [--epochs 8] [--rank 16] [--tag lora1] [--folds 01234]
  python experts/P3/p3_v4/src/xlsr_lora.py train --final --tag lora1
  python experts/P3/p3_v4/src/xlsr_lora.py selftest"""
from __future__ import annotations

import argparse
import copy
import math
import os
import pickle
import sys
import time
import warnings

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), ".hf_cache"))

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
for p in (BASE, V2_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

L6_DIR = os.path.join(BASE, ".tmp_v6", "cache", "p3v4_l6")
OUT_CACHE = os.path.join(BASE, ".tmp_v6", "cache")
XLSR_REPO = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
CROP = 450     # 9 s max crop khi hoc -> batch 28 sieu nhanh tren RTX 5070 (~90% GPU util voi prefetch)
RUN = 21


class LoRALinear(nn.Module):
    """Linear dong bang + nhanh LoRA rank r (khong can thu vien ngoai; luu/nap sieu gon ~3 MB)."""
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, drop: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / rank
        self.drop = nn.Dropout(drop)
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + Fn.linear(Fn.linear(self.drop(x), self.A), self.B) * self.scale


class TCNBlock(nn.Module):
    def __init__(self, c: int, dil: int):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 5, padding=2 * dil, dilation=dil)
        self.c2 = nn.Conv1d(c, c, 1)
        self.n = nn.GroupNorm(8, c)
    def forward(self, x):
        return x + self.c2(Fn.gelu(self.n(self.c1(x))))


class XLSR6LoRA(nn.Module):
    """Chay layers[6..11] cua Gustking XLS-R voi LoRA rank=r + dau khung TCN + dau ca tep attentive pooling."""
    def __init__(self, base_layers: nn.ModuleList, d_model: int = 1024, rank: int = 16, ch: int = 192):
        super().__init__()
        self.layers = copy.deepcopy(base_layers)
        for p in self.layers.parameters():
            p.requires_grad = False
        for lay in self.layers:
            attn = lay.attention
            for attr in ("q_proj", "k_proj", "v_proj", "out_proj"):
                setattr(attn, attr, LoRALinear(getattr(attn, attr), rank=rank, alpha=rank * 2.0))
        self.norm = nn.LayerNorm(d_model)
        # Frame head: project 1024 -> ch -> dilated TCN -> 3 channels (den, voi_dsp, voi_vc)
        self.proj = nn.Sequential(nn.Conv1d(d_model, ch, 1), nn.GroupNorm(8, ch), nn.GELU(), nn.Dropout(0.1))
        self.tcn = nn.Sequential(*[TCNBlock(ch, d) for d in (1, 2, 4, 8, 16, 1, 4)])
        self.fr = nn.Conv1d(ch, 3, 1)
        # Attentive Multi-Head Global Pooling (4 heads -> silence / speech / artifact / peak focus!)
        self.att = nn.Sequential(nn.Linear(d_model, 256), nn.Tanh(), nn.Linear(256, 4))
        self.hd = nn.Sequential(
            nn.Linear(d_model * 5 + ch * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 3),
        )

    def forward(self, h6: torch.Tensor, mask: torch.Tensor):
        # h6: (B, T, 1024), mask: (B, T) 1=valid, 0=pad
        h = h6
        # Build 4D additive attention mask for padded tokens: (B, 1, 1, T)
        attn_mask = ((1.0 - mask)[:, None, None, :] * -1e4).to(h.dtype)
        for lay in self.layers:
            try:
                out = lay(h, attention_mask=attn_mask)
            except TypeError:
                out = lay(h)
            h = out[0] if isinstance(out, tuple) else out
        h = self.norm(h)                                              # (B, T, 1024)
        # Frame branch
        z = self.proj(h.transpose(1, 2))                              # (B, ch, T)
        z = self.tcn(z * mask[:, None, :])
        fr = self.fr(z)                                               # (B, 3, T)
        # Global branch: 4 attentive heads + unweighted std over valid frames + TCN mean/max
        a_logits = self.att(h) - 1e4 * (1.0 - mask[:, :, None])       # (B, T, 4)
        a_w = torch.softmax(a_logits, dim=1)                          # (B, T, 4)
        att_pool = torch.einsum("bth,btd->bhd", a_w, h).reshape(h.shape[0], -1)  # (B, 4*1024)
        mm = mask[:, :, None]
        mean_h = (h * mm).sum(1) / mm.sum(1).clamp(min=1.0)
        var_h = (((h - mean_h[:, None, :]) ** 2) * mm).sum(1) / mm.sum(1).clamp(min=1.0)
        std_h = torch.sqrt(var_h.clamp(min=1e-6))
        z_mm = mask[:, None, :]
        z_mean = (z * z_mm).sum(2) / z_mm.sum(2).clamp(min=1.0)
        z_max = (z - 1e4 * (1.0 - z_mm)).amax(2)
        g_feat = torch.cat([att_pool, std_h, z_mean, z_max], dim=1)
        hd = self.hd(g_feat)                                          # (B, 3)
        return fr, hd

    def trainable_state_dict(self) -> dict:
        """Chi luu trong so LoRA + dau (~6 MB thay vi 300 MB)!"""
        keep = {k for k, p in self.named_parameters() if p.requires_grad}
        # Include buffers of norm/proj/tcn/att/hd
        return {k: v.cpu() for k, v in self.state_dict().items() if k in keep or not k.startswith("layers.")}

    def load_trainable_state_dict(self, sd: dict) -> None:
        self.load_state_dict(sd, strict=False)

    @torch.no_grad()
    def infer_sequence(self, h6_np: np.ndarray, dev: torch.device, win: int = 1000, stride: int = 750, return_logits: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Suy luan an toan cho CA tep ngan lan tep dai 1-10 phut (cua so goi dau mem, khop OOF & san pham).
        Tra RAW LOGITS (fr_l (T, 3) float32, hd_l (3,) float32) de tranh bao hoa bfloat16/float16 o duoi 0,25%."""
        T = len(h6_np)
        if T <= win:
            xt = torch.from_numpy(h6_np.astype(np.float32)[None]).to(dev)
            Mt = torch.ones((1, T), device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                fr_o, hd_o = self(xt, Mt)
            fr_l = fr_o[0].float().T.cpu().numpy()
            hd_l = hd_o[0].float().cpu().numpy()
        else:
            fr_acc = np.zeros((T, 3), np.float32)
            w_acc = np.zeros((T, 1), np.float32)
            hd_logits = []
            starts = list(range(0, max(1, T - win + 1), stride))
            if starts[-1] + win < T:
                starts.append(T - win)
            ramp = np.ones((win, 1), np.float32)
            ov = max(1, (win - stride) // 2)
            ramp[:ov, 0] = np.linspace(0.1, 1.0, ov)
            ramp[-ov:, 0] = np.linspace(1.0, 0.1, ov)
            for s0 in starts:
                e0 = min(T, s0 + win)
                ln = e0 - s0
                xt = torch.from_numpy(h6_np[s0:e0].astype(np.float32)[None]).to(dev)
                Mt = torch.ones((1, ln), device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    fr_o, hd_o = self(xt, Mt)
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


def lora_loss(fr, hd, Y, W, YH, WH, M, SEG, NEG_F, NEG_H, lam_mil: float = 1.0, lam_push: float = 0.6):
    """BCE khung + BCE dau + MIL 21 khung + Batch Top-Push Tail Loss cho CA khung lan dau ca tep!"""
    bce_f = (Fn.binary_cross_entropy_with_logits(fr, Y, reduction="none") * W).sum() / W.sum().clamp(min=1.0)
    bce_h = (Fn.binary_cross_entropy_with_logits(hd, YH, reduction="none") * WH).sum() / WH.sum().clamp(min=1.0)
    r = Fn.avg_pool1d(fr, RUN, stride=1, padding=RUN // 2, count_include_pad=False)
    r = r - 1e4 * (1.0 - M[:, None, :])
    fmax = r.amax(2)

    lm, n_mil = fr.new_zeros(()), 0
    pos_peaks = [[], [], []]
    for b in range(fr.shape[0]):
        for k in range(3):
            if NEG_F[b, k]:
                lm = lm + Fn.softplus(fmax[b, k]) * 2.0
                n_mil += 1
        for a, e, k in SEG[b]:
            pk = r[b, k, a:e].amax()
            lm = lm + Fn.softplus(-pk)
            pos_peaks[k].append(pk)
            n_mil += 1
    # Top-push tail loss for frames AND global heads!
    lp, n_p = fr.new_zeros(()), 0
    for k in range(3):
        nf = NEG_F[:, k]
        if pos_peaks[k] and nf.any():
            ntop = torch.logsumexp(fmax[nf, k] * 4.0, dim=0) / 4.0
            lp = lp + Fn.softplus(ntop - torch.stack(pos_peaks[k]) + 1.5).mean()
            n_p += 1
        pos_h = (YH[:, k] > 0.5) & (WH[:, k] > 0)
        nh = NEG_H[:, k] & (WH[:, k] > 0)
        if pos_h.any() and nh.any():
            ntop_h = torch.logsumexp(hd[nh, k] * 4.0, dim=0) / 4.0
            lp = lp + Fn.softplus(ntop_h - hd[pos_h, k] + 1.5).mean()
            n_p += 1
    return bce_f + 0.6 * bce_h + lam_mil * lm / max(n_mil, 1) + lam_push * lp / max(n_p, 1)


def load_base_layers6():
    from transformers import Wav2Vec2Model
    from v6.product.tai_mo_hinh import MODELS
    m = Wav2Vec2Model.from_pretrained(XLSR_REPO, revision=MODELS[XLSR_REPO]).eval()
    return nn.ModuleList(list(m.encoder.layers[6:12]))


def train(tag: str, epochs: int, rank: int, bs: int, lr: float, folds_str: str, final: bool, seed: int) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import queue
    import threading
    import data_index as DI
    warnings.filterwarnings("ignore")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = DI.load_all_records(include_app=True)
    items = []
    for i, r in sorted(recs.items()):
        cp = os.path.join(L6_DIR, i + ".npy")
        if not os.path.exists(cp):
            continue
        T = int(np.load(cp, mmap_mode="r").shape[0])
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
    print(f"xlsr_lora (rank={rank}, prefetch=8): {len(items)} tep (train_ok={sum(x[6] for x in items)}) · dev={dev}", flush=True)
    base6 = load_base_layers6()
    W_DIR = os.path.join(V4_DIR, "weights")
    os.makedirs(W_DIR, exist_ok=True)
    t0 = time.time()
    out_f, out_h = {}, {}
    run_folds = [-1] if final else [int(c) for c in folds_str]
    io_pool = ThreadPoolExecutor(max_workers=8)

    def _build_batch(bi, tr_list, lens_arr, rng_b):
        B = len(bi)
        L = int(lens_arr[bi].max())
        xb = np.zeros((B, L, 1024), np.float32)
        yb = np.zeros((B, 3, L), np.float32)
        wb = np.zeros((B, 3, L), np.float32)
        mb = np.zeros((B, L), np.float32)
        yh = np.zeros((B, 3), np.float32)
        wh = np.zeros((B, 3), np.float32)
        neg_f = np.zeros((B, 3), bool)
        neg_h = np.zeros((B, 3), bool)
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
            xb[n, :ln] = arr0[s0:e0].astype(np.float32)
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
            neg_f[n] = [not has_c[0], not (has_c[1] or has_c[2]), not (has_c[1] or has_c[2])]
            neg_h[n] = [
                real or ghd or is_ben or (not yhv[0] and (yhv[1] > 0.5 or yhv[2] > 0.5)),
                real or ghv or is_ben or (yhv[0] > 0.5),
                real or ghv or is_ben or (yhv[0] > 0.5),
            ]
            segs_b.append([(max(0, p - s0), min(ln, q - s0), c) for p, q, c in segs if q - s0 > 8 and p - s0 < ln - 8])
        return xb, mb, yb, wb, yh, wh, neg_f, neg_h, segs_b, B

    for f in run_folds:
        ckpt_p = os.path.join(OUT_CACHE, f"p3v4_lora_{tag}_f{f}.pkl")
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
        net = XLSR6LoRA(base6, d_model=1024, rank=rank).to(dev)
        tr_params = [p for p in net.parameters() if p.requires_grad]
        print(f"  fold {f}: tr={len(tr)} ev={len(ev)} trainable_params={sum(p.numel() for p in tr_params)/1e6:.2f}M", flush=True)
        opt = torch.optim.AdamW(tr_params, lr=lr, weight_decay=1e-2)
        steps_ep = (len(tr) + bs - 1) // bs
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_ep, pct_start=0.15)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
        lens = np.array([min(x[2], CROP) for x in tr])

        for ep in range(epochs):
            net.train()
            order = np.argsort(lens + rng.uniform(0, 60, len(lens)))
            batches = [order[k:k + bs] for k in range(0, len(order), bs)]
            rng.shuffle(batches)
            q_pref = queue.Queue(maxsize=4)
            rng_p = np.random.default_rng(sd0 * 100 + ep)

            def _producer():
                for bi in batches:
                    q_pref.put(_build_batch(bi, tr, lens, rng_p))
                q_pref.put(None)

            th = threading.Thread(target=_producer, daemon=True)
            th.start()
            tot, n_s = 0.0, 0
            while True:
                item = q_pref.get()
                if item is None:
                    break
                xb, mb, yb, wb, yh, wh, neg_f, neg_h, segs_b, B = item
                xt = torch.from_numpy(xb).to(dev, non_blocking=True)
                Mt = torch.from_numpy(mb).to(dev, non_blocking=True)
                Yt = torch.from_numpy(yb).to(dev, non_blocking=True)
                Wt = torch.from_numpy(wb).to(dev, non_blocking=True)
                Yht = torch.from_numpy(yh).to(dev, non_blocking=True)
                Wht = torch.from_numpy(wh).to(dev, non_blocking=True)
                NFt = torch.from_numpy(neg_f).to(dev, non_blocking=True)
                NHt = torch.from_numpy(neg_h).to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    fr_o, hd_o = net(xt, Mt)
                    loss = lora_loss(fr_o, hd_o, Yt, Wt, Yht, Wht, Mt, segs_b, NFt, NHt)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(tr_params, 3.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
                tot += float(loss) * B
                n_s += B
            th.join()
            print(f"  fold {f} ep {ep + 1:2d}/{epochs} loss={tot / max(n_s, 1):.4f} · {time.time() - t0:.0f}s", flush=True)

        net.eval()
        if final:
            p_out = os.path.join(W_DIR, f"xlsr_lora_{tag}.pt")
            torch.save({"rank": rank, "state_dict": net.trainable_state_dict()}, p_out)
            io_pool.shutdown(wait=False)
            print(f"-> saved final {p_out} ({time.time() - t0:.0f}s)")
            return

        # Batched eval (ebs=8 giu VRAM < 5 GB, tranh Windows WDDM paging!)
        f_fr, f_hd = {}, {}
        ev_short = sorted([x for x in ev if x[2] <= 1000], key=lambda x: x[2])
        ev_long = [x for x in ev if x[2] > 1000]
        with torch.no_grad():
            ebs = 8
            for k0 in range(0, len(ev_short), ebs):
                grp = ev_short[k0:k0 + ebs]
                arrs = list(io_pool.map(lambda x: np.load(x[1]), grp))
                B = len(grp)
                Lmax = max(len(a) for a in arrs)
                xb = np.zeros((B, Lmax, 1024), np.float32)
                mb = np.zeros((B, Lmax), np.float32)
                for n, a in enumerate(arrs):
                    xb[n, :len(a)] = a.astype(np.float32)
                    mb[n, :len(a)] = 1.0
                xt = torch.from_numpy(xb).to(dev, non_blocking=True)
                Mt = torch.from_numpy(mb).to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    fr_o, hd_o = net(xt, Mt)
                fr_np = fr_o.float().cpu().numpy()
                hd_np = hd_o.float().cpu().numpy()
                for n, (x_it, a) in enumerate(zip(grp, arrs)):
                    f_fr[x_it[0]] = np.clip(fr_np[n, :, :len(a)].T, -30.0, 30.0).astype(np.float16)
                    f_hd[x_it[0]] = hd_np[n].astype(np.float32)
            for x_it in ev_long:
                fl, hl = net.infer_sequence(np.load(x_it[1]), dev, return_logits=True)
                f_fr[x_it[0]] = np.clip(fl, -30.0, 30.0).astype(np.float16)
                f_hd[x_it[0]] = hl.astype(np.float32)
        pickle.dump({"frames": f_fr, "heads": f_hd}, open(ckpt_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
        out_f.update(f_fr)
        out_h.update(f_hd)
        print(f"  fold {f} eval xong ({len(ev)} tep, short={len(ev_short)}, long={len(ev_long)}) · {time.time() - t0:.0f}s", flush=True)
        import gc
        del net, opt, sch, scaler
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    io_pool.shutdown(wait=False)
    out_p = os.path.join(OUT_CACHE, f"p3v4_lora_{tag}.pkl")
    pickle.dump({"frames": out_f, "heads": out_h, "rank": rank, "is_logit": True}, open(out_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {out_p} ({len(out_f)} tep, {time.time() - t0:.0f}s)")


def selftest() -> None:
    lin = nn.Linear(32, 32)
    ll = LoRALinear(lin, rank=4)
    x = torch.randn(2, 10, 32)
    # Initial B=0 -> exact identity with base linear
    assert torch.allclose(ll(x), lin(x), atol=1e-6)
    print("xlsr_lora selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("cmd", choices=["train"])
        ap.add_argument("--tag", default="lora1")
        ap.add_argument("--epochs", type=int, default=8)
        ap.add_argument("--rank", type=int, default=16)
        ap.add_argument("--bs", type=int, default=20)
        ap.add_argument("--lr", type=float, default=4e-4)
        ap.add_argument("--folds", default="01234")
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--final", action="store_true")
        a = ap.parse_args()
        train(a.tag, a.epochs, a.rank, a.bs, a.lr, a.folds, a.final, a.seed)
