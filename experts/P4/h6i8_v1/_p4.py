# -*- coding: utf-8 -*-
"""BAN SAO NGUYEN VAN cac ham P4 ma OOF H6I8_DAYDU dung (chi doi ten import / ten ham trung), de goi chay doc lap khoi kho:
  arm_verify.py  : _logit, _band_floor, _mfcc_mean, _f0, _vad, peak_feats      (C.DT -> DT)
  arm_surprise.py: lagged, surprise
  cham_bo_moi.py : ra_khung, cham
  n1111/m01_nen_vi/a1.py : dinh, cua_so (A1), fe-mel, mo_hinh (A1; WhisperEncoder dung tu config whisper-small, 6 tang, thay from_pretrained hub)
  n1111/m01_nen_vi/a2z.py: cua_so (-> cua_so_z), fbank, k_ra, mo_hinh (nap=False)
  n1111/q03_xoa_tvien/x0.py: dinh (-> dinh_x), lg (-> lg_x)
  common.peaks; HGB / Ridge: sklearn."""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.signal import find_peaks, stft

HERE = os.path.dirname(os.path.abspath(__file__))
DT, MAXD = 0.02, 0.3 / 0.02
SR, HALF, GAP = 16000, 0.30, 0.01
EPS = 1e-4
NF = 44
HOP, WIN_A1, NL = 320, 0.6, 6
L_A1 = int(2 * WIN_A1 * SR)
L_Z = int(2 * 1.0 * SR)
SAN = 0.02


def peaks(p: np.ndarray, k: int = 8, floor: float = 0.02) -> np.ndarray:
    """= common.peaks"""
    pk, pr = find_peaks(p.astype(float), height=floor, distance=MAXD)
    return pk[np.argsort(-pr["peak_heights"])][:k]


def _logit(p):
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _band_floor(x: np.ndarray) -> np.ndarray:
    """phan vi 10 % cua cong suat log theo 8 dai (san nhieu), x >= 0,2 s."""
    f, t, Z = stft(x, SR, nperseg=512, noverlap=352)
    P = np.log(np.abs(Z) ** 2 + 1e-10)
    bands = np.array_split(np.arange(len(f)), 8)
    return np.array([np.quantile(P[b].mean(0), 0.1) for b in bands])


def _mfcc_mean(x: np.ndarray) -> np.ndarray:
    import librosa
    return librosa.feature.mfcc(y=x, sr=SR, n_mfcc=13, n_fft=512, hop_length=160).mean(1)


def _f0(x: np.ndarray) -> tuple[float, float]:
    import librosa
    f0 = librosa.yin(x, fmin=70, fmax=400, sr=SR, frame_length=1024, hop_length=160)
    return float(np.median(f0)), float((f0 < 390).mean())


def _vad(x: np.ndarray) -> np.ndarray:
    """1 / 0 moi 30 ms (webrtcvad muc 2)."""
    import webrtcvad
    v = webrtcvad.Vad(2)
    n = int(SR * 0.03)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    return np.array([v.is_speech(pcm[k:k + n].tobytes(), SR) for k in range(0, len(pcm) - n + 1, n)], np.float32)


def peak_feats(x: np.ndarray, z: np.ndarray, p6: np.ndarray, surp: np.ndarray | None, t: int, chan: int) -> np.ndarray:
    """Dac trung mot dinh tai khung t (ham thuan; x am thanh 16 kHz, z khung XLS-R, p6 (T, 6) fuse1, surp (T,) hoac None)."""
    T = len(p6)
    c = int((t + 0.5) * DT * SR)
    L = x[max(0, c - int((HALF + GAP) * SR)):max(0, c - int(GAP * SR))]
    R = x[min(len(x), c + int(GAP * SR)):min(len(x), c + int((HALF + GAP) * SR))]
    if len(L) < SR // 5 or len(R) < SR // 5:
        pad = int(SR * HALF)
        L = np.pad(L, (max(0, pad - len(L)), 0)) if len(L) < pad else L
        R = np.pad(R, (0, max(0, pad - len(R)))) if len(R) < pad else R
    rms = lambda s: 10 * np.log10(np.mean(s ** 2) + 1e-10)                                        # noqa: E731
    zcr = lambda s: float(np.mean(np.abs(np.diff(np.sign(s))) > 0))                               # noqa: E731
    fl, fr = _band_floor(L), _band_floor(R)
    ml, mr = _mfcc_mean(L), _mfcc_mean(R)
    f0l, vl = _f0(L); f0r, vr = _f0(R)
    # gian doan mau sat moc (±10 ms) so voi ±300 ms
    d = np.abs(np.diff(x[max(0, c - int(0.3 * SR)):c + int(0.3 * SR)]))
    mid = len(d) // 2
    disc = float(d[max(0, mid - 160):mid + 160].max() / (np.median(d) + 1e-8)) if len(d) > 400 else 0.0
    # flux pho tai moc / trung vi flux ca tep (kieu flux_moc)
    w = x[max(0, c - 512):c + 512]
    fx = 0.0
    if len(w) >= 1024:
        a, b = np.abs(np.fft.rfft(w[:512] * np.hanning(512))), np.abs(np.fft.rfft(w[512:1024] * np.hanning(512)))
        fx = float(np.linalg.norm(np.log(b + 1e-6) - np.log(a + 1e-6)))
    # VAD quanh moc (±1 s)
    seg = x[max(0, c - SR):c + SR]
    v = _vad(seg) if len(seg) >= 960 else np.zeros(1, np.float32)
    mv = len(v) // 2
    v_l, v_r = float(v[max(0, mv - 10):mv].mean() if mv else 0), float(v[mv:mv + 10].mean() if mv < len(v) else 0)
    tr = np.flatnonzero(np.diff(v) != 0)
    dist_tr = float(np.min(np.abs(tr - mv)) * 0.03) if len(tr) else 1.0
    # khung XLS-R trai / phai (±10 khung)
    k = 10
    zl, zr = z[max(0, t - k):t], z[t + 1:t + 1 + k]
    zl = zl if len(zl) else z[:1]; zr = zr if len(zr) else z[-1:]
    zd = float(np.linalg.norm(zl.mean(0) - zr.mean(0)))
    zs = float(np.log((zl.std(0).mean() + 1e-6) / (zr.std(0).mean() + 1e-6)))
    # fuse1 quanh dinh
    col = p6[:, chan].astype(np.float32)
    loc = col[max(0, t - 50):t + 50]
    zsc = float((col[t] - loc.mean()) / (loc.std() + 1e-6))
    other = p6[t, :2].astype(np.float32)
    s_at = float(surp[t]) if surp is not None and t < len(surp) else 0.0
    s_loc = float(surp[max(0, t - 25):t + 25].mean()) if surp is not None else 0.0
    return np.array([
        chan, col[t], _logit(col[t]), zsc, float(col.max()), float(col[t] / (col.max() + 1e-6)), other[0], other[1], p6[t, 2], p6[t, 3], p6[t, 4],
        t * DT, (T - t) * DT, T * DT,
        rms(L), rms(R), rms(L) - rms(R), zcr(L), zcr(R),
        float(np.abs(fl - fr).mean()), float((fl - fr).mean()), float(fl.mean()), float(fr.mean()),
        float(np.linalg.norm(ml - mr)), float(np.linalg.norm(ml[1:] - mr[1:])),
        f0l, f0r, 12 * np.log2((f0l + 1) / (f0r + 1)), vl, vr,
        disc, fx, v_l, v_r, v_l - v_r, dist_tr,
        zd, zs, s_at, s_loc, float(np.log1p(len(L))), float(np.log1p(len(R))), float(vl * vr), float(abs(rms(L) - rms(R)) > 6)], np.float32)



def lagged(z: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """(X: (T-K, K*d) cac khung truoc, Y: (T-K, d) khung hien tai) (ham thuan)."""
    X = np.concatenate([z[k:len(z) - K + k] for k in range(K)], 1)
    return X, z[K:]


def surprise(z: np.ndarray, m: Ridge, K: int, c: float) -> np.ndarray:
    """p_t (T,) trong 0-1; K khung dau = 0 (ham thuan khi m co dinh)."""
    X, Y = lagged(z, K)
    s = ((Y - m.predict(X)) ** 2).sum(1)
    s = s / (np.median(s) + 1e-6)
    return np.r_[np.zeros(K, np.float32), (1 - np.exp(-s / c)).astype(np.float32)]



def ra_khung(o: dict, pv: np.ndarray, chan: int, P: np.ndarray) -> None:
    """dat diem dinh vao P[:, chan] nhu arm_verify.fit: khung dinh = p, hai khung ke = 0,7 p (lay max) (ham thuan)."""
    m = o["c"] == chan
    for t, p in zip(o["t"][m], pv):
        P[t, chan] = max(P[t, chan], p)
        for dt in (-1, 1):
            if 0 <= t + dt < len(P):
                P[t + dt, chan] = max(P[t + dt, chan], 0.7 * p)


def cham(o: dict, mg: list, mx, w_xoa: float = 0.5) -> np.ndarray:
    """(T, 2): cot ghep = trung binh logit cua 3 ban P (moi seed), cot xoa = w*logit(HGB can lop) + (1-w)*logit(p6 cot 1) (w 0,5 = nhu fcombo)."""
    T = o["T"]
    Ps = []
    for m in mg:
        P = np.zeros((T, 2), np.float32)
        if (o["c"] == 0).any():
            ra_khung(o, m.predict_proba(o["X"][o["c"] == 0])[:, 1], 0, P)
        Ps.append(P[:, 0])
    out = np.zeros((T, 2), np.float32)
    out[:, 0] = 1 / (1 + np.exp(-np.mean([_logit(p) for p in Ps], 0)))
    if (o["c"] == 1).any():
        Xm = o["X"][o["c"] == 1]
        pv = 1 / (1 + np.exp(-(w_xoa * _logit(mx.predict_proba(Xm)[:, 1]) + (1 - w_xoa) * _logit(Xm[:, 1]))))
        P = np.zeros((T, 2), np.float32)
        ra_khung(o, pv, 1, P)
        out[:, 1] = P[:, 1]                                          # khong co dinh xoa -> 0, nhu arm_verify.fit
    return out



# ---- a1
def dinh(c: np.ndarray) -> np.ndarray:
    """khung ung vien kenh 0 cua mot OOF verify: cuc dai dia phuong > 2e-4 (ra_khung dat p o dinh, 0,7 p hai ben) (ham thuan)."""
    c = np.asarray(c, np.float32)
    l = np.r_[-1, c[:-1]]; r = np.r_[c[1:], -1]
    return np.where((c > 2e-4) & (c >= l) & (c >= r))[0]


def cua_so_a1(n: int, ts) -> tuple[int, np.ndarray, np.ndarray]:
    """nhu k01 wh.cua_so: do dai W, diem bat dau, chi so khung (20 ms) cua ung vien trong cua so (ham thuan)."""
    T = n // HOP; W = min(L_A1, T * HOP)
    st = np.array([int(np.clip(int(t) * HOP - W // 2, 0, T * HOP - W)) for t in ts], np.int64)
    return W, st, np.array([(int(t) * HOP - s) // HOP for t, s in zip(ts, st)], np.int64)


def mel(F, xs: list) -> np.ndarray:
    M = F(xs, sampling_rate=SR, return_tensors="np", padding="longest").input_features
    return M[..., : M.shape[-1] // 2 * 2]



def mo_hinh_a1(dev: str, cfg_dir: str):
    import torch
    from transformers import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    L = L_A1

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            cfg = WhisperConfig.from_pretrained(cfg_dir); cfg.encoder_layers = NL
            e = WhisperEncoder(cfg)          # = WhisperModel.from_pretrained(whisper-small).encoder cat 6 tang; MOI trong so nap tu m*_f*.pt
            e.layers = e.layers[:NL]; e.layer_norm = torch.nn.Identity()
            n = L // HOP
            e.config.max_source_positions = n
            e.embed_positions = torch.nn.Embedding.from_pretrained(e.embed_positions.weight.data[:n].clone(), freeze=True)
            self.e = e
            self.h = torch.nn.Sequential(torch.nn.Linear(3 * 768, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 1))

        def forward(self, x, k):
            Z = self.e(x).last_hidden_state                              # (B, 60, 768)
            k = k.clamp(6, Z.shape[1] - 7)
            ar = torch.arange(Z.shape[1], device=Z.device)[None]
            lm = ((ar >= k[:, None] - 5) & (ar < k[:, None])).float(); rm = ((ar > k[:, None]) & (ar <= k[:, None] + 5)).float()
            le = (Z * lm[..., None]).sum(1) / 5; ri = (Z * rm[..., None]).sum(1) / 5
            return self.h(torch.cat([le, ri, (le - ri).abs()], 1)).squeeze(1)
    return M().to(dev)


# ---- a2z
def cua_so_z(n: int, ts) -> tuple[int, np.ndarray, np.ndarray]:
    T = n // HOP; W = min(L_Z, T * HOP)
    st = np.array([int(np.clip(int(t) * HOP - W // 2, 0, T * HOP - W)) for t in ts], np.int64)
    return W, st, np.array([(int(t) * HOP - s) // HOP for t, s in zip(ts, st)], np.int64)


def fbank(xs: list) -> np.ndarray:
    import torch
    import torchaudio
    return np.stack([torchaudio.compliance.kaldi.fbank(torch.from_numpy(np.ascontiguousarray(x))[None], num_mel_bins=80, dither=0.0, snip_edges=False,
                                                       high_freq=-400, energy_floor=1e-10, sample_frequency=SR).numpy() for x in xs])


def k_ra(k20) -> np.ndarray:
    """chi so khung 20 ms trong cua so -> khung dau ra Zipformer (40 ms; fbank 10 ms -> embed (T-7)//2 -> /2) (ham thuan)."""
    return np.round((2 * np.asarray(k20) - 4) / 4).astype(np.int64)



def mo_hinh_z(dev: str):
    """= a2z.mo_hinh(dev, nap=False)"""
    import torch
    sys.path.insert(0, os.path.join(HERE, "zf"))
    from scaling import ScheduledFloat
    from subsampling import Conv2dSubsampling
    from zipformer import Zipformer2
    t = lambda s: tuple(map(int, s.split(",")))  # noqa: E731

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder_embed = Conv2dSubsampling(in_channels=80, out_channels=192, dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)))
            self.encoder = Zipformer2(output_downsampling_factor=2, downsampling_factor=t("1,2,4,8,4,2"), num_encoder_layers=t("2,2,3,4,3,2"),
                                      encoder_dim=t("192,256,384,512,384,256"), encoder_unmasked_dim=t("192,192,256,256,256,192"),
                                      query_head_dim=(32,), pos_head_dim=(4,), value_head_dim=(12,), pos_dim=48, num_heads=t("4,4,4,8,4,4"),
                                      feedforward_dim=t("512,768,1024,1536,1024,768"), cnn_module_kernel=t("31,31,15,15,15,31"),
                                      dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)), warmup_batches=4000.0, causal=False,
                                      chunk_size=(16,), left_context_frames=(64,))
            self.h = torch.nn.Sequential(torch.nn.Linear(3 * 512, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 1))

        def forward(self, x, k):
            xl = torch.full((x.shape[0],), x.shape[1], dtype=torch.int64, device=x.device)
            x, xl = self.encoder_embed(x, xl)
            mask = torch.zeros(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device)
            Z, _ = self.encoder(x.permute(1, 0, 2), xl, mask)
            Z = Z.permute(1, 0, 2)                                         # (B, T', 512) @ 40 ms
            k = k.clamp(4, Z.shape[1] - 5)
            ar = torch.arange(Z.shape[1], device=Z.device)[None]
            lm = ((ar >= k[:, None] - 3) & (ar < k[:, None])).float(); rm = ((ar > k[:, None]) & (ar <= k[:, None] + 3)).float()
            le = (Z * lm[..., None]).sum(1) / 3; ri = (Z * rm[..., None]).sum(1) / 3
            return self.h(torch.cat([le, ri, (le - ri).abs()], 1)).squeeze(1)

    m = M()
    for n, mod in m.named_modules():                                       # lich ScheduledFloat ve gia tri cuoi (nhu icefall set_batch_count)
        if hasattr(mod, "batch_count"):
            mod.batch_count = 1e6
        if hasattr(mod, "name"):
            mod.name = n
    return m.to(dev)



# ---- x0
def dinh_x(c: np.ndarray, san: float = SAN) -> np.ndarray:
    c = np.asarray(c, np.float32); l = np.r_[-1, c[:-1]]; r = np.r_[c[1:], -1]
    return np.where((c >= san) & (c >= l) & (c >= r))[0]


def lg_x(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


