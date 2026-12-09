# -*- coding: utf-8 -*-
"""Sinh bo `p3ai_nen` — KHU ON AI (DeepFilterNet3, Facebook Denoiser dns64 [da thay]; MetricGAN+ [GIU KIN]) ca tep va mot doan, vi + en.
Phu o con thieu lon nhat o PHU_DU_LIEU_5_LANE muc 6 («khu on AI»). KHONG dung resenh (tap khoa).

Cong cu (giay phep mo):
  - fb_dns64       : facebookresearch/denoiser dns64 (MIT, PyTorch 16 kHz, da thay)
  - deepfilternet3 : soniqo/DeepFilterNet3-ONNX v0.5.6 (MIT, ONNX 48 kHz, da thay)
  - metricgan_plus : codebucketsolutions/metricgan-plus-voicebank-onnx (Apache 2.0, ONNX 16 kHz, GIU KIN: meta.giu_kin = true)

Nguon: 100 ban ghi THAT goc moi ngon ngu (natvi / naten, bo trung lap, toi da 3 tep / nguoi) -> B (+ vang 30 %, + on 10-25 dB).
Moi B: 1 ban B (01), va 3 cong cu AI x (ca tep 02_nen_toan_cuc + mot doan 02_nen_cuc_bo, 1-2 doan, chuyen tiep cung/vua/mem, cuong do 0,6/0,85/1,0).
Tong ~1.400 ban ghi, moi o >= 100 tep, >= 50 nguoi. Kiem QC: nf_drop_db, speech_drop_db, strength_ok.
CLI: python experts/P3/sinh/sinh_ai_nen.py [--n-src 100] [--seed 4] [--out data_labels/v6/p3ai_nen]   |   selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), ".hf_cache"))
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), ".tmp_research", "torch_home"))

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import sinh_doi_chung_nen as G  # noqa: E402

SR = 16000
PREFIX = "v6p3ai"
AI_TOOLS = {
    "fb_dns64": ("Facebook Denoiser dns64", "AI1", "fb_dns64", False),
    "deepfilternet3": ("DeepFilterNet3 v0.5.6 ONNX", "AI2", "deepfilternet3", False),
    "metricgan_plus": ("SpeechBrain MetricGAN+ ONNX", "AI3", "metricgan_plus", True),
}


# ---------------- DeepFilterNet3 ONNX DSP (48 kHz, 960/480, Vorbis, ERB 32, DF order 5) ----------------
class DeepFilterNet3:
    def __init__(self) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        onnx_p = hf_hub_download("soniqo/DeepFilterNet3-ONNX", "deepfilter.onnx")
        aux_p = hf_hub_download("soniqo/DeepFilterNet3-ONNX", "deepfilter-auxiliary.bin")
        raw = np.fromfile(aux_p, dtype="<f4")
        n_erb = 481 * 32
        self.erb_fb = raw[:n_erb].reshape(481, 32)
        self.erb_inv = raw[n_erb:2 * n_erb].reshape(32, 481)
        self.win = raw[2 * n_erb:2 * n_erb + 960]
        self.sess = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])

    def _norm_erb(self, erb_db: np.ndarray, alpha: float = 0.99) -> np.ndarray:
        """Exponential mean norm (tau=1.0 -> alpha=0.99, init -60..-90 dB) (ham thuan)."""
        T, B = erb_db.shape
        s = np.linspace(-60.0, -90.0, B, dtype=np.float32)
        out = np.empty_like(erb_db, dtype=np.float32)
        for t in range(T):
            s = erb_db[t] * (1.0 - alpha) + s * alpha
            out[t] = (erb_db[t] - s) / 40.0
        return out

    def _norm_unit(self, spec96: np.ndarray, alpha: float = 0.99) -> np.ndarray:
        """Complex unit norm (init 0.001..0.0001) -> (T, 96) complex64 (ham thuan)."""
        T, F = spec96.shape
        mag = np.abs(spec96).astype(np.float32)
        s = np.linspace(0.001, 0.0001, F, dtype=np.float32)
        out = np.empty_like(spec96, dtype=np.complex64)
        for t in range(T):
            s = mag[t] * (1.0 - alpha) + s * alpha
            out[t] = spec96[t] / np.sqrt(np.maximum(s, 1e-12))
        return out

    def enhance(self, x16: np.ndarray) -> np.ndarray:
        from scipy.signal import resample_poly
        x48 = resample_poly(x16.astype(np.float64), 3, 1).astype(np.float32)
        n_orig = len(x48)
        nfft, hop = 960, 480
        # Pad analysis tail (960) + align hop
        xp = np.pad(x48, (hop, nfft + hop))
        T = (len(xp) - nfft) // hop + 1
        idx = (np.arange(T)[:, None] * hop) + np.arange(nfft)[None, :]
        frames = xp[idx] * self.win[None, :]
        spec = np.fft.rfft(frames, n=nfft, axis=1).astype(np.complex64) / nfft  # normalized STFT (T, 481)
        # Wait: verify amplitude scale via iSTFT: standard DF uses 1/sqrt(nfft) or 1/nfft; normalize by norm factor
        power = (spec.real ** 2 + spec.imag ** 2)
        erb = np.maximum(power @ self.erb_fb, 1e-12)
        erb_db = 10.0 * np.log10(erb + 1e-10).astype(np.float32)
        feat_erb = self._norm_erb(erb_db)[None, None, :, :]                   # (1, 1, T, 32)
        spec_u = self._norm_unit(spec[:, :96])
        feat_spec = np.stack([spec_u.real, spec_u.imag], axis=0)[None, :, :, :].astype(np.float32)  # (1, 2, T, 96)
        erb_mask, df_coefs = self.sess.run(None, {"feat_erb": feat_erb, "feat_spec": feat_spec})
        # Apply ERB mask
        full_mask = np.clip(erb_mask[0, 0] @ self.erb_inv, 0.0, 1.0)          # (T, 481)
        enh = spec * full_mask
        # Deep filtering on first 96 bins (order=5, lookahead=2 -> offsets -2..+2)
        coefs = df_coefs[0]                                                    # (5, T, 96, 2)
        c_cplx = coefs[..., 0] + 1j * coefs[..., 1]                            # (5, T, 96)
        sp96 = np.pad(spec[:, :96], ((2, 2), (0, 0)))                          # (T+4, 96)
        df_out = np.zeros((T, 96), dtype=np.complex64)
        for k in range(5):
            df_out += sp96[k:k + T] * c_cplx[k]
        enh[:, :96] = df_out
        # Overlap-add synthesis
        syn = np.fft.irfft(enh * nfft, n=nfft, axis=1).astype(np.float32) * self.win[None, :]
        out48 = np.zeros(len(xp), dtype=np.float32)
        wsum = np.zeros(len(xp), dtype=np.float32)
        w2 = self.win ** 2
        for t in range(T):
            s0 = t * hop
            out48[s0:s0 + nfft] += syn[t]
            wsum[s0:s0 + nfft] += w2
        out48 /= np.maximum(wsum, 1e-8)
        out48 = out48[hop:hop + n_orig]
        y16 = resample_poly(out48.astype(np.float64), 1, 3).astype(np.float32)
        return y16[:len(x16)] if len(y16) >= len(x16) else np.pad(y16, (0, len(x16) - len(y16)))


class MetricGANPlus:
    def __init__(self) -> None:
        import onnxruntime as ort
        import torch
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("codebucketsolutions/metricgan-plus-voicebank-onnx", "metricgan.onnx")
        self.sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        self.win = torch.hamming_window(512, periodic=True)

    def enhance(self, x16: np.ndarray) -> np.ndarray:
        import torch
        t = torch.from_numpy(x16.astype(np.float32))
        stft = torch.stft(t, n_fft=512, hop_length=256, win_length=512, window=self.win, center=True, return_complex=True)
        mag = torch.sqrt(stft.real ** 2 + stft.imag ** 2 + 1e-14)
        feat = torch.log1p(mag).T.unsqueeze(0).numpy().astype(np.float32)
        mask = self.sess.run(None, {"features": feat})[0]
        enh_mag = torch.expm1(torch.from_numpy(feat * mask)[0].T).clamp(min=0.0)
        enh_stft = torch.polar(enh_mag, torch.angle(stft))
        out = torch.istft(enh_stft, n_fft=512, hop_length=256, win_length=512, window=self.win, center=True, length=len(x16))
        return out.numpy().astype(np.float32)


class FBDenoiser:
    def __init__(self) -> None:
        import torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.mod = torch.hub.load("facebookresearch/denoiser", "dns64", trust_repo=True).eval().to(self.dev)

    def enhance(self, x16: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            y = self.mod(torch.from_numpy(x16.astype(np.float32)).to(self.dev)[None, None])[0, 0].cpu().numpy().astype(np.float32)
        return y[:len(x16)] if len(y) >= len(x16) else np.pad(y, (0, len(x16) - len(y)))


def add_reverb(x: np.ndarray, rt60: float, rng: np.random.Generator) -> np.ndarray:
    import pyroomacoustics as pra
    dim = rng.uniform([4, 3, 2.5], [8, 6, 3.5])
    try:
        e_abs, max_ord = pra.inverse_sabine(rt60, dim)
        room = pra.ShoeBox(dim, fs=SR, materials=pra.Material(e_abs), max_order=min(max_ord, 12))
        s = rng.uniform([0.6, 0.6, 1.0], dim - [0.6, 0.6, 0.6])
        m = rng.uniform([0.6, 0.6, 1.0], dim - [0.6, 0.6, 0.6])
        room.add_source(s, signal=x)
        room.add_microphone(m)
        room.simulate()
        y = room.mic_array.signals[0, :len(x)].astype(np.float32)
        g = np.sqrt((np.mean(x ** 2) + 1e-12) / (np.mean(y ** 2) + 1e-12))
        return y * g
    except Exception:  # noqa: BLE001
        return x


def pick_sources(n_per_lang: int, seed: int) -> tuple[list, dict]:
    """Chon ban ghi THAT goc tu natvi / naten (khong trung lap, <= 3 tep / nguoi; khong chong het vao p3nen bang seed rieng)."""
    from collections import Counter
    from v6.boundary import detect as D
    items = D.load_items()
    man = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            man[e["id"]] = e
    rng = np.random.default_rng(seed)
    by_lg = {"vi": [], "en": []}
    for i, it in items.items():
        lg = "en" if it["set"] == "v6naten" else "vi" if it["set"] == "v6natvi" else None
        if lg and it["cfg"] == "goc" and it["real"] and it["kind"].startswith("nguyen_ban") and i in man and i not in G.TRUNG_LAP:
            p = os.path.normpath(os.path.join(G.V4, man[i]["wav"]))
            if os.path.exists(p):
                by_lg[lg].append((i, p, {**it["meta"], "lang": lg}, it["fold"]))
    picked = []
    donors = {}
    for lg, lst in by_lg.items():
        for x in lst:
            donors.setdefault((lg, x[3]), []).append(x[1])
        rng.shuffle(lst)
        cnt, keep = Counter(), []
        for x in lst:
            per = str(x[2].get("person"))
            cap = 10 if str(x[2].get("source")) == "vss" else 3
            if cnt[per] < cap:
                cnt[per] += 1
                keep.append(x)
                if len(keep) >= n_per_lang:
                    break
        picked += keep
    return picked, donors


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-src", type=int, default=100)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(BASE, "data_labels", "v6", "p3ai_nen"))
    a = ap.parse_args()
    t0 = time.time()
    picked, donors = pick_sources(a.n_src, a.seed)
    print(f"da chon {len(picked)} ban goc ({sum(x[2]['lang']=='vi' for x in picked)} vi / {sum(x[2]['lang']=='en' for x in picked)} en)", flush=True)
    engines = {
        "fb_dns64": FBDenoiser(),
        "deepfilternet3": DeepFilterNet3(),
        "metricgan_plus": MetricGANPlus(),
    }
    print(f"da nap 3 mo hinh khu on AI · {time.time() - t0:.1f}s", flush=True)
    recs = []
    for n, (gid, path, meta, fold) in enumerate(picked):
        lg = meta["lang"]
        r = np.random.default_rng(zlib.crc32(f"ainen{a.seed}:{gid}".encode()))
        s = G.read_wav(path)
        if len(s) < int(3.2 * SR):
            continue
        # Tao B (dieu kien ghi: vang 30 %, on 10-25 dB)
        b = s.copy()
        dk = {}
        if r.random() < 0.30:
            rt = round(float(r.uniform(0.3, 1.0)), 2)
            b = add_reverb(b, rt, r)
            dk["rt60_s"] = rt
        snr = float(r.choice([10.0, 12.5, 15.0, 20.0, 25.0]))
        if r.random() < 0.5 and donors.get((lg, fold)):
            dn_p = donors[(lg, fold)][int(r.integers(len(donors[(lg, fold)])))]
            nz = G.pause_noise(G.read_wav(dn_p), len(b), r)
            if nz is None:
                nz = G.colored_noise(len(b), float(r.choice([0.0, 1.0, 2.0])), r)
                dk["loai_on"] = "on_mau"
            else:
                dk["loai_on"] = "nen_khoang_lang_cung_fold"
        else:
            nz = G.colored_noise(len(b), float(r.choice([0.0, 1.0, 2.0])), r)
            dk["loai_on"] = "on_mau"
        b = G.add_noise(b, nz, snr)
        pk = float(np.abs(b).max())
        if pk > 0.95:
            b = b * (0.95 / pk)
        dk["snr_db"] = snr
        bid = f"{PREFIX}_b_{gid}"
        G.write_wav(os.path.join(a.out, "nguyen_ban_dk", bid + ".wav"), b)
        recs.append(G.record(bid, "nguyen_ban_dk", meta, gid, bid, [], [], dk, {"tao_boi": "P3 sinh_ai_nen v1"}, bo="p3ai_nen"))
        e_db = G.frame_db(b)

        for tkey, (tname, tfam, tgrp, held) in AI_TOOLS.items():
            full_clean = engines[tkey].enhance(b)
            # Align & normalize peak safely
            full_clean = G.align(full_clean, b)
            alpha = float(r.choice([0.65, 0.85, 1.0]))
            y_glob = (alpha * full_clean + (1.0 - alpha) * b).astype(np.float32)
            pk = float(np.abs(y_glob).max())
            if pk > 0.95:
                y_glob = y_glob * (0.95 / pk)
            # 1) Global 02_nen_toan_cuc
            q_g = G.qc(b, y_glob)
            rid_g = f"{PREFIX}_t{tkey[:4]}_{gid}"
            G.write_wav(os.path.join(a.out, "nen_toan_cuc", rid_g + ".wav"), y_glob)
            ed_g = [{"level2": "02_nen_toan_cuc", "kind": "global", "tool": tname, "tool_family": tfam, "tool_group": tgrp,
                     "cuong_do": alpha, "giu_kin": held, **q_g}]
            recs.append(G.record(rid_g, "nen_toan_cuc", meta, gid, bid, ed_g, [], dk, {"tao_boi": "P3 sinh_ai_nen v1"}, bo="p3ai_nen"))

            # 2) Segment 02_nen_cuc_bo
            style = str(r.choice(["cung", "vua", "mem"], p=[0.3, 0.4, 0.3]))
            fade = 5.0 if style == "cung" else float(r.uniform(20, 40)) if style == "vua" else float(r.uniform(60, 120))
            segs = G.choose_segments(len(b) / SR, r, e_db, snap=style != "cung")
            if segs:
                alpha_s = float(r.choice([0.75, 1.0]))
                y_src = (alpha_s * full_clean + (1.0 - alpha_s) * b).astype(np.float32)
                y_loc = G.splice(b, y_src, segs, fade)
                pk = float(np.abs(y_loc).max())
                if pk > 0.95:
                    y_loc = y_loc * (0.95 / pk)
                q_s = G.qc(b, y_loc, segs)
                rid_s = f"{PREFIX}_c{tkey[:4]}_{gid}"
                G.write_wav(os.path.join(a.out, "nen_cuc_bo", rid_s + ".wav"), y_loc)
                ed_s = [{"level2": "02_nen_cuc_bo", "kind": "segment", "start": s0, "end": s1, "fade_ms": round(fade, 1),
                         "tool": tname, "tool_family": tfam, "tool_group": tgrp, "cuong_do": alpha_s, "giu_kin": held, **q_s}
                        for s0, s1 in segs]
                ex = {"tao_boi": "P3 sinh_ai_nen v1",
                      "thu_thuat": [f"chuyen_tiep_{int(fade)}ms"] + ([] if style == "cung" else ["bien_o_khoang_lang"])}
                if style != "vua":
                    ex["muc_che_giau"] = "vung" if style == "cung" else "ky"
                recs.append(G.record(rid_s, "nen_cuc_bo", meta, gid, bid, ed_s, [], dk, ex, bo="p3ai_nen"))
        if (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(picked)} ban goc · {len(recs)} ban ghi · {time.time() - t0:.0f}s", flush=True)
    recs.sort(key=lambda q: q["id"])
    os.makedirs(a.out, exist_ok=True)
    mp = os.path.join(a.out, "manifest.json")
    json.dump(recs, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"xong: {len(recs)} ban ghi -> {mp} ({time.time() - t0:.0f}s)")


def selftest() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(SR * 3) / SR
    x = (0.2 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 1.5 * t) > 0) + rng.normal(0, 0.03, len(t))).astype(np.float32)
    df3 = DeepFilterNet3()
    y = df3.enhance(x)
    assert len(y) == len(x) and np.isfinite(y).all()
    q = G.qc(x, y)
    print("DF3 selftest:", q)
    mg = MetricGANPlus()
    ym = mg.enhance(x)
    assert len(ym) == len(x) and np.isfinite(ym).all()
    print("MetricGAN+ selftest:", G.qc(x, ym))
    fb = FBDenoiser()
    yf = fb.enhance(x)
    assert len(yf) == len(x) and np.isfinite(yf).all()
    print("FBDenoiser selftest:", G.qc(x, yf))
    print("sinh_ai_nen selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main()
