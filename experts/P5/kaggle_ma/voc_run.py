# -*- coding: utf-8 -*-
"""P5 · Kaggle kernel 'tai tong hop qua vocoder' (02/12) — buoc 2. Vao: dataset va-p5-voc (voc_chon.py: wav/<id>.flac 16 kHz + list.json).
Moi tep that x moi vocoder: tai tong hop CA tep (giong that -> dac trung -> vocoder), can thoi gian voi ban goc (tuong quan bao),
khop do lon, roi: 80 % thay MOT doan 0,5-3 s (vung co tieng) bang ban tai tong hop (dan cheo 10 ms), 20 % lay ca tep.
Vocoder (giay phep mo, KHONG dung DAC (de danh Zonos), EnCodec (bo nhoe coi la that), NeuCodec (VieNeu de danh), iSTFTNet cua Kokoro):
  st5_hifigan  microsoft/speecht5_hifigan (MIT)                   16 kHz, HiFi-GAN
  sb_hifigan   speechbrain/tts-hifigan-libritts-16kHz (Apache-2.0)  16 kHz, HiFi-GAN
  bigvgan      nvidia/bigvgan_v2_24khz_100band_256x (MIT)          24 kHz
  mimi         kyutai/mimi (CC-BY-4.0), 8 tang luong tu            24 kHz, codec
  snac         hubertsiuzdak/snac_24khz (MIT)                      24 kHz, codec
Ra: /kaggle/working/out/<voc>/<id>.flac (16 kHz) + out/list_out.json [{id, host, voc, kind, start, end, lag_ms, gain_db}].
  (Kaggle) python run.py   ·   (thu may chu) VOC_B=<thu muc stage> VOC_N=3 VOC_CHI=st5_hifigan python voc_run.py"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time

import numpy as np

KAGGLE = os.path.exists("/kaggle/input")
FADE = 160                      # 10 ms o 16 kHz
TI_LE_CA_TEP = float(os.environ.get("VOC_CA_TEP", "0.2"))   # 02/12: 0 = chi thay doan (ca tep lam bao nham tang)


def bao(y: np.ndarray, k: int = 80, buoc: int = 16) -> np.ndarray:
    """Bao bien do (trung binh truot |y|, k mau) lay mau xuong moi `buoc` mau (ham thuan)."""
    c = np.cumsum(np.r_[0.0, np.abs(y).astype(np.float64)])
    e = (c[k:] - c[:-k]) / k
    return e[::buoc]


def do_tre(y: np.ndarray, v: np.ndarray, max_lag: int = 1600, buoc: int = 16) -> int:
    """Do tre (mau) cua v so voi y, tim trong +-max_lag bang tuong quan bao (ham thuan). v[t + lag] ~ y[t]."""
    a, b = bao(y, buoc=buoc), bao(v, buoc=buoc)
    n = min(len(a), len(b)); a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    L = max_lag // buoc; best, arg = -np.inf, 0
    for l in range(-L, L + 1):
        x = np.dot(a[max(0, -l):n - max(0, l)], b[max(0, l):n - max(0, -l)]) if abs(l) < n else -np.inf
        if x > best:
            best, arg = x, l
    return arg * buoc


def can(y: np.ndarray, v: np.ndarray, lag: int) -> np.ndarray:
    """Dich v theo lag roi cat / dem 0 cho dung do dai y (ham thuan)."""
    v = v[lag:] if lag >= 0 else np.r_[np.zeros(-lag, v.dtype), v]
    return np.r_[v, np.zeros(max(0, len(y) - len(v)), v.dtype)][: len(y)]


def chon_doan(y: np.ndarray, rng: random.Random, dmin: float = 0.5, dmax: float = 3.0, sr: int = 16000) -> tuple[int, int]:
    """Chon doan [a, b) mau dai dmin-dmax s (<= nua tep), >= 60 % khung 20 ms co tieng (nang luong > -35 dB so voi dinh) (ham thuan)."""
    d = int(sr * min(rng.uniform(dmin, dmax), 0.5 * len(y) / sr))
    f = 320; n = len(y) // f
    db = 10 * np.log10(np.array([np.mean(y[i * f:(i + 1) * f] ** 2) for i in range(n)]) + 1e-12)
    co = db > db.max() - 35
    nf = max(1, d // f)
    ung = [i for i in range(0, n - nf + 1) if co[i:i + nf].mean() >= 0.6 and i * f >= 0.2 * sr and (i + nf) * f <= len(y) - 0.2 * sr]
    i = rng.choice(ung) if ung else max(0, (n - nf) // 2)
    return i * f, i * f + nf * f


def ghep(y: np.ndarray, v: np.ndarray, a: int, b: int, fade: int = FADE) -> np.ndarray:
    """Thay y[a:b] bang v[a:b], dan cheo tuyen tinh `fade` mau o hai bien (ham thuan; y, v cung do dai)."""
    out = y.copy(); out[a:b] = v[a:b]
    for c, s in ((a, 1), (b, -1)):
        lo, hi = max(0, c - fade // 2), min(len(y), c + fade // 2)
        if hi <= lo:
            continue
        w = np.linspace(0, 1, hi - lo) if s == 1 else np.linspace(1, 0, hi - lo)   # trong so cua v
        out[lo:hi] = (1 - w) * y[lo:hi] + w * v[lo:hi]
    return out


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))


# ----------------------------------------------------------------------------------------------- vocoder (chi chay tren GPU)
def sh(c: str) -> None:
    print("$", c, flush=True); subprocess.run(c, shell=True, check=False)


def tao_vocoder(ten: str, dev: str):
    """Tra ve f(y16k float32) -> (song, sr). Nap luoi tung vocoder."""
    import torch
    if ten == "st5_hifigan":
        from transformers import SpeechT5FeatureExtractor, SpeechT5HifiGan
        fe = SpeechT5FeatureExtractor.from_pretrained("microsoft/speecht5_tts")
        voc = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").eval().to(dev)

        def f(y):
            mel = fe(audio_target=y, sampling_rate=16000, return_tensors="pt")["input_values"][0]
            with torch.inference_mode():
                return voc(mel.to(dev)).float().cpu().numpy(), 16000
        return f
    if ten == "sb_hifigan":
        # 02/12: speechbrain moi bo mel_spectogram -> tinh mel bang torchaudio dung tham so cua the mo hinh (slaney, power 1, log nen)
        import torchaudio
        from speechbrain.inference.vocoders import HIFIGAN
        hifi = HIFIGAN.from_hparams(source="speechbrain/tts-hifigan-libritts-16kHz", savedir="/tmp/sb_hifigan", run_opts={"device": dev})
        melf = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=1024, win_length=1024, hop_length=256, f_min=0.0, f_max=8000.0,
                                                    n_mels=80, power=1, normalized=False, norm="slaney", mel_scale="slaney")

        def f(y):
            spec = torch.log(torch.clamp(melf(torch.from_numpy(y)), min=1e-5))
            with torch.inference_mode():
                return hifi.decode_batch(spec[None].to(dev))[0, 0].float().cpu().numpy(), 16000
        return f
    if ten == "bigvgan":
        if not os.path.exists("/tmp/BigVGAN"):
            sh("git clone -q --depth 1 https://github.com/NVIDIA/BigVGAN /tmp/BigVGAN")
        sys.path.insert(0, "/tmp/BigVGAN")
        import bigvgan
        from meldataset import get_mel_spectrogram
        from env import AttrDict                      # 02/12: from_pretrained hong voi huggingface_hub moi -> nap tay
        from huggingface_hub import hf_hub_download
        rid = "nvidia/bigvgan_v2_24khz_100band_256x"
        m = bigvgan.BigVGAN(AttrDict(json.load(open(hf_hub_download(rid, "config.json")))), use_cuda_kernel=False)
        m.load_state_dict(torch.load(hf_hub_download(rid, "bigvgan_generator.pt"), map_location="cpu")["generator"])
        m.remove_weight_norm(); m = m.eval().to(dev)

        def f(y):
            y24 = rs(y, 16000, 24000)
            mel = get_mel_spectrogram(torch.from_numpy(y24)[None], m.h).to(dev)
            with torch.inference_mode():
                return m(mel)[0, 0].float().cpu().numpy(), 24000
        return f
    if ten == "mimi":
        from transformers import MimiModel
        m = MimiModel.from_pretrained("kyutai/mimi").eval().to(dev)

        def f(y):
            x = torch.from_numpy(rs(y, 16000, 24000))[None, None].to(dev)
            with torch.inference_mode():
                c = m.encode(x, num_quantizers=8).audio_codes
                return m.decode(c).audio_values[0, 0].float().cpu().numpy(), 24000
        return f
    if ten == "snac":
        from snac import SNAC
        m = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(dev)

        def f(y):
            x = torch.from_numpy(rs(y, 16000, 24000))[None, None].to(dev)
            with torch.inference_mode():
                return m.decode(m.encode(x))[0, 0].float().cpu().numpy(), 24000
        return f
    raise ValueError(ten)


def rs(y: np.ndarray, a: int, b: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(a, b)
    return resample_poly(y, b // g, a // g).astype(np.float32) if a != b else y.astype(np.float32)


def main() -> None:
    import soundfile as sf
    import torch
    if KAGGLE:
        sh(f"{sys.executable} -m pip install -q snac speechbrain")
        os.environ.setdefault("VOC_CHI", "sb_hifigan,bigvgan"); os.environ.setdefault("VOC_CA_TEP", "0")   # luot 2 (02/12)
        B = next(r for r, d, f in os.walk("/kaggle/input", followlinks=True) if "list.json" in f)
        O = "/kaggle/working/out"
    else:
        B, O = os.environ["VOC_B"], os.environ.get("VOC_O", "/tmp/voc_out")
    L = json.load(open(os.path.join(B, "list.json")))
    TEP = {f[:-5]: os.path.join(r, f) for r, d, fs in os.walk(os.path.dirname(B) if KAGGLE else B, followlinks=True) for f in fs if f.endswith(".flac")}
    print("tep nen", len(L), "flac tim thay", len(TEP), flush=True)
    L = L[: int(os.environ.get("VOC_N", len(L)))]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    VOCS = os.environ.get("VOC_CHI", "st5_hifigan,sb_hifigan,bigvgan,mimi,snac").split(",")
    out, loi = [], []
    for vi, ten in enumerate(VOCS):
        t0 = time.time()
        try:
            f = tao_vocoder(ten, dev)
        except Exception as e:                      # mot vocoder hong khong lam hong ca luot
            loi.append([ten, "nap", repr(e)[:300]]); print("LOI nap", ten, repr(e)[:300], flush=True); continue
        os.makedirs(os.path.join(O, ten), exist_ok=True)
        for k, it in enumerate(L):
            rng = random.Random(f"{ten}|{it['id']}")
            try:
                y = sf.read(TEP[it["id"]], dtype="float32")[0]
                v, sr = f(y)
                v = rs(v, sr, 16000)
                assert np.isfinite(v).all() and len(v) > 0.5 * len(y)
                lag = do_tre(y, v); v = can(y, v, lag)
                if rng.random() < float(os.environ.get("VOC_CA_TEP", TI_LE_CA_TEP)):
                    a, b, kind = 0, len(y), "ca_tep"
                else:
                    a, b = chon_doan(y, rng); kind = "doan"
                g = float(np.clip(rms(y[a:b]) / rms(v[a:b]), 0.5, 2.0)); v = v * g
                z = v if kind == "ca_tep" else ghep(y, v, a, b)
                z = np.clip(z, -0.999, 0.999)
                i = f"p5voc_{ten}_{it['id']}"
                sf.write(os.path.join(O, ten, i + ".flac"), z, 16000)
                out.append({"id": i, "host": it["id"], "set": it["set"], "lang": it["lang"], "voc": ten, "kind": kind,
                            "start": round(a / 16000, 4), "end": round(b / 16000, 4), "lag_ms": round(lag / 16, 1), "gain_db": round(20 * np.log10(g), 2)})
            except Exception as e:
                loi.append([ten, it["id"], repr(e)[:200]])
            if (k + 1) % 200 == 0:
                print(ten, k + 1, "/", len(L), round(time.time() - t0), "s", flush=True)
        print("xong", ten, round(time.time() - t0), "s", flush=True)
        del f; torch.cuda.empty_cache()
        json.dump({"items": out, "loi": loi}, open(os.path.join(O, "list_out.json"), "w"))
    print("XONG", len(out), "tep", len(loi), "loi", flush=True)


if __name__ == "__main__":
    main()
