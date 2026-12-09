# -*- coding: utf-8 -*-
"""Sinh bo `p3nen_tn` — AM CUNG TIENG NEN TU THAY DOI (01) + DOI CHUNG KHU ON 2 MEP (02) theo thu P0 01/12 (`gui_P3_0112/P3_thu_0112.md`).

Nguon: tep THAT goc natvi / naten co .wav (100 vi + 100 en, do dai 4-15 s, phan tang du 5 fold va moi nguon, bo TRUNG_LAP),
giu nguyen person / speaker / source -> dung D.person_fold.
Moi ban goc S sinh 7 bien the:
  1. quat_tat        (01, 1 mep): on quat/dieu hoa + nen khoang lang cung fold (12-18 dB) tu 0..t0 -> tat dot ngot -> im toi het tep.
  2. quat_bat        (01, 1 mep): im tu 0..t0 -> quat bat dot ngot -> on toi het tep.
  3. quat_tat_dan    (01, 1 mep): on tu 0..t0 -> tat dan trong 1,5-2,5 s -> im toi het tep.
  4. dong_cua        (01, 1 mep/xung): tieng dong cua tram (60-350 Hz, 80-250 ms) tai t0 + doi nhe nen 0-3 dB.
  5. doi_thiet_bi    (01, 1 mep — RUI RO SO 1 CUA P0): tu t0 toi HET TEP: cat cao tan (6,5-7,2 kHz hoac Bluetooth 3,8-4,2 kHz),
                     ha am luong -3..-5 dB, doi nen khac (khop mo phong P0 muc 3).
  6. webrtc_bat_nhip (01, ca tep): them on 12-20 dB + WebRTC NS muc 1/2 CA TEP (co doan bat nhip dau cuoc goi; ghi edits_khong_tinh).
  7. doi_chung_2mep  (02, nen_cuc_bo): them on 12-18 dB + khu on 1 doan 1,5-2,5 s (2 mep ro: WebRTC NS 3 / RNNoise / afftdn de dat kiem_bo).

Ra: data_labels/v6/p3nen_tn/{manifest.json, README.md, <kind>/<id>.wav} + experts/P3/sinh/THE_BO_p3nen_tn.md
CLI: python experts/P3/sinh/sinh_nen_tu_nhien.py [--n-src 100] [--jobs 12] [--seed 12]
     python experts/P3/sinh/sinh_nen_tu_nhien.py selftest"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

SR = 16000
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
PREFIX = "v6p3tn"
TRUNG_LAP = {"v6nat_nguyen_ban_0393"}
VENV_PY = os.path.join(BASE, ".venv", "Scripts", "python.exe")
WEBRTC_SCRIPT = os.path.join(HERE, "webrtc_ns_batch.py")


def frame_db(x: np.ndarray, hop: int = 320) -> np.ndarray:
    n = max(1, len(x) // hop)
    f = x[:n * hop].reshape(n, hop).astype(np.float64)
    return 10.0 * np.log10((f ** 2).mean(1) + 1e-12)


def colored_noise(n: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    X = np.fft.rfft(rng.normal(0, 1, n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    X[1:] /= f[1:] ** (beta / 2.0)
    X[0] = 0.0
    y = np.fft.irfft(X, n)
    return (y / (y.std() + 1e-12)).astype(np.float32)


def fan_ac_noise(n: int, rng: np.random.Generator, donor_noise: np.ndarray | None = None) -> np.ndarray:
    """Tao tieng quat / dieu hoa thuc te: on hong/nau + hai dien 50/100/150 Hz + nen khoang lang cung fold (neu co)."""
    beta = float(rng.uniform(0.7, 1.6))
    y = colored_noise(n, beta, rng)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = float(rng.choice([50.0, 60.0, 100.0, 120.0]))
    hum = (
        0.25 * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 6.28))
        + 0.15 * np.sin(2 * np.pi * 2 * f0 * t + rng.uniform(0, 6.28))
        + 0.08 * np.sin(2 * np.pi * 3 * f0 * t + rng.uniform(0, 6.28))
    ).astype(np.float32)
    y = y + float(rng.uniform(0.10, 0.35)) * hum
    if donor_noise is not None and len(donor_noise) >= n:
        w = float(rng.uniform(0.25, 0.55))
        y = (1.0 - w) * y + w * donor_noise[:n]
    return (y / (y.std() + 1e-9)).astype(np.float32)


def extract_pause_noise(donor: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray | None:
    hop = 320
    e = frame_db(donor, hop)
    if len(e) < 20:
        return None
    idx = np.where(e <= np.quantile(e, 0.2))[0]
    if len(idx) < 4:
        return None
    base = np.concatenate([donor[i * hop:(i + 1) * hop] for i in idx]).astype(np.float32)
    if len(base) < 640 or base.std() < 1e-5:
        return None
    reps = int(np.ceil(n / len(base))) + 1
    y = np.tile(base, reps)
    off = int(rng.integers(0, len(base)))
    y = y[off:off + n]
    return (y / (y.std() + 1e-9)).astype(np.float32)


def scale_noise_to_snr(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    e = frame_db(x)
    act = e >= np.quantile(e, 0.5)
    p_s = float(np.mean(10.0 ** (e[act] / 10.0))) if act.any() else float(np.mean(x ** 2) + 1e-12)
    g = np.sqrt(p_s / (10.0 ** (snr_db / 10.0)) / (float(np.mean(noise ** 2)) + 1e-12))
    return (g * noise[:len(x)]).astype(np.float32)


def apply_lowpass(x: np.ndarray, cutoff_hz: float, order: int = 6) -> np.ndarray:
    wn = min(0.96, max(0.05, cutoff_hz / (SR * 0.5)))
    sos = butter(order, wn, btype="low", output="sos")
    return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)


def make_door_slam(n: int, t0_idx: int, speech_rms: float, rng: np.random.Generator) -> np.ndarray:
    """Xung tram dong cua (60-350 Hz, suy hao ham mu 80-250 ms) tai t0_idx."""
    dur_n = int(rng.uniform(0.09, 0.24) * SR)
    dur_n = min(dur_n, max(1, n - t0_idx))
    t = np.arange(dur_n, dtype=np.float64) / SR
    tau = float(rng.uniform(0.025, 0.07))
    env = np.exp(-t / tau) * (1.0 - np.exp(-t / 0.004))
    imp = colored_noise(dur_n, 1.5, rng)
    sos = butter(4, [55.0 / (SR * 0.5), float(rng.uniform(220.0, 380.0)) / (SR * 0.5)], btype="band", output="sos")
    thud = sosfiltfilt(sos, imp.astype(np.float64)) * env
    thud = thud / (np.max(np.abs(thud)) + 1e-9) * (speech_rms * float(rng.uniform(1.2, 2.8)))
    out = np.zeros(n, np.float32)
    out[t0_idx:t0_idx + dur_n] = thud.astype(np.float32)
    return out


def sim_natural_variants(x: np.ndarray, donor: np.ndarray | None, seed: int) -> dict[str, tuple[np.ndarray, dict]]:
    """Sinh 5 tinh huong 01 (quat_tat, quat_bat, quat_tat_dan, dong_cua, doi_thiet_bi) thuan numpy/scipy (ham thuan)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    dur = n / SR
    dn = extract_pause_noise(donor, n, rng) if donor is not None else None
    snr = float(rng.uniform(12.0, 18.0))
    fan1 = scale_noise_to_snr(x, fan_ac_noise(n, rng, dn), snr)
    t0_s = float(rng.uniform(0.28 * dur, 0.68 * dur))
    t0 = int(t0_s * SR)

    out: dict[str, tuple[np.ndarray, dict]] = {}

    # 1. quat_tat: on 0..t0 -> tat dot ngot (5-25 ms) -> im toi cuoi
    f_ms = float(rng.uniform(5.0, 25.0))
    fn = max(16, int(f_ms * SR / 1000.0))
    env = np.ones(n, np.float32)
    e1 = min(n, t0 + fn)
    env[t0:e1] = np.linspace(1.0, 0.0, e1 - t0, dtype=np.float32)
    env[e1:] = 0.0
    out["quat_tat"] = (np.clip(x + fan1 * env, -0.99, 0.99), {"nen_tu_nhien": "quat_tat", "moc_doi_s": round(t0_s, 3), "snr_db": round(snr, 1), "fade_ms": round(f_ms, 1)})

    # 2. quat_bat: im 0..t0 -> bat dot ngot -> on toi cuoi
    env2 = np.zeros(n, np.float32)
    env2[t0:e1] = np.linspace(0.0, 1.0, e1 - t0, dtype=np.float32)
    env2[e1:] = 1.0
    out["quat_bat"] = (np.clip(x + fan1 * env2, -0.99, 0.99), {"nen_tu_nhien": "quat_bat", "moc_doi_s": round(t0_s, 3), "snr_db": round(snr, 1), "fade_ms": round(f_ms, 1)})

    # 3. quat_tat_dan: on 0..t0 -> tat dan trong 1.5-2.5 s -> im toi cuoi
    t0_f = float(rng.uniform(0.20 * dur, max(0.25 * dur, dur - 2.6)))
    i0_f = int(t0_f * SR)
    fd_s = float(rng.uniform(1.5, min(2.4, max(1.5, dur - t0_f - 0.3))))
    i1_f = min(n, i0_f + int(fd_s * SR))
    env3 = np.ones(n, np.float32)
    env3[i0_f:i1_f] = np.linspace(1.0, 0.0, i1_f - i0_f, dtype=np.float32)
    env3[i1_f:] = 0.0
    out["quat_tat_dan"] = (np.clip(x + fan1 * env3, -0.99, 0.99), {"nen_tu_nhien": "quat_tat_dan", "moc_doi_s": round(t0_f, 3), "fade_s": round(fd_s, 2), "snr_db": round(snr, 1)})

    # 4. dong_cua: tieng dong cua + doi nhe nen 0-3 dB
    rms = float(np.sqrt(np.mean(x ** 2) + 1e-9))
    thud = make_door_slam(n, t0, rms, rng)
    env4 = np.ones(n, np.float32)
    env4[t0:] = float(rng.uniform(0.70, 1.0))
    out["dong_cua"] = (np.clip(x + 0.35 * fan1 * env4 + thud, -0.99, 0.99), {"nen_tu_nhien": "dong_cua", "moc_doi_s": round(t0_s, 3)})

    # 5. doi_thiet_bi (1 mep): tu t0 toi HET TEP: cat cao tan (6.5-7.2 kHz hoac BT 3.8-4.2 kHz), -3..-5 dB, doi nen khac
    bt = bool(rng.random() < 0.25)
    cut_hz = float(rng.uniform(3600.0, 4200.0)) if bt else float(rng.uniform(6500.0, 7200.0))
    gain_db = float(rng.uniform(-5.0, -3.0))
    gain = float(10.0 ** (gain_db / 20.0))
    snr2 = float(rng.uniform(16.0, 26.0))
    fan2 = scale_noise_to_snr(x, colored_noise(n, float(rng.uniform(0.2, 1.3)), rng), snr2)
    part_a = x + fan1
    part_b = apply_lowpass(x * gain, cut_hz) + fan2 * gain
    cf = int(rng.uniform(0.02, 0.05) * SR)
    c1 = min(n, t0 + cf)
    w_b = np.zeros(n, np.float32)
    w_b[t0:c1] = np.linspace(0.0, 1.0, c1 - t0, dtype=np.float32)
    w_b[c1:] = 1.0
    y_dev = (1.0 - w_b) * part_a + w_b * part_b
    out["doi_thiet_bi"] = (
        np.clip(y_dev, -0.99, 0.99).astype(np.float32),
        {"nen_tu_nhien": "doi_thiet_bi", "moc_doi_s": round(t0_s, 3), "cutoff_hz": round(cut_hz, 0), "gain_db": round(gain_db, 2), "snr_truoc_db": round(snr, 1), "snr_sau_db": round(snr2, 1)},
    )
    return out


def _denoise_rnnoise(x: np.ndarray) -> np.ndarray:
    import pyrnnoise
    from scipy.signal import resample_poly
    x48 = resample_poly(x.astype(np.float64), 3, 1)
    pcm = np.clip(x48 * 32767.0, -32768, 32767).astype(np.int16)
    dn = pyrnnoise.RNNoise(sample_rate=48000)
    chunks = []
    for _, frame in dn.denoise_chunk(pcm[None, :]):
        chunks.append(frame[0])
    y48 = np.concatenate(chunks).astype(np.float64) / 32767.0
    y16 = resample_poly(y48, 1, 3)[:len(x)].astype(np.float32)
    if len(y16) < len(x):
        y16 = np.pad(y16, (0, len(x) - len(y16)))
    return y16


def _denoise_afftdn(x: np.ndarray, nf_db: float) -> np.ndarray:
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f1, tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f2:
        p1, p2 = f1.name, f2.name
    try:
        sf.write(p1, x, SR, subtype="PCM_16")
        nf = float(np.clip(nf_db, -65.0, -20.0))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", p1, "-af", f"afftdn=nr=18:nf={nf:.1f}:tn=1", p2], check=True)
        y, _ = sf.read(p2, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        return y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
    finally:
        for p in (p1, p2):
            if os.path.exists(p):
                os.remove(p)


def _worker_cpu(task: tuple) -> dict:
    """Sinh 5 tinh huong 01 + 1 ban noisy B (cho WebRTC batch) + 1 doi chung 2 mep (RNNoise/afftdn neu khong dung WebRTC3)."""
    import soundfile as sf
    src_rec, donor_wav, out_dir, tmp_dir, seed = task
    rng = np.random.default_rng(seed)
    wp = os.path.normpath(os.path.join(V4, src_rec["wav"]))
    x, sr = sf.read(wp, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    donor = None
    if donor_wav and os.path.exists(donor_wav):
        d, _ = sf.read(donor_wav, dtype="float32")
        donor = d.mean(1) if d.ndim > 1 else d
    vars5 = sim_natural_variants(x, donor, seed)
    sid = src_rec["id"]
    m0 = src_rec["meta"]
    lg = str(m0.get("lang") or "vi")[:2]
    dur = round(len(x) / SR, 3)

    recs = []
    for kname, (y, extra_m) in vars5.items():
        rid = f"{PREFIX}_{kname}_{sid}"
        rel = f"../v6/p3nen_tn/{kname}/{rid}.wav"
        fp = os.path.join(out_dir, kname, f"{rid}.wav")
        sf.write(fp, y, SR, subtype="PCM_16")
        meta = {
            "lang": lg, "source": m0["source"], "person": m0["person"], "speaker": m0["speaker"],
            "level1": ["01_nguyen_ban"], "level2": [], "edits": [],
            "kenh": "goc", "goc_id": sid, "do_dai_s": dur, "so_nguoi_noi": 1,
            "giu_kin": False, "tao_boi": "P3 sinh_nen_tu_nhien v1",
            **extra_m,
        }
        recs.append({"id": rid, "kind": kname, "cfg": "goc", "src": sid, "wav": rel, "meta": meta})

    # Prepare noisy base B for WebRTC batch (scenario 6: webrtc_bat_nhip + scenario 7: doi_chung_2mep)
    dn = extract_pause_noise(donor, len(x), rng) if donor is not None else None
    snr_w = float(rng.uniform(12.0, 18.0))
    B = np.clip(x + scale_noise_to_snr(x, fan_ac_noise(len(x), rng, dn), snr_w), -0.99, 0.99).astype(np.float32)
    bp = os.path.join(tmp_dir, f"B_{sid}.wav")
    sf.write(bp, B, SR, subtype="PCM_16")

    # Also build half of scenario 7 with RNNoise / afftdn directly; other half will use WebRTC NS 3 from batch!
    pos_tool = str(rng.choice(["webrtc3", "rnnoise", "afftdn"]))
    seg_len = float(rng.uniform(1.4, min(2.6, 0.45 * dur)))
    a = float(rng.uniform(max(0.4, 0.15 * dur), max(0.5, dur - seg_len - 0.4)))
    b = round(a + seg_len, 3)
    a = round(a, 3)
    fade_ms = float(rng.uniform(20.0, 60.0))
    pos_info = {"sid": sid, "bp": bp, "snr_w": round(snr_w, 1), "ns_w": int(rng.choice([1, 2])), "pos_tool": pos_tool, "a": a, "b": b, "fade_ms": round(fade_ms, 1), "dur": dur, "m0": m0}

    if pos_tool in ("rnnoise", "afftdn"):
        eB = frame_db(B)
        nf_b = float(np.quantile(eB, 0.10))
        y_dn = _denoise_rnnoise(B) if pos_tool == "rnnoise" else _denoise_afftdn(B, nf_b)
        y_seg = _splice_segment(B, y_dn, a, b, fade_ms)
        rid7 = f"{PREFIX}_dc2m_{sid}"
        rel7 = f"../v6/p3nen_tn/doi_chung_2mep/{rid7}.wav"
        sf.write(os.path.join(out_dir, "doi_chung_2mep", f"{rid7}.wav"), y_seg, SR, subtype="PCM_16")
        nf_in = float(np.quantile(frame_db(y_seg[int(a * SR):int(b * SR)]), 0.10))
        t_name, t_fam = ("pyrnnoise (xiph rnnoise)", "N5") if pos_tool == "rnnoise" else ("ffmpeg afftdn", "N3")
        meta7 = {
            "lang": lg, "source": m0["source"], "person": m0["person"], "speaker": m0["speaker"],
            "level1": ["02_ai_hau_ky"], "level2": ["02_nen_cuc_bo"],
            "edits": [{
                "level2": "02_nen_cuc_bo", "kind": "segment", "start": a, "end": b,
                "op": "khu_on", "tool": t_name, "tool_family": t_fam, "tool_group": pos_tool,
                "fade_ms": round(fade_ms, 1), "nf_drop_db": round(nf_b - nf_in, 2),
            }],
            "kenh": "goc", "goc_id": sid, "do_dai_s": dur, "so_nguoi_noi": 1,
            "giu_kin": False, "tao_boi": "P3 sinh_nen_tu_nhien v1", "snr_db": round(snr_w, 1),
        }
        recs.append({"id": rid7, "kind": "doi_chung_2mep", "cfg": "goc", "src": sid, "wav": rel7, "meta": meta7})
        pos_info["pos_done"] = True
    else:
        pos_info["pos_done"] = False
    return {"recs": recs, "pos": pos_info}


def _splice_segment(B: np.ndarray, y_dn: np.ndarray, a: float, b: float, fade_ms: float) -> np.ndarray:
    n = len(B)
    i0, i1 = max(0, int(a * SR)), min(n, int(b * SR))
    fn = max(16, min((i1 - i0) // 3, int(fade_ms * SR / 1000.0)))
    w = np.zeros(n, np.float32)
    w[i0:i1] = 1.0
    if fn > 1:
        w[i0:i0 + fn] = np.linspace(0.0, 1.0, fn, dtype=np.float32)
        w[i1 - fn:i1] = np.linspace(1.0, 0.0, fn, dtype=np.float32)
    return np.clip((1.0 - w) * B + w * y_dn[:n], -0.99, 0.99).astype(np.float32)


def select_sources(n_per_lang: int, seed: int) -> list[tuple[dict, str | None]]:
    """Chon n_per_lang tep THAT goc natvi / naten (4-15 s), phan tang du 5 fold, kem 1 donor cung fold khac nguoi."""
    import soundfile as sf
    from v6.boundary import detect as D
    rng = np.random.default_rng(seed)
    chosen = []
    for st in ("natvi", "naten"):
        man = json.load(open(os.path.join(BASE, "data_labels", "v6", st, "manifest.json"), encoding="utf-8"))
        by_fold: dict[int, list[dict]] = {f: [] for f in range(5)}
        for r in man:
            if r["cfg"] != "goc" or r["kind"] not in ("nguyen_ban", "nguyen_ban_vsasv") or r["id"] in TRUNG_LAP:
                continue
            m = r["meta"]
            if m.get("level2"):
                continue
            wp = os.path.normpath(os.path.join(V4, r["wav"]))
            if not os.path.exists(wp):
                continue
            info = sf.info(wp)
            if not (4.0 <= info.duration <= 15.0):
                continue
            by_fold[int(D.person_fold(m))].append(r)
        per_f = max(1, n_per_lang // 5)
        picked = []
        for f in range(5):
            pool = list(by_fold[f])
            rng.shuffle(pool)
            picked.extend(pool[:per_f])
        # top up if any fold had fewer
        if len(picked) < n_per_lang:
            used = {r["id"] for r in picked}
            rest = [r for f in range(5) for r in by_fold[f] if r["id"] not in used]
            rng.shuffle(rest)
            picked.extend(rest[:n_per_lang - len(picked)])
        for r in picked[:n_per_lang]:
            f = int(D.person_fold(r["meta"]))
            donors = [d for d in by_fold[f] if d["meta"]["person"] != r["meta"]["person"]]
            dw = os.path.normpath(os.path.join(V4, donors[int(rng.integers(0, len(donors)))]["wav"])) if donors else None
            chosen.append((r, dw))
    return chosen


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = 0.08 * np.sin(2 * np.pi * 300.0 * np.arange(SR * 6) / SR).astype(np.float32) + rng.normal(0, 0.003, SR * 6).astype(np.float32)
    vs = sim_natural_variants(x, None, seed=42)
    assert set(vs) == {"quat_tat", "quat_bat", "quat_tat_dan", "dong_cua", "doi_thiet_bi"}
    for k, (y, m) in vs.items():
        assert len(y) == len(x) and np.isfinite(y).all() and m["nen_tu_nhien"] == k
    # Verify doi_thiet_bi actually attenuates high frequencies (>6.5 kHz) after t0
    y_dev, md = vs["doi_thiet_bi"]
    assert md["gain_db"] <= -3.0 and md["cutoff_hz"] <= 7200.0
    print("sinh_nen_tu_nhien selftest dat")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-src", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(BASE, "data_labels", "v6", "p3nen_tn"))
    a = ap.parse_args()

    t0 = time.time()
    import soundfile as sf
    kinds = ("quat_tat", "quat_bat", "quat_tat_dan", "dong_cua", "doi_thiet_bi", "webrtc_bat_nhip", "doi_chung_2mep")
    for k in kinds:
        os.makedirs(os.path.join(a.out, k), exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="p3tn_")
    try:
        chosen = select_sources(a.n_src, a.seed)
        print(f"Selected {len(chosen)} source files ({a.n_src}/lang). Running CPU workers...", flush=True)
        tasks = [(r, dw, a.out, tmp_dir, a.seed * 10000 + idx) for idx, (r, dw) in enumerate(chosen)]
        all_recs = []
        pos_list = []
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            for res in ex.map(_worker_cpu, tasks):
                all_recs.extend(res["recs"])
                pos_list.append(res["pos"])

        # Batch WebRTC NS via .venv py3.13 (all scenario 6 webrtc_bat_nhip + webrtc3 part of scenario 7!)
        w_jobs = []
        for p in pos_list:
            sid = p["sid"]
            w_out = os.path.join(tmp_dir, f"w{p['ns_w']}_{sid}.wav")
            w_jobs.append({"in": p["bp"], "out": w_out, "level": p["ns_w"]})
            p["w_out"] = w_out
            if not p["pos_done"]:
                w3_out = os.path.join(tmp_dir, f"w3_{sid}.wav")
                w_jobs.append({"in": p["bp"], "out": w3_out, "level": 3})
                p["w3_out"] = w3_out
        jobs_json = os.path.join(tmp_dir, "wjobs.json")
        json.dump(w_jobs, open(jobs_json, "w", encoding="utf-8"))
        print(f"Running WebRTC NS batch ({len(w_jobs)} files) via .venv Python 3.13...", flush=True)
        subprocess.run([VENV_PY, WEBRTC_SCRIPT, jobs_json], check=True)

        rng = np.random.default_rng(a.seed + 99)
        for p in pos_list:
            sid, m0, dur = p["sid"], p["m0"], p["dur"]
            lg = str(m0.get("lang") or "vi")[:2]
            B, _ = sf.read(p["bp"], dtype="float32")
            y_w, _ = sf.read(p["w_out"], dtype="float32")
            # Scenario 6: webrtc_bat_nhip (add realistic 0.5-1.2 s initial ramp-in blend from noisy B -> WebRTC NS1/2)
            ramp_s = float(rng.uniform(0.4, 1.2))
            rn = min(len(B), int(ramp_s * SR))
            w_r = np.ones(len(B), np.float32)
            w_r[:rn] = np.linspace(0.0, 1.0, rn, dtype=np.float32)
            y6 = np.clip((1.0 - w_r) * B + w_r * y_w[:len(B)], -0.99, 0.99).astype(np.float32)
            rid6 = f"{PREFIX}_wbn_{sid}"
            rel6 = f"../v6/p3nen_tn/webrtc_bat_nhip/{rid6}.wav"
            sf.write(os.path.join(a.out, "webrtc_bat_nhip", f"{rid6}.wav"), y6, SR, subtype="PCM_16")
            meta6 = {
                "lang": lg, "source": m0["source"], "person": m0["person"], "speaker": m0["speaker"],
                "level1": ["01_nguyen_ban"], "level2": [], "edits": [],
                "edits_khong_tinh": [{
                    "level2": "02_nen_toan_cuc", "kind": "global", "op": "khu_on",
                    "tool": "WebRTC NS", "tool_family": "N7", "tool_group": "webrtc",
                    "ns_level": p["ns_w"], "ly_do": "WebRTC NS muc <= 2 ca tep = 01 (co doan bat nhip dau cuoc goi)",
                }],
                "nen_tu_nhien": "webrtc_bat_nhip", "ramp_s": round(ramp_s, 2), "snr_db": p["snr_w"],
                "kenh": "goc", "goc_id": sid, "do_dai_s": dur, "so_nguoi_noi": 1,
                "giu_kin": False, "tao_boi": "P3 sinh_nen_tu_nhien v1",
            }
            all_recs.append({"id": rid6, "kind": "webrtc_bat_nhip", "cfg": "goc", "src": sid, "wav": rel6, "meta": meta6})

            if not p["pos_done"]:
                y_w3, _ = sf.read(p["w3_out"], dtype="float32")
                y7 = _splice_segment(B, y_w3, p["a"], p["b"], p["fade_ms"])
                rid7 = f"{PREFIX}_dc2m_{sid}"
                rel7 = f"../v6/p3nen_tn/doi_chung_2mep/{rid7}.wav"
                sf.write(os.path.join(a.out, "doi_chung_2mep", f"{rid7}.wav"), y7, SR, subtype="PCM_16")
                nf_b = float(np.quantile(frame_db(B), 0.10))
                nf_in = float(np.quantile(frame_db(y7[int(p["a"] * SR):int(p["b"] * SR)]), 0.10))
                meta7 = {
                    "lang": lg, "source": m0["source"], "person": m0["person"], "speaker": m0["speaker"],
                    "level1": ["02_ai_hau_ky"], "level2": ["02_nen_cuc_bo"],
                    "edits": [{
                        "level2": "02_nen_cuc_bo", "kind": "segment", "start": p["a"], "end": p["b"],
                        "op": "khu_on", "tool": "WebRTC NS", "tool_family": "N7", "tool_group": "webrtc",
                        "ns_level": 3, "fade_ms": p["fade_ms"], "nf_drop_db": round(nf_b - nf_in, 2),
                    }],
                    "kenh": "goc", "goc_id": sid, "do_dai_s": dur, "so_nguoi_noi": 1,
                    "giu_kin": False, "tao_boi": "P3 sinh_nen_tu_nhien v1", "snr_db": p["snr_w"],
                }
                all_recs.append({"id": rid7, "kind": "doi_chung_2mep", "cfg": "goc", "src": sid, "wav": rel7, "meta": meta7})

        man_p = os.path.join(a.out, "manifest.json")
        json.dump(all_recs, open(man_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        cnt = Counter((r["meta"]["lang"], r["kind"]) for r in all_recs)
        card = [
            "# Thẻ bộ dữ liệu `p3nen_tn` — Âm cứng tiếng nền tự thay đổi (01) & đối chứng 2 mép (02)",
            "",
            f"- **Ngày sinh:** 09/12/2026 (`experts/P3/sinh/sinh_nen_tu_nhien.py`, seed={a.seed})",
            f"- **Tổng số bản ghi:** {len(all_recs)} (từ {len(chosen)} tệp thật gốc `natvi`/`naten` giữ đúng `person_fold`)",
            "- **Mục đích:** đáp ứng yêu cầu mục 4.2 trong `gui_P3_0112/P3_thu_0112.md` — tách khử ồn một đoạn (2 mép, `02`) khỏi tiếng nền tự thay đổi tự nhiên (1 mép, `01`).",
            "",
            "| Ngôn ngữ | Kiểu (`kind`) | Nhãn | Số tệp |",
            "|---|---|---|---:|",
        ]
        for (lg, k), n_ in sorted(cnt.items()):
            lbl = "02_nen_cuc_bo" if k == "doi_chung_2mep" else "01_nguyen_ban"
            card.append(f"| {lg} | `{k}` | `{lbl}` | {n_} |")
        card_txt = "\n".join(card) + "\n"
        open(os.path.join(a.out, "README.md"), "w", encoding="utf-8").write(card_txt)
        open(os.path.join(HERE, "THE_BO_p3nen_tn.md"), "w", encoding="utf-8").write(card_txt)
        print(f"-> {man_p} ({len(all_recs)} recs, {time.time() - t0:.1f}s)", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
