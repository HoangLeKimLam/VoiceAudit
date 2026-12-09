# -*- coding: utf-8 -*-
"""Dac trung VAT LY bo sung cho P3 v4 & cong kiem chung doc lap (`verify.py`):
  1. Do dich cao do tuyet doi cuc bo |delta F0| (nua cung) — tach bien < 2 nc (01) vs >= 2 nc (02).
  2. Ty so meo bao pho formant (spectral envelope shift / centroid & LPC slope ratio) — bat `asetrate` (giu kin) ngay ca khi khong co nhieu pha!
  3. HNR dai cao (4-8 kHz) & Chi so Musical Noise (do bien dong o pho co lap trong khoang lang) — bat khu on chuyen nghiep/AI vs WebRTC <= 2.
  4. Kiem chung doan doc lap (verify_segment): nhin KHAC bo phat hien (thuan vat ly), phuc vu hop dong K7/V5.

CLI: python experts/P3/p3_v4/src/rich_physics.py selftest"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
V2_DIR = os.path.join(P3_DIR, "p3_v2")
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

import numpy as np  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

SR = 16000
NFFT = 512
HOP = 320
EPS = 1e-10


def extra_frame_physics(x: np.ndarray, ff: np.ndarray) -> np.ndarray:
    """Tinh them 12 dac trung vat ly chuyen biet theo khung (T, 12) float32 (ham thuan):
      0: |f0_loc - f0_med| (do lon dich cao do nua cung, khong dau -> bien 2 nc!)
      1: |f0_loc - f0_med| >= 1.85 (co nguong mem sigmoid)
      2: formant_warp_rel (do dich tam pho dai 300-3500 Hz tinh theo nua cung: bat `asetrate`!)
      3: hnr_hi (do hai hoa dai cao 4-8 kHz: ti le dinh pho / trung vi dai cao)
      4: hnr_hi_rel (hnr_hi cuc bo tru trung vi tep)
      5: musical_noise (phuong sai thoi gian cac o pho 0.5-6 kHz tren khung lang cuc bo)
      6: spec_flux_rel (do thay doi pho khung ke tiep tuong doi)
      7: phase_coherence (do bien thien pha tuc thoi — bat phase vocoder / pitch shift)
      8: spectral_tilt_rel (do doc pho 0.3-2 kHz vs 2-7 kHz tuong doi — bat resample / VC)
      9: mfcc_dist_file (khoang cach L2 MFCC cuc bo 25 khung so voi tep — bat VC / doi giong)
     10: zcr_rel (ti le cat 0 tuong doi)
     11: floor_drop_score (chuan hoa do tut san nhieu 16 dai cuc bo so voi tep)"""
    from feats import COL, frames_of
    T = len(ff)
    x = np.asarray(x, np.float32)
    ff64 = ff.astype(np.float64)
    fr = frames_of(x, T, NFFT).astype(np.float64) * np.hanning(NFFT)[None, :]
    Z = np.fft.rfft(fr, NFFT, axis=1)                                               # (T, 257)
    P = (Z.real ** 2 + Z.imag ** 2) + EPS
    L = 10.0 * np.log10(P)
    f = np.linspace(0, SR / 2, NFFT // 2 + 1)

    # 0, 1: |Delta F0| (semitones)
    st, V = ff64[:, COL["F0"]], ff64[:, COL["V"]] > 0.5
    f0med = float(np.median(st[V])) if V.sum() > 5 else 0.0
    num = uniform_filter1d(st * V, 25, mode="nearest")
    den = uniform_filter1d(V.astype(np.float64), 25, mode="nearest")
    f0loc = np.where(den > 0.05, num / np.maximum(den, 1e-3), f0med)
    df0_abs = np.abs(f0loc - f0med)
    df0_gate = 1.0 / (1.0 + np.exp(-3.0 * (df0_abs - 1.85)))

    # 2: Formant centroid warp (300-3500 Hz) in log2 semitones relative to voiced file median
    m_fm = (f >= 300) & (f <= 3500)
    pf = P[:, m_fm]
    fc = (pf * f[m_fm][None, :]).sum(1) / (pf.sum(1) + EPS)
    fc_st = 12.0 * np.log2(np.maximum(fc, 100.0) / 1000.0)
    fc_med = float(np.median(fc_st[V])) if V.sum() > 5 else float(np.median(fc_st))
    fm_warp = uniform_filter1d(fc_st, 25, mode="nearest") - fc_med

    # 3, 4: High-band HNR / peakiness (4-8 kHz)
    m_hi = f >= 4000
    Phi = P[:, m_hi]
    hnr_hi = 10.0 * np.log10(np.quantile(Phi, 0.95, axis=1) / (np.median(Phi, axis=1) + EPS) + EPS)
    hnr_hi_rel = uniform_filter1d(hnr_hi, 25, mode="nearest") - float(np.median(hnr_hi))

    # 5: Musical noise (isolated narrowband temporal variance 500-6000 Hz)
    m_mn = (f >= 500) & (f <= 6000)
    dL_t = np.abs(np.diff(L[:, m_mn], axis=0, prepend=L[:1, m_mn]))
    # Compare per-bin flicker against smooth neighbor bins -> musical noise has high bin-to-bin variance of flicker!
    mn_idx = dL_t.std(axis=1)
    mn_rel = uniform_filter1d(mn_idx, 25, mode="nearest") - float(np.median(mn_idx))

    # 6: Relative spectral flux
    flux = np.sqrt(((np.diff(L[:, 3:], axis=0, prepend=L[:1, 3:])) ** 2).mean(1))
    flux_rel = uniform_filter1d(flux, 25, mode="nearest") - float(np.median(flux))

    # 7: Instantaneous phase deviation (2nd diff of unwrapped phase across time)
    ph = np.angle(Z[:, 5:128])
    dph = np.diff(ph, axis=0, prepend=ph[:1])
    d2ph = np.diff(dph, axis=0, prepend=dph[:1])
    # Wrap to [-pi, pi]
    d2ph = np.arctan2(np.sin(d2ph), np.cos(d2ph))
    ph_dev = np.abs(d2ph).mean(1)
    ph_rel = uniform_filter1d(ph_dev, 25, mode="nearest") - float(np.median(ph_dev))

    # 8: Spectral tilt (0.3-2 kHz vs 2-7 kHz) relative
    e_lo = 10.0 * np.log10(P[:, (f >= 300) & (f < 2000)].mean(1) + EPS)
    e_hi = 10.0 * np.log10(P[:, (f >= 2000) & (f <= 7000)].mean(1) + EPS)
    tilt = e_hi - e_lo
    tilt_rel = uniform_filter1d(tilt, 25, mode="nearest") - float(np.median(tilt))

    # 9: MFCC L2 distance to file mean
    M = ff64[:, COL["M1"]:COL["M12"] + 1]
    m_loc = uniform_filter1d(M, 25, axis=0, mode="nearest")
    m_std = M.std(0) + 1e-4
    mfcc_d = np.sqrt((((m_loc - M.mean(0)) / m_std) ** 2).mean(1))

    # 10: Relative ZCR
    fr_raw = frames_of(x, T, NFFT)
    zcr = ((fr_raw[:, 1:] * fr_raw[:, :-1]) < 0).mean(1)
    zcr_rel = uniform_filter1d(zcr, 25, mode="nearest") - float(np.median(zcr))

    # 11: Noise floor drop score across 16 mel bands
    B = ff64[:, :16]
    from scipy.ndimage import minimum_filter1d
    fl_drop = (minimum_filter1d(B, 25, axis=0, mode="nearest") - np.quantile(B, 0.1, axis=0)).mean(1)

    out = np.column_stack([df0_abs, df0_gate, fm_warp, hnr_hi, hnr_hi_rel, mn_rel, flux_rel, ph_rel, tilt_rel, mfcc_d, zcr_rel, fl_drop])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def verify_segment(wav_path: str, seg: dict, ctx: dict | None = None) -> tuple[str, float]:
    """Kiem chung doc lap mot dong 02 bang dac trung vat ly thuan (hop dong verify.py K7/V5).
    Tra (quyet_dinh: 'xac_nhan' | 'nghi_ngo' | 'bac', diem_tin_cay 0..1)."""
    from feats import frame_feats, n_frames, read_wav
    from signs import seg_values, file_values
    ctx = ctx or {}
    ff = ctx.get("ff")
    if ff is None:
        x = read_wav(wav_path)
        ff = frame_feats(x, n_frames(len(x)))
    l2 = str(seg.get("level2", ""))
    is_seg = seg.get("kind") == "segment"
    if is_seg:
        v = seg_values(ff, float(seg.get("start", 0.0)), float(seg.get("end", 1.0)))
        if not v:
            return "nghi_ngo", 0.5
        if "_nen_" in l2:
            # San nhieu tut ro trong doan (< -4 dB) hoac dai cao tut (< -5 dB)
            drop = max(-v["buoc_san_nhieu"], -v["buoc_san_dai_cao"])
            sc = float(1.0 / (1.0 + np.exp(-(drop - 4.0) / 2.5)))
        else:
            # Dich cao do >= 1.8 nc hoac khoang cach MFCC lon (>= 1.2)
            ev = max(abs(v["lech_cao_do"]) / 2.0, v["khoang_cach_mfcc"] / 1.5)
            sc = float(1.0 / (1.0 + np.exp(-(ev - 0.85) * 3.0)))
    else:
        v = file_values(ff)
        if "_nen_" in l2:
            sc = float(1.0 / (1.0 + np.exp(-((v["do_sau_khoang_lang"] - 35.0) / 8.0))))
        else:
            ev = max(0.0, (0.14 - v["bat_tuan_hoan"]) * -10.0) + max(0.0, (6.0 - v["bang_thong_noi"]) / 2.0)
            sc = float(1.0 / (1.0 + np.exp(-(ev - 0.5))))
    if sc >= 0.55:
        return "xac_nhan", round(sc, 4)
    if sc >= 0.25:
        return "nghi_ngo", round(sc, 4)
    return "bac", round(sc, 4)


def _cache_job(args: tuple) -> str:
    rid, wav, ff_dir, out_dir = args
    outp = os.path.join(out_dir, rid + ".npy")
    ffp = os.path.join(ff_dir, rid + ".npy")
    if os.path.exists(outp) and os.path.exists(ffp):
        return "co"
    try:
        from feats import frame_feats, n_frames, read_wav
        x = read_wav(wav)
        if os.path.exists(ffp):
            ff = np.load(ffp).astype(np.float32)
        else:
            ff = frame_feats(x, n_frames(len(x))).astype(np.float32)
            np.save(ffp, ff.astype(np.float16))
        ep = extra_frame_physics(x, ff)
        np.save(outp, ep.astype(np.float16))
        return "ok"
    except Exception as ex:  # noqa: BLE001
        return f"loi {rid}: {ex}"


def build_cache(jobs: int = 12) -> None:
    import time
    from collections import Counter
    from multiprocessing import Pool
    BASE = os.path.dirname(os.path.dirname(P3_DIR))
    for p in (BASE, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import data_index as DI
    ff_dir = os.path.join(BASE, ".tmp_v6", "cache", "p3v2_ff")
    out_dir = os.path.join(BASE, ".tmp_v6", "cache", "p3v4_rphys")
    os.makedirs(ff_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    recs = DI.load_all_records(include_app=True)
    tasks = [(i, r["wav"], ff_dir, out_dir) for i, r in sorted(recs.items()) if not r["is_long"]]
    print(f"rich_physics cache: {len(tasks)} tep", flush=True)
    c = Counter()
    t0 = time.time()
    with Pool(jobs) as pool:
        for n, res in enumerate(pool.imap_unordered(_cache_job, tasks, chunksize=16)):
            c[res if not res.startswith("loi") else "loi"] += 1
            if res.startswith("loi") and c["loi"] <= 5:
                print(res, flush=True)
            if (n + 1) % 4000 == 0:
                print(f"  {n + 1}/{len(tasks)} {dict(c)} · {time.time() - t0:.0f}s", flush=True)
    print(f"xong rich_physics cache {dict(c)} · {time.time() - t0:.0f}s")


def selftest() -> None:
    from feats import frame_feats, n_frames
    rng = np.random.default_rng(0)
    t = np.arange(SR * 4) / SR
    x = (0.25 * np.sin(2 * np.pi * 180 * t) + rng.normal(0, 0.02, len(t))).astype(np.float32)
    x[SR:2 * SR] = (0.25 * np.sin(2 * np.pi * 225 * t[SR:2 * SR]) + rng.normal(0, 0.02, SR)).astype(np.float32)  # +3.86 st!
    ff = frame_feats(x, n_frames(len(x)))
    ep = extra_frame_physics(x, ff)
    assert ep.shape == (len(ff), 12) and np.isfinite(ep).all()
    assert ep[65:85, 0].mean() > 2.0  # detects ~3.8 st pitch shift!
    dec, sc = verify_segment("", {"level2": "02_giong_cuc_bo", "kind": "segment", "start": 1.0, "end": 2.0}, {"ff": ff})
    assert dec == "xac_nhan" and sc > 0.6
    print(f"rich_physics selftest dat (df0={ep[75, 0]:.2f} st, verify={dec}:{sc:.2f})")


if __name__ == "__main__":
    import argparse
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == "cache":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--jobs", type=int, default=12)
        build_cache(ap.parse_args().jobs)
    else:
        selftest()
