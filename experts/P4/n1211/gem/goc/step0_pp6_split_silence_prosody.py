#!/usr/bin/env python3
"""
Phương pháp 6 (Bước 0 & Augmentation - Chặng C):
Tách nhãn 'rút lặng' khỏi 'xoá lời' (P_cut * P_loss|cut) với đối chiếu Hai Đảo Tiếng Nói Hữu Thanh (S_L, G, S_R)
+ 16 đặc trưng ngữ điệu/thanh điệu tiếng Việt + Cross-fade Augmentation 5-40 ms.

Đầu vào mỗi điểm nghi ngờ trong `--meta-jsonl`:
  - `wav_path`: đường dẫn wav 16 kHz
  - `t_center`: thời điểm đỉnh cắt / khoảng nghỉ nghi vấn (giây)
  - `group`: "03_xoa" | "01_rut_lang" | "01_natural_pause"
  - `fold`: int
  - `w2v_emb_npz`: (tùy chọn) file npz chứa `h12`, `h16` (T, D) của w2v-BERT 2.0 và `spk_emb` (T, D_spk)
"""

import argparse
import json
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def load_wav_16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def crossfade_splice_16k(left: np.ndarray, right: np.ndarray, fade_ms: float = 20.0, sr: int = 16000) -> np.ndarray:
    """
    Tạo mẫu nối raised-cosine cross-fade 5-40 ms (mô phỏng bộ sửa tay) kèm căn pha qua zero-crossing.
    Dùng để thay 50% phép nối cứng butt-splice khi sinh dữ liệu học `ghép` và `xoá`.
    """
    n_fade = max(16, int(sr * fade_ms / 1000.0))
    if len(left) <= n_fade or len(right) <= n_fade:
        return np.concatenate([left, right])
    t = np.linspace(0.0, np.pi, n_fade, dtype=np.float32)
    w_out = 0.5 * (1.0 + np.cos(t))
    w_in = 1.0 - w_out
    overlap = left[-n_fade:] * w_out + right[:n_fade] * w_in
    return np.concatenate([left[:-n_fade], overlap, right[n_fade:]]).astype(np.float32)


def estimate_f0_and_cpp_frames(x: np.ndarray, sr: int = 16000, hop: int = 320, win: int = 640) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Trích nhanh 4 chuỗi theo khung 20ms:
    - `log_e`: log năng lượng khung
    - `f0`: tần số cơ bản (Hz, 0 nếu vô thanh) bằng tự tương quan chuẩn hoá
    - `cpp`: Cepstral Peak Prominence (nhạy với chất giọng thanh môn / thanh nặng-ngã-hỏi tiếng Việt)
    - `h1_h2`: độ dốc phổ thấp H1 - H2 (dB, đo độ căng/thở dây thanh)
    """
    n_frames = max(1, (len(x) - win) // hop + 1)
    log_e = np.zeros(n_frames, dtype=np.float32)
    f0 = np.zeros(n_frames, dtype=np.float32)
    cpp = np.zeros(n_frames, dtype=np.float32)
    h1_h2 = np.zeros(n_frames, dtype=np.float32)

    min_lag, max_lag = int(sr / 400.0), int(sr / 65.0)  # 65-400 Hz
    hann = np.hanning(win).astype(np.float32)

    for i in range(n_frames):
        seg = x[i * hop : i * hop + win]
        e = float(np.mean(seg ** 2))
        log_e[i] = np.log10(e + 1e-10)
        if e < 1e-6:
            continue

        # Tự tương quan tìm F0
        sw = seg * hann
        ac = np.correlate(sw, sw, mode="full")[win - 1 :]
        ac0 = ac[0] + 1e-9
        sub = ac[min_lag : max_lag + 1] / ac0
        pk_idx = int(np.argmax(sub))
        if sub[pk_idx] > 0.35:
            lag = min_lag + pk_idx
            f0[i] = sr / float(lag)

        # Cepstrum cho CPP
        spec = np.abs(np.fft.rfft(sw, n=1024)) + 1e-8
        log_spec = np.log(spec)
        ceps = np.fft.irfft(log_spec)
        c_sub = ceps[min_lag : max_lag + 1]
        # Đường cơ sở tuyến tính của cepstrum
        x_ax = np.arange(len(c_sub), dtype=np.float32)
        slope, intercept = np.polyfit(x_ax, c_sub, 1)
        pk_c = int(np.argmax(c_sub))
        cpp[i] = float(c_sub[pk_c] - (slope * pk_c + intercept))

        # H1 - H2 nếu hữu thanh
        if f0[i] > 0:
            df = sr / 1024.0
            k1 = max(1, min(511, int(round(f0[i] / df))))
            k2 = max(1, min(511, int(round(2.0 * f0[i] / df))))
            h1_h2[i] = float(20.0 * np.log10(spec[k1] / (spec[k2] + 1e-8)))

    return log_e, f0, cpp, h1_h2


def anchor_speech_islands_features(x: np.ndarray, t_center: float, emb_h12: np.ndarray = None, emb_spk: np.ndarray = None) -> np.ndarray:
    """
    Nhảy qua khoảng nghỉ G quanh `t_center` để neo vào:
    - S_L: 400 ms tiếng nói hữu thanh cuối cùng bên trái
    - G:   khoảng nghỉ ở giữa
    - S_R: 400 ms tiếng nói hữu thanh đầu tiên bên phải
    Trả về 16 đặc trưng ngữ điệu-thanh điệu tiếng Việt (+ cosine speaker nếu có `emb_spk`).
    """
    log_e, f0, cpp, h1_h2 = estimate_f0_and_cpp_frames(x)
    c_idx = max(1, min(len(log_e) - 2, int(t_center / 0.02)))
    thr_e = np.percentile(log_e, 85) - 2.0  # -20 dB so với đỉnh tiếng nói

    # Tìm biên trái và phải của khoảng nghỉ G
    l_edge = c_idx
    while l_edge > 0 and log_e[l_edge] < thr_e:
        l_edge -= 1
    r_edge = c_idx
    while r_edge < len(log_e) - 1 and log_e[r_edge] < thr_e:
        r_edge += 1

    gap_frames = max(0, r_edge - l_edge)
    gap_s = gap_frames * 0.02

    # 20 khung = 400 ms tiếng nói hữu thanh mỗi bên
    sl_0, sl_1 = max(0, l_edge - 20), max(1, l_edge + 1)
    sr_0, sr_1 = min(len(log_e) - 1, r_edge), min(len(log_e), r_edge + 20)

    def voiced_stats(a0: int, a1: int):
        vf0 = f0[a0:a1]
        v_mask = vf0 > 0
        f0_m = float(np.median(vf0[v_mask])) if np.any(v_mask) else 0.0
        f0_end = float(np.mean(vf0[v_mask][-3:])) if np.sum(v_mask) >= 3 else f0_m
        f0_beg = float(np.mean(vf0[v_mask][:3])) if np.sum(v_mask) >= 3 else f0_m
        f0_slope = float((vf0[v_mask][-1] - vf0[v_mask][0]) / max(1, np.sum(v_mask))) if np.sum(v_mask) >= 2 else 0.0
        cpp_m = float(np.mean(cpp[a0:a1]))
        h_m = float(np.mean(h1_h2[a0:a1]))
        e_m = float(np.mean(log_e[a0:a1]))
        return f0_m, f0_beg, f0_end, f0_slope, cpp_m, h_m, e_m

    l_f0, _, l_f0_end, l_slope, l_cpp, l_h, l_e = voiced_stats(sl_0, sl_1)
    r_f0, r_f0_beg, _, r_slope, r_cpp, r_h, r_e = voiced_stats(sr_0, sr_1)

    # Bước nhảy F0 chuẩn hoá theo độ dài nghỉ (nghỉ càng ngắn, F0 càng phải liên tục)
    f0_jump = abs(r_f0_beg - l_f0_end) / (abs(l_f0) + 50.0) if (l_f0 > 0 and r_f0 > 0) else 0.0
    f0_jump_norm = f0_jump / (0.1 + gap_s)
    # Độ kéo dài vần cuối cụm hơi (phrase-final lengthening proxy: độ dốc giảm năng lượng & độ dài âm tiết cuối S_L)
    final_voiced_len = float(np.sum(log_e[max(0, l_edge - 15) : l_edge + 1] >= thr_e)) * 0.02
    gap_energy_std = float(np.std(log_e[l_edge : max(l_edge + 1, r_edge)]))
    gap_breath_peak = float(np.max(log_e[l_edge : max(l_edge + 1, r_edge)]) - np.min(log_e[l_edge : max(l_edge + 1, r_edge)]))

    spk_cos = 1.0
    if emb_spk is not None and len(emb_spk) > sr_0:
        v_l = emb_spk[sl_0:sl_1].mean(axis=0)
        v_r = emb_spk[sr_0:sr_1].mean(axis=0)
        spk_cos = float(np.dot(v_l, v_r) / (np.linalg.norm(v_l) * np.linalg.norm(v_r) + 1e-8))

    feats_16 = np.array(
        [
            gap_s,
            f0_jump,
            f0_jump_norm,
            l_slope,
            r_slope,
            abs(l_slope - r_slope),
            abs(l_cpp - r_cpp),
            l_cpp,
            r_cpp,
            abs(l_h - r_h),
            abs(l_e - r_e),
            final_voiced_len,
            gap_energy_std,
            gap_breath_peak,
            spk_cos,
            1.0 if (l_f0 > 0 and r_f0 > 0) else 0.0,
        ],
        dtype=np.float32,
    )
    if emb_h12 is not None and len(emb_h12) > sr_0:
        d_lr_h12 = emb_h12[sr_0:sr_1].mean(axis=0) - emb_h12[sl_0:sl_1].mean(axis=0)
        return np.concatenate([feats_16, d_lr_h12.astype(np.float32)])
    return feats_16


def run_step0_head_b(meta: List[Dict]) -> Dict[str, float]:
    """Kiểm tra Bước 0 Đầu B: phân biệt `03_xoa` với `01_rut_lang` + `01_natural_pause`."""
    X_list, y_list, folds_list = [], [], []
    for m in meta:
        x = load_wav_16k(m["wav_path"])
        h12, spk = None, None
        if m.get("w2v_emb_npz") and Path(m["w2v_emb_npz"]).exists():
            d = np.load(m["w2v_emb_npz"])
            h12 = d.get("h12")
            spk = d.get("spk_emb")
        X_list.append(anchor_speech_islands_features(x, m["t_center"], h12, spk))
        y_list.append(1 if m["group"] == "03_xoa" else 0)
        folds_list.append(m["fold"])

    X = np.asarray(X_list)
    y = np.asarray(y_list)
    folds = np.asarray(folds_list)
    probs = np.zeros(len(y), dtype=np.float32)

    for f in np.unique(folds):
        tr = folds != f
        va = folds == f
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=200, random_state=42).fit(X[tr], y[tr])
        probs[va] = clf.predict_proba(X[va])[:, 1]

    rut_mask = np.array([m["group"] in ("03_xoa", "01_rut_lang") for m in meta])
    auc_all = float(roc_auc_score(y, probs))
    auc_vs_rut = float(roc_auc_score(y[rut_mask], probs[rut_mask])) if np.sum(rut_mask) > 5 else 0.0
    return {"head_B_auc_all": round(auc_all, 4), "head_B_auc_xoa_vs_rut_lang": round(auc_vs_rut, 4), "n_samples": len(y)}


def main():
    ap = argparse.ArgumentParser(description="Bước 0 PP6: Đầu B tách rút lặng vs xoá lời neo tiếng nói (S_L, G, S_R)")
    ap.add_argument("--meta-jsonl", required=True)
    args = ap.parse_args()
    meta = [json.loads(l) for l in Path(args.meta_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(run_step0_head_b(meta), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
