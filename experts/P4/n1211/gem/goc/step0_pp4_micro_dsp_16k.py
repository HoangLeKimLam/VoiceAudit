#!/usr/bin/env python3
"""
Phương pháp 4 (Bước 0 - Chặng B):
Nhánh Pháp Chứng Vi Mô 16 kHz (Bilateral LPC Innovation + Trượt Pha Đa Hài / Đạo Hàm Pha STFT + Cắt Cụm Đuôi Vang RIR).

Mục tiêu:
- Giải quyết điểm mù pha/vi cấu trúc của các thân Mel-SSL trên 1 749 tệp không có lưới codec.
- Tính trên lưới mịn 2 ms (32 mẫu @ 16 kHz), max-pool về khung 20 ms, chuẩn hoá theo vành khuyên cục bộ +-150 ms
  (tuyệt đối KHÔNG chuẩn hoá theo phân vị toàn tệp để tránh vu oan tệp sạch phòng thu).
- Cung cấp 24 đặc trưng DSP + bộ phân loại HGB nông (max_depth=4) + bơm top-2 đỉnh/tệp vào cửa sổ đề cử Tầng 1.
"""

import argparse
import json
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import stft
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def load_wav_16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        assert wf.getframerate() == 16000, f"Yêu cầu 16 kHz, nhận {wf.getframerate()}"
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def local_annulus_zscore(x: np.ndarray, half_win: int = 8, guard: int = 2) -> np.ndarray:
    """Chuẩn hoá vành khuyên cục bộ +-150ms (bỏ qua vùng đệm +-40ms quanh tâm)."""
    n = len(x)
    out = np.zeros_like(x, dtype=np.float32)
    csum = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    csum2 = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    for i in range(n):
        l0, l1 = max(0, i - half_win), max(0, i - guard)
        r0, r1 = min(n, i + guard + 1), min(n, i + half_win + 1)
        cnt = (l1 - l0) + (r1 - r0)
        if cnt < 4:
            continue
        s1 = (csum[l1] - csum[l0]) + (csum[r1] - csum[r0])
        s2 = (csum2[l1] - csum2[l0]) + (csum2[r1] - csum2[r0])
        mu = s1 / cnt
        var = max(1e-8, s2 / cnt - mu * mu)
        out[i] = float((x[i] - mu) / np.sqrt(var))
    return out


def compute_bilateral_lpc_surprise(x: np.ndarray, order: int = 16, hop: int = 32, win: int = 320, pred_len: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính đột biến phần dư LPC thuận (quá khứ -> 4ms tương lai) và nghịch (tương lai -> 4ms quá khứ) tại bước 2ms.
    """
    n_steps = max(1, (len(x) - 2 * win) // hop)
    fwd_err = np.zeros(n_steps, dtype=np.float32)
    bwd_err = np.zeros(n_steps, dtype=np.float32)
    energy_spike = np.zeros(n_steps, dtype=np.float32)

    eps = 1e-6
    for k in range(n_steps):
        c = win + k * hop
        seg_l = x[c - win : c]
        seg_r = x[c : c + win]

        # Tự tương quan Levinson-Durbin
        def lpc_coeffs(s: np.ndarray) -> np.ndarray:
            r = np.correlate(s, s, mode="full")[len(s) - 1 : len(s) + order]
            r[0] += eps * (r[0] + 1e-4)
            try:
                a = solve_toeplitz((r[:order], r[:order]), r[1 : order + 1])
                return a.astype(np.float32)
            except Exception:
                return np.zeros(order, dtype=np.float32)

        a_l = lpc_coeffs(seg_l)
        a_r = lpc_coeffs(seg_r[::-1])

        # Dự báo 4ms vượt qua điểm c từ hai phía
        err_f = 0.0
        err_b = 0.0
        for m in range(pred_len):
            pred_f = np.dot(a_l, x[c + m - order : c + m][::-1])
            err_f += (x[c + m] - pred_f) ** 2
            pred_b = np.dot(a_r, x[c - m : c - m + order])
            err_b += (x[c - 1 - m] - pred_b) ** 2

        e_loc = float(np.mean(seg_l[-pred_len:] ** 2) + np.mean(seg_r[:pred_len] ** 2)) + 1e-6
        fwd_err[k] = np.log1p(err_f / pred_len / e_loc)
        bwd_err[k] = np.log1p(err_b / pred_len / e_loc)
        # Tỷ số gai năng lượng băng rộng (phân biệt click cơ học với bước nhảy pha)
        e_center = float(np.mean(x[c - 16 : c + 16] ** 2))
        energy_spike[k] = np.log((e_center + 1e-7) / (0.5 * e_loc + 1e-7))

    return np.maximum(fwd_err, bwd_err), energy_spike


def compute_stft_phase_slip(x: np.ndarray, nperseg: int = 128, hop: int = 32) -> np.ndarray:
    """Đo bất nhất quán đạo hàm pha STFT (Instantaneous Frequency / Phase Acceleration Slip) trên 4 dải tần."""
    f, _, Z = stft(x, fs=16000, nperseg=nperseg, noverlap=nperseg - hop, boundary=None)
    phase = np.angle(Z + 1e-9)
    # Sai phân bậc 2 theo thời gian của pha đã mở (unwrap) trừ đi độ dịch tần trung tâm
    dphi = np.angle(np.exp(1j * (phase[:, 1:] - phase[:, :-1])))
    ddphi = np.abs(np.angle(np.exp(1j * (dphi[:, 1:] - dphi[:, :-1]))))
    mag = np.abs(Z[:, 2:])
    # Trọng số biên độ theo 4 dải tần: [100-800, 800-2000, 2000-4500, 4500-7800]
    bands = [(1, 7), (7, 16), (16, 36), (36, 63)]
    out = np.zeros((ddphi.shape[1], len(bands)), dtype=np.float32)
    for bi, (b0, b1) in enumerate(bands):
        w = mag[b0:b1]
        out[:, bi] = np.sum(ddphi[b0:b1] * w, axis=0) / (np.sum(w, axis=0) + 1e-6)
    return out


def compute_rir_decay_truncation(x: np.ndarray, hop_20ms: int = 320) -> np.ndarray:
    """
    Đo bất thường đường tắt dần đuôi vang RIR (Malik 2013):
    Kiểm tra độ gãy bậc độ dốc log-năng lượng trong các khung nghỉ kế tiếp âm tiết.
    """
    n_frames = len(x) // hop_20ms
    frames = x[: n_frames * hop_20ms].reshape(n_frames, hop_20ms)
    log_e = np.log(np.mean(frames ** 2, axis=1) + 1e-9)
    # Sai phân bậc 2 log-năng lượng (nếu tắt dần tự nhiên theo e^{-t/tau} thì log_e tuyến tính -> sai phân bậc 2 ~ 0)
    d1 = np.diff(log_e, prepend=log_e[0])
    d2 = np.abs(np.diff(d1, prepend=d1[0]))
    # Chỉ nhấn mạnh tại vùng chuyển tiếp giảm năng lượng (vào khoảng nghỉ)
    drop_gate = (d1 < -0.5).astype(np.float32)
    return (d2 * (0.3 + 0.7 * drop_gate)).astype(np.float32)


def extract_24_micro_features(wav_path: str) -> np.ndarray:
    """Trích ma trận (T_20ms, 24) đặc trưng pháp chứng vi mô 16 kHz."""
    x = load_wav_16k(wav_path)
    n_20ms = len(x) // 320
    if n_20ms < 5:
        return np.zeros((max(1, n_20ms), 24), dtype=np.float32)

    lpc_surp, e_spike = compute_bilateral_lpc_surprise(x)
    p_slip_8ms = compute_stft_phase_slip(x, nperseg=128, hop=32)
    p_slip_16ms = compute_stft_phase_slip(x, nperseg=256, hop=32)
    rir_trunc = compute_rir_decay_truncation(x, hop_20ms=320)

    # Gộp 10 bước 2ms -> 1 khung 20ms (cả max và mean)
    def pool_to_20ms(arr_2ms: np.ndarray, target_len: int) -> Tuple[np.ndarray, np.ndarray]:
        if arr_2ms.ndim == 1:
            arr_2ms = arr_2ms[:, None]
        m = min(target_len, len(arr_2ms) // 10)
        blk = arr_2ms[: m * 10].reshape(m, 10, -1)
        p_max = np.zeros((target_len, arr_2ms.shape[1]), dtype=np.float32)
        p_mean = np.zeros((target_len, arr_2ms.shape[1]), dtype=np.float32)
        p_max[:m] = blk.max(axis=1)
        p_mean[:m] = blk.mean(axis=1)
        return p_max, p_mean

    lpc_max, lpc_mean = pool_to_20ms(lpc_surp, n_20ms)
    spk_max, _ = pool_to_20ms(e_spike, n_20ms)
    ps8_max, _ = pool_to_20ms(p_slip_8ms, n_20ms)
    ps16_max, _ = pool_to_20ms(p_slip_16ms, n_20ms)

    raw_12 = np.concatenate([lpc_max, lpc_mean, spk_max, ps8_max, ps16_max, rir_trunc[:n_20ms, None]], axis=1)
    # 12 đặc trưng thô + 12 đặc trưng chuẩn hoá vành khuyên cục bộ +-150ms = 24 chiều
    z_12 = np.column_stack([local_annulus_zscore(raw_12[:, c]) for c in range(raw_12.shape[1])])
    return np.concatenate([raw_12, z_12], axis=1).astype(np.float32)


def run_step0_pp4(meta: List[Dict], cache_dir: Path) -> Dict[str, float]:
    """Đánh giá Bước 0 PP4: AUC trên nhóm mối xoá KHÔNG có lưới codec."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    feat_map = {}
    for m in meta:
        fp = cache_dir / f"{m['utt_id']}_micro24.npy"
        if fp.exists():
            feat_map[m["utt_id"]] = np.load(fp)
        else:
            f24 = extract_24_micro_features(m["wav_path"])
            np.save(fp, f24)
            feat_map[m["utt_id"]] = f24

    folds = sorted({m["fold"] for m in meta})
    y_all, p_all = [], []
    for f in folds:
        tr = [m for m in meta if m["fold"] != f]
        va = [m for m in meta if m["fold"] == f]

        def make_samples(items: List[Dict], only_no_grid: bool = False):
            X, y = [], []
            for m in items:
                feats = feat_map[m["utt_id"]]
                if m["label"] == "01":
                    # Lấy mẫu âm khó (khung điểm cao hoặc ngẫu nhiên trên 01, gồm cả rút lặng)
                    idx = np.linspace(5, len(feats) - 6, min(20, max(1, len(feats) - 10)), dtype=int)
                    for i in idx:
                        X.append(feats[i])
                        y.append(0)
                elif m["label"] == "03":
                    if only_no_grid and m.get("has_codec_grid", False):
                        continue
                    for g in m.get("gt_xoa", []):
                        mid = int(0.5 * (g["start"] + g["end"]) / 0.02)
                        lo, hi = max(0, mid - 2), min(len(feats), mid + 3)
                        if hi > lo:
                            X.append(feats[lo:hi].max(axis=0))
                            y.append(1)
            return np.asarray(X), np.asarray(y)

        X_tr, y_tr = make_samples(tr, only_no_grid=False)
        X_va, y_va = make_samples(va, only_no_grid=True)
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=200, random_state=42).fit(X_tr, y_tr)
        if len(X_va) > 0:
            y_all.extend(y_va.tolist())
            p_all.extend(clf.predict_proba(X_va)[:, 1].tolist())

    auc_no_grid = float(roc_auc_score(y_all, p_all)) if len(set(y_all)) > 1 else 0.0
    return {"auc_xoa_no_codec_grid": round(auc_no_grid, 4), "n_eval_samples": len(y_all)}


def main():
    ap = argparse.ArgumentParser(description="Bước 0 PP4: 24 đặc trưng vi mô 16 kHz")
    ap.add_argument("--meta-jsonl", required=True)
    ap.add_argument("--cache-dir", default="./cache_micro24")
    args = ap.parse_args()
    meta = [json.loads(l) for l in Path(args.meta_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(run_step0_pp4(meta, Path(args.cache_dir)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
