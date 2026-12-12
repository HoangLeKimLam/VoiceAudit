#!/usr/bin/env python3
"""
Phương pháp 8 (Bước 0 - Chặng C):
Phần Dư Độ Dốc Cắt Phổ Cao Tần Bù Ngữ Âm (Phoneme-Compensated HF Bandwidth Residual).

Cơ chế:
- Đo dải cao 5.0-7.9 kHz trực tiếp (§5 dòng 14) thất bại vì phụ thuộc mạnh vào âm vị (/s, x/ vs /u, o/).
- Dùng hồi quy Ridge khớp trên tệp thật `01` để dự báo phổ [5.0-7.9 kHz] từ vector ngữ âm `XLS-R tầng 12` + năng lượng nền [0.3-3.5 kHz].
- Phần dư r_HF(t) triệt tiêu biến thiên âm vị, phơi bày độ dốc cắt tần low-pass / resampling của codec lần 1
  ngay cả khi tệp đã bị nén lại một lượt sau khi sửa (trong 1 749 tệp không lưới MULCQG).
"""

import argparse
import json
import wave
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.linear_model import Ridge


def extract_hf_and_base_bands(wav_path: str, sr: int = 16000, hop: int = 320, win: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trích phổ log-năng lượng 6 dải cao [5.0-7.9 kHz], 1 mức nền [0.3-3.5 kHz], và SNR cục bộ."""
    with wave.open(wav_path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    n_f = max(1, (len(x) - win) // hop + 1)
    hann = np.hanning(win).astype(np.float32)
    df = sr / float(win)

    hf_edges = np.linspace(5000.0, 7900.0, 7)
    hf_bands = np.zeros((n_f, 6), dtype=np.float32)
    base_e = np.zeros(n_f, dtype=np.float32)

    b0_base, b1_base = int(300 / df), int(3500 / df)
    for i in range(n_f):
        seg = x[i * hop : i * hop + win] * hann
        p = np.abs(np.fft.rfft(seg)) ** 2 + 1e-10
        log_p = 10.0 * np.log10(p)
        base_e[i] = float(np.mean(log_p[b0_base:b1_base]))
        for bi in range(6):
            k0, k1 = int(hf_edges[bi] / df), max(int(hf_edges[bi] / df) + 1, int(hf_edges[bi + 1] / df))
            hf_bands[i, bi] = float(np.mean(log_p[k0:k1]))

    noise_floor = float(np.percentile(base_e, 10))
    snr_mask = (base_e - noise_floor) > 15.0  # chỉ xét khung SNR > 15 dB tránh bẫy VBR nói khẽ
    return hf_bands, base_e[:, None], snr_mask


def run_step0_pp8(meta: List[Dict], xlsr_dir: Path) -> Dict[str, float]:
    """
    Đầu vào:
      - `meta`: JSONL gồm `utt_id, fold, label, wav_path, has_codec_grid, gt_ghep, gt_xoa`
      - `xlsr_dir`: `<utt_id>.npy` chứa đặc trưng XLS-R tầng 12 (T, D)
    """
    folds = sorted({m["fold"] for m in meta})
    cache = {}
    for m in meta:
        hf, base, snr_m = extract_hf_and_base_bands(m["wav_path"])
        h12 = np.load(xlsr_dir / f"{m['utt_id']}.npy")
        t = min(len(hf), len(h12))
        X_in = np.concatenate([h12[:t], base[:t]], axis=1).astype(np.float32)
        cache[m["utt_id"]] = (X_in, hf[:t], snr_m[:t])

    # Đo độ nhảy t-test hai phía của phần dư r_HF tại biên thao tác trên nhóm KHÔNG có lưới codec
    jump_scores_pos, jump_scores_01 = [], []
    for f in folds:
        tr_01 = [m for m in meta if m["fold"] != f and m["label"] == "01"]
        va = [m for m in meta if m["fold"] == f]

        X_fit = np.concatenate([cache[m["utt_id"]][0][cache[m["utt_id"]][2]] for m in tr_01], axis=0)
        Y_fit = np.concatenate([cache[m["utt_id"]][1][cache[m["utt_id"]][2]] for m in tr_01], axis=0)
        ridge = Ridge(alpha=10.0).fit(X_fit, Y_fit)

        for m in va:
            X_in, hf, snr_m = cache[m["utt_id"]]
            r_hf = hf - ridge.predict(X_in)  # (T, 6)
            # Thống kê nhảy bậc 2 phía (cửa sổ 0.5s trái vs phải)
            w = 25
            max_jump = 0.0
            jumps = np.zeros(len(r_hf), dtype=np.float32)
            for i in range(w, len(r_hf) - w):
                ml = snr_m[i - w : i]
                mr = snr_m[i : i + w]
                if np.sum(ml) >= 5 and np.sum(mr) >= 5:
                    diff = r_hf[i - w : i][ml].mean(axis=0) - r_hf[i : i + w][mr].mean(axis=0)
                    jumps[i] = float(np.linalg.norm(diff))
            if m["label"] == "01":
                jump_scores_01.append(float(np.max(jumps)))
            elif m["label"] == "03" and not m.get("has_codec_grid", False):
                for g in m.get("gt_ghep", []) + m.get("gt_xoa", []):
                    for edge_t in (g["start"], g["end"]):
                        idx = max(0, min(len(jumps) - 1, int(edge_t / 0.02)))
                        lo, hi = max(0, idx - 5), min(len(jumps), idx + 6)
                        jump_scores_pos.append(float(np.max(jumps[lo:hi])))

    thr_05 = float(np.quantile(jump_scores_01, 0.995)) if jump_scores_01 else 0.0
    hits = sum(1 for s in jump_scores_pos if s >= thr_05)
    return {
        "no_grid_edges_evaluated": len(jump_scores_pos),
        "hits_at_05pct_fpr": hits,
        "hit_rate_at_05pct_fpr": round(hits / max(1, len(jump_scores_pos)), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Bước 0 PP8: Phần dư phổ cao tần bù ngữ âm XLS-R")
    ap.add_argument("--meta-jsonl", required=True)
    ap.add_argument("--xlsr-dir", required=True)
    args = ap.parse_args()
    meta = [json.loads(l) for l in Path(args.meta_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(run_step0_pp8(meta, Path(args.xlsr_dir)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
