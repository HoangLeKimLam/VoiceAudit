#!/usr/bin/env python3
"""
Phương pháp 3 (Bước 0 - Chặng A):
Nội tuyến hoá LEN trước ngưỡng phân vị P0 + Nén đuôi cực trị từng mô hình con (Pre-Fusion Soft-Clamping).

Mục tiêu:
1. Bịt lỗ rò ngân sách Req 4 do LEN thêm dòng sau giải mã (nhất là trên bản 'rút lặng' 01).
2. Giảm phương sai trượt phân vị bậc cực trị k ~ 2.3 giữa các fold OOF.
3. Hạ ngưỡng tệp thật hạng 3 của cột xoá để mở thêm recall cho 7b vi.

Đầu vào mỗi tệp trong `--oof-scores-npz-dir`:
  File `<utt_id>.npz` chứa mảng (T,) theo khung 20ms:
    - `stage1_xoa`: z-score tầng 1 (XLS-R + Zipformer)
    - `w2v_xoa`: logit LoRA w2v-BERT 2.0
    - `mulcqg_xoa`: log-odds từ MULCQG
    - `len_llr`: log-likelihood ratio đổi trạng thái Viterbi của LEN theo khung
    - `voiced_mask`: bool (T,) khung có tiếng nói
  Và file `--meta-jsonl` gồm `utt_id, fold, label ("01"|"02"|"03"), gt_xoa ([{start, end}])`.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def distance_to_voiced_sec(voiced_mask: np.ndarray, hop_s: float = 0.02) -> np.ndarray:
    """Khoảng cách (giây) từ mỗi khung tới khung tiếng nói gần nhất."""
    n = len(voiced_mask)
    idx = np.arange(n)
    v_idx = idx[voiced_mask]
    if len(v_idx) == 0:
        return np.full(n, 10.0, dtype=np.float32)
    pos = np.searchsorted(v_idx, idx)
    d_right = np.where(pos < len(v_idx), np.abs(v_idx[np.minimum(pos, len(v_idx) - 1)] - idx), n)
    d_left = np.where(pos > 0, np.abs(idx - v_idx[np.maximum(pos - 1, 0)]), n)
    return np.minimum(d_left, d_right).astype(np.float32) * hop_s


def concave_soft_clamp(u: np.ndarray, tau_95: float, beta: float) -> np.ndarray:
    """
    Hàm đơn điệu lõm (giống log-compress) cho phần vượt phân vị 95%:
    g(u) = u nếu u <= tau_95
         = tau_95 + beta * log(1 + (u - tau_95) / beta) nếu u > tau_95
    Ngăn một đầu con đơn lẻ bắn +12 sigma trên tệp 01 phá vỡ ngưỡng tổng.
    """
    over = np.maximum(0.0, u - tau_95)
    return np.where(u <= tau_95, u, tau_95 + beta * np.log1p(over / max(beta, 1e-4)))


def extract_peaks_1d(score: np.ndarray, thresh: float, min_dist_frames: int = 15) -> List[Tuple[int, float]]:
    """Tách đỉnh đơn giản theo ngưỡng & NMS khoảng cách tối thiểu (300ms)."""
    order = np.argsort(-score)
    suppressed = np.zeros(len(score), dtype=bool)
    peaks = []
    for idx in order:
        if score[idx] < thresh:
            break
        if suppressed[idx]:
            continue
        peaks.append((int(idx), float(score[idx])))
        lo = max(0, idx - min_dist_frames)
        hi = min(len(score), idx + min_dist_frames + 1)
        suppressed[lo:hi] = True
    return peaks


def evaluate_5fold_pp3(
    meta: List[Dict],
    npz_dir: Path,
    tau_decay_s: float = 0.25,
    beta_stage1: float = 1.5,
    beta_w2v: float = 2.0,
    beta_codec: float = 3.5,
    w_len: float = 0.6,
) -> Dict[str, float]:
    # Cache dữ liệu từng tệp
    cache = {}
    for m in meta:
        d = np.load(npz_dir / f"{m['utt_id']}.npz")
        dist_v = distance_to_voiced_sec(d["voiced_mask"].astype(bool))
        w_speech = np.exp(-dist_v / tau_decay_s).astype(np.float32)
        cache[m["utt_id"]] = {
            "s1": d["stage1_xoa"].astype(np.float32),
            "w2v": d["w2v_xoa"].astype(np.float32),
            "mul": d["mulcqg_xoa"].astype(np.float32),
            "len": (d["len_llr"].astype(np.float32) * w_speech),
        }

    folds = sorted({m["fold"] for m in meta})
    fp01_count, n01_count = 0, 0
    tp_total, fp_total, fn_total = 0, 0, 0

    for f in folds:
        tr_01 = [m for m in meta if m["fold"] != f and m["label"] == "01"]
        va_all = [m for m in meta if m["fold"] == f]

        # Ước lượng phân vị 95% theo khung trên tệp 01 của fold train (không rò rỉ test)
        s1_01 = np.concatenate([cache[m["utt_id"]]["s1"] for m in tr_01])
        w2v_01 = np.concatenate([cache[m["utt_id"]]["w2v"] for m in tr_01])
        codec_01 = np.concatenate([cache[m["utt_id"]]["mul"] + w_len * cache[m["utt_id"]]["len"] for m in tr_01])

        tau_s1 = float(np.percentile(s1_01, 95.0))
        tau_w2v = float(np.percentile(w2v_01, 95.0))
        tau_cod = float(np.percentile(codec_01, 95.0))

        def fused_score(uid: str) -> np.ndarray:
            c = cache[uid]
            return (
                concave_soft_clamp(c["s1"], tau_s1, beta_stage1)
                + concave_soft_clamp(c["w2v"], tau_w2v, beta_w2v)
                + concave_soft_clamp(c["mul"] + w_len * c["len"], tau_cod, beta_codec)
            )

        # Đặt ngưỡng cố định 0.5% số tệp thật (01) trên fold train (đúng quy tắc P0)
        tr_max = np.array([float(np.max(fused_score(m["utt_id"]))) for m in tr_01])
        thresh = float(np.quantile(tr_max, 0.995))

        for m in va_all:
            sc = fused_score(m["utt_id"])
            peaks = extract_peaks_1d(sc, thresh, min_dist_frames=15)
            pred_times = [idx * 0.02 for idx, _ in peaks]
            if m["label"] == "01":
                n01_count += 1
                if pred_times:
                    fp01_count += 1
            gt_xoa = m.get("gt_xoa", [])
            matched = set()
            for g in gt_xoa:
                mid = 0.5 * (g["start"] + g["end"])
                hit = next((i for i, pt in enumerate(pred_times) if i not in matched and abs(pt - mid) <= 0.5), None)
                if hit is not None:
                    matched.add(hit)
                    tp_total += 1
                else:
                    fn_total += 1
            fp_total += len(pred_times) - len(matched)

    f1 = (2 * tp_total) / max(1, 2 * tp_total + fp_total + fn_total)
    return {
        "n_01": n01_count,
        "fp_01": fp01_count,
        "fpr_01_pct": round(100.0 * fp01_count / max(1, n01_count), 3),
        "tp_xoa": tp_total,
        "fp_xoa": fp_total,
        "fn_xoa": fn_total,
        "f1_xoa_7b": round(f1, 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Bước 0 PP3: Nội tuyến hoá LEN & Soft-Clamping")
    ap.add_argument("--meta-jsonl", required=True)
    ap.add_argument("--oof-scores-npz-dir", required=True)
    ap.add_argument("--tau-decay-s", type=float, default=0.25)
    ap.add_argument("--w-len", type=float, default=0.6)
    args = ap.parse_args()

    meta = [json.loads(l) for l in Path(args.meta_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    res = evaluate_5fold_pp3(meta, Path(args.oof_scores_npz_dir), tau_decay_s=args.tau_decay_s, w_len=args.w_len)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
