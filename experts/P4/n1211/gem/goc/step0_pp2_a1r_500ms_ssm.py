#!/usr/bin/env python3
"""
Phương pháp 2 (Bước 0 - Chặng A):
Tái huấn luyện A1R theo cổng cứng 500 ms + Ma trận Tự Tương Đồng Kênh toàn tệp (SSM) & Vân Chéo Copy-Move.

Cơ chế:
1. Xây ma trận tự tương đồng môi trường S_ij = cos(phi_env[i], phi_env[j]) theo khối 200ms hữu thanh.
   - Với đoạn ghép ngoại lai [t1, t2], mọi khối ngoài [t1, t2] giống nhau tạo cấu trúc bàn cờ hạng thấp toàn tệp,
     giúp ghim ranh giới ghép sát tiếng nói thay vì trôi vào khoảng lặng (>500ms).
2. Đường chéo phụ của ma trận tự tương đồng pitch+formant bắt ghép copy-move nội tệp (cùng 1 bản ghi).
3. Đổi nhãn huấn luyện A1R trên 24 đề cử mép:
   y = 0.35 * IoU + 0.65 * I(|t1_hat - t1| <= 0.5 and |t2_hat - t2| <= 0.5).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def block_mean_norm(feat: np.ndarray, voiced: np.ndarray, block_frames: int = 10) -> np.ndarray:
    """Gộp đặc trưng về khối 200ms (10 khung 20ms) và chuẩn hoá L2."""
    n = len(feat) // block_frames
    if n == 0:
        return np.zeros((1, feat.shape[1]), dtype=np.float32)
    f_blk = feat[: n * block_frames].reshape(n, block_frames, -1).mean(axis=1)
    norms = np.linalg.norm(f_blk, axis=1, keepdims=True) + 1e-8
    return (f_blk / norms).astype(np.float32)


def compute_ssm_and_copymove_features(
    env_emb: np.ndarray,
    prosody_emb: np.ndarray,
    voiced: np.ndarray,
    t1_s: float,
    t2_s: float,
    block_s: float = 0.2,
) -> np.ndarray:
    """Tính 4 đặc trưng đối chiếu toàn cục SSM & vân chéo Copy-Move cho ứng viên [t1_s, t2_s]."""
    blk_env = block_mean_norm(env_emb, voiced, block_frames=10)
    m = len(blk_env)
    b0 = max(0, min(m - 1, int(t1_s / block_s)))
    b1 = max(b0 + 1, min(m, int(t2_s / block_s) + 1))

    # Ma trận tương đồng toàn tệp S = X @ X^T (BLAS cực nhanh, < 3ms cho tệp 5 phút)
    S = blk_env @ blk_env.T
    inside = np.zeros(m, dtype=bool)
    inside[b0:b1] = True
    outside = ~inside

    if np.any(inside) and np.any(outside):
        sim_in_in = float(np.mean(S[np.ix_(inside, inside)]))
        sim_out_out = float(np.mean(S[np.ix_(outside, outside)]))
        sim_in_out = float(np.mean(S[np.ix_(inside, outside)]))
        checkerboard_contrast = 0.5 * (sim_in_in + sim_out_out) - sim_in_out
    else:
        sim_in_out, checkerboard_contrast = 0.0, 0.0

    # Độ tương phản ngay tại 2 mép (+/- 400ms)
    b_l = max(0, b0 - 2)
    b_r = min(m, b1 + 2)
    left_jump = float(1.0 - np.mean(S[b_l:b0, b0 : min(b1, b0 + 2)])) if b0 > b_l else 0.0
    right_jump = float(1.0 - np.mean(S[max(b0, b1 - 2) : b1, b1:b_r])) if b_r > b1 else 0.0

    # Vân chéo Copy-Move trên đặc trưng pitch+formant (cho đoạn >= 350ms)
    blk_pro = block_mean_norm(prosody_emb, voiced, block_frames=10)
    Sp = blk_pro @ blk_pro.T
    diag_max = 0.0
    seg_len = b1 - b0
    if seg_len >= 2:
        for shift in range(2, m - seg_len + 1):
            if abs(shift - b0) < max(3, seg_len):  # tránh chính nó
                continue
            score = float(np.mean(np.diag(Sp[b0:b1, shift : shift + seg_len])))
            if score > diag_max:
                diag_max = score

    return np.array([checkerboard_contrast, left_jump, right_jump, diag_max], dtype=np.float32)


def interval_iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def run_5fold_a1r(meta: List[Dict], npz_dir: Path) -> Dict[str, float]:
    """
    Mỗi bản ghi `meta` chứa:
      `a1r_items`: [{"gt_start": float, "gt_end": float, "cands": [{"start": float, "end": float, "feats": [float]}]}]
    """
    folds = sorted({m["fold"] for m in meta})
    total_gt = 0
    hit_500ms_old, hit_500ms_new, oracle_500ms = 0, 0, 0
    ious_old, ious_new = [], []

    # Cache SSM
    cache = {m["utt_id"]: np.load(npz_dir / f"{m['utt_id']}.npz") for m in meta}

    def build_rows(items_meta: List[Dict]):
        X, y_iou, y_500, groups = [], [], [], []
        for m in items_meta:
            d = cache[m["utt_id"]]
            env, pro, v = d["env_emb"], d["prosody_emb"], d["voiced_mask"].astype(bool)
            for it in m.get("a1r_items", []):
                gt = (it["gt_start"], it["gt_end"])
                gx, giou, g500 = [], [], []
                for c in it["cands"]:
                    ssm_f = compute_ssm_and_copymove_features(env, pro, v, c["start"], c["end"])
                    gx.append(np.concatenate([np.asarray(c["feats"], dtype=np.float32), ssm_f]))
                    iou = interval_iou((c["start"], c["end"]), gt)
                    ok500 = 1.0 if max(abs(c["start"] - gt[0]), abs(c["end"] - gt[1])) <= 0.5 else 0.0
                    giou.append(iou)
                    g500.append(0.35 * iou + 0.65 * ok500)
                if gx:
                    groups.append((it, gx, giou))
                    X.extend(gx)
                    y_iou.extend(giou)
                    y_500.extend(g500)
        return np.asarray(X), np.asarray(y_iou), np.asarray(y_500), groups

    for f in folds:
        tr = [m for m in meta if m["fold"] != f]
        va = [m for m in meta if m["fold"] == f]
        X_tr, y_iou_tr, y_500_tr, _ = build_rows(tr)
        _, _, _, va_groups = build_rows(va)

        model_old = HistGradientBoostingRegressor(max_depth=4, max_iter=150, random_state=42).fit(X_tr[:, :-4], y_iou_tr)
        model_new = HistGradientBoostingRegressor(max_depth=4, max_iter=150, random_state=42).fit(X_tr, y_500_tr)

        for it, gx, giou in va_groups:
            total_gt += 1
            gt = (it["gt_start"], it["gt_end"])
            gx_arr = np.asarray(gx)
            p_old = model_old.predict(gx_arr[:, :-4])
            p_new = model_new.predict(gx_arr)

            c_old = it["cands"][int(np.argmax(p_old))]
            c_new = it["cands"][int(np.argmax(p_new))]

            ious_old.append(interval_iou((c_old["start"], c_old["end"]), gt))
            ious_new.append(interval_iou((c_new["start"], c_new["end"]), gt))
            if max(abs(c_old["start"] - gt[0]), abs(c_old["end"] - gt[1])) <= 0.5:
                hit_500ms_old += 1
            if max(abs(c_new["start"] - gt[0]), abs(c_new["end"] - gt[1])) <= 0.5:
                hit_500ms_new += 1
            if any(max(abs(c["start"] - gt[0]), abs(c["end"] - gt[1])) <= 0.5 for c in it["cands"]):
                oracle_500ms += 1

    return {
        "total_gt_ghep": total_gt,
        "req10_500ms_old": round(hit_500ms_old / max(1, total_gt), 4),
        "req10_500ms_new": round(hit_500ms_new / max(1, total_gt), 4),
        "req10_500ms_oracle_in_cands": round(oracle_500ms / max(1, total_gt), 4),
        "req11_iou_old": round(float(np.mean(ious_old)), 4),
        "req11_iou_new": round(float(np.mean(ious_new)), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Bước 0 PP2: A1R 500ms + SSM & Copy-Move")
    ap.add_argument("--meta-jsonl", required=True)
    ap.add_argument("--npz-dir", required=True)
    args = ap.parse_args()
    meta = [json.loads(l) for l in Path(args.meta_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(run_5fold_a1r(meta, Path(args.npz_dir)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
