#!/usr/bin/env python3
"""
Phương pháp 1 (Bước 0 - Chặng A):
Định tuyến Logit Liên Kênh Trước Giải Mã Bằng Kiểm Định Tô-pô Đảo Ngoại Lai Ba Miền (L, M, R).

Cơ chế:
- Ghép [t1, t2] là đảo âm học ngoại lai có 2 biên: L ~ R != M (tỷ số rho(L, M, R) lớn).
- Xoá t0 là chuyển tiếp 1 điểm trên nền chủ đồng nhất: L ~ R (rho ~ 1).
- Chỉ giảm logit `xoa(t)` trong +-120 ms quanh t1, t2 khi đoạn ghép vượt ngưỡng cao, có đủ bằng chứng 2 biên VÀ rho > gamma_high.
  Do đó trên tệp thuần xoá (cùng một bản ghi), rho ~ 1 nên `xoa` được bảo vệ cấu trúc (không tụt tệp như NMS hậu giải mã ở §5 dòng 3).

Đầu vào `<utt_id>.npz`:
  - `score_ghep`: (T,) điểm ghép liên tục trước giải mã
  - `score_xoa`: (T,) điểm xoá liên tục trước giải mã
  - `env_emb`: (T, D) đặc trưng kênh/phòng (tầng 1-4 XLS-R hoặc MFCC 1-13)
  - `voiced_mask`: (T,) bool
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression


def cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(1.0 - np.dot(a, b) / (na * nb))


def mean_voiced_emb(emb: np.ndarray, voiced: np.ndarray, i0: int, i1: int) -> np.ndarray:
    i0 = max(0, i0)
    i1 = min(len(emb), i1)
    if i1 <= i0:
        return np.zeros(emb.shape[1], dtype=np.float32)
    mask = voiced[i0:i1]
    seg = emb[i0:i1][mask] if np.any(mask) else emb[i0:i1]
    return seg.mean(axis=0)


def extract_ghep_intervals(score_ghep: np.ndarray, thresh: float, min_len_frames: int = 8) -> List[Tuple[int, int, float]]:
    """Tách đoạn ghép đề cử sơ bộ trên ngưỡng `thresh`."""
    active = score_ghep >= thresh
    intervals = []
    i, n = 0, len(active)
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        if j - i >= min_len_frames:
            intervals.append((i, j - 1, float(np.max(score_ghep[i:j]))))
        i = j
    return intervals


def compute_lmr_topology_features(
    score_ghep: np.ndarray,
    score_xoa: np.ndarray,
    env_emb: np.ndarray,
    voiced: np.ndarray,
    i0: int,
    i1: int,
    ctx_frames: int = 40,
) -> np.ndarray:
    """Trích 6 đặc trưng tô-pô (L, M, R) cho một khoảng nghi vấn [i0, i1]."""
    phi_L = mean_voiced_emb(env_emb, voiced, i0 - ctx_frames, i0)
    phi_M = mean_voiced_emb(env_emb, voiced, i0, i1 + 1)
    phi_R = mean_voiced_emb(env_emb, voiced, i1 + 1, i1 + 1 + ctx_frames)

    d_lm = cosine_dist(phi_L, phi_M)
    d_rm = cosine_dist(phi_R, phi_M)
    d_lr = cosine_dist(phi_L, phi_R)

    rho_island = min(d_lm, d_rm) / (d_lr + 0.05)
    edge_left = float(np.max(score_xoa[max(0, i0 - 6) : min(len(score_xoa), i0 + 7)]))
    edge_right = float(np.max(score_xoa[max(0, i1 - 6) : min(len(score_xoa), i1 + 7)]))
    both_edges_min = min(edge_left, edge_right)
    peak_ghep = float(np.max(score_ghep[i0 : i1 + 1]))
    dur_s = (i1 - i0 + 1) * 0.02
    return np.array([rho_island, d_lm, d_rm, d_lr, both_edges_min, peak_ghep - 0.5 * dur_s], dtype=np.float32)


def run_5fold_router(
    meta: List[Dict],
    npz_dir: Path,
    gamma_high: float = 1.35,
    suppress_alpha: float = 3.5,
    reroute_beta: float = 1.2,
    halo_frames: int = 6,
) -> Dict[str, float]:
    data = {m["utt_id"]: np.load(npz_dir / f"{m['utt_id']}.npz") for m in meta}
    folds = sorted({m["fold"] for m in meta})

    tp_x, fp_x, fn_x = 0, 0, 0
    pure_xoa_tp_before, pure_xoa_tp_after = 0, 0
    fp01_x, n01 = 0, 0

    for f in folds:
        tr = [m for m in meta if m["fold"] != f]
        va = [m for m in meta if m["fold"] == f]
        tr_01 = [m for m in tr if m["label"] == "01"]

        tau_g_high = float(np.quantile([np.max(data[m["utt_id"]]["score_ghep"]) for m in tr_01], 0.995))
        tau_x_base = float(np.quantile([np.max(data[m["utt_id"]]["score_xoa"]) for m in tr_01], 0.995))

        # Học bộ phân loại đảo ngoại lai P(is_foreign_island | L, M, R) trên các đoạn ghép/xoá của fold train
        X_tr, y_tr = [], []
        for m in tr:
            if m["label"] != "03":
                continue
            d = data[m["utt_id"]]
            sg, sx = d["score_ghep"], d["score_xoa"]
            emb, v = d["env_emb"], d["voiced_mask"].astype(bool)
            for g in m.get("gt_ghep", []):
                i0, i1 = int(g["start"] / 0.02), int(g["end"] / 0.02)
                X_tr.append(compute_lmr_topology_features(sg, sx, emb, v, i0, i1))
                y_tr.append(1)
            for g in m.get("gt_xoa", []):
                mid = int(0.5 * (g["start"] + g["end"]) / 0.02)
                X_tr.append(compute_lmr_topology_features(sg, sx, emb, v, max(0, mid - 5), min(len(sg) - 1, mid + 5)))
                y_tr.append(0)

        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(np.asarray(X_tr), np.asarray(y_tr))

        def route_scores(m: Dict) -> Tuple[np.ndarray, np.ndarray]:
            d = data[m["utt_id"]]
            sg = d["score_ghep"].astype(np.float32).copy()
            sx = d["score_xoa"].astype(np.float32).copy()
            emb, v = d["env_emb"], d["voiced_mask"].astype(bool)

            for i0, i1, peak_g in extract_ghep_intervals(sg, tau_g_high * 0.85):
                feat = compute_lmr_topology_features(sg, sx, emb, v, i0, i1)
                p_island = float(clf.predict_proba(feat[None, :])[0, 1])
                rho = feat[0]
                if peak_g >= tau_g_high and p_island > 0.7 and rho > gamma_high:
                    # Chỉ dập xoá giả ở hai mép khi xác nhận là đảo ngoại lai thực sự
                    for edge in (i0, i1):
                        lo, hi = max(0, edge - halo_frames), min(len(sx), edge + halo_frames + 1)
                        sx[lo:hi] -= suppress_alpha * p_island
                elif p_island < 0.3 and rho < 1.15 and (i1 - i0) <= 25:
                    # Chuyển hướng ca sai loại (xoá nhô thành ghép ngắn) sang xoá
                    mid = (i0 + i1) // 2
                    lo, hi = max(0, mid - 3), min(len(sx), mid + 4)
                    sx[lo:hi] += reroute_beta * (1.0 - p_island)
            return sg, sx

        # Calibrate lại ngưỡng P0 trên fold train sau định tuyến
        tr_max_x_after = [float(np.max(route_scores(m)[1])) for m in tr_01]
        tau_x_after = float(np.quantile(tr_max_x_after, 0.995))

        for m in va:
            _, sx_new = route_scores(m)
            sx_old = data[m["utt_id"]]["score_xoa"]
            if m["label"] == "01":
                n01 += 1
                if np.max(sx_new) >= tau_x_after:
                    fp01_x += 1
            gt_x = m.get("gt_xoa", [])
            gt_g = m.get("gt_ghep", [])

            # Đếm đỉnh đơn giản để định giá Bước 0
            def count_matches(sc: np.ndarray, thr: float) -> Tuple[int, int]:
                order = np.argsort(-sc)
                sup = np.zeros(len(sc), dtype=bool)
                preds = []
                for idx in order:
                    if sc[idx] < thr:
                        break
                    if not sup[idx]:
                        preds.append(idx * 0.02)
                        sup[max(0, idx - 15) : min(len(sc), idx + 16)] = True
                used = set()
                tp = 0
                for g in gt_x:
                    mid = 0.5 * (g["start"] + g["end"])
                    hit = next((i for i, p in enumerate(preds) if i not in used and abs(p - mid) <= 0.5), None)
                    if hit is not None:
                        used.add(hit)
                        tp += 1
                return tp, len(preds) - tp

            tp_new, fp_new = count_matches(sx_new, tau_x_after)
            tp_old, _ = count_matches(sx_old, tau_x_base)
            tp_x += tp_new
            fp_x += fp_new
            fn_x += len(gt_x) - tp_new

            if gt_x and not gt_g:
                pure_xoa_tp_before += tp_old
                pure_xoa_tp_after += tp_new

    f1_new = (2 * tp_x) / max(1, 2 * tp_x + fp_x + fn_x)
    return {
        "f1_xoa_7b_after": round(f1_new, 4),
        "tp_xoa": tp_x,
        "fp_xoa": fp_x,
        "fn_xoa": fn_x,
        "pure_xoa_tp_before": pure_xoa_tp_before,
        "pure_xoa_tp_after": pure_xoa_tp_after,
        "fp01_xoa": fp01_x,
        "n01": n01,
    }


def main():
    ap = argparse.ArgumentParser(description="Bước 0 PP1: Định tuyến Logit Liên Kênh (L, M, R)")
    ap.add_argument("--meta-jsonl", required=True)
    ap.add_argument("--npz-dir", required=True)
    ap.add_argument("--gamma-high", type=float, default=1.35)
    args = ap.parse_args()

    meta = [json.loads(l) for l in Path(args.meta_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(run_5fold_router(meta, Path(args.npz_dir), gamma_high=args.gamma_high), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
