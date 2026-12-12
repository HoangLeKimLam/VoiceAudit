#!/usr/bin/env python3
"""
Vòng 2 — Phương pháp 2 (Bước 0):
Bộ Xếp Hạng Nhóm A1R Theo Hàm Biên Xấu Nhất Trơn (Group Pairwise Ranker)
+ Ghim biên từ `xoa`/`mulcqg` (tận dụng §3.2) & Độ khớp hộp đầu dày `G6`.

Khắc phục trực tiếp lỗi của PP2 vòng 1:
- Không hồi quy MSE lên hàm bậc thang 0/1 (vốn làm mất IoU -0.020).
- Dùng hàm tiện ích TRƠN u(c) = IoU(c, g) * exp(-max(|ds|, |de|) / 0.5) kết hợp xếp hạng cặp nội nhóm (24 ứng viên).
- Bỏ SSM lệch kênh (vô dụng do 100% ghép OOF là copy-move cùng bản ghi) và thay bằng khớp hộp `G6` + cắt-biên `xoa`.

Đầu vào (`--a1r-cands-csv` hoặc `.parquet`):
  Bảng 24 đề cử mép của A1R, gồm các cột:
    - `group_id` (str/int): mã dòng ghép (mỗi group_id có tối đa ~24 ứng viên)
    - `file` (str), `fold` (int), `nen` (int/str), `lang` (str)
    - `start`, `end` (float): mép của ứng viên (giây)
    - `gt_start`, `gt_end` (float): mép nhãn thật của dòng ghép (giây)
    - `pred_iou_base` (float): điểm dự đoán của A1R nền hiện tại
    - `f_*` (float): toàn bộ các cột đặc trưng hiện có của A1R (tiền tố `f_`)

Đầu vào tùy chọn (`--g6-dir`, `--xoa-dir`, `--mulcqg-dir`):
  Thư mục chứa `<file>.npy` (T,) khung 20 ms cho đầu ghép dày `G6`, cột `xoa`, và `mulcqg`.

Cổng Bước 0 (in trực tiếp):
  - Trung bình 3 nền `lang=vi`:
    * `delta_hit_500ms_lines >= +16` (tương ứng `delta_req10_vi >= +0.0115` trên trần +0.025..0.029)
    * `delta_req11_iou >= -0.004`
    * FP tệp 01 = +0 tuyệt đối (cấu trúc)
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)


def compute_iou_and_maxerr(s: np.ndarray, e: np.ndarray, gs: np.ndarray, ge: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    inter = np.maximum(0.0, np.minimum(e, ge) - np.maximum(s, gs))
    union = np.maximum(1e-6, np.maximum(e, ge) - np.minimum(s, gs))
    iou = inter / union
    max_err = np.maximum(np.abs(s - gs), np.abs(e - ge))
    return iou, max_err


def extract_boundary_signal_features(
    df: pd.DataFrame,
    g6_dir: Optional[Path],
    xoa_dir: Optional[Path],
    mul_dir: Optional[Path],
    hop_s: float = 0.02,
) -> pd.DataFrame:
    """Trích đặc trưng khớp hộp G6 & ghim biên từ `xoa`/`mulcqg` tại CẢ HAI mép [start, end]."""
    n = len(df)
    cols = {
        "g6_box_fit": np.zeros(n, dtype=np.float32),
        "g6_in_mean": np.zeros(n, dtype=np.float32),
        "g6_edge_s_jump": np.zeros(n, dtype=np.float32),
        "g6_edge_e_jump": np.zeros(n, dtype=np.float32),
        "xoa_at_s": np.zeros(n, dtype=np.float32),
        "xoa_at_e": np.zeros(n, dtype=np.float32),
        "xoa_min_both_edges": np.zeros(n, dtype=np.float32),
        "mul_at_s": np.zeros(n, dtype=np.float32),
        "mul_at_e": np.zeros(n, dtype=np.float32),
    }
    cache: Dict[Tuple[str, str], Optional[np.ndarray]] = {}

    def get_arr(tag: str, root: Optional[Path], fname: str) -> Optional[np.ndarray]:
        if root is None:
            return None
        key = (tag, fname)
        if key not in cache:
            fp = root / f"{fname}.npy"
            cache[key] = np.load(fp).astype(np.float32) if fp.exists() else None
        return cache[key]

    for i, (fname, ts, te) in enumerate(zip(df["file"].values, df["start"].values, df["end"].values)):
        i0 = max(0, int(round(float(ts) / hop_s)))
        i1 = max(i0 + 1, int(round(float(te) / hop_s)))

        g6 = get_arr("g6", g6_dir, fname)
        if g6 is not None and len(g6) > 4:
            j0, j1 = min(len(g6) - 1, i0), min(len(g6), i1)
            in_seg = g6[j0:j1]
            in_mean = float(np.mean(in_seg)) if len(in_seg) > 0 else 0.0
            ctx_l = g6[max(0, j0 - 15) : j0]
            ctx_r = g6[j1 : min(len(g6), j1 + 15)]
            out_vals = np.concatenate([ctx_l, ctx_r]) if (len(ctx_l) + len(ctx_r)) > 0 else np.array([0.0])
            out_mean = float(np.mean(out_vals))
            # Độ khớp hộp: độ tương phản trong - ngoài trừ độ phân tán nội miền
            cols["g6_in_mean"][i] = in_mean
            cols["g6_box_fit"][i] = (in_mean - out_mean) - 0.5 * (float(np.std(in_seg)) if len(in_seg) > 1 else 0.0)
            # Bước nhảy dốc G6 ngay tại s và e (+-5 khung = 100 ms)
            s_in = float(np.mean(g6[j0 : min(len(g6), j0 + 5)]))
            s_out = float(np.mean(g6[max(0, j0 - 5) : j0])) if j0 > 0 else out_mean
            e_in = float(np.mean(g6[max(0, j1 - 5) : j1]))
            e_out = float(np.mean(g6[j1 : min(len(g6), j1 + 5)])) if j1 < len(g6) else out_mean
            cols["g6_edge_s_jump"][i] = s_in - s_out
            cols["g6_edge_e_jump"][i] = e_in - e_out

        xoa = get_arr("xoa", xoa_dir, fname)
        if xoa is not None and len(xoa) > 2:
            # Đỉnh cắt trong +-120 ms (6 khung) quanh từng mép
            xs = float(np.max(xoa[max(0, i0 - 6) : min(len(xoa), i0 + 7)]))
            xe = float(np.max(xoa[max(0, i1 - 6) : min(len(xoa), i1 + 7)]))
            cols["xoa_at_s"][i] = xs
            cols["xoa_at_e"][i] = xe
            cols["xoa_min_both_edges"][i] = min(xs, xe)

        mul = get_arr("mul", mul_dir, fname)
        if mul is not None and len(mul) > 2:
            cols["mul_at_s"][i] = float(np.max(mul[max(0, i0 - 6) : min(len(mul), i0 + 7)]))
            cols["mul_at_e"][i] = float(np.max(mul[max(0, i1 - 6) : min(len(mul), i1 + 7)]))

    return pd.DataFrame(cols, index=df.index)


def add_within_group_relative_features(df: pd.DataFrame, feat_cols: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Bổ sung đặc trưng tương đối nội nhóm (x - max_group(x)) để xếp hạng chính xác trong 24 ứng viên."""
    base_mat = df[feat_cols].to_numpy(dtype=np.float32)
    rel_list = []
    rel_names = []
    key_cols = [c for c in feat_cols if any(k in c for k in ("pred_iou", "g6_", "xoa_", "mul_"))]
    for c in key_cols:
        g_max = df.groupby(["nen", "group_id"])[c].transform("max").to_numpy(dtype=np.float32)
        rel_list.append(df[c].to_numpy(dtype=np.float32) - g_max)
        rel_names.append(f"rel_max_{c}")
    if rel_list:
        X = np.column_stack([base_mat] + rel_list)
    else:
        X = base_mat
    return np.nan_to_num(X, nan=0.0, posinf=20.0, neginf=-20.0), feat_cols + rel_names


def build_pairwise_dataset(
    df_tr: pd.DataFrame,
    X_tr: np.ndarray,
    utility: np.ndarray,
    min_margin: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sinh các cặp (c_i, c_j) đối xứng nội nhóm với nhãn y=1 nếu u_i > u_j, trọng số |u_i - u_j|."""
    pairs_X, pairs_y, pairs_w = [], [], []
    # Ánh xạ chỉ số nội bộ theo group_id
    for _, grp in df_tr.groupby("group_id", sort=False):
        loc = grp.index.to_numpy()
        u = utility[loc]
        if len(loc) < 2:
            continue
        best_pos = int(np.argmax(u))
        # So sánh ứng viên tốt nhất & top-3 với phần còn lại (nhanh, tập trung vào đỉnh bảng)
        top_k = np.argsort(-u)[:3]
        for ti in top_k:
            for oj in range(len(loc)):
                diff = float(u[ti] - u[oj])
                if diff < min_margin:
                    continue
                d_vec = X_tr[loc[ti]] - X_tr[loc[oj]]
                pairs_X.append(d_vec)
                pairs_y.append(1)
                pairs_w.append(diff)
                # Cặp đảo dấu đối xứng
                pairs_X.append(-d_vec)
                pairs_y.append(0)
                pairs_w.append(diff)
    return np.asarray(pairs_X, dtype=np.float32), np.asarray(pairs_y, dtype=int), np.asarray(pairs_w, dtype=np.float32)


def score_group_pairwise(clf: HistGradientBoostingClassifier, X_grp: np.ndarray) -> np.ndarray:
    """Tính điểm Copeland / Borda xác suất thắng trung bình của mỗi ứng viên trong nhóm 24 ứng viên."""
    m = len(X_grp)
    if m <= 1:
        return np.zeros(m, dtype=np.float32)
    # Xây ma trận hiệu (m*m, D)
    diffs = (X_grp[:, None, :] - X_grp[None, :, :]).reshape(m * m, -1)
    probs = clf.predict_proba(diffs)[:, 1].reshape(m, m)
    return probs.mean(axis=1)


def run_step0_m2(
    df: pd.DataFrame,
    lang: str = "vi",
    g6_dir: Optional[Path] = None,
    xoa_dir: Optional[Path] = None,
    mul_dir: Optional[Path] = None,
    total_ops_req10: float = 1387.0,
) -> Dict:
    sub = df[df["lang"] == lang].copy().reset_index(drop=True)
    iou, max_err = compute_iou_and_maxerr(
        sub["start"].to_numpy(),
        sub["end"].to_numpy(),
        sub["gt_start"].to_numpy(),
        sub["gt_end"].to_numpy(),
    )
    sub["iou_gt"] = iou
    sub["max_err_gt"] = max_err
    sub["hit_500ms"] = (max_err <= 0.5).astype(int)
    # Hàm mục tiêu TRƠN: thưởng đồng thời IoU cao VÀ biên xấu nhất nhỏ
    sub["smooth_utility"] = iou * np.exp(-max_err / 0.5)

    ext_df = extract_boundary_signal_features(sub, g6_dir, xoa_dir, mul_dir)
    sub = pd.concat([sub, ext_df], axis=1)

    orig_feat_cols = [c for c in sub.columns if c.startswith("f_")]
    all_feat_cols = ["pred_iou_base"] + orig_feat_cols + list(ext_df.columns)
    X_all, _ = add_within_group_relative_features(sub, all_feat_cols)

    per_seed = {}
    for nen in sorted(sub["nen"].unique()):
        sub_n = sub[sub["nen"] == nen].copy().reset_index(drop=True)
        idx_orig = sub[sub["nen"] == nen].index.to_numpy()
        X_n = X_all[idx_orig]
        u_n = sub_n["smooth_utility"].to_numpy()
        pred_new = np.zeros(len(sub_n), dtype=np.float32)

        for f in sorted(sub_n["fold"].unique()):
            tr_df = sub_n[sub_n["fold"] != f]
            va_df = sub_n[sub_n["fold"] == f]
            Xp, yp, wp = build_pairwise_dataset(tr_df, X_n, u_n)
            clf = HistGradientBoostingClassifier(max_depth=4, max_iter=150, l2_regularization=2.0, random_state=42)
            clf.fit(Xp, yp, sample_weight=wp)
            for _, grp in va_df.groupby("group_id", sort=False):
                loc = grp.index.to_numpy()
                pred_new[loc] = score_group_pairwise(clf, X_n[loc])

        sub_n["pred_rank_new"] = pred_new
        base_hit, new_hit, oracle_hit = 0, 0, 0
        base_ious, new_ious = [], []
        for _, grp in sub_n.groupby("group_id", sort=False):
            c_base = grp.loc[grp["pred_iou_base"].idxmax()]
            c_new = grp.loc[grp["pred_rank_new"].idxmax()]
            base_hit += int(c_base["hit_500ms"])
            new_hit += int(c_new["hit_500ms"])
            oracle_hit += int(grp["hit_500ms"].max())
            base_ious.append(float(c_base["iou_gt"]))
            new_ious.append(float(c_new["iou_gt"]))

        per_seed[str(nen)] = {
            "n_groups": int(sub_n["group_id"].nunique()),
            "base_hit_500ms": base_hit,
            "new_hit_500ms": new_hit,
            "oracle_hit_500ms": oracle_hit,
            "delta_hit_500ms": new_hit - base_hit,
            "delta_req10_est": round((new_hit - base_hit) / total_ops_req10, 4),
            "base_iou": round(float(np.mean(base_ious)), 4),
            "new_iou": round(float(np.mean(new_ious)), 4),
            "delta_iou": round(float(np.mean(new_ious) - np.mean(base_ious)), 4),
        }

    mean_d_hit = round(float(np.mean([v["delta_hit_500ms"] for v in per_seed.values()])), 2)
    mean_d_req10 = round(float(np.mean([v["delta_req10_est"] for v in per_seed.values()])), 4)
    mean_d_iou = round(float(np.mean([v["delta_iou"] for v in per_seed.values()])), 4)
    return {
        "lang": lang,
        "mean_3seeds_delta_hit_500ms": mean_d_hit,
        "mean_3seeds_delta_req10": mean_d_req10,
        "mean_3seeds_delta_req11_iou": mean_d_iou,
        "fp01_change": 0,
        "gate_pass": (mean_d_hit >= 16.0 and mean_d_iou >= -0.004),
        "per_seed": per_seed,
    }


def main():
    ap = argparse.ArgumentParser(description="Vòng 2 PP2 (Bước 0): A1R Group Pairwise Ranker + G6 & xoa edge pinpointing")
    ap.add_argument("--a1r-cands-csv", required=True)
    ap.add_argument("--lang", default="vi")
    ap.add_argument("--g6-dir", default=None)
    ap.add_argument("--xoa-dir", default=None)
    ap.add_argument("--mulcqg-dir", default=None)
    args = ap.parse_args()

    out = run_step0_m2(
        load_table(args.a1r_cands_csv),
        lang=args.lang,
        g6_dir=Path(args.g6_dir) if args.g6_dir else None,
        xoa_dir=Path(args.xoa_dir) if args.xoa_dir else None,
        mul_dir=Path(args.mulcqg_dir) if args.mulcqg_dir else None,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
