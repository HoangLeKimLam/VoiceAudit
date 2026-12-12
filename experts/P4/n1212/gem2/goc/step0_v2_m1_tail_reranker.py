#!/usr/bin/env python3
"""
Vòng 2 — Phương pháp 1 (Bước 0):
Bộ Xếp Hạng Đuôi Cực Trị Trên Đề Cử Đỉnh (File-Max Hard-Negative Reranker + Deep-Ensemble LCB + Hình thái đỉnh).

Đầu vào (`--proposals-csv` hoặc `.parquet`):
  Bảng đề cử đỉnh hiện có của cột xoá, gồm tối thiểu các cột:
    - `file` (str): mã tệp
    - `fold` (int): fold OOF (0..4)
    - `nen` (int/str): seed nền (0, 1, 2)
    - `lang` (str): "vi" | "en"
    - `t` (float): thời điểm đỉnh đề cử (giây)
    - `z_tang1` (float): điểm tầng 1 (XLS-R + Zipformer) tại đỉnh
    - `logit_w2v_s0`, `logit_w2v_s1`, `logit_w2v_s2` (float): logit 3 seed LoRA xoá
    - `mulcqg` (float): điểm lưới codec MULCQG tại đỉnh (0 nếu không có)
    - `nhan_03` (int/bool): 1 nếu đề cử khớp mối xoá thật (<= 0.5 s), 0 nếu không
    - `la_tep_that` (int/bool): 1 nếu tệp nhãn 01 (thật), 0 nếu 02/03
    - `score_base` (float, tùy chọn): điểm tổng nền hiện tại (nếu thiếu tự tính = z_tang1 + mean(s0..s2) + mulcqg)
    - `n_gt_xoa_file` (int, tùy chọn): tổng số mối xoá thật trên tệp (dùng tính F1 proxy)

Đầu vào tùy chọn (`--curve-dir`):
  Thư mục chứa `<file>.npy` là mảng 1D `(T,)` đường điểm khung 20 ms của cột xoá để trích thêm
  độ nhọn đỉnh (sharpness) và bề rộng nửa đỉnh (FWHM). Nếu bỏ trống, chạy hoàn toàn trên bảng đề cử.

Cổng Bước 0 (in trực tiếp):
  - Trung bình 3 nền trên `lang=vi`:
    * `delta_caught_xoa_at_05pct_fpr >= +18` (hoặc `delta_f1_7b_proxy >= +0.015`)
    * `delta_fp_01_files <= +1.0` (và không có fold nào vượt quá +1 tệp thật)
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def extract_curve_morphology(curve_dir: Optional[Path], df: pd.DataFrame, hop_s: float = 0.02) -> pd.DataFrame:
    """Trích 3 đặc trưng hình thái đỉnh đối xứng quanh mốc `t` từ mảng .npy (T,)."""
    if curve_dir is None:
        return pd.DataFrame(
            {"peak_sharpness": 0.0, "peak_fwhm_frames": 0.0, "peak_lr_asym": 0.0},
            index=df.index,
        )
    cache: Dict[str, np.ndarray] = {}
    sharp, fwhm, asym = np.zeros(len(df)), np.zeros(len(df)), np.zeros(len(df))
    for i, (fname, t_val) in enumerate(zip(df["file"].values, df["t"].values)):
        if fname not in cache:
            fp = curve_dir / f"{fname}.npy"
            cache[fname] = np.load(fp).astype(np.float32) if fp.exists() else None
        arr = cache[fname]
        if arr is None or len(arr) < 5:
            continue
        idx = max(2, min(len(arr) - 3, int(round(float(t_val) / hop_s))))
        center = float(arr[idx])
        flanks = 0.5 * (float(arr[idx - 2]) + float(arr[idx + 2]))
        sharp[i] = center - flanks
        asym[i] = abs(float(arr[idx + 2]) - float(arr[idx - 2]))
        # Bề rộng nửa đỉnh so với trung vị địa phương trong +-1 s (50 khung)
        lo, hi = max(0, idx - 50), min(len(arr), idx + 51)
        loc_base = float(np.median(arr[lo:hi]))
        half_lvl = loc_base + 0.5 * max(0.0, center - loc_base)
        l_w = 0
        while idx - l_w > lo and arr[idx - l_w] >= half_lvl:
            l_w += 1
        r_w = 0
        while idx + r_w < hi - 1 and arr[idx + r_w] >= half_lvl:
            r_w += 1
        fwhm[i] = float(l_w + r_w)
    return pd.DataFrame(
        {"peak_sharpness": sharp, "peak_fwhm_frames": fwhm, "peak_lr_asym": asym},
        index=df.index,
    )


def build_tail_features(df: pd.DataFrame, curve_dir: Optional[Path] = None) -> Tuple[np.ndarray, List[str]]:
    """
    Xây dựng 14 đặc trưng thuần đề cử (tuyệt đối KHÔNG trừ sàn Q90 nội tệp).
    Nhấn mạnh độ bất đồng nhất 3 đầu phi tuyến w2v (LCB) & mật độ chùm đỉnh nhiễu.
    """
    s0 = df["logit_w2v_s0"].to_numpy(dtype=np.float64)
    s1 = df["logit_w2v_s1"].to_numpy(dtype=np.float64)
    s2 = df["logit_w2v_s2"].to_numpy(dtype=np.float64)
    s_mat = np.column_stack([s0, s1, s2])

    w2v_mean = np.mean(s_mat, axis=1)
    w2v_min = np.min(s_mat, axis=1)
    w2v_med = np.median(s_mat, axis=1)
    w2v_std = np.std(s_mat, axis=1)
    w2v_spread = np.max(s_mat, axis=1) - w2v_min
    lcb_1 = w2v_mean - 1.0 * w2v_std

    z1 = df["z_tang1"].to_numpy(dtype=np.float64)
    mul = df["mulcqg"].to_numpy(dtype=np.float64)
    z1_w2v_gap = np.abs(z1 - w2v_mean)
    mul_x_w2v = np.maximum(0.0, mul) * np.maximum(0.0, w2v_min)

    # Mật độ chùm đỉnh nhiễu trên cùng tệp (KHÔNG trừ sàn nội tệp; chỉ đếm số đỉnh cao khác nhau >= 0.5 s)
    # Số lượng đề cử có w2v_mean > 0 trong cùng (file, nen)
    tmp = pd.DataFrame({"file": df["file"].values, "nen": df["nen"].values, "w2v_mean": w2v_mean})
    n_high_peaks = (
        tmp.assign(is_hi=(tmp["w2v_mean"] > 0.0).astype(np.float64))
        .groupby(["file", "nen"])["is_hi"]
        .transform("sum")
        .to_numpy(dtype=np.float64)
    )
    log_clutter = np.log1p(np.maximum(0.0, n_high_peaks - 1.0))

    morph = extract_curve_morphology(curve_dir, df)
    feat_dict = {
        "w2v_mean": w2v_mean,
        "w2v_min": w2v_min,
        "w2v_med": w2v_med,
        "w2v_std": w2v_std,
        "w2v_spread": w2v_spread,
        "lcb_1": lcb_1,
        "z_tang1": z1,
        "mulcqg": mul,
        "z1_w2v_gap": z1_w2v_gap,
        "mul_x_w2v": mul_x_w2v,
        "log_clutter": log_clutter,
        "peak_sharpness": morph["peak_sharpness"].to_numpy(dtype=np.float64),
        "peak_fwhm_frames": morph["peak_fwhm_frames"].to_numpy(dtype=np.float64),
        "peak_lr_asym": morph["peak_lr_asym"].to_numpy(dtype=np.float64),
    }
    cols = list(feat_dict.keys())
    X = np.column_stack([feat_dict[c] for c in cols])
    X = np.nan_to_num(X, nan=0.0, posinf=20.0, neginf=-20.0)
    return X, cols


def eval_at_p0_filemax_budget(df_sub: pd.DataFrame, score_col: str, budget_fpr: float = 0.005) -> Dict[str, float]:
    """
    Chấm đúng quy tắc ngưỡng P0 (§2):
    Trên mỗi fold f, ngưỡng tau_f = quantile(1 - budget_fpr) trên file-max của các tệp thật 01 thuộc 4 fold train.
    """
    folds = sorted(df_sub["fold"].unique())
    tp_xoa, fp_xoa, total_pos = 0, 0, int(df_sub["nhan_03"].sum())
    fp01_files, n01_files = 0, 0
    max_fold_fp01 = 0

    for f in folds:
        tr = df_sub[df_sub["fold"] != f]
        va = df_sub[df_sub["fold"] == f]

        tr_01_max = tr[tr["la_tep_that"] == 1].groupby("file")[score_col].max().to_numpy()
        tau = float(np.quantile(tr_01_max, 1.0 - budget_fpr))

        va_pred = va[va[score_col] >= tau]
        tp_xoa += int((va_pred["nhan_03"] == 1).sum())
        fp_xoa += int((va_pred["nhan_03"] == 0).sum())

        va_01_files = va[va["la_tep_that"] == 1]["file"].nunique()
        va_01_fp = va_pred[va_pred["la_tep_that"] == 1]["file"].nunique()
        n01_files += int(va_01_files)
        fp01_files += int(va_01_fp)
        max_fold_fp01 = max(max_fold_fp01, int(va_01_fp))

    fn_xoa = total_pos - tp_xoa
    f1_proxy = (2.0 * tp_xoa) / max(1, 2 * tp_xoa + fp_xoa + fn_xoa)
    return {
        "tp_xoa": tp_xoa,
        "fp_xoa": fp_xoa,
        "fn_xoa": fn_xoa,
        "f1_7b_proxy": round(f1_proxy, 4),
        "fp01_files": fp01_files,
        "n01_files": n01_files,
        "fpr01_pct": round(100.0 * fp01_files / max(1, n01_files), 3),
        "max_fold_fp01": max_fold_fp01,
    }


def run_step0_m1(
    df: pd.DataFrame,
    lang: str = "vi",
    curve_dir: Optional[Path] = None,
    c_reg: float = 0.2,
    top_neg_pct: float = 0.10,
) -> Dict:
    sub = df[df["lang"] == lang].copy().reset_index(drop=True)
    if "score_base" not in sub.columns:
        sub["score_base"] = (
            sub["z_tang1"]
            + (sub["logit_w2v_s0"] + sub["logit_w2v_s1"] + sub["logit_w2v_s2"]) / 3.0
            + sub["mulcqg"]
        )

    X_all, feat_names = build_tail_features(sub, curve_dir)
    sub["score_lcb_zero_shot"] = (
        sub["z_tang1"]
        + (sub["logit_w2v_s0"] + sub["logit_w2v_s1"] + sub["logit_w2v_s2"]) / 3.0
        - 0.75 * np.std(sub[["logit_w2v_s0", "logit_w2v_s1", "logit_w2v_s2"]].to_numpy(), axis=1)
        + sub["mulcqg"]
    )
    sub["score_rerank"] = np.nan

    per_seed = {}
    for nen in sorted(sub["nen"].unique()):
        m_nen = sub["nen"] == nen
        idx_nen = np.where(m_nen)[0]
        df_n = sub.loc[idx_nen]
        folds = sorted(df_n["fold"].unique())

        for f in folds:
            tr_mask = (df_n["fold"] != f).to_numpy()
            va_mask = (df_n["fold"] == f).to_numpy()
            tr_idx = idx_nen[tr_mask]
            va_idx = idx_nen[va_mask]
            df_tr = sub.loc[tr_idx]

            # Tập âm khó: TẤT CẢ đỉnh file-max của ~465 tệp thật 01 trong 4 fold train + top 10% đỉnh 01 khó nhất
            df_tr_01 = df_tr[df_tr["la_tep_that"] == 1]
            idx_filemax_01 = df_tr_01.groupby("file")["score_base"].idxmax().to_numpy()
            thr_top = float(np.quantile(df_tr_01["score_base"].to_numpy(), 1.0 - top_neg_pct))
            idx_top_01 = df_tr_01[df_tr_01["score_base"] >= thr_top].index.to_numpy()
            neg_idx = np.unique(np.concatenate([idx_filemax_01, idx_top_01]))
            pos_idx = df_tr[df_tr["nhan_03"] == 1].index.to_numpy()

            train_ids = np.concatenate([pos_idx, neg_idx])
            y_tr = np.concatenate([np.ones(len(pos_idx), dtype=int), np.zeros(len(neg_idx), dtype=int)])
            # Trọng số cao gấp 2x cho đỉnh file-max của mỗi tệp 01 để ép đuôi file-max xuống
            is_fm = np.isin(neg_idx, idx_filemax_01)
            w_neg = np.where(is_fm, 2.0, 1.0)
            w_pos = np.full(len(pos_idx), float(np.sum(w_neg)) / max(1, len(pos_idx)))
            sw = np.concatenate([w_pos, w_neg])

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_all[train_ids])
            X_va_s = scaler.transform(X_all[va_idx])

            clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=42)
            clf.fit(X_tr_s, y_tr, sample_weight=sw)
            sub.loc[va_idx, "score_rerank"] = clf.decision_function(X_va_s)

        df_n_done = sub.loc[idx_nen]
        res_base = eval_at_p0_filemax_budget(df_n_done, "score_base")
        res_lcb = eval_at_p0_filemax_budget(df_n_done, "score_lcb_zero_shot")
        res_rr = eval_at_p0_filemax_budget(df_n_done, "score_rerank")
        per_seed[str(nen)] = {"base": res_base, "lcb_zero_shot": res_lcb, "tail_rerank": res_rr}

    # Trung bình 3 nền
    def avg_metric(key: str, field: str) -> float:
        return round(float(np.mean([v[key][field] for v in per_seed.values()])), 4)

    summary = {
        "lang": lang,
        "features": feat_names,
        "mean_3seeds_base_tp": avg_metric("base", "tp_xoa"),
        "mean_3seeds_lcb_tp": avg_metric("lcb_zero_shot", "tp_xoa"),
        "mean_3seeds_rerank_tp": avg_metric("tail_rerank", "tp_xoa"),
        "delta_tp_rerank": round(avg_metric("tail_rerank", "tp_xoa") - avg_metric("base", "tp_xoa"), 2),
        "delta_f1_7b_proxy_lcb": round(avg_metric("lcb_zero_shot", "f1_7b_proxy") - avg_metric("base", "f1_7b_proxy"), 4),
        "delta_f1_7b_proxy_rerank": round(avg_metric("tail_rerank", "f1_7b_proxy") - avg_metric("base", "f1_7b_proxy"), 4),
        "delta_fp01_files_rerank": round(avg_metric("tail_rerank", "fp01_files") - avg_metric("base", "fp01_files"), 2),
        "gate_pass": (
            (avg_metric("tail_rerank", "tp_xoa") - avg_metric("base", "tp_xoa") >= 18.0
             or avg_metric("tail_rerank", "f1_7b_proxy") - avg_metric("base", "f1_7b_proxy") >= 0.015)
            and (avg_metric("tail_rerank", "fp01_files") - avg_metric("base", "fp01_files") <= 1.0)
        ),
        "per_seed": per_seed,
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description="Vòng 2 PP1 (Bước 0): Tail Reranker + LCB trên bảng đề cử đỉnh")
    ap.add_argument("--proposals-csv", required=True, help="Bảng đề cử đỉnh (.csv hoặc .parquet)")
    ap.add_argument("--lang", default="vi")
    ap.add_argument("--curve-dir", default=None, help="Thư mục tùy chọn chứa <file>.npy đường điểm xoá 20 ms")
    ap.add_argument("--c-reg", type=float, default=0.2)
    args = ap.parse_args()

    df = load_table(args.proposals_csv)
    cdir = Path(args.curve_dir) if args.curve_dir else None
    out = run_step0_m1(df, lang=args.lang, curve_dir=cdir, c_reg=args.c_reg)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
