#!/usr/bin/env python3
"""
Vòng 2 — Phương pháp 3 (Bước 0):
12 Đặc trưng Chồng Chập Cross-Fade Trong Tiếng Nói Hữu Thanh (CFL + HNR V-Notch + Hõm -3 dB + Nhòe Entropy).

Khắc phục trực tiếp lỗi của PP4 & PP6 vòng 1:
- Không giả định mối xoá nằm trong khoảng nghỉ (thực tế 97.4% nằm trong/sát tiếng nói!).
- Không đo gai cứng LPC/pha (bị cross-fade > 5 ms xoá sạch); đo trực tiếp dấu vết CHỒNG CHẬP của cross-fade:
  1. Spectral Cross-Fade Linearity Ratio (CFL): S(t) ~ alpha*S(t-d) + (1-alpha)*S(t+d) trong khi ||S(t+d)-S(t-d)|| lớn.
     (CFL nhỏ cho cross-fade, lớn cho đồng cấu âm tự nhiên, CỰC LỚN cho click/ho/ồn tệp thật 01!)
  2. Pitch-ACF / Harmonicity V-Notch: giao thoa hai chuỗi xung thanh môn lệch pha làm tụt đột ngột r_max(t) giữa 2 biên hữu thanh.
  3. Hõm năng lượng -3 dB đặc trưng của linear cross-fade hai tín hiệu không tương quan.
  4. Tăng đột ngột entropy phổ (hai hệ formant đồng tồn tại trong 15-40 ms).
- LẤY MẪU 100% ĐỐI XỨNG: cả mẫu dương (đề cử xoá 03) lẫn mẫu âm (đề cử tệp thật 01) đều trích ĐÚNG 1 vector
  tại đúng tâm mốc `t` của bảng đề cử (không max-pooling lệch giữa dương và âm!).

Đầu vào (`--proposals-csv` hoặc `.parquet`):
  Bảng đề cử đỉnh gồm:
    - `file`, `wav_path`, `fold`, `nen`, `lang`, `t`
    - `z_tang1`, `logit_w2v_s0`, `logit_w2v_s1`, `logit_w2v_s2`, `mulcqg`
    - `nhan_03` (0/1), `la_tep_that` (0/1)
    - `crossfade_ms` (float, tùy chọn: độ dài cross-fade của nhãn 03 để báo riêng nhóm > 5 ms)

Cổng Bước 0 (in trực tiếp):
  - `sym_auc_cf_vs_top5pct_01 >= 0.70` (AUC đối xứng tách xoá cross-fade > 5 ms khỏi top-5% đề cử 01 khó nhất)
  - `delta_f1_7b_proxy >= +0.012` khi ghép vào `w2v` ở ngưỡng file-max 0.5%, với `delta_fp01_files <= +1.0`.
"""

import argparse
import json
import wave
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)


def read_wav_segment_16k(wav_path: str, t_center: float, half_win_s: float = 0.16) -> np.ndarray:
    """Chỉ đọc đúng đoạn +-160 ms quanh mốc `t_center` (cực nhanh, < 0.2 ms/đỉnh)."""
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        n_total = wf.getnframes()
        c_samp = int(round(t_center * sr))
        half_n = int(round(half_win_s * sr))
        s0 = max(0, c_samp - half_n)
        s1 = min(n_total, c_samp + half_n)
        wf.setpos(s0)
        raw = wf.readframes(max(0, s1 - s0))
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    # Đệm đúng độ dài 2*half_n để tâm luôn cố định tại giữa đoạn (đối xứng tuyệt đối!)
    target = int(round(2 * half_win_s * 16000))
    out = np.zeros(target, dtype=np.float32)
    pad_l = max(0, half_n - c_samp)
    n_copy = min(len(x), target - pad_l)
    if n_copy > 0:
        out[pad_l : pad_l + n_copy] = x[:n_copy]
    return out


def frame_spectrum_and_hnr(seg: np.ndarray, center_idx: int, win: int = 320, sr: int = 16000):
    """Tính phổ biên độ dải thoại [150-3800 Hz], năng lượng log, entropy phổ, và đỉnh tự tương quan pitch r_max."""
    s0 = max(0, center_idx - win // 2)
    s1 = min(len(seg), s0 + win)
    w = seg[s0:s1]
    if len(w) < win:
        w = np.pad(w, (0, win - len(w)))
    hw = w * np.hanning(win).astype(np.float32)

    # Phổ dải thoại 150-3800 Hz (FFT 512 -> df = 31.25 Hz -> bin 5..122)
    mag = np.abs(np.fft.rfft(hw, n=512))[5:123].astype(np.float64)
    power = mag ** 2
    log_e = float(np.log10(np.mean(w ** 2) + 1e-10))

    # Entropy phổ chuẩn hoá [0, 1]
    p_dist = power / (np.sum(power) + 1e-12)
    spec_ent = float(-np.sum(p_dist * np.log(p_dist + 1e-12)) / np.log(len(p_dist)))

    # Đỉnh tự tương quan pitch r_max (65-400 Hz -> lag 40..246)
    ac = np.correlate(hw, hw, mode="full")[win - 1 :]
    ac0 = float(ac[0]) + 1e-9
    r_max = float(np.max(ac[40 : min(len(ac), 247)]) / ac0) if len(ac) > 45 else 0.0
    return mag / (np.linalg.norm(mag) + 1e-8), log_e, spec_ent, r_max


def extract_12_crossfade_features_at_t(wav_path: str, t_center: float) -> np.ndarray:
    """
    Trích ĐÚNG 1 vector 12 chiều tại mốc `t_center` (đối xứng 100% giữa mẫu dương và mẫu âm).
    Đo trên 3 thang thời gian cross-fade delta in {20 ms, 35 ms, 55 ms}.
    """
    seg = read_wav_segment_16k(wav_path, t_center, half_win_s=0.16)
    mid = len(seg) // 2
    s_mid, e_mid, h_mid, r_mid = frame_spectrum_and_hnr(seg, mid)

    feats: List[float] = []
    for delta_ms in (20, 35, 55):
        d_samp = int(round(delta_ms * 16.0))
        s_l, e_l, h_l, r_l = frame_spectrum_and_hnr(seg, mid - d_samp)
        s_r, e_r, h_r, r_r = frame_spectrum_and_hnr(seg, mid + d_samp)

        # 1. Spectral Cross-Fade Linearity Ratio (CFL) & khoảng cách 2 đầu ||S_r - S_l||
        diff_lr = s_r - s_l
        denom = float(np.linalg.norm(diff_lr))
        if denom > 1e-6:
            # Chiếu S_mid lên đoạn thẳng [S_l, S_r] với alpha in [0.2, 0.8]
            alpha = float(np.clip(np.dot(s_mid - s_r, s_l - s_r) / (denom * denom), 0.2, 0.8))
            blend = alpha * s_l + (1.0 - alpha) * s_r
            cfl = float(np.linalg.norm(s_mid - blend) / (denom + 0.05))
        else:
            cfl = 1.0

        # 2. HNR / Pitch-ACF V-notch (dương khi tâm bị giao thoa tụt mạnh so với 2 bên đều hữu thanh)
        hnr_v_notch = min(r_l, r_r) - r_mid
        # 3. Hõm năng lượng (âm ~ -0.3 log10 cho -3dB cross-fade; dương mạnh cho click/ho 01!)
        e_notch = e_mid - 0.5 * (e_l + e_r)
        # 4. Nhòe entropy phổ tại tâm (dương khi 2 bộ formant chồng lên nhau)
        ent_jump = h_mid - 0.5 * (h_l + h_r)

        if delta_ms == 35:
            feats.extend([cfl, denom, hnr_v_notch, e_notch, ent_jump, min(r_l, r_r)])
        else:
            feats.extend([cfl, hnr_v_notch, e_notch])
    return np.asarray(feats, dtype=np.float32)  # 3 + 6 + 3 = 12 chiều


def eval_filemax_05pct(df_sub: pd.DataFrame, score_col: str) -> Dict[str, float]:
    tp, fp, fp01, n01 = 0, 0, 0, 0
    total_pos = int(df_sub["nhan_03"].sum())
    for f in sorted(df_sub["fold"].unique()):
        tr = df_sub[df_sub["fold"] != f]
        va = df_sub[df_sub["fold"] == f]
        tau = float(np.quantile(tr[tr["la_tep_that"] == 1].groupby("file")[score_col].max().to_numpy(), 0.995))
        vp = va[va[score_col] >= tau]
        tp += int((vp["nhan_03"] == 1).sum())
        fp += int((vp["nhan_03"] == 0).sum())
        n01 += int(va[va["la_tep_that"] == 1]["file"].nunique())
        fp01 += int(vp[vp["la_tep_that"] == 1]["file"].nunique())
    fn = total_pos - tp
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    return {"tp_xoa": tp, "fp_xoa": fp, "f1_7b_proxy": round(f1, 4), "fp01_files": fp01, "n01_files": n01}


def run_step0_m3(df: pd.DataFrame, lang: str = "vi") -> Dict:
    sub = df[df["lang"] == lang].copy().reset_index(drop=True)
    if "score_base" not in sub.columns:
        sub["score_base"] = (
            sub["z_tang1"]
            + (sub["logit_w2v_s0"] + sub["logit_w2v_s1"] + sub["logit_w2v_s2"]) / 3.0
            + sub["mulcqg"]
        )

    # Trích 12 đặc trưng ĐỐI XỨNG 1-1 cho từng hàng đề cử (dùng cache theo (wav_path, t) để chia sẻ giữa 3 nền)
    feat_cache: Dict[tuple, np.ndarray] = {}
    X_cf = np.zeros((len(sub), 12), dtype=np.float32)
    for i, (wp, tv) in enumerate(zip(sub["wav_path"].values, sub["t"].values)):
        key = (wp, round(float(tv), 4))
        if key not in feat_cache:
            feat_cache[key] = extract_12_crossfade_features_at_t(wp, float(tv))
        X_cf[i] = feat_cache[key]
    X_cf = np.nan_to_num(X_cf, nan=0.0, posinf=5.0, neginf=-5.0)

    # 1) Đánh giá AUC đối xứng 5-fold tách (xoá cross-fade > 5 ms) vs (top-5% đề cử 01 khó nhất)
    # Lấy đúng 1 bản ghi nền đầu tiên để tránh trùng lặp tệp khi tính AUC độc lập của tín hiệu âm thanh
    n0 = sorted(sub["nen"].unique())[0]
    m0 = sub["nen"] == n0
    sub0 = sub[m0].copy().reset_index(drop=True)
    X0 = X_cf[m0.to_numpy()]

    oof_cf_prob = np.zeros(len(sub0), dtype=np.float64)
    top5_mask = np.zeros(len(sub0), dtype=bool)
    for f in sorted(sub0["fold"].unique()):
        tr_m = (sub0["fold"] != f).to_numpy()
        va_m = (sub0["fold"] == f).to_numpy()
        # Định nghĩa top-5% đề cử 01 khó nhất theo fold train
        thr95 = float(np.quantile(sub0.loc[tr_m & (sub0["la_tep_that"] == 1), "score_base"], 0.95))
        tr_hard01 = tr_m & (sub0["la_tep_that"] == 1).to_numpy() & (sub0["score_base"].to_numpy() >= thr95)
        tr_pos = tr_m & (sub0["nhan_03"] == 1).to_numpy()
        va_hard01 = va_m & (sub0["la_tep_that"] == 1).to_numpy() & (sub0["score_base"].to_numpy() >= thr95)
        top5_mask |= va_hard01

        tr_idx = np.where(tr_pos | tr_hard01)[0]
        y_tr = sub0.loc[tr_idx, "nhan_03"].to_numpy(dtype=int)
        sc = StandardScaler()
        clf = LogisticRegression(C=0.3, class_weight="balanced", max_iter=500)
        clf.fit(sc.fit_transform(X0[tr_idx]), y_tr)
        oof_cf_prob[va_m] = clf.predict_proba(sc.transform(X0[va_m]))[:, 1]

    # AUC đối xứng trên toàn bộ 03 xoá vs top-5% 01, và riêng crossfade > 5 ms vs top-5% 01
    eval_all = (sub0["nhan_03"] == 1).to_numpy() | top5_mask
    auc_all_vs_top5 = float(roc_auc_score(sub0.loc[eval_all, "nhan_03"], oof_cf_prob[eval_all]))
    if "crossfade_ms" in sub0.columns:
        eval_cf = ((sub0["nhan_03"] == 1) & (sub0["crossfade_ms"] > 5.0)).to_numpy() | top5_mask
        auc_cf_vs_top5 = float(roc_auc_score(sub0.loc[eval_cf, "nhan_03"], oof_cf_prob[eval_cf]))
    else:
        auc_cf_vs_top5 = auc_all_vs_top5

    # 2) Ghép 12 đặc trưng Cross-Fade vào `score_base` trên đủ 3 nền (đo đúng ngưỡng P0 file-max 0.5%)
    sub["score_fused"] = np.nan
    per_seed = {}
    for nen in sorted(sub["nen"].unique()):
        idx_n = np.where(sub["nen"] == nen)[0]
        df_n = sub.loc[idx_n]
        X_full = np.column_stack([sub.loc[idx_n, "score_base"].to_numpy(), X_cf[idx_n]])
        for f in sorted(df_n["fold"].unique()):
            tr_m = (df_n["fold"] != f).to_numpy()
            va_m = (df_n["fold"] == f).to_numpy()
            df_tr = df_n.iloc[np.where(tr_m)[0]]
            # Học trên đỉnh file-max 01 + top 10% 01 vs toàn bộ 03 xoá (ưu tiên crossfade > 5ms 2x)
            df_tr01 = df_tr[df_tr["la_tep_that"] == 1]
            fm_ids = df_tr01.groupby("file")["score_base"].idxmax().to_numpy()
            thr90 = float(np.quantile(df_tr01["score_base"], 0.90))
            neg_ids = np.unique(np.concatenate([fm_ids, df_tr01[df_tr01["score_base"] >= thr90].index.to_numpy()]))
            pos_ids = df_tr[df_tr["nhan_03"] == 1].index.to_numpy()

            loc_map = {g_idx: l_i for l_i, g_idx in enumerate(idx_n)}
            tr_locs = [loc_map[i] for i in np.concatenate([pos_ids, neg_ids])]
            y_tr = np.concatenate([np.ones(len(pos_ids), dtype=int), np.zeros(len(neg_ids), dtype=int)])
            w_pos = (
                np.where(sub.loc[pos_ids, "crossfade_ms"].to_numpy() > 5.0, 2.0, 1.0)
                if "crossfade_ms" in sub.columns
                else np.ones(len(pos_ids))
            )
            w_neg = np.full(len(neg_ids), float(np.sum(w_pos)) / max(1, len(neg_ids)))
            sc = StandardScaler()
            clf = LogisticRegression(C=0.2, max_iter=500)
            clf.fit(sc.fit_transform(X_full[tr_locs]), y_tr, sample_weight=np.concatenate([w_pos, w_neg]))
            sub.loc[idx_n[va_m], "score_fused"] = clf.decision_function(sc.transform(X_full[va_m]))

        dn = sub.loc[idx_n]
        per_seed[str(nen)] = {
            "base": eval_filemax_05pct(dn, "score_base"),
            "fused_cf": eval_filemax_05pct(dn, "score_fused"),
        }

    d_f1 = round(float(np.mean([v["fused_cf"]["f1_7b_proxy"] - v["base"]["f1_7b_proxy"] for v in per_seed.values()])), 4)
    d_fp01 = round(float(np.mean([v["fused_cf"]["fp01_files"] - v["base"]["fp01_files"] for v in per_seed.values()])), 2)
    return {
        "lang": lang,
        "sym_auc_all_xoa_vs_top5pct_01": round(auc_all_vs_top5, 4),
        "sym_auc_cf_gt5ms_vs_top5pct_01": round(auc_cf_vs_top5, 4),
        "mean_3seeds_delta_f1_7b_proxy": d_f1,
        "mean_3seeds_delta_fp01_files": d_fp01,
        "gate_pass": (auc_cf_vs_top5 >= 0.70 and d_f1 >= 0.012 and d_fp01 <= 1.0),
        "per_seed": per_seed,
    }


def main():
    ap = argparse.ArgumentParser(description="Vòng 2 PP3 (Bước 0): Đặc trưng chồng chập Cross-Fade đối xứng")
    ap.add_argument("--proposals-csv", required=True)
    ap.add_argument("--lang", default="vi")
    args = ap.parse_args()
    print(json.dumps(run_step0_m3(load_table(args.proposals_csv), lang=args.lang), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
