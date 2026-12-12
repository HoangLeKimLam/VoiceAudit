#!/usr/bin/env python3
"""
Vòng 2 — Phương pháp 4 (Bước 0):
Đầu Phân Loại Đuôi Cực Trị Trên Embedding `w2v-BERT` Đóng Băng Với Mixup Đuôi `01` & Tăng Trọng Số Cross-Fade.

Khắc phục trực tiếp lỗi của `file-max / pAUC` trên LoRA (§4.9: số hạng top về 0 sau 200 bước):
- Đóng băng hoàn toàn thân + LoRA `w2v-BERT`, chỉ học đầu cổ chai nhỏ (~65K tham số, Dropout 0.4, Weight Decay 1e-2).
- Dùng hàm mất mát Pairwise Top-Tail Margin giữa toàn bộ `03 xoá` (trọng số 2x cho crossfade > 5 ms)
  và TOP-15% đỉnh `file-max` tệp thật 01 (~70-100 tệp/fold train, KHÔNG phải top-3!)
  kết hợp Embedding-Space Mixup + nhiễu Gaussian lên đuôi `01` để tạo miền đuôi liên tục không thể học thuộc lòng.
- Theo dõi trực tiếp `final_train_tail_loss` (phải > 0.05 lúc dừng để xác nhận không học thuộc lòng!).

Đầu vào:
  - `--proposals-csv`: bảng đề cử đỉnh có các cột `proposal_id` (khớp khóa embedding), `file, fold, nen, lang, t,
    score_base, nhan_03, la_tep_that` và tùy chọn `crossfade_ms`, `is_voip` (0/1 nếu kiểm tra thêm nhánh VoIP vi).
  - `--emb-npz`: file `.npz` hoặc thư mục chứa embedding đóng băng kích thước `(N, 3*D)` hoặc 3 mảng
    `h_left (N, D)`, `h_center (N, D)`, `h_right (N, D)` theo đúng thứ tự hàng hoặc khóa `proposal_ids`.

Cổng Bước 0 (in trực tiếp):
  - `final_train_tail_loss > 0.05` (không sụp về 0 sau 200 bước)
  - `delta_caught_xoa >= +18` hoặc `delta_f1_7b_proxy >= +0.015` trên OOF `natvi` ở ngưỡng file-max 0.5%
  - `delta_fp01_files <= +1.0`
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)


def load_embeddings(emb_npz: Path, df: pd.DataFrame) -> np.ndarray:
    """Nạp embedding đóng băng [h_left, h_center, h_right, h_right - h_left] khớp theo `proposal_id`."""
    d = np.load(emb_npz, allow_pickle=True)
    if "h_left" in d and "h_center" in d and "h_right" in d:
        hl, hc, hr = d["h_left"].astype(np.float32), d["h_center"].astype(np.float32), d["h_right"].astype(np.float32)
        mat = np.concatenate([hl, hc, hr, hr - hl], axis=1)
    elif "embeddings" in d:
        mat = d["embeddings"].astype(np.float32)
    else:
        raise ValueError("File --emb-npz cần chứa (h_left, h_center, h_right) hoặc embeddings")

    if "proposal_ids" in d and "proposal_id" in df.columns:
        id_map = {str(pid): idx for idx, pid in enumerate(d["proposal_ids"])}
        row_idx = [id_map[str(pid)] for pid in df["proposal_id"].values]
        return mat[row_idx]
    assert len(mat) == len(df), f"Số hàng embedding ({len(mat)}) không khớp bảng ({len(df)})"
    return mat


class BottleneckTailHead(nn.Module):
    """Đầu cổ chai nhẹ (~65K tham số cho D_in=1024) + kết nối dư với `score_base`."""

    def __init__(self, d_in: int, hidden: int = 64, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Dropout(dropout),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.alpha_base = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor, base_s: torch.Tensor) -> torch.Tensor:
        return self.alpha_base * base_s + self.net(x).squeeze(-1)


def pairwise_top_tail_loss(
    pos_scores: torch.Tensor,
    pos_weights: torch.Tensor,
    hard_neg_scores: torch.Tensor,
    margin: float = 1.0,
    temp: float = 0.5,
) -> torch.Tensor:
    """
    Hàm mất mát Pairwise LogSumExp trơn trên TOP-K đỉnh file-max tệp thật 01:
    L = E_{p in pos} [ w_p * temp * log( mean_{n in hard_neg} exp((margin + s_n - s_p) / temp) ) ].
    Khác với top-3 max cứng, trung bình mũ trên 70-100 hard_neg + Mixup không bao giờ triệt tiêu gradient.
    """
    diff = (margin + hard_neg_scores[None, :] - pos_scores[:, None]) / temp  # (P, N_hard)
    per_pos = temp * (torch.logsumexp(diff, dim=1) - np.log(max(1, hard_neg_scores.numel())))
    return (per_pos * pos_weights).sum() / (pos_weights.sum() + 1e-8)


def eval_p0_05pct(df_sub: pd.DataFrame, score_col: str) -> Dict[str, float]:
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


def train_one_fold(
    X_tr: np.ndarray,
    base_tr: np.ndarray,
    df_tr: pd.DataFrame,
    X_va: np.ndarray,
    base_va: np.ndarray,
    epochs: int = 80,
    lr: float = 1e-3,
    mixup_alpha: float = 0.4,
    device: str = "cpu",
) -> Tuple[np.ndarray, float]:
    torch.manual_seed(42)
    # Chuẩn hoá theo tập train
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr_n = (X_tr - mu) / sd
    X_va_n = (X_va - mu) / sd

    # Xác định tập dương (03 xoá) và tập âm đuôi cứng (top 20% file-max của ~465 tệp 01 fold train)
    pos_loc = np.where(df_tr["nhan_03"].to_numpy() == 1)[0]
    df_tr_reset = df_tr.reset_index(drop=True)
    fm_loc = df_tr_reset[df_tr_reset["la_tep_that"] == 1].groupby("file")["score_base"].idxmax().to_numpy()
    fm_scores = base_tr[fm_loc]
    # Lấy top 20% file-max tệp 01 (~90 tệp thật khó nhất trong fold, không bao giờ chỉ lấy top-3!)
    k_hard = max(40, int(0.20 * len(fm_loc)))
    hard_neg_loc = fm_loc[np.argsort(-fm_scores)[:k_hard]]

    w_pos_np = (
        np.where(df_tr["crossfade_ms"].to_numpy()[pos_loc] > 5.0, 2.0, 1.0)
        if "crossfade_ms" in df_tr.columns
        else np.ones(len(pos_loc), dtype=np.float32)
    )

    x_pos = torch.tensor(X_tr_n[pos_loc], dtype=torch.float32, device=device)
    b_pos = torch.tensor(base_tr[pos_loc], dtype=torch.float32, device=device)
    w_pos = torch.tensor(w_pos_np, dtype=torch.float32, device=device)

    x_neg = torch.tensor(X_tr_n[hard_neg_loc], dtype=torch.float32, device=device)
    b_neg = torch.tensor(base_tr[hard_neg_loc], dtype=torch.float32, device=device)

    model = BottleneckTailHead(X_tr.shape[1], hidden=64, dropout=0.4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    final_loss = 0.0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        # Embedding Mixup + nhiễu Gaussian trên đuôi tệp thật 01 (chống học thuộc lòng!)
        perm = torch.randperm(len(x_neg), device=device)
        lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample((len(x_neg), 1)).to(device)
        x_neg_mix = lam * x_neg + (1.0 - lam) * x_neg[perm] + 0.05 * torch.randn_like(x_neg)
        b_neg_mix = lam.squeeze(-1) * b_neg + (1.0 - lam.squeeze(-1)) * b_neg[perm]

        s_pos = model(x_pos, b_pos)
        s_neg_orig = model(x_neg, b_neg)
        s_neg_mix = model(x_neg_mix, b_neg_mix)
        s_neg_all = torch.cat([s_neg_orig, s_neg_mix], dim=0)

        loss = pairwise_top_tail_loss(s_pos, w_pos, s_neg_all, margin=1.0, temp=0.5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        preds = model(
            torch.tensor(X_va_n, dtype=torch.float32, device=device),
            torch.tensor(base_va, dtype=torch.float32, device=device),
        ).cpu().numpy()
    return preds, final_loss


def run_step0_m4(df: pd.DataFrame, emb_npz: Path, lang: str = "vi") -> Dict:
    sub = df[df["lang"] == lang].copy().reset_index(drop=True)
    X_all = load_embeddings(emb_npz, sub)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sub["score_tail_head"] = np.nan
    final_losses = []
    per_seed = {}

    for nen in sorted(sub["nen"].unique()):
        idx_n = np.where(sub["nen"] == nen)[0]
        df_n = sub.loc[idx_n]
        for f in sorted(df_n["fold"].unique()):
            tr_m = (df_n["fold"] != f).to_numpy()
            va_m = (df_n["fold"] == f).to_numpy()
            tr_g = idx_n[tr_m]
            va_g = idx_n[va_m]
            preds, fl = train_one_fold(
                X_all[tr_g],
                sub.loc[tr_g, "score_base"].to_numpy(dtype=np.float32),
                sub.loc[tr_g],
                X_all[va_g],
                sub.loc[va_g, "score_base"].to_numpy(dtype=np.float32),
                device=device,
            )
            sub.loc[va_g, "score_tail_head"] = preds
            final_losses.append(fl)

        dn = sub.loc[idx_n]
        per_seed[str(nen)] = {
            "base": eval_p0_05pct(dn, "score_base"),
            "tail_head": eval_p0_05pct(dn, "score_tail_head"),
        }

    d_tp = round(float(np.mean([v["tail_head"]["tp_xoa"] - v["base"]["tp_xoa"] for v in per_seed.values()])), 2)
    d_f1 = round(float(np.mean([v["tail_head"]["f1_7b_proxy"] - v["base"]["f1_7b_proxy"] for v in per_seed.values()])), 4)
    d_fp01 = round(float(np.mean([v["tail_head"]["fp01_files"] - v["base"]["fp01_files"] for v in per_seed.values()])), 2)
    mean_loss = round(float(np.mean(final_losses)), 4)

    return {
        "lang": lang,
        "device": device,
        "mean_final_train_tail_loss": mean_loss,
        "mean_3seeds_delta_tp": d_tp,
        "mean_3seeds_delta_f1_7b_proxy": d_f1,
        "mean_3seeds_delta_fp01_files": d_fp01,
        "gate_pass": (mean_loss > 0.05 and (d_tp >= 18.0 or d_f1 >= 0.015) and d_fp01 <= 1.0),
        "per_seed": per_seed,
    }


def main():
    ap = argparse.ArgumentParser(description="Vòng 2 PP4 (Bước 0): Frozen w2v-BERT Bottleneck Tail Head + Mixup")
    ap.add_argument("--proposals-csv", required=True)
    ap.add_argument("--emb-npz", required=True)
    ap.add_argument("--lang", default="vi")
    args = ap.parse_args()
    print(json.dumps(run_step0_m4(load_table(args.proposals_csv), Path(args.emb_npz), lang=args.lang), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
