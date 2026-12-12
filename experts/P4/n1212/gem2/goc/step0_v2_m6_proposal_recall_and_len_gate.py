#!/usr/bin/env python3
"""
Vòng 2 — Phương pháp 6 (Bước 0):
(Phần A) Kiểm toán & mở rộng đề cử Tầng 1 cứu nhóm ~92 mối xoá vi chưa có đề cử trong +-0.5 s (§3.1).
(Phần B) Cổng xác nhận mềm cho riêng các dòng `LEN` biên yếu trên `en`/`vi` để cắt tệp thật `01` của `LEN`
         (giảm 3 tệp thật ở `en` về ~1 mà KHÔNG nén `z_tang1`, tránh hoàn toàn lỗi PP3 vòng 1!).

Đầu vào Phần A (`--missed-no-prop-csv` + `--z1-dir`):
  - `--missed-no-prop-csv`: bảng các mối xoá bị sót không có đề cử Tầng 1: `file, t_gt, existing_k_peaks`
  - `--z1-dir`: thư mục chứa `<file>.npy` (T,) đường điểm `z_tang1(t)` khung 20 ms

Đầu vào Phần B (`--len-events-csv`):
  - Bảng các dòng `LEN` được thêm sau giải mã trên OOF (`lang="en"` hoặc `"vi"`):
    `file, fold, nen, lang, t, len_zg_margin, local_w2v_score, is_tp_xoa, la_tep_that, is_len_only_fp01`

Cổng Bước 0 (in trực tiếp):
  - Phần A: Nới rộng top-K thêm <= 4 đỉnh/tệp phủ thêm `>= 25` trong ~92 mối xoá thiếu đề cử.
  - Phần B: Lọc biên yếu `LEN` trên `en` giảm `>= 1.5` tệp thật `01` / nền trong khi `len_tp_loss_rate <= 0.05` (7b en tụt <= 0.004).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)


def find_local_maxima(arr: np.ndarray, min_dist: int = 15, floor_clip: float = -13.0) -> List[int]:
    """Tìm toàn bộ cực đại cục bộ nằm trên sàn clip (bỏ qua sàn -13.82!) xếp theo giá trị giảm dần."""
    if len(arr) < 3:
        return []
    is_pk = np.zeros(len(arr), dtype=bool)
    is_pk[1:-1] = (arr[1:-1] >= arr[:-2]) & (arr[1:-1] >= arr[2:]) & (arr[1:-1] > floor_clip)
    cand = np.where(is_pk)[0]
    order = cand[np.argsort(-arr[cand])]
    kept = []
    sup = np.zeros(len(arr), dtype=bool)
    for idx in order:
        if sup[idx]:
            continue
        kept.append(int(idx))
        sup[max(0, idx - min_dist) : min(len(arr), idx + min_dist + 1)] = True
    return kept


def run_part_a_proposal_audit(df_missed: pd.DataFrame, z1_dir: Path, extra_k_list=(2, 4, 6, 8), tol_s: float = 0.5) -> Dict:
    """Đo chính xác bao nhiêu trong ~92 mối thiếu đề cử thực ra nằm ở hạng K+1..K+extra_k của `z_tang1(t)`."""
    cache: Dict[str, List[int]] = {}
    recovered_by_k = {k: 0 for k in extra_k_list}
    flat_zero_peak = 0
    total = len(df_missed)

    for row in df_missed.itertuples(index=False):
        fn = row.file
        if fn not in cache:
            p = z1_dir / f"{fn}.npy"
            cache[fn] = find_local_maxima(np.load(p).astype(np.float32)) if p.exists() else []
        pks = cache[fn]
        t_gt = float(row.t_gt)
        base_k = int(getattr(row, "existing_k_peaks", 5))

        # Tìm hạng cực đại cục bộ gần t_gt nhất trong +-tol_s
        hit_rank = None
        for rank, idx in enumerate(pks):
            if abs(idx * 0.02 - t_gt) <= tol_s:
                hit_rank = rank + 1  # 1-indexed
                break
        if hit_rank is None:
            flat_zero_peak += 1
        else:
            for ek in extra_k_list:
                if hit_rank <= base_k + ek:
                    recovered_by_k[ek] += 1

    return {
        "total_uncovered_xoa": total,
        "truly_flat_no_local_max": flat_zero_peak,
        "recovered_by_extra_k": {f"+{k}_peaks": recovered_by_k[k] for k in extra_k_list},
        "part_a_gate_pass": (recovered_by_k[4] >= 25),
    }


def run_part_b_len_borderline_gate(df_len: pd.DataFrame, lang: str = "en") -> Dict:
    """
    Chỉ lọc các dòng LEN biên yếu (`len_zg_margin` ở nửa dưới của các dòng LEN trên fold train)
    nếu không có sự xác nhận tối thiểu từ `local_w2v_score` (phân vị p80 của đề cử tệp 01).
    Giữ nguyên 100% các dòng LEN mạnh!
    """
    sub = df_len[df_len["lang"] == lang].copy().reset_index(drop=True)
    per_seed = {}
    for nen in sorted(sub["nen"].unique()):
        dn = sub[sub["nen"] == nen].copy()
        kept_mask = np.ones(len(dn), dtype=bool)
        for f in sorted(dn["fold"].unique()):
            tr = dn[dn["fold"] != f]
            va_idx = np.where((dn["fold"] == f).to_numpy())[0]
            # Ngưỡng biên yếu của LEN = phân vị 40% của len_zg_margin trên các dòng LEN fold train
            thr_weak_zg = float(np.quantile(tr["len_zg_margin"].to_numpy(), 0.40))
            # Ngưỡng xác nhận mềm w2v = phân vị 75% trên các dòng LEN ở tệp thật (hoặc -1.0 fallback)
            tr_01_w2v = tr[tr["la_tep_that"] == 1]["local_w2v_score"].to_numpy()
            thr_w2v = float(np.quantile(tr_01_w2v, 0.75)) if len(tr_01_w2v) >= 4 else float(np.quantile(tr["local_w2v_score"].to_numpy(), 0.30))

            for loc in va_idx:
                row = dn.iloc[loc]
                if row["len_zg_margin"] < thr_weak_zg and row["local_w2v_score"] < thr_w2v:
                    kept_mask[loc] = False

        tp_before = int((dn["is_tp_xoa"] == 1).sum())
        tp_after = int(((dn["is_tp_xoa"] == 1).to_numpy() & kept_mask).sum())
        fp01_before = int(dn[dn["is_len_only_fp01"] == 1]["file"].nunique()) if "is_len_only_fp01" in dn.columns else int(dn[dn["la_tep_that"] == 1]["file"].nunique())
        dn_kept = dn[kept_mask]
        fp01_after = int(dn_kept[dn_kept["is_len_only_fp01"] == 1]["file"].nunique()) if "is_len_only_fp01" in dn.columns else int(dn_kept[dn_kept["la_tep_that"] == 1]["file"].nunique())
        per_seed[str(nen)] = {
            "len_tp_before": tp_before,
            "len_tp_after": tp_after,
            "len_tp_loss_rate": round((tp_before - tp_after) / max(1, tp_before), 4),
            "len_only_fp01_before": fp01_before,
            "len_only_fp01_after": fp01_after,
            "fp01_saved": fp01_before - fp01_after,
        }

    mean_saved = round(float(np.mean([v["fp01_saved"] for v in per_seed.values()])), 2)
    mean_loss = round(float(np.mean([v["len_tp_loss_rate"] for v in per_seed.values()])), 4)
    return {
        "lang": lang,
        "mean_3seeds_fp01_saved": mean_saved,
        "mean_3seeds_len_tp_loss_rate": mean_loss,
        "part_b_gate_pass": (mean_saved >= 1.5 and mean_loss <= 0.05),
        "per_seed": per_seed,
    }


def main():
    ap = argparse.ArgumentParser(description="Vòng 2 PP6 (Bước 0): Mở rộng đề cử Tầng 1 & Cổng mềm biên yếu LEN")
    ap.add_argument("--missed-no-prop-csv", default=None)
    ap.add_argument("--z1-dir", default=None)
    ap.add_argument("--len-events-csv", default=None)
    ap.add_argument("--len-lang", default="en")
    args = ap.parse_args()

    res = {}
    if args.missed_no_prop_csv and args.z1_dir:
        res["part_a_proposal_expansion"] = run_part_a_proposal_audit(load_table(args.missed_no_prop_csv), Path(args.z1_dir))
    if args.len_events_csv:
        res["part_b_len_borderline_gate"] = run_part_b_len_borderline_gate(load_table(args.len_events_csv), lang=args.len_lang)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
