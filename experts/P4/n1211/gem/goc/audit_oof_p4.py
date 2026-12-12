#!/usr/bin/env python3
"""
Audit OOF 5-fold cho lane P4 (trả lời 5 câu hỏi đo đạc trước khi chạy Bước 0).

Đầu vào chuẩn hoá dưới dạng JSONL/Parquet hoặc thư mục kết quả OOF:
- Mỗi dòng trong `--oof-manifest` là một bản ghi tệp OOF gồm:
  {
    "utt_id": str,
    "lang": "vi" | "en",
    "fold": int,
    "label": "01" | "02" | "03",
    "source_tag": str (vd: "rut_lang", "normal", ...),
    "duration_s": float,
    "has_codec_grid": bool,
    "wav_path": str (tùy chọn),
    "gt_events": [{"start": float, "end": float, "type": "ghep"|"xoa", "is_crossfade": bool, "is_copy_move": bool}],
    "pred_events_ghep": [{"start": float, "end": float, "score": float}],
    "pred_events_xoa_pre_len": [{"start": float, "end": float, "score": float}],
    "pred_events_len_added": [{"start": float, "end": float, "score": float}],
    "stage1_windows_xoa": [{"start": float, "end": float}],
    "scores_w2v_xoa": [float] (mảng theo khung 20ms, tùy chọn),
    "a1r_candidates": [{"gt_idx": int, "cands": [{"start": float, "end": float, "pred_iou": float}]}]
  }

Script chạy độc lập, không chạm tập đánh giá ngoài OOF.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def interval_iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def match_events(
    gt: List[Dict[str, Any]],
    preds: List[Dict[str, Any]],
    tol_s: float = 0.5,
) -> Tuple[List[int], List[int], List[int]]:
    """Khớp tham lam 1-1 dựa trên khoảng cách mép <= tol_s hoặc giao nhau."""
    used_p = set()
    tp_gt, fn_gt = [], []
    for gi, g in enumerate(gt):
        best_pi, best_err = -1, 1e9
        for pi, p in enumerate(preds):
            if pi in used_p:
                continue
            err = max(abs(p["start"] - g["start"]), abs(p["end"] - g["end"]))
            overlap = min(p["end"], g["end"]) - max(p["start"], g["start"]) > 0
            if err <= tol_s or overlap:
                if err < best_err:
                    best_err = err
                    best_pi = pi
        if best_pi >= 0:
            used_p.add(best_pi)
            tp_gt.append(gi)
        else:
            fn_gt.append(gi)
    fp_p = [pi for pi in range(len(preds)) if pi not in used_p]
    return tp_gt, fn_gt, fp_p


def compute_vad_silence_flags(wav_path: str, frame_ms: float = 20.0) -> np.ndarray:
    """Tính mặt nạ khoảng lặng đơn giản bằng năng lượng ngắn hạn (fallback nếu chưa có VAD sẵn)."""
    import wave

    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    hop = int(sr * frame_ms / 1000.0)
    n_frames = len(x) // hop
    frames = x[: n_frames * hop].reshape(n_frames, hop)
    rms_db = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
    thresh = np.percentile(rms_db, 85) - 22.0
    return rms_db < thresh


def audit_oof(records: List[Dict[str, Any]], lang: str) -> Dict[str, Any]:
    recs = [r for r in records if r.get("lang") == lang]
    out: Dict[str, Any] = {"lang": lang, "n_files": len(recs)}

    # Q1: Độ phủ đề cử đỉnh Tầng 1 của Cột Xoá
    total_xoa, covered_xoa, missed_xoa, covered_missed_xoa = 0, 0, 0, 0
    w2v_missed_scores = []
    w2v_01_frames = []

    # Q2: Tham số trần vật lý alpha (cắt trong lặng & phụ thuộc lưới)
    tp_xoa_count = 0
    tp_xoa_in_silence_120ms = 0
    tp_xoa_grid_only = 0
    crossfade_count = 0

    # Q3: Giải phẫu FP xoá, 80 ca sai loại, 60 ca lệch mép > 500ms
    fp_xoa_near_ghep_250ms = 0
    fp_xoa_on_02 = 0
    fp_xoa_other = 0
    wrong_type_xoa_to_ghep = 0
    wrong_type_ghep_to_xoa = 0
    wrong_type_copy_move = 0
    edge_over_500ms = 0
    edge_oracle_in_24cands = 0

    # Q4: Phân rã tệp thật 01 bị báo (Req 4)
    n_01 = 0
    fp01_ghep, fp01_xoa_pre, fp01_len_only, fp01_overlap = 0, 0, 0, 0
    fp01_rut_lang, fp01_long_2m = 0, 0

    for r in recs:
        lbl = r["label"]
        gt_xoa = [g for g in r.get("gt_events", []) if g["type"] == "xoa"]
        gt_ghep = [g for g in r.get("gt_events", []) if g["type"] == "ghep"]
        p_ghep = r.get("pred_events_ghep", [])
        p_xoa_pre = r.get("pred_events_xoa_pre_len", [])
        p_len = r.get("pred_events_len_added", [])
        p_xoa_all = p_xoa_pre + p_len
        wins = r.get("stage1_windows_xoa", [])

        # Q4 trên tệp 01
        if lbl == "01":
            n_01 += 1
            hit_g = len(p_ghep) > 0
            hit_xp = len(p_xoa_pre) > 0
            hit_l = len(p_len) > 0 and not hit_xp
            if hit_g:
                fp01_ghep += 1
            if hit_xp:
                fp01_xoa_pre += 1
            if hit_l:
                fp01_len_only += 1
            if hit_g and (hit_xp or hit_l):
                fp01_overlap += 1
            if (hit_xp or hit_l) and "rut" in r.get("source_tag", "").lower():
                fp01_rut_lang += 1
            if (hit_g or hit_xp or hit_l) and r.get("duration_s", 0.0) > 120.0:
                fp01_long_2m += 1
            if "scores_w2v_xoa" in r:
                w2v_01_frames.extend(r["scores_w2v_xoa"])

        # Khớp xoá
        tp_x_idx, fn_x_idx, fp_x_idx = match_events(gt_xoa, p_xoa_all, tol_s=0.5)
        tp_g_idx, fn_g_idx, fp_g_idx = match_events(gt_ghep, p_ghep, tol_s=0.5)

        # Q1: kiểm tra phủ cửa sổ 6s tầng 1
        for gi, g in enumerate(gt_xoa):
            total_xoa += 1
            mid = 0.5 * (g["start"] + g["end"])
            in_win = any(w["start"] <= mid <= w["end"] for w in wins)
            if in_win:
                covered_xoa += 1
            if gi in fn_x_idx:
                missed_xoa += 1
                if in_win:
                    covered_missed_xoa += 1
                    if "scores_w2v_xoa" in r:
                        fi = int(mid / 0.02)
                        sc = r["scores_w2v_xoa"]
                        if 0 <= fi < len(sc):
                            w2v_missed_scores.append(sc[fi])
            if g.get("is_crossfade", False):
                crossfade_count += 1

        # Q2: kiểm tra TP xoá có nằm trong khoảng lặng > 120ms hoặc chỉ lưới codec
        sil_mask = None
        if tp_x_idx and r.get("wav_path") and Path(r["wav_path"]).exists():
            sil_mask = compute_vad_silence_flags(r["wav_path"])
        for gi in tp_x_idx:
            tp_xoa_count += 1
            g = gt_xoa[gi]
            if r.get("has_codec_grid", False) and not any(
                max(abs(p["start"] - g["start"]), abs(p["end"] - g["end"])) <= 0.5
                for p in p_xoa_pre
            ):
                tp_xoa_grid_only += 1
            if sil_mask is not None:
                i0 = max(0, int((g["start"] - 0.06) / 0.02))
                i1 = min(len(sil_mask), int((g["end"] + 0.06) / 0.02) + 1)
                if i1 > i0 and np.all(sil_mask[i0:i1]):
                    tp_xoa_in_silence_120ms += 1

        # Q3a: FP của xoá
        for pi in fp_x_idx:
            p = p_xoa_all[pi]
            if lbl == "02":
                fp_xoa_on_02 += 1
            else:
                near_g = any(
                    abs(p["start"] - g["start"]) <= 0.25
                    or abs(p["end"] - g["end"]) <= 0.25
                    or abs(p["start"] - g["end"]) <= 0.25
                    or abs(p["end"] - g["start"]) <= 0.25
                    for g in gt_ghep
                )
                if near_g:
                    fp_xoa_near_ghep_250ms += 1
                else:
                    fp_xoa_other += 1

        # Q3b: Sai loại (GT xoá bị dự đoán là ghép và ngược lại)
        for gi in fn_x_idx:
            g = gt_xoa[gi]
            if any(abs(p["start"] - g["start"]) <= 0.5 or interval_iou((p["start"], p["end"]), (g["start"], g["end"])) > 0 for p in p_ghep):
                wrong_type_xoa_to_ghep += 1
        for gi in fn_g_idx:
            g = gt_ghep[gi]
            if any(abs(p["start"] - g["start"]) <= 0.5 or abs(p["end"] - g["end"]) <= 0.5 for p in p_xoa_all):
                wrong_type_ghep_to_xoa += 1
                if g.get("is_copy_move", False):
                    wrong_type_copy_move += 1

        # Q3c: Lệch mép > 500ms trên ghép và trần oracle trong 24 ứng viên A1R
        for cand_entry in r.get("a1r_candidates", []):
            gi = cand_entry["gt_idx"]
            if gi >= len(gt_ghep):
                continue
            g = gt_ghep[gi]
            cands = cand_entry.get("cands", [])
            if not cands:
                continue
            chosen = max(cands, key=lambda c: c.get("pred_iou", 0.0))
            err = max(abs(chosen["start"] - g["start"]), abs(chosen["end"] - g["end"]))
            if err > 0.5:
                edge_over_500ms += 1
                if any(max(abs(c["start"] - g["start"]), abs(c["end"] - g["end"])) <= 0.5 for c in cands):
                    edge_oracle_in_24cands += 1

    # Tổng hợp kết quả
    q1_pct_all = covered_xoa / max(1, total_xoa)
    q1_pct_missed = covered_missed_xoa / max(1, missed_xoa)
    q1_median_pct = None
    if w2v_missed_scores and w2v_01_frames:
        arr01 = np.sort(np.asarray(w2v_01_frames))
        med = float(np.median(w2v_missed_scores))
        q1_median_pct = float(np.searchsorted(arr01, med) / len(arr01))

    out["Q1_stage1_coverage"] = {
        "total_xoa": total_xoa,
        "covered_all_pct": round(q1_pct_all * 100, 2),
        "missed_xoa": missed_xoa,
        "covered_missed_pct": round(q1_pct_missed * 100, 2),
        "missed_w2v_median_percentile_vs_01": q1_median_pct,
    }
    out["Q2_app_ceiling_alpha"] = {
        "tp_xoa": tp_xoa_count,
        "tp_xoa_in_silence_120ms_pct": round(100 * tp_xoa_in_silence_120ms / max(1, tp_xoa_count), 2),
        "tp_xoa_grid_only_pct": round(100 * tp_xoa_grid_only / max(1, tp_xoa_count), 2),
        "gt_crossfade_pct": round(100 * crossfade_count / max(1, total_xoa), 2),
    }
    out["Q3_error_breakdown"] = {
        "fp_xoa_near_ghep_250ms": fp_xoa_near_ghep_250ms,
        "fp_xoa_on_02": fp_xoa_on_02,
        "fp_xoa_other": fp_xoa_other,
        "wrong_type_xoa_to_ghep": wrong_type_xoa_to_ghep,
        "wrong_type_ghep_to_xoa": wrong_type_ghep_to_xoa,
        "wrong_type_copy_move": wrong_type_copy_move,
        "edge_over_500ms": edge_over_500ms,
        "edge_oracle_in_24_a1r_cands": edge_oracle_in_24cands,
    }
    out["Q4_req4_fp01_breakdown"] = {
        "n_01": n_01,
        "fp01_ghep": fp01_ghep,
        "fp01_xoa_pre_len": fp01_xoa_pre,
        "fp01_len_only_after_decode": fp01_len_only,
        "fp01_overlap_ghep_xoa": fp01_overlap,
        "fp01_rut_lang_xoa": fp01_rut_lang,
        "fp01_long_over_2min": fp01_long_2m,
    }
    return out


def main():
    ap = argparse.ArgumentParser(description="Kiểm toán OOF 5-fold cho 5 câu hỏi lane P4")
    ap.add_argument("--oof-manifest", required=True, help="Đường dẫn file JSONL chứa dữ liệu OOF")
    ap.add_argument("--out-json", default="audit_oof_report.json", help="File JSON xuất báo cáo")
    args = ap.parse_args()

    records = [json.loads(line) for line in Path(args.oof_manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    report = {lang: audit_oof(records, lang) for lang in ("vi", "en") if any(r.get("lang") == lang for r in records)}
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
