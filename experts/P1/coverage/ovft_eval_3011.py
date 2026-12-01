# -*- coding: utf-8 -*-
"""Hàng 20, bước 6 (NHAT_KY 2.70): bảng DEV (fold 2) của seg-3.0 gốc và seg-3.0 tinh chỉnh, đo bằng ONNX qua onnxruntime
(đúng đường k1x.overlap_share). KHÔNG chạy trên p1_noichong_v3 / p1_noichong_v2 / p1_k1bosung_v1.
  .venv/Scripts/python.exe experts/P1/coverage/ovft_eval_3011.py [đường_dẫn_onnx_ứng_viên]
Ghi .tmp_v6/results/OVFT_DEV_3011.md và OVFT_DEV_3011.jsonl.
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ovft_data_3011 as DATA  # noqa: E402  (wilson, TR)
import ovft_3011 as O  # noqa: E402  (phien, overlap_share_onnx)

ROOT = O.ROOT
RES = os.path.join(ROOT, ".tmp_v6", "results")
GOC = os.path.join(ROOT, ".tmp_research", "models", "sherpa-onnx-pyannote-segmentation-3-0", "model.onnx")
THR = 0.10


def w(k: int, n: int) -> str:
    lo, hi = DATA.wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f} % ({100 * lo:.0f}–{100 * hi:.0f})"


def do_dev(man: list, onnx: str) -> list:
    f = O.overlap_share_onnx(O.phien(onnx))
    out = []
    for m in man:
        x, _ = sf.read(os.path.join(DATA.OUT_TR, m["file"]), dtype="float32")
        r = f(x)["noi_chong"]
        out.append({"id": m["id"], "ca": m["ca"], "lang": m["lang"], "label_pct": m["noi_chong_pct_do"], "est_pct": round(100 * r, 2),
                    "dung": (r > THR) == (m["mong_doi"] == "canh_bao"), "mong_doi": m["mong_doi"]})
    return out


def tong(rs: list) -> dict:
    return {"k": sum(r["dung"] for r in rs), "n": len(rs), "mae": float(np.mean([abs(r["est_pct"] - r["label_pct"]) for r in rs])),
            "chan_oan": sum((not r["dung"]) and r["mong_doi"] == "accept" for r in rs), "thieu": sum((not r["dung"]) and r["mong_doi"] == "canh_bao" for r in rs)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    moi = sys.argv[1] if len(sys.argv) > 1 else O.OVFT_ONNX
    man = json.load(open(os.path.join(DATA.OUT_TR, "manifest_dev.json"), encoding="utf-8"))
    R = {"goc": do_dev(man, GOC), "ft": do_dev(man, moi)}
    with open(os.path.join(RES, "OVFT_DEV_3011.jsonl"), "w", encoding="utf-8") as fh:
        for k, rs in R.items():
            fh.writelines(json.dumps({"mo_hinh": k, **r}, ensure_ascii=False) + "\n" for r in rs)
    cas = sorted({m["ca"] for m in man}, key=lambda c: int(c.split(".")[1][:-3]))
    L = ["# OVFT dev (fold 2): seg-3.0 gốc và seg-3.0 tinh chỉnh (hàng 20, NHAT_KY 2.70)", "",
         f"Dev = `data/p1_train/noichong_ft_v1/manifest_dev.json`: {len(man)} hỗn hợp, cặp cùng giới, kênh fold 2 (crc32(base) % 5 = 2), "
         f"vi {sum(m['lang'] == 'vi' for m in man)} · en {sum(m['lang'] == 'en' for m in man)}. Quyết định: cảnh báo khi tỉ lệ chồng > {100 * THR:g} %; "
         "đúng = khớp `mong_doi` (nhãn đo ≤ 10 % → accept, > 10 % → cảnh báo). Đo qua onnxruntime CPU, đúng `k1x.overlap_share`. "
         "Dev đã dùng để dừng sớm nên số của mô hình tinh chỉnh là lạc quan; **chưa mở test**.", "",
         f"Mô hình tinh chỉnh: `{os.path.relpath(moi, ROOT)}`", "",
         "| ca | gốc: đúng | tinh chỉnh: đúng | gốc: MAE (điểm %) | tinh chỉnh: MAE |", "|---|---|---|---|---|"]
    for c in cas:
        a, b = ([r for r in R[k] if r["ca"] == c] for k in ("goc", "ft"))
        ta, tb = tong(a), tong(b)
        L.append(f"| {c} | {w(ta['k'], ta['n'])} | {w(tb['k'], tb['n'])} | {ta['mae']:.2f} | {tb['mae']:.2f} |")
    ta, tb = tong(R["goc"]), tong(R["ft"])
    L.append(f"| **tất cả** | {w(ta['k'], ta['n'])} | {w(tb['k'], tb['n'])} | {ta['mae']:.2f} | {tb['mae']:.2f} |")
    L += ["", "| ngôn ngữ | gốc | tinh chỉnh |", "|---|---|---|"]
    for lg in ("vi", "en"):
        a, b = ([r for r in R[k] if r["lang"] == lg] for k in ("goc", "ft"))
        L.append(f"| {lg} | {w(tong(a)['k'], len(a))} | {w(tong(b)['k'], len(b))} |")
    L += ["", f"Sai: gốc chặn oan (nhãn ≤ 10 %, đo > 10 %) {ta['chan_oan']}, thiếu cảnh báo {ta['thieu']} · tinh chỉnh chặn oan {tb['chan_oan']}, thiếu {tb['thieu']}.",
          "Mức tụt so với gốc (đúng → sai): " + (", ".join(sorted(a["id"] for a, b in zip(R["goc"], R["ft"]) if a["dung"] and not b["dung"])) or "0"),
          "Mức sửa được (sai → đúng): " + (", ".join(sorted(a["id"] for a, b in zip(R["goc"], R["ft"]) if not a["dung"] and b["dung"])) or "0")]
    cong = collections.Counter()
    for k in ("goc", "ft"):
        for c in cas:
            rs = [r for r in R[k] if r["ca"] == c]
            cong[k] += tong(rs)["k"] / len(rs) >= 0.9
    L += ["", f"Cổng T từng ca ≥ 90 % (gộp vi + en, dev): gốc {cong['goc']}/{len(cas)} ca · tinh chỉnh {cong['ft']}/{len(cas)} ca."]
    out = "\n".join(L) + "\n"
    open(os.path.join(RES, "OVFT_DEV_3011.md"), "w", encoding="utf-8").write(out)
    print(out)


if __name__ == "__main__":
    main()
