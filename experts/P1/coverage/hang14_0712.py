# -*- coding: utf-8 -*-
"""Hàng 14 «Nền ≤ 10 % năng lượng», bước dev (kế hoạch lanes/P1/KE_HOACH_HANG14_0712.md, Huấn duyệt 07/12; NHAT_KY_P1 2.147).

Dữ liệu dev: p1_dieukien_v4 ca nen_* + goc, fold(base) 0–2 (train fold 0–1, chọn fold 2); nhãn p = do_lai.nen_A_pct (goc: p = 0).
Tệp thật dev: p1_tunhien_v1 fold 0–2, mong_doi accept (657). Lưu ý: v4 lấy lời từ chính các ghi âm này → chặn oan tệp thật hơi lạc quan.

LUẬT CHỐT TRƯỚC (viết trước khi có số):
  * Ca biên 9 ≤ p ≤ 11 bỏ khỏi train lẫn chấm. Dương: p > 11. Âm: p < 9 (gồm goc).
  * Đặc trưng: trung bình theo cửa sổ của vaudit.efat.dac_trung (960 chiều, đúng hàm sản phẩm); chuẩn hoá theo train.
  * C1 = LogisticRegression(C ∈ {0,01; 0,1; 1}, nhãn p > 11), ngưỡng xác suất t ∈ {0,05 … 0,95 bước 0,05}.
    C2 = Ridge(alpha ∈ {1; 10; 100}) trên logit(clip(p/100; 0,005; 0,995)), ngưỡng % dự đoán t ∈ {5 … 20 bước 1}.
  * Khả thi: chặn oan âm fold 2 ≤ 2 % VÀ chặn oan tệp thật dev ≤ 2 % ở MỖI ngôn ngữ (cách đếm NHÓM = cổng; cách P1 chỉ báo).
    Chọn: bắt dương fold 2 cao nhất; hoà → tổng chặn oan thấp hơn → C1 trước C2 → siêu tham số nhỏ hơn → t lớn hơn.
    Mô hình giữ bản train fold 0–1 (không train lại). Không khả thi → dừng, báo, không nới.
  * HTDemucs (phép đo độc lập, chỉ nghiên cứu): ngưỡng xác nhận t_h ∈ {5; 7,5; 10; 12,5; 15; 20} % chọn trên v4 fold 0–2 (không biên)
    theo độ khớp cân bằng cao nhất với p > 10; dùng làm phép đo độc lập chỉ khi độ khớp mỗi phía ≥ 90 %.
Lệnh: ds (ghi danh sách wav cho HTDemucs) · dt (đặc trưng, .venv CPU) · hieu_chuan · chon.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [ROOT, os.path.join(HERE, "..", "build_cond")]
from cham_dieu_kien import fold  # noqa: E402

V6 = os.path.join(ROOT, "data_labels", "v6")
OUT = os.path.join(ROOT, ".tmp_v6", "results", "hang14_0712")
V4, TH = os.path.join(V6, "p1_dieukien_v4"), os.path.join(V6, "p1_tunhien_v1")


def _jl(p: str) -> list:
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def du_lieu() -> tuple[list, list]:
    """(v4 dev [{tep, p, fold, lang}], tệp thật dev accept [{tep, lang}])."""
    C = {c["file"]: c for c in json.load(open(os.path.join(V4, "cases.json"), encoding="utf-8"))}
    P = {p["file"].split("p1_dieukien_v4/")[1]: p for p in _jl(os.path.join(V4, "provenance.jsonl"))}
    v4 = []
    for f, c in C.items():
        k = fold(c["base"])
        if k <= 2 and c["ca"].startswith(("nen_", "goc")):
            p = P[f]["do_lai"]["nen_A_pct"] if c["ca"].startswith("nen_") else 0.0
            v4.append({"tep": os.path.join(V4, f), "p": float(p), "fold": k, "lang": "vi" if "_vi_" in f else "en"})
    T = json.load(open(os.path.join(TH, "cases.json"), encoding="utf-8"))
    th = [{"tep": os.path.join(TH, c["file"]), "lang": c["file"][:2]} for c in T if fold(c["base"]) <= 2 and c["mong_doi"] == "accept"]
    assert len(th) == 657 and len(v4) == 574, (len(th), len(v4))
    return v4, th


def ds() -> None:
    os.makedirs(OUT, exist_ok=True)
    v4, th = du_lieu()
    for ten, L in (("v4", v4), ("that", th)):
        open(os.path.join(OUT, f"ds_{ten}.txt"), "w", encoding="utf-8").write("\n".join(r["tep"] for r in L) + "\n")
        print(ten, len(L))


def dt() -> None:
    """Đặc trưng EfficientAT bằng đúng vaudit.efat.dac_trung (CPU, như sản phẩm) → OUT/dt_{v4,that}.npz (tep, F trung bình, số cửa sổ)."""
    from vaudit import efat
    v4, th = du_lieu()
    for ten, L in (("v4", v4), ("that", th)):
        p = os.path.join(OUT, f"dt_{ten}.npz")
        if os.path.exists(p):
            print("đã có", p)
            continue
        F, nw = [], []
        for i, r in enumerate(L):
            y, sr = sf.read(r["tep"], dtype="float32", always_2d=True)
            assert sr == 16000, (r["tep"], sr)
            f = efat.dac_trung(y.mean(1))
            F.append(f.mean(0))
            nw.append(len(f))
            if i % 100 == 0:
                print(ten, i, len(L), flush=True)
        np.savez(p, tep=np.array([r["tep"] for r in L]), F=np.stack(F).astype(np.float32), nw=np.array(nw))


def _wilson(k: int, n: int) -> str:
    if not n:
        return "0/0"
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {100 * p:.1f} % ({100 * (c - h):.1f}–{100 * (c + h):.1f})"


def hieu_chuan() -> None:
    v4, _ = du_lieu()
    H = {r["tep"]: r["nen_A_pct"] for r in _jl(os.path.join(OUT, "htd_v4.jsonl"))}
    R = [(r["p"], H[r["tep"]]) for r in v4 if not 9 <= r["p"] <= 11]
    e = np.array([h - p for p, h in R if p > 0])
    print(f"HTDemucs − nhãn trên tệp nền (pp): trung vị {np.median(e):.2f}, |sai| p90 {np.percentile(abs(e), 90):.2f}")
    print(f"tệp goc: HTDemucs trung vị {np.median([h for p, h in R if p == 0]):.2f} %, p95 {np.percentile([h for p, h in R if p == 0], 95):.2f} %")
    for th in (5, 7.5, 10, 12.5, 15, 20):
        kd = sum(h > th for p, h in R if p > 11), sum(p > 11 for p, _ in R)
        ka = sum(h <= th for p, h in R if p < 9), sum(p < 9 for p, _ in R)
        print(f"  t_h {th:5}: khớp dương {_wilson(*kd)} · khớp âm {_wilson(*ka)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"ds": ds, "dt": dt, "hieu_chuan": hieu_chuan}[sys.argv[1]]()
