# -*- coding: utf-8 -*-
"""Hàng 12, đo theo âm học (NHAT_KY_P1 2.69): ứng viên `M12h_<fc>_<e>_<w>` và mô phỏng chọn trên fold 0–2 của `p1_chon_matTH_v1`.

Ứng viên: tệp không nén → `k1.dropouts` giữ nguyên (số 0 tuyệt đối). Tệp nén → lọc thông cao Butterworth bậc 2 NHÂN QUẢ ở fc rồi
`uv_3011.drop_m12b` (gap r85, mép e dB, cửa sổ w ms). Mặt nạ lời nói `sp` tính từ tín hiệu CHƯA lọc, đúng như `k1.analyse_channel`.
Lưới: fc ∈ {60, 80, 120} × e ∈ {20, 30} × w ∈ {10, 20} = 12 cấu hình, cộng mốc `k1.dropouts`.

Luật chọn (đã chốt trước, 2.69): (1) báo oan ca âm ≤ 2 % số tệp âm dev; (2) nhiều tệp dương đúng nhất theo cách đếm P1;
(3) hoà → e lớn hơn, fc thấp hơn, w lớn hơn; không cấu hình nào qua → KHÔNG ĐẠT.
Cách đếm gốc: |a − t0| ≤ tol và |b − t1| ≤ tol (tol 0,04 nén / 0,02 wav). Cách đếm P1: tol + f + 1e-9, f = khung codec (opus 0,020 / mp3 0,036 / aac 0,064 / wav 0).
CHỈ fold 0–2: mã lọc fold ở `tep_dev`; không bao giờ giải mã tệp fold 3–4.

  D:/venv_k1gpu/Scripts/python.exe D:/VoiceAudit/experts/P1/coverage/m12h_3011.py selftest | chay
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.signal import butter, lfilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [ROOT, HERE]
FFMPEG = "C:/Users/phand/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-9.0.2-full_build/bin"
os.environ["PATH"] = FFMPEG + os.pathsep + os.environ.get("PATH", "")
from k1_axes_p1 import wilson  # noqa: E402
from uv_3011 import drop_m12b  # noqa: E402
from vaudit import k1  # noqa: E402

BO = os.path.join(ROOT, "data_labels", "v6", "p1_chon_matTH_v1")
RES = os.path.join(ROOT, ".tmp_v6", "results")
CACHE = os.path.join(RES, "q3011_chon_m12h_sp")
GRID = list(itertools.product((60, 80, 120), (20, 30), (10, 20)))          # (fc, e, w)
KHUNG = {".opus": 0.020, ".mp3": 0.036, ".m4a": 0.064, ".aac": 0.064, ".wav": 0.0}
LOSSY = {".opus", ".mp3", ".m4a", ".aac"}
FA_MAX = 0.02


def ten(c: tuple | None) -> str:
    return "k1moi" if c is None else f"M12h_{c[0]}_{c[1]}_{c[2]}"


# ----------------------------------------------------------------------------- ứng viên
def hpf(y: np.ndarray, fc: float) -> np.ndarray:
    b, a = butter(2, fc, btype="highpass", fs=k1.SR)
    return lfilter(b, a, np.asarray(y, np.float64))


def chay_cfg(y: np.ndarray, sp: np.ndarray, lossy: bool, c: tuple | None) -> list:
    """Các đoạn mất tín hiệu K1 báo (đúng như analyse_channel: làm tròn 2 số lẻ, tối đa 5 đoạn được ghi vào cảnh báo)."""
    if c is None or not lossy:
        return k1.dropouts(y, sp, lossy)[:5]
    fc, e, w = c
    return drop_m12b(k1, "r85", float(e), float(w), k1.dropouts)(hpf(y, fc), sp, True)[:5]


# ----------------------------------------------------------------------------- đếm
def khop_goc(runs: list, drop: list, tol: float) -> bool:
    t0, t1 = drop
    return any(abs(a - t0) <= tol and abs(b - t1) <= tol for a, b in runs)


def khop_p1(runs: list, drop: list, tol: float, ext: str) -> bool:
    t0, t1 = drop
    s = tol + KHUNG[ext] + 1e-9
    return any(abs(a - t0) <= s and abs(b - t1) <= s for a, b in runs)


def diem(rows: list, kq: dict) -> dict:
    """rows = các dòng cases.json (dev); kq = {file: [runs]} cho MỘT cấu hình → đếm theo ca."""
    ca = {}
    for r in rows:
        runs = kq[r["file"]]
        d = ca.setdefault(r["ca"], {"n": 0, "canh_bao": 0, "goc": 0, "p1": 0, "duong": "drop" in r and r["mong_doi"] == "canh_bao"})
        d["n"] += 1
        d["canh_bao"] += bool(runs)
        if d["duong"]:
            ext = os.path.splitext(r["file"])[1]
            d["goc"] += bool(runs) and khop_goc(runs, r["drop"], r["tol"])
            d["p1"] += bool(runs) and khop_p1(runs, r["drop"], r["tol"], ext)
    return ca


def tong(ca: dict) -> dict:
    d = [v for v in ca.values() if v["duong"]]
    ng = [v for v in ca.values() if not v["duong"]]
    return {"n_duong": sum(v["n"] for v in d), "goc": sum(v["goc"] for v in d), "p1": sum(v["p1"] for v in d),
            "n_am": sum(v["n"] for v in ng), "bao_oan": sum(v["canh_bao"] for v in ng)}


def chon(res: dict) -> str | None:
    """res = {tên: tong(...)} chỉ các cấu hình M12h. Luật 2.69."""
    qua = [t for t, v in res.items() if t != "k1moi" and v["bao_oan"] <= FA_MAX * v["n_am"] + 1e-12]
    if not qua:
        return None
    def khoa(t):
        fc, e, w = map(int, t.split("_")[1:])
        return (-res[t]["p1"], -e, fc, -w)
    return min(qua, key=khoa)


# ----------------------------------------------------------------------------- mô phỏng
def tep_dev() -> list:
    cases = json.load(open(os.path.join(BO, "cases.json"), encoding="utf-8"))
    return [c for c in cases if c["fold"] <= 2]            # fold 3–4 KHÔNG bao giờ được đọc


def giai_ma_k1(path: str) -> np.ndarray:
    """Giải mã + chuẩn hoá đúng thứ tự trong k1.check cho tệp mono (không đủ điều kiện 04 thì bỏ qua; xem NHAT_KY)."""
    x = k1.decode(path, 1)
    bad = ~np.isfinite(x)
    if bad.any():
        x = np.where(bad, 0.0, x).astype(np.float32)
    x = np.clip(x, -1e4, 1e4)
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk > 1.0:
        x = (x * (0.999 / pk)).astype(np.float32)
    dc = x.mean(0)
    if np.any(np.abs(dc) > 1e-3):
        x = (x - dc).astype(np.float32)
    return np.asarray(x[:, 0], np.float32)


def mat_na_loi(y: np.ndarray) -> np.ndarray:
    """sp như k1.analyse_channel: VAD năng lượng VÀ mặt nạ ASR (CTC)."""
    db = k1.frame_db(y)
    sp_e, _ = k1.speech_mask(db)
    sp_a = k1.asr_speech_mask(y)
    k = min(len(sp_e), len(sp_a))
    sp = np.zeros(len(db), bool)
    sp[:k] = sp_e[:k] & sp_a[:k]
    return sp


def chay() -> None:
    import torch
    torch.set_num_threads(2)
    os.makedirs(CACHE, exist_ok=True)
    rows = tep_dev()
    assert rows and all(r["fold"] <= 2 for r in rows)
    cfgs = [None] + GRID
    kq = {ten(c): {} for c in cfgs}
    t_bd = time.time()
    for i, r in enumerate(rows):
        path = os.path.join(BO, r["file"])
        ext = os.path.splitext(path)[1]
        y = giai_ma_k1(path)
        cf = os.path.join(CACHE, os.path.basename(r["file"]) + ".npy")
        if os.path.exists(cf):
            sp = np.load(cf)
        else:
            sp = mat_na_loi(y)
            np.save(cf, sp)
        for c in cfgs:
            kq[ten(c)][r["file"]] = chay_cfg(y, sp, ext in LOSSY, c)
        if i % 20 == 0:
            print(f"{i}/{len(rows)} {time.time() - t_bd:.0f}s", flush=True)
    ca = {t: diem(rows, k) for t, k in kq.items()}
    res = {t: tong(v) for t, v in ca.items()}
    chon_t = chon(res)
    # độ nhạy (KHÔNG phải luật chọn): bỏ ca dương có oracle < 30 dB, chỉ để biết kết luận có đổi không
    ok = [r for r in rows if r["mong_doi"] != "canh_bao" or r["oracle"]["dat"]]
    ca2 = {t: diem(ok, k) for t, k in kq.items()}
    res2 = {t: tong(v) for t, v in ca2.items()}
    chon2 = chon(res2)
    out = {"luat": "2.69", "fold": "0-2 (dev)", "so_tep_dev": len(rows), "chon": chon_t or "KHONG DAT", "tong": res, "theo_ca": ca,
           "do_nhay_bo_oracle_truot": {"so_tep": len(ok), "chon": chon2 or "KHONG DAT", "tong": res2, "theo_ca": ca2}, "runs": kq}
    json.dump(out, open(os.path.join(RES, "q3011_chon_m12h.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(RES, "CHON_M12H_3011.md"), "w", encoding="utf-8").write(
        bao_cao(rows, ca, res, chon_t) + bao_cao_nhay(ok, res2, chon2))
    print("chọn:", chon_t or "KHÔNG ĐẠT")


def kw(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{100 * lo:.1f}–{100 * hi:.1f}]"


def bao_cao(rows: list, ca: dict, res: dict, chon_t: str | None) -> str:
    L = ["# Hàng 12 · chọn `M12h_<fc>_<e>_<w>` trên fold 0–2 của `p1_chon_matTH_v1` (NHAT_KY 2.69)", "",
         f"Tệp dev: {len(rows)} (fold 0–2; fold 3–4 KHÔNG đọc, KHÔNG chấm). Wilson 95 % trong ngoặc vuông (%).", "",
         f"**Chọn: {chon_t or 'KHÔNG ĐẠT (không cấu hình nào có báo oan ≤ 2 %)'}**", "",
         "| cấu hình | dương P1 | dương gốc | báo oan ca âm | qua bước 1 |", "|---|---|---|---|---|"]
    for t, v in res.items():
        ok = "–" if t == "k1moi" else ("có" if v["bao_oan"] <= FA_MAX * v["n_am"] + 1e-12 else "không")
        L.append(f"| {t} | {kw(v['p1'], v['n_duong'])} | {kw(v['goc'], v['n_duong'])} | {kw(v['bao_oan'], v['n_am'])} | {ok} |")
    for t, c in ca.items():
        L += ["", f"## {t}", "", "| ca | loại | P1 | gốc | có cảnh báo |", "|---|---|---|---|---|"]
        for k, v in c.items():
            L.append(f"| {k} | {'dương' if v['duong'] else 'âm'} | {kw(v['p1'], v['n']) if v['duong'] else '–'} | "
                     f"{kw(v['goc'], v['n']) if v['duong'] else '–'} | {kw(v['canh_bao'], v['n'])} |")
    return "\n".join(L) + "\n"


def bao_cao_nhay(ok: list, res: dict, chon_t: str | None) -> str:
    L = ["", "## Độ nhạy (không phải luật chọn): bỏ các ca dương có oracle < 30 dB", "",
         f"Tệp còn lại: {len(ok)}. Chọn theo cùng luật: **{chon_t or 'KHÔNG ĐẠT'}**", "",
         "| cấu hình | dương P1 | dương gốc | báo oan ca âm |", "|---|---|---|---|"]
    L += [f"| {t} | {kw(v['p1'], v['n_duong'])} | {kw(v['goc'], v['n_duong'])} | {kw(v['bao_oan'], v['n_am'])} |" for t, v in res.items()]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- selftest
def selftest() -> None:
    rng = np.random.default_rng(0)
    SR = k1.SR
    t = np.arange(6 * SR) / SR
    y = (0.1 * rng.standard_normal(len(t)) * (np.sin(2 * np.pi * 3 * t) > -0.6)).astype(np.float64)
    sp = np.ones(len(y) // int(0.03 * SR), bool)
    a, b = int(2.0 * SR), int(2.3 * SR)
    y[a:b] = 0.02 * np.exp(-(np.arange(b - a) / SR) / 0.053)      # đuôi tắt dần kiểu Opus CELT (≈ DC, dưới 80 Hz)
    assert drop_m12b(k1, "r85", 20.0, 20.0, k1.dropouts)(y, sp, True) == []          # M12b gốc bỏ sót
    for fc in (60, 80, 120):
        r = chay_cfg(y, sp, True, (fc, 20, 20))
        assert len(r) == 1 and abs(r[0][0] - 2.0) <= 0.06 and abs(r[0][1] - 2.3) <= 0.06, (fc, r)
    z = y.copy()
    z[a:b] = 0.0
    assert chay_cfg(z, sp, False, (80, 20, 20)) == k1.dropouts(z, sp, False) == [(2.0, 2.3)]   # nhánh không nén giữ nguyên
    assert khop_goc([(4.04, 4.29)], [4.0, 4.3], 0.04) is False and khop_p1([(4.04, 4.29)], [4.0, 4.3], 0.04, ".opus") is True
    assert khop_p1([(4.16, 4.29)], [4.0, 4.3], 0.04, ".opus") is False
    res = {"M12h_60_20_10": {"p1": 10, "bao_oan": 0, "n_am": 100}, "M12h_80_30_10": {"p1": 10, "bao_oan": 2, "n_am": 100},
           "M12h_80_30_20": {"p1": 10, "bao_oan": 2, "n_am": 100}, "M12h_60_30_20": {"p1": 12, "bao_oan": 3, "n_am": 100},
           "k1moi": {"p1": 99, "bao_oan": 0, "n_am": 100}}
    assert chon(res) == "M12h_80_30_20"                      # 60_30_20 bị loại (3 % > 2 %); hoà p1 → e lớn, fc thấp, w lớn
    assert chon({"M12h_60_20_10": {"p1": 1, "bao_oan": 5, "n_am": 100}}) is None
    assert all(r["fold"] <= 2 for r in [{"fold": 1}]) and len(GRID) == 12
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"selftest": selftest, "chay": chay}[sys.argv[1]]()
