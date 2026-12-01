# -*- coding: utf-8 -*-
"""Đóng gói mã + dữ liệu P1 để chạy lộ trình NHAT_KY 2.53 trên Kaggle / Colab (Huấn duyệt 30/11: gói A + B + C, cả hai nền tảng).
Chỉ CHÉP (đọc bản gốc, ghi zip mới vào .tmp_cloud/p1_3011/); không sửa / xoá / di chuyển dữ liệu gốc. Đường dẫn trong zip tương đối ROOT,
giải nén vào một thư mục gốc là dựng lại đúng cây thư mục.

  ma : vaudit/, v6/ (mã), experts/P1/ (mã + loai16_ds_3011.json), mô hình MIT / Apache có sẵn (seg 3.0 ONNX, ECAPA)
  A  : T1.x P1 (k1axes/p1_v1) + T1.x nhóm (k1axes/v2) — bỏ ca dài (dodai., dungluong.: ngoài ONLY) — + p1_tunhien_v1 fold dev
  B  : p1_nguoi_v1, p1_noichong_v2, p1_loai_v1, p1_k1bosung_v1 (cases.json + âm thanh; bỏ _kiem / _nguon)
  C  : danh sách train hàng 16 (loai16_ds_3011.json), WAV PCM chở dạng FLAC cùng đường dẫn (nén không mất mát)

  .venv/Scripts/python.exe experts/P1/cloud/dong_goi_3011.py liet_ke          (chỉ đọc: số tệp + dung lượng từng gói)
  .venv/Scripts/python.exe experts/P1/cloud/dong_goi_3011.py ma|A|B|C          (ghi zip; không ghi đè)
"""
from __future__ import annotations

import glob
import io
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experts", "P1", "build_cond")]
V6 = os.path.join(ROOT, "data_labels", "v6")
OUT = os.path.join(ROOT, ".tmp_cloud", "p1_3011")
BO_B = ("p1_nguoi_v1", "p1_noichong_v2", "p1_loai_v1", "p1_k1bosung_v1")
DAI = ("dodai.", "dungluong.")
MO_HINH = ("sherpa-onnx-pyannote-segmentation-3-0", "speechbrain-spkrec-ecapa-voxceleb")


def _rel(p: str) -> str:
    return os.path.relpath(p, ROOT).replace(chr(92), "/")


def _ma() -> list:
    out = []
    for d in ("vaudit", "v6", os.path.join("experts", "P1")):
        for p in glob.glob(os.path.join(ROOT, d, "**", "*"), recursive=True):
            if os.path.isfile(p) and "__pycache__" not in p and p.endswith((".py", ".json", ".ipynb", ".txt", ".yaml")) \
                    and os.path.getsize(p) < 5 * 2 ** 20:
                out.append(p)
    for m in MO_HINH:
        out += [p for p in glob.glob(os.path.join(ROOT, ".tmp_research", "models", m, "**", "*"), recursive=True) if os.path.isfile(p)]
    return out


def _k1axes(bo: str) -> list:
    d = os.path.join(V6, "k1axes", bo)
    cj = json.load(open(os.path.join(d, "cases.json"), encoding="utf-8"))
    out = [os.path.join(d, f) for f in ("cases.json", "goc.json") if os.path.exists(os.path.join(d, f))]
    return out + [os.path.join(d, m["file"]) for m in cj["files"] if not m["ca"].startswith(DAI)]


def _A() -> list:
    from cham_dieu_kien import fold
    d = os.path.join(V6, "p1_tunhien_v1")
    out = _k1axes("p1_v1") + _k1axes("v2") + [os.path.join(d, f) for f in ("cases.json", "manifest.json")]
    return out + [os.path.join(d, c["file"]) for c in json.load(open(os.path.join(d, "cases.json"), encoding="utf-8")) if fold(c["base"]) <= 2]


def _B() -> list:
    out = []
    for b in BO_B:
        d = os.path.join(V6, b)
        out += [os.path.join(d, f) for f in ("cases.json", "manifest.json", "README.md")]
        out += [os.path.join(d, c["file"]) for c in json.load(open(os.path.join(d, "cases.json"), encoding="utf-8"))]
    return out


def _C() -> list:
    ds = json.load(open(os.path.join(ROOT, "experts", "P1", "coverage", "loai16_ds_3011.json"), encoding="utf-8"))
    return [os.path.join(ROOT, r["path"]) for r in ds["tep"]]


MO_HINH2 = ("campplus", "wespeaker-voxceleb-resnet34-LM", "gtcrn", "EfficientAT")   # NHAT_KY 2.58 / 2.62 (MIT, Apache-2.0, CC BY 4.0)


def _ma2() -> list:
    """ma + mô hình tải 30/11 + kết quả train hàng 16 (chở ở .tmp_cloud/loai16/; job chép vào RES/loai16 — RES là symlink trên Colab)."""
    out = _ma()
    for m in MO_HINH2:
        out += [p for p in glob.glob(os.path.join(ROOT, ".tmp_research", "models", m, "**", "*"), recursive=True)
                if os.path.isfile(p) and os.sep + ".git" + os.sep not in p]
    return out + [os.path.join(ROOT, ".tmp_v6", "results", "loai16", f) for f in ("lr.npz", "chon.json")]


def _ten_zip(p: str) -> str:
    r = _rel(p)
    return r.replace(".tmp_v6/results/loai16/", ".tmp_cloud/loai16/")


GOI = {"ma": _ma, "A": _A, "B": _B, "C": _C, "ma2": _ma2}


def liet_ke() -> None:
    for k, f in GOI.items():
        ps = f()
        thieu = [p for p in ps if not os.path.exists(p)]
        print(f"{k}: {len(ps)} tệp · {sum(os.path.getsize(p) for p in ps if os.path.exists(p)) / 1e9:.2f} GB · thiếu {len(thieu)} {thieu[:3]}")


def _flac(p: str) -> bytes | None:
    """WAV PCM 16 / 24 bit → bytes FLAC (cùng mẫu, kiểm lại bằng cách đọc ngược); khác → None (chở nguyên WAV)."""
    import numpy as np
    import soundfile as sf
    info = sf.info(p)
    if info.format != "WAV" or info.subtype not in ("PCM_16", "PCM_24"):
        return None
    x, sr = sf.read(p, dtype="int32", always_2d=True)
    b = io.BytesIO()
    sf.write(b, x, sr, format="FLAC", subtype=info.subtype)
    y, _ = sf.read(io.BytesIO(b.getvalue()), dtype="int32", always_2d=True)
    if not np.array_equal(x, y):
        raise ValueError(f"FLAC không khớp mẫu: {p}")
    return b.getvalue()


def ghi(k: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    z = os.path.join(OUT, f"p1_3011_{k}.zip")
    if os.path.exists(z):
        raise SystemExit(f"Đã có {z}; không ghi đè")
    ps = GOI[k]()
    thieu = [p for p in ps if not os.path.exists(p)]
    if thieu:                                                     # kiểm danh sách TRƯỚC khi ghi (bài học 24/11)
        raise SystemExit(f"{len(thieu)} tệp thiếu, không ghi: {thieu[:5]}")
    tam = z + ".dang_ghi"
    with zipfile.ZipFile(tam, "w", zipfile.ZIP_DEFLATED if k.startswith("ma") else zipfile.ZIP_STORED, allowZip64=True) as zf:
        for i, p in enumerate(sorted(set(ps))):
            fb = _flac(p) if k == "C" else None
            if fb is None:
                zf.write(p, _ten_zip(p))
            else:
                zf.writestr(_rel(p)[:-4] + ".flac", fb)
            if i % 500 == 0:
                print(k, i, len(ps), flush=True)
    os.replace(tam, z)
    print(f"{z}: {os.path.getsize(z) / 1e9:.2f} GB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1]
    liet_ke() if a == "liet_ke" else ghi(a)
