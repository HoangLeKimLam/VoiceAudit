# -*- coding: utf-8 -*-
"""Tải các mô hình do nhóm / P1 tự tạo (không nằm trong git vì .gitignore chặn *.joblib / *.onnx) từ Hugging Face, đặt đúng chỗ, kiểm sha256.
Repo public, không cần token. Danh sách và mô hình bên thứ ba: lanes/P1/MO_HINH.md.

  python experts/P1/tai_mo_hinh_p1.py          tải tệp còn thiếu hoặc lệch sha256
  python experts/P1/tai_mo_hinh_p1.py --kiem   chỉ kiểm tệp trên máy (mã thoát 1 nếu thiếu / lệch)
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = "MihuCoding/voiceaudit-p1-models"
# tệp trong repo HF → (đích trong repo mã, sha256)
TEP = {
    "cond/cond_rt60.joblib": ("vaudit/cond_rt60.joblib", "8c5d699096da9a9d2f6d4b471a86ddd011d0e717acf25c40cfb32b92bbeeefde"),
    "cond/cond_models.joblib": ("vaudit/cond_models.joblib", "e0a04fa67b3733820ef8e2614e42ac189c41fa83eaa49d1279114f768708db6c"),
    "seg30_ovft/model.onnx": (".tmp_research/models/seg30_ovft_3011/model.onnx", "eb16531ca122f1421cfc96ede9938e0d6a8cdb490dd73a02f6f09a360b68903c"),
    "loai16/lr.npz": (".tmp_v6/results/loai16/lr.npz", "dfec0c681c7145b736340e3f6066392f31ea4732160ecb0971a6056d2c4c6e09"),
    "loai16/chon.json": (".tmp_v6/results/loai16/chon.json", "d779f981a25c5237b1c5b4221a141cc5632729b4e4d64c562bc3ce1c2036c08a"),
    # vaudit/efat.py (hàng 16 + 17, NHAT_KY_P1 2.137): EfficientAT mn10_as (MIT) dạng TorchScript + LR. CHƯA tải lên HF (chờ Huấn).
    "efficientat-mn10_as-ts/mn10_as.ts.pt": (".tmp_research/models/efficientat-mn10_as-ts/mn10_as.ts.pt",
                                             "639656684d64e688de098f8dcc45bb9056626a54cbb1e621c521e7501691fbcb"),
    "efficientat-mn10_as-ts/loai16_lr.npz": (".tmp_research/models/efficientat-mn10_as-ts/loai16_lr.npz",
                                             "9306c361792ec02caa0e8bdb469007b8b9faf3c055438c8b97b76d7dece20759"),
    "efficientat-mn10_as-ts/kieunoi17_lr.npz": (".tmp_research/models/efficientat-mn10_as-ts/kieunoi17_lr.npz",
                                                "4a595e3425ceaf29258211502d27b3ee54218c0aa54300c907e4bb49717b484b"),
}


def sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dung(dich: str, sha: str) -> bool:
    p = os.path.join(ROOT, dich)
    return os.path.exists(p) and sha256(p) == sha


def kiem() -> int:
    thieu = [d for d, s in TEP.values() if not dung(d, s)]
    for d in thieu:
        print("thiếu hoặc lệch sha256:", d)
    print("đủ" if not thieu else f"{len(thieu)}/{len(TEP)} tệp chưa đúng")
    return 1 if thieu else 0


def tai() -> int:
    from huggingface_hub import hf_hub_download
    for ten, (dich, sha) in TEP.items():
        if dung(dich, sha):
            print("đã có:", dich)
            continue
        src = hf_hub_download(REPO, ten)
        if sha256(src) != sha:
            raise SystemExit(f"{ten}: sha256 tải về không khớp, không chép")
        os.makedirs(os.path.dirname(os.path.join(ROOT, dich)), exist_ok=True)
        shutil.copyfile(src, os.path.join(ROOT, dich))
        print("đã tải:", dich)
    return kiem()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(kiem() if "--kiem" in sys.argv else tai())
