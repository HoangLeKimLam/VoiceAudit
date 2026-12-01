# -*- coding: utf-8 -*-
"""Hàng 20 (NHAT_KY 2.53 hướng b; 2.61): Sortformer 4spk-v2 (nvidia/diar_streaming_sortformer_4spk-v2, CC BY 4.0) chạy trong WSL
(~/venv_nemo, NeMo 3.0.0, GPU, TF32 tắt), cấu hình mặc định. Tỉ lệ chồng ĐÚNG như uv_3011.overlap_sf:
khung có ≥ 2 người (xác suất > 0,5) / khung có ≥ 1 người. Ghi theo tệp để K1 bên Windows đọc lại (ứng viên OVsfc, chay_ovsf_3011.py).
  ~/venv_nemo/bin/python /mnt/d/VoiceAudit/experts/P1/coverage/sortformer_3011.py <bộ> [<bộ> ...]
  → /mnt/d/VoiceAudit/.tmp_v6/results/q3011_sf20_<bộ>.jsonl (bỏ qua tệp đã đo)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
V6 = os.path.join(ROOT, "data_labels", "v6")
RES = os.path.join(ROOT, ".tmp_v6", "results")


def _model():
    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m = SortformerEncLabelModel.from_pretrained("nvidia/diar_streaming_sortformer_4spk-v2")
    return m.to("cuda").eval()


def ty_le(m, path: str) -> dict:
    out = m.diarize(audio=[path], batch_size=1, include_tensor_outputs=True)
    pr = out[1][0] if isinstance(out, tuple) else out[0]
    pr = np.asarray(pr.detach().cpu() if hasattr(pr, "detach") else pr, np.float32).squeeze()
    if pr.ndim != 2 or pr.shape[-1] != 4:
        raise ValueError(f"Sortformer: đầu ra không phải (T, 4): {pr.shape}")
    act = (pr > 0.5).sum(1)
    return {"noi_chong": float((act >= 2).sum() / max(1, (act >= 1).sum())), "khung_noi": int((act >= 1).sum()), "khung": int(len(act))}


def main(bos: list) -> None:
    m = _model()
    for bo in bos:
        c = json.load(open(os.path.join(V6, bo, "cases.json"), encoding="utf-8"))
        c = c if isinstance(c, list) else c["files"]
        out = os.path.join(RES, f"q3011_sf20_{bo}.jsonl")
        xong = {json.loads(x)["file"] for x in open(out, encoding="utf-8")} if os.path.exists(out) else set()
        with open(out, "a", encoding="utf-8") as fo:
            for i, r in enumerate(c):
                if r["file"] in xong:
                    continue
                fo.write(json.dumps({"file": r["file"], **ty_le(m, os.path.join(V6, bo, r["file"]))}, ensure_ascii=False) + "\n")
                fo.flush()
                if i % 25 == 0:
                    print(bo, i, len(c), r["file"], flush=True)
        print("xong", bo, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
