# -*- coding: utf-8 -*-
"""P4 - bo noi cho do_dieu_kien: score_file(wav_path, fold) -> (T, 2) bang adapter LoRA cua arm_lora KHONG hoc fold do (OOF).
Giu san 5 bo (net, head) theo fold trong bo nho (nap lan dau), GPU qua P4_LORA_GPU (mac dinh 2), tag qua P4_LORA_TAG (mac dinh r16goc).
  python -m experts.P4.lora_score selftest
  dung: python -m experts.P4.do_dieu_kien --tag lora_dk --bo p4_dieukien --oof experts/P4/oof/lora_r16goc.pkl --score-mod experts.P4.lora_score --rescore all"""
from __future__ import annotations

import os
import sys

import numpy as np

TAG = os.environ.get("P4_LORA_TAG", "r16goc")
_M = {}


def _model(fold: int):
    if fold not in _M:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("P4_LORA_GPU", "2"))
        from experts.P4 import arm_lora as L
        net, head = L.build(int(os.environ.get("P4_LORA_LAYERS", "8")))   # phai khop so tang luc hoc (r16s: 12)
        step, tgt = L.load(L.ck_dir(TAG, fold), net, head)
        assert step, f"chua co adapter fold {fold} ({L.ck_dir(TAG, fold)})"
        if step < tgt:
            print(f"CANH BAO: fold {fold} moi hoc {step}/{tgt} buoc", file=sys.stderr, flush=True)
        _M[fold] = (net.cuda().eval(), head.cuda().eval())
    return _M[fold]


def score_file(wav_path: str, fold: int) -> np.ndarray:
    """(T, 2) xac suat (ghep, xoa) moi khung 20 ms, bang mo hinh fold `fold` (= mo hinh chua thay nguoi noi cua tep)."""
    from experts.P4 import arm_lora as L
    net, head = _model(int(fold))
    return L.score_file(net, head, wav_path).astype(np.float32)


def selftest() -> None:
    import inspect
    assert "fold" in inspect.signature(score_file).parameters
    assert os.environ.get("P4_LORA_TAG", "r16goc") == TAG
    print("lora_score selftest dat")


if __name__ == "__main__":
    selftest()
