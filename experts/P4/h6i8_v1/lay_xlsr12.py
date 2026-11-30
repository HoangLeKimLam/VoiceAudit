# -*- coding: utf-8 -*-
"""Dựng weights/xlsr12/model.pt (12 tầng đầu XLS-R, fp32) từ mô hình nền HF — tệp này KHÔNG nằm trong zip trọng số, P0 tự tải nền.
Nền: Gustking/wav2vec2-large-xlsr-deepfake-audio-classification @ f7050b586236dc910d1157f430def2d0647b02b4 (Apache-2.0).
Kiểm 30/11/2026: 230 / 230 tensor trùng tên, max |Δ| = 0 so với bản score.py đã dùng. sha256 của TỆP khác bản gốc (torch.save ghi tên tệp
vào archive) nên kiểm bằng MA_TENSOR = sha256(tên + byte của mọi tensor, theo thứ tự tên) — script tự kiểm và dừng nếu lệch.
  HF_HOME=<thu muc cache HF> python experts/P4/h6i8_v1/lay_xlsr12.py"""
import hashlib
import os

import torch
from transformers import Wav2Vec2Model

REPO, REV = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", "f7050b586236dc910d1157f430def2d0647b02b4"
MA_TENSOR = "77dc15ac68e098059f8938c4373ae0531160968aba35b32fffa45d5e5eddf735"
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "xlsr12")


def ma(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].contiguous().numpy().tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    sd = Wav2Vec2Model.from_pretrained(REPO, revision=REV, num_hidden_layers=12, dtype=torch.float32).state_dict()
    assert ma(sd) == MA_TENSOR, "tensor lech ban da dung: sai revision / transformers?"
    os.makedirs(D, exist_ok=True); p = os.path.join(D, "model.pt")
    torch.save(sd, p + ".tmp"); os.replace(p + ".tmp", p); print(len(sd), "tensor, ma khop ->", p)
