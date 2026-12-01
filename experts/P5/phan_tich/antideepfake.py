# -*- coding: utf-8 -*-
"""Nap AntiDeepfake (nii-yamagishilab/*-anti-deepfake, CC BY-NC-SA 4.0: nghien cuu noi bo) vao transformers.Wav2Vec2Model,
khong can fairseq. Trong so goc: khoa fairseq 'm_ssl.model.*' + dau 'proj_fc' (trung binh khung dau ra cuoi -> 2 lop
<gia, that>). Chuan hoa song: layer_norm ca tep (= do_normalize cua HF).
  m, fc = load("nii-yamagishilab/mms-300m-anti-deepfake", device)  ->  hs = m(x, output_hidden_states=True).hidden_states
  diem gia (zero-shot) = softmax(fc(hs[-1].mean(1)))[:, 0]"""
from __future__ import annotations

import re

import torch


def _map(k: str) -> str | None:
    k = k.replace("m_ssl.model.", "")
    r = [(r"^feature_extractor\.conv_layers\.(\d+)\.0\.", r"feature_extractor.conv_layers.\1.conv."),
         (r"^feature_extractor\.conv_layers\.(\d+)\.2\.1\.", r"feature_extractor.conv_layers.\1.layer_norm."),
         (r"^layer_norm\.", "feature_projection.layer_norm."),
         (r"^post_extract_proj\.", "feature_projection.projection."),
         (r"^encoder\.pos_conv\.0\.bias", "encoder.pos_conv_embed.conv.bias"),
         (r"^encoder\.pos_conv\.0\.weight_g", "encoder.pos_conv_embed.conv.weight_g"),
         (r"^encoder\.pos_conv\.0\.weight_v", "encoder.pos_conv_embed.conv.weight_v"),
         (r"^encoder\.layers\.(\d+)\.self_attn\.(q|k|v|out)_proj\.", r"encoder.layers.\1.attention.\2_proj."),
         (r"^encoder\.layers\.(\d+)\.self_attn_layer_norm\.", r"encoder.layers.\1.layer_norm."),
         (r"^encoder\.layers\.(\d+)\.fc1\.", r"encoder.layers.\1.feed_forward.intermediate_dense."),
         (r"^encoder\.layers\.(\d+)\.fc2\.", r"encoder.layers.\1.feed_forward.output_dense."),
         (r"^encoder\.layers\.(\d+)\.final_layer_norm\.", r"encoder.layers.\1.final_layer_norm."),
         (r"^encoder\.layer_norm\.", "encoder.layer_norm."),
         (r"^mask_emb$", "masked_spec_embed")]
    for a, b in r:
        if re.search(a, k):
            return re.sub(a, b, k)
    return None                                              # quantizer / project_q / final_proj: chi dung khi tien huan luyen


def load(name: str, device: str = "cpu"):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    cfg = Wav2Vec2Config.from_pretrained(name)
    cfg.layerdrop = 0.0; cfg.mask_time_prob = 0.0; cfg.hidden_dropout = 0.0; cfg.attention_dropout = 0.0
    cfg.feat_proj_dropout = 0.0; cfg.activation_dropout = 0.0
    m = Wav2Vec2Model(cfg)
    sd = load_file(hf_hub_download(name, "model.safetensors"))
    new = {}
    for k, v in sd.items():
        if k.startswith("m_ssl."):
            t = _map(k)
            if t:
                new[t] = v
    # pos_conv: transformers moi dung parametrizations (original0 = g, original1 = v)
    own = m.state_dict()
    for g, alt in (("encoder.pos_conv_embed.conv.weight_g", "encoder.pos_conv_embed.conv.parametrizations.weight.original0"),
                   ("encoder.pos_conv_embed.conv.weight_v", "encoder.pos_conv_embed.conv.parametrizations.weight.original1")):
        if g in new and g not in own and alt in own:
            new[alt] = new.pop(g)
    miss, unexp = m.load_state_dict(new, strict=False)
    miss = [k for k in miss if "masked_spec_embed" not in k]; unexp = [k for k in unexp if "masked_spec_embed" not in k]
    if miss or unexp:
        raise RuntimeError(f"khong khop khoa: thieu {miss[:5]} · thua {unexp[:5]}")
    fc = torch.nn.Linear(sd["proj_fc.weight"].shape[1], 2)
    fc.load_state_dict({"weight": sd["proj_fc.weight"], "bias": sd["proj_fc.bias"]})
    return m.eval().to(device), fc.eval().to(device)
