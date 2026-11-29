# -*- coding: utf-8 -*-
"""BAN SAO NGUYEN VAN (chi doi dong import) ma he thong P0 dung luc cham OOF, de goi chay doc lap:
  FTHead / merge_lora / first_layer  <- HT/v6/product/fthead.py  sha256 d1a491a410855ebcf3978fe8eee80586dd37168c3c2bbc1615e7d17d5904e76d
  Block / TCN (C_HID 96, DILS)       <- HT/v6/boundary/tcn.py    sha256 b76d023da544fb836e136ad88e5ced050faa8513475d346dc1fef33474019f4b
  smooth                             <- HT/v6/boundary/detect.py sha256 06d66daeba54d1f381efd57a22dacaa57cddb428e9e8aed45a066747110f8bbf
HT = VoiceAudit_dl/he_thong_p1 (ban P0 13/11). Khong sua logic."""
from __future__ import annotations

import copy
import os
import types

import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

C_HID, DILS, N_CLS = 96, (1, 2, 4, 8, 16, 1), 4


def smooth(p: np.ndarray) -> np.ndarray:
    return np.convolve(p, np.ones(3) / 3, mode="same")


D = types.SimpleNamespace(smooth=smooth)          # thay 'from v6.boundary import detect as D'


class Block(nn.Module):
    def __init__(self, c: int, d: int):
        super().__init__()
        self.conv = nn.Conv1d(c, c, 5, padding=2 * d, dilation=d)
        self.norm = nn.GroupNorm(1, c)
        self.act = nn.GELU()

    def forward(self, x):
        return x + self.act(self.norm(self.conv(x)))


class TCN(nn.Module):
    def __init__(self, cin: int = 128, n_cls: int | None = None):
        super().__init__()
        self.inp = nn.Conv1d(cin, C_HID, 1)
        self.blocks = nn.Sequential(*[Block(C_HID, d) for d in DILS])
        self.out = nn.Conv1d(C_HID, n_cls or N_CLS, 1)

    def forward(self, x):                                  # (B, cin, T) -> (B, N_CLS, T)
        return self.out(self.blocks(self.inp(x)))



T = types.SimpleNamespace(TCN=TCN)                # thay 'from v6.boundary import tcn as T'


N_LAYERS = 12
ALPHA = 32.0                                                      # = ft.LoRALinear alpha mac dinh
LORA_TARGETS = (("attention", ("q_proj", "k_proj", "v_proj", "out_proj")), ("feed_forward", ("intermediate_dense", "output_dense")))


def merge_lora(layers: list, sd: dict, first_index: int) -> list:
    """Gop nhanh LoRA vao Linear cua cac tang (sao chep, fp32): W' = W + (alpha / r) (A B)^T. sd: trang thai luu cua ft.FT.trainable_state(); first_index = chi so cua tang dau."""
    out = []
    for k, layer in enumerate(layers):
        layer = copy.deepcopy(layer).float()
        idx = first_index + k
        for owner_name, names in LORA_TARGETS:
            owner = getattr(layer, owner_name)
            for nm in names:
                a, b = sd.get(f"w.encoder.layers.{idx}.{owner_name}.{nm}.A"), sd.get(f"w.encoder.layers.{idx}.{owner_name}.{nm}.B")
                if a is None:
                    continue
                lin = getattr(owner, nm)
                with torch.no_grad():
                    lin.weight += (ALPHA / a.shape[1]) * (a.float() @ b.float()).T
        out.append(layer.eval())
    return out


def first_layer(ckpt: str, default: int = N_LAYERS - 6) -> int:
    """Chi so tang DAU TIEN co LoRA trong checkpoint FT (FT-2: 6; FT-4v cua P4: 0). Khong co tang nao -> default (6 tang cuoi)."""
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    idx = {int(k.split(".")[3]) for k in sd if k.startswith("w.encoder.layers.")}
    return min(idx) if idx else default


class FTHead:
    def __init__(self, ckpt: str, layers_fp32: list, final_ln: nn.LayerNorm, int8: bool = True):
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        idx = sorted({int(k.split(".")[3]) for k in sd if k.startswith("w.encoder.layers.")})
        first = idx[0] if idx else N_LAYERS - len(layers_fp32)
        kept0 = N_LAYERS - len(layers_fp32)                            # layers_fp32 = ban sao cac tang kept0..11
        if first < kept0:                                              # 12/11 (P4 FT-4v): truoc day lap am tham LoRA tang 0..5 vao tang 6..11
            raise ValueError(f"{os.path.basename(ckpt)}: LoRA bat dau tu tang {first} nhung chi co ban sao tang {kept0}..{N_LAYERS - 1}"
                             f" - phai giu du tang tu {first} (Product doc first_layer(ckpt) truoc khi sao chep)")
        self.first = first
        src = layers_fp32[first - (N_LAYERS - len(layers_fp32)):]
        layers = []
        for k, layer in enumerate(src):                                  # gop + luong tu hoa TUNG tang: dinh bo nho ~1 tang fp32 thay vi 6 (luong tu hoa dong theo tung Linear -> ket qua nhu ca khoi)
            m = merge_lora([layer], sd, first + k)[0]
            layers.append(torch.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8) if int8 else m)
        self.layers = nn.ModuleList(layers)
        self.ln = copy.deepcopy(final_ln).float()
        if "w.encoder.layer_norm.weight" in sd:
            self.ln.weight.data.copy_(sd["w.encoder.layer_norm.weight"].float())
            self.ln.bias.data.copy_(sd["w.encoder.layer_norm.bias"].float())
        self.ln.eval()
        hid = self.ln.weight.shape[0]
        self.proj = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 64)).eval()
        self.proj.load_state_dict({k[len("proj."):]: v.float() for k, v in sd.items() if k.startswith("proj.")})
        n_cls = sd["tcn.out.weight"].shape[0]
        self.tcn = T.TCN(cin=128, n_cls=n_cls).eval()
        self.tcn.load_state_dict({k[len("tcn."):]: v.float() for k, v in sd.items() if k.startswith("tcn.")})
        self.n_cls = n_cls

    @torch.no_grad()
    def chunk_probs(self, hs_first: torch.Tensor) -> np.ndarray:
        """hs_first: (1, T, 1024) dau ra cua tang truoc tang hoc dau tien (hidden_states[first]) -> (T, n_cls) xac suat softmax (cot 0 = nen)."""
        h = hs_first
        for layer in self.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        h = self.ln(h).float()
        h = h - h.median(dim=1, keepdim=True).values
        p = self.proj(h).float()
        d = Fn.pad((p[:, 1:] - p[:, :-1]).abs(), (0, 0, 1, 0))
        j = torch.log1p(d / (d.median(dim=1, keepdim=True).values + 1e-6))
        out = self.tcn(torch.cat([p, j], -1).transpose(1, 2))
        return torch.softmax(out[0].float(), 0).T.cpu().numpy()

    @staticmethod
    def smooth_cols(p: np.ndarray) -> np.ndarray:
        """(T, n_cls) -> (T, n_cls - 1) float32: cot 1.. lam tron 3 khung (nhu OOF)."""
        return np.stack([D.smooth(p[:, c]) for c in range(1, p.shape[1])], 1).astype(np.float32)
