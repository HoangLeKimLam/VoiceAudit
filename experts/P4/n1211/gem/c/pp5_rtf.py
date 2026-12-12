# -*- coding: utf-8 -*-
"""GEM_C PP5 (c): thoi gian CPU (torch 4 luong, tuong + process_time) MOT doan LoRA xoa W6B2 (than w2v-BERT 18 tang fp32 + LoRA hang 48 tang 7-18 + dau)
doan 6,015 s (FR 300) vs 2,815 s (FR 140), xen ke, trung vi 9 lan. -> ti le 2,8 / 6 dung cho RTF cum (BAO_GEM_C.md)."""
import os, sys, time
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("", "experts/P4/n1116/vong_1118"):
    sys.path.insert(0, os.path.join(KHO, p))
os.environ.update(FT8_K="6", FT8_DOAN="6", FT8_TAM="0.75", FT8_ONLINE="1")
import torch  # noqa: E402
import ssl_ft8 as S8  # noqa: E402
import ssl_lon as SL  # noqa: E402

torch.set_num_threads(4)
fx, m = SL.nap_bb("w2vbert", "cpu"); m.float().eval(); m.encoder.layers = m.encoder.layers[:18]; S8.lora_wrap(m.encoder.layers[6:], r=48); head = SL.dau(4, 1024).eval()
x = np.random.default_rng(0).standard_normal(16000 * 8).astype(np.float32) * 0.1


def mot(doan):
    fr = int(round(doan * 50)); L = 400 + (2 * fr - 1) * 160
    inp = fx([x[:L]], sampling_rate=16000, return_tensors="pt"); assert inp["input_features"].shape[1] == fr
    with torch.no_grad():
        hs = m(**inp, output_hidden_states=True).hidden_states
        c = torch.stack([hs[k] for k in (12, 14, 16, 18)], 1)[:, :, fr // 2 - 25:fr // 2 + 26]; head(c)


for d in (6, 2.8):
    mot(d)
T = {6: [], 2.8: []}
for k in range(9):
    for d in (6, 2.8):
        w0, c0 = time.perf_counter(), time.process_time(); mot(d); T[d].append((time.perf_counter() - w0, time.process_time() - c0))
for d in T:
    a = np.array(T[d]); print(f"doan {d} s: tuong trung vi {np.median(a[:, 0]):.3f} s, CPU {np.median(a[:, 1]):.3f} s", flush=True)
r = np.median(np.array(T[2.8])[:, 0]) / np.median(np.array(T[6])[:, 0]); rc = np.median(np.array(T[2.8])[:, 1]) / np.median(np.array(T[6])[:, 1])
print(f"TI LE 2,8 / 6: tuong {r:.3f}, CPU {rc:.3f}; loadavg {os.getloadavg()[0]:.0f}", flush=True)
