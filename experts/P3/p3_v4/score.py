# -*- coding: utf-8 -*-
"""SCORE (P3 v4) — cham MOT tep (ngan 3 s toi dai 10 phut) theo dung hop dong H3 va DUNG cong thuc OOF `V4+N2+GM2`!

Thanh phan suy luan (4 ho mo hinh nen DA HUAN LUYEN SAN + vat ly):
  1. Gustking XLS-R 6-layer LoRA (`weights/xlsr_lora_lora1.pt`) chay tren `ctx['h6']` (cua so 20 s goi dau cho tep dai)
  2. 2D Linear-STFT Relative-Contrast Pretrained ResNet18d + TCN (`weights/spec2d_frame_s2df1.pt`)
  3. Tang 2 Clean Physics-Guided LightGBM (`weights/lgb_stack_stk1_{den,voi_dsp,voi_vc}.txt`) + 12 dac trung `rich_physics`
  4. 2D Energy-Sorted Spectrogram Pretrained ResNet34d (`weights/spec2d_r34.pt`)
  5. Pretrained `microsoft/wavlm-base-plus` (cat lat toi da 3 x 10 s cho tep dai) -> ResMLP `wonly` + LR `wx1` + Top-Push `tpl5`
  6. Thanh phan `p3_v3` (`st2`, `s4tb`, `headsB_v3`, `giong_v2`) khi `ctx` cung cap `z / pooled / fuse1 / h2` (tu P0);
     neu chay doc lap tren tep moi khong co `fuse1`/`h2` (vd `p3dai` 1-10 phut), tu dong chuyen sang nhanh **thuan v4**!

Ho tro luong hoa dong `int8` tren CPU (`cpu_int8=True`) de giu toc do sat ngan sach `RTF <= 0,06` tren tep 300 s!
CLI:
  python experts/P3/p3_v4/score.py selftest
  python experts/P3/p3_v4/score.py <wav> [--lang vi] [--id <id>] [--device cpu|cuda]
  python experts/P3/p3_v4/score.py bench300"""
from __future__ import annotations

import os
import sys
import time
import warnings

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), ".hf_cache"))
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), ".tmp_research", "torch_home"))

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
P3_DIR = os.path.dirname(HERE)
V2_DIR = os.path.join(P3_DIR, "p3_v2")
V3_DIR = os.path.join(P3_DIR, "p3_v3")
BASE = os.path.dirname(os.path.dirname(P3_DIR))
for p in (BASE, V2_DIR, V3_DIR, SRC, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

W4 = os.path.join(HERE, "weights")
_CACHE: dict = {}
SR = 16000


def lg(p: np.ndarray | float) -> np.ndarray | float:
    a = np.clip(np.asarray(p, np.float64), 1e-6, 1.0 - 1e-6)
    r = np.log(a / (1.0 - a))
    return r.astype(np.float32) if np.ndim(p) else float(r)


def soft_prob(logit: np.ndarray | float, temp: float = 1.0) -> np.ndarray | float:
    x = np.asarray(logit, np.float64) / temp
    x = np.where(x > 6.5, 6.5 + np.tanh((x - 6.5) / 6.0) * 1.4, x)
    p = 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))
    return p.astype(np.float32) if np.ndim(logit) else float(p)


def _merge_lora_weights(net) -> None:
    """Gop W + scale * (B @ A) thanh nn.Linear thuan -> 0 chi phi phu LoRA luc suy luan (ham tai cho)."""
    import torch
    import torch.nn as nn
    from xlsr_lora import LoRALinear
    for lay in net.layers:
        attn = lay.attention
        for attr in ("q_proj", "k_proj", "v_proj", "out_proj"):
            m = getattr(attn, attr)
            if isinstance(m, LoRALinear):
                with torch.no_grad():
                    w = m.base.weight.data + (m.B.data @ m.A.data) * m.scale
                    lin = nn.Linear(m.base.in_features, m.base.out_features, bias=(m.base.bias is not None))
                    lin.weight.data.copy_(w)
                    if m.base.bias is not None:
                        lin.bias.data.copy_(m.base.bias.data)
                setattr(attn, attr, lin)


def _load_models(device: str = "auto", cpu_int8: bool = True) -> dict:
    import torch
    import lightgbm as lgb
    import spec2d_frame as S2F
    import spec2d_global as S2G
    import wavlm_heads as WH
    import xlsr_lora as XL

    dev_s = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    key = (dev_s, bool(cpu_int8 and dev_s == "cpu"))
    if key in _CACHE:
        return _CACHE[key]
    warnings.filterwarnings("ignore")
    dev = torch.device(dev_s)
    M: dict = {"dev": dev}

    # 1. ResNet34d 2D Energy-Sorted Global
    ck_r = torch.load(os.path.join(W4, "spec2d_r34.pt"), map_location="cpu", weights_only=False)
    net_r = S2G.build_net(ck_r["arch"], pretrained=False)
    net_r.load_state_dict(ck_r["state_dict"])
    M["r34"] = net_r.eval().to(dev)

    # 2. ResNet18d 2D Linear-STFT Frame
    net_s2 = S2F.build_model(pretrained=False)
    net_s2.load_state_dict(torch.load(os.path.join(W4, "spec2d_frame_s2df1.pt"), map_location="cpu", weights_only=False))
    M["s2df"] = net_s2.eval().to(dev)

    # 3. XLSR 6-layer LoRA (merged into standard Linear + optional CPU dynamic int8!)
    ck_lo = torch.load(os.path.join(W4, "xlsr_lora_lora1.pt"), map_location="cpu", weights_only=False)
    base6 = XL.load_base_layers6()
    net_lo = XL.XLSR6LoRA(base6, d_model=1024, rank=int(ck_lo["rank"]))
    net_lo.load_trainable_state_dict(ck_lo["state_dict"])
    _merge_lora_weights(net_lo)
    net_lo.eval()
    if key[1]:
        # Quantize Transformer Linear layers to dynamic int8 for ~2x faster CPU inference!
        net_lo.layers = torch.ao.quantization.quantize_dynamic(net_lo.layers, {torch.nn.Linear}, dtype=torch.qint8)
    M["lora"] = net_lo.to(dev)

    # 4. Level-2 Clean Physics LightGBM stackers
    M["lgb"] = [lgb.Booster(model_file=os.path.join(W4, f"lgb_stack_stk1_{nm}.txt")) for nm in ("den", "voi_dsp", "voi_vc")]

    # 5. WavLM heads (wonly MLP + wx1 LR + tpl5 TopPush Linear)
    ck_wo = torch.load(os.path.join(W4, "wavlm_mlp_wonly.pt"), map_location="cpu", weights_only=False)
    net_wo = WH.ResMLP(int(ck_wo["d_in"]), h=512)
    net_wo.load_state_dict(ck_wo["state_dict"])
    M["wonly_mlp"] = net_wo.eval().to(dev)
    z_wo = np.load(os.path.join(W4, "wavlm_lr_wonly.npz"))
    M["wonly_sc"] = (z_wo["mu"], z_wo["sd"])
    z_wx = np.load(os.path.join(W4, "wavlm_lr_wx1.npz"))
    M["wx1_lr"] = {k: z_wx[k] for k in z_wx.files}
    z_t5 = np.load(os.path.join(W4, "toppush_lin_tpl5.npz"))
    M["tpl5"] = {k: z_t5[k] for k in z_t5.files}

    _CACHE[key] = M
    return M


def _get_wavlm_backbone(dev):
    k = ("wavlm_bb", str(dev))
    if k not in _CACHE:
        from transformers import WavLMModel
        _CACHE[k] = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval().to(dev)
    return _CACHE[k]


def _get_xlsr_backbone(dev):
    k = ("xlsr_bb", str(dev))
    if k not in _CACHE:
        from transformers import Wav2Vec2Model
        from v6.product.tai_mo_hinh import MODELS
        repo = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
        _CACHE[k] = Wav2Vec2Model.from_pretrained(repo, revision=MODELS[repo]).eval().to(dev)
    return _CACHE[k]


def extract_wavlm_feat(x: np.ndarray, dev, max_sec: float = 30.0) -> np.ndarray:
    """Trich dac trung WavLM-Base-Plus 11520-d tu tin hieu 16 kHz (tep dai > 30 s: cat 3 khuc 10 s dau/giua/cuoi -> nhanh tren CPU!)."""
    import torch
    from xlsr_l6_cache import wavlm_contrast_pool
    x = np.asarray(x, np.float32)
    max_n = int(max_sec * SR)
    if len(x) > max_n:
        c = max_n // 3
        m0 = (len(x) - c) // 2
        x = np.concatenate([x[:c], x[m0:m0 + c], x[-c:]])
    nf = max(1, (len(x) - 400) // 320 + 1)
    xp = np.pad(x, (0, max(0, nf * 320 + 400 - len(x))))
    idx = (np.arange(nf)[:, None] * 320) + np.arange(400)[None, :]
    e_db = 10.0 * np.log10((xp[idx] ** 2).mean(1) + 1e-12)
    xn = (x - x.mean()) / (x.std() + 1e-7)
    m = _get_wavlm_backbone(dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        o = m(torch.from_numpy(xn).to(dev)[None], output_hidden_states=True)
        hs = [o.hidden_states[L][0].float().cpu().numpy() for L in (2, 6, 12)]
    return wavlm_contrast_pool(hs, e_db).astype(np.float32)


def extract_h6_chunked(x: np.ndarray, dev, win_s: float = 20.0, stride_s: float = 16.0) -> np.ndarray:
    """Trich XLS-R L6 (T, 1024) an toan cho CA tep ngan lan tep dai 1-10 phut (khi P0 khong truyen `ctx['h6']`)."""
    from xlsr_l6_cache import extract_l6_single
    m = _get_xlsr_backbone(dev)
    if len(x) <= int(win_s * SR):
        return extract_l6_single(m, dev, x).astype(np.float32)
    # Chunked extraction matching 20 ms frame grid
    from feats import n_frames
    T_tot = n_frames(len(x))
    out = np.zeros((T_tot, 1024), np.float32)
    w_acc = np.zeros((T_tot, 1), np.float32)
    ws, ss = int(win_s * SR), int(stride_s * SR)
    starts = list(range(0, max(1, len(x) - ws + 1), ss))
    if starts[-1] + ws < len(x):
        starts.append(max(0, len(x) - ws))
    for s0 in starts:
        e0 = min(len(x), s0 + ws)
        h = extract_l6_single(m, dev, x[s0:e0]).astype(np.float32)
        f0 = s0 // 320
        ln = min(len(h), T_tot - f0)
        if ln > 0:
            out[f0:f0 + ln] += h[:ln]
            w_acc[f0:f0 + ln] += 1.0
    return out / np.maximum(w_acc, 1.0)


def score(wav_path: str, ctx: dict | None = None, device: str = "auto", cpu_int8: bool = True, _prof: dict | None = None) -> dict:
    """Cham MOT tep (3 s .. 10 phut) -> {'den': (T,), 'voi': (T,), 'nen': float, 'giong': float}."""
    import torch
    import frame_stack_v4 as FS
    import rich_physics as RP
    import spec2d_frame as S2F
    import spec2d_global as S2G
    from feats import frame_feats, n_frames, read_wav
    from post import post2, post_raw_mx

    def _tk(name: str, t_prev: float) -> float:
        now = time.perf_counter()
        if _prof is not None:
            _prof[name] = round(now - t_prev, 3)
        return now

    ctx = ctx or {}
    M = _load_models(device=device, cpu_int8=cpu_int8)
    dev = M["dev"]
    lang = (ctx.get("lang") or "vi")[:2]
    tp = time.perf_counter()
    x = read_wav(wav_path)
    T = len(ctx["z"]) if ctx.get("z") is not None else n_frames(len(x))

    # 1. Acoustic features (ff + rich_physics + 2D spectrograms)
    ff = ctx.get("ff")
    if ff is None:
        ff = frame_feats(x, T).astype(np.float32)
    rphys = RP.extra_frame_physics(x, ff)
    stft4 = S2F.wav_to_rel_stft4(x, T)
    img2d = S2G.wav_to_sorted_spec(x)
    tp = _tk("feats_2d", tp)

    # 2. Branch 2D-STFT ResNet18d+TCN (frames + global)
    s2_fl, _ = S2F.infer_sequence(M["s2df"], stft4, dev, return_logits=True)
    tp = _tk("s2df_r18", tp)

    # 3. Branch XLS-R 6-layer LoRA (reuses ctx['h6'] from P0 when available!)
    h6 = ctx.get("h6")
    if h6 is None:
        h6 = extract_h6_chunked(x, dev)
    lo_fl, lo_hl = M["lora"].infer_sequence(np.asarray(h6, np.float32), dev, return_logits=True)
    tp = _tk("xlsr_lora", tp)

    # 4. Level-2 Clean Physics LightGBM stacker (raw logits)
    X_stk = FS.build_stack_feats(lo_fl, s2_fl, rphys, ff, lora_logit=True, s2df_logit=True)
    sk_fl = np.column_stack([b.predict(X_stk, raw_score=True) for b in M["lgb"]]).astype(np.float32)
    tp = _tk("lgb_stack", tp)

    # 5. Branch 2D-Sorted ResNet34d (global)
    with torch.no_grad():
        r34_l = M["r34"](torch.from_numpy(img2d.astype(np.float32)[None]).to(dev))[0].float().cpu().numpy()
    tp = _tk("spec2d_r34", tp)

    # 6. Branch WavLM-Base-Plus global heads (wonly MLP + optional wx1 LR & tpl5 if pooled available!)
    wfeat = ctx.get("wavlm")
    if wfeat is None:
        wfeat = extract_wavlm_feat(x, dev)
    mu_wo, sd_wo = M["wonly_sc"]
    xw = np.clip((wfeat - mu_wo) / sd_wo, -8.0, 8.0).astype(np.float32)
    with torch.no_grad():
        wom_l = M["wonly_mlp"](torch.from_numpy(xw[None]).to(dev))[0].float().cpu().numpy()

    pooled = ctx.get("pooled")
    has_wx = pooled is not None
    if has_wx:
        x_full = np.concatenate([wfeat, np.nan_to_num(np.asarray(pooled, np.float32))])
        wx = M["wx1_lr"]
        xf_n = np.clip((x_full - wx["mu"]) / wx["sd"], -8.0, 8.0).astype(np.float32)
        wxl_l = (xf_n @ wx["w"].T + wx["b"]).astype(np.float32)
        t5 = M["tpl5"]
        xf_t5 = np.clip((x_full - t5["mu"]) / t5["sd"], -8.0, 8.0).astype(np.float32)
        t5_l = (xf_t5 @ t5["w"] + t5["b"]).astype(np.float32)
    else:
        wxl_l = wom_l
        t5_l = wom_l * 5.0
    tp = _tk("wavlm_heads", tp)

    # 7. Optional p3_v3 component when P0 ctx provides z, pooled, fuse1, h2 (matches exact OOF V4+N2+GM2!)
    has_v3 = all(ctx.get(k) is not None for k in ("z", "pooled", "fuse1", "h2"))
    Tn = min(len(lo_fl), len(s2_fl), len(sk_fl))
    wxl_g = max(float(wxl_l[1]), float(wxl_l[2]))
    wom_g = max(float(wom_l[1]), float(wom_l[2]))
    r34_g = max(float(r34_l[1]), float(r34_l[2]))
    if has_v3:
        import importlib.util
        spec2 = importlib.util.spec_from_file_location("p3v2_score_mod", os.path.join(V2_DIR, "score.py"))
        S2 = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(S2)
        spec3 = importlib.util.spec_from_file_location("p3v3_score_mod", os.path.join(V3_DIR, "score.py"))
        mod3 = importlib.util.module_from_spec(spec3)
        spec3.loader.exec_module(mod3)
        import ctxfeat
        from feats_pause import pause_feats
        g2, q2 = S2.frame_raw(ff[:Tn], np.asarray(ctx["z"], np.float32)[:Tn], np.asarray(ctx["fuse1"], np.float32)[:Tn])
        Xc = ctxfeat.ctx_feats(ff[:Tn], np.asarray(ctx["z"], np.float32)[:Tn]).astype(np.float16).astype(np.float32)
        qs = []
        with torch.no_grad():
            for net, mu, sd in mod3._v3()["seq"]:
                xt = ((torch.tensor(Xc) - torch.tensor(mu)) / torch.tensor(sd)).clamp(-8, 8).T[None]
                fr_, _ = net(xt, torch.ones(1, xt.shape[2]))
                qs.append(torch.sigmoid(fr_[0]).T.numpy())
        q3 = S2.sg(np.mean([S2.lg(q) for q in qs], 0))
        v3_fden = 0.5 * lg(g2[:, 0]) + 0.5 * lg(q3[:, 0])
        v3_fvoi = (0.5 * lg(g2[:, 1]) + 0.5 * lg(q3[:, 1])) if lang == "vi" else (0.7 * lg(g2[:, 1]) + 0.3 * lg(q2[:, 1]))
        _, gio_v2 = S2.heads(ff[:Tn], pause_feats(x, np.asarray(ctx["z"], np.float32)[:Tn]), np.asarray(ctx["z"], np.float32)[:Tn],
                             np.asarray(ctx["pooled"]), np.asarray(ctx["fuse1"], np.float32)[:Tn], np.asarray(ctx["h2"], np.float32), lang)
        nen_v3, g3_v3 = mod3.heads_b(np.asarray(ctx["pooled"]), mod3._v3()["B"])
        v3_hn = float(lg(nen_v3))
        v3_hg = float(0.5 * lg(gio_v2) + 0.5 * lg(g3_v3))

        # Exact V4+N2+GM2 formula!
        den_l = 0.35 * (lo_fl[:Tn, 0] / 2.5) + 0.15 * (s2_fl[:Tn, 0] / 1.3) + 0.15 * (sk_fl[:Tn, 0] / 1.8) + 0.35 * (v3_fden / 0.6)
        vd_l = 0.25 * (lo_fl[:Tn, 1] / 1.4) + 0.15 * (s2_fl[:Tn, 1] / 1.4) + 0.10 * (sk_fl[:Tn, 1] / 1.0) + 0.50 * (v3_fvoi / 1.0)
        nen_l = 0.45 * v3_hn + 0.35 * float(wom_l[0]) + 0.10 * (float(t5_l[0]) / 5.0) + 0.10 * float(r34_l[0])
        gio_l = 0.45 * v3_hg + 0.35 * wxl_g + 0.10 * wom_g + 0.10 * r34_g
    else:
        # Pure v4 standalone mode (e.g. long files 1-10 min without P0 fuse1/h2 — exact normalized weights!)
        den_l = (0.35 * (lo_fl[:Tn, 0] / 2.5) + 0.15 * (s2_fl[:Tn, 0] / 1.3) + 0.15 * (sk_fl[:Tn, 0] / 1.8)) / 0.65
        vd_l = (0.25 * (lo_fl[:Tn, 1] / 1.4) + 0.15 * (s2_fl[:Tn, 1] / 1.4) + 0.10 * (sk_fl[:Tn, 1] / 1.0)) / 0.50
        nen_l = (0.35 * float(wom_l[0]) + 0.10 * (float(t5_l[0]) / 5.0) + 0.10 * float(r34_l[0])) / 0.55
        gio_l = (0.35 * wxl_g + 0.10 * wom_g + 0.10 * r34_g) / 0.55

    vc_l = 0.55 * (lo_fl[:Tn, 2] / 1.4) + 0.15 * (s2_fl[:Tn, 2] / 1.4) + 0.30 * (sk_fl[:Tn, 2] / 1.0)
    off_f = 0.4 if lang == "en" else 4.5
    voi_raw = soft_prob(np.maximum(vd_l, vc_l - off_f), temp=1.25)
    den = post2(soft_prob(den_l, temp=1.0), 9, 9, 21, 0.5, 3)
    voi = post2(voi_raw, 9, 9, 21, 0.5, 3) if lang == "en" else post_raw_mx(voi_raw, 9, 9)

    nen = float(soft_prob(nen_l, temp=1.25))
    giong = float(soft_prob(gio_l, temp=1.25))
    _tk("v3_and_post", tp)
    return {"den": den.astype(np.float32), "voi": voi.astype(np.float32), "nen": nen, "giong": giong}


def benchmark_300s() -> list[str]:
    """Do toc do warm tren tep 300 s (CPU fp32, CPU int8-dong, va GPU neu co) theo dung hop dong P3-only (da co h6/z/pooled tu P0)."""
    import soundfile as sf
    import tempfile
    import torch
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.05, SR * 300).astype(np.float32)
    T = (len(x) - 400) // 320 + 1
    ctx = {
        "lang": "vi",
        "h6": rng.normal(0, 0.5, (T, 1024)).astype(np.float32),
        "z": rng.normal(0, 0.5, (T, 64)).astype(np.float32),
        "pooled": rng.normal(0, 0.5, (6144,)).astype(np.float32),
        "fuse1": np.full((T, 6), 0.1, np.float32),
        "h2": np.array([0.1, 0.1, 0.1], np.float32),
    }
    lines = []
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wp = tf.name
    try:
        sf.write(wp, x, SR)
        for label, dev_s, q8 in [
            ("CPU int8-dong (P3-only, co ctx P0)", "cpu", True),
            ("CPU fp32 (P3-only, co ctx P0)", "cpu", False),
        ] + ([("GPU RTX 5070 (P3-only, co ctx P0)", "cuda", False)] if torch.cuda.is_available() else []):
            _ = score(wp, ctx, device=dev_s, cpu_int8=q8)  # warm-up
            prof: dict = {}
            t0 = time.perf_counter()
            r = score(wp, ctx, device=dev_s, cpu_int8=q8, _prof=prof)
            dt = time.perf_counter() - t0
            assert len(r["den"]) == T and np.isfinite(r["den"]).all()
            parts = ", ".join(f"{k}={v:.2f}s" for k, v in prof.items())
            lines.append(f"- **{label}:** `{dt:.2f} s / 300 s` → **RTF = `{dt / 300.0:.4f}`** ({parts})")
    finally:
        if os.path.exists(wp):
            os.remove(wp)
    return lines


def selftest() -> None:
    assert abs(soft_prob(0.0) - 0.5) < 1e-6
    assert soft_prob(30.0) < 0.9997 and soft_prob(-30.0) > 0.0
    assert abs(lg(0.25) - np.log(0.25 / 0.75)) < 1e-5
    print("p3_v4 score selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == "bench300":
        print("\n".join(benchmark_300s()))
    else:
        import argparse
        import pickle
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("wav")
        ap.add_argument("--id", default=None)
        ap.add_argument("--lang", default="vi")
        ap.add_argument("--device", default="auto")
        a = ap.parse_args()
        ctx = {"lang": a.lang}
        if a.id:
            V4D = os.path.join(BASE, "data_labels", "realistic_v4")
            C = os.path.join(BASE, ".tmp_v6", "cache")
            f1 = pickle.load(open(os.path.join(C, "boundary_oof_fuse1.pkl"), "rb"))[a.id]
            h = pickle.load(open(os.path.join(C, "heads2_h2.pkl"), "rb"))
            ctx.update({
                "z": np.load(os.path.join(V4D, "xlsr_frames", a.id + ".npy")),
                "pooled": np.load(os.path.join(V4D, "xlsr_pooled", a.id + ".npy")),
                "fuse1": f1, "h2": h["P"][list(h["ids"]).index(a.id)],
            })
            l6p = os.path.join(C, "p3v4_l6", a.id + ".npy")
            if os.path.exists(l6p):
                ctx["h6"] = np.load(l6p)
        r = score(a.wav, ctx, device=a.device)
        print({k: (round(float(v.max()), 4) if np.ndim(v) else round(v, 4)) for k, v in r.items()})
