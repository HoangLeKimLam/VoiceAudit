# -*- coding: utf-8 -*-
"""SCORE (P3 v5) — cham MOT tep (3 s .. 10 phut) theo dung hop dong H3 va DUNG cong thuc OOF `V5+GM2` (luat P0 01/12).

Thanh phan suy luan:
  1. Gustking XLS-R 6-layer LoRA v5 (`p3_v5/weights/xlsr_lora_lora_v5.pt`, gop LoRA + CPU dynamic int8)
  2. Pretrained ResNet18d 2D-STFT + TCN v5 (`p3_v5/weights/spec2d_frame_s2df_v5.pt`)
  3. Tang 2 Clean Physics + 2-Edge-Guard LightGBM v5 (`p3_v5/weights/lgb_stack_stk_v5_{den,voi_dsp,voi_vc}.txt`, 65 dac trung)
  4. TCN gian no v5 (`p3_v5/weights/seq.pt` + `seq_norm.npz`) & LightGBM `st2_v5` (`p3_v5/weights/lgb_st2_v5_{den,voi}.txt`) khi co `ctx` P0
  5. Dau toan cuc (giu nguyen `p3_v4/weights` + `p3_v3/weights`): ResNet34d 2D-Sorted + WavLM-Base-Plus (`wonly`, `wx1`, `tpl5`) + `headsB_v3` / `giong_v2`.

CLI:
  python experts/P3/p3_v5/score.py selftest
  python experts/P3/p3_v5/score.py bench300
  python experts/P3/p3_v5/score.py <wav> [--lang vi] [--id <id>] [--device cpu|cuda]"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
P3_DIR = os.path.dirname(HERE)
V2_DIR = os.path.join(P3_DIR, "p3_v2")
V3_DIR = os.path.join(P3_DIR, "p3_v3")
V4_DIR = os.path.join(P3_DIR, "p3_v4")
V4_SRC = os.path.join(V4_DIR, "src")
BASE = os.path.dirname(os.path.dirname(P3_DIR))
os.environ.setdefault("HF_HOME", os.path.join(BASE, ".hf_cache"))
os.environ.setdefault("TORCH_HOME", os.path.join(BASE, ".tmp_research", "torch_home"))
for p in (BASE, V2_DIR, V3_DIR, V4_SRC, SRC, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

W5 = os.path.join(HERE, "weights")
W4 = os.path.join(V4_DIR, "weights")
_CACHE: dict = {}
SR = 16000


def _load_mod(name: str, path: str):
    if name in _CACHE:
        return _CACHE[name]
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    _CACHE[name] = m
    return m


def lg(p: np.ndarray | float) -> np.ndarray | float:
    a = np.clip(np.asarray(p, np.float64), 1e-6, 1.0 - 1e-6)
    r = np.log(a / (1.0 - a))
    return r.astype(np.float32) if np.ndim(p) else float(r)


def soft_prob(logit: np.ndarray | float, temp: float = 1.0) -> np.ndarray | float:
    x = np.asarray(logit, np.float64) / temp
    x = np.where(x > 6.5, 6.5 + np.tanh((x - 6.5) / 6.0) * 1.4, x)
    p = 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))
    return p.astype(np.float32) if np.ndim(logit) else float(p)


def _load_models(device: str = "auto", cpu_int8: bool = True) -> dict:
    import torch
    import lightgbm as lgb
    import spec2d_frame as S2F
    import spec2d_global as S2G
    import wavlm_heads as WH
    import xlsr_lora as XL
    from train_seq import build_model

    S4 = _load_mod("_p3v4_score_helpers", os.path.join(V4_DIR, "score.py"))
    dev_s = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    key = ("v5_models", dev_s, bool(cpu_int8 and dev_s == "cpu"))
    if key in _CACHE:
        return _CACHE[key]
    warnings.filterwarnings("ignore")
    dev = torch.device(dev_s)
    M: dict = {"dev": dev, "S4": S4}

    # 1. Global ResNet34d (from p3_v4/weights)
    ck_r = torch.load(os.path.join(W4, "spec2d_r34.pt"), map_location="cpu", weights_only=False)
    net_r = S2G.build_net(ck_r["arch"], pretrained=False)
    net_r.load_state_dict(ck_r["state_dict"])
    M["r34"] = net_r.eval().to(dev)

    # 2. Frame ResNet18d 2D-STFT v5
    net_s2 = S2F.build_model(pretrained=False)
    net_s2.load_state_dict(torch.load(os.path.join(W5, "spec2d_frame_s2df_v5.pt"), map_location="cpu", weights_only=False))
    M["s2df"] = net_s2.eval().to(dev)

    # 3. Frame XLS-R 6-layer LoRA v5 (merged + optional CPU dynamic int8)
    ck_lo = torch.load(os.path.join(W5, "xlsr_lora_lora_v5.pt"), map_location="cpu", weights_only=False)
    base6 = XL.load_base_layers6()
    net_lo = XL.XLSR6LoRA(base6, d_model=1024, rank=int(ck_lo["rank"]))
    net_lo.load_trainable_state_dict(ck_lo["state_dict"])
    S4._merge_lora_weights(net_lo)
    net_lo.eval()
    if key[2]:
        net_lo.layers = torch.ao.quantization.quantize_dynamic(net_lo.layers, {torch.nn.Linear}, dtype=torch.qint8)
    M["lora"] = net_lo.to(dev)

    # 4. Level-2 Clean Physics + Edge-Guard LightGBM stacker v5 (65 features)
    M["lgb_stk"] = [lgb.Booster(model_file=os.path.join(W5, f"lgb_stack_stk_v5_{nm}.txt")) for nm in ("den", "voi_dsp", "voi_vc")]

    # 5. Core st2_v5 LightGBM + s4_v5 TCN (used when ctx provides z/fuse1)
    M["lgb_st2"] = [lgb.Booster(model_file=os.path.join(W5, f"lgb_st2_v5_{nm}.txt")) for nm in ("den", "voi")]
    zn = np.load(os.path.join(W5, "seq_norm.npz"))
    net_s4 = build_model(int(zn["d_in"]))
    net_s4.load_state_dict(torch.load(os.path.join(W5, "seq.pt"), map_location="cpu", weights_only=False))
    M["s4"] = (net_s4.eval(), zn["mu"].astype(np.float32), zn["sd"].astype(np.float32))

    # 6. Global WavLM heads (from p3_v4/weights)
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


def score(wav_path: str, ctx: dict | None = None, device: str = "auto", cpu_int8: bool = True, _prof: dict | None = None) -> dict:
    """Cham MOT tep (3 s .. 10 phut) -> {'den': (T,), 'voi': (T,), 'nen': float, 'giong': float}."""
    import torch
    import edge_guard as EG
    import rich_physics as RP
    import spec2d_frame as S2F
    import spec2d_global as S2G
    import train_stack_v5 as TS5
    import train_st2_v5 as ST5
    from feats import frame_feats, n_frames, read_wav
    from post import post_raw_mx

    def _tk(name: str, t_prev: float) -> float:
        now = time.perf_counter()
        if _prof is not None:
            _prof[name] = round(now - t_prev, 3)
        return now

    ctx = ctx or {}
    M = _load_models(device=device, cpu_int8=cpu_int8)
    S4 = M["S4"]
    dev = M["dev"]
    lang = (ctx.get("lang") or "vi")[:2]
    tp = time.perf_counter()
    x = read_wav(wav_path)
    T = len(ctx["z"]) if ctx.get("z") is not None else n_frames(len(x))

    # 1. Acoustic features (ff + rich_physics + edge_guard 10-d + 2D spectrograms)
    ff = ctx.get("ff")
    if ff is None:
        ff = frame_feats(x, T).astype(np.float32)
    rphys = RP.extra_frame_physics(x, ff)
    edgef = EG.edge_frame_feats(x, T)
    stft4 = S2F.wav_to_rel_stft4(x, T)
    img2d = S2G.wav_to_sorted_spec(x)
    tp = _tk("feats_2d", tp)

    # 2. Branch 2D-STFT ResNet18d+TCN v5
    s2_fl, _ = S2F.infer_sequence(M["s2df"], stft4, dev, return_logits=True)
    tp = _tk("s2df_r18", tp)

    # 3. Branch XLS-R 6-layer LoRA v5
    h6 = ctx.get("h6")
    if h6 is None:
        h6 = S4.extract_h6_chunked(x, dev)
    lo_fl, _ = M["lora"].infer_sequence(np.asarray(h6, np.float32), dev, return_logits=True)
    tp = _tk("xlsr_lora", tp)

    # 4. Level-2 Clean Physics + Edge-Guard LightGBM stacker v5 (65 features)
    X_stk = TS5.build_stack_v5_feats(lo_fl, s2_fl, rphys, ff, edgef, lora_logit=True, s2df_logit=True)
    sk_fl = np.column_stack([b.predict(X_stk, raw_score=True) for b in M["lgb_stk"]]).astype(np.float32)
    tp = _tk("lgb_stack", tp)

    # 5. Global 2D-Sorted ResNet34d
    with torch.no_grad():
        r34_l = M["r34"](torch.from_numpy(img2d.astype(np.float32)[None]).to(dev))[0].float().cpu().numpy()
    tp = _tk("spec2d_r34", tp)

    # 6. Global WavLM-Base-Plus heads
    wfeat = ctx.get("wavlm")
    if wfeat is None:
        wfeat = S4.extract_wavlm_feat(x, dev)
    mu_wo, sd_wo = M["wonly_sc"]
    xw = np.clip((wfeat - mu_wo) / sd_wo, -8.0, 8.0).astype(np.float32)
    with torch.no_grad():
        wom_l = M["wonly_mlp"](torch.from_numpy(xw[None]).to(dev))[0].float().cpu().numpy()

    pooled = ctx.get("pooled")
    if pooled is not None:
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

    # 7. Combine with st2_v5 + s4_v5 + v3 heads when P0 ctx provides z/pooled/fuse1/h2
    Tn = min(len(lo_fl), len(s2_fl), len(sk_fl))
    wxl_g = max(float(wxl_l[1]), float(wxl_l[2]))
    wom_g = max(float(wom_l[1]), float(wom_l[2]))
    r34_g = max(float(r34_l[1]), float(r34_l[2]))

    has_p0 = all(ctx.get(k) is not None for k in ("z", "pooled", "fuse1", "h2"))
    if has_p0:
        import ctxfeat
        from feats_pause import pause_feats
        z32 = np.asarray(ctx["z"], np.float32)[:Tn]
        f1_32 = np.asarray(ctx["fuse1"], np.float32)[:Tn]
        X_st2 = ST5.build_st2_v5_feats(ff[:Tn], z32, f1_32, edgef[:Tn])
        st_d = M["lgb_st2"][0].predict(X_st2, raw_score=True).astype(np.float32)
        st_v = M["lgb_st2"][1].predict(X_st2, raw_score=True).astype(np.float32)
        Xc = ctxfeat.ctx_feats(ff[:Tn], z32).astype(np.float16).astype(np.float32)
        net_s4, mu4, sd4 = M["s4"]
        with torch.no_grad():
            xt = ((torch.tensor(Xc) - torch.tensor(mu4)) / torch.tensor(sd4)).clamp(-8, 8).T[None]
            fr4, _ = net_s4(xt, torch.ones(1, xt.shape[2]))
            q4 = torch.sigmoid(fr4[0]).T.numpy()
        s4_d, s4_v = lg(q4[:, 0]), lg(q4[:, 1])

        S2 = _load_mod("p3v2_score_mod", os.path.join(V2_DIR, "score.py"))
        mod3 = _load_mod("p3v3_score_mod", os.path.join(V3_DIR, "score.py"))
        _, gio_v2 = S2.heads(ff[:Tn], pause_feats(x, z32), z32, np.asarray(ctx["pooled"]), f1_32, np.asarray(ctx["h2"], np.float32), lang)
        nen_v3, g3_v3 = mod3.heads_b(np.asarray(ctx["pooled"]), mod3._v3()["B"])
        v3_hn = float(lg(nen_v3))
        v3_hg = float(0.5 * lg(gio_v2) + 0.5 * lg(g3_v3))

        den_l = 0.20 * (lo_fl[:Tn, 0] / 2.5) + 0.15 * (s2_fl[:Tn, 0] / 1.3) + 0.25 * (sk_fl[:Tn, 0] / 1.8) + 0.30 * st_d + 0.10 * s4_d
        vd_l = 0.25 * (lo_fl[:Tn, 1] / 1.4) + 0.15 * (s2_fl[:Tn, 1] / 1.4) + 0.20 * (sk_fl[:Tn, 1] / 1.0) + 0.30 * st_v + 0.10 * s4_v
        nen_l = 0.45 * v3_hn + 0.35 * float(wom_l[0]) + 0.10 * (float(t5_l[0]) / 5.0) + 0.10 * float(r34_l[0])
        gio_l = 0.45 * v3_hg + 0.35 * wxl_g + 0.10 * wom_g + 0.10 * r34_g
    else:
        den_l = (0.20 * (lo_fl[:Tn, 0] / 2.5) + 0.15 * (s2_fl[:Tn, 0] / 1.3) + 0.25 * (sk_fl[:Tn, 0] / 1.8)) / 0.60
        vd_l = (0.25 * (lo_fl[:Tn, 1] / 1.4) + 0.15 * (s2_fl[:Tn, 1] / 1.4) + 0.20 * (sk_fl[:Tn, 1] / 1.0)) / 0.60
        nen_l = (0.35 * float(wom_l[0]) + 0.10 * (float(t5_l[0]) / 5.0) + 0.10 * float(r34_l[0])) / 0.55
        gio_l = (0.35 * wxl_g + 0.10 * wom_g + 0.10 * r34_g) / 0.55

    vc_l = 0.55 * (lo_fl[:Tn, 2] / 1.4) + 0.15 * (s2_fl[:Tn, 2] / 1.4) + 0.30 * (sk_fl[:Tn, 2] / 1.0)
    off_f = 0.4 if lang == "en" else 4.5
    den = post_raw_mx(soft_prob(den_l, temp=1.0), 1, 1)
    voi = post_raw_mx(soft_prob(np.maximum(vd_l, vc_l - off_f), temp=1.25), 5, 5)
    nen = float(soft_prob(nen_l, temp=1.25))
    giong = float(soft_prob(gio_l, temp=1.25))
    _tk("st2_s4_post", tp)
    return {"den": den.astype(np.float32), "voi": voi.astype(np.float32), "nen": nen, "giong": giong}


def benchmark_300s() -> list[str]:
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
            _ = score(wp, ctx, device=dev_s, cpu_int8=q8)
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
    print("p3_v5 score selftest dat")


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
