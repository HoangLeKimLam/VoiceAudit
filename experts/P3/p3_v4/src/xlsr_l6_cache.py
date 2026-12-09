# -*- coding: utf-8 -*-
"""Trich dac trung XLS-R dong bang tang 6 (L6: hidden_states[6], (T, 1024) float16) + WavLM-Base-Plus multi-layer pooled/contrast
MOT LAN tren GPU cho toan bo tep P3 (natvi, naten, benign, p3nen, p3giong, p3vc, p3ai_nen, p3dai_ngan).

Vi sao L6?
  - Mo hinh nen Gustking/wav2vec2-large-xlsr-deepfake-audio-classification (dung commit ghim cua P0).
  - Trong he thong san pham (CAY_PHAN_RA_V2 §3.6), P0 da tinh san tang 6 (L6) trong `ctx`!
  - Nho luu tru L6 (1024-d, fp16) o .tmp_v6/cache/p3v4_l6/ (~10-15 GB, khong vao git), viec tinh chinh LoRA 6 tang (layers 6..11)
    cho P3 chi chay transformer tang 6..11 -> ~25 s/epoch tren RTX 5070!
  - Dong thoi trich bo dac trung `microsoft/wavlm-base-plus` (da huan luyen san cho KHU ON + NHIEU NGUOI NOI!)
    o 4 tang (L2, L5, L8, L11) dang tuong phan khoang lang / tieng noi -> .tmp_v6/cache/p3v4_wavlm.pkl (cho dau nen / giong!).

CLI:
  python experts/P3/p3_v4/src/xlsr_l6_cache.py xlsr [--no-app]
  python experts/P3/p3_v4/src/xlsr_l6_cache.py wavlm [--no-app]
  python experts/P3/p3_v4/src/xlsr_l6_cache.py selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import warnings

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), ".hf_cache"))
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), ".tmp_research", "torch_home"))

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
for p in (BASE, V2_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

L6_DIR = os.path.join(BASE, ".tmp_v6", "cache", "p3v4_l6")
OUT_CACHE = os.path.join(BASE, ".tmp_v6", "cache")
XLSR_REPO = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
WAVLM_REPO = "microsoft/wavlm-base-plus"
SR = 16000


def extract_l6_single(model, dev, x: np.ndarray) -> np.ndarray:
    """Chay CNN + tang 0..5 cua Gustking XLS-R (khong chay tang 6..23 -> nhanh gap 3x!) -> (T, 1024) fp16."""
    import torch
    x = np.asarray(x, np.float32)
    x = (x - x.mean()) / (x.std() + 1e-7)
    xt = torch.from_numpy(x).to(dev)[None]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        ef = model.feature_extractor(xt).transpose(1, 2)
        h, _ = model.feature_projection(ef)
        pos = model.encoder.pos_conv_embed(h)
        h = h + pos
        h = model.encoder.layer_norm(h) if hasattr(model.encoder, "layer_norm") and not getattr(model.config, "do_stable_layer_norm", False) else h
        for layer in model.encoder.layers[:6]:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
    return h[0].float().cpu().numpy().astype(np.float16)


def run_xlsr_l6(include_app: bool = True) -> None:
    import torch
    from transformers import Wav2Vec2Model
    from v6.product.tai_mo_hinh import MODELS
    from feats import read_wav
    import data_index as DI

    warnings.filterwarnings("ignore")
    os.makedirs(L6_DIR, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recs = DI.load_all_records(include_app=include_app)
    todo = [(i, r["wav"]) for i, r in sorted(recs.items()) if not r["is_long"] and not os.path.exists(os.path.join(L6_DIR, i + ".npy"))]
    print(f"xlsr L6 cache: {len(todo)} tep moi / {sum(not r['is_long'] for r in recs.values())} tep ngan · dev={dev}", flush=True)
    if not todo:
        return
    m = Wav2Vec2Model.from_pretrained(XLSR_REPO, revision=MODELS[XLSR_REPO]).eval().to(dev)
    t0 = time.time()
    for n, (rid, wp) in enumerate(todo):
        try:
            x = read_wav(wp)
            h6 = extract_l6_single(m, dev, x)
            np.save(os.path.join(L6_DIR, rid + ".npy"), h6)
        except Exception as ex:  # noqa: BLE001
            if n < 10:
                print(f"loi {rid}: {ex}", flush=True)
        if (n + 1) % 1000 == 0:
            print(f"  L6 {n + 1}/{len(todo)} · {time.time() - t0:.0f}s", flush=True)
    print(f"xong L6 {len(todo)} tep · {time.time() - t0:.0f}s")


def wavlm_contrast_pool(hs_layers: list[np.ndarray], e_db: np.ndarray) -> np.ndarray:
    """Tu danh sach (T, D) hidden states cua WavLM + nang luong khung e_db -> vector tuong phan lang/noi (ham thuan)."""
    T = min(len(e_db), min(len(h) for h in hs_layers))
    e = e_db[:T]
    lo = e <= np.quantile(e, 0.25)
    hi = e >= np.quantile(e, 0.70)
    if lo.sum() < 2:
        lo = np.ones(T, bool)
    if hi.sum() < 2:
        hi = np.ones(T, bool)
    parts = []
    for h in hs_layers:
        h = h[:T].astype(np.float32)
        ml, sl = h[lo].mean(0), h[lo].std(0)
        mh, sh = h[hi].mean(0), h[hi].std(0)
        # mean_all, std_all, mean_lo, std_lo, mean_hi - mean_lo (5 * D)
        parts.append(np.concatenate([h.mean(0), h.std(0), ml, sl, mh - ml]))
    return np.nan_to_num(np.concatenate(parts), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)


def run_wavlm(include_app: bool = True) -> None:
    import torch
    from transformers import WavLMModel
    from feats import read_wav
    import data_index as DI

    warnings.filterwarnings("ignore")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outp = os.path.join(OUT_CACHE, "p3v4_wavlm.pkl")
    old = pickle.load(open(outp, "rb")) if os.path.exists(outp) else {}
    recs = DI.load_all_records(include_app=include_app)
    todo = [(i, r["wav"]) for i, r in sorted(recs.items()) if not r["is_long"] and i not in old]
    print(f"wavlm-base-plus: {len(todo)} tep moi (da co {len(old)}) · dev={dev}", flush=True)
    if not todo:
        return
    m = WavLMModel.from_pretrained(WAVLM_REPO).eval().to(dev)
    t0 = time.time()
    layers_pick = (2, 5, 8, 12)  # 4 tang tu am hoc thap (L2) toi ngu nghia/nhieu (L12) -> 4 * 5 * 768 = 15360 -> hay 3 tang (2, 6, 12) = 11520
    layers_pick = (2, 6, 12)     # 3 * 5 * 768 = 11520-d fp16 (gon, nhanh, du moi tang!)
    for n, (rid, wp) in enumerate(todo):
        try:
            x = read_wav(wp)
            # Energy per 20 ms frame
            nf = max(1, (len(x) - 400) // 320 + 1)
            xp = np.pad(x, (0, max(0, nf * 320 + 400 - len(x))))
            idx = (np.arange(nf)[:, None] * 320) + np.arange(400)[None, :]
            e_db = 10.0 * np.log10((xp[idx] ** 2).mean(1) + 1e-12)
            xn = (x - x.mean()) / (x.std() + 1e-7)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                o = m(torch.from_numpy(xn).to(dev)[None], output_hidden_states=True)
                hs = [o.hidden_states[L][0].float().cpu().numpy() for L in layers_pick]
            old[rid] = wavlm_contrast_pool(hs, e_db)
        except Exception as ex:  # noqa: BLE001
            if n < 10:
                print(f"loi {rid}: {ex}", flush=True)
        if (n + 1) % 1000 == 0:
            print(f"  WavLM {n + 1}/{len(todo)} · {time.time() - t0:.0f}s", flush=True)
    pickle.dump(old, open(outp, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {outp} ({len(old)} tep, {time.time() - t0:.0f}s)")


def selftest() -> None:
    rng = np.random.default_rng(0)
    hs = [rng.normal(0, 1, (100, 16)).astype(np.float32) for _ in range(3)]
    e = rng.uniform(-50, -10, 100)
    v = wavlm_contrast_pool(hs, e)
    assert v.shape == (3 * 5 * 16,) and np.isfinite(v).all()
    print("xlsr_l6_cache selftest dat", v.shape)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("cmd", choices=["xlsr", "wavlm"])
        ap.add_argument("--no-app", action="store_true")
        a = ap.parse_args()
        if a.cmd == "xlsr":
            run_xlsr_l6(include_app=not a.no_app)
        else:
            run_wavlm(include_app=not a.no_app)
