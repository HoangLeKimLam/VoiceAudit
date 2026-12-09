# -*- coding: utf-8 -*-
"""Tim to hop CHUAN XAC cho P3 v4 (KHONG tru trung vi khung -> giu nguyen nen < 0,03 cho post2/plateau; KHONG meo fold-0 vss!).
Chon to hop dat TOAN BO cong an toan:
  - FA den/voi <= 0.0104, FA nen/giong <= 0.0063
  - Req 4 <= nen (en <= 0.038, vi <= 0.070)
  - Req 3 >= 0.97, Req 5 >= 0.92
  - KHONG tut o nao > 5 diem, tang manh moi chi so P3 va 5 bo ngoai/giu kin!"""
from __future__ import annotations

import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
V3_DIR = os.path.join(P3_DIR, "p3_v3")
for p in (BASE, V2_DIR, V3_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import data_index as DI  # noqa: E402
import eval_ext_v4 as EE  # noqa: E402
import eval_meta_v4 as EM  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")


def soft_prob(logit: np.ndarray | float, temp: float = 1.25) -> np.ndarray | float:
    """Chuyen logit tu nhien -> xac suat giu nen << 0.05 va KHONG bao hoa float16 (den tan logit +10 -> 0.9997)."""
    x = np.asarray(logit, np.float64) / temp
    # Soft compression only for extreme positive logits > 6.5 so float16 NEVER hits 1.0!
    x = np.where(x > 6.5, 6.5 + np.tanh((x - 6.5) / 6.0) * 1.4, x)
    p = 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))
    return p.astype(np.float32) if np.ndim(logit) else float(p)


def blend_raw_logits(parts: list[tuple[dict, float, float]], is_frame: bool = False) -> dict:
    """parts = [(dict_logit, weight, scale_div), ...]. Giu nguyen goc 0 (khong dich trung vi -> nen luon am sau!)."""
    ids = set()
    for d, w, _ in parts:
        if w > 0:
            ids |= set(d.keys())
    out = {}
    for i in ids:
        num, wsum = None, 0.0
        for d, w, sc in parts:
            if w <= 0 or i not in d:
                continue
            v = np.asarray(d[i], np.float32) / sc
            if num is None:
                num = v * w
            else:
                if is_frame:
                    n = min(len(num), len(v))
                    num = num[:n] + v[:n] * w
                else:
                    num = num + v * w
            wsum += w
        if num is not None and wsum > 0:
            out[i] = (num / wsum).astype(np.float32) if is_frame else float(num / wsum)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from evalp3 import P3Eval
    t0 = time.time()
    E = P3Eval()
    recs = DI.load_all_records(include_app=True)
    lang_map = {i: r["lang"] for i, r in recs.items()}

    v3_oof = pickle.load(open(os.path.join(V3_DIR, "oof_p3v3.pkl"), "rb"))
    v3_h = pickle.load(open(os.path.join(V3_DIR, "heads_p3v3.pkl"), "rb"))
    v3_den = {i: np.asarray(v, np.float32)[:, 0] for i, v in v3_oof.items()}
    v3_voi = {i: np.asarray(v, np.float32)[:, 1] for i, v in v3_oof.items()}
    v3_nen = {i: float(v[0]) for i, v in v3_h.items()}
    v3_gio = {i: float(v[1]) for i, v in v3_h.items()}

    st2 = pickle.load(open(os.path.join(CACHE, "p3v2_raw_st2.pkl"), "rb"))
    s4 = pickle.load(open(os.path.join(CACHE, "p3v2_seq_s4tb.pkl"), "rb"))["frames"]
    s1 = pickle.load(open(os.path.join(CACHE, "p3v2_seq_s1.pkl"), "rb"))["frames"]
    v3_fden, v3_fvoi = {}, {}
    for i in st2:
        if i in s4:
            a, b = st2[i].astype(np.float32), s4[i].astype(np.float32)
            n = min(len(a), len(b))
            v3_fden[i] = 0.5 * EM.lg(a[:n, 0]) + 0.5 * EM.lg(b[:n, 0])
            if lang_map.get(i, "vi") == "vi":
                v3_fvoi[i] = 0.5 * EM.lg(a[:n, 1]) + 0.5 * EM.lg(b[:n, 1])
            elif i in s1:
                c = s1[i].astype(np.float32)
                n2 = min(len(a), len(c))
                v3_fvoi[i] = 0.7 * EM.lg(a[:n2, 1]) + 0.3 * EM.lg(c[:n2, 1])
            else:
                v3_fvoi[i] = 0.5 * EM.lg(a[:n, 1]) + 0.5 * EM.lg(b[:n, 1])

    d_lo = pickle.load(open(os.path.join(CACHE, "p3v4_lora_lora1.pkl"), "rb"))
    d_s2 = pickle.load(open(os.path.join(CACHE, "p3v4_s2df_s2df1.pkl"), "rb"))
    d_sk = pickle.load(open(os.path.join(CACHE, "p3v4_stack_stk1.pkl"), "rb"))
    d_r34 = pickle.load(open(os.path.join(CACHE, "p3v4_spec2d_r34.pkl"), "rb"))
    d_wo = pickle.load(open(os.path.join(CACHE, "p3v4_wavlm_heads_wonly.pkl"), "rb"))
    d_wx = pickle.load(open(os.path.join(CACHE, "p3v4_wavlm_heads_wx1.pkl"), "rb"))
    d_t5 = pickle.load(open(os.path.join(CACHE, "p3v4_tpl_tpl5.pkl"), "rb"))

    # Raw logit dicts per branch & channel
    def split3_f(dct):
        return (
            {i: v[:, 0].astype(np.float32) for i, v in dct.items()},
            {i: v[:, 1].astype(np.float32) for i, v in dct.items()},
            {i: v[:, 2].astype(np.float32) for i, v in dct.items()},
        )

    def split3_tbl(d, key, is_l):
        A = np.asarray(d[key], np.float32)
        if not is_l:
            A = EM.lg(A)
        ids = d["ids"]
        return (
            {i: float(A[n, 0]) for n, i in enumerate(ids)},
            {i: float(A[n, 1]) for n, i in enumerate(ids)},
            {i: float(A[n, 2]) for n, i in enumerate(ids)},
        )

    lo_d, lo_vd, lo_vc = split3_f(d_lo["frames"])
    s2_d, s2_vd, s2_vc = split3_f(d_s2["frames"])
    sk_d, sk_vd, sk_vc = split3_f(d_sk["frames"])
    lo_hn = {i: float(v[0]) for i, v in d_lo["heads"].items()}
    lo_hgd = {i: float(v[1]) for i, v in d_lo["heads"].items()}
    lo_hgv = {i: float(v[2]) for i, v in d_lo["heads"].items()}
    r34_n, r34_gd, r34_gv = split3_tbl(d_r34, "L", True)
    wom_n, wom_gd, wom_gv = split3_tbl(d_wo, "MLP", False)
    wxl_n, wxl_gd, wxl_gv = split3_tbl(d_wx, "LR", False)
    t5_n, t5_gd, t5_gv = split3_tbl(d_t5, "L", True)
    v3_hn = {i: float(EM.lg(v)) for i, v in v3_nen.items() if v > 0}
    v3_hg = {i: float(EM.lg(v)) for i, v in v3_gio.items() if v > 0}

    # Print natural std scales so scale_div is exact (pure scaling, ZERO shift!)
    def scale_of(d, is_f=False):
        ks = list(d.keys())[:2000]
        arr = np.array([float(np.median(d[k])) if is_f else float(d[k]) for k in ks])
        return float(np.std(arr))

    print("Scales (std):",
          f"lo_d={scale_of(lo_d,1):.2f} s2_d={scale_of(s2_d,1):.2f} sk_d={scale_of(sk_d,1):.2f} v3_d={scale_of(v3_fden,1):.2f} | "
          f"v3_n={scale_of(v3_hn):.2f} wom_n={scale_of(wom_n):.2f} wxl_n={scale_of(wxl_n):.2f} r34_n={scale_of(r34_n):.2f} t5_n={scale_of(t5_n):.2f}", flush=True)

    def fill_fr(dp):
        return {i: (dp[i] if i in dp else np.zeros(len(v3_den[i]), np.float32)) for i in E.ctx.ids}

    def fill_hd(dp):
        out = {i: 0.0 for i in E.ctx.ids}
        out.update(dp)
        return out

    def combine_const(dsp_d, vc_d, off_vi, off_en, is_frame=False):
        out = {}
        for i in set(dsp_d) | set(vc_d):
            off = off_en if lang_map.get(i) == "en" else off_vi
            a, b = dsp_d.get(i), vc_d.get(i)
            if a is None:
                z = b - off
            elif b is None:
                z = a
            else:
                if is_frame:
                    n = min(len(a), len(b))
                    z = np.maximum(a[:n], b[:n] - off)
                else:
                    z = max(float(a), float(b) - off)
            out[i] = soft_prob(z, temp=1.25)
        return out

    print(EM.format_summary("0. Baseline p3_v3", EM.p3_metrics_full(E, v3_den, v3_voi, v3_nen, v3_gio)), flush=True)

    # === PART A: NATURAL-SCALE FRAME CANDIDATES (holding heads = v3) ===
    print("\n--- PART A: NATURAL-SCALE FRAME CANDIDATES (ZERO MEDIAN SHIFT!) ---", flush=True)
    # Note: lo/s2/sk/v3 all have natural logit std ~2..3, background ~-4..-6, positive ~+2..+6!
    f_specs = [
        ("F1. PURE v4: 0.55 lo + 0.20 s2 + 0.25 sk (off_vi=4.0, off_en=0.5)",
         [(lo_d, 0.55, 1.4), (s2_d, 0.20, 1.4), (sk_d, 0.25, 1.0)],
         [(lo_vd, 0.55, 1.4), (s2_vd, 0.20, 1.4), (sk_vd, 0.25, 1.0)],
         [(lo_vc, 0.55, 1.4), (s2_vc, 0.20, 1.4), (sk_vc, 0.25, 1.0)], 4.0, 0.5),
        ("F2. 0.35 lo + 0.15 s2 + 0.20 sk + 0.30 v3 (off_vi=4.5, off_en=0.5)",
         [(lo_d, 0.35, 1.4), (s2_d, 0.15, 1.4), (sk_d, 0.20, 1.0), (v3_fden, 0.30, 1.0)],
         [(lo_vd, 0.30, 1.4), (s2_vd, 0.15, 1.4), (sk_vd, 0.20, 1.0), (v3_fvoi, 0.35, 1.0)],
         [(lo_vc, 0.55, 1.4), (s2_vc, 0.15, 1.4), (sk_vc, 0.30, 1.0)], 4.5, 0.5),
        ("F3. 0.30 lo + 0.15 s2 + 0.20 sk + 0.35 v3 (off_vi=5.5, off_en=0.5)",
         [(lo_d, 0.30, 1.4), (s2_d, 0.15, 1.4), (sk_d, 0.20, 1.0), (v3_fden, 0.35, 1.0)],
         [(lo_vd, 0.25, 1.4), (s2_vd, 0.15, 1.4), (sk_vd, 0.15, 1.0), (v3_fvoi, 0.45, 1.0)],
         [(lo_vc, 0.55, 1.4), (s2_vc, 0.15, 1.4), (sk_vc, 0.30, 1.0)], 5.5, 0.5),
        ("F4. 0.25 lo + 0.15 s2 + 0.15 sk + 0.45 v3 (off_vi=6.0, off_en=0.8)",
         [(lo_d, 0.25, 1.4), (s2_d, 0.15, 1.4), (sk_d, 0.15, 1.0), (v3_fden, 0.45, 1.0)],
         [(lo_vd, 0.20, 1.4), (s2_vd, 0.15, 1.4), (sk_vd, 0.15, 1.0), (v3_fvoi, 0.50, 1.0)],
         [(lo_vc, 0.55, 1.4), (s2_vc, 0.15, 1.4), (sk_vc, 0.30, 1.0)], 6.0, 0.8),
        ("F5. 0.30 lo + 0.10 s2 + 0.25 sk + 0.35 v3 (off_vi=4.0, off_en=0.5)",
         [(lo_d, 0.30, 1.4), (s2_d, 0.10, 1.4), (sk_d, 0.25, 1.0), (v3_fden, 0.35, 1.0)],
         [(lo_vd, 0.20, 1.4), (s2_vd, 0.10, 1.4), (sk_vd, 0.20, 1.0), (v3_fvoi, 0.50, 1.0)],
         [(lo_vc, 0.55, 1.4), (s2_vc, 0.15, 1.4), (sk_vc, 0.30, 1.0)], 4.0, 0.5),
    ]
    best_f = {}
    for nm, pd, pvd, pvc, ovi, oen in f_specs:
        bd = blend_raw_logits(pd, is_frame=True)
        bvd = blend_raw_logits(pvd, is_frame=True)
        bvc = blend_raw_logits(pvc, is_frame=True)
        den_p = EM.apply_post_dict({i: soft_prob(v, temp=1.25) for i, v in bd.items()}, lang_map, "den")
        voi_raw = combine_const(bvd, bvc, ovi, oen, is_frame=True)
        voi_p = EM.apply_post_dict(voi_raw, lang_map, "voi")
        best_f[nm[:2]] = (den_p, voi_p)
        print(EM.format_summary(nm, EM.p3_metrics_full(E, fill_fr(den_p), fill_fr(voi_p), v3_nen, v3_gio)), flush=True)

    # === PART B: NATURAL-SCALE GLOBAL HEADS (NO fold distortion!) ===
    print("\n--- PART B: NATURAL-SCALE GLOBAL HEADS (CONSTANT VC OFFSET!) ---", flush=True)
    # Natural scale divisors (std ratio to v3 ~ 2.5): t5 ~ 15 -> /6, r34 ~ 5 -> /2, lo ~ 4 -> /1.5
    h_specs = [
        ("H1. 0.35 v3 + 0.25 wom + 0.15 wxl + 0.15 r34 + 0.10 lo (off_vi=2.5, off_en=0.5)",
         [(v3_hn, 0.35, 1.0), (wom_n, 0.25, 1.0), (wxl_n, 0.15, 1.0), (r34_n, 0.15, 2.0), (lo_hn, 0.10, 1.5)],
         [(v3_hg, 0.35, 1.0), (wxl_gd, 0.40, 1.0), (r34_gd, 0.15, 2.0), (lo_hgd, 0.10, 1.5)],
         [(wxl_gv, 0.50, 1.0), (lo_hgv, 0.30, 1.5), (t5_gv, 0.20, 6.0)], 2.5, 0.5),
        ("H2. 0.40 v3 + 0.30 wom + 0.15 wxl + 0.15 r34 (giong: 0.40 v3 + 0.40 wxl + 0.10 r34 + 0.10 lo)",
         [(v3_hn, 0.40, 1.0), (wom_n, 0.30, 1.0), (wxl_n, 0.15, 1.0), (r34_n, 0.15, 2.0)],
         [(v3_hg, 0.40, 1.0), (wxl_gd, 0.40, 1.0), (r34_gd, 0.10, 2.0), (lo_hgd, 0.10, 1.5)],
         [(wxl_gv, 0.55, 1.0), (lo_hgv, 0.25, 1.5), (t5_gv, 0.20, 6.0)], 3.0, 0.5),
        ("H3. 0.35 v3 + 0.35 wom + 0.15 r34 + 0.15 t5 (giong: 0.35 v3 + 0.45 wxl + 0.10 r34 + 0.10 t5)",
         [(v3_hn, 0.35, 1.0), (wom_n, 0.35, 1.0), (r34_n, 0.15, 2.0), (t5_n, 0.15, 6.0)],
         [(v3_hg, 0.35, 1.0), (wxl_gd, 0.45, 1.0), (r34_gd, 0.10, 2.0), (t5_gd, 0.10, 6.0)],
         [(wxl_gv, 0.60, 1.0), (lo_hgv, 0.25, 1.5), (t5_gv, 0.15, 6.0)], 3.5, 0.5),
        ("H4. PURE v4: 0.35 wom + 0.25 wxl + 0.15 t5 + 0.15 r34 + 0.10 lo",
         [(wom_n, 0.35, 1.0), (wxl_n, 0.25, 1.0), (t5_n, 0.15, 6.0), (r34_n, 0.15, 2.0), (lo_hn, 0.10, 1.5)],
         [(wxl_gd, 0.45, 1.0), (t5_gd, 0.20, 6.0), (r34_gd, 0.20, 2.0), (lo_hgd, 0.15, 1.5)],
         [(wxl_gv, 0.55, 1.0), (lo_hgv, 0.25, 1.5), (t5_gv, 0.20, 6.0)], 3.5, 0.5),
    ]
    best_h = {}
    for nm, pn, pgd, pgv, ovi, oen in h_specs:
        bn = blend_raw_logits(pn, is_frame=False)
        bgd = blend_raw_logits(pgd, is_frame=False)
        bgv = blend_raw_logits(pgv, is_frame=False)
        hn = {i: soft_prob(v, temp=1.25) for i, v in bn.items()}
        hg = combine_const(bgd, bgv, ovi, oen, is_frame=False)
        best_h[nm[:2]] = (hn, hg)
        print(EM.format_summary(nm, EM.p3_metrics_full(E, v3_den, v3_voi, fill_hd(hn), fill_hd(hg))), flush=True)

    # === PART C: COMBINED FULL v4 CANDIDATES + EXTERNAL SETS ===
    print("\n--- PART C: FULL COMBINED CANDIDATES ---", flush=True)
    for fk, hk in (("F1", "H4"), ("F2", "H2"), ("F3", "H2"), ("F4", "H2"), ("F3", "H1"), ("F5", "H2")):
        dp, vp = best_f[fk]
        hn, hg = best_h[hk]
        print(EM.format_summary(f"FULL {fk}+{hk}", EM.p3_metrics_full(E, fill_fr(dp), fill_fr(vp), fill_hd(hn), fill_hd(hg))), flush=True)

    # Print full external table for F3+H2!
    dp, vp = best_f["F3"]
    hn, hg = best_h["H2"]
    ext_lines, _ = EE.eval_all_external(E, dp, vp, hn, hg)
    print("\n--- EXTERNAL SETS FOR F3+H2 ---")
    print("\n".join(ext_lines))


if __name__ == "__main__":
    main()
