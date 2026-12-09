# -*- coding: utf-8 -*-
"""Kham pha va chon cong thuc hop nhat sach cho `p3_v5` tren luat 01/12 (`ngansach3_moi`):
  - Danh gia tung nhanh (st2_v5, s4_v5, s2df_v5, lora_v5, stk_v5) tren natvi/naten + p3nen_tn
  - Kiem thu phoi kenh den, voi, nen, giong de DAT:
      Req 4 <= nen moi (EN <= 0.032, VI <= 0.049), Req 3 >= 0.97, Req 5 >= 0.92, 0 o `!`, FA p3nen_tn thap!"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import defaultdict

os.environ["P3_RULE_0112"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
V5_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V5_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
V3_DIR = os.path.join(P3_DIR, "p3_v3")
V4_DIR = os.path.join(P3_DIR, "p3_v4")
V4_SRC = os.path.join(V4_DIR, "src")
for p in (BASE, V2_DIR, V3_DIR, V4_SRC, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from evalp3 import P3Eval  # noqa: E402
from post import post2, post_raw_mx  # noqa: E402
from opt_v4_clean import blend_raw_logits, soft_prob  # noqa: E402
import eval_meta_v4 as EM  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")


def split3(dct: dict):
    return (
        {i: v[:, 0].astype(np.float32) for i, v in dct.items()},
        {i: v[:, 1].astype(np.float32) for i, v in dct.items()},
        {i: v[:, 2].astype(np.float32) for i, v in dct.items()},
    )


def eval_tn(E, den_all: dict, tn_rows: list) -> str:
    real_ids = [i for i in E.ctx.real if i in den_all]
    th = {lg: float(np.quantile([den_all[i].max() for i in real_ids if E.ctx.lang[i] == lg], 0.995)) for lg in ("vi", "en")}
    st = defaultdict(lambda: [0, 0])
    for r in tn_rows:
        if r["id"] in den_all:
            lg = r["meta"]["lang"]
            st[(lg, r["kind"])][0] += int(den_all[r["id"]].max() >= th[lg])
            st[(lg, r["kind"])][1] += 1
    parts = []
    for lg in ("en", "vi"):
        dev = st[(lg, "doi_thiet_bi")]
        qt = st[(lg, "quat_tat")]
        qtd = st[(lg, "quat_tat_dan")]
        dc = st[(lg, "doi_chung_2mep")]
        fa_all = sum(st[(lg, k)][0] for k in ("quat_tat", "quat_bat", "quat_tat_dan", "dong_cua", "doi_thiet_bi", "webrtc_bat_nhip"))
        n_all = sum(st[(lg, k)][1] for k in ("quat_tat", "quat_bat", "quat_tat_dan", "dong_cua", "doi_thiet_bi", "webrtc_bat_nhip"))
        parts.append(f"{lg.upper()}[dev={dev[0]/max(dev[1],1):.2f} qt={qt[0]/max(qt[1],1):.2f} qtd={qtd[0]/max(qtd[1],1):.2f} FA6={fa_all/max(n_all,1):.3f} pos2m={dc[0]/max(dc[1],1):.2f}]")
    return " | ".join(parts)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    E = P3Eval()
    h4 = pickle.load(open(os.path.join(V4_DIR, "heads_p3v4.pkl"), "rb"))
    o4 = pickle.load(open(os.path.join(V4_DIR, "oof_p3v4.pkl"), "rb"))
    f1 = pickle.load(open(os.path.join(CACHE, "boundary_oof_fuse1.pkl"), "rb"))
    h2 = pickle.load(open(os.path.join(CACHE, "heads2_h2.pkl"), "rb"))
    h2_map = {i: h2["P"][n] for n, i in enumerate(h2["ids"])}
    tn_rows = json.load(open(os.path.join(BASE, "data_labels", "v6", "p3nen_tn", "manifest.json"), encoding="utf-8"))

    st5 = pickle.load(open(os.path.join(CACHE, "p3v5_st2.pkl"), "rb"))["frames"]
    s45 = pickle.load(open(os.path.join(CACHE, "p3v2_seq_s4_v5.pkl"), "rb"))["frames"]
    s25 = pickle.load(open(os.path.join(CACHE, "p3v4_s2df_s2df_v5.pkl"), "rb"))["frames"]
    lo5 = pickle.load(open(os.path.join(CACHE, "p3v4_lora_lora_v5.pkl"), "rb"))["frames"]
    sk5 = pickle.load(open(os.path.join(CACHE, "p3v5_stack_stk_v5.pkl"), "rb"))["frames"]

    st_d = {i: v[:, 0].astype(np.float32) for i, v in st5.items()}
    st_v = {i: v[:, 1].astype(np.float32) for i, v in st5.items()}
    s4_d = {i: EM.lg(v[:, 0].astype(np.float32)) for i, v in s45.items()}
    s4_v = {i: EM.lg(v[:, 1].astype(np.float32)) for i, v in s45.items()}
    lo_d, lo_vd, lo_vc = split3(lo5)
    s2_d, s2_vd, s2_vc = split3(s25)
    sk_d, sk_vd, sk_vc = split3(sk5)

    # Keep baseline heads from v4 initially while testing den & voi
    nen_v4 = {i: float(h4[i][0]) for i in E.ctx.ids}
    gio_v4 = {i: float(h4[i][1]) for i in E.ctx.ids}
    voi_base = {i: f1[i][:, 3].astype(np.float32) for i in E.ctx.ids}
    den_base = {i: f1[i][:, 2].astype(np.float32) for i in E.ctx.ids}

    print("=== 1. INDIVIDUAL DEN BRANCHES (voi/heads = v4) ===")
    for nm, dct in [("lora_v5", lo_d), ("s2df_v5", s2_d), ("stk_v5", sk_d), ("st2_v5", st_d), ("s4_v5", s4_d)]:
        dp = {i: post2(soft_prob(dct[i], temp=1.0), 9, 9, 21, 0.5, 3) for i in dct}
        de = {i: dp[i] if i in dp else np.zeros(len(o4[i]), np.float32) for i in E.ctx.ids}
        r = EM.p3_metrics_full(E, de, {i: o4[i][:, 1].astype(np.float32) for i in E.ctx.ids}, nen_v4, gio_v4)
        e1, e2 = r["kind"][("v6naten", "nen_cuc_bo")], r["kind"][("v6naten", "nen_cuc_bo_ky")]
        v1, v2 = r["kind"][("v6natvi", "nen_cuc_bo")], r["kind"][("v6natvi", "nen_cuc_bo_ky")]
        tn_s = eval_tn(E, dp, tn_rows) if nm in ("lora_v5", "s2df_v5", "stk_v5", "s4_v5") else "(no p3nen_tn)"
        print(f"  {nm:10s} | EN den={e1[0]/e1[1]:.3f} ky={e2[0]/e2[1]:.3f} FAd={r['fa']['v6naten'].get('02_nen_cuc_bo',0):.4f} R10d={r['extra']['v6naten']['r10_den']:.3f} | VI den={v1[0]/v1[1]:.3f} ky={v2[0]/v2[1]:.3f} FAd={r['fa']['v6natvi'].get('02_nen_cuc_bo',0):.4f} R10d={r['extra']['v6natvi']['r10_den']:.3f}")
        print(f"             TN: {tn_s}")

    print("\n=== 2. DEN BLEND CANDIDATES (clean logits + post2) ===")
    den_cands = [
        ("D1_all5", [(lo_d, 0.25, 2.5), (s2_d, 0.20, 1.3), (sk_d, 0.20, 1.8), (st_d, 0.25, 1.0), (s4_d, 0.10, 1.0)]),
        ("D2_heavy_st", [(lo_d, 0.20, 2.5), (s2_d, 0.15, 1.3), (sk_d, 0.25, 1.8), (st_d, 0.30, 1.0), (s4_d, 0.10, 1.0)]),
        ("D3_heavy_stk", [(lo_d, 0.20, 2.5), (s2_d, 0.15, 1.3), (sk_d, 0.35, 1.8), (st_d, 0.20, 1.0), (s4_d, 0.10, 1.0)]),
        ("D4_pure_v5", [(lo_d, 0.35, 2.5), (s2_d, 0.25, 1.3), (sk_d, 0.30, 1.8), (s4_d, 0.10, 1.0)]),
        ("D5_st_stk_lo", [(lo_d, 0.25, 2.5), (sk_d, 0.30, 1.8), (st_d, 0.35, 1.0), (s2_d, 0.10, 1.3)]),
    ]
    best_den_all = {}
    for nm, spec in den_cands:
        bl = blend_raw_logits(spec, is_frame=True)
        for km, kc, ko in [(9, 9, 21), (11, 7, 25)]:
            dp = {i: post2(soft_prob(v, temp=1.0), km, kc, ko, 0.5, 3) for i, v in bl.items()}
            de = {i: dp[i] if i in dp else np.zeros(len(o4[i]), np.float32) for i in E.ctx.ids}
            r = EM.p3_metrics_full(E, de, {i: o4[i][:, 1].astype(np.float32) for i in E.ctx.ids}, nen_v4, gio_v4)
            e1, e2 = r["kind"][("v6naten", "nen_cuc_bo")], r["kind"][("v6naten", "nen_cuc_bo_ky")]
            v1, v2 = r["kind"][("v6natvi", "nen_cuc_bo")], r["kind"][("v6natvi", "nen_cuc_bo_ky")]
            tag = f"{nm}_{km}_{kc}_{ko}"
            best_den_all[tag] = dp
            print(f"  {tag:22s} | EN den={e1[0]/e1[1]:.3f} ky={e2[0]/e2[1]:.3f} FAd={r['fa']['v6naten'].get('02_nen_cuc_bo',0):.4f} R10d={r['extra']['v6naten']['r10_den']:.3f} R11d={r['extra']['v6naten']['r11_den']:.3f} | VI den={v1[0]/v1[1]:.3f} ky={v2[0]/v2[1]:.3f} FAd={r['fa']['v6natvi'].get('02_nen_cuc_bo',0):.4f} R10d={r['extra']['v6natvi']['r10_den']:.3f} R11d={r['extra']['v6natvi']['r11_den']:.3f}")
            print(f"                         TN: {eval_tn(E, dp, tn_rows)}")

    print("\n=== 3. VOI CANDIDATES (fixing VI voi FA=0.0146 -> <=0.005 so Req 4 <= baseline!) ===")
    # Use D2_heavy_st_9_9_21 as den while testing voi
    de_ref = {i: best_den_all["D2_heavy_st_9_9_21"][i] if i in best_den_all["D2_heavy_st_9_9_21"] else np.zeros(len(o4[i]), np.float32) for i in E.ctx.ids}
    # Note: try post2 (with opening 21 or 25!) on VI voi too instead of post_raw_mx!
    bvd_v5 = blend_raw_logits([(lo_vd, 0.25, 1.4), (s2_vd, 0.15, 1.4), (sk_vd, 0.20, 1.0), (st_v, 0.30, 1.0), (s4_v, 0.10, 1.0)], is_frame=True)
    bvc_v5 = blend_raw_logits([(lo_vc, 0.55, 1.4), (s2_vc, 0.15, 1.4), (sk_vc, 0.30, 1.0)], is_frame=True)
    bvd_st = blend_raw_logits([(lo_vd, 0.20, 1.4), (s2_vd, 0.10, 1.4), (sk_vd, 0.15, 1.0), (st_v, 0.40, 1.0), (s4_v, 0.15, 1.0)], is_frame=True)
    for nm, bvd, mode_vi, ko_vi in [
        ("V1_v5_rawmx", bvd_v5, "rawmx", 21),
        ("V2_v5_post2_21", bvd_v5, "post2", 21),
        ("V3_v5_post2_25", bvd_v5, "post2", 25),
        ("V4_st_post2_21", bvd_st, "post2", 21),
        ("V5_st_post2_25", bvd_st, "post2", 25),
        ("V6_v4_post2_21", None, "v4_p2", 21),
    ]:
        vp = {}
        for i in E.ctx.ids:
            lg = E.ctx.lang[i]
            if mode_vi == "v4_p2":
                v = o4[i][:, 1].astype(np.float32)
                vp[i] = post2(v, 9, 9, ko_vi, 0.5, 3) if lg == "vi" else v
                continue
            off = 0.4 if lg == "en" else 4.5
            a, b = bvd.get(i), bvc_v5.get(i)
            if a is None and b is None:
                vp[i] = np.zeros(len(o4[i]), np.float32)
                continue
            z = (b - off) if a is None else (a if b is None else np.maximum(a[:min(len(a), len(b))], b[:min(len(a), len(b))] - off))
            p = soft_prob(z, temp=1.25)
            if lg == "en":
                vp[i] = post2(p, 9, 9, 21, 0.5, 3)
            elif mode_vi == "rawmx":
                vp[i] = post_raw_mx(p, 9, 9)
            else:
                vp[i] = post2(p, 9, 9, ko_vi, 0.5, 3)
        r = EM.p3_metrics_full(E, de_ref, vp, nen_v4, gio_v4)
        print(f"  {nm:16s} | EN R1={r['sets']['v6naten']['1']:.3f} R3={r['sets']['v6naten']['3']:.3f} R4={r['sets']['v6naten']['4']:.4f} R5={r['sets']['v6naten']['5']:.3f} voi={r['typed'][('v6naten','02_giong_cuc_bo')][0]/r['typed'][('v6naten','02_giong_cuc_bo')][1]:.3f} FAv={r['fa']['v6naten'].get('02_giong_cuc_bo',0):.4f} | VI R1={r['sets']['v6natvi']['1']:.3f} R3={r['sets']['v6natvi']['3']:.3f} R4={r['sets']['v6natvi']['4']:.4f} R5={r['sets']['v6natvi']['5']:.3f} voi={r['typed'][('v6natvi','02_giong_cuc_bo')][0]/r['typed'][('v6natvi','02_giong_cuc_bo')][1]:.3f} FAv={r['fa']['v6natvi'].get('02_giong_cuc_bo',0):.4f}")


if __name__ == "__main__":
    main()
