# -*- coding: utf-8 -*-
"""Kiem thu hop dong & tich hop P3 v4 (`test_p3v4.py`).
CLI: python experts/P3/p3_v4/tests/test_p3v4.py"""
from __future__ import annotations

import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
SRC = os.path.join(V4_DIR, "src")
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
for p in (BASE, V4_DIR, SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")

    # 1. Pure unit selftests of every module
    import importlib.util
    def _load(name, path):
        sp = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return m

    import data_index as DI
    import eval_meta_v4 as EM
    import frame_stack_v4 as FS
    import rich_physics as RP
    S4 = _load("p3v4_score_test", os.path.join(V4_DIR, "score.py"))
    SG4 = _load("p3v4_signs_test", os.path.join(V4_DIR, "signs.py"))
    V4 = _load("p3v4_verify_test", os.path.join(V4_DIR, "verify.py"))
    import spec2d_frame as S2F
    import spec2d_global as S2G
    import toppush_linear as TPL
    import wavlm_heads as WH
    import xlsr_l6_cache as XC
    import xlsr_lora as XL

    for mod in (DI, EM, FS, RP, S4, SG4, S2F, S2G, TPL, V4, WH, XC, XL):
        mod.selftest()

    # 2. Contract H3 checks on oof_p3v4.pkl, heads_p3v4.pkl, thr_p3v4.json, card.json
    oof_p = os.path.join(V4_DIR, "oof_p3v4.pkl")
    heads_p = os.path.join(V4_DIR, "heads_p3v4.pkl")
    thr_p = os.path.join(V4_DIR, "thr_p3v4.json")
    assert os.path.exists(oof_p) and os.path.exists(heads_p) and os.path.exists(thr_p)
    oof = pickle.load(open(oof_p, "rb"))
    heads = pickle.load(open(heads_p, "rb"))
    base_f = pickle.load(open(os.path.join(BASE, ".tmp_v6", "cache", "boundary_oof_fuse1.pkl"), "rb"))
    base_h = pickle.load(open(os.path.join(BASE, ".tmp_v6", "cache", "heads2_h2.pkl"), "rb"))
    assert len(oof) == len(base_f), f"oof count {len(oof)} != {len(base_f)}"
    assert len(heads) == len(base_h["ids"]), f"heads count {len(heads)} != {len(base_h['ids'])}"
    for k in list(oof)[:50]:
        arr = oof[k]
        assert arr.ndim == 2 and arr.shape[1] == 2 and arr.dtype == np.float16
        assert np.isfinite(arr).all() and 0.0 <= float(arr.min()) and float(arr.max()) <= 1.0
    for k in list(heads)[:50]:
        v = heads[k]
        assert v.shape == (2,) and np.isfinite(v).all() and 0.0 <= float(v.min()) and float(v.max()) <= 1.0
    thr = json.load(open(thr_p, encoding="utf-8"))
    for op in ("A_sieu_chat", "B_can_bang", "C_nhay", "D_kham_nghiem"):
        for lg in ("vi", "en"):
            for ch in ("den", "voi", "nen", "giong"):
                val = thr[op][lg][ch]
                assert 0.0 < val < 1.0, (op, lg, ch, val)

    # 3. Live end-to-end score() + signs() + verify() on 1 real VI and 1 real EN wav!
    V4D = os.path.join(BASE, "data_labels", "realistic_v4")
    C = os.path.join(BASE, ".tmp_v6", "cache")
    h2_idx = {i: n for n, i in enumerate(base_h["ids"])}
    for st, lg in (("natvi", "vi"), ("naten", "en")):
        man = json.load(open(os.path.join(BASE, "data_labels", "v6", st, "manifest.json"), encoding="utf-8"))
        pick = next(r for r in man if r["cfg"] == "goc" and r["id"] in base_f and os.path.exists(os.path.normpath(os.path.join(V4D, r["wav"]))))
        wp = os.path.normpath(os.path.join(V4D, pick["wav"]))
        rid = pick["id"]
        ctx = {
            "lang": lg,
            "z": np.load(os.path.join(V4D, "xlsr_frames", rid + ".npy")),
            "pooled": np.load(os.path.join(V4D, "xlsr_pooled", rid + ".npy")),
            "fuse1": base_f[rid],
            "h2": base_h["P"][h2_idx[rid]],
        }
        l6p = os.path.join(C, "p3v4_l6", rid + ".npy")
        if os.path.exists(l6p):
            ctx["h6"] = np.load(l6p)
        out = S4.score(wp, ctx, device="cpu", cpu_int8=True)
        assert set(out) == {"den", "voi", "nen", "giong"}
        assert np.isfinite(out["den"]).all() and np.isfinite(out["voi"]).all()
        assert 0.0 <= out["nen"] <= 1.0 and 0.0 <= out["giong"] <= 1.0
        sg_res = SG4.signs(wp, {"level2": "02_nen_toan_cuc", "kind": "global"}, {"lang": lg})
        assert len(sg_res) >= 2
        vf_res = V4.verify(wp, {"level2": "02_nen_toan_cuc", "kind": "global"}, {"lang": lg})
        assert vf_res["quyet_dinh"] in ("xac_nhan", "nghi_ngo", "bac")
        print(f"  live [{lg}] {rid}: max_den={out['den'].max():.3f} max_voi={out['voi'].max():.3f} nen={out['nen']:.3f} gio={out['giong']:.3f} verify={vf_res['quyet_dinh']}")

    # 4. Card & lockbox hygiene check
    card_p = os.path.join(V4_DIR, "card.json")
    if os.path.exists(card_p):
        txt = open(card_p, encoding="utf-8").read().lower()
        for banned in ("resenh", "knnvc", "vieneu", "styletts2"):
            assert banned not in txt, f"lockbox tool '{banned}' found in card.json!"
    print("ALL test_p3v4 PASSED!")


if __name__ == "__main__":
    main()
