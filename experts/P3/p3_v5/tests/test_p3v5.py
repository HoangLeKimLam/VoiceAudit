# -*- coding: utf-8 -*-
"""Kiem thu toan bo goi `experts/P3/p3_v5/` (hop dong H3, OOF/heads/thr, suy luan thuc CPU VI & EN, signs, verify, card.json lockbox).
CLI: python experts/P3/p3_v5/tests/test_p3v5.py"""
from __future__ import annotations

import importlib.util
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V5_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V5_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
for p in (BASE, os.path.join(P3_DIR, "p3_v2"), os.path.join(P3_DIR, "p3_v4", "src"), os.path.join(V5_DIR, "src"), V5_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402


def _load(name: str, path: str):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    # 1. Module selftests
    EG = _load("eg_t", os.path.join(V5_DIR, "src", "edge_guard.py"))
    EG.selftest()
    S5 = _load("s5_t", os.path.join(V5_DIR, "score.py"))
    S5.selftest()
    SG5 = _load("sg5_t", os.path.join(V5_DIR, "signs.py"))
    SG5.selftest()
    V5 = _load("v5_t", os.path.join(V5_DIR, "verify.py"))
    V5.selftest()

    # 2. H3 OOF / heads / thr contract checks
    C = os.path.join(BASE, ".tmp_v6", "cache")
    base_f = pickle.load(open(os.path.join(C, "boundary_oof_fuse1.pkl"), "rb"))
    base_h = pickle.load(open(os.path.join(C, "heads2_h2.pkl"), "rb"))
    oof = pickle.load(open(os.path.join(V5_DIR, "oof_p3v5.pkl"), "rb"))
    heads = pickle.load(open(os.path.join(V5_DIR, "heads_p3v5.pkl"), "rb"))
    thr = json.load(open(os.path.join(V5_DIR, "thr_p3v5.json"), encoding="utf-8"))

    assert set(oof) == set(base_f), f"oof id mismatch: {len(oof)} vs {len(base_f)}"
    assert set(heads) == set(base_h["ids"]), f"heads id mismatch: {len(heads)} vs {len(base_h['ids'])}"
    for k in ("A_sieu_chat", "B_can_bang", "C_nhay", "D_kham_nghiem"):
        assert k in thr and "vi" in thr[k] and "en" in thr[k]
    for i, a in list(oof.items())[:200]:
        assert a.dtype == np.float16 and a.shape == (len(base_f[i]), 2) and np.isfinite(a).all()
    for i, h in list(heads.items())[:200]:
        assert h.shape == (2,) and np.isfinite(h).all()

    # 3. Live end-to-end score() + signs() + verify() on 1 real VI and 1 real EN wav (CPU int8!)
    V4D = os.path.join(BASE, "data_labels", "realistic_v4")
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
        out = S5.score(wp, ctx, device="cpu", cpu_int8=True)
        assert set(out) == {"den", "voi", "nen", "giong"}
        assert np.isfinite(out["den"]).all() and np.isfinite(out["voi"]).all()
        assert 0.0 <= out["nen"] <= 1.0 and 0.0 <= out["giong"] <= 1.0
        sg_res = SG5.signs(wp, {"level2": "02_nen_toan_cuc", "kind": "global"}, {"lang": lg})
        assert len(sg_res) >= 2
        vf_res = V5.verify(wp, {"level2": "02_nen_toan_cuc", "kind": "global"}, {"lang": lg})
        assert vf_res["quyet_dinh"] in ("xac_nhan", "nghi_ngo", "bac")
        print(f"  live [{lg}] {rid}: max_den={out['den'].max():.3f} max_voi={out['voi'].max():.3f} nen={out['nen']:.3f} gio={out['giong']:.3f} verify={vf_res['quyet_dinh']}")

    # 4. Card & lockbox hygiene
    card_p = os.path.join(V5_DIR, "card.json")
    if os.path.exists(card_p):
        txt = open(card_p, encoding="utf-8").read().lower()
        for banned in ("resenh", "knnvc", "vieneu", "styletts2"):
            assert banned not in txt, f"lockbox tool '{banned}' found in card.json!"
    print("ALL test_p3v5 PASSED!")


if __name__ == "__main__":
    main()
