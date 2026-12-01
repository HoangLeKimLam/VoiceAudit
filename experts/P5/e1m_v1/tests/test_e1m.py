# -*- coding: utf-8 -*-
"""P5 · e1m_v1 — kiem goi:  python experts/P5/e1m_v1/tests/test_e1m.py   -> in 'dat' neu qua het.
  1. OOF (H3) du id natvi / naten goc, (T, 1) float16, dung do dai khung; dau {"ids", "P": (N, 1)}
  2. hau xu ly score.from_prob tren diem khung E1 tho == OOF cua goi (OOF va trien khai cung mot phep)
  3. signs: >= 2 dau hieu co so, phan vi trong [0, 100], vung giong may ro rang > tep phang
  4. score(): neu da co weights/frame_hgb.pkl -> (T,) trong [0, 1] cho mot tep that"""
import os
import pickle
import sys

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(PKG)))
sys.path.insert(0, BASE)
sys.path.insert(0, PKG)
import numpy as np  # noqa: E402

import score as S  # noqa: E402
import signs as G  # noqa: E402
from v6.boundary import detect as D  # noqa: E402

NAT = ("v6natvi", "v6naten")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    items = D.load_items()
    oof = pickle.load(open(os.path.join(PKG, "oof_e1m.pkl"), "rb"))
    h = pickle.load(open(os.path.join(PKG, "heads_e1m.pkl"), "rb"))
    need = [i for i, it in items.items() if it["set"] in NAT and it["cfg"] == "goc"]
    miss = [i for i in need if i not in oof]
    assert not miss, f"OOF thieu {len(miss)} id natvi / naten goc, vd {miss[:3]}"
    rng = np.random.default_rng(0)
    for i in rng.choice(need, 20, replace=False):
        a = oof[i]
        T = len(np.load(os.path.join(D.FR, i + ".npy"), mmap_mode="r"))
        assert a.dtype == np.float16 and a.shape == (T, 1), (i, a.dtype, a.shape, T)
    P = np.asarray(h["P"])
    assert P.shape == (len(h["ids"]), 1) and set(need) <= set(h["ids"]), P.shape
    print("1 OOF / dau dung hop dong H3", flush=True)

    raw = pickle.load(open(os.path.join(os.path.dirname(PKG), "e1_sach", "oof_e1.pkl"), "rb"))
    hid = {x: n for n, x in enumerate(h["ids"])}
    for i in rng.choice(need, 20, replace=False):
        r = S.from_prob(raw[i][:, 0].astype(np.float32))
        assert np.allclose(r["ttsr"], oof[i][:, 0].astype(np.float32), atol=2e-3), i
        assert abs(r["ttsf"] - float(P[hid[i], 0])) < 2e-3, (i, r["ttsf"], P[hid[i], 0])
    print("2 hau xu ly OOF == trien khai", flush=True)

    flat = np.full(500, 0.05, np.float32)
    bump = flat.copy(); bump[200:300] = 0.97
    row = {"kind": "segment", "start": 4.0, "end": 6.0}
    for lang in ("vi", "en"):
        sf, sb = G.signs(flat, row, lang), G.signs(bump, row, lang)
        assert len(sb) >= 2 and all(isinstance(x["gia_tri"], float) and 0 <= x["phan_vi_kho_that"] <= 100 for x in sb), sb
        assert all(b["gia_tri"] >= f["gia_tri"] for f, b in zip(sf, sb)) and sb[0]["phan_vi_kho_that"] > sf[0]["phan_vi_kho_that"], (sf, sb)
        assert G.signs(bump, {"kind": "global"}, lang)
    print("3 signs: dau hieu co so + phan vi kho that", flush=True)

    wp = os.path.join(PKG, "weights", "frame_hgb.pkl")
    if os.path.exists(wp):
        i = next(x for x in need if items[x]["real"])
        z = np.load(os.path.join(D.FR, i + ".npy"))
        out = S.score(None, {"z": z})
        assert out["ttsr"].shape == (len(z),) and 0 <= out["ttsr"].min() and out["ttsr"].max() <= 1 and 0 <= out["ttsf"] <= 1
        print("4 score() chay tren trong so trien khai", flush=True)
    else:
        print("4 (bo qua: chua co weights/frame_hgb.pkl — chay hoc_cuoi.py)", flush=True)
    print("dat")


if __name__ == "__main__":
    main()
