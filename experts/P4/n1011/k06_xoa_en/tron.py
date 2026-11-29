# -*- coding: utf-8 -*-
"""k06_xoa_en (11/11): tron OOF theo NGON NGU — nop theo LID cua K1 (vi -> thanh vien A, en -> thanh vien B). Moi tep chi chay MOT chong FT
(hai bo trong so LoRA da gop, chon theo LID) -> RTF +0, chi ton them bo nho mot bo trong so.
  python experts/P4/n1011/k06_xoa_en/tron.py --vi vft4v --en vft4soup --out k06_xoa_en_nop [--lid-sai 0.17 --seed 0]
    --en a,b,...  nhieu thanh vien = trung binh logit (CHAN DOAN: nhieu chong FT = KHONG nop duoc)
    --xoa-en SRC  (chua lai xoa en) thay COT XOA cua tep en (lay tu --en) bang diem TRUOC verify: f1p:<tag> = fuse1' (FT (+) TCN, oof/f1p_<tag>.pkl),
                  ft:<tag> = FT dung rieng (.tmp_v6/cache/boundary_oof_<tag>_f0..4.pkl cot 1); cot ghep giu verify. Nop: chon nguon cot theo LID, RTF +0
    --lid-sai p   mo phong LID nham: ti le p tep en (K1x en ~83 %, fuse9.py:52) lay diem cua thanh vien vi
  python experts/P4/n1011/k06_xoa_en/tron.py selftest"""
import argparse
import json
import os
import pickle

import numpy as np

KHO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
OOF = os.path.join(KHO, "experts", "P4", "oof")


def lg(p):
    p = np.clip(np.asarray(p, np.float32), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def tron(vi: dict, ens: list, en: set, lid_sai: float = 0.0, seed: int = 0, xoa: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for i, v in vi.items():
        if i in en and not (lid_sai and rng.random() < lid_sai):
            if len(ens) == 1:
                out[i] = ens[0][i]
            else:
                n = min(len(e[i]) for e in ens)
                out[i] = (1 / (1 + np.exp(-np.mean([lg(e[i][:n]) for e in ens], 0)))).astype(np.float16)
            if xoa is not None:
                n = min(len(out[i]), len(xoa[i]))
                o = np.array(out[i][:n], np.float16); o[:, 1] = xoa[i][:n, 1]; out[i] = o
        else:
            out[i] = v
    return out


def selftest() -> None:
    a = {"v": np.full((5, 2), 0.1, np.float16), "e": np.full((5, 2), 0.2, np.float16)}
    b = {"v": np.full((5, 2), 0.9, np.float16), "e": np.full((4, 2), 0.8, np.float16)}
    o = tron(a, [b], {"e"})
    assert o["v"] is a["v"] and o["e"] is b["e"]
    o = tron(a, [a, b], {"e"})
    assert o["e"].shape == (4, 2) and abs(float(o["e"][0, 0]) - 0.5) < 1e-3          # logit 0,2 / 0,8 doi xung
    assert all(tron(a, [b], {"e"}, 1.0)[k] is a[k] for k in a)                      # LID sai 100 % -> toan bo vi
    x = {"e": np.full((3, 6), 0.7, np.float16)}
    o = tron(a, [b], {"e"}, xoa=x)
    assert o["e"].shape == (3, 2) and float(o["e"][0, 1]) == float(np.float16(0.7)) and float(o["e"][0, 0]) == float(np.float16(0.8)) and o["v"] is a["v"]
    print("tron selftest dat")


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["selftest"]:
        selftest(); raise SystemExit
    ap = argparse.ArgumentParser()
    ap.add_argument("--vi", required=True); ap.add_argument("--en", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--xoa-en", default=""); ap.add_argument("--lid-sai", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert a.out.startswith("k06_xoa_en_"), a.out                                   # BRIEF §5.4
    nap = lambda n: pickle.load(open(os.path.join(OOF, f"{n}.pkl"), "rb"))  # noqa: E731
    en = {r["id"] for r in json.load(open(os.path.join(KHO, "data_labels", "v6", "naten", "manifest.json"), encoding="utf-8"))}
    vi, ens = nap(a.vi), [nap(n) for n in a.en.split(",")]
    thieu = sum(i not in e for e in ens for i in vi if i in en)
    assert thieu == 0, f"thanh vien en thieu {thieu} tep"
    xoa = None
    if a.xoa_en.startswith("f1p:"):
        xoa = nap("f1p_" + a.xoa_en[4:])
    elif a.xoa_en.startswith("ft:"):
        xoa = {}
        for f in range(5):
            xoa.update(pickle.load(open(os.path.join(KHO, ".tmp_v6", "cache", f"boundary_oof_{a.xoa_en[3:]}_f{f}.pkl"), "rb")))
    if xoa is not None:
        assert sum(i not in xoa for i in vi if i in en) == 0, "nguon cot xoa thieu tep en"
    o = tron(vi, ens, en, a.lid_sai, a.seed, xoa)
    pickle.dump(o, open(os.path.join(OOF, f"{a.out}.pkl"), "wb"))
    print(f"{a.out}: {len(o)} tep, en {sum(i in en for i in o)} tu {a.en} (lid sai {a.lid_sai}, cot xoa {a.xoa_en or 'verify'}), vi tu {a.vi}")
