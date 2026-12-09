# -*- coding: utf-8 -*-
"""Trung binh logit nhieu lan hoc mo hinh chuoi (giam dao dong giua cac hat giong): python experts/P3/p3_v3/tb_seq.py ra.pkl a.pkl b.pkl ..."""
import pickle, sys
import numpy as np


def lg(p):
    p = np.clip(np.asarray(p, np.float32), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def mean_logit(arrs: list) -> np.ndarray:
    """Trung binh logit cac mang xac suat (cat ve do dai ngan nhat) (ham thuan)."""
    n = min(len(a) for a in arrs)
    return (1 / (1 + np.exp(-np.mean([lg(a[:n]) for a in arrs], 0)))).astype(np.float16)


if __name__ == "__main__":
    out, ins = sys.argv[1], [pickle.load(open(p, "rb")) for p in sys.argv[2:]]
    ids = set.intersection(*[set(d["frames"]) for d in ins])
    res = {"frames": {i: mean_logit([d["frames"][i] for d in ins]) for i in ids},
           "heads": {i: mean_logit([d["heads"][i][None] for d in ins])[0].astype(np.float32) for i in ids if all(i in d["heads"] for d in ins)}}
    pickle.dump(res, open(out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print("->", out, len(ids))
