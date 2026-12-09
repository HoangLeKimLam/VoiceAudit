# -*- coding: utf-8 -*-
"""Cham khung bang 2 TCN CUOI cua p3_v3 (weights/seq.pt, seq_s1.pt; TB logit) cho bo CHUA TUNG dung de hoc TCN (vd p3vc, p3haikenh),
de do kenh den / voi tren bo ngoai bang do_ngoai.py khi khong co OOF. Chi dung dac trung khong can P0 (ctxfeat tu khung vat ly + khung XLS-R).
Gop vao mot pickle {"frames", "heads"} co san (vd frames OOF s4tb + dau h1) — chi THEM id chua co.
CLI: python experts/P3/p3_v3/cham_tcn_cuoi.py --sets p3vc --into <pkl>"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "p3_v2"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["p3vc"])
    ap.add_argument("--into", required=True)
    a = ap.parse_args()
    import ctxfeat
    import torch
    import importlib.util
    from train_frames import FF, zpath
    sp = importlib.util.spec_from_file_location("score_p3v3", os.path.join(HERE, "score.py"))
    S3 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(S3)
    nets = S3._v3()["seq"]
    S = pickle.load(open(a.into, "rb"))
    n = 0
    for s in a.sets:
        for r in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            i = r["id"]
            fp = os.path.join(FF, i + ".npy")
            if not (os.path.exists(fp) and os.path.exists(zpath(i))):
                continue
            ff, z = np.load(fp), np.load(zpath(i)).astype(np.float32)
            T = min(len(ff), len(z))
            X = ctxfeat.ctx_feats(ff[:T], z[:T]).astype(np.float16).astype(np.float32)
            lgs = []
            with torch.no_grad():
                for net, mu, sd in nets:
                    xt = ((torch.tensor(X) - torch.tensor(mu)) / torch.tensor(sd)).clamp(-8, 8).T[None]
                    fr, _ = net(xt, torch.ones(1, xt.shape[2]))
                    lgs.append(fr[0].T.numpy())
            S["frames"][i] = (1 / (1 + np.exp(-np.mean(lgs, 0)))).astype(np.float16)
            n += 1
    pickle.dump(S, open(a.into, "wb"))
    print(f"cham {n} tep -> {a.into}")


if __name__ == "__main__":
    main()
