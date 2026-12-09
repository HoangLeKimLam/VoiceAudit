# -*- coding: utf-8 -*-
"""SCORE (P3 v3) — cham MOT tep theo hop dong H3; cung cong thuc voi ban OOF (compose_v3.py):
  den   = post2( logit-TB( LightGBM khung p3_v2 , TB 2 TCN p3_v3 ) )
  voi   = vi: post_raw_mx( logit-TB( LightGBM , TB 2 TCN p3_v3 ) ) · en: nhu p3_v2 (logit 0,7 LightGBM + 0,3 TCN p3_v2, post2)
  nen   = LR p3_v3 tren vector gop (weights/headsB_v3.npz, hang 0)
  giong = sigmoid( 0,5 logit giong p3_v2 (vi: 0,7 B + 0,3 A2; en: 0,15 h2 + 0,85 B2-DSP) + 0,5 logit LR p3_v3 (headsB_v3.npz, hang 1) )
Trong so: experts/P3/p3_v2/weights (LightGBM, TCN v2, dau v2) + experts/P3/p3_v3/weights (seq.pt, seq_s1.pt, headsB_v3.npz).
ctx nhu p3_v2/score.py: z (T, 64), pooled (6144,), fuse1 (T, 6), h2 (3,), lang, ff (tuy chon).
CLI: python experts/P3/p3_v3/score.py <wav> --id <id> [--lang vi]   ·   selftest"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(os.path.dirname(HERE), "p3_v2")
sys.path.insert(0, V2)
import numpy as np  # noqa: E402

W3 = os.path.join(HERE, "weights")
_M: dict = {}


def _v3() -> dict:
    if _M:
        return _M
    import torch
    from train_seq import build_model
    need = ["seq.pt", "seq_norm.npz", "seq_s1.pt", "seq_s1_norm.npz", "headsB_v3.npz"]
    miss = [n for n in need if not os.path.exists(os.path.join(W3, n))]
    if miss:
        raise RuntimeError(f"thieu trong so p3_v3 {miss}: xem experts/P3/p3_v3/fit_final_v3.py")
    nets = []
    for pt, nz in (("seq.pt", "seq_norm.npz"), ("seq_s1.pt", "seq_s1_norm.npz")):
        z = np.load(os.path.join(W3, nz))
        net = build_model(int(z["d_in"]))
        net.load_state_dict(torch.load(os.path.join(W3, pt), map_location="cpu"))
        net.eval()
        nets.append((net, z["mu"], z["sd"]))
    _M["seq"] = nets
    z = np.load(os.path.join(W3, "headsB_v3.npz"))
    _M["B"] = {k: z[k] for k in z.files}
    return _M


def score(wav_path: str, ctx: dict | None = None) -> dict:
    import ctxfeat
    import torch
    import score as S2
    from feats import frame_feats, read_wav
    from feats_pause import pause_feats
    from post import post2, post_raw_mx
    ctx = ctx or {}
    for k in ("z", "pooled", "fuse1", "h2"):
        if ctx.get(k) is None:
            raise RuntimeError(f"ctx thieu '{k}'")
    z = np.asarray(ctx["z"], np.float32)
    fuse1 = np.asarray(ctx["fuse1"], np.float32)
    x = read_wav(wav_path)
    ff = ctx.get("ff")
    if ff is None:
        ff = frame_feats(x, len(z))
    lang = (ctx.get("lang") or "vi")[:2]
    g, q2 = S2.frame_raw(ff, z, fuse1)                          # LightGBM (T, 2), TCN p3_v2 (T, 2)
    X = ctxfeat.ctx_feats(ff, z).astype(np.float16).astype(np.float32)
    qs = []
    with torch.no_grad():
        for net, mu, sd in _v3()["seq"]:
            xt = ((torch.tensor(X) - torch.tensor(mu)) / torch.tensor(sd)).clamp(-8, 8).T[None]
            fr, _ = net(xt, torch.ones(1, xt.shape[2]))
            qs.append(torch.sigmoid(fr[0]).T.numpy())
    q3 = S2.sg(np.mean([S2.lg(q) for q in qs], 0))
    m55 = S2.sg(0.5 * S2.lg(g) + 0.5 * S2.lg(q3)).astype(np.float32)
    den = post2(m55[:, 0], 9, 9, 21, 0.5, 3)
    if lang == "vi":
        voi = post_raw_mx(m55[:, 1], 9, 9)
    else:
        voi = post2(S2.sg(0.7 * S2.lg(g[:, 1]) + 0.3 * S2.lg(q2[:, 1])).astype(np.float32), 9, 9, 21, 0.5, 3)
    _, giong = S2.heads(ff, pause_feats(x, z), z, np.asarray(ctx["pooled"]), fuse1, np.asarray(ctx["h2"], np.float32), lang)
    nen, g3 = heads_b(np.asarray(ctx["pooled"]), _v3()["B"])
    giong = float(S2.sg(0.5 * S2.lg(giong) + 0.5 * S2.lg(g3)))
    return {"den": den.astype(np.float32), "voi": voi.astype(np.float32), "nen": nen, "giong": giong}


def heads_b(pooled: np.ndarray, B: dict) -> tuple:
    """(nen, giong) cua LR p3_v3 tren vector gop 6144 (ham thuan)."""
    xb = (np.nan_to_num(np.asarray(pooled, np.float64)) - B["mu"]) / B["sd"]
    z = xb @ B["w"].T + B["b"]
    return float(1 / (1 + np.exp(-z[0]))), float(1 / (1 + np.exp(-z[1])))


def selftest() -> None:
    import score as S2
    assert abs(float(S2.sg(S2.lg(0.2))) - 0.2) < 1e-9
    B = {"mu": np.zeros(3), "sd": np.ones(3), "w": np.array([[1.0, 0, 0], [0, 0, 0]]), "b": np.array([0.0, 0.0])}
    n, g = heads_b(np.array([0.0, 5.0, 1.0]), B)
    assert abs(n - 0.5) < 1e-9 and abs(g - 0.5) < 1e-9
    print("p3_v3 score selftest dat (ham thuan; chay that can weights/)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
        sys.exit(0)
    import argparse
    import pickle
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--id", required=True)
    ap.add_argument("--lang", default="vi")
    a = ap.parse_args()
    BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    V4 = os.path.join(BASE, "data_labels", "realistic_v4")
    C = os.path.join(BASE, ".tmp_v6", "cache")
    f1 = pickle.load(open(os.path.join(C, "boundary_oof_fuse1.pkl"), "rb"))[a.id]
    h = pickle.load(open(os.path.join(C, "heads2_h2.pkl"), "rb"))
    r = score(a.wav, {"z": np.load(os.path.join(V4, "xlsr_frames", a.id + ".npy")), "pooled": np.load(os.path.join(V4, "xlsr_pooled", a.id + ".npy")),
                      "fuse1": f1, "h2": h["P"][list(h["ids"]).index(a.id)], "lang": a.lang})
    print({k: (round(float(v.max()), 4) if np.ndim(v) else round(v, 4)) for k, v in r.items()})
