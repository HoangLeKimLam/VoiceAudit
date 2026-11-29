# -*- coding: utf-8 -*-
"""r4_suatay L1 «A1-r4»: hoc lai thanh vien whisper A1 (m01) tren bang dev GOC + bang «giong sua tay» (sinh.py). Sieu tham so y het a1.hoc
(epochs 3, bs 64, lr 2e-5 / 1e-3, seed 0, OneCycle 10 %). Khong sua a1.py (chi goi mo_hinh / mel / cua_so).
  hoc --fold f : -> cache/n1112_r4_suatay/a1r4/m_f{f}.pt, pred_f{f}.npy (chi so dong bang dev goc, du doan) + pred_r4_f{f}.npy
  x0           : du doan A1-r4 cho ung vien cot 1 (bang q03 x0) tep en -> a1r4/x0_a1.npy (nhu x0.suy p1)
  buoc0        : AUC ung vien OOF tren bang dev goc (vi / en), A1 vs A1-r4 -> in"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a1 as A1  # noqa: E402
from experts.P4.n1111.q03_xoa_tvien import x0 as X0  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1112_r4_suatay"); OD = os.path.join(CD, "a1r4")


def hoc(a) -> None:
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(1); os.makedirs(OD, exist_ok=True)
    t1 = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); M1 = np.load(os.path.join(A1.CD, "mel.npy"), mmap_mode="r")
    t2 = pickle.load(open(os.path.join(CD, "ung_r4.pkl"), "rb")); M2 = np.load(os.path.join(CD, "mel_r4.npy"), mmap_mode="r")
    assert M1.shape[1:] == M2.shape[1:], (M1.shape, M2.shape)
    n1 = len(t1["id"]); fold = np.r_[t1["fold"], t2["fold"]]; y = torch.tensor(np.r_[t1["y"], t2["y"]], dtype=torch.float32); k = torch.tensor(np.r_[t1["k"], t2["k"]])
    if a.lim:                                                            # smoke
        keep = np.r_[np.arange(0, n1, max(1, n1 // a.lim)), n1 + np.arange(0, len(t2["id"]), max(1, len(t2["id"]) // a.lim))]
    else:
        keep = np.arange(len(fold))
    tr = keep[fold[keep] != a.fold]; te = keep[fold[keep] == a.fold]
    mel = lambda b: np.concatenate([np.asarray(M1[b[b < n1]], np.float32), np.asarray(M2[b[b >= n1] - n1], np.float32)])  # noqa: E731  (b da sap xep)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = A1.mo_hinh(dev)
    opt = torch.optim.AdamW([{"params": m.e.parameters(), "lr": a.lr}, {"params": m.h.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = a.steps or a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 1e-3], total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(a.seed); m.train(); t0 = time.time(); st = 0; tot = 0.0
    print(f"fold {a.fold}: hoc {len(tr)} (r4 {int((tr >= n1).sum())}), du doan {len(te)}, {steps} buoc, {dev}", flush=True)
    while st < steps:
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // a.bs)):
            if st >= steps:
                break
            b = np.sort(b)
            lo = torch.nn.functional.binary_cross_entropy_with_logits(m(torch.from_numpy(mel(b)).to(dev), k[b].to(dev)), y[b].to(dev))
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            st += 1; tot += lo.item()
            if st % 200 == 0:
                print(f"  fold {a.fold} buoc {st}/{steps} loss {tot / 200:.4f} ({(time.time() - t0) / 60:.1f} phut)", flush=True); tot = 0.0
    m.eval(); out = np.zeros(len(te), np.float32)
    with torch.no_grad():
        for s in range(0, len(te), 256):
            b = te[s:s + 256]
            out[s:s + 256] = m(torch.from_numpy(mel(b)).to(dev), k[b].to(dev)).cpu().numpy()
    g = te < n1
    if not a.lim:
        np.save(os.path.join(OD, f"pred_f{a.fold}.npy"), np.stack([te[g], out[g]]).astype(np.float64))
        np.save(os.path.join(OD, f"pred_r4_f{a.fold}.npy"), np.stack([te[~g] - n1, out[~g]]).astype(np.float64))
        torch.save(m.state_dict(), os.path.join(OD, f"m_f{a.fold}.pt"))
    from sklearn.metrics import roc_auc_score
    yy = np.r_[t1["y"], t2["y"]][te]; vi = np.r_[t1["vi"], t2["vi"]][te]
    au = lambda m_: roc_auc_score(yy[m_], out[m_]) if len(np.unique(yy[m_])) == 2 else float("nan")  # noqa: E731
    print(f"fold {a.fold}: AUC dev goc vi {au(g & vi):.3f} en {au(g & ~vi):.3f}; r4 vi {au(~g & vi):.3f} en {au(~g & ~vi):.3f}; {(time.time() - t0) / 60:.1f} phut", flush=True)


def nap(tab_len: int, tag: str = "") -> np.ndarray:
    p = np.full(tab_len, np.nan)
    for f in range(5):
        x = np.load(os.path.join(OD, f"pred{tag}_f{f}.npy")); p[x[0].astype(int)] = x[1]
    return p


def x0(a) -> None:
    import torch
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tab = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); p1 = np.full(len(tab["id"]), np.nan); F = A1.fe(); t0 = time.time()
    for f in range(5):
        m1 = A1.mo_hinh(dev); m1.load_state_dict(torch.load(os.path.join(OD, f"m_f{f}.pt"), map_location=dev)); m1.eval()
        idx = np.where((tab["fold"] == f) & ~tab["vi"])[0]
        for i in dict.fromkeys(tab["id"][idx].tolist()):
            r = idx[tab["id"][idx] == i]; x = A1.doc_wav(tab["wav"][i]); W, st, kk = A1.cua_so(len(x), tab["t"][r])
            if W == A1.L:
                with torch.no_grad():
                    p1[r] = m1(torch.from_numpy(A1.mel(F, [x[s:s + W] for s in st]).astype(np.float32)).to(dev), torch.from_numpy(kk).to(dev)).cpu().numpy()
        print(f"x0 fold {f}: {len(idx)} ung vien en, {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OD, "x0_a1.npy"), p1)
    P = np.load(os.path.join(X0.CD, "pred.npz"))["a1"]; m = ~np.isnan(P) & ~np.isnan(p1)
    print(f"x0: {m.sum()} ung vien en; corr A1 vs A1-r4 {np.corrcoef(P[m], p1[m])[0, 1]:.3f}")


def buoc0(a) -> None:
    from sklearn.metrics import roc_auc_score
    t = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); n = len(t["id"])
    old, new = A1.nap_pred(""), nap(n)
    for lg, m in (("vi", t["vi"]), ("en", ~t["vi"])):
        m = m & ~np.isnan(old) & ~np.isnan(new)
        o, w = roc_auc_score(t["y"][m], old[m]), roc_auc_score(t["y"][m], new[m])
        print(f"BUOC0a {lg}: AUC ung vien dev goc A1 {o:.4f} -> A1-r4 {w:.4f} (Δ {w - o:+.4f}; cong ≥ −0,005) {'DAT' if w >= o - 0.005 else 'BAI'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"hoc": hoc, "x0": x0, "buoc0": buoc0}[a.cmd](a)
