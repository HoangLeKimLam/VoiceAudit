# -*- coding: utf-8 -*-
"""X1 + AM DAY (BAO_de_cu_day.md §7): hoc lai X1 (Zipformer-vi 2 dau ghep / xoa; cong thuc x1.hoc / x1c.hoc giu nguyen, 1 seed) voi THEM cua so am
dao tu luoi day (luoi_f*.pkl, diem S = TB z a2z / x1x / x1g cu, OOF theo fold cua tep). Chi tep goc KHONG VSS:
  (i)  am cung : <= NH dinh S cao nhat moi tep THAT (cach >= 0,3 s);
  (ii) ngau nhien: NR diem luoi moi tep that;
  (iii) tep sua : NS diem luoi moi tep KHONG that, cach moi moc (C.joints2) >= 1 s.
Moi cua so mang fold CUA TEP -> hoc fold f chi lay cua so fold != f (khong bao gio dao tu tep fold f).
  fb               -> cache/n1116_de_cu_day/x1d/{fb_d.npy, kz_d.npy, meta_d.npz}
  hoc --fold f     -> x1d/m_f{f}.pt + pred_f{f}.npy (bang X0 goc, nhu x1.hoc)"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from scipy.signal import find_peaks

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.q03_xoa_tvien import x1 as X1  # noqa: E402  (bang X0 goc fp, nhu x1c)
from experts.P4.n1116.de_cu_day import chan as CH, day as DY  # noqa: E402

D = os.path.join(DY.CD, "x1d")
NH, NR, NS = 6, 2, 1                                      # dat truoc


def chon(G, R, rng) -> list:
    """(id, t khung 20 ms, fold, loai) — ham thuan tren luoi da cache."""
    out = []
    for lg in ("vi", "en"):
        S = CH.z_fold(R, G, [0, 1, 2], lg)
        for i, s in S.items():
            it = G[i]
            if it["meta"].get("source") == "vss":
                continue
            ts = R[i][0]; f = int(it["fold"])
            if it["real"]:
                pk, pr = find_peaks(s.astype(np.float64), distance=int(np.ceil(C.D.MAXD / 2)))
                h = pk[np.argsort(-s[pk])][:NH]
                out += [(i, int(ts[k]), f, 0) for k in h]
                r = np.setdiff1d(np.arange(len(ts)), h)
                out += [(i, int(ts[k]), f, 1) for k in rng.choice(r, size=min(NR, len(r)), replace=False)]
            else:
                g, xo = C.joints2(it["meta"]); moc = np.array(g + xo)
                ok = np.where(np.all(np.abs(ts[:, None] * C.DT - moc[None]) >= 1.0, 1))[0] if len(moc) else np.arange(len(ts))
                out += [(i, int(ts[k]), f, 2) for k in rng.choice(ok, size=min(NS, len(ok)), replace=False)]
    return out


def fb(a) -> None:
    AZ = X1.AZ; os.makedirs(D, exist_ok=True); t0 = time.time()
    G = DY.tep_goc(); R = CH.nap_luoi(); sel = chon(G, R, np.random.default_rng(0))
    ids = np.array([s[0] for s in sel]); T = np.array([s[1] for s in sel]); Fo = np.array([s[2] for s in sel]); L = np.array([s[3] for s in sel])
    out = np.zeros((len(sel), 200, 80), np.float16); kz = np.zeros(len(sel), np.int64)
    for n, i in enumerate(dict.fromkeys(ids.tolist())):
        r = np.where(ids == i)[0]; x = AZ.A1.doc_wav(G[i]["wav"]); W, st, kk = AZ.cua_so(len(x), T[r])
        Ff = AZ.fbank([x])[0]                                       # fbank cat == fbank tung cua so (day.py kiem: |d| 0,003 logit)
        for k, s in zip(r, st):
            f_ = Ff[s // 160: s // 160 + 200]; out[k, : len(f_)] = f_
        kz[r] = AZ.k_ra(kk)
        if n % 2000 == 0:
            print(f"  {n} tep, {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(D, "fb_d.npy"), out); np.save(os.path.join(D, "kz_d.npy"), kz)
    np.savez(os.path.join(D, "meta_d.npz"), id=ids, t=T, fold=Fo, loai=L)
    print(f"fb day: {len(sel)} cua so am (cung {(L == 0).sum()}, ngau nhien {(L == 1).sum()}, tep sua {(L == 2).sum()}); theo fold {np.bincount(Fo).tolist()}; "
          f"{time.time() - t0:.0f}s", flush=True)


def hoc(a) -> None:
    import torch
    torch.manual_seed(a.seed); torch.set_num_threads(1)
    tx, nm, Y0, fold0, K0, get0 = X1.du_lieu()
    Fd = np.load(os.path.join(D, "fb_d.npy"), mmap_mode="r"); Kd = np.load(os.path.join(D, "kz_d.npy")); md = np.load(os.path.join(D, "meta_d.npz"))
    n0 = len(Y0); Y = np.r_[Y0, np.zeros((len(Kd), 2), np.float32)]; K = np.r_[K0, Kd]; fold = np.r_[fold0, md["fold"]]   # fold THEO TEP
    get = lambda b: np.concatenate([get0(b[b < n0]), np.asarray(Fd[b[b >= n0] - n0], np.float32)]) if (b >= n0).any() else get0(b)  # noqa: E731
    tr = np.where(fold != a.fold)[0]; te = nm + np.where(tx["fold"] == a.fold)[0]
    assert not (md["fold"][tr[tr >= n0] - n0] == a.fold).any()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = X1.AZ.mo_hinh(dev)
    m.h = torch.nn.Sequential(torch.nn.Linear(3 * 512, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2)).to(dev)
    enc = [p for n, p in m.named_parameters() if not n.startswith("h.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr}, {"params": m.h.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = a.steps or a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 1e-3], total_steps=steps, pct_start=0.1)
    Yt = torch.from_numpy(Y); Kt = torch.from_numpy(K); rng = np.random.default_rng(a.seed)
    m.train(); t0 = time.time(); st = 0; tot = 0.0
    while st < steps:
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // a.bs)):
            if st >= steps:
                break
            b = np.sort(b)
            lo = torch.nn.functional.binary_cross_entropy_with_logits(m(torch.from_numpy(get(b)).to(dev), Kt[b].to(dev)), Yt[b].to(dev))
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            st += 1; tot += lo.item()
            if st % 200 == 0:
                print(f"  fold {a.fold} buoc {st}/{steps} loss {tot / 200:.4f} ({(time.time() - t0) / 60:.1f} phut)", flush=True); tot = 0.0
    m.eval(); out = np.zeros((len(te), 2), np.float32)
    with torch.no_grad():
        for s in range(0, len(te), 128):
            b = te[s:s + 128]; out[s:s + 128] = m(torch.from_numpy(get(b)).to(dev), Kt[b].to(dev)).cpu().numpy()
    np.save(os.path.join(D, f"pred_f{a.fold}.npy"), np.c_[te - nm, out[:, 1], out[:, 0]].astype(np.float64))
    torch.save(m.state_dict(), os.path.join(D, f"m_f{a.fold}.pt"))
    vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
    from sklearn.metrics import roc_auc_score
    yy = Y[te, 1]; vi = tx["vi"][te - nm]
    au = lambda m_: roc_auc_score(yy[m_], out[m_, 1]) if len(np.unique(yy[m_])) == 2 else float("nan")  # noqa: E731
    print(f"fold {a.fold}: hoc {len(tr)} (them am day {int((tr >= n0).sum())}), du doan {len(te)} (bang X0); AUC dau xoa vi {au(vi):.3f}, en {au(~vi):.3f}; "
          f"{(time.time() - t0) / 60:.1f} phut; VRAM dinh {vram:.0f} MiB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["fb", "hoc"]); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args(); {"fb": fb, "hoc": hoc}[a.buoc](a)
