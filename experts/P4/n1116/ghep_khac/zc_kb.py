# -*- coding: utf-8 -*-
"""(ghep_khac 17/11: BAN CHEP cua experts/P4/n1113/zip_cao/zc.py; khac DUY NHAT: nap fb.npy / fb_c.npy vao RAM thay vi mmap —
mmap doc ngau nhien tren NAS lam 9k_10_f0 cham 4x (trang thai D, 12 phut / 400 buoc). So hoc khong doi.)
Zipformer thanh vien GHEP + DU LIEU CAO 13/11 (CONTEXT #273): hoc lai a2z (cong thuc a2z.hoc giu nguyen, 3 seed nhu bag3 cua ban nop)
voi THEM cua so cao vi (n1113_x1_cao/fb_c.npy, nhan y = ghep; fold -1 = luon o phia hoc). Danh gia tren nen nop: bang ung vien H32 (F3),
bag3, day.day -> cot ghep moi; cot xoa giu h6i8f (H6I8_DAYDU).
  hoc --fold f --seed s   -> <D>/m_s{s}_f{f}.pt (+ pred tren bang m01 fp de bao AUC)
  suy --fold f            -> <D>/h32/a2z/pred{tg}_f{f}.npy (3 seed, bang n1113_f3_h32) ; a1 chep tu n1113_f3_h32
  bag                     -> <D>/h32_bag3/{ung.pkl, pred_f*.npy (a1 bag cu), a2z/pred_f*.npy (zip moi TB 3 seed)}"""
from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

D = os.environ.get("HN_D", os.path.join(C.P4, "cache", "n1113_zip_cao"))   # CONTEXT #282: HN_D / HN_XC doi thu muc (mac dinh nhu cu)
XC = os.environ.get("HN_XC", os.path.join(C.P4, "cache", "n1113_x1_cao"))
F3 = os.path.join(C.P4, "cache", "n1113_f3_h32")
F3B = os.path.join(C.P4, "cache", "n1113_f3_h32_bag3")
TAGS = {s: {0: "", 1: "_s1", 2: "_s2"}[s] for s in map(int, __import__("os").environ.get("ZC_SEEDS", "0,1,2").split(","))}   # CONTEXT #292: ZC_SEEDS=0 de sang loc 1 seed


def hoc(a) -> None:
    import torch
    from experts.P4.n1111.m01_nen_vi import a2z as AZ
    torch.manual_seed(a.seed); torch.set_num_threads(1); os.makedirs(D, exist_ok=True)
    tab = pickle.load(open(os.path.join(AZ.CD1, "ung.pkl"), "rb")); Fb = np.load(os.path.join(AZ.CD, "fb.npy")); kz0 = np.load(os.path.join(AZ.CD, "kz.npy"))
    Fc = np.load(os.path.join(XC, "fb_c.npy")); kzc = np.load(os.path.join(XC, "kz_c.npy")); yc = np.load(os.path.join(XC, "lab_c.npz"))["y"]
    n0 = len(tab["id"]); y = torch.tensor(np.r_[tab["y"], yc], dtype=torch.float32); kz = torch.tensor(np.r_[kz0, kzc]); fold = np.r_[tab["fold"], np.full(len(yc), -1)]
    get = lambda b: np.concatenate([np.asarray(Fb[b[b < n0]], np.float32), np.asarray(Fc[b[b >= n0] - n0], np.float32)])  # noqa: E731
    tr = np.where(fold != a.fold)[0]; te = np.where(tab["fold"] == a.fold)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = AZ.mo_hinh(dev)
    enc = [p for n, p in m.named_parameters() if not n.startswith("h.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr}, {"params": m.h.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 1e-3], total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(a.seed); m.train(); t0 = time.time(); st = 0; tot = 0.0
    while st < steps:
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // a.bs)):
            if st >= steps:
                break
            b = np.sort(b)
            lo = torch.nn.functional.binary_cross_entropy_with_logits(m(torch.from_numpy(get(b)).to(dev), kz[b].to(dev)), y[b].to(dev))
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            st += 1; tot += lo.item()
            if st % 400 == 0:
                print(f"  fold {a.fold} s{a.seed} buoc {st}/{steps} loss {tot / 400:.4f} ({(time.time() - t0) / 60:.1f} phut)", flush=True); tot = 0.0
    m.eval(); out = np.zeros(len(te), np.float32)
    with torch.no_grad():
        for s in range(0, len(te), 128):
            b = te[s:s + 128]; out[s:s + 128] = m(torch.from_numpy(get(b)).to(dev), kz[b].to(dev)).cpu().numpy()
    torch.save(m.state_dict(), os.path.join(D, f"m_s{a.seed}_f{a.fold}.pt"))
    from sklearn.metrics import roc_auc_score
    vi = tab["vi"][te]; yy = tab["y"][te]; vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
    au = lambda m_: roc_auc_score(yy[m_], out[m_]) if len(np.unique(yy[m_])) == 2 else float("nan")  # noqa: E731
    print(f"fold {a.fold} seed {a.seed}: hoc {len(tr)} (them cao {len(yc)}), du doan {len(te)}; AUC ung vien vi {au(vi):.3f}, en {au(~vi):.3f}; "
          f"{(time.time() - t0) / 60:.1f} phut; VRAM dinh {vram:.0f} MiB", flush=True)


def suy(a) -> None:
    import torch
    from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(1)
    out_d = os.path.join(D, "h32", "a2z"); os.makedirs(out_d, exist_ok=True)
    tab = pickle.load(open(os.path.join(F3, "ung.pkl"), "rb")); sel = np.where(tab["fold"] == a.fold)[0]
    ms = {}
    for s, tg in TAGS.items():
        z = AZ.mo_hinh(dev, nap=False); z.load_state_dict(torch.load(os.path.join(D, f"m_s{s}_f{a.fold}.pt"), map_location=dev, weights_only=True)); ms[tg] = z.eval()
    P = {tg: np.full(len(sel), np.nan) for tg in TAGS.values()}; pos = {k: j for j, k in enumerate(sel)}; t0 = time.time()
    with torch.no_grad():
        for i in dict.fromkeys(tab["id"][sel].tolist()):
            r = sel[tab["id"][sel] == i]; ts = tab["t"][r]; x = A1.doc_wav(tab["wav"][i])
            w2, s2, k2 = AZ.cua_so(len(x), ts)
            if w2 != AZ.L:
                continue
            Fz = AZ.fbank([x[s:s + w2] for s in s2]); fb = np.zeros((len(ts), 200, 80), np.float16); fb[:, : Fz.shape[1]] = Fz[:, :200]
            fb = torch.from_numpy(fb.astype(np.float32)).to(dev); kk = torch.from_numpy(AZ.k_ra(k2)).to(dev)
            for tg, z in ms.items():
                o = z(fb, kk).cpu().numpy()
                for j, k in enumerate(r):
                    P[tg][pos[k]] = o[j]
    for tg in TAGS.values():
        np.save(os.path.join(out_d, f"pred{tg}_f{a.fold}.npy"), np.stack([sel, P[tg]]).astype(np.float64))
    print(f"suy fold {a.fold}: {len(sel)} ung vien, thieu {int(np.isnan(P['']).sum())}, {time.time() - t0:.0f}s", flush=True)


def bag(a) -> None:
    B = os.path.join(D, "h32_bag3"); os.makedirs(os.path.join(B, "a2z"), exist_ok=True)
    shutil.copy2(os.path.join(F3B, "ung.pkl"), os.path.join(B, "ung.pkl"))
    for f in range(5):
        shutil.copy2(os.path.join(F3B, f"pred_f{f}.npy"), os.path.join(B, f"pred_f{f}.npy"))   # a1 bag3 giu nguyen
        xs = [np.load(os.path.join(D, "h32", "a2z", f"pred{tg}_f{f}.npy")) for tg in TAGS.values()]
        assert all(np.array_equal(xs[0][0], x[0]) for x in xs)
        np.save(os.path.join(B, "a2z", f"pred_f{f}.npy"), np.stack([xs[0][0], np.mean([x[1] for x in xs], 0)]))
    print("bag3 zip cao ->", B)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["hoc", "suy", "bag"]); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    a = ap.parse_args(); {"hoc": hoc, "suy": suy, "bag": bag}[a.buoc](a)
