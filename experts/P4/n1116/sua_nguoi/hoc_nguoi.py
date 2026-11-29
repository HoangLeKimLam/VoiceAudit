# -*- coding: utf-8 -*-
"""sua_nguoi (P4 17/11): LoRA w2v-BERT 2.0 cot XOA theo cong thuc FTBE (ssl_ft: r16 tang 13-18, dau 4 tang, 2 epoch, bs 32, lr 3e-4, FT_SEED)
hoc tren bang tam_hn cua ssl_ft (f12.npy, chi doc) + KHOI MOI tu p4_dd_nguoi_{vi,en} (mo phong kieu nguoi sua).
Hang khoi moi (fold = person_fold): moc xoa (y 1), moc ghep (y 0), 1 diem ngau nhien cach cho sua >= 1 s trong tep sua (y 0),
1 hang DOI CHUNG tren tep GOC tai dung cho cat (t_goc, y 0: cung am, chua sua).
  bang                 (CPU) -> CD/bang.pkl
  cache                (GPU) hs[12] khoi moi -> CD/f12_ng.npy
  hoc --fold f         (GPU) -> CD/m_ng{SFX}_f{f}.pt, CD/oof_ng{SFX}_f{f}.npz (OOF hang tam fold f + hang khoi moi fold f)
  bao                  (CPU) -> CD/oof_ft_ng{SFX}.npy (hang (a) tam, cho h6ng.py / thuc_te ft.py) + AUC
  selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
for d in ("ssl_lon", "ssl_ft"):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", d))
from experts.P4 import common as C  # noqa: E402
import ssl_lon as SL  # noqa: E402
import ssl_ft as F  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1116_sua_nguoi")
BO = ("p4_dd_nguoi_vi", "p4_dd_nguoi_en")
SR, L, FR = 16000, F.L, F.FR
SFX = F.SFX


def bang(a) -> None:
    rng = np.random.default_rng(7); R = {k: [] for k in ("id", "tc", "y", "yg", "fold", "vi", "wav", "nhom", "kieu")}
    def them(i, tc, y, yg, fold, vi, wav, nh, kieu):  # noqa: E301
        for k, v in zip(R, (i, tc, y, yg, fold, vi, wav, nh, kieu)):
            R[k].append(v)
    import soundfile as sf
    for b in BO:
        for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", b, "manifest.json"), encoding="utf-8")):
            m = r["meta"]; e = m["edits"][0]; f = C.D.person_fold(m); vi = m["lang"] == "vi"; k = e["kieu_nguoi_sua"]
            w = os.path.normpath(os.path.join(C.D.V4, r["wav"])); dur = sf.info(w).duration
            if e["op"] == "xoa_loi":
                them(r["id"], e["joint"], 1, 0, f, vi, w, "x", k); lo, hi = e["joint"] - 1, e["joint"] + 1
            else:
                them(r["id"], e["start"], 0, 1, f, vi, w, "g", k); them(r["id"], e["end"], 0, 1, f, vi, w, "g", k); lo, hi = e["start"] - 1, e["end"] + 1
            ok = [t for t in np.arange(0.5, dur - 0.5, 0.02) if t < lo or t > hi]
            if ok:
                them(r["id"], float(rng.choice(ok)), 0, 0, f, vi, w, "n", k)
            them(r["id"] + "__goc", m["clip_off_s"] + e["t_goc"], 0, 0, f, vi, os.path.join(KHO, m["wav_goc"]), "o", k)
    T = {k: np.array(v) for k, v in R.items()}
    dur, s0, p = {}, np.zeros(len(T["id"]), np.int64), np.zeros(len(T["id"]), np.int64)
    u = rng.uniform(1.0, 2.0, len(s0))
    for j, (w, tc) in enumerate(zip(T["wav"], T["tc"])):
        if w not in dur:
            dur[w] = sf.info(w).frames
        c = int(tc * SR); s0[j] = int(np.clip(c - u[j] * SR, 0, max(dur[w] - L, 0))); p[j] = min(int((c - s0[j]) / 320), FR - 1)
    T.update(s0=s0, p=p)
    os.makedirs(CD, exist_ok=True); pickle.dump(T, open(os.path.join(CD, "bang.pkl.tmp"), "wb")); os.replace(os.path.join(CD, "bang.pkl.tmp"), os.path.join(CD, "bang.pkl"))
    from collections import Counter
    print(f"bang: {len(s0)} hang; nhom {dict(Counter(T['nhom']))}; duong xoa {int(T['y'].sum())}; fold {dict(Counter(T['fold'].tolist()))}; vi {int(T['vi'].sum())}")


def cache(a) -> None:
    import soundfile as sf
    import torch
    torch.set_num_threads(2); dev = "cuda"
    T = pickle.load(open(os.path.join(CD, "bang.pkl"), "rb")); N = a.lim or len(T["id"])
    fx, m = SL.nap_bb("w2vbert", dev); m.encoder.layers = m.encoder.layers[:F.K]
    tmp = os.path.join(CD, "f12_ng.npy.tmp"); out = np.lib.format.open_memmap(tmp, "w+", np.float16, (N, FR, 1024))
    by = {}
    for k in range(N):
        by.setdefault(T["wav"][k], []).append(k)
    t0 = time.time()
    for n, (w, rows) in enumerate(by.items()):
        for b in range(0, len(rows), 16):
            rr = rows[b:b + 16]; xs = []
            for k in rr:
                x, sr = sf.read(w, start=int(T["s0"][k]), stop=int(T["s0"][k]) + L, dtype="float32", always_2d=True); assert sr == SR
                xs.append(F.doan(x.mean(1), 0))
            inp = fx(xs, sampling_rate=SR, return_tensors="pt"); assert inp["input_features"].shape[1] == FR
            inp = {kk: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for kk, v in inp.items()}
            with torch.no_grad():
                out[rr] = m(**inp, output_hidden_states=True).hidden_states[F.K].cpu().numpy()
        if n % 1000 == 0:
            print(f"  {n}/{len(by)} tep, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    out.flush(); del out; os.replace(tmp, os.path.join(CD, "f12_ng.npy"))
    print(f"cache: {N} hang, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)


def hoc(a) -> None:
    """= ssl_ft.hoc (cung lich hoc, cung rng theo FT_SEED), tap hoc = hang tam fold != f + hang khoi moi fold != f."""
    import torch
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(2); dev = "cuda"; f = a.fold
    ra = os.path.join(CD, f"oof_ng{SFX}_f{f}.npz")
    if os.path.exists(ra):
        print("da co", ra); return
    t0 = time.time(); T = F.nap_tam(); A = np.load(os.path.join(F.CD, "f12.npy")); M = pickle.load(open(os.path.join(CD, "bang.pkl"), "rb"))
    B = np.load(os.path.join(CD, "f12_ng.npy")); n0 = len(A)
    print(f"nap f12 {A.shape} + {B.shape} {time.time() - t0:.0f}s", flush=True)
    P = np.r_[np.load(os.path.join(F.CD, "cat.npz"))["p"], M["p"]]; Y = np.r_[T["y"][:n0], M["y"]].astype(np.float32)
    fold = np.r_[T["fold"][:n0], M["fold"]]
    get = lambda b: np.concatenate([A[b[b < n0]], B[b[b >= n0] - n0]])  # noqa: E731  (b da sap xep tang)
    tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
    layers, head = F.mo_hinh(dev, torch.float16); W = F.trainable(layers, head)
    opt = torch.optim.AdamW([{"params": [p for n, p in W.items() if n.startswith("L.")], "lr": a.lr},
                             {"params": [head.w], "lr": 2e-2, "weight_decay": 0},
                             {"params": [p for n, p in W.items() if n.startswith("H.") and n != "H.w"], "lr": 1e-3}], weight_decay=0.01)
    spe = len(tr) // a.bs; steps = a.steps or a.ep * spe
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, 2e-2, 1e-3], total_steps=steps, pct_start=0.1)
    sc = torch.amp.GradScaler(); ck = os.path.join(CD, f"ck_ng{SFX}_f{f}.pt"); ep0 = 0
    if os.path.exists(ck):
        S = torch.load(ck, map_location=dev); [W[n].data.copy_(v) for n, v in S["W"].items()]
        opt.load_state_dict(S["opt"]); sch.load_state_dict(S["sch"]); sc.load_state_dict(S["sc"]); ep0 = S["ep"]; print(f"tiep tu epoch {ep0}", flush=True)
    st = 0; t0 = time.time()
    print(f"fold {f}: hoc {len(tr)} (moi {int((tr >= n0).sum())}, duong {int(Y[tr].sum())}), cham {len(te)}, {spe} buoc/epoch, tong {steps}", flush=True)
    for ep in range(ep0, a.ep):
        layers.train(); head.train(); rng = np.random.default_rng(1000 * f + ep + 100000 * F.SEED)
        for bi, b in enumerate(np.array_split(rng.permutation(tr), spe)):
            if a.steps and st >= a.steps:
                break
            b = np.sort(b); x = torch.from_numpy(get(b)).to(dev).float(); y = torch.from_numpy(Y[b]).to(dev)
            with torch.autocast(dev, torch.float16):
                lo = torch.nn.functional.binary_cross_entropy_with_logits(head(F.cua_so(F.chay_tren(layers, x), P[b]).float()), y)
            opt.zero_grad(set_to_none=True); sc.scale(lo).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(W.values()), 1.0); sc.step(opt); sc.update(); sch.step(); st += 1
            if bi % 300 == 0 or (a.steps and bi < 5):
                print(f"  ep {ep} buoc {bi}/{spe} loss {lo.item():.4f} {time.time() - t0:.0f}s VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
                      f"(reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
        if not a.steps:
            torch.save({"W": {n: p.detach() for n, p in W.items()}, "opt": opt.state_dict(), "sch": sch.state_dict(), "sc": sc.state_dict(), "ep": ep + 1}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    layers.eval(); head.eval(); o = np.full(len(te), np.nan, np.float32)
    with torch.no_grad(), torch.autocast(dev, torch.float16):
        for s in range(0, len(te), 64):
            b = te[s:s + 64]; x = torch.from_numpy(get(b)).to(dev).float()
            o[s:s + 64] = head(F.cua_so(F.chay_tren(layers, x), P[b]).float()).float().cpu().numpy()
    if a.steps:
        print(f"smoke xong {st} buoc, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})"); return
    mp = os.path.join(CD, f"m_ng{SFX}_f{f}.pt"); torch.save({n: p.detach().cpu() for n, p in W.items()}, mp + ".tmp"); os.replace(mp + ".tmp", mp)
    np.savez(ra.replace(".npz", ".tmp.npz"), te=te, o=o, n0=n0); os.replace(ra.replace(".npz", ".tmp.npz"), ra)
    A_ = (te < n0) & (T["nhom"][np.minimum(te, n0 - 1)] == "a"); m1 = te >= n0
    print(f"fold {f}: xong {time.time() - t0:.0f}s; AUC tam (a) {roc_auc_score(Y[te][A_], o[A_]):.3f}; AUC khoi moi {roc_auc_score(Y[te][m1], o[m1]) if len(set(Y[te][m1])) == 2 else float('nan'):.3f}; "
          f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)


def bao(a) -> None:
    from sklearn.metrics import roc_auc_score
    T = F.nap_tam(); n0 = len(T["id"]); M = pickle.load(open(os.path.join(CD, "bang.pkl"), "rb")); o = np.full(n0 + len(M["id"]), np.nan)
    for f in range(5):
        z = np.load(os.path.join(CD, f"oof_ng{SFX}_f{f}.npz")); o[z["te"]] = z["o"]
    assert not np.isnan(o).any()
    np.save(os.path.join(CD, f"oof_ft_ng{SFX}.npy"), o[:n0])
    ref = np.load(os.path.join(F.CD, f"oof_ft{SFX}.npy"))[:n0] if os.path.exists(os.path.join(F.CD, f"oof_ft{SFX}.npy")) else None
    y, vi = T["y"] == 1, T["vi"]; am = ~y & T["real"] & ~(T["vss"] & vi); A = T["nhom"] == "a"
    print(f"| tap (seed {F.SEED}) | n+ / n- | ng | ssl_ft cung seed |\n|---|---|---|---|")
    for lg, LL in (("vi", vi), ("en", ~vi)):
        for nm, G in (("(a) tat ca", A), ("(a) xoa_loi_ky", A & (T["kind"] == "xoa_loi_ky")), ("(b) tat ca", T["nhom"] == "b")):
            pos = G & LL & y; mm = pos | (G & LL & am) if nm != "(a) xoa_loi_ky" else pos | (A & LL & am)
            print(f"| {lg} {nm} | {pos.sum()} / {(mm & ~y).sum()} | {roc_auc_score(y[mm], o[:n0][mm]):.3f} | {roc_auc_score(y[mm], ref[mm]) if ref is not None else float('nan'):.3f} |")
    om = o[n0:]; ym = M["y"] == 1
    for lg in ("vi", "en"):
        LL = M["vi"] == (lg == "vi")
        neg = {"moi am": LL & ~ym, "doi chung goc (o)": LL & (M["nhom"] == "o"), "moc ghep (g)": LL & (M["nhom"] == "g")}
        print(f"- khoi moi {lg}: " + "; ".join(f"AUC xoa vs {k} {roc_auc_score(np.r_[np.ones((LL & ym).sum()), np.zeros(v.sum())], np.r_[om[LL & ym], om[v]]):.3f}" for k, v in neg.items()))


def selftest() -> None:
    o = np.full(5, np.nan); te = np.array([0, 3]); o[te] = [1.0, 2.0]; assert np.isnan(o[1]) and o[3] == 2.0
    A, B = np.arange(10)[:, None] * np.ones((1, 2)), 100 + np.arange(4)[:, None] * np.ones((1, 2)); n0 = 10
    b = np.array([2, 9, 11, 13]); g = np.concatenate([A[b[b < n0]], B[b[b >= n0] - n0]])
    assert list(g[:, 0]) == [2, 9, 101, 103]
    print("hoc_nguoi selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--ep", type=int, default=2); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    {"bang": bang, "cache": cache, "hoc": hoc, "bao": bao, "selftest": lambda a: selftest()}[a.cmd](a)
