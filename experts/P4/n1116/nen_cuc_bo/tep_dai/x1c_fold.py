# -*- coding: utf-8 -*-
"""nen_cuc_bo/tep_dai: BAN SAO experts/P4/n1113/x1_cao/x1c.py; chi doi: (1) KHO tuyet doi; (2) neu <D>/fold_c.npy co -> fold cua hang them = fold nguoi noi
(mo hinh fold k KHONG hoc hang them fold k -> cham tep cao fold k van OOF); thieu -> -1 nhu cu. Buoc fb cua ban goc khong dung (mau am do tep_dai/am_*.py sinh).
X1 + DU LIEU CAO 13/11 (CONTEXT #272): hoc lai dau X1 (Zipformer-vi 2 dau ghep / xoa, cong thuc x1.hoc giu nguyen) voi THEM cua so tu
3 bo cao tieng Viet (p4_cao_vi_dai, p4_cao_vi_hoithoai, p4_cao_vi_hoithoai_ngoaile; chi ban ghi dung_de_hoc):
  duong = moi moc that (ghep: start / end; xoa: joint) qua C.joints2;
  am    = cho lang (cuc tieu nang luong, < pct 20 cua tep) cach moi moc >= 1,5 s: 3 / tep sua, 10 / tep that.
Ban ghi moi mang fold = -1 -> nam o phia HOC cua MOI fold, khong bao gio o phia cham (OOF van tren bang X0 natvi / naten).
  fb                -> <D>/fb_c.npy, kz_c.npy, lab_c.npz, meta_c.json
  hoc --fold f      -> <D>/pred_f{f}.npy + m_f{f}.pt (giong x1.hoc; them hang moi vao tap hoc)
  suy               -> <D>/h6i8/pred_f{f}.npy: dau X1 moi tren bang ung vien xoa dung tren dinh int8 (n1113_h6i8/ung.pkl, fb_x.npy)"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.q03_xoa_tvien import x1 as X1  # noqa: E402  (bang X0 goc fp: CX / CD mac dinh)

D = os.environ.get("HN_D", os.path.join(C.P4, "cache", "n1113_x1_cao"))   # CONTEXT #282: HN_D / HN_XC doi thu muc (mac dinh nhu cu)
BO = ("p4_cao_vi_dai", "p4_cao_vi_hoithoai", "p4_cao_vi_hoithoai_ngoaile")
I8 = os.path.join(C.P4, "cache", "n1113_h6i8")


def cho_lang(x: np.ndarray, moc: list, n: int, rng) -> list:
    hop = 320; fr = x[: len(x) // hop * hop].reshape(-1, hop).astype(np.float64)
    e = np.sqrt(np.convolve((fr ** 2).mean(1), np.ones(5) / 5, "same") + 1e-10)
    t = np.arange(len(e)) * hop / 16000
    ok = (e < np.percentile(e, 20)) & (np.r_[True, e[1:] <= e[:-1]]) & (np.r_[e[:-1] <= e[1:], True]) & (t > 1.5) & (t < t[-1] - 1.5)
    for m in moc:
        ok &= np.abs(t - m) >= 1.5
    c = np.where(ok)[0]
    return sorted(rng.choice(t[c], size=min(n, len(c)), replace=False).tolist()) if len(c) else []


def fb(a) -> None:
    from v6.data.kiem_bo import dung_de_hoc
    AZ = X1.AZ; os.makedirs(D, exist_ok=True); rng = np.random.default_rng(0); t0 = time.time()
    F, K, Y, YX, meta = [], [], [], [], []
    for bo in BO:
        for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"))):
            if not dung_de_hoc(r) or r["meta"].get("lang") != "vi":
                continue
            p = os.path.normpath(os.path.join(C.BASE, "data_labels", "v6", r["wav"])); x = AZ.A1.doc_wav(p)
            g, xo = C.joints2(r["meta"]); moc = sorted(g + xo)
            am = cho_lang(x, moc, 10 if not moc else 3, rng)
            ts = [(m, int(m in g), int(m in xo)) for m in moc] + [(m, 0, 0) for m in am]
            ts = [(m, y, yx) for m, y, yx in ts if 1.0 < m < len(x) / 16000 - 1.0]
            if not ts:
                continue
            fr = np.array([int(round(m / C.DT)) for m, _, _ in ts])
            W, st, kk = AZ.cua_so(len(x), fr)
            if W != AZ.L:
                continue
            Fb = AZ.fbank([x[s:s + W] for s in st]); o = np.zeros((len(ts), 200, 80), np.float16); o[:, : Fb.shape[1]] = Fb[:, :200]
            F.append(o); K.append(AZ.k_ra(kk)); Y += [y for _, y, _ in ts]; YX += [z for _, _, z in ts]
            meta += [{"id": r["id"], "bo": bo, "t": m, "person": r["meta"].get("person")} for m, _, _ in ts]
    np.save(os.path.join(D, "fb_c.npy"), np.concatenate(F)); np.save(os.path.join(D, "kz_c.npy"), np.concatenate(K))
    np.savez(os.path.join(D, "lab_c.npz"), y=np.array(Y, np.int8), yx=np.array(YX, np.int8)); json.dump(meta, open(os.path.join(D, "meta_c.json"), "w"))
    print(f"fb cao: {len(Y)} cua so (ghep duong {sum(Y)}, xoa duong {sum(YX)}, am {len(Y) - sum(Y) - sum(YX)}), "
          f"{len({m['person'] for m in meta})} nguoi, {time.time() - t0:.0f}s", flush=True)


def hoc(a) -> None:
    import torch
    torch.manual_seed(a.seed); torch.set_num_threads(1)
    tx, nm, Y0, fold0, K0, get0 = X1.du_lieu()
    Fc = np.load(os.path.join(D, "fb_c.npy"), mmap_mode="r"); Kc = np.load(os.path.join(D, "kz_c.npy")); lc = np.load(os.path.join(D, "lab_c.npz"))
    n0 = len(Y0); Y = np.r_[Y0, np.stack([lc["y"], lc["yx"]], 1).astype(np.float32)]; K = np.r_[K0, Kc]; fold = np.r_[fold0, np.load(os.path.join(D, "fold_c.npy")) if os.path.exists(os.path.join(D, "fold_c.npy")) else np.full(len(Kc), -1)]
    get = lambda b: np.concatenate([get0(b[b < n0]), np.asarray(Fc[b[b >= n0] - n0], np.float32)]) if (b >= n0).any() else get0(b)  # noqa: E731
    tr = np.where(fold != a.fold)[0]; te = nm + np.where(tx["fold"] == a.fold)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = X1.AZ.mo_hinh(dev)
    m.h = torch.nn.Sequential(torch.nn.Linear(3 * 512, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2)).to(dev)
    enc = [p for n, p in m.named_parameters() if not n.startswith("h.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr}, {"params": m.h.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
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
    print(f"fold {a.fold}: hoc {len(tr)} (them cao {len(Kc)}), du doan {len(te)}; AUC dau xoa vi {au(vi):.3f}, en {au(~vi):.3f}; "
          f"{(time.time() - t0) / 60:.1f} phut; VRAM dinh {vram:.0f} MiB", flush=True)


def suy(a) -> None:
    import pickle
    import torch
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tx = pickle.load(open(os.path.join(I8, "ung.pkl"), "rb")); out_d = os.path.join(D, "h6i8"); os.makedirs(out_d, exist_ok=True)
    F = np.load(os.path.join(I8, "x1", "fb_x.npy"), mmap_mode="r"); K = np.load(os.path.join(I8, "x1", "kz_x.npy"))
    for f in range(5):
        m = X1.AZ.mo_hinh(dev, nap=False)
        m.h = torch.nn.Sequential(torch.nn.Linear(3 * 512, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2)).to(dev)
        m.load_state_dict(torch.load(os.path.join(D, f"m_f{f}.pt"), map_location=dev, weights_only=True)); m.eval()
        te = np.where(tx["fold"] == f)[0]; out = np.zeros((len(te), 2), np.float32)
        with torch.no_grad():
            for s in range(0, len(te), 64):
                b = te[s:s + 64]; out[s:s + 64] = m(torch.from_numpy(np.asarray(F[b], np.float32)).to(dev), torch.from_numpy(K[b]).to(dev)).cpu().numpy()
        np.save(os.path.join(out_d, f"pred_f{f}.npy"), np.c_[te, out[:, 1], out[:, 0]].astype(np.float64))
        print(f"suy fold {f}: {len(te)}", flush=True); del m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["fb", "hoc", "suy"]); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); {"fb": fb, "hoc": hoc, "suy": suy}[a.buoc](a)
