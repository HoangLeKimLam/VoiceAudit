# -*- coding: utf-8 -*-
"""P4 25/10 (CONTEXT §19.4) — DETECTOR CHI BIEN v2 tren khung XLS-R L12 PCA 64 (dong bang, cua he thong): Conv1D x3 (du) + BiLSTM -> 2 cot
(bien ghep, bien xoa), nhan = 1 trong +-80 ms quanh moi noi (+-4 khung, DKU ADD23), BCE pos_weight 8, AdamW 1e-3, cat 8 s.
Hoc: natvi / naten goc (+ tuy chon p4_hoc_bien: RIR ngau nhien / kenh / loc dai, + p4_hoc_bien_csm: noi hai tep that). OOF 5 fold theo nguoi
(mo hinh fold f hoc tren ban ghi person_fold != f, ke ca ban tang cuong — ban tang cuong cung fold voi tep goc).
  CUDA_VISIBLE_DEVICES=7 PYTHONPATH=. python experts/P4/hoc_bien_v2.py --tag v2a --aug           (+ tang cuong)
  CUDA_VISIBLE_DEVICES=7 PYTHONPATH=. python experts/P4/hoc_bien_v2.py --tag v2g                 (chi goc, doi chung)
  CUDA_VISIBLE_DEVICES=7 PYTHONPATH=. python experts/P4/hoc_bien_v2.py --tag v2k --them p4_hoc_khop   (+ noi khop dang song, CONTEXT §20)
  -> experts/P4/oof/bien_<tag>.pkl (natvi / naten) + bien_<tag>_<bo>.pkl (bo cham) ; mo hinh experts/P4/cache/bien_<tag>_f<k>.pt
  PYTHONPATH=. python experts/P4/hoc_bien_v2.py selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

from experts.P4 import common as C

CHAM = ("p4_catlang_B", "p4_dieukien", "p4_dieukien_kenh", "p4_dieukien_loc", "amilong", "p4_tepdai_dev_en", "p4_tepdai_dev_vi", "p4_xoakhop_mophong", "p4_khacnguoi_mophong",
        "p4_suatay_mophong", "p4_khacthietbi_mophong")
R_POS, CROP = 0.08, 400


def nhan(meta: dict, T: int) -> np.ndarray:
    """(T, 2) nhan bien ghep / xoa +-80 ms (ham thuan)."""
    y = np.zeros((T, 2), np.float32)
    t = (np.arange(T) + 0.5) * C.DT
    g, x = C.joints2(meta)
    for c, js in ((0, g), (1, x)):
        for j in js:
            y[np.abs(t - j) <= R_POS, c] = 1
    return y


def mang():
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self, d=64, h=128):
            super().__init__()
            self.inp = nn.Conv1d(d, h, 5, padding=2)
            self.blk = nn.ModuleList([nn.Sequential(nn.Conv1d(h, h, 5, padding=2), nn.BatchNorm1d(h), nn.GELU()) for _ in range(3)])
            self.rnn = nn.LSTM(h, h, batch_first=True, bidirectional=True)
            self.out = nn.Linear(2 * h, 2)

        def forward(self, x):                                       # x (B, T, d)
            z = self.inp(x.transpose(1, 2))
            for b in self.blk:
                z = z + b(z)
            z, _ = self.rnn(z.transpose(1, 2))
            return self.out(z)                                       # logit (B, T, 2)
    return Net()


def nap_bo(bo: str, chi_goc_nat: bool = False) -> dict:
    """{id: (meta, fold)} cho ban ghi co khung."""
    if bo == "nat":
        items = C.items_nat()
        return {i: (it["meta"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["wav"]
                and os.path.exists(os.path.join(C.D.FR, i + ".npy"))}
    recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
    return {r["id"]: (r["meta"], C.D.person_fold(r["meta"])) for r in recs if not r["meta"].get("lockbox") and os.path.exists(os.path.join(C.D.FR, r["id"] + ".npy"))}


def main() -> None:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--them", nargs="*", default=[], help="bo HOC them (vd p4_hoc_khop), cung fold theo nguoi cua tep goc")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--duoi", type=float, default=0.0, help="E3 buoc 2: lambda loss DUOI = softplus(m + mean top-k logit cho ngung tep that khong VSS - logit tai moi)")
    ap.add_argument("--duoi-k", dest="duoi_k", type=int, default=3)
    ap.add_argument("--duoi-m", dest="duoi_m", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    nat = nap_bo("nat")
    hoc = dict(nat)
    if a.aug:
        for bo in ("p4_hoc_bien", "p4_hoc_bien_csm"):
            hoc.update(nap_bo(bo))
    for bo in a.them:
        hoc.update(nap_bo(bo))
    X = {i: C.frames(i).astype(np.float16) for i in hoc}
    Y = {i: nhan(hoc[i][0], len(X[i])) for i in hoc}
    PM = {}
    if a.duoi > 0:                                                    # mat na cho ngung (khung 20 ms) tren tep THAT khong VSS cua natvi / naten
        import soundfile as sf
        from experts.P4.e2_sua_thuoc import db10, nguong_lang
        items_w = C.items_nat()
        for i, (m_, fo) in nat.items():
            if not m_.get("edits") and str(m_.get("source")) != "vss" and items_w.get(i, {}).get("wav"):
                x = sf.read(items_w[i]["wav"], dtype="float32")[0]
                e = db10(x); thr = nguong_lang(e)
                e2 = np.repeat(e, 1)[: 2 * (len(e) // 2)].reshape(-1, 2).max(1)    # 10 ms -> 20 ms (ca hai nua deu lang)
                pm = (e2 < thr).astype(np.float32)
                T = len(X[i]); PM[i] = np.pad(pm[:T], (0, max(0, T - len(pm))))
        print(f"loss duoi: lambda {a.duoi}, k {a.duoi_k}, m {a.duoi_m}; mat na ngung cho {len(PM)} tep that khong VSS", flush=True)
    allx = np.concatenate([X[i][::7].astype(np.float32) for i in list(nat)[::5]])
    mu, sd = allx.mean(0), allx.std(0) + 1e-6
    print(f"{a.tag}: hoc {len(hoc)} ban ghi ({len(nat)} goc), duong ghep {int(sum(Y[i][:, 0].sum() for i in hoc))} xoa {int(sum(Y[i][:, 1].sum() for i in hoc))} khung", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pw = torch.tensor([8.0, 8.0], device=dev)
    cham = {bo: nap_bo(bo) for bo in CHAM if os.path.exists(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"))}
    oof, out_b = {}, {bo: {} for bo in cham}

    def chay(net, x):
        with torch.no_grad():
            z = torch.from_numpy(((x.astype(np.float32) - mu) / sd))[None].to(dev)
            return torch.sigmoid(net(z))[0].cpu().numpy().astype(np.float16)

    for f in range(5):
        t0 = time.time()
        ids = [i for i in hoc if hoc[i][1] != f]
        net = mang().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        steps = a.epochs * (len(ids) // a.bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
        net.train()
        for ep in range(a.epochs):
            order = rng.permutation(len(ids)); tot = 0.0
            for b in range(len(ids) // a.bs):
                xb, yb, pb = [], [], []
                for k in order[b * a.bs:(b + 1) * a.bs]:
                    x, y = X[ids[k]], Y[ids[k]]
                    pmk = PM.get(ids[k], np.zeros(len(x), np.float32))
                    if len(x) > CROP:
                        s = int(rng.integers(len(x) - CROP + 1)); x, y, pmk = x[s:s + CROP], y[s:s + CROP], pmk[s:s + CROP]
                    pad = CROP - len(x)
                    xb.append(np.pad((x.astype(np.float32) - mu) / sd, ((0, pad), (0, 0))))
                    yb.append(np.pad(y, ((0, pad), (0, 0)), constant_values=-1))
                    pb.append(np.pad(pmk, (0, pad)))
                xb = torch.from_numpy(np.stack(xb)).to(dev); yb = torch.from_numpy(np.stack(yb)).to(dev)
                lo = net(xb); m = yb >= 0
                loss = torch.nn.functional.binary_cross_entropy_with_logits(lo[m.all(-1)], yb[m.all(-1)], pos_weight=pw)
                if a.duoi > 0:
                    pm_t = torch.from_numpy(np.stack(pb)).to(dev) > 0
                    neg = lo[pm_t]                                         # (N, 2) logit tai cho ngung tep that
                    for c in (0, 1):
                        has = (yb[..., c] == 1).any(1)
                        if neg.shape[0] >= a.duoi_k and has.any():
                            pos_c = lo[..., c].masked_fill(yb[..., c] != 1, -1e4).max(1).values[has]
                            thr = torch.topk(neg[:, c], a.duoi_k).values.mean()
                            loss = loss + a.duoi * torch.nn.functional.softplus(a.duoi_m + thr - pos_c).mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
                tot += float(loss)
            print(f"  fold {f} ep {ep} loss {tot / max(1, len(ids) // a.bs):.4f} ({time.time() - t0:.0f} s)", flush=True)
        net.eval()
        os.makedirs(os.path.join(C.P4, "cache"), exist_ok=True)
        torch.save({"sd": net.state_dict(), "mu": mu, "sd_x": sd}, os.path.join(C.P4, "cache", f"bien_{a.tag}_f{f}.pt"))
        for i, (m_, fo) in nat.items():
            if fo == f:
                oof[i] = chay(net, X[i] if i in X else C.frames(i))
        for bo, recs in cham.items():
            for i, (m_, fo) in recs.items():
                if fo == f:
                    out_b[bo][i] = chay(net, C.frames(i))
    C.save_oof(f"bien_{a.tag}", oof)
    for bo in cham:
        C.save_oof(f"bien_{a.tag}_{bo}", out_b[bo])
    print(f"-> oof/bien_{a.tag}.pkl ({len(oof)}) + {', '.join(f'{bo} {len(v)}' for bo, v in out_b.items())}", flush=True)


def selftest() -> None:
    import torch
    m = {"edits": [{"level2": "03_ghep_giong_that", "sub": "cat_bo", "kind": "segment", "start": 1.0, "end": 1.5, "joint": 1.2},
                   {"level2": "03_ghep_giong_that", "sub": "thay_that", "kind": "segment", "start": 3.0, "end": 4.0}]}
    y = nhan(m, 300)
    assert y[:, 1].sum() == 8 and y[:, 0].sum() == 16 and y[int(1.2 / C.DT), 1] == 1 and y[int(3.0 / C.DT), 0] == 1
    net = mang()
    out = net(torch.zeros(2, 100, 64))
    assert tuple(out.shape) == (2, 100, 2)
    print(f"hoc_bien_v2 selftest dat ({sum(p.numel() for p in net.parameters())} tham so)")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
