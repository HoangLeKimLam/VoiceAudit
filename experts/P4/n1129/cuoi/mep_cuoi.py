# -*- coding: utf-8 -*-
"""29/11 (CONTEXT #438): MEPD — đầu dò «mép kia» của dòng ghép, bản HỌC TOÀN BỘ DỮ LIỆU có LƯU TRỌNG SỐ (bản gốc `n1116/mep_ghep/doi.py` chỉ lưu OOF).
Cùng mô hình (`doi.dau`), cùng nhãn (`doi.nhan`), cùng siêu tham số (ep 6, bs 256, AdamW + OneCycle như `doi.hoc1`), biến thể `_d24` (dùng trong ứng viên,
`kh.py mep` đọc `doi_oof_d24.npy`). Đặc trưng: `cache/n1116_ssl_ghep/f_w2vbert.npy` (trích lại 29/11 bằng `ssl_ghep.py trich`).
  kiem : học lại OOF 5 fold y hệt `doi.hoc1` -> cache/n1129_cuoi/doi_oof_d24_kiem.npy, so `n1116_mep_ghep/doi_oof_d24.npy` (kiểm đặc trưng trích lại)
  cuoi : học trên MỌI hàng -> cache/n1129_cuoi/mep_d24_cuoi.pt {"state": state_dict, "NL", "D", "OFF", "tag"}
  python experts/P4/n1129/cuoi/mep_cuoi.py kiem|cuoi"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4.n1116.mep_ghep import doi as D  # noqa: E402

RA = os.path.join(KHO, "experts", "P4", "cache", "n1129_cuoi"); TAG = "_d24"


def nap():
    import torch
    T = pickle.load(open(os.path.join(D.SG, "tam.pkl"), "rb")); N = len(T["id"])
    F = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(D.SG, "f_w2vbert.npy"), mmap_mode="r")[:N]))
    dmax, ngan = D.BIEN[TAG]; OFF = D.off(dmax); y = D.nhan(dmax, ngan)[:N]
    return T, N, F, OFF, y


def hoc_mot(F, Y, tr, OFF, a, rng, dev):
    """= than vong lap trong doi.hoc1 cho mot tap hoc tr (cung thu tu goi rng / seed)."""
    import torch
    m = D.dau(F.shape[1], F.shape[3], OFF).to(dev); m.idx = m.idx.to(dev)
    opt = torch.optim.AdamW([{"params": [m.w], "lr": 2e-2, "weight_decay": 0}, {"params": [p for n, p in m.named_parameters() if n != "w"]}], 1e-3, weight_decay=0.01)
    nb = max(1, len(tr) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-2, 1e-3], total_steps=a.ep * nb, pct_start=0.1)
    m.train(); lo = None
    for _ in range(a.ep):
        for b in np.array_split(rng.permutation(tr), nb):
            b = torch.from_numpy(b)
            with torch.autocast(dev, torch.float16, enabled=dev == "cuda"):
                lo = torch.nn.functional.cross_entropy(m(F[b].to(dev).float()).float(), Y[b].to(dev))
            opt.zero_grad(); lo.backward(); opt.step(); sch.step()
    m.eval(); return m, lo


def kiem(a) -> None:
    import torch
    torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    T, N, F, OFF, y = nap(); fold = T["fold"][:N]; Y = torch.from_numpy(y); oof = np.full((N, 1 + len(OFF)), np.nan, np.float32); rng = np.random.default_rng(0)
    torch.manual_seed(0)
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        m, lo = hoc_mot(F, Y, tr, OFF, a, rng, dev)
        with torch.no_grad():
            for s in range(0, len(te), 512):
                b = torch.from_numpy(te[s:s + 512]); oof[te[s:s + 512]] = torch.softmax(m(F[b].to(dev).float()).float(), 1).cpu().numpy()
        print(f"fold {f}: hoc {len(tr)}, cham {len(te)}, loss {lo.item():.4f}, {time.time() - t0:.0f}s", flush=True)
    os.makedirs(RA, exist_ok=True); np.save(os.path.join(RA, "doi_oof_d24_kiem.npy"), oof)
    goc = np.load(os.path.join(D.CD, "doi_oof_d24.npy")); n = min(len(goc), len(oof))
    a0, a1 = goc[:n], oof[:n]; ok = ~np.isnan(a0).any(1) & ~np.isnan(a1).any(1)
    khong0, khong1 = a0[ok, 0], a1[ok, 0]; arg0, arg1 = a0[ok].argmax(1), a1[ok].argmax(1)
    print(f"kiem d24: {ok.sum()} hang; P(khong) tuong quan {np.corrcoef(khong0, khong1)[0, 1]:.4f}, max |d| {np.abs(khong0 - khong1).max():.4f}; "
          f"argmax trung {np.mean(arg0 == arg1):.4f}; quyet dinh (P(khong) < 0,5) trung {np.mean((khong0 < 0.5) == (khong1 < 0.5)):.4f}", flush=True)


def cuoi(a) -> None:
    import torch
    torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    T, N, F, OFF, y = nap(); Y = torch.from_numpy(y); rng = np.random.default_rng(0)
    m, lo = hoc_mot(F, Y, np.arange(N), OFF, a, rng, dev)
    os.makedirs(RA, exist_ok=True); p = os.path.join(RA, "mep_d24_cuoi.pt")
    torch.save({"state": {k: v.detach().cpu() for k, v in m.state_dict().items()}, "NL": F.shape[1], "D": F.shape[3], "OFF": OFF, "tag": TAG,
                "ep": a.ep, "bs": a.bs, "n_hang": int(N)}, p + ".tmp")
    os.replace(p + ".tmp", p); print(f"cuoi d24: hoc {N} hang, loss {lo.item():.4f}, {time.time() - t0:.0f}s -> {p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["kiem", "cuoi"]); ap.add_argument("--ep", type=int, default=6); ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args(); {"kiem": kiem, "cuoi": cuoi}[a.cmd](a)
