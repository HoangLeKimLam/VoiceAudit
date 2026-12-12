# -*- coding: utf-8 -*-
"""P5 · E6T (05/12): DAU RA NHIN THEO THOI GIAN tren cung dac trung / du lieu voi E6 (train.py) - thay MLP tung khung + TB truot 5 khung
bang TCN nho (Linear 1024->256, 4 khoi Conv1d k=5 gian 1/2/4/8, tam nhin ~61 khung = 1,2 s). Ly do: ngan sach RTF 0,06 chan them backbone,
nhung dau ra chi ton ~0,005 (P0 do E6 5 fold) -> tang suc o dau ra gan nhu mien phi.
Du lieu / fold / nhan / bo nguon / giu ho: DUNG items() cua train.py (cung bien moi truong P5_E6_*).
Trong so khung = TY LE HIEU DUNG cua E6 (E6 lay mau): duong 1 · am thuong NEG_KEEP · am kho cuc bo W_KHO · doi giong ca tep VC_KEEP*W_KHO
· 02 toan cuc khac NEG_KEEP*W_KHO · khung lang trong vung may cua bo moi 0.
Hoc tren khuc 8 s (40 % quanh doan may, 30 % quanh vung sua khong phai may, 30 % ngau nhien). 5 fold theo nguoi, luu trong so moi fold.
  CUDA_VISIBLE_DEVICES=0 P5_TAG=_t4bT P5_E6_LUU=1 ... .venv_gpu/bin/python experts/P5/e6_l4/train_tcn.py
Ra: oof_e6{TAG}.pkl {id: (T, 1) float16} + items_e6{TAG}.json (cung dang train.py -> dung lai chuoi cham)."""
from __future__ import annotations

import importlib.util as iu
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sp = iu.spec_from_file_location("e6_train", os.path.join(HERE, "train.py"))
E6 = iu.module_from_spec(sp); sp.loader.exec_module(E6)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

D, TTS = E6.D, E6.TTS
EP = int(os.environ.get("P5_T_EP", "8"))
CROP = int(os.environ.get("P5_T_CROP", "400"))            # 8 s
BS = 32
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
# 07/12: P5_E6_IM_TRONG=<trong so> -> khung IM LANG nam BEN TRONG doan may (hai ben la khung may co tieng) la DUONG voi trong so nay (mac dinh 0 = bo
# qua nhu cu). Ly do: doan may natvi dai TB 2,3 s, 23-74 % co ngat nghi ben trong; bo P5 dai ~1 s, 5-10 % -> diem tut o cho ngat, thuoc cat dong lam doi (Req 10).
IM_TRONG = float(os.environ.get("P5_E6_IM_TRONG", "0"))
# 07/12: P5_T_DIL=1,2,4,8,16 -> them khoi gian 16 (truong nhin +-0,6 s -> +-1,2 s) de noi duoc cho ngat dai hon
DIL = tuple(int(x) for x in os.environ.get("P5_T_DIL", "1,2,4,8").split(","))
DROP = float(os.environ.get("P5_T_DROP", "0.2"))          # 07/12: dieu chuan (loss hoc cuoi luot ~0,007 = thuoc long tap hoc); thu 0,4


def z_of(i: str) -> np.ndarray:
    z = E6._nap(i)
    return z - z.mean(0, keepdims=True)                      # tru TB theo tep nhu E6; KHONG lam muot (TCN tu hoc)


def nhan(i: str, v: dict, T: int):
    """(y, w, vung_may, vung_kho): nhan khung + trong so hieu dung cua E6."""
    y = E6.frame_labels(v["meta"], T).astype(np.float32)
    tt = (np.arange(T) + 0.5) * D.DT
    w = np.where(y > 0, 1.0, E6.NEG_KEEP).astype(np.float32)
    kho = np.zeros(T, bool)
    for e in v["meta"].get("edits", []):
        L2 = e.get("level2")
        if L2 != TTS and e.get("start") is not None and e.get("end") is not None:
            m = (tt >= e["start"] - 0.1) & (tt <= e["end"] + 0.1) & (y == 0)
            w[m] = E6.W_KHO; kho |= m
        elif L2 != TTS and str(L2 or "").startswith("02"):
            vc = E6.VC_KEEP if L2 == "02_giong_toan_cuc" else E6.NEG_KEEP
            m = (y == 0) & ~kho
            w[m] = np.maximum(w[m], vc * E6.W_KHO); kho |= (y == 0)
    if v["wav"] and y.any():
        sil = E6.silent(v["wav"], T) & (y > 0)
        w[sil] = 0.0
        if IM_TRONG > 0 and sil.any():
            e = np.diff(np.r_[0, sil.astype(np.int8), 0])
            for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0]):
                if a > 0 and b < T and y[a - 1] > 0 and y[b] > 0:
                    w[a:b] = IM_TRONG
    return y, w, y > 0, kho


class TCN(nn.Module):
    def __init__(self, d_in: int, h: int = 256, dil: tuple = (1, 2, 4, 8), drop: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(drop))
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(h, h, 5, padding=2 * d, dilation=d), nn.GroupNorm(1, h), nn.GELU(), nn.Dropout(drop))
                                     for d in dil])
        self.out = nn.Linear(h, 1)

    def forward(self, x):                                       # x (B, T, D) -> (B, T) logit
        h = self.inp(x).transpose(1, 2)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h.transpose(1, 2))[..., 0]


def main() -> None:
    t0 = time.time()
    it = E6.items()
    ids = sorted(i for i, v in it.items() if v["train"])
    SMOKE = bool(os.environ.get("P5_T_SMOKE"))
    if SMOKE:                                                   # chay thu: 300 tep hoc, 1 fold, suy luan 50 tep
        ids = ids[::max(1, len(ids) // 300)]
        it = {i: it[i] for i in ids + [i for i, v in it.items() if not v["train"]][:50]}
    print(f"{len(it)} tep · hoc {len(ids)} · chi cham {len(it) - len(ids)}", flush=True)
    Z, Y, W, CM, CK, F = {}, {}, {}, {}, {}, {}
    for n, i in enumerate(ids):
        z = z_of(i).astype(np.float16)
        y, w, may, kho = nhan(i, it[i], len(z))
        Z[i], Y[i], W[i], F[i] = z, y, w, it[i]["fold"]
        CM[i], CK[i] = np.where(may)[0], np.where(kho)[0]
        if (n + 1) % 3000 == 0:
            print(f"  nap {n + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    npos = sum(float((Y[i] * W[i]).sum()) for i in ids); nneg = sum(float(((1 - Y[i]) * W[i]).sum()) for i in ids)
    print(f"nap xong {time.time() - t0:.0f}s · trong so duong {npos:.0f} am {nneg:.0f}", flush=True)
    dim = next(iter(Z.values())).shape[1]

    def khuc(i: str, rng) -> tuple:
        T = len(Z[i]); r = rng.random()
        pool = CM[i] if r < 0.4 and len(CM[i]) else (CK[i] if r < 0.7 and len(CK[i]) else None)
        c = int(rng.choice(pool)) if pool is not None else int(rng.integers(0, T))
        c += int(rng.integers(-CROP // 4, CROP // 4 + 1))
        a = int(np.clip(c - CROP // 2, 0, max(0, T - CROP)))
        return a, min(T, a + CROP)

    oof = {}
    for f in (range(1) if SMOKE else range(5)):
        torch.manual_seed(SEED + f); rng = np.random.default_rng(SEED + f)
        tr = [i for i in ids if F[i] != f]
        s1 = np.zeros(dim); s2 = np.zeros(dim); nn_ = 0
        for i in tr[::5]:
            x = Z[i].astype(np.float64); s1 += x.sum(0); s2 += (x ** 2).sum(0); nn_ += len(x)
        mu = (s1 / nn_).astype(np.float32); sd = (np.sqrt(np.maximum(s2 / nn_ - (s1 / nn_) ** 2, 0)) + 1e-4).astype(np.float32)
        mu_t, sd_t = torch.from_numpy(mu).to(DEV), torch.from_numpy(sd).to(DEV)
        pp = sum(float((Y[i] * W[i]).sum()) for i in tr); pn = sum(float(((1 - Y[i]) * W[i]).sum()) for i in tr)
        pw = torch.tensor(pn / max(pp, 1) / 4, device=DEV)    # nhu E6: (am / duong) / 4
        net = TCN(dim, dil=DIL, drop=DROP).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        steps = EP * ((len(tr) + BS - 1) // BS)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
        for ep in range(EP):
            net.train(); perm = rng.permutation(len(tr)); tot = 0.0; nb = 0
            for b in range(0, len(perm), BS):
                bi = [tr[k] for k in perm[b:b + BS]]
                seg = [(i,) + khuc(i, rng) for i in bi]
                L = max(e - a for _, a, e in seg)
                xb = np.zeros((len(seg), L, dim), np.float16); yb = np.zeros((len(seg), L), np.float32); wb = np.zeros((len(seg), L), np.float32)
                for k, (i, a, e) in enumerate(seg):
                    xb[k, :e - a] = Z[i][a:e]; yb[k, :e - a] = Y[i][a:e]; wb[k, :e - a] = W[i][a:e]
                x = (torch.from_numpy(xb).to(DEV).float() - mu_t) / sd_t
                yt, wt = torch.from_numpy(yb).to(DEV), torch.from_numpy(wb).to(DEV)
                lo = nn.functional.binary_cross_entropy_with_logits(net(x), yt, pos_weight=pw, reduction="none")
                loss = (lo * wt).sum() / wt.sum().clamp_min(1)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
                tot += float(loss); nb += 1
            print(f"  fold {f + 1} ep {ep + 1} loss {tot / nb:.4f} {time.time() - t0:.0f}s", flush=True)
        net.eval()
        if os.environ.get("P5_E6_LUU"):
            os.makedirs(os.path.join(HERE, "weights"), exist_ok=True)
            torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}, "mu": mu, "sd": sd, "fold": f,
                        "cfg": {"FR": [os.path.basename(p) for p in E6.FRS], "W_KHO": E6.W_KHO, "NEG_KEEP": E6.NEG_KEEP, "VC_KEEP": E6.VC_KEEP, "IM_TRONG": IM_TRONG, "DIL": list(DIL), "DROP": DROP,
                                "BO_NGUON": sorted(E6.BO_NGUON), "GIU_HO": sorted(E6.GIU_HO), "EP": EP, "CROP": CROP, "SEED": SEED,
                                "kien_truc": "TCN: Linear(D,256)-GELU-Drop0.2 + 4x[Conv1d(256,256,5,dil 1/2/4/8)-GN-GELU-Drop0.2, du] + Linear(256,1); dau vao = z - TB tep, chuan hoa mu/sd"}},
                       os.path.join(HERE, "weights", f"e6{E6.TAG}_f{f}.pt"))
        with torch.inference_mode():
            for i in (i for i, v in it.items() if v["fold"] == f):
                z = Z[i] if i in Z else z_of(i).astype(np.float16)
                x = (torch.from_numpy(z).to(DEV).float()[None] - mu_t) / sd_t
                oof[i] = torch.sigmoid(net(x))[0].cpu().numpy()[:, None].astype(np.float16)
        print(f"  fold {f + 1} xong suy luan {time.time() - t0:.0f}s", flush=True)
    if SMOKE:
        print("SMOKE ok", len(oof), next(iter(oof.values())).shape, flush=True); return
    pickle.dump(oof, open(os.path.join(HERE, f"oof_e6{E6.TAG}.pkl"), "wb"))
    json.dump({i: {k: v[k] for k in ("set", "fold", "train", "lang")} for i, v in it.items()},
              open(os.path.join(HERE, f"items_e6{E6.TAG}.json"), "w"))
    print(f"xong {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
