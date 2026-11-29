# -*- coding: utf-8 -*-
"""mep_ghep buoc 2b: BO DOAN MEP KIA cho dinh cot ghep. Moi tam (ung vien h32_bag3 + moc ghep that, dac trung w2v-BERT 2.0 dong bang da trich
cua ssl_ghep: cache/n1116_ssl_ghep/f_w2vbert.npy (N, 4 tang, +-25 khung, 1024)): softmax 25 lop = {khong co mep kia trong 3-14 khung} U {lech d
khung, 3 <= |d| <= 14}. Nhan: tam cach mep cua thao tac ghep dai < 0,3 s <= 0,1 s -> d = mep kia - tam; con lai -> 'khong'. OOF 5 fold theo nguoi.
  hoc : (GPU) moi bien the BIEN (d14: lech <= 14 khung / thao tac < 0,3 s; _d24: <= 24 khung / < 0,5 s) -> cache/n1116_mep_ghep/doi_oof<tag>.npy
  bao : do chinh xac OOF (CPU)
  day : --s vft4v --ra mepd: cot 0 = h32tr3_<s> + dinh phu ALPHA x dinh neo tai d* neu P(khong) < 0,5 (dat truoc) -> oof/mepd_<s>.pkl
  python experts/P4/n1116/mep_ghep/doi.py hoc|bao|day [...]"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1116_mep_ghep")
SG = os.path.join(C.P4, "cache", "n1116_ssl_ghep")
UNG = os.path.join(C.P4, "cache", "n1115_tr_zip", "zc", "h32_bag3", "ung.pkl")
HW, DMIN, TOLC = 25, 3, 0.1
BIEN = {"": (14, 0.3), "_d24": (24, 0.5)}                            # tag -> (lech toi da khung, thao tac ghep ngan hon NGAN giay)


def off(dmax: int) -> list:
    return [d for d in range(-dmax, dmax + 1) if abs(d) >= DMIN]      # lop 0 = khong, lop k = off[k - 1]
ALPHA, PMIN = 0.5, 0.5                                                # dat truoc (BAO §1)


def nhan(dmax: int = 14, ngan: float = 0.3) -> np.ndarray:
    """lop (0 = khong, k >= 1 = OFF[k-1]) cho moi hang cua ssl_ghep/tam.pkl."""
    from v6.natural import req_check as RC
    T = pickle.load(open(os.path.join(SG, "tam.pkl"), "rb")); items = C.items_nat()
    E = {}
    for i in set(T["id"].tolist()):
        m = items[i]["meta"]
        E[i] = [(float(e["start"]), float(e["end"])) for e in m.get("edits", []) if RC.is_segment(e) and RC.edit_type(e) == "ghep"
                and float(e["end"]) - float(e["start"]) < ngan]
    y = np.zeros(len(T["id"]), int)
    for n, (i, tc) in enumerate(zip(T["id"], T["tc"])):
        for s, e in E[i]:
            o = e if abs(tc - s) <= TOLC and abs(tc - s) <= abs(tc - e) else s if abs(tc - e) <= TOLC else None
            if o is None:
                continue
            d = int(round((o - tc) / C.DT))
            if DMIN <= abs(d) <= dmax:
                y[n] = off(dmax).index(d) + 1
            break
    return y


def dau(NL, D, OFF):
    import torch
    nn = torch.nn

    class Dau(nn.Module):                     # nhu ssl_lon.dau nhung logit THEO KHUNG cho 24 lech + 1 logit 'khong' tu pool
        def __init__(s):
            super().__init__()
            s.w = nn.Parameter(torch.zeros(NL)); s.ln = nn.LayerNorm(D); s.p = nn.Linear(D, 128)
            s.c = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2), nn.GELU(), nn.Dropout(0.2), nn.Conv1d(128, 128, 5, padding=2), nn.GELU())
            s.f = nn.Linear(256, 1); s.a = nn.Linear(128, 1); s.o = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 1))
            s.idx = torch.tensor([HW + d for d in OFF])

        def forward(s, x):
            h = (torch.softmax(s.w, 0)[None, :, None, None] * x).sum(1)
            h = s.c(s.p(s.ln(h)).transpose(1, 2)).transpose(1, 2)                       # (B, 51, 128)
            mid = h[:, HW - 1:HW + 2].mean(1)
            fr = s.f(torch.cat([h[:, s.idx], mid[:, None].expand(-1, len(OFF), -1)], 2))[..., 0]   # (B, 24)
            at = torch.softmax(s.a(h), 1)
            k0 = s.o(torch.cat([(at * h).sum(1), mid], 1))                              # (B, 1)
            return torch.cat([k0, fr], 1)
    return Dau()


def hoc(a) -> None:
    import torch
    torch.manual_seed(0); torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = pickle.load(open(os.path.join(SG, "tam.pkl"), "rb")); N = a.lim or len(T["id"]); fold = T["fold"][:N]
    t0 = time.time()
    F = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(SG, "f_w2vbert.npy"), mmap_mode="r")[:N]))
    print(f"nap {tuple(F.shape)} {time.time() - t0:.0f}s", flush=True)
    for tag in a.bien:
        hoc1(a, tag, F, T, fold, N, t0)
        a.tag = tag; bao(a)


def hoc1(a, tag, F, T, fold, N, t0) -> None:
    import torch
    torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
    dmax, ngan = BIEN[tag]; OFF = off(dmax); y = nhan(dmax, ngan)[:N]
    print(f"[{tag or 'd14'}] nhan: {N} tam, co mep kia {int((y > 0).sum())} (vi {int(((y > 0) & T['vi'][:N]).sum())})", flush=True)
    Y = torch.from_numpy(y); oof = np.full((N, 1 + len(OFF)), np.nan, np.float32); rng = np.random.default_rng(0)
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        m = dau(F.shape[1], F.shape[3], OFF).to(dev); m.idx = m.idx.to(dev)
        opt = torch.optim.AdamW([{"params": [m.w], "lr": 2e-2, "weight_decay": 0}, {"params": [p for n, p in m.named_parameters() if n != "w"]}], 1e-3, weight_decay=0.01)
        nb = max(1, len(tr) // a.bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-2, 1e-3], total_steps=a.ep * nb, pct_start=0.1)
        m.train()
        for _ in range(a.ep):
            for b in np.array_split(rng.permutation(tr), nb):
                b = torch.from_numpy(b)
                with torch.autocast(dev, torch.float16, enabled=dev == "cuda"):
                    lo = torch.nn.functional.cross_entropy(m(F[b].to(dev).float()).float(), Y[b].to(dev))
                opt.zero_grad(); lo.backward(); opt.step(); sch.step()
        m.eval()
        with torch.no_grad():
            for s in range(0, len(te), 512):
                b = torch.from_numpy(te[s:s + 512]); oof[te[s:s + 512]] = torch.softmax(m(F[b].to(dev).float()).float(), 1).cpu().numpy()
        print(f"fold {f}: hoc {len(tr)}, cham {len(te)}, loss cuoi {lo.item():.4f}, {time.time() - t0:.0f}s, "
              f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20 if dev == 'cuda' else 0:.0f} MiB", flush=True)
    np.save(os.path.join(CD, f"doi_oof{tag}.npy"), oof)


def bao(a) -> None:
    T = pickle.load(open(os.path.join(SG, "tam.pkl"), "rb")); dmax, ngan = BIEN[a.tag]; OFF = off(dmax)
    P = np.load(os.path.join(CD, f"doi_oof{a.tag}.npy")); N = len(P); y = nhan(dmax, ngan)[:N]
    print(f"[{a.tag or 'd14'}] lech <= {dmax} khung, thao tac < {ngan} s", flush=True)
    ok = ~T["vss"][:N]
    for nm, m in (("vi", T["vi"][:N] & ok), ("en", ~T["vi"][:N] & ok)):
        for g in ("a", "b"):
            mm = m & (T["nhom"][:N] == g)
            pos, neg = mm & (y > 0), mm & (y == 0)
            k = P.argmax(1); bao_co = P[:, 0] < PMIN
            dk = np.array([OFF[j - 1] if j > 0 else 0 for j in P[:, 1:].argmax(1) + 1]); dy = np.array([OFF[j - 1] if j > 0 else 0 for j in y])
            print(f"{nm} nhom {g}: co mep kia {pos.sum()}, khong {neg.sum()} | P(khong)<{PMIN}: duong {bao_co[pos].mean():.3f} am {bao_co[neg].mean():.3f}"
                  f" | duong & bao: dung phia {np.mean(np.sign(dk[pos & bao_co]) == np.sign(dy[pos & bao_co])):.3f}, |lech| <= 2 khung "
                  f"{np.mean(np.abs(dk[pos & bao_co] - dy[pos & bao_co]) <= 2):.3f}, argmax dung lop {np.mean(k[pos] == y[pos]):.3f}", flush=True)


def day(a) -> None:
    """cot 0 = h32tr3_<s> + dinh phu; cac cot khac giu nguyen (ghep_thu chi lay cot 0)."""
    from experts.P4.n1111.m01_nen_vi.a1 import dinh
    u = pickle.load(open(UNG, "rb")); P = np.load(os.path.join(CD, f"doi_oof{a.tag}.npy"))[: len(u["id"])]; OFF = off(BIEN[a.tag][0])
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(u["id"], u["t"]))}
    for s in a.s:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"h32tr3_{s}.pkl"), "rb")); out = {}; n = [0, 0, 0]
        for i, sc in v.items():
            sc = np.asarray(sc, np.float32).copy(); c0 = sc[:, 0].copy(); nc = c0.copy(); T = len(c0)
            for t in dinh(c0):
                k = next((key[(i, int(t) + d)] for d in (0, 1, -1, 2, -2) if (i, int(t) + d) in key), None)
                if k is None:
                    n[2] += 1; continue
                if P[k, 0] >= PMIN:
                    n[1] += 1; continue
                q = int(t) + OFF[int(P[k, 1:].argmax())]; v0 = ALPHA * c0[t]
                for d, f in ((0, 1.0), (-1, .7), (1, .7)):
                    if 0 <= q + d < T and abs(q + d - t) > 1:
                        nc[q + d] = max(nc[q + d], f * v0)
                n[0] += 1
            assert nc.max() <= c0.max() + 1e-6
            sc[:, 0] = nc; out[i] = sc
        p = C.save_oof(f"{a.ra}_{s}", out)
        print(f"day {s}: dinh phu {n[0]}, khong (P>=PMIN) {n[1]}, khong khop ung vien {n[2]} -> {p}", flush=True)


def selftest() -> None:
    import torch
    for dm in (14, 24):
        O = off(dm); m = dau(4, 16, O); o = m(torch.randn(3, 4, 2 * HW + 1, 16))
        assert o.shape == (3, 1 + len(O)) and O[0] == -dm and 0 not in O and max(m.idx) <= 2 * HW
    print("doi selftest dat")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["hoc", "bao", "day", "selftest"])
    ap.add_argument("--ep", type=int, default=6); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--tag", default="", choices=list(BIEN)); ap.add_argument("--bien", nargs="+", default=list(BIEN)); ap.add_argument("--s", nargs="+", default=["vft4v", "vft4vs1", "vft4vs2"]); ap.add_argument("--ra", default="mepd")
    a = ap.parse_args()
    {"hoc": hoc, "bao": bao, "day": day, "selftest": lambda a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
