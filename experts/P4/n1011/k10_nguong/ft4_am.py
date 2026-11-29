# -*- coding: utf-8 -*-
"""k10_nguong (11/11) — BAN CHEP experts/P4/ft4.py (khong sua tep goc). Them, qua bien moi truong:
  K10_AM=<manifest.json>  tap hoc am kho them (tep that YouTube vi, dung_yodas.py) — chi vao tap hoc (fold != F), set v6x_k10am
  K10_AM_K=<k>            lap lai k lan cac tep that vi goc (natvi + v6x_k10am) trong tap hoc (am kho dung mien)
  K10_INIT=<tag>          khoi tao tro tu ft_<tag>_f<F>.pt (hoc tiep FT-4v), K10_HLR = lr dau (mac dinh 1,5e-3)
Phan con lai = ft4.py:
P4 - FT-4 (lanes/P4/NGHIEN_CUU_0911.md pha B; h06 + h07): cong thuc B (hoc ca tang 7-12, CE, lr 3e-5) + NHAT QUAN sach -> bien dang:
moi lo hoc them ban BIEN DANG cung moc thoi gian (vang RIR bac day du rir_bank / on MUSAN 5-20 dB / WebRTC NS 2 + AGC / bang hep 3,4 kHz + on /
vang + on), loss = CE(sach) + CE(bien dang) + LAM * KL(p_sach.detach() || p_bien_dang) — nhanh sach lam thay (h06: chung cat kho -> vang;
h07: diem XLS-R la noi mat thong tin qua kenh). Ngan hang bien dang KHAC tham so bo cham (p4_dieukien: ShoeBox co dinh, on MUSAN 10 / 25 dB).
Lop boc ft3.py (khong sua ma P0); checkpoint cung dinh dang -> eval / chambo dung ft3.py.
  FT_MEM_FRAC=0.45 [FT3_THEM=p4_hoc_ft3] CUDA_VISIBLE_DEVICES=k .venv/bin/python experts/P4/ft4.py --fold 0 --tag ft4 [--lam 1.0]
  .venv/bin/python experts/P4/ft4.py selftest"""
from __future__ import annotations

import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # experts/P4
import ft3 as F3  # noqa: E402  (nap v6 cua he thong P0 + va setup / light_items cho FT3_THEM)
import json  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

FTM = F3.FTM
_li = FTM.light_items                                                     # = F3.light_items (da co FT3_THEM)


def light_items() -> dict:
    items = _li()
    p = os.environ.get("K10_AM", "")
    if p:
        for e in json.load(open(p, encoding="utf-8")):
            m = e["meta"]
            assert not m.get("level2") and not m.get("lockbox"), e["id"]
            items[e["id"]] = {"set": "v6x_k10am", "kind": e["kind"], "cfg": "goc", "fold": F3.D.person_fold(m), "real": True, "wav": e["wav"],
                              "meta": {k: m[k] for k in FTM.KEEP_META if k in m}}
    return items


FTM.light_items = light_items
KHO = F3.KHO
SR = 16000
import importlib.util  # noqa: E402
_sp = importlib.util.spec_from_file_location("p4_channels", os.path.join(KHO, "v6", "phone", "channels.py"))   # v6.phone cua kho P4 (he thong P0 khong co)
CH = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(CH)

BANK = np.load(os.path.join(KHO, "experts", "P4", "cache", os.environ.get("FT4_BANK", "rir_bank.npz")), allow_pickle=True)["h"]   # FT-4v: rir_bank_day.npz (rir_day.py)
NZ = sorted(glob.glob(os.path.join(KHO, "data", "musan_noise", "noise", "**", "*.wav"), recursive=True))
_nz_cache: dict = {}


def _on(n: int, rng: np.random.Generator) -> np.ndarray:
    p = NZ[rng.integers(len(NZ))]
    if p not in _nz_cache:
        z, sr = sf.read(p, dtype="float32")
        z = z.mean(1) if z.ndim > 1 else z
        if sr != SR:
            from scipy.signal import resample_poly
            z = resample_poly(z, SR, sr).astype(np.float32)
        _nz_cache[p] = z
    z = _nz_cache[p]
    if len(z) < n:
        z = np.tile(z, n // len(z) + 1)
    o = rng.integers(len(z) - n + 1)
    return z[o:o + n]


def them_on(x: np.ndarray, rng: np.random.Generator, lo: float = 5, hi: float = 20) -> np.ndarray:
    nz = _on(len(x), rng)
    g = np.sqrt((x ** 2).mean() / ((nz ** 2).mean() + 1e-12) / 10 ** (rng.uniform(lo, hi) / 10))
    return (x + g * nz).astype(np.float32)


def vang(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from scipy.signal import fftconvolve
    h = np.asarray(BANK[rng.integers(len(BANK))], np.float32)
    k0 = int(np.argmax(np.abs(h)))                                    # cat tai duong truc tiep -> giu moc thoi gian
    w = fftconvolve(x, h[k0:])[:len(x)].astype(np.float32)
    return w / (np.abs(w).max() + 1e-9) * max(float(np.abs(x).max()), 1e-3)


def bang_hep(x: np.ndarray) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(6, [300, 3400], "bandpass", fs=SR, output="sos"), x).astype(np.float32)


KIEU = tuple((k, float(v)) for k, v in (x.split(":") for x in os.environ.get("FT4_KIEU", "vang:0.30,on:0.20,ns2agc:0.20,hep_on:0.15,vang_on:0.15").split(",")))


def bien_dang(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """mot ban bien dang CUNG DO DAI, cung moc thoi gian (ham thuan theo rng)."""
    k = KIEU[rng.choice(len(KIEU), p=[p for _, p in KIEU])][0]
    if k == "vang":
        y = vang(x, rng)
    elif k == "on":
        y = them_on(x, rng)
    elif k == "ns2agc":
        y = CH.webrtc(them_on(x, rng, 10, 30), 2, True)
    elif k == "hep_on":
        y = bang_hep(them_on(x, rng, 10, 30))
    else:
        y = them_on(vang(x, rng), rng, 10, 25)
    y = np.asarray(y, np.float32)[:len(x)]
    return (np.pad(y, (0, len(x) - len(y))) if len(y) < len(x) else y), k


def train4(fold: int, tag: str, lam: float, n_layers: int = 6, epochs: int = 8, bs: int = 4, crop: int = 4, lr: float = 3e-5, rank: int = 0, thay: str = "") -> None:
    """thay = tag thay (vd ft3d): FT-4v (h06 I1) — loss = CE(tro(sach)) + lam * KL(thay(sach) || tro(bien dang)); thay dong bang, cung fold."""
    import torch
    import torch.nn.functional as Fn
    from torch import nn
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(100 + fold + F3.OFF)
    FTM.cap_gpu_memory()
    items, wp, tr, te, _ = FTM.setup(fold, 0)
    N = {i: sf.info(wp[i]).frames for i in tr}
    tr = [i for i in tr if N[i] >= 3 * SR]
    kk = int(os.environ.get("K10_AM_K", "1"))
    am = [i for i in tr if items[i]["real"] and items[i]["cfg"] == "goc" and items[i]["set"] in ("v6natvi", "v6x_k10am")]
    tr = tr + am * (kk - 1)
    print(f"k10: am kho vi {len(am)} tep (v6x_k10am {sum(items[i]['set'] == 'v6x_k10am' for i in am)}) x {kk}", flush=True)
    Y = {i: FTM.T.make_labels(items[i]["meta"], FTM.n_frames(N[i])).astype(np.int8) for i in tr}
    items = None
    print(f"FT-4 hoc {len(tr)} tep (fold != {fold}); lam {lam}; {n_layers} tang; lo {bs} (+ {bs} ban bien dang)", flush=True)
    cnt = np.bincount(np.concatenate([Y[i] for i in tr]).astype(np.int64), minlength=FTM.T.N_CLS) + 1
    DEV, AMP = FTM.DEV, FTM.AMP
    w = torch.tensor((cnt.sum() / cnt) ** 0.5, dtype=torch.float32).to(DEV)
    lossf = nn.CrossEntropyLoss(weight=w / w.mean(), ignore_index=-1)
    model = FTM.FT(n_layers, FTM.T.N_CLS, rank).to(DEV).train()
    ini = os.environ.get("K10_INIT", "")
    if ini:
        sd0 = torch.load(os.path.join(FTM.CDIR, f"ft_{ini}_f{fold}.pt"), map_location="cpu", weights_only=True)
        r = model.load_state_dict(sd0, strict=False)
        assert not r.unexpected_keys and FTM.rank_of(sd0) == rank and FTM.n_train_of(sd0) == n_layers, (r.unexpected_keys, FTM.rank_of(sd0), FTM.n_train_of(sd0))
        print(f"k10: tro khoi tao tu ft_{ini}_f{fold}.pt ({len(sd0)} khoa)", flush=True)
    bb = [p for p in model.w.parameters() if p.requires_grad]
    hd = [*model.proj.parameters(), *model.tcn.parameters()]
    opt = torch.optim.AdamW([{"params": bb, "lr": lr, "weight_decay": 1e-2}, {"params": hd, "lr": float(os.environ.get("K10_HLR", "1.5e-3")), "weight_decay": 1e-3}], fused=AMP)
    steps = epochs * ((len(tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, float(os.environ.get("K10_HLR", "1.5e-3"))], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    rng = np.random.default_rng(100 + fold + F3.OFF)
    path = os.path.join(FTM.CDIR, f"ft_{tag}_f{fold}.pt")
    tms = []
    for t in (thay.split(",") if thay else []):                       # nhieu thay (S4, 10/11): trung binh xac suat cac thay
        sd = torch.load(os.path.join(FTM.CDIR, f"ft_{t}_f{fold}.pt"), map_location="cpu", weights_only=True)
        tm = FTM.FT(FTM.n_train_of(sd), FTM.T.N_CLS, FTM.rank_of(sd))
        assert not tm.load_state_dict(sd, strict=False).unexpected_keys
        tms.append(tm.half().to(DEV).eval().requires_grad_(False))
    if thay:
        print(f"thay {thay}_f{fold} dong bang; tro {n_layers} tang rank {rank} lr {lr}", flush=True)
    t0, step, skipped, dem = time.time(), 0, 0, {}
    for ep in range(epochs):
        tot, tkl, nb = 0.0, 0.0, 0
        for x, y in FTM.make_batches(tr, None, wp, N, Y, bs, crop, rng):
            xa = []
            for v in x.numpy():
                z, k = bien_dang(v, rng)
                xa.append(FTM.norm(z)); dem[k] = dem.get(k, 0) + 1
            xx = torch.cat([x, torch.from_numpy(np.stack(xa))]).to(DEV)
            y = y.to(DEV)
            try:
                with torch.autocast(DEV.type, dtype=torch.float16, enabled=AMP):
                    out = model(xx)
                m = min(out.shape[-1], y.shape[-1])
                oc, oa = out[:len(y), :, :m].float(), out[len(y):, :, :m].float()
                if thay:
                    with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=AMP):
                        pt = sum(Fn.softmax(tm(xx[:len(y)]).float()[:, :, :m], 1) for tm in tms) / len(tms)
                    kl = Fn.kl_div(Fn.log_softmax(oa, 1), pt, reduction="none").sum(1).mean()
                    loss = lossf(oc, y[:, :m]) + lam * kl
                else:
                    kl = Fn.kl_div(Fn.log_softmax(oa, 1), Fn.softmax(oc.detach(), 1), reduction="none").sum(1).mean()
                    loss = lossf(oc, y[:, :m]) + lossf(oa, y[:, :m]) + lam * kl
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([*bb, *hd], 1.0)
                scaler.step(opt)
                scaler.update()
            except torch.cuda.OutOfMemoryError:
                out = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                skipped += 1
                if skipped > 50:
                    raise
                continue
            sched.step()
            tot, tkl, nb, step = tot + float(loss), tkl + float(kl), nb + 1, step + 1
            if step % 200 == 0:
                print(f"  epoch {ep + 1}/{epochs} buoc {step}/{steps} loss {tot / nb:.4f} kl {tkl / nb:.4f} ({(time.time() - t0) / 60:.1f} phut)", flush=True)
        torch.save(model.trainable_state(), path + ".tmp")
        os.replace(path + ".tmp", path)
        print(f"epoch {ep + 1}/{epochs} xong: loss {tot / max(nb, 1):.4f} kl {tkl / max(nb, 1):.4f}, {(time.time() - t0) / 60:.1f} phut, bo qua {skipped} lo, "
              f"bien dang {dem} -> {path}", flush=True)


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = (np.random.default_rng(1).standard_normal(4 * SR) * 0.1).astype(np.float32)
    for _ in range(30):
        y, k = bien_dang(x, rng)
        assert y.shape == x.shape and np.isfinite(y).all(), k
    t = np.zeros(SR, np.float32); t[8000] = 1.0                        # xung -> vang khong lam lech moc (dinh van o 8000)
    assert int(np.argmax(np.abs(vang(t, rng)))) == 8000
    print("ft4 selftest dat")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", nargs="?", default="train", choices=["train", "selftest"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tag", default="ft4")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--thay", default="")
    a = ap.parse_args()
    selftest() if a.buoc == "selftest" else train4(a.fold, a.tag, a.lam, n_layers=a.layers, epochs=a.epochs, lr=a.lr, rank=a.rank, thay=a.thay)
