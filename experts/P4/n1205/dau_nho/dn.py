# -*- coding: utf-8 -*-
"""dau_nho (05/12, CONTEXT #469 / dem/N1205_DAU_NHO.md): DAU NHO tren hidden state XLS-R DONG BANG ma than P0 da tinh (Product.encode: hs[0..12])
thay cho dau FT-4v (12 tang LoRA rieng, ~0,85 RTF lan P4). Than XLS-R KHONG hoc; chi hoc trong so tang + dau.
  A : LN tung tang (khong affine) hs[0..12] -> trong so softmax -> tru trung vi theo khuc -> LN + Linear 1024->64 -> buoc nhay -> TCN P0 (7 lop)  (= dau FT tren tong co trong so)
  B : nhu A nhung Linear 1024->256 -> 2 lop transformer nhe (d 256, 4 dau, ff 512) -> Linear 256->64 -> buoc nhay -> TCN
Cong thuc hoc = FT-4v (ft4.train4, run_ft4vs2_fold.sh): FT3_THEM=p4_hoc_ft3, fold != k, cua so 4 s, lo 4 sach + 4 bien dang (FT4_KIEU vang:0.7,vang_on:0.3,
rir_bank_day), loss = CE(tro(sach)) + 1,0 * KL(thay(sach) || tro(bien dang)); THAY = FT-4v fold k (ft_ft4v_f{k}.pt, dong bang); 8 epoch, OneCycle lr dau 1,5e-3.
  hoc  --fold k --kieu A --ep 0 4     (GPU) epoch [0, 4) -> cache/n1205_dau_nho/dn{A}_f{k}.ckpt (tiep tuc duoc: opt / sched / rng)
  cham --fold k --kieu A [--ids j]    (GPU) cham tep (fold k) nhu FTM.infer_file (khuc 16 s) -> cache/n1205_dau_nho/oof_dn{A}_f{k}.pkl {id: (T, 6) f16}
                                      + kiem int8: 20 tep cham lai bang than XLS-R quantize_dynamic qint8 tren CPU (nhu san pham) -> |dp| p95 / max
  rtf  --kieu A                       (CPU 4 luong) thoi gian DAU (khong tinh than) tren tep 300 s gia lap
Chay nhu SCRIPT (de ft3 nap v6 cua he thong P0)."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

os.environ.setdefault("FT4_BANK", "rir_bank_day.npz"); os.environ.setdefault("FT4_KIEU", "vang:0.7,vang_on:0.3"); os.environ.setdefault("FT3_THEM", "p4_hoc_ft3")
P4D = "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4"
sys.path.insert(0, P4D)
import ft4 as F4  # noqa: E402  (nap ft3 -> v6 cua he thong P0)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as Fn  # noqa: E402

F3 = F4.F3; FTM = F3.FTM; D = F3.D; T = FTM.T
CD = os.path.join(P4D, "cache", "n1205_dau_nho", "thu") if "--thu" in sys.argv else os.path.join(P4D, "cache", "n1205_dau_nho")
NL = 13


class DN(nn.Module):
    def __init__(self, kieu: str = "A", n_cls: int = 7, w=None):
        super().__init__()
        if w is None:
            from transformers import AutoModelForAudioClassification
            full = AutoModelForAudioClassification.from_pretrained(FTM.NAME, low_cpu_mem_usage=True, torch_dtype=torch.float16)
            w = full.wav2vec2; del full
            w.encoder.layers = w.encoder.layers[:FTM.N_LAYERS]; w.config.layerdrop = 0.0
        self.w = w
        for p in self.w.parameters():
            p.requires_grad_(False)
        self.kieu = kieu
        self.lw = nn.Parameter(torch.zeros(NL)); self.register_buffer("sk", torch.ones(NL))
        hid = 1024
        if kieu == "A":
            self.proj = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 64))
        else:
            self.p1 = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 256))
            self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 512, 0.1, batch_first=True, norm_first=True), 2)
            self.proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64))
        self.tcn = T.TCN(cin=128, n_cls=n_cls)

    def train(self, mode: bool = True):
        super().train(mode); self.w.eval(); return self

    def tong(self, hs) -> torch.Tensor:
        """LN(sum_k a_k hs[k] / s_k): s_k = RMS co dinh cua tang k (dat 1 lan tu lo hoc dau, luu trong trang thai) -> chi 1 LN / khung (LN tung tang
        ton 13 lan: do CPU 05/12 0,68 s / khuc 32 s)."""
        a = torch.softmax(self.lw, 0) / self.sk
        h = hs[0].float() * a[0]
        for k in range(1, NL):
            h = h + hs[k].float() * a[k]
        return Fn.layer_norm(h, (h.shape[-1],))

    def dau(self, hs) -> torch.Tensor:                                   # hs: tuple 13 x (B, T, 1024) -> (B, n_cls, T)
        assert len(hs) == NL, len(hs)
        h = self.tong(hs)
        h = h - h.median(dim=1, keepdim=True).values
        if self.kieu == "A":
            p = self.proj(h).float()
        else:
            p = self.proj(self.tf(self.p1(h))).float()
        d = Fn.pad((p[:, 1:] - p[:, :-1]).abs(), (0, 0, 1, 0))
        j = torch.log1p(d / (d.median(dim=1, keepdim=True).values + 1e-6))
        return self.tcn(torch.cat([p, j], -1).transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:                 # x (B, N) -> (B, n_cls, T)  (cung giao dien FTM.FT -> FTM.infer_file dung duoc)
        with torch.no_grad():
            hs = self.w(x.to(next(self.w.parameters()).dtype) if x.device.type == "cuda" else x, output_hidden_states=True).hidden_states
        return self.dau(hs)

    def hoc_duoc(self) -> dict:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("w.")}


def ck(kieu: str, fold: int) -> str:
    return os.path.join(CD, f"dn{kieu}_f{fold}.ckpt")


def hoc(a) -> None:
    sys.stdout.reconfigure(encoding="utf-8"); os.makedirs(CD, exist_ok=True)
    DEV, AMP = FTM.DEV, FTM.AMP
    torch.manual_seed(500 + a.fold)
    T.set_regions(2)
    model = DN(a.kieu, T.N_CLS).to(DEV).train()                        # chiem VRAM NGAY (truoc khi doc danh sach tep)
    sd = torch.load(os.path.join(FTM.CDIR, f"ft_ft4v_f{a.fold}.pt"), map_location="cpu", weights_only=True)
    tm = FTM.FT(FTM.n_train_of(sd), T.N_CLS, FTM.rank_of(sd)); assert not tm.load_state_dict(sd, strict=False).unexpected_keys
    tm = tm.half().to(DEV).eval().requires_grad_(False)
    print(f"VRAM sau nap {torch.cuda.memory_allocated() / 2**20:.0f} MiB", flush=True)
    items, wp, tr, te, _ = FTM.setup(a.fold, a.limit)
    N = {i: sf.info(wp[i]).frames for i in tr}
    tr = [i for i in tr if N[i] >= 3 * F4.SR]
    Y = {i: T.make_labels(items[i]["meta"], FTM.n_frames(N[i])).astype(np.int8) for i in tr}
    items = None
    cnt = np.bincount(np.concatenate([Y[i] for i in tr]).astype(np.int64), minlength=T.N_CLS) + 1
    w = torch.tensor((cnt.sum() / cnt) ** 0.5, dtype=torch.float32).to(DEV)
    lossf = nn.CrossEntropyLoss(weight=w / w.mean(), ignore_index=-1)
    ps = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=1.5e-3, weight_decay=1e-3)
    bs, E = 4, a.epochs
    steps = E * ((len(tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    rng = np.random.default_rng(500 + a.fold)
    if a.ep[0] > 0:
        s = torch.load(ck(a.kieu, a.fold), map_location="cpu", weights_only=False)
        assert s["ep"] == a.ep[0], (s["ep"], a.ep)
        model.load_state_dict(s["m"], strict=False); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"])
        rng.bit_generator.state = s["rng"]; torch.set_rng_state(s["trng"])
    if a.ep[0] == 0:                                                   # s_k tu 8 lo dau (sach), co dinh ve sau
        acc, rr = [], np.random.default_rng(1)
        for b, (x, _) in enumerate(FTM.make_batches(tr, None, wp, N, Y, bs, 4, rr)):
            with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=AMP):
                hs = model.w(x.to(DEV).half() if AMP else x.to(DEV), output_hidden_states=True).hidden_states
            acc.append(torch.stack([hs[k].float().pow(2).mean() for k in range(NL)]))
            if b == 7:
                break
        model.sk.copy_(torch.stack(acc).mean(0).sqrt())
        print(f"s_k {np.round(model.sk.cpu().numpy(), 3).tolist()}", flush=True)
    print(f"dau_nho {a.kieu} fold {a.fold}: hoc {len(tr)} tep, epoch {a.ep[0]}..{a.ep[1] - 1} / {E}, {steps} buoc tong", flush=True)
    t0, dem = time.time(), {}
    for ep in range(a.ep[0], a.ep[1]):
        tot, tkl, nb = 0.0, 0.0, 0
        for x, y in FTM.make_batches(tr, None, wp, N, Y, bs, 4, rng):
            xa = []
            for v in x.numpy():
                z, k = F4.bien_dang(v, rng); xa.append(FTM.norm(z)); dem[k] = dem.get(k, 0) + 1
            xx = torch.cat([x, torch.from_numpy(np.stack(xa))]).to(DEV); y = y.to(DEV)
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=AMP):
                out = model(xx)
                with torch.no_grad():
                    pt = Fn.softmax(tm(xx[:len(y)]).float(), 1)
            m = min(out.shape[-1], y.shape[-1], pt.shape[-1])
            oc, oa = out[:len(y), :, :m].float(), out[len(y):, :, :m].float()
            kl = Fn.kl_div(Fn.log_softmax(oa, 1), pt[:, :, :m], reduction="none").sum(1).mean()
            loss = lossf(oc, y[:, :m]) + 1.0 * kl
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ps, 1.0); scaler.step(opt); scaler.update(); sched.step()
            tot, tkl, nb = tot + float(loss), tkl + float(kl), nb + 1
            if nb % 500 == 0 or (a.limit and nb % 5 == 0):
                print(f"  ep {ep + 1} lo {nb} loss {tot / nb:.4f} kl {tkl / nb:.4f} ({(time.time() - t0) / 60:.1f} phut, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB)", flush=True)
        s = {"ep": ep + 1, "m": model.hoc_duoc(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
             "rng": rng.bit_generator.state, "trng": torch.get_rng_state()}
        torch.save(s, ck(a.kieu, a.fold) + ".tmp"); os.replace(ck(a.kieu, a.fold) + ".tmp", ck(a.kieu, a.fold))
        lw = torch.softmax(model.lw.detach().float().cpu(), 0).numpy()
        print(f"epoch {ep + 1}/{E}: loss {tot / max(nb, 1):.4f} kl {tkl / max(nb, 1):.4f}, {(time.time() - t0) / 60:.1f} phut, bien dang {dem}; "
              f"trong so tang {np.round(lw, 3).tolist()}", flush=True)


def nap_dn(kieu: str, fold: int, w=None) -> DN:
    s = torch.load(ck(kieu, fold), map_location="cpu", weights_only=False)
    T.set_regions(2)
    m = DN(kieu, T.N_CLS, w=w); assert not m.load_state_dict(s["m"], strict=False).unexpected_keys
    print(f"nap {ck(kieu, fold)} (epoch {s['ep']})", flush=True)
    return m.eval()


def cham(a) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    DEV = FTM.DEV
    m = nap_dn(a.kieu, a.fold).to(DEV)
    items = FTM.light_items()
    ids = json.load(open(a.ids)) if a.ids else [i for i, it in items.items() if it["fold"] == a.fold and it["set"] not in FTM.HELD and not it["set"].startswith("v6x_")]
    out, t0 = {}, time.time()
    for k, i in enumerate(ids):
        wav, _ = sf.read(items[i]["wav"], dtype="float32"); wav = wav.mean(1) if wav.ndim > 1 else wav
        with torch.no_grad():
            p = FTM.infer_file(m, wav)
        if p is not None and np.isfinite(p).all():
            out[i] = np.stack([D.smooth(p[:, c]) for c in range(1, T.N_CLS)], 1).astype(np.float16)
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(ids)} ({(time.time() - t0) / 60:.1f} phut)", flush=True)
    pth = os.path.join(CD, f"oof_dn{a.kieu}_f{a.fold}.pkl"); pickle.dump(out, open(pth + ".tmp", "wb")); os.replace(pth + ".tmp", pth)
    print(f"{len(out)}/{len(ids)} tep -> {pth} ({(time.time() - t0) / 60:.1f} phut)", flush=True)
    # kiem int8 CPU (than XLS-R quantize_dynamic Linear qint8 nhu san pham; dau fp32)
    torch.set_num_threads(4)
    mc = nap_dn(a.kieu, a.fold, w=m.w.float().cpu()).float()
    mc.w = torch.quantization.quantize_dynamic(mc.w, {nn.Linear}, dtype=torch.qint8)
    dd = []
    for i in [i for i in ids if i in out][:20]:
        wav, _ = sf.read(items[i]["wav"], dtype="float32"); wav = wav.mean(1) if wav.ndim > 1 else wav
        dv = FTM.DEV; FTM.DEV = torch.device("cpu"); FTM.AMP = False
        try:
            with torch.no_grad():
                p = FTM.infer_file(mc, wav)
        finally:
            FTM.DEV = dv; FTM.AMP = dv.type == "cuda"
        q = np.stack([D.smooth(p[:, c]) for c in range(1, T.N_CLS)], 1)
        n = min(len(q), len(out[i])); dd.append(np.abs(q[:n, :2] - out[i][:n, :2].astype(np.float32)).ravel())
    dd = np.concatenate(dd)
    print(f"KIEM_INT8 20 tep: |dp| cot ghep/xoa p95 {np.quantile(dd, 0.95):.4f} p99 {np.quantile(dd, 0.99):.4f} max {dd.max():.4f}", flush=True)


def rtf(a) -> None:
    torch.set_num_threads(4)
    T.set_regions(2)
    m = DN(a.kieu, T.N_CLS, w=nn.Identity()).eval()                     # chi DAU: than gia (hs do P0 dua qua ctx)
    Tn = 300 * 50; hs = tuple(torch.randn(1, 1600, 1024) for _ in range(NL))   # khuc 32 s nhu Product.encode
    with torch.no_grad():
        m.dau(hs)
        t0 = time.time(); n = 0
        for _ in range(3):
            for _c in range((Tn + 1499) // 1500):
                m.dau(hs); n += 1
        dt = (time.time() - t0) / 3
    print(f"RTF dau {a.kieu} (CPU 4 luong, tep 300 s = {n // 3} khuc 32 s, chua tinh than): {dt / 300:.4f}  ({dt:.2f} s / 300 s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=("hoc", "cham", "rtf")); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--kieu", default="A", choices=("A", "B"))
    ap.add_argument("--ep", type=int, nargs=2, default=(0, 8)); ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--ids", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--thu", action="store_true")
    a = ap.parse_args()
    {"hoc": hoc, "cham": cham, "rtf": rtf}[a.buoc](a)
