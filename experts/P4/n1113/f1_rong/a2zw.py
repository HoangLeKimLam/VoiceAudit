# -*- coding: utf-8 -*-
"""F1d (CONTEXT #252): BAN CHEP a2z.py, cua so RONG WIN = env A2Z_WIN (mac dinh 1,0); cache rieng M01Z_CD (bat buoc dat); fb nap mmap.
m01_nen_vi A2 (m01_nen_vi.md §7.2): VietASR Zipformer-vi (zzasdf/viet_iter3_pseudo_label, Apache-2.0, 70k gio vi; ma VietASR Apache-2.0
o zf/, k2 thay bang zf/k2.py) TINH CHINH tren cua so +-1,0 s quanh ung vien kenh ghep; cung bang ung vien / nhan / fold voi A1 (a1.py ung.pkl);
gop muon ngoai HGB chi tep vi. Hai ban: Zipformer rieng; Zipformer + whisper A1 cong don (moi thanh vien lam = 0,5, dat truoc).
  fb       : cache fbank 80 cua so 2 s cho moi ung vien cua bang A1
  hoc      : --fold f [--steps N]
  cong     : cong A-0 fold 0 (nguong nhu A1: AUC >= 0,84, corr <= 0,65, AUC duoi >= 0,65)
  gop      : --ban zip | zipwh  --nen vft4v ...
  rtf | selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a1 as A1  # noqa: E402  (chi dung ham thuan dinh / _lg / doc_wav; khong sua a1.py)

CD1 = os.environ.get("M01_CD", os.path.join(C.P4, "cache", "n1111_m01_nen_vi"))             # bang ung vien + du doan A1
CD = os.environ.get("M01Z_CD", os.path.join(C.P4, "cache", "n1111_m01_nen_vi", "a2z"))
PT = os.path.join(C.P4, "cache", "n1111_m01_nen_vi", "a2z", "pretrained.pt")
SR, HOP, LAM = 16000, 320, 0.5
WIN = float(os.environ.get("A2Z_WIN", "1.0")); NF = int(round(200 * WIN))
L = int(2 * WIN * SR)
CONG = A1.CONG
NENS = A1.NENS


def cua_so(n: int, ts) -> tuple[int, np.ndarray, np.ndarray]:
    T = n // HOP; W = min(L, T * HOP)
    st = np.array([int(np.clip(int(t) * HOP - W // 2, 0, T * HOP - W)) for t in ts], np.int64)
    return W, st, np.array([(int(t) * HOP - s) // HOP for t, s in zip(ts, st)], np.int64)


def fbank(xs: list) -> np.ndarray:
    import torch
    import torchaudio
    return np.stack([torchaudio.compliance.kaldi.fbank(torch.from_numpy(np.ascontiguousarray(x))[None], num_mel_bins=80, dither=0.0, snip_edges=False,
                                                       high_freq=-400, energy_floor=1e-10, sample_frequency=SR).numpy() for x in xs])


def k_ra(k20) -> np.ndarray:
    """chi so khung 20 ms trong cua so -> khung dau ra Zipformer (40 ms; fbank 10 ms -> embed (T-7)//2 -> /2) (ham thuan)."""
    return np.round((2 * np.asarray(k20) - 4) / 4).astype(np.int64)


def fb(a) -> None:
    os.makedirs(CD, exist_ok=True)
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); items = C.items_nat()
    out = np.lib.format.open_memmap(os.path.join(CD, "fb.npy"), mode="w+", dtype=np.float16, shape=(len(tab["id"]), NF, 80)); kz = np.zeros(len(tab["id"]), np.int64); t0 = time.time()
    ids = tab["id"]; u = list(dict.fromkeys(ids.tolist()))
    for n, i in enumerate(u):
        r = np.where(ids == i)[0]; x = A1.doc_wav(items[i]["wav"])
        W, st, kk = cua_so(len(x), tab["t"][r])
        F = fbank([x[s:s + W] for s in st]); out[r, :F.shape[1]] = F[:, :NF]; kz[r] = k_ra(kk)
        if n % 1000 == 0:
            print(f"  {n}/{len(u)} tep, {time.time() - t0:.0f}s", flush=True)
    out.flush(); del out; np.save(os.path.join(CD, "kz.npy"), kz)
    print(f"fb: {len(u)} tep, {len(ids)} cua so 2 s, {time.time() - t0:.0f}s")


def mo_hinh(dev: str, nap: bool = True):
    import torch
    sys.path.insert(0, os.path.join(HERE, "..", "..", "n1111", "m01_nen_vi", "zf"))
    from scaling import ScheduledFloat
    from subsampling import Conv2dSubsampling
    from zipformer import Zipformer2
    t = lambda s: tuple(map(int, s.split(",")))  # noqa: E731

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder_embed = Conv2dSubsampling(in_channels=80, out_channels=192, dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)))
            self.encoder = Zipformer2(output_downsampling_factor=2, downsampling_factor=t("1,2,4,8,4,2"), num_encoder_layers=t("2,2,3,4,3,2"),
                                      encoder_dim=t("192,256,384,512,384,256"), encoder_unmasked_dim=t("192,192,256,256,256,192"),
                                      query_head_dim=(32,), pos_head_dim=(4,), value_head_dim=(12,), pos_dim=48, num_heads=t("4,4,4,8,4,4"),
                                      feedforward_dim=t("512,768,1024,1536,1024,768"), cnn_module_kernel=t("31,31,15,15,15,31"),
                                      dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)), warmup_batches=4000.0, causal=False,
                                      chunk_size=(16,), left_context_frames=(64,))
            self.h = torch.nn.Sequential(torch.nn.Linear(3 * 512, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 1))

        def forward(self, x, k):
            xl = torch.full((x.shape[0],), x.shape[1], dtype=torch.int64, device=x.device)
            x, xl = self.encoder_embed(x, xl)
            mask = torch.zeros(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device)
            Z, _ = self.encoder(x.permute(1, 0, 2), xl, mask)
            Z = Z.permute(1, 0, 2)                                         # (B, T', 512) @ 40 ms
            k = k.clamp(4, Z.shape[1] - 5)
            ar = torch.arange(Z.shape[1], device=Z.device)[None]
            lm = ((ar >= k[:, None] - 3) & (ar < k[:, None])).float(); rm = ((ar > k[:, None]) & (ar <= k[:, None] + 3)).float()
            le = (Z * lm[..., None]).sum(1) / 3; ri = (Z * rm[..., None]).sum(1) / 3
            return self.h(torch.cat([le, ri, (le - ri).abs()], 1)).squeeze(1)

    m = M()
    if nap:
        sd = torch.load(PT, map_location="cpu", weights_only=True)
        sd = sd.get("model", sd)
        sub = {k: v for k, v in sd.items() if k.startswith(("encoder_embed.", "encoder."))}
        miss, unexp = m.load_state_dict(sub, strict=False)
        miss = [k for k in miss if not k.startswith("h.")]
        assert not miss and not unexp, (miss[:5], unexp[:5])
        print(f"nap Zipformer: {len(sub)} tensor, {sum(p.numel() for n, p in m.named_parameters() if not n.startswith('h.')) / 1e6:.1f} M tham so")
    for n, mod in m.named_modules():                                       # lich ScheduledFloat ve gia tri cuoi (nhu icefall set_batch_count)
        if hasattr(mod, "batch_count"):
            mod.batch_count = 1e6
        if hasattr(mod, "name"):
            mod.name = n
    return m.to(dev)


def hoc(a) -> None:
    import torch
    torch.manual_seed(a.seed); torch.set_num_threads(1)
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); Fb = np.load(os.path.join(CD, "fb.npy"), mmap_mode="r"); kz = torch.tensor(np.load(os.path.join(CD, "kz.npy")))
    tr = np.where(tab["fold"] != a.fold)[0]; te = np.where(tab["fold"] == a.fold)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = mo_hinh(dev)
    enc = [p for n, p in m.named_parameters() if not n.startswith("h.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr}, {"params": m.h.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = a.steps or a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 1e-3], total_steps=steps, pct_start=0.1)
    y = torch.tensor(tab["y"], dtype=torch.float32); rng = np.random.default_rng(a.seed)
    m.train(); t0 = time.time(); st = 0; tot = 0.0
    while st < steps:
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // a.bs)):
            if st >= steps:
                break
            b = np.sort(b)
            lo = torch.nn.functional.binary_cross_entropy_with_logits(m(torch.from_numpy(Fb[b].astype(np.float32)).to(dev), kz[b].to(dev)), y[b].to(dev))
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            st += 1; tot += lo.item()
            if st % 200 == 0:
                print(f"  fold {a.fold} buoc {st}/{steps} loss TB 200 buoc {tot / 200:.4f} ({(time.time() - t0) / 60:.1f} phut)", flush=True); tot = 0.0
    m.eval(); out = np.zeros(len(te), np.float32)
    with torch.no_grad():
        for s in range(0, len(te), 128):
            b = te[s:s + 128]
            out[s:s + 128] = m(torch.from_numpy(Fb[b].astype(np.float32)).to(dev), kz[b].to(dev)).cpu().numpy()
    np.save(os.path.join(CD, f"pred{a.tag}_f{a.fold}.npy"), np.stack([te, out]).astype(np.float64))
    torch.save(m.state_dict(), os.path.join(CD, f"m{a.tag}_f{a.fold}.pt"))
    vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
    from sklearn.metrics import roc_auc_score
    vi = tab["vi"][te]; yy = tab["y"][te]
    au = lambda m_: roc_auc_score(yy[m_], out[m_]) if len(np.unique(yy[m_])) == 2 else float("nan")  # noqa: E731
    print(f"fold {a.fold}: hoc {len(tr)}, du doan {len(te)}; AUC ung vien vi {au(vi):.3f}, en {au(~vi):.3f}; {(time.time() - t0) / 60:.1f} phut; VRAM dinh {vram:.0f} MiB")


def nap_pred(cd: str, tag: str, folds=range(5)) -> np.ndarray:
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); p = np.full(len(tab["id"]), np.nan)
    for f in folds:
        x = np.load(os.path.join(cd, f"pred{tag}_f{f}.npy")); p[x[0].astype(int)] = x[1]
    return p


def cong(a) -> None:
    from sklearn.metrics import roc_auc_score
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); new = nap_pred(CD, a.tag, [0])
    v = pickle.load(open(os.path.join(C.OOF_DIR, "vft4v.pkl"), "rb"))
    m = (tab["fold"] == 0) & tab["vi"] & ~(tab["real"] & tab["vss"])
    pv = np.array([float(v[i][t, 0]) for i, t in zip(tab["id"][m], tab["t"][m])]); keep = pv > 2e-4
    y, n, lv = tab["y"][m][keep], new[m][keep], A1._lg(pv[keep]); hi = pv[keep] >= 0.5
    au = lambda yy, xx: roc_auc_score(yy, xx) if len(np.unique(yy)) == 2 else float("nan")  # noqa: E731
    r = {"auc": au(y, n), "auc_vft": au(y, lv), "corr": float(np.corrcoef(n, lv)[0, 1]), "auc_duoi": au(y[hi], n[hi]), "auc_duoi_vft": au(y[hi], lv[hi])}
    try:                                                                   # tuong quan voi whisper A1 (cung bang ung vien) -- chi bao
        w = nap_pred(CD1, a.tag1, [0])[m][keep]; r["corr_wh"] = float(np.corrcoef(n, w)[0, 1])
    except FileNotFoundError:
        r["corr_wh"] = float("nan")
    ok = r["auc"] >= CONG["auc"] and r["corr"] <= CONG["corr"] and r["auc_duoi"] >= CONG["auc_duoi"]
    print(f"| fold 0 vi (nền vft4v) | n {int(keep.sum())} (dương {int(y.sum())}) | AUC ứng viên {r['auc']:.3f} (vft4v {r['auc_vft']:.3f}; ≥ {CONG['auc']}) | "
          f"corr {r['corr']:.2f} (≤ {CONG['corr']}) | AUC đuôi p≥0,5 {r['auc_duoi']:.3f} (vft4v {r['auc_duoi_vft']:.3f}; n {int(hi.sum())}; ≥ {CONG['auc_duoi']}) | "
          f"corr với whisper A1 {r['corr_wh']:.2f} (chỉ báo) | {'ĐẠT' if ok else 'BẠI'} |")
    print("CONG_OK" if ok else "CONG_BAI")


def gop(a) -> None:
    """oof/m01_a2z_<ban><tag>_<nen>.pkl; s = logit(p) + sum_j LAM * (p99 - trung vi)_vft * z_j(new_j); z theo fold (tep that vi khong VSS, fold khac)."""
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); items = C.items_nat()
    mem = [nap_pred(CD, a.tag)] + ([nap_pred(CD1, a.tag1)] if a.ban == "zipwh" else [])
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    for nen in a.nen:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv = A1._lg(pv); ok = (pv > 2e-4) & np.all([~np.isnan(x) for x in mem], 0)
        thatvi = tab["vi"] & tab["real"] & ~tab["vss"] & ok
        add = np.zeros(len(lv))
        for f in range(5):
            r = thatvi & (tab["fold"] != f)
            if r.sum() < 20:
                print(f"CANH BAO fold {f}: {r.sum()} ung vien tep that vi -> dung moi ung vien vi"); r = tab["vi"] & ok
            mf = tab["fold"] == f; sv = np.percentile(lv[r], 99) - np.median(lv[r])
            for x in mem:
                add[mf] += LAM * sv * (x[mf] - np.median(x[r])) / (np.percentile(x[r], 99) - np.median(x[r]))
        out, nthay, thieu = {}, 0, 0
        for i, s in v.items():
            it = items.get(i); s = np.asarray(s, np.float32).copy()
            if it is not None and it["meta"].get("lang") == "vi" and it["set"] in C.NAT and it["cfg"] == "goc":
                c0 = s[:, 0].copy(); nc = c0.copy(); D = A1.dinh(c0); Ds = set(D.tolist())
                for t in D:
                    k = key.get((i, int(t)))
                    if k is None or not ok[k]:
                        thieu += 1; continue
                    p = 1 / (1 + np.exp(-(lv[k] + add[k]))); nthay += 1; nc[t] = p
                    for d in (-1, 1):
                        if 0 <= t + d < len(nc) and (t + d) not in Ds:
                            nc[t + d] = min(c0[t + d] * p / c0[t], p)
                s[:, 0] = nc
            out[i] = s
        p = C.save_oof(f"m01_a2z_{a.ban}{a.tag}_{nen}", out)
        print(f"gop {a.ban} {nen}: thay {nthay} dinh vi, thieu {thieu} -> {p}")


def rtf(a) -> None:
    """cpu-s/s 1 luong: Zipformer cua so 2 s quanh ung vien (so ung vien that natvi nhu A1) + cong A1 (rtf.txt cua A1)."""
    import json
    import torch
    torch.set_num_threads(1)
    m = mo_hinh("cpu", nap=False); m.load_state_dict(torch.load(os.path.join(CD, f"m{a.tag}_f0.pt"), map_location="cpu", weights_only=True)); m.eval()
    man = json.load(open(os.path.join(C.BASE, "data_labels", "v6", "natvi", "manifest.json"), encoding="utf-8"))
    buf, n = [], 0
    for e in man:
        if e["kind"] == "nguyen_ban" and e["cfg"] == "goc" and e["meta"].get("source") != "vss":
            x = A1.doc_wav(os.path.normpath(os.path.join(C.D.V4, e["wav"]))); buf.append(x); n += len(x)
            if n > 70 * SR:
                break
    x0 = np.concatenate(buf); cpu = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2])  # noqa: E731

    def chay(x, ts):
        W, st, kk = cua_so(len(x), ts)
        with torch.no_grad():
            m(torch.from_numpy(fbank([x[s:s + W] for s in st]).astype(np.float32)), torch.from_numpy(k_ra(kk)))
    chay(x0[:3 * SR], [10, 50, 100])
    res = []
    for s, k in ((3, 8), (10, 8), (10, 16), (60, 32)):
        T = s * SR // HOP; c0 = cpu(); chay(x0[: s * SR], np.linspace(10, T - 10, k).astype(int)); c = cpu() - c0
        res.append(f"RTF A2 {s}s {k} ung vien: cpu-s/s {c / s:.4f} (1 luong, load {os.getloadavg()[0]:.0f})")
    c0 = cpu(); chay(x0[:10 * SR], np.linspace(10, 490, 8).astype(int)); per = (cpu() - c0) / 8
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); ids, cnt = np.unique(tab["id"][tab["vi"]], return_counts=True)
    dur = np.array([len(C.frames(i)) * C.DT for i in ids[:400]]); r2 = per * cnt[:400] / dur
    a1t = [l for l in open(os.path.join(CD1, "rtf.txt")).read().split("\n") if "theo ung vien that" in l]
    r1 = float(a1t[0].split("TB ")[2].split(",")[0]) if a1t else float("nan")
    res.append(f"RTF A2 theo ung vien that (natvi, 400 tep, TB {cnt[:400].mean():.1f} ung vien / tep): TB {r2.mean():.4f}, p90 {np.percentile(r2, 90):.4f} cpu-s/s 1 luong; /4 nhan ≈ {r2.mean() / 4:.4f}")
    res.append(f"RTF A1 + A2 (TB, 1 luong) = {r1:.4f} + {r2.mean():.4f} = {r1 + r2.mean():.4f}; /4 nhan ≈ {(r1 + r2.mean()) / 4:.4f} (ngan sach 0,06: {'ĐẠT' if (r1 + r2.mean()) / 4 <= 0.06 else 'VƯỢT'})")
    open(os.path.join(CD, "rtf.txt"), "w").write("\n".join(res) + "\n"); print("\n".join(res))


def selftest() -> None:
    import torch
    torch.set_num_threads(1)
    assert k_ra([50]).tolist() == [24] and cua_so(10 * SR, [250])[0] == L
    m = mo_hinh("cpu"); m.train()
    x = (np.random.default_rng(0).normal(size=(2, L)) * 0.05).astype(np.float32)
    F = fbank(list(x)); assert F.shape == (2, NF, 80), F.shape
    o = m(torch.from_numpy(F), torch.tensor([24, 30])); o.sum().backward()
    g = sum(p.grad is not None for p in m.parameters()); assert o.shape == (2,) and torch.isfinite(o).all() and g > 100, g
    m.eval()
    with torch.no_grad():
        o2 = m(torch.from_numpy(F), torch.tensor([24, 30]))
    print(f"a2z selftest dat (grad {g} tensor, out {o2.numpy().round(3)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default=""); ap.add_argument("--ban", default="zip", choices=("zip", "zipwh"))
    ap.add_argument("--nen", nargs="*", default=list(NENS)); ap.add_argument("--tag1", default="")
    a = ap.parse_args()
    {"fb": fb, "hoc": hoc, "cong": cong, "gop": gop, "rtf": rtf, "selftest": lambda a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
