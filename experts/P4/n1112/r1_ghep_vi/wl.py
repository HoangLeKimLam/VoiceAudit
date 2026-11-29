# -*- coding: utf-8 -*-
"""r1_ghep_vi H2 (lanes/P4/nghien_cuu_1112/r1_ghep_vi.md §2-3): thanh vien thu ba WavLM-base-plus (MIT), 6 tang dau TINH CHINH, cua so song +-0,6 s
quanh ung vien cua bang A1 (ung.pkl, cung nhan / fold); dau nhu A1. Gop muon lam 0,5 nhu moi thanh vien.
  wav      : cache cua so song -> cache/n1112_r1_ghep_vi/wav.npy (float16)
  hoc      : --fold f [--steps N]  -> cache/.../pred<tag>_f<f>.npy, m<tag>_f<f>.pt
  buoc0    : cong buoc 0 fold 0 (dat truoc §3 H2)
  selftest"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ  # noqa: E402  (chi dung ham thuan / nap_pred)
from experts.P4.n1111.q06_rtf import thanh_vien as TV  # noqa: E402

HUB = A1.HUB
CD = os.path.join(C.P4, "cache", "n1112_r1_ghep_vi")
SR, HOP, NL, L = A1.SR, A1.HOP, 6, A1.L                  # cua so 1,2 s nhu A1


def mo_hinh(dev: str):
    import torch
    from transformers import WavLMModel

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            e = WavLMModel.from_pretrained(glob.glob(f"{HUB}/models--microsoft--wavlm-base-plus/snapshots/*")[0])
            e.encoder.layers = e.encoder.layers[:NL]; e.freeze_feature_encoder(); e.config.apply_spec_augment = False   # khong SpecAugment (nhu A1: khong tang cuong)
            self.e = e
            self.h = torch.nn.Sequential(torch.nn.Linear(3 * 768, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 1))

        def forward(self, x, k):
            Z = self.e(x).last_hidden_state                              # (B, 59, 768), khung 20 ms
            k = k.clamp(6, Z.shape[1] - 7)
            ar = torch.arange(Z.shape[1], device=Z.device)[None]
            lm = ((ar >= k[:, None] - 5) & (ar < k[:, None])).float(); rm = ((ar > k[:, None]) & (ar <= k[:, None] + 5)).float()
            le = (Z * lm[..., None]).sum(1) / 5; ri = (Z * rm[..., None]).sum(1) / 5
            return self.h(torch.cat([le, ri, (le - ri).abs()], 1)).squeeze(1)
    return M().to(dev)


def wav(a) -> None:
    os.makedirs(CD, exist_ok=True)
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); items = C.items_nat()
    out = np.lib.format.open_memmap(os.path.join(CD, "wav.tmp.npy"), "w+", np.float16, (len(tab["id"]), L))
    ids = tab["id"]; t0 = time.time(); u = list(dict.fromkeys(ids.tolist()))
    for n, i in enumerate(u):
        r = np.where(ids == i)[0]; x = A1.doc_wav(items[i]["wav"])
        W, st, kk = A1.cua_so(len(x), tab["t"][r])
        assert W == L and np.array_equal(kk, tab["k"][r]), i
        out[r] = np.stack([x[s:s + W] for s in st])
        if n % 1000 == 0:
            print(f"  {n}/{len(u)} tep, {time.time() - t0:.0f}s", flush=True)
    out.flush(); del out; os.replace(os.path.join(CD, "wav.tmp.npy"), os.path.join(CD, "wav.npy"))
    print(f"wav: {len(u)} tep, {len(ids)} cua so, {time.time() - t0:.0f}s")


def hoc(a) -> None:
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(1)
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); X = np.load(os.path.join(CD, "wav.npy"))   # nap het vao RAM (1 GB): mmap doc ngau nhien tren NAS treo IO (lan 2)
    tr = np.where(tab["fold"] != a.fold)[0]; te = np.where(tab["fold"] == a.fold)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = mo_hinh(dev)
    opt = torch.optim.AdamW([{"params": [p for p in m.e.parameters() if p.requires_grad], "lr": a.lr}, {"params": m.h.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = a.steps or a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 1e-3], total_steps=steps, pct_start=0.1)
    y = torch.tensor(tab["y"], dtype=torch.float32); k = torch.tensor(tab["k"]); rng = np.random.default_rng(a.seed)
    m.train(); t0 = time.time(); st = 0; tot = 0.0
    while st < steps:
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // a.bs)):
            if st >= steps:
                break
            b = np.sort(b)
            x = torch.from_numpy(np.asarray(X[b], np.float32)).to(dev)
            lo = torch.nn.functional.binary_cross_entropy_with_logits(m(x, k[b].to(dev)), y[b].to(dev))
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            st += 1; tot += lo.item()
            if st % 200 == 0:
                print(f"  fold {a.fold} buoc {st}/{steps} loss {tot / 200:.4f} ({(time.time() - t0) / 60:.1f} phut)", flush=True); tot = 0.0
    m.eval(); out = np.zeros(len(te), np.float32)
    with torch.no_grad():
        for s in range(0, len(te), 256):
            b = te[s:s + 256]
            out[s:s + 256] = m(torch.from_numpy(np.asarray(X[b], np.float32)).to(dev), k[b].to(dev)).cpu().numpy()
    np.save(os.path.join(CD, f"pred{a.tag}_f{a.fold}.npy"), np.stack([te, out]).astype(np.float64))
    torch.save(m.state_dict(), os.path.join(CD, f"m{a.tag}_f{a.fold}.pt"))
    from sklearn.metrics import roc_auc_score
    vi = tab["vi"][te]; yy = tab["y"][te]
    vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
    print(f"fold {a.fold}: hoc {len(tr)}, du doan {len(te)}; AUC ung vien vi {roc_auc_score(yy[vi], out[vi]):.3f}, en {roc_auc_score(yy[~vi], out[~vi]):.3f}; "
          f"{(time.time() - t0) / 60:.1f} phut; VRAM dinh {vram:.0f} MiB")


def buoc0(a) -> None:
    """Cong buoc 0 H2 (dat truoc 17:12): fold 0, vi khong VSS, dinh vft4v p > 2e-4. S1 = chong 1 seed, S3 = bag3, SW = S1 + 0,5 sv z(WavLM)."""
    from sklearn.metrics import roc_auc_score
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); items = C.items_nat()
    v = pickle.load(open(os.path.join(C.OOF_DIR, "vft4v.pkl"), "rb"))
    pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])]); lv = A1._lg(pv)
    m1 = [AZ.nap_pred(AZ.CD, ""), AZ.nap_pred(AZ.CD1, "")]; m3 = [AZ.nap_pred(AZ.CD, "_bag3"), AZ.nap_pred(AZ.CD1, "_bag3")]
    w = np.full(len(lv), np.nan); p = np.load(os.path.join(CD, f"pred{a.tag}_f0.npy")); w[p[0].astype(int)] = p[1]
    ok = (pv > 2e-4) & np.all([~np.isnan(x) for x in m1 + m3], 0)
    S1 = lv + TV.he_so(tab, lv, ok, m1); S3 = lv + TV.he_so(tab, lv, ok, m3)
    # z cua WavLM: chi co fold 0 -> hang so tu tep that vi khong VSS cua CHINH fold 0 (bao kem: buoc 0 la tham do, khong phai gop chinh thuc)
    r0 = tab["vi"] & tab["real"] & ~tab["vss"] & ok & (tab["fold"] == 0)
    sv = np.percentile(lv[r0], 99) - np.median(lv[r0])
    zW = 0.5 * sv * (w - np.median(w[r0])) / (np.percentile(w[r0], 99) - np.median(w[r0])); SW = S1 + zW
    m = (tab["fold"] == 0) & tab["vi"] & ~(tab["real"] & tab["vss"]) & ok
    y = tab["y"][m]; hi = S1[m] >= 0.0
    au = lambda s, mm=slice(None): roc_auc_score(y[mm], s[m][mm])  # noqa: E731
    neg = (tab["real"][m]) & (y == 0)
    r = dict(n=int(m.sum()), duong=int(y.sum()), n_duoi=int(hi.sum()), auc_w=au(w), auc_s1=au(S1), auc_s3=au(S3), auc_sw=au(SW),
             duoi_s1=au(S1, hi), duoi_s3=au(S3, hi), duoi_sw=au(SW, hi), duoi_w=au(w, hi),
             corr=float(np.corrcoef(w[m][neg], S1[m][neg])[0, 1]), corr_all=float(np.corrcoef(w[m], S1[m])[0, 1]),
             corr_a1=float(np.corrcoef(w[m], m1[1][m])[0, 1]), corr_zip=float(np.corrcoef(w[m], m1[0][m])[0, 1]))
    # tang (bao kem): fade >= 30 ms, *_ky — theo thao tac ghep gan nhat cua dinh duong
    G = {"fade30": [], "ky": []}
    for k_, (i, t) in enumerate(zip(tab["id"][m], tab["t"][m])):
        if not y[k_]:
            continue
        eds = [e for e in items[i]["meta"].get("edits", []) if isinstance(e, dict) and "start" in e]
        e = min(eds, key=lambda e: min(abs(t * C.DT - e["start"]), abs(t * C.DT - e.get("end", e["start"]))), default={})
        f = e.get("fade_ms") or 0; kd = str(items[i].get("kind", ""))     # nhu q13.py: fade_ms cua thao tac, kind cua tep
        G["fade30"].append(k_) if float(f) >= 30 else None; G["ky"].append(k_) if kd.endswith("_ky") else None
    for g, ks in G.items():
        if len(ks) >= 10:
            mm = np.zeros(len(y), bool); mm[ks] = True; mm |= (y == 0)
            r[f"{g}_n"] = len(ks); r[f"{g}_w"] = au(w, mm); r[f"{g}_s1"] = au(S1, mm); r[f"{g}_sw"] = au(SW, mm)
    ok_a = r["auc_w"] >= 0.80; ok_b = (r["duoi_sw"] - r["duoi_s1"]) >= (r["duoi_s3"] - r["duoi_s1"]); ok_c = r["corr"] <= 0.5
    print({k_: (round(x, 4) if isinstance(x, float) else x) for k_, x in r.items()})
    print(f"| buoc 0 H2 fold 0 | AUC WavLM {r['auc_w']:.3f} (≥ 0,80: {'✅' if ok_a else '❌'}) | ΔAUC duoi SW−S1 {r['duoi_sw'] - r['duoi_s1']:+.4f} vs S3−S1 "
          f"{r['duoi_s3'] - r['duoi_s1']:+.4f} ({'✅' if ok_b else '❌'}) | corr am that {r['corr']:.2f} (≤ 0,5: {'✅' if ok_c else '❌'}) | ΔAUC moi dinh SW {r['auc_sw'] - r['auc_s1']:+.4f}, "
          f"S3 {r['auc_s3'] - r['auc_s1']:+.4f} | {'ĐẠT' if ok_a and ok_b and ok_c else 'BẠI'} |")
    print("BUOC0_DAT" if ok_a and ok_b and ok_c else "BUOC0_BAI")


def selftest() -> None:
    import torch
    torch.set_num_threads(1)
    m = mo_hinh("cpu").eval(); x = (np.random.default_rng(0).normal(size=(2, L)) * 0.05).astype(np.float32)
    with torch.no_grad():
        Z = m.e(torch.from_numpy(x)).last_hidden_state; o = m(torch.from_numpy(x), torch.tensor([30, 5]))
    assert Z.shape == (2, 59, 768), Z.shape
    assert o.shape == (2,) and torch.isfinite(o).all()
    assert len(m.e.encoder.layers) == NL
    print("wl selftest dat")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    {"wav": wav, "hoc": hoc, "buoc0": buoc0, "selftest": lambda a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
