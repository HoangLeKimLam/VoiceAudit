# -*- coding: utf-8 -*-
"""Dung lai dac trung XLS-R cua he thong cho tep MOI (P3 v3), vi ma trich + ma tran PCA-64 cua P0 khong co trong bo gui.

Mo hinh: Gustking/wav2vec2-large-xlsr-deepfake-audio-classification, dung commit du an ghim (v6.product.tai_mo_hinh.MODELS), chay GPU.
  hieu-chinh : tren N tep natvi / naten DA CO khung P0 (data_labels/realistic_v4/xlsr_frames, xlsr_pooled):
               - khung: voi tung tang L (hidden_states[L]) hoi quy tuyen tinh z_P0 (T, 64) ~ H_L W + b (bình phương tối thiểu); chon L R^2 cao nhat
                 tren tep GIU RA -> W, b (= PCA-64 cua P0 neu P0 la phep chieu tuyen tinh cua dung tang do);
               - vector gop 6144: ghep 6 khoi 1024 (trung binh / do lech chuan cac tang); tim tung khoi P0 khop (tang, thong ke) nao bang tuong quan.
  trich      : ap ban do da hieu chinh cho tep moi -> .tmp_v6/cache/p3v3_xlsr/frames/<id>.npy (T, 64) f16 va pooled/<id>.npy (6144,) f16.
               KHONG ghi vao cache chung cua P0.
CLI: python experts/P3/p3_v3/xlsr_tai_tao.py hieu-chinh [--n 300]
     python experts/P3/p3_v3/xlsr_tai_tao.py hieu-chinh-gop      (can .tmp_v6/cache/p3v3_pooled_hieu_chinh.npz: R dung lai / P cua P0)
     python experts/P3/p3_v3/xlsr_tai_tao.py trich --sets p3nen p3giong
     python experts/P3/p3_v3/xlsr_tai_tao.py selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "p3_v2"))
import numpy as np  # noqa: E402

V4 = os.path.join(BASE, "data_labels", "realistic_v4")
OUT = os.path.join(BASE, ".tmp_v6", "cache", "p3v3_xlsr")
MAP = os.path.join(HERE, "xlsr_map.npz")
REPO = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"


def n_frames(n: int) -> int:
    return max(1, (n - 400) // 320 + 1)


def load_model():
    import torch
    from transformers import Wav2Vec2Model
    from v6 import common  # noqa: F401  (HF_HOME giong san pham)
    from v6.product.tai_mo_hinh import MODELS
    m = Wav2Vec2Model.from_pretrained(REPO, revision=MODELS[REPO]).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return m.to(dev), dev


def hidden(model, dev: str, x: np.ndarray) -> np.ndarray:
    """(25, T, 1024) float32 hidden_states (0 = sau chieu dac trung CNN) cho tin hieu 16 kHz (chuan hoa trung binh / phuong sai nhu bo trich)."""
    import torch
    x = (x - x.mean()) / (x.std() + 1e-7)
    with torch.no_grad():
        o = model(torch.tensor(x, dtype=torch.float32, device=dev)[None], output_hidden_states=True)
    return torch.stack(o.hidden_states)[:, 0].float().cpu().numpy()


def fit_ls(H: np.ndarray, Z: np.ndarray, lam: float = 1e-3) -> tuple:
    """Hoi quy tuyen tinh co he so chan nho: Z ~ H W + b (ham thuan)."""
    mu = H.mean(0)
    Hc = H - mu
    W = np.linalg.solve(Hc.T @ Hc + lam * np.eye(H.shape[1]), Hc.T @ (Z - Z.mean(0)))
    b = Z.mean(0) - mu @ W
    return W, b


def r2(Z: np.ndarray, P: np.ndarray) -> float:
    return float(1 - ((Z - P) ** 2).sum() / ((Z - Z.mean(0)) ** 2).sum())


def calibrate(n: int, seed: int = 0) -> None:
    from feats import read_wav
    rng = np.random.default_rng(seed)
    man = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            p = os.path.normpath(os.path.join(V4, e["wav"]))
            if e["cfg"] == "goc" and os.path.exists(p) and os.path.exists(os.path.join(V4, "xlsr_frames", e["id"] + ".npy")):
                man[e["id"]] = p
    ids = list(man)
    rng.shuffle(ids)
    ids = ids[:n]
    model, dev = load_model()
    t0 = time.time()
    Hs, Zs, PL, PP = [], [], [], []
    for i in ids:
        x = read_wav(man[i])
        H = hidden(model, dev, x)
        z = np.load(os.path.join(V4, "xlsr_frames", i + ".npy")).astype(np.float32)
        T = min(len(z), H.shape[1])
        Hs.append(H[:, :T])
        Zs.append(z[:T])
        PP.append(np.load(os.path.join(V4, "xlsr_pooled", i + ".npy")).astype(np.float32))
        PL.append(np.stack([np.r_[H[L].mean(0), H[L].std(0)] for L in range(H.shape[0])]))
    print(f"{len(ids)} tep, hidden xong {time.time() - t0:.0f}s, T trung {np.mean([len(z) for z in Zs]):.0f}", flush=True)
    k = int(0.8 * len(ids))
    best = (-np.inf, None)
    rep = {}
    for L in range(Hs[0].shape[0]):
        Htr, Ztr = np.vstack([h[L] for h in Hs[:k]]), np.vstack(Zs[:k])
        W, b = fit_ls(Htr, Ztr)
        sc = r2(np.vstack(Zs[k:]), np.vstack([h[L] for h in Hs[k:]]) @ W + b)
        rep[L] = round(sc, 4)
        if sc > best[0]:
            best = (sc, L, W, b)
    print("R^2 khung theo tang (tep giu ra):", rep, flush=True)
    sc, L, W, b = best
    PP = np.stack(PP)                                         # (n, 6144)
    PL = np.stack(PL)                                         # (n, 25, 2048)
    blocks = []
    for blk in range(6):
        tgt = PP[:, blk * 1024:(blk + 1) * 1024]
        cand = []
        for LL in range(PL.shape[1]):
            for st in range(2):
                src = PL[:, LL, st * 1024:(st + 1) * 1024]
                c = np.mean([np.corrcoef(tgt[:, d], src[:, d])[0, 1] for d in range(0, 1024, 16)])
                cand.append((float(np.nan_to_num(c)), LL, st))
        cand.sort(reverse=True)
        blocks.append(cand[0])
    print("khoi vector gop P0 <- (tuong quan, tang, 0 = trung binh / 1 = lech chuan):", blocks, flush=True)
    np.savez(MAP, W=W.astype(np.float32), b=b.astype(np.float32), layer=L, r2=sc, pooled=np.array([[c, LL, st] for c, LL, st in blocks]))
    json.dump({"layer_khung": int(L), "r2_khung_giu_ra": round(float(sc), 4), "r2_theo_tang": rep,
               "khoi_gop": [{"tuong_quan": round(c, 4), "tang": int(LL), "thong_ke": ["trung_binh", "lech_chuan"][st]} for c, LL, st in blocks],
               "n_tep": len(ids), "thiet_bi": dev}, open(MAP.replace(".npz", ".json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("->", MAP)


def fit_pooled_affine(path: str = os.path.join(BASE, ".tmp_v6", "cache", "p3v3_pooled_hieu_chinh.npz")) -> None:
    """Hieu chinh vector gop: moi chieu d, P0[d] ~ a_d * dung_lai[d] + c_d (binh phuong toi thieu tren cac tep da co gop P0).
    Can vi P0 luu tang 16 theo thang khac (~0,034 lan) — tuong quan tung chieu cao nhung thang lech lam hong mo hinh tuyen tinh."""
    z = np.load(path)
    R, P = z["R"].astype(np.float64), z["P"].astype(np.float64)
    a, c = np.zeros(R.shape[1]), np.zeros(R.shape[1])
    for d in range(R.shape[1]):
        A = np.c_[R[:, d], np.ones(len(R))]
        (a[d], c[d]), *_ = np.linalg.lstsq(A, P[:, d], rcond=None)
    old = dict(np.load(MAP))
    old.update({"pool_a": a.astype(np.float32), "pool_c": c.astype(np.float32)})
    np.savez(MAP, **old)
    r2 = 1 - ((P - (R * a + c)) ** 2).sum(0) / ((P - P.mean(0)) ** 2).sum(0)
    print("hieu chinh gop: R^2 trung vi theo khoi", [round(float(np.median(r2[k * 1024:(k + 1) * 1024])), 3) for k in range(6)], "->", MAP)


def extract(sets: list, chi_gop: bool = False) -> None:
    from feats import read_wav
    mp = np.load(MAP)
    W, b, L = mp["W"], mp["b"], int(mp["layer"])
    pooled = [(int(LL), int(st)) for _, LL, st in mp["pooled"]]
    pa, pc = (mp["pool_a"], mp["pool_c"]) if "pool_a" in mp.files else (None, None)
    model, dev = load_model()
    os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "pooled"), exist_ok=True)
    t0, n = time.time(), 0
    for s in sets:
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            fo = os.path.join(OUT, "frames", e["id"] + ".npy")
            if os.path.exists(fo) and not chi_gop:
                continue
            x = read_wav(os.path.normpath(os.path.join(V4, e["wav"])))
            H = hidden(model, dev, x)
            if not chi_gop:
                np.save(fo, (H[L] @ W + b).astype(np.float16))
            v = np.concatenate([H[LL].mean(0) if st == 0 else H[LL].std(0) for LL, st in pooled])
            if pa is not None:
                v = v * pa + pc
            np.save(os.path.join(OUT, "pooled", e["id"] + ".npy"), v.astype(np.float32))
            n += 1
            if n % 500 == 0:
                print(f"  {n} tep · {time.time() - t0:.0f}s", flush=True)
    print(f"trich xong {n} tep · {time.time() - t0:.0f}s")


def selftest() -> None:
    rng = np.random.default_rng(0)
    H = rng.normal(0, 1, (500, 20))
    Wt = rng.normal(0, 1, (20, 4))
    Z = H @ Wt + 0.5
    W, b = fit_ls(H, Z, 1e-6)
    assert r2(Z, H @ W + b) > 0.9999
    assert n_frames(16000) == 49
    print("xlsr_tai_tao selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("cmd", choices=["hieu-chinh", "hieu-chinh-gop", "trich"])
        ap.add_argument("--chi-gop", action="store_true", help="chi tinh lai vector gop (sau hieu-chinh-gop)")
        ap.add_argument("--n", type=int, default=300)
        ap.add_argument("--sets", nargs="+", default=["p3nen", "p3giong"])
        a = ap.parse_args()
        calibrate(a.n) if a.cmd == "hieu-chinh" else fit_pooled_affine() if a.cmd == "hieu-chinh-gop" else extract(a.sets, a.chi_gop)
