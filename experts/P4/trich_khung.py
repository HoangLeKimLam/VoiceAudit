# -*- coding: utf-8 -*-
"""P4 - TU TRICH khung XLS-R L12 PCA 64 + diem khung fuse1 (T, 6) cho bo du lieu moi (phuong an A trong P0.md, Long cho phep 24/10).
Dung NGUYEN mã san pham cua he thong (ban CHI DOC xuat tu nhanh lane/p1 ra VoiceAudit_dl/he_thong_p1, xem NGUON.txt) + checkpoint theo fold trong goi:
moi tep cham bang MO HINH FOLD cua nguoi noi (Product(fold=k), detect.person_fold) -> giu OOF nhu boundary_oof_fuse1.pkl. fp32 (khong int8).
  kiem : python experts/P4/trich_khung.py kiem --n 40            so voi khung + OOF fuse1 goc tren tep natvi / naten da co (khong ghi de gi)
  chay : python experts/P4/trich_khung.py chay --bo p4_dieukien [--shard 0 --nshard 3] [--threads 12] [--gpu]   (GPU: CUDA_VISIBLE_DEVICES=k)
         -> data_labels/realistic_v4/xlsr_frames/<id>.npy (float16 (T, 64), chi id moi, khong ghi de) + experts/P4/oof/fuse1_<bo>_s<i>.pkl
  gop  : python experts/P4/trich_khung.py gop --bo p4_dieukien   -> experts/P4/oof/fuse1_<bo>.pkl
  selftest: python experts/P4/trich_khung.py selftest
KHONG import experts.* (tranh lan v6 cua kho voi v6 cua he thong)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import time

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HT = os.environ.get("P4_HE_THONG", "/data/work/longvnm/local/VoiceAudit_dl/he_thong_p1")
V4 = os.path.join(KHO, "data_labels", "realistic_v4")
FR = os.path.join(V4, "xlsr_frames")
OOF = os.path.join(KHO, "experts", "P4", "oof")

import numpy as np  # noqa: E402


def pca_z(h: np.ndarray, W: np.ndarray) -> np.ndarray:
    """khung L12 (T, 1024) -> (T, 64) float16 nhu san pham: tru trung vi theo tep roi chieu PCA (ham thuan)."""
    return ((h - np.median(h, axis=0, keepdims=True)) @ W).astype(np.float16)


def doc_wav(path: str) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != 16000:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    return y


def nap_he_thong(threads: int):
    sys.path.insert(0, HT)
    from v6.boundary import detect as D
    from v6.product import pipeline as PL
    P = PL.Product(thr="thresholds_v9F.json", int8=False, threads=threads, fold=0, switchable=True, use_calib=False, len_adj=False)
    assert PL.canon(P.bound) == "fuse1", P.bound
    return P, D


def len_gpu(P) -> None:
    """Dua XLS-R + dau FT cua fold hien tai len GPU (goi sau moi set_fold). TCN / PCA van chay CPU nhu san pham."""
    import torch
    P.xlsr.cuda()
    ft = P.ft
    if ft is not None and not getattr(ft, "_p4_gpu", False):
        for k in ("layers", "ln", "proj", "tcn"):
            v = getattr(ft, k)
            for m in (v if isinstance(v, (list, tuple)) else [v]):
                m.cuda()
        ft._p4_gpu = True


def encode_gpu(P, y: np.ndarray) -> np.ndarray:
    """Ban sao Product.encode (khuc CHUNK_S chong 2 s, bo nua phan chong) nhung chay XLS-R + FT tren GPU; chi tra khung L12 + dat P._ftp."""
    import torch
    from v6.product import pipeline as PL
    SR, n, L, ov = PL.SR, len(y), int(PL.CHUNK_S * PL.SR), int(PL.OVL_S * PL.SR)
    starts = list(range(0, max(1, n - ov), L - ov)) or [0]
    frames, P._ftp = [], ([] if P.ft is not None else None)
    for ci, s0 in enumerate(starts):
        seg = y[s0:s0 + L]
        if len(seg) < SR // 2:
            break
        x = P.fx(seg.astype(np.float32), sampling_rate=SR, return_tensors="pt").input_values.cuda()
        with torch.no_grad():
            hs = P.xlsr(x, output_hidden_states=True).hidden_states
        T = hs[12].shape[1]
        a = 0 if ci == 0 else int(round(ov / 2 / SR / PL.DT))
        b = T if ci == len(starts) - 1 or s0 + L >= n else (L - ov) // (SR // 50) + int(round(ov / 2 / SR / PL.DT))
        frames.append(hs[12][0, a:b].float().cpu().numpy())
        if P._ftp is not None:
            P._ftp.append(P.ft.chunk_probs(hs[P.ft.first])[a:b])
    return np.concatenate(frames).astype(np.float32)


GPU = False


def doi_fold(P, k: int) -> None:
    P.set_fold(k)
    if GPU:
        len_gpu(P)


def cham(P, y: np.ndarray) -> tuple:
    h = encode_gpu(P, y) if GPU else P.encode(y)[0]
    z = pca_z(h, P.W)
    pb = P.frame_probs(P.bound, z, {})
    return z, pb.astype(np.float16)


def kiem(a) -> None:
    """So khop voi khung + OOF fuse1 goc tren tep da co (theo fold nguoi noi). In tuong quan / sai lech; khong ghi tep nao."""
    P, D = nap_he_thong(a.threads)
    goc = pickle.load(open(os.path.join(KHO, ".tmp_v6", "cache", "boundary_oof_fuse1.pkl"), "rb"))
    recs = []
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(KHO, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            w = os.path.normpath(os.path.join(V4, e["wav"]))
            if e["cfg"] == "goc" and e["id"] in goc and os.path.exists(w) and os.path.exists(os.path.join(FR, e["id"] + ".npy")):
                recs.append((e, w))
    rng = np.random.default_rng(0)
    pick = [recs[k] for k in rng.choice(len(recs), a.n, replace=False)]
    rz, rp, dmax, t0, dur = [], [], [], time.time(), 0.0
    for e, w in sorted(pick, key=lambda r: D.person_fold(r[0]["meta"])):
        doi_fold(P, D.person_fold(e["meta"]))
        y = doc_wav(w); dur += len(y) / 16000
        z, pb = cham(P, y)
        z0, p0 = np.load(os.path.join(FR, e["id"] + ".npy")).astype(np.float32), goc[e["id"]].astype(np.float32)
        n = min(len(z), len(z0), len(p0), len(pb))
        rz.append(np.corrcoef(z[:n].astype(np.float32).ravel(), z0[:n].ravel())[0, 1])
        rp.append([np.corrcoef(pb[:n, c].astype(np.float32), p0[:n, c])[0, 1] for c in (0, 1)])
        dmax.append([abs(float(pb[:n, c].max()) - float(p0[:n, c].max())) for c in (0, 1)])
    rp, dmax = np.array(rp), np.array(dmax)
    print(f"{a.n} tep, {dur:.0f} s am thanh, {time.time() - t0:.0f} s xu ly (RTF {(time.time() - t0) / dur:.3f})")
    print(f"tuong quan khung z: trung vi {np.median(rz):.4f}, min {np.min(rz):.4f}")
    for c, k in ((0, "ghep"), (1, "xoa")):
        print(f"fuse1 {k}: tuong quan khung trung vi {np.nanmedian(rp[:, c]):.4f} (p10 {np.nanpercentile(rp[:, c], 10):.4f}); "
              f"|max moi - max goc| trung vi {np.median(dmax[:, c]):.4f}, p90 {np.percentile(dmax[:, c], 90):.4f}")


def chay(a) -> None:
    P, D = nap_he_thong(a.threads)
    recs = json.load(open(os.path.join(KHO, "data_labels", "v6", a.bo, "manifest.json"), encoding="utf-8"))
    recs = [r for k, r in enumerate(sorted(recs, key=lambda r: r["id"])) if k % a.nshard == a.shard]
    out_p = os.path.join(OOF, f"fuse1_{a.bo}_s{a.shard}.pkl")
    out = pickle.load(open(out_p, "rb")) if os.path.exists(out_p) else {}
    todo = sorted((r for r in recs if r["id"] not in out), key=lambda r: D.person_fold(r["meta"]))
    print(f"{a.bo} shard {a.shard}/{a.nshard}: {len(recs)} tep, con {len(todo)}", flush=True)
    t0, dur = time.time(), 0.0
    for k, r in enumerate(todo):
        doi_fold(P, D.person_fold(r["meta"]))
        y = doc_wav(os.path.normpath(os.path.join(V4, r["wav"]))); dur += len(y) / 16000
        z, pb = cham(P, y)
        fz = os.path.join(FR, r["id"] + ".npy")
        if not os.path.exists(fz):
            np.save(fz, z)
        out[r["id"]] = pb
        if (k + 1) % 100 == 0 or k + 1 == len(todo):
            pickle.dump(out, open(out_p + ".tmp", "wb")); os.replace(out_p + ".tmp", out_p)
            print(f"  {k + 1}/{len(todo)} - RTF {(time.time() - t0) / max(dur, 1):.3f}", flush=True)
    print("xong ->", out_p)


def gop(a) -> None:
    out = {}
    for p in sorted(glob.glob(os.path.join(OOF, f"fuse1_{a.bo}_s*.pkl"))):
        out.update(pickle.load(open(p, "rb")))
    n = len(json.load(open(os.path.join(KHO, "data_labels", "v6", a.bo, "manifest.json"), encoding="utf-8")))
    p = os.path.join(OOF, f"fuse1_{a.bo}.pkl")
    pickle.dump(out, open(p, "wb"))
    print(f"{len(out)}/{n} tep -> {p}")


def selftest() -> None:
    rng = np.random.default_rng(0)
    h = rng.normal(size=(50, 1024)).astype(np.float32) + 3.0
    W = rng.normal(size=(1024, 64)).astype(np.float32)
    z = pca_z(h, W)
    assert z.shape == (50, 64) and z.dtype == np.float16
    assert np.allclose(pca_z(h + 7.0, W).astype(np.float32), z.astype(np.float32), atol=0.5)    # tru trung vi -> bat bien voi dich chuyen
    print("trich_khung selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("buoc", choices=["kiem", "chay", "gop"])
        ap.add_argument("--bo", default="p4_dieukien")
        ap.add_argument("--n", type=int, default=40)
        ap.add_argument("--shard", type=int, default=0)
        ap.add_argument("--nshard", type=int, default=1)
        ap.add_argument("--threads", type=int, default=12)
        ap.add_argument("--gpu", action="store_true", help="XLS-R + dau FT tren GPU (dat CUDA_VISIBLE_DEVICES); TCN / PCA van CPU")
        a = ap.parse_args()
        GPU = a.gpu
        {"kiem": kiem, "chay": chay, "gop": gop}[a.buoc](a)
