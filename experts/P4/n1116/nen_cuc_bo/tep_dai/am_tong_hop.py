# -*- coding: utf-8 -*-
"""nen_cuc_bo/tep_dai V2: MAU AM TONG HOP dung LOAI gai gia troi nhat (kieu TR 15/11), chon TU DONG tu bang phan loai buoc 2
(cache/n1118_nen_cuc_bo/phan_loai_p4_dd_tepdai_vi.pkl): nguyen nhan co so dinh lon nhat trong cac dinh >= 0,5 VA ti le o dinh / ti le o moc ngau nhien >= 1,5.
Nguon am thanh = tep THAT p4_dd_tepdai_vi (hop le de hoc); hai doan ghep luon CUNG fold nguoi noi -> fold_c dung, cham p4_dd_tepdai_vi van OOF.
  doi_nguoi_noi : doan A (tep X, ket o cho lang) + lang 0,08-0,4 s + doan B (tep Y KHAC kenh, cung fold, bat dau o cho lang); cua so tai cho noi
  nhac          : chen doan nhac (data/musan_nhac_noi, cot dung = 1, CC BY / BY-SA) bat dau HOAC ket thuc dot ngot giua loi, -12..+3 dB so loi, fade 5-30 ms;
                  cua so tai mep nhac
  dot_ngot      : nhu tr_fb.py (MUSAN noise he so dinh >= 4, 0,08-0,35 s, +0..+12 dB) nhung tren tep cao
  khac (ngat_lang / lien_mach / cuoi_vo_tay): KHONG tong hop (ngat_lang / lien_mach trung voi dang mau duong — cat o cho lang / cat trong loi;
                  khong co nguon tieng cuoi hop le) -> ghi <ra>/KHONG_AP_DUNG va thoat 0.
Bo cuc ra nhu am_hn.py. --loai ep loai (bo qua chon tu dong).
  python .../am_tong_hop.py --ra experts/P4/cache/n1118_nen_cuc_bo/x1th [--n 2500] [--loai nhac]"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import pickle
import sys

import numpy as np
import soundfile as sf

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in (KHO, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te")):
    sys.path.insert(0, p)
import tt  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a2z as AZ  # noqa: E402

SR = 16000
CD = os.path.join(C.P4, "cache", "n1118_nen_cuc_bo")
LOAI = ("doi_nguoi_noi", "nhac", "dot_ngot")


def chon_loai(pl: str) -> tuple:
    rows = pickle.load(open(pl, "rb")); dinh = [r for r in rows if r["nhom"] != "ngau_nhien"]; ng = [r for r in rows if r["nhom"] == "ngau_nhien"]
    cd, cn = collections.Counter(r["nguyen"] for r in dinh), collections.Counter(r["nguyen"] for r in ng)
    giau = {k: (v / len(dinh)) / max(cn[k] / max(len(ng), 1), 1e-3) for k, v in cd.items()}
    ung = [k for k, _ in cd.most_common() if giau[k] >= 1.5]
    return (ung[0] if ung else None), {k: (cd[k], round(giau[k], 2)) for k in cd}


def cho_lang(x: np.ndarray) -> np.ndarray:
    """giay cua cac cuc tieu nang luong < p20 (nhu x1c.cho_lang, ham thuan)."""
    hop = 320; fr = x[: len(x) // hop * hop].reshape(-1, hop).astype(np.float64)
    e = np.sqrt(np.convolve((fr ** 2).mean(1), np.ones(5) / 5, "same") + 1e-10); t = np.arange(len(e)) * hop / SR
    ok = (e < np.percentile(e, 20)) & np.r_[True, e[1:] <= e[:-1]] & np.r_[e[:-1] <= e[1:], True] & (t > 2.5) & (t < t[-1] - 2.5)
    return t[ok]


def fade(n: int, k: int) -> np.ndarray:
    w = np.ones(n, np.float32); k = max(1, min(k, n // 4)); w[:k] = np.linspace(0, 1, k); w[-k:] = np.linspace(1, 0, k); return w


def sinh(loai: str, tep: list, rng, nhac: list, nhieu: list):
    """-> (am thanh z, giay moc) hoac None. tep: [(wav, fold, kenh)] cung fold da chon."""
    x = AZ.A1.doc_wav(tep[0][0]).astype(np.float32)
    if len(x) < 8 * SR:
        return None
    if loai == "doi_nguoi_noi":
        y = AZ.A1.doc_wav(tep[1][0]).astype(np.float32); la, lb = cho_lang(x), cho_lang(y)
        if not len(la) or not len(lb):
            return None
        ta, tb_ = rng.choice(la), rng.choice(lb); A, Bv = x[int((ta - 3) * SR):int(ta * SR)], y[int(tb_ * SR):int((tb_ + 3) * SR)]
        if len(A) < 2 * SR or len(Bv) < 2 * SR:
            return None
        Bv = Bv * (np.sqrt((A ** 2).mean()) + 1e-6) / (np.sqrt((Bv ** 2).mean()) + 1e-6) * 10 ** (rng.uniform(-6, 6) / 20)
        nen = min(np.sqrt((A[k:k + 320] ** 2).mean()) for k in range(0, len(A) - 320, 320))           # tieng nen = khung 20 ms em nhat cua A
        g = rng.normal(0, nen + 1e-6, int(rng.uniform(0.08, 0.4) * SR)).astype(np.float32)
        z = np.concatenate([A, g, Bv]); return np.clip(z, -1, 1), len(A) / SR + len(g) / (2 * SR)
    t = rng.uniform(3, len(x) / SR - 3); z = x.copy(); rl = np.sqrt((x[int((t - 0.5) * SR):int((t + 0.5) * SR)] ** 2).mean()) + 1e-6
    if loai == "nhac":
        m = nhac[rng.integers(len(nhac))]; L = int(rng.uniform(1.5, 4) * SR)
        if len(m) <= L:
            return None
        s = rng.integers(len(m) - L); seg = m[s:s + L] / (np.sqrt((m[s:s + L] ** 2).mean()) + 1e-6) * rl * 10 ** (rng.uniform(-12, 3) / 20)
        w = np.ones(L, np.float32); k = int(rng.uniform(0.005, 0.03) * SR); bat = rng.random() < 0.5      # mep dot ngot o dau (bat) hoac cuoi
        w[:k] = np.linspace(0, 1, k) if bat else 1; w[-k:] = 1 if bat else np.linspace(1, 0, k)
        a = int(t * SR) if bat else int(t * SR) - L
        if a < 0 or a + L > len(z):
            return None
        z[a:a + L] += seg * w; return np.clip(z, -1, 1), t
    if loai == "dot_ngot":
        for _ in range(50):
            q = nhieu[rng.integers(len(nhieu))]; L = int(rng.uniform(0.08, 0.35) * SR)
            if len(q) <= L:
                continue
            s = rng.integers(len(q) - L); y = q[s:s + L]; r = np.sqrt((y ** 2).mean()) + 1e-8
            if np.abs(y).max() / r >= 4.0 and r > 1e-3:
                a = int(t * SR); z[a:a + L] += y / r * rl * 10 ** (rng.uniform(0, 12) / 20) * fade(L, 80); return np.clip(z, -1, 1), t + L / (2 * SR)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--ra", required=True); ap.add_argument("--n", type=int, default=2500); ap.add_argument("--loai", default="")
    ap.add_argument("--pl", default=os.path.join(CD, "phan_loai_p4_dd_tepdai_vi.pkl")); a = ap.parse_args(); os.makedirs(a.ra, exist_ok=True)
    loai, tk = (a.loai, {}) if a.loai else chon_loai(a.pl)
    print(f"phan loai (so dinh, ti le giau so ngau nhien): {tk} -> loai {loai}", flush=True)
    if loai not in LOAI:
        open(os.path.join(a.ra, "KHONG_AP_DUNG"), "w").write(f"{loai} {tk}\n"); print("KHONG_AP_DUNG", loai); return
    tb = {i: v for i, v in tt.tep_bo("p4_dd_tepdai_vi").items() if v[3].startswith("nguyen")}
    theo_fold = collections.defaultdict(list)
    for i, v in tb.items():
        theo_fold[v[2]].append((v[0], v[2], v[1].get("person"), i))
    nhac, nhieu = [], []
    if loai == "nhac":
        for r in csv.DictReader(open(os.path.join(KHO, "data", "musan_nhac_noi", "danh_sach.tsv"), encoding="utf-8"), delimiter="\t"):
            if r["tep"].startswith("music/") and r["dung"] == "1":
                y, sr = sf.read(os.path.join(KHO, "data", "musan_nhac_noi", r["tep"]), dtype="float32"); y = y if y.ndim == 1 else y.mean(1)
                if sr == SR:
                    nhac.append(y)
    if loai == "dot_ngot":
        for f in sorted(glob.glob(os.path.join(KHO, "data", "musan_noise", "**", "*.wav"), recursive=True)):
            y, sr = sf.read(f, dtype="float32"); y = y if y.ndim == 1 else y.mean(1)
            if sr == SR:
                nhieu.append(y)
    rng = np.random.default_rng(0); F, K, FO, meta = [], [], [], []; folds = sorted(theo_fold)
    while len(meta) < a.n:
        f = folds[rng.integers(len(folds))]; L_ = theo_fold[f]; p = L_[rng.integers(len(L_))]
        khac = [q for q in L_ if q[2] != p[2]]
        if loai == "doi_nguoi_noi" and not khac:
            continue
        o = sinh(loai, [p, khac[rng.integers(len(khac))] if khac else p], rng, nhac, nhieu)
        if o is None:
            continue
        z, tm = o; fr = int(round(tm / C.DT)); W, st, kk = AZ.cua_so(len(z), np.array([fr]))
        if W != AZ.L:
            continue
        Fb = AZ.fbank([z[s:s + W] for s in st]); x_ = np.zeros((1, 200, 80), np.float16); x_[:, : Fb.shape[1]] = Fb[:, :200]
        F.append(x_); K.append(AZ.k_ra(kk)); FO.append(f); meta.append({"id": p[3], "t": float(tm), "loai": loai, "fold": int(f)})
    n = len(meta)
    np.save(os.path.join(a.ra, "fb_c.npy"), np.concatenate(F)); np.save(os.path.join(a.ra, "kz_c.npy"), np.concatenate(K))
    np.savez(os.path.join(a.ra, "lab_c.npz"), y=np.zeros(n, np.int8), yx=np.zeros(n, np.int8)); np.save(os.path.join(a.ra, "fold_c.npy"), np.array(FO, np.int64))
    json.dump(meta, open(os.path.join(a.ra, "meta_c.json"), "w"))
    print(f"am_tong_hop {loai}: {n} cua so am, fold {np.bincount(FO).tolist()} -> {a.ra}")


if __name__ == "__main__":
    main()
