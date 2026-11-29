# -*- coding: utf-8 -*-
"""H1 buoc 1 (CONTEXT #239/#240): chay THAT dau FT-4v (fold 0, int8 nhu san pham) tren cua so +-W quanh khung fuse1 chung >= tau,
so voi chay ca tep (khuc 32 s nhu Product). Do:
  (a) anh huong cat ngu canh: tai cac dinh REF (cot ghep / xoa vuot nguong @ 0,5 %) va moi khung trong cua so: |dp| va corr;
  (b) thoi gian that (1 luong, CPU) cua phan nhanh FT-4v: cua so / ca tep, de quy doi RTF (b).
Tep: fold 0 natvi + naten goc khong VSS, lay deu theo thu tu co dinh (--n). Tau co dinh {0,01; 0,03}.
Cong buoc 1 (dat truoc): o mot tau, tai dinh REF: |dp| p95 <= 0,02 va ti le dinh doi phia nguong <= 0,5 %; RTF (b) quy doi <= 0,060.
  python experts/P4/n1112/h1_cascade/b1.py --n 300 --shard j --nshard m   -> cache;  ... --gop --nshard m --md experts/P4/dem/N1112_H1_B1.md"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4.n1111.q06_rtf import int8_ft4v as Q  # noqa: E402  (khong import v6 cua kho)

CD = os.path.join(KHO, "experts", "P4", "cache", "n1112_h1")
TAUS, DT = (0.01, 0.03), 0.02


def runs(mask: np.ndarray) -> list:
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def chuan_bi(n: int) -> None:
    """PROCESS RIENG (dung v6 cua kho): danh sach tep + cot fuse1 chung -> cache, de buoc chay chi import v6 cua he thong (FTHead)."""
    from experts.P4 import common as C
    from experts.P4.n1112.h1_cascade.b0 import items
    it = items(); f1 = C.fuse1()
    ds = [(i, w) for i, w in Q.ds_tep(0) if i in it and not it[i]["vss"] and i in f1]
    ds = ds[:: max(1, len(ds) // n)][:n]
    os.makedirs(CD, exist_ok=True)
    pickle.dump([(i, w, it[i], np.asarray(f1[i], np.float32)[:, :2]) for i, w in ds], open(os.path.join(CD, "ds.pkl"), "wb"))
    print(f"chuan_bi: {len(ds)} tep")


def cua_so(B: np.ndarray, t: float, w: int) -> list:
    gate = (B >= t).any(1); T = len(B); win = np.zeros(T, bool)
    for d0, d1 in runs(gate):
        win[max(0, d0 - w):min(T, d1 + w)] = True
    return runs(win)


def chay(n: int, j: int, m: int, W: float) -> None:
    sys.path.insert(0, Q.HT)
    from v6.product.fthead import FTHead
    ds = pickle.load(open(os.path.join(CD, "ds.pkl"), "rb"))[j::m]
    mq, L12, ln, fx = Q.nap(1)
    H = FTHead(os.path.join(Q.CACHE, "ft_ft4v_f0.pt"), L12, ln, int8=True)
    w = int(round(W / DT)); out = {}
    for k, (i, wav, meta, B) in enumerate(ds):
        y = Q.doc(wav)
        t0 = time.process_time(); full = Q.diem(mq, H, fx, y); tf = time.process_time() - t0
        r = {"full": full.astype(np.float16), "tf": tf, "dur": len(y) / Q.SR, "lang": meta["lang"], "real": meta["real"]}
        for t in TAUS:
            P = np.zeros_like(full); tw = 0.0
            for a, b in cua_so(B, t, w):
                s0, s1 = a * DT, b * DT
                seg = y[int(s0 * Q.SR):int(s1 * Q.SR)]
                if len(seg) < Q.SR // 2:
                    continue
                t0 = time.process_time(); p = Q.diem(mq, H, fx, seg); tw += time.process_time() - t0
                nn = min(len(p), len(P) - a); P[a:a + nn] = p[:nn]
            r[t] = (P.astype(np.float16), tw, cua_so(B, t, w))
        out[i] = r
        if k % 20 == 0:
            print(f"  {k}/{len(ds)}", flush=True)
    os.makedirs(CD, exist_ok=True)
    p = os.path.join(CD, f"b1_s{j}of{m}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print("->", p)


def gop(m: int, md: str) -> None:
    R = {}
    for j in range(m):
        R.update(pickle.load(open(os.path.join(CD, f"b1_s{j}of{m}.pkl"), "rb")))
    from scipy.signal import find_peaks
    ids = list(R)
    # nguong REF xap xi cho dinh: phan vi 99,5 % max cot tren tep that cung ngon ngu trong mau (chi de dem dinh doi phia)
    L = [f"# N1112 H1 bước 1 — FT-4v fold 0 int8 chạy theo cửa sổ vs cả tệp ({len(ids)} tệp, CPU 1 luồng)", "",
         "| τ | Δp tại đỉnh cả-tệp ≥ 0,1 (p50 / p95 / max) | % đỉnh đổi phía 0,5 | corr khung trong cửa sổ (trung vị) | thời gian cửa sổ / cả tệp: vi mọi / vi thật / en mọi / en thật | RTF (b) quy đổi |",
         "|---|---|---|---|---|---|"]
    for t in TAUS:
        dp, flip, cr = [], 0, []
        tm = {k: [0.0, 0.0] for k in ("vi", "vi_that", "en", "en_that")}
        npk = 0
        for i in ids:
            r = R[i]; F = r["full"].astype(np.float32); P, tw, ws = r[t]; P = P.astype(np.float32)
            for k in ([r["lang"], r["lang"] + "_that"] if r["real"] else [r["lang"]]):
                tm[k][0] += tw; tm[k][1] += r["tf"]
            for c in (0, 1):
                pks, pr = find_peaks(F[:, c].astype(float), height=0.1, distance=15)
                for pk in pks[np.argsort(-pr["peak_heights"])][:8]:
                    npk += 1; d = abs(float(P[pk, c]) - float(F[pk, c])); dp.append(d)
                    flip += (F[pk, c] >= 0.5) != (P[pk, c] >= 0.5)
            for a, b in ws:
                if b - a > 5 and F[a:b, 0].std() > 1e-4 and P[a:b, 0].std() > 1e-4:
                    cr.append(np.corrcoef(F[a:b, 0], P[a:b, 0])[0, 1])
        fr = {k: v[0] / max(v[1], 1e-9) for k, v in tm.items()}
        rtf_b = 0.0511 * fr["vi"] + 0.0025 + 0.0207
        L.append(f"| {t:g} | {np.percentile(dp, 50):.4f} / {np.percentile(dp, 95):.4f} / {max(dp):.4f} (n {npk}) | {100 * flip / max(npk, 1):.2f} % | "
                 f"{np.median(cr):.4f} | {fr['vi']:.3f} / {fr['vi_that']:.3f} / {fr['en']:.3f} / {fr['en_that']:.3f} | {rtf_b:.4f} |")
    L += ["", "RTF (b) quy đổi = 0,0511 (nhánh FT-4v 4 nhân thật, N1112_RTF_BAG2 §1) × tỉ lệ thời gian cửa sổ vi + 0,0025 verify + 0,0207 thành viên 1 seed (cùng nguồn).",
          "**Cổng bước 1** (đặt trước): Δp p95 ≤ 0,02, đổi phía ≤ 0,5 %, RTF (b) ≤ 0,060 ở cùng một τ."]
    s = "\n".join(L); print(s)
    open(os.path.join(KHO, md), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--W", type=float, default=2.0); ap.add_argument("--gop", action="store_true"); ap.add_argument("--chuan_bi", action="store_true"); ap.add_argument("--md", default="experts/P4/dem/N1112_H1_B1.md")
    a = ap.parse_args()
    chuan_bi(a.n) if a.chuan_bi else gop(a.nshard, a.md) if a.gop else chay(a.n, a.shard, a.nshard, a.W)
