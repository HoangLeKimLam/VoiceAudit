# -*- coding: utf-8 -*-
"""Cong kiem khop (BRIEF_DONG_GOI §2.4): score.py --fold k tren tep natvi / naten (5 fold, ca tep that lan tep sua) so voi OOF da cham.
ctx dung tu kho: hs[0] int8 = int8_ft4v.nap (DUNG ham luc cham OOF) theo khuc, fuse1 = OOF, lang = manifest. Hai che do:
  A "oof"     : them ctx ft2 = OOF FT-2, z = xlsr_frames, _bang = bang ung vien OOF  -> kiem MA cua goi (phai gan trung)
  B "sanpham" : chi hs[0] + fuse1 + lang (FT-2, z tu tinh tu hs[0]; khong bang)       -> lech that khi chay san pham
  chon  --n 8 --ra <ids.json>              (moi fold x ngon ngu: n/2 tep that + n/2 tep sua, seed 1115)
  chay  --ids <ids.json> --folds 0 1 --ra <out.pkl>
  bao   --vao out*.pkl --md <md>"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

CA = os.path.join(C.P4, "cache")
BANG = {"tv": "n1113_f3_h32_bag3", "w": "n1111_m01_nen_vi", "x0": "n1111_q03_xoa_tvien", "h6": "n1113_h6i8"}
oof = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))  # noqa: E731


def chon(a) -> None:
    items = C.items_nat(); ok = set(oof("h6i8f_vft4v")); rng = np.random.default_rng(1115); out = []
    for f in range(5):
        for s in C.NAT:
            pool = [i for i, it in sorted(items.items()) if it["set"] == s and it["cfg"] == "goc" and it.get("wav") and it["fold"] == f and i in ok]
            real = [i for i in pool if items[i]["real"]]; sua = [i for i in pool if not items[i]["real"] and any(C.joints2(items[i]["meta"]))]
            out += rng.choice(real, a.n // 2, replace=False).tolist() + rng.choice(sua, a.n - a.n // 2, replace=False).tolist()
    json.dump(out, open(a.ra, "w")); print(len(out), "id ->", a.ra)


def nap_ft(tag: str) -> dict:
    out = {}
    for k in range(5):
        out.update(pickle.load(open(os.path.join(KHO, ".tmp_v6", "cache", f"boundary_oof_{tag}_f{k}.pkl"), "rb")))
    return out


def chay(a) -> None:
    import torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, os.path.join(C.P4, "h6i8_v1"))
    from experts.P4.n1111.q06_rtf import int8_ft4v as I8
    import score as S
    items = C.items_nat(); f1 = C.fuse1(); ft2 = nap_ft("ft2")
    tabs = {k: pickle.load(open(os.path.join(CA, d, "ung.pkl"), "rb")) for k, d in BANG.items()}
    B = {k: {} for k in tabs}
    for k, t in tabs.items():
        for i, tt in zip(t["id"], t["t"]):
            B[k].setdefault(i, set()).add(int(tt))
    mq, _, _, fx = I8.nap(a.threads)
    ids = [i for i in json.load(open(a.ids)) if items[i]["fold"] in a.folds]
    R = pickle.load(open(a.ra, "rb")) if os.path.exists(a.ra) else {}
    for f in a.folds:
        for i in [i for i in ids if items[i]["fold"] == f and i not in R]:
            t0 = time.time(); x = I8.doc(items[i]["wav"]); h0 = []
            for s0, _, _ in S.khuc(len(x)):
                with torch.no_grad():
                    h0.append(mq(fx(x[s0:s0 + int(S.CHUNK_S * S.SR)].astype(np.float32), sampling_rate=S.SR, return_tensors="pt").input_values,
                                 output_hidden_states=True).hidden_states[0])
            base = {"hs0_khuc": h0, "fuse1": f1[i], "lang": items[i]["meta"]["lang"]}
            memo = {}
            dk = S.dau_khung
            S.dau_khung = lambda x_, c_, M_: memo.setdefault("k", dk(x_, c_, M_))          # tang XLS-R chay 1 lan cho ca hai che do
            r = {}
            try:
                for che, extra in (("oof", {"ft2": ft2[i], "z": C.frames(i), "_bang": {k: B[k].get(i, set()) for k in B}}), ("sanpham", {})):
                    tg = {}; out = S.score_file(x, {**base, **extra}, fold=f, trung_gian=tg); r[che] = {"out": out, "tg": tg}
            finally:
                S.dau_khung = dk
            R[i] = r
            pickle.dump(R, open(a.ra + ".tmp", "wb")); os.replace(a.ra + ".tmp", a.ra)
            print(f"fold {f} {i}: {len(x) / S.SR:.1f}s, {time.time() - t0:.0f}s", flush=True)
        S.nap.cache_clear()


# ---------------------------------------------------------------- bao
def dinh(p, h=0.1):
    from scipy.signal import find_peaks
    return find_peaks(np.asarray(p, float), height=h, distance=15)[0]


def so(a, b) -> dict:
    """a moi, b OOF (cung do dai cat ngan): max|Δ|, dinh OOF > 0,1: |Δ| tai dinh, khop vi tri (moi co dinh >= 0,05 trong +-2 khung), dinh moi > 0,1 thua."""
    m = min(len(a), len(b)); a, b = np.asarray(a[:m], np.float32), np.asarray(b[:m], np.float32)
    pb, pa = dinh(b), dinh(a, 0.05)
    d_at = [float(abs(a[t] - b[t])) for t in pb]
    khop = [bool(len(pa) and np.abs(pa - t).min() <= 2) for t in pb]
    thua = [t for t in dinh(a) if not len(pb) or np.abs(pb - t).min() > 2]
    return {"max": float(np.abs(a - b).max()) if m else 0.0, "d_at": d_at, "khop": khop, "thua": len(thua), "n": len(pb)}


def bao(a) -> None:
    items = C.items_nat(); R = {}
    for p in a.vao:
        R.update(pickle.load(open(p, "rb")))
    ref = {"ghep": {"ft4": (nap_ft("ft4vh"), 0), "fuse1p": (oof("fu_ft4vh"), 0), "verify": (oof("vft4vh"), 0), "cuoi": (oof("h32f3b_vft4v"), 0)},
           "xoa": {"ft4": (nap_ft("ft4vq"), 1), "fuse1p": (oof("fu_ft4vq"), 1), "verify": (oof("vft4vq"), 1), "cuoi": (oof("h6i8f_vft4v"), 1)}}
    F2, L = nap_ft("ft2"), []
    nvi = sum(items[i]["meta"]["lang"] == "vi" for i in R)
    L += [f"# Kiểm khớp score.py --fold k vs OOF — {len(R)} tệp (vi {nvi}, en {len(R) - nvi}), {time.strftime('%d/%m %H:%M')}", "",
          "Đỉnh = cực đại cột OOF > 0,1 (cách ≥ 15 khung); «khớp» = bản mới có cực đại ≥ 0,05 trong ±2 khung; «thừa» = đỉnh mới > 0,1 không có đỉnh OOF ±2.", ""]
    for che in ("oof", "sanpham"):
        L += [f"## Chế độ {che}", "", "| cột | tầng | ngôn ngữ | tệp | max\\|Δp\\| khung: trung vị / p95 / max | đỉnh OOF | khớp vị trí | \\|Δp\\| tại đỉnh: TB / p95 / max | đỉnh \\|Δp\\| > 0,02 | đỉnh thừa |", "|---|---|---|---|---|---|---|---|---|---|"]
        for col, tangs in ref.items():
            for tang, (src, c) in tangs.items():
                for lang in ("vi", "en"):
                    S_ = [so(R[i][che]["tg"][col][tang], np.asarray(src[i], np.float32)[:, c]) for i in R if items[i]["meta"]["lang"] == lang]
                    mx = np.array([s["max"] for s in S_]); d = np.array(sum((s["d_at"] for s in S_), [])); k = sum(sum(s["khop"]) for s in S_); n = sum(s["n"] for s in S_)
                    L.append(f"| {col} | {tang} | {lang} | {len(S_)} | {np.median(mx):.4f} / {np.percentile(mx, 95):.4f} / {mx.max():.4f} | {n} | {k}/{n} | "
                             + (f"{d.mean():.4f} / {np.percentile(d, 95):.4f} / {d.max():.4f} | {(d > 0.02).sum()}" if len(d) else "- | 0") + f" | {sum(s['thua'] for s in S_)} |")
        L.append("")
    s2 = [so(R[i]["oof"]["tg"]["ft2"][:, c], np.asarray(F2[i], np.float32)[:, c]) for i in R for c in (0, 1)]
    z = [np.corrcoef(R[i]["oof"]["tg"]["z"][:min(len(C.frames(i)), len(R[i]["oof"]["tg"]["z"]))].ravel(),
                     C.frames(i)[:len(R[i]["oof"]["tg"]["z"])].ravel())[0, 1] for i in R]
    L += ["## Đầu vào tự tính (chế độ sanpham) so với OOF", "",
          f"- FT-2 int8 tự tính (tầng 0–5 đông lạnh int8 + FTHead ft_ft2 int8, khúc 32 s) vs OOF FT-2 (cột ghép + xoá): max|Δp| trung vị {np.median([s['max'] for s in s2]):.4f}, "
          f"p95 {np.percentile([s['max'] for s in s2], 95):.4f}; |Δp| tại đỉnh OOF > 0,1 TB {np.mean(sum((s['d_at'] for s in s2), [])):.4f}",
          f"- z tự tính (hs[12] int8, PCA 64) vs xlsr_frames: tương quan trung vị {np.median(z):.4f}, min {np.min(z):.4f}", ""]
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["chon", "chay", "bao"])
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--ra", default=""); ap.add_argument("--ids", default="")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4]); ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--vao", nargs="+", default=[]); ap.add_argument("--md", default="")
    a = ap.parse_args()
    {"chon": chon, "chay": chay, "bao": bao}[a.buoc](a)
