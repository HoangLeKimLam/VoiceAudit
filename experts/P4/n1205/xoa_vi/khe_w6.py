# -*- coding: utf-8 -*-
"""05/12 (P0 thu 04/12 viec 4, huong (i)): DINH GIA LoRA xoa W6B2 (3 seed, DUNG FOLD nguoi noi, khong hoc lai) CHAM TAI MOI KHOANG GIUA TU (CTC)
thay vi chi tai dinh cot xoa. Cau hoi: o ngan sach vu oan tep that 0,5 / 1 / 2 %, quet khoang giua tu co bat them moi xoa (nhat la moi «khong ung
vien») so voi cham tai dinh cot xoa hien co khong? Chua doi cot nao, chua hoc gi.
  trich --shard j --nshard m [--dev cuda]  -> cache/n1205_khe_w6/s{j}of{m}.pkl  {id: {"t": khung, "loai": 0 khe / 1 dinh, "lg": (3, n) logit}}
  dem                                     : so tep / ung vien (khong chay mo hinh)
  danh_gia                                -> experts/P4/n1205/xoa_vi/DINH_GIA_KHE_W6.md
Ung vien: tep THAT vi goc khong VSS -> moi khoang giua tu (k >= 3 khung) + moi dinh cot xoa h6w6b2m3_vft4v (>= 0,02, cach >= 15 khung);
tep co moi xoa -> chi ung vien trong +-1 s quanh moi (chi do recall; do precision tren tep sua khac de buoc sau)."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1204", "khe_asr"))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1205_khe_w6")
DT, QUANH, KMIN = 0.02, 1.0, 3


def ds() -> list:
    """[(id, wav, fold, la_that, [moi xoa s], [khung ung vien], [loai])] sap theo id (ham thuan theo dia)."""
    from scipy.signal import find_peaks
    from experts.P4 import common as C
    import khe as K
    items = C.items_nat(); O = pickle.load(open(os.path.join(C.OOF_DIR, "h6w6b2m3_vft4v.pkl"), "rb"))
    ctc = pickle.load(open(os.path.join(K.CD, "ctc_vi.pkl"), "rb")); out = []
    for i in sorted(i for i, it in items.items() if it["set"] == "v6natvi" and it["cfg"] == "goc" and it.get("wav")
                    and str(it["meta"].get("source")) != "vss" and i in O and i in ctc):
        it = items[i]; xo = C.joints2(it["meta"])[1]
        if not it["real"] and not xo:
            continue
        c = ctc[i]; kh = [int(round((a + b) / 2)) for a, b in K.khe(c["am"].astype(int), c["blank"], c["ws"], KMIN)]
        dn = [int(t) for t in find_peaks(np.asarray(O[i], np.float32)[:, 1], height=0.02, distance=15)[0]]
        t, lo = kh + dn, [0] * len(kh) + [1] * len(dn)
        if xo:
            g = [k for k, f in enumerate(t) if min(abs(f * DT - j) for j in xo) <= QUANH]; t, lo = [t[k] for k in g], [lo[k] for k in g]
        out.append((i, it["wav"], int(it["fold"]), bool(it["real"]), list(xo), t, lo))
    return out


def trich(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "p4_ghep_xoa_v1"))
    import score as SC
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    os.makedirs(CD, exist_ok=True)
    D = [x for k, x in enumerate(ds()) if k % a.nshard == a.shard]; D.sort(key=lambda x: x[2])    # theo fold: LoRA nap dem theo duong dan
    W = SC.W2B(a.dev); out, t0, n = {}, time.time(), 0
    for k, (i, w, f, _, _, ts, lo) in enumerate(D):
        x = doc_wav(w); lg = W.logit_lora(x, ts, SC.duong(f)["w6"], SC.W6, bs=16, tung=True)
        out[i] = {"t": np.asarray(ts, np.int32), "loai": np.asarray(lo, np.int8), "lg": lg.astype(np.float32)}; n += len(ts)
        if k % 50 == 0:
            print(f"  {k}/{len(D)} tep, {n} ung vien, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(CD, f"s{a.shard}of{a.nshard}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich {a.shard}/{a.nshard}: {len(D)} tep, {n} ung vien, {time.time() - t0:.0f} s -> {p}", flush=True)


def dem(a) -> None:
    D = ds(); th = [x for x in D if x[3]]; xo = [x for x in D if x[4]]
    print(f"tep that {len(th)} ({sum(len(x[5]) for x in th)} ung vien, khe {sum(x[6].count(0) for x in th)}), "
          f"tep co moi xoa {len(xo)} ({sum(len(x[4]) for x in xo)} moi, {sum(len(x[5]) for x in xo)} ung vien)")


def danh_gia(a) -> None:
    import glob
    from experts.P4 import common as C
    S = {}
    for p in sorted(glob.glob(os.path.join(CD, "s*of*.pkl"))):
        S.update(pickle.load(open(p, "rb")))
    D = [x for x in ds() if x[0] in S]; O = pickle.load(open(os.path.join(C.OOF_DIR, "h6w6b2m3_vft4v.pkl"), "rb"))
    L = ["# Định giá: LoRA xoá W6B2 chấm tại mọi khoảng giữa từ — 05/12", "", __doc__.split("\n", 1)[1].strip().replace("\n", "  \n"), "",
         f"Tệp thật: {sum(x[3] for x in D)}; tệp có mối xoá: {sum(bool(x[4]) for x in D)} ({sum(len(x[4]) for x in D)} mối). "
         "Điểm = TB logit 3 seed. Ngưỡng = phân vị (1 − ngân sách) của điểm MAX mỗi tệp thật trên tập ứng viên đang xét. "
         "Bắt = có ứng viên trong ±0,3 s quanh mối đạt ngưỡng. «Không ứng viên» = cột xoá hiện tại max ±0,5 s < 0,02.", "",
         "| ứng viên | ngân sách | ngưỡng | bắt: mọi mối | bắt: mối không ứng viên | bắt: mối CÓ ứng viên |", "|---|---|---|---|---|---|"]
    for ten, keep in (("đỉnh cột xoá (như hiện nay)", (1,)), ("khoảng giữa từ", (0,)), ("khoảng giữa từ ∪ đỉnh", (0, 1))):
        mx, moi = [], []
        for i, _, _, real, xo, _, _ in D:
            r = S[i]; m = np.isin(r["loai"], keep); sc = r["lg"].mean(0)[m]; tt = r["t"][m] * DT
            if real:
                mx.append(sc.max() if len(sc) else -np.inf)
            c1 = np.asarray(O[i], np.float32)[:, 1]
            for j in xo:
                f = int(j / DT); w = c1[max(0, f - 25):f + 26]; kh = (w.max() if len(w) else 0) < 0.02
                near = sc[np.abs(tt - j) <= 0.3]; moi.append((near.max() if len(near) else -np.inf, kh))
        mx = np.asarray(mx); s_, kh = np.array([m[0] for m in moi]), np.array([m[1] for m in moi])
        for b in (0.005, 0.01, 0.02):
            th = np.quantile(mx, 1 - b, method="higher"); hit = s_ >= th
            L.append(f"| {ten} | {b:.1%} | {th:.2f} | {hit.mean():.3f} ({hit.sum()}/{len(hit)}) | {hit[kh].mean():.3f} ({hit[kh].sum()}/{kh.sum()}) | "
                     f"{hit[~kh].mean():.3f} ({hit[~kh].sum()}/{(~kh).sum()}) |")
    ra = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DINH_GIA_KHE_W6.md"); open(ra, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich", "dem", "danh_gia"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--dev", default="cuda")
    a = ap.parse_args(); {"trich": trich, "dem": dem, "danh_gia": danh_gia}[a.cmd](a)
