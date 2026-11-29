# -*- coding: utf-8 -*-
"""P4 - PHAN TICH BANG SO DO TAY cho bo nghe mu VSS (thay cho tai nguoi, chi la goi y): tai moi doan trong experts/P4/nghe_vss_khoa.csv
tinh 44 dac trung hai phia cua arm_verify.peak_feats (san nhieu, MFCC, F0, gian doan mau, flux, VAD, XLS-R trai/phai...) tai moc,
roi so nhom 'bao' (31) vs 'doi_chung' (31) bang Mann-Whitney U. Neu nhom bao lech ro o cac dau hieu DOC LAP voi fuse1 (cot >= 14)
-> VSS co vet cat that (phuong an C cua DE_XUAT); neu chi lech o cot fuse1 (1-10) -> fuse1 nham, khong phai vet cat.
  python -m experts.P4.phan_tich_vss        -> experts/P4/dem/PHAN_TICH_VSS.md
  python -m experts.P4.phan_tich_vss selftest"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

from experts.P4 import arm_verify as V
from experts.P4 import common as C

TEN = ["chan", "p_fuse1", "logit_fuse1", "zscore_fuse1", "max_tep", "p/max", "fuse1_ghep", "fuse1_xoa", "fuse1_den", "fuse1_voi", "fuse1_spl",
       "t", "T-t", "T", "rms_L", "rms_R", "rms_L-R", "zcr_L", "zcr_R", "|san_nhieu_L-R|", "san_nhieu_L-R", "san_L", "san_R",
       "mfcc_dist", "mfcc_dist_no0", "f0_L", "f0_R", "f0_semitone", "voiced_L", "voiced_R", "gian_doan_mau", "flux", "vad_L", "vad_R",
       "vad_L-R", "dist_transition", "xlsr_dist", "xlsr_logstd", "surp_at", "surp_loc", "logn_L", "logn_R", "voiced_LR", "lech>6dB"]


def mwu(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(AUC = P(a > b), p hai phia) Mann-Whitney (ham thuan)."""
    from scipy.stats import mannwhitneyu
    r = mannwhitneyu(a, b, alternative="two-sided")
    return float(r.statistic / (len(a) * len(b))), float(r.pvalue)


def main() -> None:
    import soundfile as sf
    items, f1 = C.items_nat(), C.fuse1()
    rows = list(csv.DictReader(open(C.P4 + "/nghe_vss_khoa.csv", encoding="utf-8")))
    X, G = [], []
    for r in rows:
        i = r["id"]
        x, sr = sf.read(items[i]["wav"], dtype="float32")
        p6 = f1[i].astype(np.float32)
        t = int(min(float(r["giay_trong_tep"]) / C.DT, len(p6) - 1))
        X.append(V.peak_feats(x, C.frames(i), p6, None, t, 1 if r["kenh"] == "xoa" else 0)); G.append(r["nhom"])
    X, G = np.array(X), np.array(G)
    a, b = X[G == "bao"], X[G == "doi_chung"]
    L = [f"# Phan tich so do tay bo nghe mu VSS — {len(a)} doan bi bao vs {len(b)} doi chung (Mann-Whitney)", "",
         "Cot 1-10 phu thuoc fuse1 (mo hinh bi nghi); cot >= 14 la so do tay doc lap. AUC = P(bao > doi chung).", "",
         "| # | dau hieu | trung vi bao | trung vi doi chung | AUC | p | doc lap fuse1? |", "|---|---|---|---|---|---|---|"]
    res = []
    for c in range(X.shape[1]):
        if c in (0, 11, 12, 13) or a[:, c].std() + b[:, c].std() == 0:
            continue
        auc, p = mwu(a[:, c], b[:, c])
        res.append((p, c, auc))
    for p, c, auc in sorted(res):
        L.append(f"| {c} | {TEN[c]} | {np.median(a[:, c]):.3f} | {np.median(b[:, c]):.3f} | {auc:.2f} | {p:.3g} | {'co' if c >= 14 else 'KHONG'} |")
    doc = [(p, c, auc) for p, c, auc in res if c >= 14 and p < 0.05]
    L += ["", f"**Dau hieu doc lap fuse1 lech co y nghia (p < 0,05): {len(doc)}** — " +
          (", ".join(f"{TEN[c]} (AUC {auc:.2f})" for _, c, auc in sorted(doc)) if doc else "khong co"),
          "", "Doc: nhieu dau hieu doc lap lech (san nhieu / MFCC / gian doan mau / F0) -> nghi VSS co vet cat that -> phuong an C; "
          "chi lech o cot fuse1 -> vu oan la cua mo hinh + lech fold -> phuong an A/B. Day la goi y bang so, chua thay tai nguoi."]
    p = os.path.join(C.DEM, "PHAN_TICH_VSS.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:30])); print("->", p)


def selftest() -> None:
    rng = np.random.default_rng(0)
    auc, p = mwu(rng.normal(1.5, 1, 60), rng.normal(0, 1, 60))
    assert auc > 0.75 and p < 0.001
    auc2, p2 = mwu(rng.normal(0, 1, 40), rng.normal(0, 1, 40))
    assert 0.3 < auc2 < 0.7 and len(TEN) == V.NF
    print("phan_tich_vss selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
