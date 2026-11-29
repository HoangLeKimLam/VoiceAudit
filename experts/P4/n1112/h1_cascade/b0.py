# -*- coding: utf-8 -*-
"""H1 buoc 0 (HUONG_FABLE_1211, CONTEXT #239): cascade cho nhanh FT-4v rieng — chi chay FT-4v tren cua so +-W s quanh khung
fuse1 CHUNG (FT-2 + TCN, he thong da tinh san) co cot ghep hoac xoa >= tau. CHI DOC OOF co san, CPU 1 luong.
Do, moi seed nen REF (q02_zwx cot 0 + q03x0 cot 1) va moi tau trong luoi CO DINH:
  (i)  phu: ti le "su kien bat" cua REF (dinh vuot nguong @ 0,5 %, nguong = phan vi 1 - q max tep that cung ngon ngu fold khac,
       vi bo VSS khoi tap dat nguong nhu Ctx9) nam trong cua so — tinh rieng tep sua (bat dung) va tep that (vu oan);
  (ii) ti le thoi luong phai chay nhanh FT-4v, theo quan the: vi moi tep (goc, khong VSS), vi that, en moi tep, en that.
Cong buoc 0 (dat truoc): ton tai tau voi (i) >= 99,5 % tren tep sua moi seed va (ii) <= 0,70 tren vi moi tep.
  python experts/P4/n1112/h1_cascade/b0.py [--W 2.0] [--md experts/P4/dem/N1112_H1_B0.md]"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, BASE)
OOF = os.path.join(BASE, "experts", "P4", "oof")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
TAUS = (0.001, 0.003, 0.01, 0.03)
Q, DT = 0.005, 0.02


def items() -> dict:
    from v6.boundary.detect import person_fold
    out = {}
    for s, lg in (("natvi", "vi"), ("naten", "en")):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            if e["cfg"] != "goc" or m.get("ngoai_pham_vi") or m.get("tam_loai") or m.get("chinh_sach") or m.get("lockbox"):
                continue
            out[e["id"]] = dict(lang=lg, real=not m.get("level2"), vss=m.get("source") == "vss",
                                fold=person_fold(m))
    return out


def runs(mask: np.ndarray) -> list:
    """[(dau, cuoi)] cac doan True lien tiep."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--W", type=float, default=2.0); ap.add_argument("--md", default="")
    a = ap.parse_args(); w = int(round(a.W / DT))
    from experts.P4 import common as C
    it = items(); f1 = C.fuse1()
    L = [f"# N1112 H1 bước 0 — cascade FT-4v theo cửa sổ ±{a.W:g} s quanh fuse1 chung ≥ τ (CPU, OOF có sẵn)", "",
         "Phủ = % sự kiện bắt (đỉnh REF vượt ngưỡng @ 0,5 %) nằm trong cửa sổ. Thời lượng = % khung phải chạy nhánh FT-4v.", "",
         "| seed | τ | phủ sự kiện tệp sửa vi / en | phủ sự kiện tệp thật vi / en | thời lượng vi mọi / vi thật / en mọi / en thật |",
         "|---|---|---|---|---|"]
    ok_any = {t: True for t in TAUS}
    for s in SEEDS:
        g = pickle.load(open(os.path.join(OOF, f"q02_zwx_{s}.pkl"), "rb")); x = pickle.load(open(os.path.join(OOF, f"q03x0_{s}.pkl"), "rb"))
        ids = [i for i in it if i in g and i in x and i in f1]
        sc = {}
        for i in ids:
            a0, a1, b = np.asarray(g[i], np.float32), np.asarray(x[i], np.float32), np.asarray(f1[i], np.float32)
            n = min(len(a0), len(a1), len(b))
            sc[i] = (np.stack([a0[:n, 0], a1[:n, 1]], 1), b[:n, :2])
        th = {}
        for lg in ("vi", "en"):
            rr = [i for i in ids if it[i]["lang"] == lg and it[i]["real"] and not it[i]["vss"]]
            for f in range(5):
                mx = np.array([sc[i][0].max(0) for i in rr if it[i]["fold"] != f])
                th[(lg, f)] = np.quantile(mx, 1 - Q, axis=0)
        for t in TAUS:
            cov = {(lg, re): [0, 0] for lg in ("vi", "en") for re in (True, False)}
            dur = {k: [0, 0] for k in ("vi", "vi_that", "en", "en_that")}
            for i in ids:
                m = it[i]
                if m["vss"]:
                    continue
                P, B = sc[i]; T = len(P)
                gate = (B >= t).any(1)
                win = np.zeros(T, bool)
                for d0, d1 in runs(gate):
                    win[max(0, d0 - w):min(T, d1 + w)] = True
                for k in ([m["lang"], m["lang"] + "_that"] if m["real"] else [m["lang"]]):
                    dur[k][0] += int(win.sum()); dur[k][1] += T
                det = (P >= th[(m["lang"], m["fold"])]).any(1)
                for d0, d1 in runs(det):
                    pk = d0 + int(np.argmax(P[d0:d1].max(1)))
                    c = cov[(m["lang"], m["real"])]; c[1] += 1; c[0] += bool(win[pk])
            pc = {k: v[0] / max(v[1], 1) for k, v in cov.items()}; pd = {k: v[0] / max(v[1], 1) for k, v in dur.items()}
            ok_any[t] &= pc[("vi", False)] >= 0.995 and pc[("en", False)] >= 0.995 and pd["vi"] <= 0.70
            L.append(f"| {s} | {t:g} | {pc[('vi', False)]:.4f} ({cov[('vi', False)][1]}) / {pc[('en', False)]:.4f} ({cov[('en', False)][1]}) | "
                     f"{pc[('vi', True)]:.3f} ({cov[('vi', True)][1]}) / {pc[('en', True)]:.3f} ({cov[('en', True)][1]}) | "
                     f"{pd['vi']:.3f} / {pd['vi_that']:.3f} / {pd['en']:.3f} / {pd['en_that']:.3f} |")
            print(L[-1], flush=True)
    dat = [t for t in TAUS if ok_any[t]]
    L += ["", f"**Cổng bước 0** (phủ tệp sửa vi và en ≥ 99,5 % mọi seed, thời lượng vi mọi tệp ≤ 0,70): "
          + (f"ĐẠT ở τ = {', '.join(f'{t:g}' for t in dat)}" if dat else "BẠI ở mọi τ"),
          "", "Ghi chú: tệp dài (p4_tepdai_dev_*, amilong) không có trong OOF fuse1 natvi / naten ⇒ chưa đo ở đây; đỉnh đo là đỉnh của bản nộp REF (chưa có bước giải mã A1 / A2X)."]
    md = "\n".join(L); print(md)
    if a.md:
        open(os.path.join(BASE, a.md), "w", encoding="utf-8").write(md + "\n")


if __name__ == "__main__":
    main()
