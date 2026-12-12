# -*- coding: utf-8 -*-
"""P5 · Tinh chinh MEP doan giong may (02/12) — Req 10 (hai mep lech <= 500 ms) / Req 11 (IoU vung khoanh) rieng phan giong may.
Van de: lam muot trung binh truot 25 khung (0,5 s) giu bao nham thap nhung lam nhoe mep (doan may thuong 0,7-1,5 s).
Bien the (khong hoc lai):
  mav25          : hien tai.
  medK / mav5medK: loc trung vi K khung (giu mep doc, bo gai nhon) [sau trung binh 5 khung].
  tre_kA         : TRE (hysteresis) — loi = mav25 >= nguong (phat hien nhu cu, bao nham giu nguyen); mep = vung lien thong
                   cua mav_k >= A x nguong chua loi.
Nguong theo (ngon ngu, fold) = phan vi (1 - FA) diem lon nhat tep THAT tu nhien natvi / naten o fold KHAC (nhu so_sanh.py).
Vung = khung lien tiep vuot nguong, bo vung < 0,4 s. Do tren doan may MOT DOAN: bat (vung giao doan), Req 10, IoU (tren doan bat).
CHON tren bo cua P5 (ttsmulti, p5tts2/3, p5_xu_ly); natvi chi bao cao.
  .venv/bin/python experts/P5/phan_tich/mep.py <oof.pkl> [--items experts/P5/e6_l4/items_e6_sach.json] [--fa 0.0025]"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402

TTS = "03_chen_giong_may"
SETS = ("natvi", "naten", "ttsmulti_vi", "ttsmulti_en", "p5_xu_ly", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en",
        "p5_vivos_that", "p5_libri_that")
TOL, MIN_S = 0.5, 0.4


def mav(p: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return p.astype(np.float64)
    c = np.cumsum(np.pad(p.astype(np.float64), (k // 2, k - 1 - k // 2), mode="edge"))
    return (c[k - 1:] - np.concatenate([[0], c[:-k]]))[: len(p)] / k


def vung(mask: np.ndarray, min_khung: int = int(MIN_S / 0.02)) -> list[tuple[int, int]]:
    """Cac doan [a, b) khung lien tiep True, dai >= min_khung (ham thuan)."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_khung]


def tre(loi: np.ndarray, mep: np.ndarray) -> np.ndarray:
    """Hysteresis: giu cac vung lien thong cua `mep` co chua it nhat mot khung `loi` (ham thuan; loi la tap con cua mep thi tot nhat)."""
    m = mep | loi
    out = np.zeros_like(m)
    for a, b in vung(m, 1):
        if loi[a:b].any():
            out[a:b] = True
    return out


def iou(a: tuple, b: tuple) -> float:
    i = max(0.0, min(a[1], b[1]) - max(a[0], b[0])); u = max(a[1], b[1]) - min(a[0], b[0])
    return i / u if u > 0 else 0.0


def bien_the() -> dict:
    """ten -> (ham diem dung de dat nguong / phat hien, ham mat na cuoi tu (p, nguong))."""
    B = {}
    for k in (11, 15, 19, 25):
        B[f"mav{k}"] = (lambda p, k=k: mav(p, k), None)
    for k in ([] if os.environ.get("MEP_CHI_MAV") else (15, 25, 35)):
        B[f"med{k}"] = (lambda p, k=k: median_filter(p.astype(np.float64), size=k, mode="nearest"), None)
        B[f"mav5med{k}"] = (lambda p, k=k: median_filter(mav(p, 5), size=k, mode="nearest"), None)
    for k in ([] if os.environ.get("MEP_CHI_MAV") else (1, 5, 9)):
        for A in (0.5, 0.7, 0.85, 1.0):
            B[f"tre_k{k}_A{A}"] = (lambda p: mav(p, 25), (k, A))
    return B


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("oof"); ap.add_argument("--items", default=os.path.join(BASE, "experts/P5/e6_l4/items_e6_sach.json"))
    ap.add_argument("--fa", type=float, default=0.0025)
    a = ap.parse_args()
    O = pickle.load(open(a.oof, "rb")); it = json.load(open(a.items))
    meta = {}
    for s in SETS:
        mp = os.path.join(BASE, "data_labels", "v6", s, "manifest.json")
        if os.path.exists(mp):
            for e in json.load(open(mp, encoding="utf-8")):
                if e["id"] in it and e["id"] in O:
                    meta[e["id"]] = e["meta"]
    print(f"FA = {a.fa} · {os.path.basename(a.oof)} · bo P5 = ttsmulti / p5tts2-3 / p5_xu_ly (CHON) · natvi chi bao cao\n")
    print("| bien the | P5 bat | P5 Req10 | P5 IoU (doan bat) | P5 IoU (ca sot) | natvi bat | natvi Req10 | natvi IoU | bao nham that P5 (VIVOS/Libri) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for ten, (f, tr) in bien_the().items():
        S = {i: f(O[i][:, 0].astype(np.float32)) for i in meta}
        real = collections.defaultdict(list)
        for i, m in meta.items():
            v = it[i]
            if v["set"] in ("v6natvi", "v6naten") and not m.get("level2"):
                real[(v["lang"], v["fold"])].append(S[i].max())
        thr = {(lg, g): float(np.quantile(sum((x for (l2, h), x in real.items() if l2 == lg and h != g), []), 1 - a.fa))
               for lg in ("vi", "en") for g in range(5)}
        R = collections.defaultdict(list)
        for i, m in meta.items():
            v = it[i]; t = thr[(v["lang"], v["fold"])]; s = S[i]
            mask = s >= t
            if tr is not None:
                mask = tre(mask, mav(O[i][:, 0].astype(np.float32), tr[0]) >= tr[1] * t)
            rg = [(x * 0.02, y * 0.02) for x, y in vung(mask)]
            nat = v["set"] in ("v6natvi", "v6naten")
            eds = [e for e in m.get("edits", []) if e.get("level2") == TTS and e.get("kind") != "global" and e.get("start") is not None
                   and e.get("op") != "may_ca_file"]
            if eds:
                if any(e.get("level2") == TTS and (e.get("kind") == "global" or e.get("op") == "may_ca_file") for e in m.get("edits", [])):
                    continue
                g = "natvi" if v["set"] == "v6natvi" else ("P5" if not nat else None)
                if g is None:
                    continue
                for e in eds:
                    ov = [iou(r, (e["start"], e["end"])) for r in rg]
                    ov = [x for x in ov if x > 0]
                    R[g + "_bat"].append(bool(ov))
                    R[g + "_r10"].append(any(abs(r[0] - e["start"]) <= TOL and abs(r[1] - e["end"]) <= TOL for r in rg))
                    if ov:
                        R[g + "_iou"].append(max(ov))
                    R[g + "_iouall"].append(max(ov) if ov else 0.0)
            elif not m.get("level2") and v["set"] in ("p5_vivos_that", "p5_libri_that"):
                R["fa"].append(bool(rg))
        mu = lambda k: f"{np.mean(R[k]):.3f}" if R[k] else "-"  # noqa: E731
        print(f"| {ten} | {mu('P5_bat')} | {mu('P5_r10')} | {mu('P5_iou')} | {mu('P5_iouall')} | {mu('natvi_bat')} | {mu('natvi_r10')} | "
              f"{mu('natvi_iou')} | {mu('fa')} |", flush=True)
    print(f"\nn doan: P5 {len(R['P5_bat'])} · natvi {len(R['natvi_bat'])}")


if __name__ == "__main__":
    main()
