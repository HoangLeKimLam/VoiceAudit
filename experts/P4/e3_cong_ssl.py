# -*- coding: utf-8 -*-
"""P4 - E3 buoc 1 (CONG cho FT-3r) cua lanes/P4/NGHIEN_CUU_0711.md §5: probe h08 (Gustking XLS-R dong bang, L9 / L12; dac trung
[5 khung phai - 5 khung trai ; 3 khung tam - nen +-10]; scale -> PCA 32 -> logistic C 0,05; GroupKFold 5 theo nguoi noi) VOI DOI CHUNG
khop CA nang luong (+-1,5 dB) LAN do dai ngung (cung bin log-do dai; 0 = khong o cho lang).
Duong (3 bo; lech giao thuc: bo «own» cua h01 khong con tren dia -> thay bang moi ghep cat giua lang):
  xk        : moc xoa p4_xoakhop_mophong (noi khop dang song)
  cl_xoa    : moc xoa p4_catlang_A (S1-S4, cat giua lang)
  cl_ghep   : hai moi cua ghep thay / chen p4_catlang_A (S1-S4)
Am: vi tri tren tep THAT nguyen_ban natvi / naten khong VSS (tam cho ngung tu nhien, hoac khung giua loi khi duong khong o cho lang).
QUA khi AUC >= 0,85 o >= 2/3 bo, can duoi CI 95 % >= 0,78, n duong >= 100 / bo. Khong qua -> dong truc «SSL cho noi khop» (ke ca FT-3r).
  HF_HOME=... CUDA_VISIBLE_DEVICES=1 python -m experts.P4.e3_cong_ssl chay      -> experts/P4/dem/E3_CONG.md
  python -m experts.P4.e3_cong_ssl selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys

import numpy as np
import soundfile as sf

from experts.P4 import common as C
from experts.P4.e2_sua_thuoc import db10, nguong_lang

SR, W = 16000, 1.6
NS = int(W * SR)
V6, V4 = os.path.join(C.BASE, "data_labels", "v6"), os.path.join(C.BASE, "data_labels", "realistic_v4")
BINS = [0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 0.9, 1.4]
CACHE = os.path.join(C.P4, "cache", "e3")


def vitri(e: np.ndarray, thr: float, t: float) -> tuple[float, float]:
    """(do dai chuoi khung lang chua t, muc dB tai t) — 0 neu t khong o cho lang."""
    k = int(np.clip(t * 100, 0, len(e) - 1))
    if e[k] >= thr:
        return 0.0, float(e[k])
    a = b = k
    while a > 0 and e[a - 1] < thr:
        a -= 1
    while b + 1 < len(e) and e[b + 1] < thr:
        b += 1
    return (b - a + 1) / 100, float(e[k])


def bin_(d: float) -> int:
    return 0 if d < BINS[0] else 1 + int(np.searchsorted(BINS, d, side="right")) - 1


def contrast(H: np.ndarray, k: int) -> np.ndarray:
    T = len(H); k = int(np.clip(k, 10, T - 11))
    L, Rr = H[k - 5:k].mean(0), H[k + 1:k + 6].mean(0)
    return np.r_[Rr - L, H[k - 1:k + 2].mean(0) - H[k - 10:k + 11].mean(0)]


def wav(r: dict) -> str:
    return os.path.normpath(os.path.join(V4, r["wav"]))


def duong() -> list:
    out = []
    for ten, bo, kinds, bt in (("xk", "p4_xoakhop_mophong", ("xoa_loi",), None), ("cl_xoa", "p4_catlang_A", ("xoa_loi",), None),
                               ("cl_ghep", "p4_catlang_A", ("ghep_thay", "ghep_chen"), None)):
        for r in json.load(open(os.path.join(V6, bo, "manifest.json"), encoding="utf-8")):
            if r["kind"] not in kinds or r["meta"].get("lockbox"):
                continue
            for e in r["meta"]["edits"]:
                ts = [e["joint"]] if "joint" in e else [e["start"], e["end"]]
                out += [(ten, wav(r), float(t), r["meta"]["person"], str(r["meta"].get("source"))) for t in ts]
    return out


def am_pool(n_tep: int = 700) -> list:
    items = C.items_nat()
    ids = sorted(i for i, v in items.items() if v["set"] in C.NAT and v.get("cfg") == "goc" and v["kind"] == "nguyen_ban" and v.get("wav")
                 and str(v["meta"].get("source")) != "vss")
    random.Random(3).shuffle(ids)
    pool = []
    for i in ids[:n_tep]:
        x = sf.read(items[i]["wav"], dtype="float32")[0]
        e = db10(x); thr = nguong_lang(e)
        dur = len(x) / SR
        k = 0
        while k < len(e):                                                # moi chuoi lang -> mot am o tam
            if e[k] < thr:
                a = k
                while k + 1 < len(e) and e[k + 1] < thr:
                    k += 1
                t = (a + k + 1) / 200
                if 1.0 < t < dur - 1.0:
                    pool.append((items[i]["wav"], t, *vitri(e, thr, t), items[i]["meta"]["person"], str(items[i]["meta"].get("source"))))
            k += 1
        for t in np.random.default_rng(len(pool)).uniform(1.0, dur - 1.0, 20):   # khung giua loi
            d, lv = vitri(e, thr, t)
            if d == 0:
                pool.append((items[i]["wav"], float(t), d, lv, items[i]["meta"]["person"], str(items[i]["meta"].get("source"))))
    return pool


def ghep_cap(pos: list, pool: list, rng: random.Random) -> list:
    """[(chi so duong, chi so am)]: moi duong mot am cung bin do dai ngung va |dB| <= 1,5 (khong lap lai am); duong khong co am khop bi bo."""
    by = {}
    for j, p in enumerate(pool):
        by.setdefault((bin_(p[2]), p[5] if len(p) > 5 else None), []).append(j)
    dung, out = set(), []
    for n, (w, t, ten, d, lv, *nguon) in enumerate(pos):                # khop them NGUON (meta.source) khi co
        c = [j for j in by.get((bin_(d), nguon[0] if nguon else None), []) if j not in dung and abs(pool[j][3] - lv) <= 1.5]
        if not c:
            continue
        j = rng.choice(c); dung.add(j)
        out.append((n, j))
    return out


def dac_trung(wins: list, model) -> dict:
    import torch
    F = {"L9": [], "L12": []}
    dev = next(model.parameters()).device
    for b in range(0, len(wins), 8):
        crops, ks = [], []
        for w, t in wins[b:b + 8]:
            x = sf.read(w, dtype="float32")[0]
            s0 = int(np.clip(round((t - W / 2) * SR / 320) * 320, 0, max(len(x) - NS, 0)))
            seg = np.pad(x[s0:s0 + NS], (0, max(0, NS - len(x[s0:s0 + NS]))))
            crops.append((seg - seg.mean()) / (seg.std() + 1e-7)); ks.append(int(round((t - s0 / SR - 0.0125) / 0.02)))
        with torch.inference_mode():
            o = model(torch.tensor(np.stack(crops)).to(dev), output_hidden_states=True)
        for j, k in enumerate(ks):
            for l in (9, 12):
                F[f"L{l}"].append(contrast(o.hidden_states[l][j].float().cpu().numpy(), k))
    return {k: np.array(v) for k, v in F.items()}


def cv_auc(X: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[float, float, float]:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        clf = make_pipeline(StandardScaler(), PCA(min(32, X.shape[1], len(tr) - 1), random_state=0), LogisticRegression(C=0.05, max_iter=2000))
        s[te] = clf.fit(X[tr], y[tr]).decision_function(X[te])
    a = roc_auc_score(y, s)
    rng = np.random.default_rng(0); bs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s[i]))
    return a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def chay() -> None:
    import torch
    from transformers import Wav2Vec2Model
    os.makedirs(CACHE, exist_ok=True)
    rng = random.Random(0)
    P = duong()
    pos = []
    for ten, w, t, per, src in P:
        x = sf.read(w, dtype="float32")[0]; e = db10(x); thr = nguong_lang(e)
        pos.append((w, t, ten, *vitri(e, thr, t), per, src))
    pool = am_pool()
    print(f"duong {len(pos)}, kho am {len(pool)}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Wav2Vec2Model.from_pretrained("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", cache_dir=os.environ.get("HF_HOME", "") + "/hub").eval().to(dev)
    m.encoder.layers = m.encoder.layers[:12]
    L = ["# E3 bước 1 — cổng cho FT-3r: probe XLS-R đóng băng (L9 / L12) với đối chứng khớp năng lượng + độ dài ngừng", "",
         "scale → PCA 32 → logistic C 0,05; GroupKFold 5 theo người nói; AUC kèm CI 95 % bootstrap 1 000 lần. Âm: tệp thật nguyen_ban natvi / naten không VSS, "
         "cùng NGUỒN (meta.source), cùng bin log-độ dài ngừng (0 = không ở chỗ lặng) và |Δ dB| ≤ 1,5. Cột «mức + độ dài» = logistic chỉ trên (độ dài ngừng, dB) — phải ≈ 0,5 nếu khớp đúng.", "",
         "| bộ dương | n dương | n âm khớp | mức + độ dài | L9 AUC [CI] | L12 AUC [CI] | đạt (≥ 0,85, cận dưới ≥ 0,78, n ≥ 100) |", "|---|---|---|---|---|---|---|"]
    dat = 0
    for ten in ("xk", "cl_xoa", "cl_ghep"):
        ps = [p for p in pos if p[2] == ten]
        cap = ghep_cap([(p[0], p[1], p[2], p[3], p[4], p[6]) for p in ps], pool, rng)
        negs = [pool[j] for _, j in cap]
        ps = [ps[n] for n, _ in cap]
        wins = [(p[0], p[1]) for p in ps] + [(n[0], n[1]) for n in negs]
        y = np.r_[np.ones(len(ps)), np.zeros(len(negs))]
        g = np.array([p[5] for p in ps] + [n[4] for n in negs])
        F = dac_trung(wins, m)
        base = np.array([[np.log(p[3] + 0.01), p[4]] for p in ps] + [[np.log(n[2] + 0.01), n[3]] for n in negs])
        ab = cv_auc(base, y, g)
        r9, r12 = cv_auc(F["L9"], y, g), cv_auc(F["L12"], y, g)
        best = max(r9, r12)
        ok = best[0] >= 0.85 and best[1] >= 0.78 and len(ps) >= 100
        dat += ok
        L.append(f"| {ten} | {len(ps)} | {len(negs)} | {ab[0]:.2f} | {r9[0]:.3f} [{r9[1]:.2f}, {r9[2]:.2f}] | {r12[0]:.3f} [{r12[1]:.2f}, {r12[2]:.2f}] | {'ĐẠT' if ok else 'không'} |")
        print(L[-1], flush=True)
    qua = dat >= 2
    L += ["", f"**Kết luận cổng:** {dat}/3 bộ đạt → **{'QUA — đề xuất P0 chạy FT-3r (bước 3); bước 2 (loss đuôi trên L12 đóng băng) CHƯA chạy, cần phiên sau' if qua else 'KHÔNG QUA → đóng trục «SSL cho nối khớp», kể cả FT-3r; báo P0'}**.",
          "", "Lệch giao thức: bộ «own» của h01 không còn trên đĩa → thay bằng mối ghép cắt giữa lặng (`cl_ghep`). Probe h08 gốc (không khớp độ dài ngừng) cho 0,90–0,96 trên xk."]
    p = os.path.join(C.DEM, "E3_CONG.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("->", p)


def selftest() -> None:
    e = np.array([-10] * 50 + [-60] * 12 + [-10] * 50, float)
    d, lv = vitri(e, -40, 0.55)
    assert abs(d - 0.12) < 1e-9 and lv == -60
    assert vitri(e, -40, 0.1)[0] == 0 and bin_(0.0) == 0 and bin_(0.1) == 1 and bin_(2.0) == 8
    pool = [("w", 1.0, 0.1, -50.0, "p1"), ("w", 2.0, 0.1, -55.0, "p2"), ("w", 3.0, 0.0, -10.0, "p3")]
    js = ghep_cap([("w", 1.0, "x", 0.11, -50.5), ("w", 1.0, "x", 0.0, -9.0), ("w", 1.0, "x", 0.11, -40.0)], pool, random.Random(0))
    assert js == [(0, 0), (1, 2)], js                                              # duong thu 3 khong co am khop -> bo
    print("e3_cong_ssl selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["chay", "selftest"])
    a = ap.parse_args()
    chay() if a.buoc == "chay" else selftest()
