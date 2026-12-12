# -*- coding: utf-8 -*-
"""P5 · 05/12: bo AM TINH mo rong (p5_sua02b) - nhung kieu sua con lam E6T bao nham 'may' tren natvi sau p5_sua02:
  giong_toan_cuc (02_giong_toan_cuc, global): doi cao do CA TEP +-1..4 nua cung, 5 ho V1/V2/V3/V4/V6 (nhu sinh_sua02)
  nen_toan_cuc   (02_nen_toan_cuc, global):   khu on CA TEP - afftdn / afftdn nhieu trang / noisereduce (khong dung / dung)
  xoa_loi        (03_ghep_giong_that, sub cat_bo, op xoa_loi): cat 0,2-0,8 s o khung nang luong thap, tron cheo 20 ms;
                 doan = diem noi +-0,25 s (nhu natvi)
  ghep_chen      (03_ghep_giong_that, sub chen_that, op ghep_chen, donor cung_ban_ghi): chep 0,3-1,0 s loi tu cho khac CUNG tep
                 chen vao diem nang luong thap, tron cheo 20 ms; doan = phan chen
Tep goc: VIVOS / LibriSpeech that, KHAC cac tep goc cua p5_sua02 (vong tron qua nguoi). Meta.person giu nguyen.
  .venv/bin/python experts/P5/du_lieu/sinh_sua02b.py [--n 500] [--seed 1]"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sinh_sua02 as S  # noqa: E402

OUT = os.path.join(S.V6, "p5_sua02b")
SR, XF = S.SR, int(0.02 * S.SR)
OPS = ("giong_toan_cuc", "nen_toan_cuc", "xoa_loi", "ghep_chen")


def nang_luong(y):
    hop = int(0.01 * SR)
    return np.array([np.sqrt(np.mean(y[i:i + 2 * hop] ** 2) + 1e-12) for i in range(0, max(1, len(y) - 2 * hop), hop)]), hop


def diem_thap(y, t, rng_w=0.08):
    e, hop = nang_luong(y)
    i = int(t * 100); lo, hi = max(0, i - int(rng_w * 100)), min(len(e), i + int(rng_w * 100) + 1)
    return (lo + int(np.argmin(e[lo:hi]))) * hop if hi > lo else int(t * SR)


def noi(a, b):
    """a + b tron cheo XF mau (do dai = len(a) + len(b) - XF)."""
    r = np.linspace(0, 1, XF, dtype=np.float32)
    return np.concatenate([a[:-XF], a[-XF:] * (1 - r) + b[:XF] * r, b[XF:]])


def sua(y, op, j, rng):
    T = len(y) / SR
    if op == "giong_toan_cuc":
        fam = S.GIONG[(j // 4) % len(S.GIONG)]; st = float(rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]))
        z, info = S.doi_giong(y, fam, st)
        return z, {"level2": "02_giong_toan_cuc", "kind": "global", "tool_family": fam, "n_steps": st, **info}, ["02_ai_hau_ky"]
    if op == "nen_toan_cuc":
        tool = S.NEN[(j // 4) % len(S.NEN)]
        z, info = S.khu_on(y, tool, rng)
        return z, {"level2": "02_nen_toan_cuc", "kind": "global", "tool_family": "P5_" + tool, **info}, ["02_ai_hau_ky"]
    if T < 2.0:
        return None
    if op == "xoa_loi":
        L = float(rng.uniform(0.2, min(0.8, T / 4)))
        a = diem_thap(y, float(rng.uniform(0.5, T - 0.5 - L))); b = diem_thap(y, a / SR + L)
        if b - a < int(0.15 * SR):
            return None
        z = noi(y[:a + XF // 2], y[b - XF // 2:])
        jt = (a + XF // 2 - XF / 2) / SR
        return z, {"level2": "03_ghep_giong_that", "sub": "cat_bo", "op": "xoa_loi", "kind": "segment", "start": round(max(0, jt - 0.25), 4),
                   "end": round(jt + 0.25, 4), "joint": round(jt, 4), "deleted_s": round((b - a) / SR, 3), "fade_ms": 20.0}, ["03_ghep_chen"]
    L = float(rng.uniform(0.3, min(1.0, T / 4)))                      # ghep_chen: chep tu cho khac cung tep
    da = diem_thap(y, float(rng.uniform(0.3, T - 0.3 - L))); db = diem_thap(y, da / SR + L)
    p = diem_thap(y, float(rng.uniform(0.5, T - 0.5)))
    if db - da < int(0.25 * SR) or abs(p - da) < int(0.5 * SR):
        return None
    ins = y[da:db]
    z = noi(noi(y[:p], ins), y[p:])
    s0 = (p - XF / 2) / SR; s1 = s0 + (len(ins) - XF / 2) / SR
    return z, {"level2": "03_ghep_giong_that", "sub": "chen_that", "op": "ghep_chen", "kind": "segment", "start": round(s0, 4), "end": round(s1, 4),
               "donor_where": "cung_ban_ghi", "donor_s": [round(da / SR, 3), round(db / SR, 3)], "fade_ms": 20.0}, ["03_ghep_chen"]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    V4 = os.path.join(S.BASE, "data_labels", "realistic_v4")
    used = {m["meta"]["goc_tu"] for m in json.load(open(os.path.join(S.OUT, "manifest.json"), encoding="utf-8"))}
    out_man, n_ok = [], collections.Counter()
    for s, pre in (("p5_vivos_that", "p5s3v"), ("p5_libri_that", "p5s3l")):
        M = [e for e in json.load(open(os.path.join(S.V6, s, "manifest.json"), encoding="utf-8"))
             if e["cfg"] == "goc" and not e["meta"].get("edits") and e["id"] not in used]
        by = collections.defaultdict(list)
        for e in M:
            by[e["meta"]["person"]].append(e)
        for v in by.values():
            rng.shuffle(v)
        pick, k = [], 0
        while len(pick) < a.n and any(len(v) > k for v in by.values()):
            for p in sorted(by):
                if len(by[p]) > k and len(pick) < a.n:
                    pick.append(by[p][k])
            k += 1
        for j, e in enumerate(pick):
            op = OPS[j % 4]
            y, sr = sf.read(os.path.normpath(os.path.join(V4, e["wav"])), dtype="float32")
            y = y.mean(1) if y.ndim > 1 else y
            try:
                r = sua(y, op, j, rng)
            except Exception as ex:  # noqa: BLE001
                n_ok["loi_" + op] += 1; print("LOI", e["id"], op, repr(ex)[:120], flush=True); continue
            if r is None:
                n_ok["bo_" + op] += 1; continue
            z, ed, l1 = r
            pk = float(np.abs(z).max())
            if pk > 0.999:
                z = z * (0.999 / pk)
            i = f"{pre}_{e['meta']['host_file']}_{op}"
            os.makedirs(os.path.join(OUT, op), exist_ok=True)
            sf.write(os.path.join(OUT, op, i + ".wav"), z.astype(np.float32), SR, subtype="PCM_16")
            m = {k2: v for k2, v in e["meta"].items() if k2 not in ("level1", "level2", "edits")}
            m.update(level1=l1, level2=[ed["level2"]], edits=[ed], goc_tu=e["id"], sinh="experts/P5/du_lieu/sinh_sua02b.py (05/12)")
            if op in ("xoa_loi", "ghep_chen"):                       # khong co moc tu (VIVOS / Libri) -> khong biet van ban sau sua
                m["expected_text"] = ""; m["expected_text_khong_ro"] = True
            out_man.append({"id": i, "kind": op, "cfg": "goc", "src": i, "wav": f"../v6/p5_sua02b/{op}/{i}.wav", "meta": m})
            n_ok[(m["lang"], op)] += 1
            if len(out_man) % 100 == 0:
                print(len(out_man), dict(n_ok), flush=True)
    json.dump(out_man, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("XONG", len(out_man), dict(n_ok))


if __name__ == "__main__":
    main()
