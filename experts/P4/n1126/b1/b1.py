# -*- coding: utf-8 -*-
"""B1 (lanes/P4/moi_1116/BAO_B1.md, 26/11): them mau DUONG «xoa trong loi, fade 20-50 ms» + sinh doi cho cot xoa W6B2.
Giai phau 18/11: nhom fade >= 20 ms = 40 % moi, 49 % truot, R vi 0,13-0,22 (fade 0: 0,49); bang hoc chi co ~ 340 moi vi nhom nay.
  sinh  : tu host natural_v6 (co moc thoi gian tung tu; bo VSS + host cua tap chi cham), <= 2 lan xoa / host:
          cat tai ranh gioi tu NAM TRONG LOI (khe giua hai tu < 0,1 s) ca hai dau, xoa 1-6 tu (0,15-2,5 s), fade U(20, 50) ms,
          kieu noi: 1/2 crossfade (chong-cong tuyen tinh), 1/2 «dip» (fade-out + fade-in roi noi); luu NGUYEN tep sua (bo hoc tu kep doan 6 s vao trong tep, nhu natvi); moc cach hai dau tep >= 0,5 s
          -> cache/n1126_b1/wav/*.wav + sinh.json. Sinh doi = CHINH host do, tam = diem dau doan bi xoa (nhan 0).
          fold = fold cua nguoi noi trong natvi / naten (khong co thi bam nguoi) => OOF khong ro.
  bang  : tam_b1.pkl = tam_b2.pkl + nhom "e" o CUOI: duong (y 1, tam = moc) + sinh doi (y 0)
  python experts/P4/n1126/b1/b1.py sinh | bang | selftest"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import random
import sys

import numpy as np
import soundfile as sf

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1118", "b2")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te"))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1126_b1"); WD = os.path.join(CD, "wav")
TAM_B2 = os.path.join(KHO, "experts", "P4", "cache", "n1120_b2", "tam_b2.pkl")
HOST = {"vi": os.path.join(KHO, "data", "natural_v6", "hosts"), "en": os.path.join(KHO, "data", "natural_v6", "hosts_en")}
SR, W, KHE = 16000, 4.0, 0.1


def ranh(words: list) -> list[tuple[float, int]]:
    """[(moc giay, chi so tu ben phai)] tai khe giua hai tu lien ke NAM TRONG LOI (khe < KHE)."""
    out = []
    for k in range(len(words) - 1):
        e, s = float(words[k][2]), float(words[k + 1][1])
        if 0 <= s - e < KHE:
            out.append(((e + s) / 2, k + 1))
    return out


def noi(a: np.ndarray, b: np.ndarray, ms: float, kieu: str) -> np.ndarray:
    n = max(1, int(SR * ms / 1000)); n = min(n, len(a), len(b))
    r = np.linspace(0, 1, n, dtype=np.float32)
    if kieu == "xf":
        return np.concatenate([a[:-n], a[-n:] * r[::-1] + b[:n] * r, b[n:]])
    a = a.copy(); b = b.copy(); a[-n:] *= r[::-1]; b[:n] *= r
    return np.concatenate([a, b])


def sinh(a) -> None:
    import b2
    from experts.P4 import common as C
    os.makedirs(WD, exist_ok=True)
    items = C.items_nat(); pf = {}
    for v in items.values():
        pf[str(v["meta"].get("person"))] = int(v["fold"])
    cam = b2.host_cam(); out = []; bo = {"vss": 0, "cam": 0, "ngan": 0, "khong_wav": 0}
    for lg, d in HOST.items():
        for line in open(os.path.join(d, "hosts.jsonl"), encoding="utf-8"):
            h = json.loads(line)
            if h["source"] == "vss":
                bo["vss"] += 1; continue
            if h["file"] in cam:
                bo["cam"] += 1; continue
            wav = os.path.join(d, h["source"], h["file"] + ".wav")
            if not os.path.exists(wav):
                bo["khong_wav"] += 1; continue
            x, sr = sf.read(wav, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x; assert sr == SR, (wav, sr)
            dur = len(x) / SR; R = ranh(h.get("words") or []); rng = random.Random(int(hashlib.md5(h["file"].encode()).hexdigest()[:8], 16))
            cap = [(p, q) for p in R for q in R if 0.15 <= q[0] - p[0] <= 2.5 and 1 <= q[1] - p[1] <= 6 and p[0] >= 0.5 and dur - q[0] >= 0.5]
            if not cap:
                bo["ngan"] += 1; continue
            rng.shuffle(cap); dung = []
            for p, q in cap:
                if len(dung) == 2:
                    break
                if any(not (q[0] <= u[0] - 0.5 or p[0] >= u[1] + 0.5) for u in dung):
                    continue
                dung.append((p[0], q[0]))
            person = str(h["person"]); fold = pf.get(person, b2.fold_nguoi(person))
            for v, (t0, t1) in enumerate(dung):
                ms, kieu = rng.uniform(20, 50), rng.choice(["xf", "dip"])
                ia, ib = int(round(t0 * SR)), int(round(t1 * SR))
                y = noi(x[:ia], x[ib:], ms, kieu); j = ia - (int(SR * ms / 1000) if kieu == "xf" else 0) / 2
                i = f"b1_{h['file']}_{v}"; p = os.path.join(WD, i + ".wav")
                sf.write(p + ".tmp.wav", y, SR, subtype="PCM_16"); os.replace(p + ".tmp.wav", p)
                out.append({"id": i, "wav": p, "tc": round(j / SR, 4), "host": h["file"], "host_wav": wav, "tc_host": t0, "fold": fold, "vi": lg == "vi",
                            "fade": round(ms, 1), "kieu": kieu, "xoa_s": round(t1 - t0, 3), "person": person})
    json.dump(out, open(os.path.join(CD, "sinh.json"), "w"), ensure_ascii=False)
    vi = sum(r["vi"] for r in out)
    print(f"sinh: {len(out)} moi xoa (vi {vi}, en {len(out) - vi}); bo host {bo}; fold {np.bincount([r['fold'] for r in out], minlength=5).tolist()}; "
          f"kieu xf {sum(r['kieu'] == 'xf' for r in out)}; xoa TB {np.mean([r['xoa_s'] for r in out]):.2f} s")


def bang(a) -> None:
    T = pickle.load(open(TAM_B2, "rb")); n0 = len(T["id"]); S = json.load(open(os.path.join(CD, "sinh.json")))
    rows = []
    for r in S:
        rows.append((r["id"], r["tc"], r["fold"], r["vi"], 1, False, "b1_duong", r["wav"], r["fade"]))
        rows.append(("b1h_" + r["host"], r["tc_host"], r["fold"], r["vi"], 0, True, "b1_sinh_doi", r["host_wav"], np.nan))
    m = len(rows)
    new = {"id": np.array([r[0] for r in rows]), "tc": np.array([r[1] for r in rows], float), "nhom": np.array(["e"] * m), "y": np.array([r[4] for r in rows], T["y"].dtype),
           "x1": np.full(m, np.nan), "fold": np.array([r[2] for r in rows], T["fold"].dtype), "vi": np.array([r[3] for r in rows]), "real": np.array([r[5] for r in rows]),
           "vss": np.zeros(m, bool), "kind": np.array([r[6] for r in rows]), "fade": np.array([r[8] for r in rows], float), "h6": np.full(m, np.nan), "h6m": np.full(m, np.nan)}
    T2 = {k: (np.concatenate([T[k], new[k]]) if k != "wav" else {**T["wav"], **{r[0]: r[7] for r in rows}}) for k in T}
    assert (T2["id"][:n0] == T["id"]).all() and set(T2) == set(T)
    p = os.path.join(CD, "tam_b1.pkl"); pickle.dump(T2, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"tam_b1: {n0} + e {m} (duong {sum(r[4] for r in rows)}, sinh doi {m - sum(r[4] for r in rows)}) = {len(T2['id'])}; wav {len(T2['wav'])}")


def selftest() -> None:
    w = [["a", 0.0, 1.0], ["b", 1.05, 2.0], ["c", 2.5, 3.0], ["d", 3.02, 4.0]]
    assert [round(x[0], 3) for x in ranh(w)] == [1.025, 3.01]
    a, b = np.ones(1000, np.float32), np.ones(1000, np.float32)
    assert len(noi(a, b, 20, "xf")) == 2000 - 320 and len(noi(a, b, 20, "dip")) == 2000
    print("selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["sinh", "bang", "selftest"]); a = ap.parse_args()
    {"sinh": sinh, "bang": bang, "selftest": lambda a: selftest()}[a.cmd](a)
