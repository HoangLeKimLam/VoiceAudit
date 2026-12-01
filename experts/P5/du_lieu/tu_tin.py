# -*- coding: utf-8 -*-
"""P5 · danh dau TUNG TU tin duoc trong kho host (vd hosts_gp): tu cua loi chinh (gipformer) duoc CA cac may doi chieu
(ChunkFormer, PhoWhisper-large) ra giong het (dong hang Levenshtein theo tu) VA do dai tu sau dong hang cuong buc hop ly.
Plan (v6.tts_multi.plan) chi lay doan sua / cau mang / ref o vung toan tu tin.
  python experts/P5/du_lieu/tu_tin.py --pred <kaggle/out_asr> [--hosts hosts_gp] [--refs k-asr2/chunkformer,k-asr3/phowhisper_large]
Ghi de <hosts>/hosts.jsonl, them 'word_ok': [0/1 moi tu], 'ok_frac', 'pause': [0/1: KHOANG LANG THAT truoc tu i]
(khe dong hang >= PAUSE_S VA co cua so 50 ms thap hon tieng noi >= PAUSE_DB — dong hang CTC 'nhon' tao khe gia giua
tu ghep, vd 'ro | rang'). Chay lai duoc (tinh lai tu dau).
  python experts/P5/du_lieu/tu_tin.py --vivos   -> chi them 'pause' vao data/vivos_labeled/words_<split>.jsonl
  (loi chuan VIVOS: plan coi moi tu la tin). Ca hai che do ghi them 'pos' (tu loai pyvi tung am tiet, '_' = trong tu
ghep) de plan chi THAY CUNG LOAI (v6.tts_multi.plan.SWAP)."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(BASE, "experts", "P5", "phan_tich"))
from so_asr import canon, norm  # noqa: E402

NAT = os.path.join(BASE, "data", "natural_v6")
W_DUR = (0.02, 1.2)        # do dai tu (s) hop ly sau dong hang (CTC nhon: tu ngan ~1 khung 20 ms); ngoai = truot / sai
PAUSE_S, PAUSE_DB = 0.15, -15.0


def pauses(y, sr: int, ws: list) -> list[int]:
    """pause[i] = 1 neu giua tu i-1 va i la khoang lang that (pause[0] = 1: dau tep)."""
    sp = float(np.sqrt(np.mean(np.concatenate([y[int(s * sr):int(e * sr)] for _, s, e in ws] or [y]) ** 2))) + 1e-9
    out, hop = [1], int(0.05 * sr)
    for i in range(1, len(ws)):
        a, b = ws[i - 1][2], ws[i][1]
        if b - a < PAUSE_S:
            out.append(0)
            continue
        seg = y[int(a * sr):int(b * sr)]
        r = [float(np.sqrt(np.mean(seg[t:t + hop] ** 2))) for t in range(0, max(1, len(seg) - hop + 1), hop // 2)]
        out.append(int(20 * np.log10(min(r) / sp + 1e-9) <= PAUSE_DB))
    return out


def pos_tags(words: list) -> list[str] | None:
    """Tu loai pyvi cho TUNG AM TIET; am tiet thuoc tu ghep (pyvi noi '_') -> them '_' (vd 'V_'), am tiet thu 2 tro di
    them '~' (vd 'V_~': khong co ranh gioi truoc no). Lech so am tiet -> None."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from pyvi import ViPosTagger, ViTokenizer
    toks, tags = ViPosTagger.postagging(ViTokenizer.tokenize(" ".join(w[0] for w in words)))
    out = []
    for t, g in zip(toks, tags):
        k = len(t.split("_"))
        out += [g + ("_" if k > 1 else "")] + [g + "_~"] * (k - 1)
    return out if len(out) == len(words) else None


def matched(hyp: list[str], ref: list[str]) -> list[bool]:
    """Tu nao cua hyp khop dung mot tu cua ref tren duong Levenshtein toi uu (uu tien khop khi hoa)."""
    n, m = len(hyp), len(ref)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]))
    ok, i, j = [False] * n, n, m
    while i > 0 and j > 0:
        if hyp[i - 1] == ref[j - 1] and D[i][j] == D[i - 1][j - 1]:
            ok[i - 1] = True
            i, j = i - 1, j - 1
        elif D[i][j] == D[i - 1][j - 1] + 1:
            i, j = i - 1, j - 1
        elif D[i][j] == D[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return ok


def vivos() -> None:
    d = os.path.join(BASE, "data", "vivos_labeled")
    for split in ("train", "test"):
        p = os.path.join(d, f"words_{split}.jsonl")
        R = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        n = 0
        for r in R:
            if r.get("words"):
                y, sr = sf.read(os.path.join(d, r["file"]), dtype="float32")
                r["pause"] = pauses(y.mean(1) if y.ndim > 1 else y, sr, r["words"])
                r["pos"] = pos_tags(r["words"])
                n += sum(r["pause"][1:])
        with open(p, "w", encoding="utf-8") as fo:
            for r in R:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"vivos {split}: {len(R)} cau, {n} khoang lang that", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vivos", action="store_true")
    ap.add_argument("--pred")
    ap.add_argument("--hosts", default="hosts_gp")
    ap.add_argument("--refs", default="k-asr2/chunkformer,k-asr3/phowhisper_large")
    a = ap.parse_args()
    if a.vivos:
        return vivos()
    refs = []
    for r in a.refs.split(","):
        k, n = r.split("/")
        refs.append({x["id"]: x["hyp"] for x in map(json.loads, open(f"{a.pred}/{k}/pred_{n}.jsonl", encoding="utf-8"))
                     if x["set"] == "vox"})
    p = os.path.join(NAT, a.hosts, "hosts.jsonl")
    H = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    tot = good = 0
    for h in H:
        # moi tu cua words -> token chuan hoa (so -> chu co the thanh nhieu token: tu tin khi MOI token khop)
        toks, owner = [], []
        for i, w in enumerate(h["words"]):
            for t in norm(w[0]) or [canon(w[0])]:
                toks.append(t)
                owner.append(i)
        ok = [True] * len(h["words"])
        for R in refs:
            m = matched(toks, norm(R.get(h["file"], "")))
            for t, o in zip(m, owner):
                ok[o] = ok[o] and t
        for i, w in enumerate(h["words"]):
            if not (W_DUR[0] <= w[2] - w[1] <= W_DUR[1]):
                ok[i] = False
        h["word_ok"] = [int(x) for x in ok]
        y, sr = sf.read(os.path.join(NAT, a.hosts, h["source"], h["file"] + ".wav"), dtype="float32")
        h["pause"] = pauses(y.mean(1) if y.ndim > 1 else y, sr, h["words"])
        h["pos"] = pos_tags(h["words"])
        h["ok_frac"] = round(sum(ok) / max(1, len(ok)), 4)
        tot += len(ok)
        good += sum(ok)
    with open(p, "w", encoding="utf-8") as fo:
        for h in H:
            fo.write(json.dumps(h, ensure_ascii=False) + "\n")
    fr = sorted(h["ok_frac"] for h in H)
    print(f"{len(H)} tep · tu tin {good}/{tot} = {100 * good / max(1, tot):.1f} % · ok_frac p10/50/90 = "
          f"{fr[len(fr) // 10]:.2f}/{fr[len(fr) // 2]:.2f}/{fr[9 * len(fr) // 10]:.2f} · tep 100 % tin: "
          f"{sum(f >= 1 for f in fr)}")


if __name__ == "__main__":
    main()
