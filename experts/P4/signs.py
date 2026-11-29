# -*- coding: utf-8 -*-
"""P4 signs.py - DAU HIEU CO SO cho moi dong 03 lot that (ghep / xoa) de P1 dung ho so (Req 12: >= 2 dau hieu / dong).
Dau hieu do tai moc (dong xoa: tam dong; dong ghep: hai mep) bang chinh arm_verify.peak_feats, kem PHAN VI so voi kho tep THAT
(cung ngon ngu): "lech san nhieu 4,1 dB - cao hon 97 % cho ngat tu nhien trong tep that".
  python -m experts.P4.signs bank        -> experts/P4/cache/refbank_p4.json (tu verify_feats.pkl: moi dinh ung vien tren tep that)
  python -m experts.P4.signs demo <id>   -> in dau hieu cho cac moc that cua tep do
  python -m experts.P4.signs selftest
API: signs(x, sr, z, p6, row, lang, bank) -> [{"ten", "gia_tri", "don_vi", "phan_vi_that", "giai_thich"}] (sap theo phan vi giam dan)."""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

from experts.P4 import arm_verify as V
from experts.P4 import common as C

BANK = os.path.join(C.P4, "cache", "refbank_p4.json")
# (cot trong peak_feats, ten, don vi, giai thich, lay tri tuyet doi)
SIGNS = [
    (19, "lech_san_nhieu", "dB", "san nhieu theo 8 dai tan hai ben moc lech trung binh", False),
    (16, "lech_am_luong", "dB", "am luong 300 ms truoc va sau moc lech nhau", True),
    (23, "lech_am_sac_mfcc", "", "khoang cach MFCC trung binh hai ben moc (am sac / kenh thu)", False),
    (31, "nhay_pho", "", "do nhay pho tai moc (spectral flux)", False),
    (30, "gian_doan_mau", "lan", "buoc nhay mau lon nhat sat moc so voi trung vi", False),
    (27, "lech_cao_do", "nua cung", "cao do (F0) hai ben moc lech", True),
    (36, "lech_bieu_dien_xlsr", "", "khoang cach bieu dien XLS-R 200 ms truoc / sau moc", False),
]


def percentile(v: float, ref: list) -> float:
    """% gia tri trong kho tep that <= v (ham thuan)."""
    return float(np.searchsorted(np.asarray(ref), v, side="right") / max(len(ref), 1) * 100)


def bank() -> None:
    items = C.items_nat()
    F = pickle.load(open(V.CACHE, "rb"))
    out = {}
    for lg in ("vi", "en"):
        rows = np.vstack([F[i]["X"] for i in F if items[i]["real"] and str(items[i]["meta"].get("lang", ""))[:2] == lg and len(F[i]["X"])])
        out[lg] = {name: sorted(float(abs(x) if ab else x) for x in rows[:, c]) for c, name, _, _, ab in SIGNS}
        out[lg] = {k: [round(v, 4) for v in np.quantile(vs, np.linspace(0, 1, 201))] for k, vs in out[lg].items()}
        print(lg, "kho tu", len(rows), "dinh ung vien tren tep that")
    os.makedirs(os.path.dirname(BANK), exist_ok=True)
    json.dump(out, open(BANK, "w"), ensure_ascii=False)
    print("->", BANK)


def signs(x: np.ndarray, sr: int, z: np.ndarray, p6: np.ndarray, row: dict, lang: str, bank_: dict) -> list:
    assert sr == V.SR
    chan = 1 if row.get("via") == "ranh_gioi_xoa" else 0
    ts = [(row["start"] + row["end"]) / 2] if chan == 1 else [row["start"], row["end"]]
    ref = bank_.get(lang[:2], bank_["vi"])
    best = {}
    for t in ts:
        f = V.peak_feats(x, z, p6, None, int(min(max(t / C.DT, 0), len(p6) - 1)), chan)
        for c, name, unit, expl, ab in SIGNS:
            v = float(abs(f[c]) if ab else f[c])
            pv = percentile(v, ref[name])
            if name not in best or pv > best[name]["phan_vi_that"]:
                best[name] = {"ten": name, "gia_tri": round(v, 2), "don_vi": unit, "phan_vi_that": round(pv, 1), "moc_s": round(t, 2),
                              "giai_thich": f"{expl}: {v:.2f}{(' ' + unit) if unit else ''}, cao hon {pv:.0f} % cho nghi ngo tren tep that"}
    return sorted(best.values(), key=lambda d: -d["phan_vi_that"])


def demo(i: str) -> None:
    import soundfile as sf
    items, b = C.items_nat(), json.load(open(BANK))
    it = items[i]
    x, sr = sf.read(it["wav"], dtype="float32")
    p6 = C.fuse1()[i].astype(np.float32)
    for e in it["meta"].get("edits", []):
        if e.get("level2") == "03_ghep_giong_that":
            row = {"start": e["start"], "end": e["end"], "via": "ranh_gioi_xoa" if e.get("sub") == "cat_bo" else "ranh_gioi_ghep"}
            if e.get("sub") == "cat_bo":
                row["start"] = row["end"] = e["joint"]
            for s in signs(x, sr, C.frames(i), p6, row, str(it["meta"].get("lang", "vi")), b)[:3]:
                print(" ", s["giai_thich"])


def selftest() -> None:
    assert percentile(5, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == 50.0 and percentile(0, [1, 2]) == 0.0
    rng = np.random.default_rng(0)
    x = rng.normal(scale=0.02, size=V.SR * 4).astype(np.float32); x[V.SR * 2:] *= 6
    p6 = np.full((200, 6), 0.1, np.float32)
    flat = {k: list(np.linspace(0, 5, 201)) for _, k, _, _, _ in SIGNS}
    out = signs(x, V.SR, rng.normal(size=(200, 64)).astype(np.float32), p6, {"start": 2.0, "end": 2.0, "via": "ranh_gioi_xoa"}, "vi", {"vi": flat})
    assert len(out) == len(SIGNS) and out[0]["phan_vi_that"] >= out[-1]["phan_vi_that"]
    assert {s["ten"]: s for s in out}["lech_am_luong"]["gia_tri"] > 10        # x6 bien do ~ 15,6 dB
    print("signs selftest dat")


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    selftest() if cmd == ["selftest"] else bank() if cmd == ["bank"] else demo(sys.argv[2])
