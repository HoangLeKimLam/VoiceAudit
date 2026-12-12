# -*- coding: utf-8 -*-
"""P5 · Bo 'TAI TONG HOP QUA VOCODER' (02/12) — buoc 1: chon tep THAT lam nen va dong goi len Kaggle.
Gia thuyet (giau tung ho tren ban sach): P5 nhan giong may theo BO TAO SONG (vocoder) — ho co anh em cung vocoder trong tap hoc
(F5 <-> ZipVoice: Vocos) tut 3-11 diem, ho khong co (XTTS: HiFi-GAN, CosyVoice: HiFT) tut 24-41. Thu: cho giong that qua nhieu
vocoder cong khai, thay mot doan (hoac ca tep) bang ban tai tong hop -> nhan 03 giong may (CHI tang cuong noi bo, khong nop).
Chon N tep that / ngon ngu tu p5_vivos_that (vi) va p5_libri_that (en): dung_de_hoc, 2,5-20 s, rai deu theo nguoi (vong tron).
Ra: <ra>/wav/<id>.flac (16 kHz), <ra>/list.json [{id, set, dur}], <ra>/dataset-metadata.json.
  .venv/bin/python experts/P5/du_lieu/voc_chon.py --ra ../kaggle/voc_stage [--n 500] [--seed 202]"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import soundfile as sf  # noqa: E402

from v6.data import lockbox as LB  # noqa: E402
from v6.data.kiem_bo import dung_de_hoc  # noqa: E402

BO = {"vi": "p5_vivos_that", "en": "p5_libri_that"}
V4 = os.path.join(BASE, "data_labels", "realistic_v4")


def vong_tron(theo_nguoi: dict[str, list], n: int, rng: random.Random) -> list:
    """Lay lan luot moi nguoi mot tep cho du n (ham thuan): rai deu nguoi noi, khong don vao vai nguoi nhieu tep."""
    hang = {p: rng.sample(v, len(v)) for p, v in sorted(theo_nguoi.items())}
    out, nguoi = [], sorted(hang)
    rng.shuffle(nguoi)
    while len(out) < n and any(hang.values()):
        for p in nguoi:
            if hang[p] and len(out) < n:
                out.append(hang[p].pop())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ra", required=True); ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--kaggle_id", default="nguyenanhtuana/va-p5-voc")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(os.path.join(a.ra, "wav"), exist_ok=True)
    L = []
    for lang, s in BO.items():
        theo = collections.defaultdict(list)
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            if e["kind"] != "nguyen_ban" or not dung_de_hoc(e) or LB.heldout_role(m) or m.get("edits"):
                continue
            p = os.path.normpath(os.path.join(V4, e["wav"]))
            d = sf.info(p).duration
            if 2.5 <= d <= 20:
                theo[m["person"]].append((e["id"], p, d))
        chon = vong_tron(theo, a.n, rng)
        for i, p, d in chon:
            y, sr = sf.read(p, dtype="float32"); assert sr == 16000, p
            sf.write(os.path.join(a.ra, "wav", i + ".flac"), y, 16000)
            L.append({"id": i, "set": s, "lang": lang, "dur": round(d, 3)})
        print(lang, s, "nguoi", len(theo), "chon", len(chon), "tong s", round(sum(x[2] for x in chon)))
    json.dump(L, open(os.path.join(a.ra, "list.json"), "w"), ensure_ascii=False)
    json.dump({"title": a.kaggle_id.split("/")[1], "id": a.kaggle_id, "licenses": [{"name": "other"}]},
              open(os.path.join(a.ra, "dataset-metadata.json"), "w"))


if __name__ == "__main__":
    main()
