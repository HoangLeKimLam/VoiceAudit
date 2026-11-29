# -*- coding: utf-8 -*-
"""sinh_o 15/11: tach MUSAN music (fma) + speech (librivox) tu parquet HF `corypaik/musan` (ban sao MUSAN, CC BY 4.0 / CC tung tep / PD)
-> data/musan_nhac_noi/{music,speech}/<ten>.wav 16 kHz mono + danh_sach.tsv (ten, nguon, giay_phep, dung). Bo tep ND / NC (khong cho tron).
  .venv/bin/python -X utf8 -B -m experts.P4.thay_nguoi.sinh_o.tach_musan"""
from __future__ import annotations

import io
import os
import re

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "data", "musan_nhac_noi")


def giay_phep_fma(path: str) -> dict:
    """{music-fma-XXXX: dong giay phep} tu tep LICENSE cua MUSAN (khoi cach nhau bang dong '====')."""
    out = {}
    for blk in open(path, encoding="utf-8").read().split("=" * 20):
        ids = re.findall(r"music-fma-\d{4}", blk)
        lic = [l.strip() for l in blk.splitlines() if re.search(r"\bCC\b|License|Attribution", l)]
        for i in ids:
            out[i] = lic[0] if lic else "?"
    return out


def main() -> None:
    lic = giay_phep_fma(os.path.join(D, "LICENSE_fma.txt"))
    rows = []
    for sub, p in (("music", "raw/music/train-00000-of-00010.parquet"), ("speech", "raw/speech/train-00000-of-00014.parquet")):
        os.makedirs(os.path.join(D, sub), exist_ok=True)
        t = pq.read_table(os.path.join(D, p)).to_pylist()
        for r in t:
            ten = os.path.splitext(os.path.basename(r["path"]))[0]
            g = lic.get(ten, "?") if sub == "music" else "Public Domain (LibriVox)"
            dung = not re.search(r"NoDeriv|NonCommercial|\bND\b|\bNC\b|\?", g)
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            x = x.mean(1) if x.ndim == 2 else x
            if sr != 16000:
                x = resample_poly(x, 16000, sr).astype(np.float32)
            sf.write(os.path.join(D, sub, ten + ".wav"), x, 16000, subtype="PCM_16")
            rows.append(f"{sub}/{ten}.wav\t{r['source']}\t{g}\t{int(dung)}\t{len(x) / 16000:.1f}")
    open(os.path.join(D, "danh_sach.tsv"), "w", encoding="utf-8").write("tep\tnguon\tgiay_phep\tdung\tgiay\n" + "\n".join(rows) + "\n")
    print(len(rows), "tep; dung", sum(r.split("\t")[3] == "1" for r in rows))


if __name__ == "__main__":
    assert giay_phep_fma.__doc__
    main()
