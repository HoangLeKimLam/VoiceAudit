# -*- coding: utf-8 -*-
"""P5 · bo TEP THAT LibriSpeech test-clean (en, 40 nguoi, doc sach - CC BY 4.0) lam mau am / tap cham cho kenh giong may.
Ly do (26/11): tep that en trong naten chi co AMI / EdAcc / VoxPopuli (deu co on) -> mo hinh co the hoc 'sach = may'
(E6 bat may_ca_file en 0,98, muc ky 0,98 > trung_binh 0,71). Can giong doc SACH that de chan duong tat do.
Nguon: data/librispeech_dl/LibriSpeech/test-clean (tai tu openslr.org/12, kiem khong co duong dan la).
  .venv/bin/python experts/P5/du_lieu/libri_that.py
Ra: data_labels/v6/p5_libri_that/manifest.json + nguyen_ban/<id>.wav (16 kHz mono PCM16)."""
from __future__ import annotations

import glob
import json
import os

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SRC = os.path.join(BASE, "data", "librispeech_dl", "LibriSpeech", "test-clean")
OUT = os.path.join(BASE, "data_labels", "v6", "p5_libri_that")


def main() -> None:
    sex = {}
    for l in open(os.path.join(os.path.dirname(SRC), "SPEAKERS.TXT"), encoding="utf-8"):
        if l.startswith(";"):
            continue
        p = [x.strip() for x in l.split("|")]
        if len(p) >= 2:
            sex[p[0]] = p[1]
    os.makedirs(os.path.join(OUT, "nguyen_ban"), exist_ok=True)
    recs = []
    for tf in sorted(glob.glob(os.path.join(SRC, "*", "*", "*.trans.txt"))):
        d = os.path.dirname(tf)
        for l in open(tf, encoding="utf-8"):
            utt, text = l.strip().split(" ", 1)
            spk = utt.split("-")[0]
            y, sr = sf.read(os.path.join(d, utt + ".flac"), dtype="int16")
            assert sr == 16000 and y.ndim == 1, (utt, sr, y.shape)
            rid = "p5lt_" + utt
            dst = os.path.join(OUT, "nguyen_ban", rid + ".wav")
            if not os.path.exists(dst):
                sf.write(dst, y, 16000, subtype="PCM_16")
            person = "librispeech:" + spk
            text = text.lower()
            recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": rid,
                         "wav": f"../v6/p5_libri_that/nguyen_ban/{rid}.wav",
                         "meta": {"host_file": utt, "speaker": person, "person": person, "source": "librispeech",
                                  "orig_text": text, "expected_text": text, "level1": ["01_nguyen_ban"], "level2": [],
                                  "edits": [], "lang": "en", "kenh": "goc", "gender": sex.get(spk),
                                  "license": "CC BY 4.0 (LibriSpeech, Panayotov et al. 2015)"}})
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fo:
        json.dump(recs, fo, ensure_ascii=False, indent=0)
    print(f"{len(recs)} tep · {len({r['meta']['person'] for r in recs})} nguoi -> {OUT}")


if __name__ == "__main__":
    main()
