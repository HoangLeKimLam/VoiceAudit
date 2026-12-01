# -*- coding: utf-8 -*-
"""P5 · dung data/vivos_labeled tu VIVOS goc (AILAB-VNUHCM, CC BY-NC-SA 4.0) cho v6.tts_multi.plan.load_vivos.
  python experts/P5/du_lieu/vivos_labeled.py <thu_muc_vivos_goc>   (chua train/, test/: waves/<spk>/<utt>.wav, prompts.txt, genders.txt)
Ra: data/vivos_labeled/<split>_<utt>.wav (lien ket mem toi tep goc, khong chep) +
    metadata_<split>.jsonl {file, speaker_id, duration, sentence (chu thuong), gender, utt}"""
import json
import os
import sys

import soundfile as sf

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = os.path.join(BASE, "data", "vivos_labeled")


def main(src: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    for split in ("train", "test"):
        d = os.path.join(src, split)
        gender = dict(l.split() for l in open(os.path.join(d, "genders.txt"), encoding="utf-8") if l.strip())
        n = 0
        with open(os.path.join(OUT, f"metadata_{split}.jsonl"), "w", encoding="utf-8") as fo:
            for line in open(os.path.join(d, "prompts.txt"), encoding="utf-8"):
                utt, _, text = line.strip().partition(" ")
                spk = utt.split("_")[0]
                wav = os.path.join(d, "waves", spk, utt + ".wav")
                if not text or not os.path.exists(wav):
                    continue
                name = f"{split}_{utt}.wav"
                dst = os.path.join(OUT, name)
                if not os.path.lexists(dst):
                    os.symlink(os.path.abspath(wav), dst)
                fo.write(json.dumps({"file": name, "speaker_id": spk, "duration": round(sf.info(wav).duration, 4),
                                     "sentence": text.lower(), "gender": gender.get(spk), "utt": utt}, ensure_ascii=False) + "\n")
                n += 1
        print(split, n, "cau", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
