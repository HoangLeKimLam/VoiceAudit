# -*- coding: utf-8 -*-
"""P5 · bo TEP THAT VIVOS (01_nguyen_ban) lam mau am cho kenh giong may.
Ly do: ttsmulti_vi co 403/469 host la VIVOS nhung natvi KHONG co tep VIVOS that nao -> khong co mau am thi mo hinh hoc duoc
duong tat 'am sac VIVOS (doc, phong thu) = giong may'. Lay: MOI tep VIVOS da lam host trong ttsmulti_vi (ban goc chua sua)
+ toi da --per tep ngau nhien moi nguoi VIVOS co mat trong ttsmulti_vi (seed 0).
  .venv/bin/python experts/P5/du_lieu/vivos_that.py [--per 15]
Ra: data_labels/v6/p5_vivos_that/manifest.json + nguyen_ban/<id>.wav (ban sao 16 kHz mono PCM16 cua VIVOS, CC BY-NC-SA 4.0)."""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
VL = os.path.join(BASE, "data", "vivos_labeled")
OUT = os.path.join(BASE, "data_labels", "v6", "p5_vivos_that")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=15)
    a = ap.parse_args()
    meta = {}
    for split in ("train", "test"):
        for l in open(os.path.join(VL, f"metadata_{split}.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            meta[os.path.splitext(r["file"])[0]] = r
    M = json.load(open(os.path.join(BASE, "data_labels", "v6", "ttsmulti_vi", "manifest.json"), encoding="utf-8"))
    hosts = {x["meta"]["host_file"] for x in M if x["meta"]["source"] == "vivos"}
    persons = {x["meta"]["person"].split(":", 1)[1] for x in M if x["meta"]["source"] == "vivos"}
    miss = [h for h in hosts if h not in meta]
    if miss:
        raise SystemExit(f"{len(miss)} host VIVOS khong co trong metadata, vd {miss[:3]}")
    rng = random.Random(0)
    pick = set(hosts)
    for p in sorted(persons):
        rest = sorted(k for k, r in meta.items() if r["speaker_id"] == p and k not in hosts)
        pick |= set(rng.sample(rest, min(a.per, len(rest))))
    os.makedirs(os.path.join(OUT, "nguyen_ban"), exist_ok=True)
    recs = []
    for k in sorted(pick):
        r = meta[k]
        rid = "p5vt_" + k
        dst = os.path.join(OUT, "nguyen_ban", rid + ".wav")
        src = os.path.join(VL, r["file"])
        i = sf.info(src)
        assert (i.samplerate, i.channels, i.subtype) == (16000, 1, "PCM_16"), (src, i)
        if not os.path.exists(dst):
            shutil.copyfile(src, dst)
        person = "vivos:" + r["speaker_id"]
        recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": rid,
                     "wav": f"../v6/p5_vivos_that/nguyen_ban/{rid}.wav",
                     "meta": {"host_file": k, "speaker": person, "person": person, "source": "vivos", "orig_text": r["sentence"],
                              "expected_text": r["sentence"], "level1": ["01_nguyen_ban"], "level2": [], "edits": [], "lang": "vi",
                              "kenh": "goc", "gender": r.get("gender"), "la_host_ttsmulti": k in hosts,
                              "license": "CC BY-NC-SA 4.0 (VIVOS, AILAB HCMUS) - noi bo"}})
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fo:
        json.dump(recs, fo, ensure_ascii=False, indent=0)
    print(f"{len(recs)} tep ({len(hosts)} host ttsmulti_vi + mau them) · {len(persons)} nguoi -> {OUT}")


if __name__ == "__main__":
    main()
