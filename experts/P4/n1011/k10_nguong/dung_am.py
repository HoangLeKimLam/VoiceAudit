# -*- coding: utf-8 -*-
"""k10_nguong (11/11, thay dung_yodas.py) — tap HOC am kho vi cho FT (ft4_am.py): cua so 12 s cua 60 tep THAT YouTube vi trong p4_hoc_tepdai_vi
(CC BY, 8 kenh, «chi de HOC», da loai 8 kenh dev p4_tepdai_dev_vi va 47 kenh tap cham — CONTEXT §17.3). Chua vao FT-4v (FT3_THEM=p4_hoc_ft3) hay vft4v.
Ly do bo dung_yodas.py: YODAS2 shard 1 chi co 40 video, 31 qua loc, va bo cham p4_that_ngoai_yodas2 da boc het (ms[:150]) -> khong con video ngoai bo cham.
=> YODAS2 / p4_tepdai_dev_vi / datahive deu NGOAI MAU cho nhanh FT.
Ghi CHI vao experts/P4/cache/n1011_k10_nguong/<out>/ (manifest.json + wav 16 kHz). CPU.
  python experts/P4/n1011/k10_nguong/dung_am.py [--n 6] [--max-tep 0] [--out hoc_am]"""
import argparse
import json
import os
import random
import sys

import soundfile as sf

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, BASE)
from experts.P4 import e4_that_ngoai as E  # noqa: E402

KC = os.path.join(BASE, "experts", "P4", "cache", "n1011_k10_nguong")
BO = "p4_hoc_tepdai_vi"


def main() -> None:
    from v6.data.lockbox import Guard
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6, help="<= n cua so 12 s / tep")
    ap.add_argument("--max-tep", type=int, default=0, help="0 = moi tep (smoke: vd 2)")
    ap.add_argument("--out", default="hoc_am")
    a = ap.parse_args()
    out = os.path.join(KC, a.out)
    os.makedirs(out, exist_ok=True)
    real = [e for e in json.load(open(os.path.join(BASE, "data_labels", "v6", BO, "manifest.json"), encoding="utf-8"))
            if not e["meta"].get("level2") and not e["meta"].get("lockbox")]
    real = real[:a.max_tep] if a.max_tep else real
    dev = {r["meta"]["person"] for r in json.load(open(os.path.join(BASE, "data_labels", "v6", "p4_tepdai_dev_vi", "manifest.json"), encoding="utf-8"))}
    g, rng, recs = Guard(set_name="k10_hoc_am", allow_unknown_ids=True), random.Random(10), []
    for e in real:
        m0 = e["meta"]
        assert m0["person"] not in dev, ("kenh trung dev", m0["person"])
        x, sr = sf.read(os.path.normpath(os.path.join(BASE, "data_labels", "realistic_v4", e["wav"])), dtype="float32")
        x = x.mean(1) if x.ndim > 1 else x
        assert sr == 16000, (e["id"], sr)
        for s in E.cua_so(x, rng, a.n):
            rid = f"k10a_{e['id']}_{int(s * 100):06d}"
            meta = {"lang": "vi", "source": "k10_hoc_am_yt", "person": m0["person"], "speaker": m0.get("speaker", m0["person"]), "license": m0.get("license"),
                    "url": m0.get("url"), "host_file": m0.get("host_file"), "level1": ["01_nguyen_ban"], "level2": [], "edits": [], "cua_so_s": round(s, 2),
                    "vai_tro": "hoc_am_k10"}
            if g.why({"id": rid, "meta": meta}) is not None:
                continue
            p = os.path.join(out, rid + ".wav")
            sf.write(p, x[int(s * 16000):int((s + 12.0) * 16000)], 16000, subtype="PCM_16")
            recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": rid, "wav": p, "meta": meta})
    assert recs, "khong co cua so nao"
    json.dump(recs, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(recs)} cua so tu {len(real)} tep that / {len({r['meta']['person'] for r in recs})} kenh -> {out}/manifest.json")


if __name__ == "__main__":
    main()
