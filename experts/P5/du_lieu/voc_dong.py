# -*- coding: utf-8 -*-
"""P5 · Bo 'tai tong hop qua vocoder' (02/12) — buoc 3: dong manifest p5_voc (H1) tu dau ra Kaggle (voc_run.py).
Moi tep: meta cua tep that goc (nguoi / fold giu nguyen) + mot sua 03_chen_giong_may: 'doan' -> may_thay (segment), 'ca_tep' ->
may_ca_file (global); engine = voc_<ten>, role train. CHI tang cuong noi bo: meta.tang_cuong = 'tai_tong_hop_vocoder',
meta.khong_nop = True (nhan 'giong that qua vocoder = may' chua duoc P0 chot; gan voi doi giong AI = 02 cua P3).
Chep wav vao data_labels/v6/p5_voc/<kind>/<id>.flac (wav tuong doi realistic_v4).
  .venv/bin/python experts/P5/du_lieu/voc_dong.py --vao ../kaggle/out_voc"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
TTS = "03_chen_giong_may"


def ban_ghi(x: dict, goc: dict, bo: str = "p5_voc") -> dict:
    """Ban ghi manifest H1 cho mot dau ra voc_run (ham thuan). goc = ban ghi tep that nen."""
    m = copy.deepcopy(goc["meta"])
    kind = "may_thay_voc" if x["kind"] == "doan" else "may_ca_file_voc"
    ed = {"level2": TTS, "op": "may_thay" if x["kind"] == "doan" else "may_ca_file", "kind": "segment" if x["kind"] == "doan" else "global",
          "start": x["start"], "end": x["end"], "engine": "voc_" + x["voc"], "role": "train", "tier": "goc",
          "vocoder": x["voc"], "lag_ms": x["lag_ms"], "gain_db": x["gain_db"], "fade_ms": 10.0 if x["kind"] == "doan" else 0.0}
    if x["kind"] == "doan":
        ed["sub"] = "thay_the"
    m.update({"level1": ["03_ghep_chen"], "level2": [TTS], "edits": [ed], "host_file": goc["id"],
              "tang_cuong": "tai_tong_hop_vocoder", "khong_nop": True})
    return {"id": x["id"], "kind": kind, "cfg": "goc", "src": goc["id"], "wav": f"../v6/{bo}/{kind}/{x['id']}.flac", "meta": m}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vao", required=True); ap.add_argument("--bo", default="p5_voc", help="ten bo ra (02/12: luot 2 -> p5_voc2)")
    a = ap.parse_args()
    O = json.load(open(os.path.join(a.vao, "list_out.json")))
    goc = {}
    for s in ("p5_vivos_that", "p5_libri_that"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            goc[e["id"]] = e
    D = os.path.join(BASE, "data_labels", "v6", a.bo); os.makedirs(D, exist_ok=True)
    M = []
    for x in O["items"]:
        r = ban_ghi(x, goc[x["host"]], a.bo)
        dst = os.path.normpath(os.path.join(BASE, "data_labels", "realistic_v4", r["wav"]))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            shutil.copy(os.path.join(a.vao, x["voc"], x["id"] + ".flac"), dst)
        M.append(r)
    json.dump(M, open(os.path.join(D, "manifest.json"), "w"), ensure_ascii=False)
    print(a.bo, len(M), "tep · loi Kaggle", len(O["loi"]), O["loi"][:5])


if __name__ == "__main__":
    main()
