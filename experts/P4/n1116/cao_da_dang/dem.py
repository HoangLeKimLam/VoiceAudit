# -*- coding: utf-8 -*-
"""cao_da_dang: dem mot bo p4_dd_* (so tep theo kind, gio, so nguoi / nhom kenh, giay phep, nguon, dieu kien) -> 1 dong JSON.
  .venv/bin/python -X utf8 -B -m experts.P4.n1116.cao_da_dang.dem <ten_bo> [<ten_bo> ...]"""
import collections
import json
import os
import sys

import soundfile as sf

from experts.P4 import common as C


def dem(ten: str) -> dict:
    recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", ten, "manifest.json"), encoding="utf-8"))
    dur = {}
    for r in recs:
        p = os.path.normpath(os.path.join(C.D.V4, r["wav"]))
        dur[r["id"]] = sf.info(p).duration if os.path.exists(p) else 0.0
    m = [r["meta"] for r in recs]
    goc = [r for r in recs if r["kind"] == "nguyen_ban"]
    return {"bo": ten, "ban_ghi": len(recs), "kind": dict(collections.Counter(r["kind"] for r in recs)),
            "gio_tong": round(sum(dur.values()) / 3600, 2), "gio_tep_that": round(sum(dur[r["id"]] for r in goc) / 3600, 2),
            "nguoi": len({x["person"] for x in m}), "nhom_kenh": len({x.get("nhom_kenh") or x["person"] for x in m}),
            "nguon": dict(collections.Counter(x["source"] for x in m)), "giay_phep": dict(collections.Counter(str(x.get("license")) for x in m)),
            "lang": dict(collections.Counter(x["lang"] for x in m)), "tam_loai": sum(bool(x.get("tam_loai")) for x in m),
            "dieu_kien": dict(collections.Counter((x.get("cond") or {}).get("truc", "-") for x in m)),
            "cho_sua": dict(collections.Counter(e["op"] for x in m for e in x.get("edits") or [])),
            "donor": dict(collections.Counter(e.get("donor_where") for x in m for e in x.get("edits") or [] if e["op"] != "xoa_loi")),
            "tep_1_10_phut": sum(60 <= dur[r["id"]] <= 600 for r in recs)}


if __name__ == "__main__":
    for t in sys.argv[1:]:
        print(json.dumps(dem(t), ensure_ascii=False))
