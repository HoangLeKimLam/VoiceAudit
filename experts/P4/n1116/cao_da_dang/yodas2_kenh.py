# -*- coding: utf-8 -*-
"""Kenh YouTube cua cac video yodas2 trong TAP CHAM p4_that_ngoai_yodas2 (person = yodas2:<video_id>) -> data/scrape/cao_dd_vi/meta/yodas2_kenh.jsonl,
de chung.kenh_da_dung() loai ca kenh (khong trung nguoi / kenh voi tap cham). Chi metadata, khong tai."""
import json, os

from chung import BASE, ytdlp

ids = sorted({r["meta"]["person"].split(":", 1)[1] for r in json.load(open(os.path.join(BASE, "data_labels", "v6", "p4_that_ngoai_yodas2", "manifest.json"), encoding="utf-8"))})
out = os.path.join(BASE, "data", "scrape", "cao_dd_vi", "meta", "yodas2_kenh.jsonl")
with open(out, "w", encoding="utf-8") as f:
    for k in range(0, len(ids), 20):
        r = ytdlp(["-j", "--skip-download", "--ignore-errors"] + [f"https://www.youtube.com/watch?v={i}" for i in ids[k:k + 20]], timeout=1800)
        got = {}
        for l in r.stdout.splitlines():
            try:
                j = json.loads(l)
                got[j["id"]] = j.get("channel_id")
            except ValueError:
                pass
        for i in ids[k:k + 20]:
            f.write(json.dumps({"video_id": i, "channel_id": got.get(i)}) + "\n")
        f.flush()
print(len(ids), "video yodas2 ->", out)
