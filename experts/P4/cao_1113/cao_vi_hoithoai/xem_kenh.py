# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: in cac kenh CHUA duyet (khong co trong meta/duyet_kenh.tsv) tu info.jsonl de duyet tay: tieng Viet, 8-150 phut,
kenh <= --max-subs nguoi dang ky, toi da 3 tieu de / kenh.  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/xem_kenh.py [--max-subs 100000]"""
import argparse
import collections
import csv
import json
import re

S = "/data/work/longvnm/local/VoiceAudit_longvnm/data/scrape/cao_vi_hoithoai/meta"
VI = re.compile("[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.I)

ap = argparse.ArgumentParser()
ap.add_argument("--max-subs", type=int, default=100000)
a = ap.parse_args()
duyet = {r["channel_id"] for r in csv.DictReader(open(f"{S}/duyet_kenh.tsv", encoding="utf-8"), delimiter="\t")}
g = collections.defaultdict(list)
for l in open(f"{S}/info.jsonl", encoding="utf-8"):
    d = json.loads(l)
    if d["channel_id"] in duyet or not VI.search(f"{d.get('title') or ''} {(d.get('description') or '')[:300]}"):
        continue
    if not 480 <= (d.get("duration") or 0) <= 9000 or (d.get("channel_follower_count") or 0) > a.max_subs:
        continue
    g[d["channel_id"]].append(d)
for ch, xs in sorted(g.items(), key=lambda kv: -len(kv[1])):
    x0 = xs[0]
    lic = "CC" if any(x.get("license") for x in xs) else "std"
    print(f"## {ch}\t{x0.get('channel')}\tsubs={x0.get('channel_follower_count')}\tn={len(xs)}\t{lic}")
    for x in xs[:3]:
        print(f"    {x['id']} {x['duration'] // 60}m | {(x.get('title') or '')[:95]}")
print(len(g), "kenh chua duyet")
