# -*- coding: utf-8 -*-
"""Gan meta.tam_loai (KHONG xoa ban ghi) cho moi ban ghi cua kenh liet ke o data/scrape/cao_vi_dai/chon/tam_loai.tsv (khoa<TAB>ly do; khoa = person 'yt:UC...' (ca kenh) hoac host_file 'yt_<video>_l00' (mot tep nguon + moi tep sua tu no) hoac id ban ghi).
Chay lai sau moi lan sinh them lo. kiem_bo.dung_de_hoc() se bo cac ban ghi nay.
  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/gan_co.py [data_labels/v6/p4_cao_vi_dai/manifest.json]"""
import json, os, sys

from chung import BASE, OUT

mp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "data_labels", "v6", "p4_cao_vi_dai", "manifest.json")
co = dict(l.rstrip("\n").split("\t", 1) for l in open(os.path.join(OUT, "chon", "tam_loai.tsv"), encoding="utf-8") if l.strip() and not l.startswith("#"))
recs = json.load(open(mp, encoding="utf-8"))
n = 0
for r in recs:
    k = next((x for x in (r["id"], r["meta"]["host_file"], r["meta"]["person"]) if x in co), None)   # uu tien: ban ghi > tep nguon > kenh
    if k:
        r["meta"]["tam_loai"] = co[k].split(":")[0]
        n += 1
json.dump(recs, open(mp, "w", encoding="utf-8"), ensure_ascii=False)
print(n, "ban ghi gan tam_loai /", len(recs))
