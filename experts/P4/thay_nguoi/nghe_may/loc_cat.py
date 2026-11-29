# -*- coding: utf-8 -*-
"""nghe_may: cau «co vet cat quanh moc khong» bang BO LOC VET CAT co san (experts/P4/cao_1113/cao_en_dai/kiem.su_kien, doc, khong sua)
thay cho audio-LLM: s = so su kien (so 0 >= 10 ms, nhay nen 6 dB, nhay muc 8 dB, click, cat dinh, lang >= 4 s) roi vao cua so 6 s.
Hieu chinh tren bo D (cua so quanh cho sua that vs cua so cach >= 10 s, cung tep dai) va ap cho bo A. CPU.
  .venv/bin/python -X utf8 -B experts/P4/thay_nguoi/nghe_may/loc_cat.py -> experts/P4/cache/thay_nguoi_nghe_may/loc_cat.jsonl {id, q: splice_loc, s}"""
import json
import os
import sys
from collections import defaultdict

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experts.P4.cao_1113.cao_en_dai.kiem import su_kien  # noqa: E402
from dung_bo import OUT, doc, man, C  # noqa: E402

muc = [json.loads(l) for l in open(os.path.join(OUT, "muc.jsonl"), encoding="utf-8")]
muc = [m for m in muc if m["bo"] in ("D", "A") and "splice" in m["q"]]
theo_tep = defaultdict(list)
for m in muc:
    theo_tep[(m.get("ds") or ("p4_cao_vi_dai" if m["lang"] == "vi" else "p4_cao_en_dai"), m.get("rid") or m["nguon"])].append(m)
wavs = {}
for ds in sorted({k[0] for k in theo_tep}):
    for r in man(ds):
        wavs[(ds, r["id"])] = C.abs_wav(r["wav"])
with open(os.path.join(OUT, "loc_cat.jsonl"), "w") as f:
    for k, ms in theo_tep.items():
        _, ev, _ = su_kien(doc(wavs[k]))
        ts = [float(t) for t, _ in ev]
        for m in ms:
            f.write(json.dumps({"id": m["id"], "q": "splice_loc", "s": sum(m["t"] <= t <= m["t"] + 6 for t in ts)}) + "\n")
print(len(theo_tep), "tep,", len(muc), "cua so")
