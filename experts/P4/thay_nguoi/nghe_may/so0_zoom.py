# -*- coding: utf-8 -*-
"""nghe_may: app_zoom — chuoi so 0 tuyet doi (>= 5 ms) nam o dau so voi moc tu ASR (hosts.jsonl cua cao_en_dai).
Cong on cua ung dung chi tat tieng o khe nghi -> so 0 gan nhu khong bao gio nam TRONG mot tu; vet cat / mat goi giua loi thi co.
Doi chung: 45 tep that en_dai khong zoom. CPU.  .venv/bin/python -X utf8 -B experts/P4/thay_nguoi/nghe_may/so0_zoom.py
-> experts/P4/cache/thay_nguoi_nghe_may/so0_zoom.json"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dung_bo import BASE, OUT, so0, man, C  # noqa: E402

hosts = {json.loads(l)["file"]: json.loads(l) for l in open(os.path.join(BASE, "data/scrape/cao_en_dai/hosts.jsonl"), encoding="utf-8")}
muc = [json.loads(l) for l in open(os.path.join(OUT, "muc.jsonl"), encoding="utf-8")]
want = {(m["ds"], m["host_file"]): m["nhom"] for m in muc if m.get("nhom") in ("app_zoom", "doi_chung_en_dai")}
out = []
for ds in sorted({k[0] for k in want}):
    for r in man(ds):
        k = (ds, r["meta"].get("host_file"))
        if r["kind"] != "nguyen_ban" or k not in want:
            continue
        h = hosts.get(k[1], {})
        ws = [(w[1], w[2]) for w in h.get("words", [])]
        zs = so0(C.abs_wav(r["wav"]))
        trong = [z for z in zs if any(s + 0.02 < z < e - 0.02 for s, e in ws)]
        dur = h.get("dur") or 1
        out.append({"ds": ds, "host_file": k[1], "nhom": want[k], "n_so0": len(zs), "so0_moi_phut": round(len(zs) / dur * 60, 2),
                    "trong_tu": len(trong), "ti_le_trong_tu": round(len(trong) / max(1, len(zs)), 3), "n_tu": len(ws)})
json.dump(out, open(os.path.join(OUT, "so0_zoom.json"), "w"), ensure_ascii=False, indent=1)
for g in ("app_zoom", "doi_chung_en_dai"):
    x = [o for o in out if o["nhom"] == g]
    tot, tr = sum(o["n_so0"] for o in x), sum(o["trong_tu"] for o in x)
    print(g, len(x), "tep; so0 tong", tot, "trong tu", tr, f"({tr / max(1, tot):.3f}); tep co so0 trong tu:", sum(o["trong_tu"] > 0 for o in x),
          "; trung vi so0/phut", sorted(o["so0_moi_phut"] for o in x)[len(x) // 2] if x else None)
