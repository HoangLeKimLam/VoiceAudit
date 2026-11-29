# -*- coding: utf-8 -*-
"""P4 — CACH LY (chuyen, khong xoa) ban ghi tap khoa v2 cua mot bo: wav -> <bo>/_quarantine/, ghi manifest_quarantine.json + NHAT_KY.md, viet lai manifest.
  python -m experts.P4.cach_ly_khoa <bo> [<bo> ...]"""
import datetime, json, os, shutil, sys
from experts.P4 import common as C
from v6.data.lockbox import Guard

for bo in sys.argv[1:]:
    root = os.path.join(C.BASE, "data_labels", "v6", bo); q = os.path.join(root, "_quarantine"); os.makedirs(q, exist_ok=True)
    M = json.load(open(os.path.join(root, "manifest.json"), encoding="utf-8"))
    g = Guard(set_name=bo, allow_unknown_ids=True)
    why = {r["id"]: g.why(r) for r in M}
    bad, keep = [r for r in M if why[r["id"]]], [r for r in M if not why[r["id"]]]
    for r in bad:
        w = os.path.normpath(os.path.join(C.D.V4, r["wav"]))
        if os.path.exists(w):
            shutil.move(w, os.path.join(q, os.path.basename(w)))
    old = json.load(open(os.path.join(q, "manifest_quarantine.json"), encoding="utf-8")) if os.path.exists(os.path.join(q, "manifest_quarantine.json")) else []
    json.dump(old + bad, open(os.path.join(q, "manifest_quarantine.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(q, "NHAT_KY.md"), "a", encoding="utf-8").write(f"{datetime.date.today()}: cach ly {len(bad)} ban ghi tap khoa v2 ({sorted({str(why[r['id']][1]).split(':')[0] for r in bad})}) — khong xoa.\n")
    json.dump(keep, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(root, "README.md"), "a", encoding="utf-8").write(f"\nCach ly {len(bad)} ban ghi tap khoa v2 sang _quarantine/ ({datetime.date.today()}); con {len(keep)}.\n")
    print(f"{bo}: cach ly {len(bad)}, con {len(keep)}")
