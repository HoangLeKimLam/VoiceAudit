# -*- coding: utf-8 -*-
"""Sua bo am cung v2 sau ra soat ma 03/12 (mot lan):
  * meta.fold chep tu manifest bo cao goc la SO CU (lech crc32(nhom kenh) % 5 o 184 / 245 ban ghi) -> dat bang meta.am_cung.fold;
  * card.json bi ghi do dang (khoa tuple), README chua co -> lap lai bang the_am_cung_v2 da sua.
Ban manifest cu chep nguyen vao data_labels/v6/_quarantine/p2xamcung2_manifest_truoc_0312.json, nhat ky _quarantine/sua_am_cung2_0312.jsonl.

  python lanes/P2/am_cung/sua_am_cung_v2_0312.py"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "nguong_gop"))
import numpy as np  # noqa: E402

LAB = os.path.join(BASE, "data_labels", "v6")
BO = os.path.join(LAB, "p2xamcung2")
QUAR = os.path.join(LAB, "_quarantine")
TAGS = {"_p2_scrape_all_gpu": ("scrapevi", "scrapeen"), "_p2_caovi2_gpu": ("p2x_caovi",)}


def n_tep_that() -> dict:
    """So tep that duoc xet (khong giu rieng, khong K1 04) — cung dieu kien voi dung_am_cung_v2.chon."""
    import giu_rieng as GR
    n = Counter()
    for tag, bos in TAGS.items():
        with open(os.path.join(BASE, ".tmp_v6", "results", f"e2e_v9F{tag}.json"), encoding="utf-8") as fh:
            for r in json.load(fh)["rows"]:
                if r["set"] in bos and r["exp"] == "01" and r.get("k1") not in ("04", "tu_choi") and not GR.giu_rieng_cua(r["set"], str(r["person"])):
                    n[r["set"][-2:]] += 1
    return dict(n)


def main() -> int:
    from v6.boundary import detect as D
    import the_am_cung_v2 as TH
    sys.stdout.reconfigure(encoding="utf-8")
    mf = os.path.join(BO, "manifest.json")
    cu = os.path.join(QUAR, "p2xamcung2_manifest_truoc_0312.json")
    if os.path.exists(cu):
        raise SystemExit(f"{cu} da co — da sua roi, khong chay lai")
    with open(mf, encoding="utf-8") as fh:
        recs = json.load(fh)
    sai = []
    for r in recs:
        f = r["meta"]["am_cung"]["fold"]
        if f != D.person_fold(r["meta"]):
            raise SystemExit(f"{r['id']}: am_cung.fold {f} != crc32(person) % 5")
        if r["meta"].get("fold") != f:
            sai.append({"id": r["id"], "fold_cu": r["meta"].get("fold"), "fold_moi": f})
        r["meta"]["fold"] = f
    shutil.copyfile(mf, cu)
    with open(mf, "w", encoding="utf-8") as fh:
        json.dump(recs, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(QUAR, "sua_am_cung2_0312.jsonl"), "a", encoding="utf-8") as fh:
        for x in sai:
            fh.write(json.dumps({**x, "ngay": time.strftime("%Y-%m-%d"), "ly_do": "meta.fold cua bo cao goc la so cu; dat = crc32(nhom kenh) % 5"},
                                ensure_ascii=False) + "\n")
    z = np.load(os.path.join(BO, "vector_gop.npz"))
    thieu = [str(s) for s, c in zip(z["src"], z["co_vector"]) if not c]
    TH.ghi(recs, n_tep_that(), thieu, os.path.join(BASE, "experts", "P2", "am_cung_v2"), BO)
    print(f"sua fold {len(sai)} / {len(recs)} ban ghi; ban cu -> {cu}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
