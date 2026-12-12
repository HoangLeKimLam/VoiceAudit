# -*- coding: utf-8 -*-
"""P5 · 07/12: bo CHI DE HOC `p5_tts_truot` = cac muc TTS da sinh nhung TRUOT CONG QA (sai noi dung g1 / lech giong g2 / ...) cua cac
cong cu DA HOC trong ttsmulti_vi/en, p5tts2_vi/en, p5tts3_vi/en. Ghep bang DUNG ma cua bo goc (v6.tts_multi.splice: build_segment /
build_whole / reencode / make_entry, cung hat giong) -> cung dang nhan; meta.qa_pass = False, edits[0].qa.fail ghi cong truot.
Ly do: bat DOAN may o FA 0,25 % cua chinh cac cong cu da hoc kieu codec chi ~0,55 (qwen3tts / spark / xtts_v2 tieng Anh) = ngang vieneu chua
thay; du lieu doan TTS that de hoc rat it (moi cong cu 35-270 s). Muc truot cong van la GIONG MAY THAT (chi sai noi dung / giong) -> them
~1 250 muc ma khong can sinh moi. KHONG dung de cham (cac bang cham chi doc bo goc qa_pass = True).
Bo: cong cu de danh cua P0 (lockbox.heldout_engines), ho P5 giu kin (kokoro), vai khac 'train'. id = 'p5tr_' + id goc (tranh trung neu bo goc
sau nay duoc ghep lai voi --keep-failed).
  .venv/bin/python experts/P5/du_lieu/tts_truot.py [--giu-kin kokoro] [--limit N]"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
from v6.data import lockbox as LB  # noqa: E402
from v6.tts_multi import plan as P  # noqa: E402
from v6.tts_multi import qa as Q  # noqa: E402
from v6.tts_multi import splice as SP  # noqa: E402

BO_GOC = ("ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en")
RA = os.path.join(BASE, "data_labels", "v6", "p5_tts_truot")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--giu-kin", default="kokoro"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reencode-p", type=float, default=0.5); ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    held = set(LB.heldout_engines()); giu = set(filter(None, a.giu_kin.split(",")))
    os.makedirs(RA, exist_ok=True); mp = os.path.join(RA, "manifest.json")
    man = SP.load_manifest(mp) if os.path.exists(mp) else []
    have = {m["id"] for m in man}; dem = collections.Counter()
    for s in BO_GOC:
        D = P.set_dirs(s); items = P.read_plan(D["plan"])
        sel_all = json.load(open(os.path.join(D["qa"], "selection.json"), encoding="utf-8"))
        goc = {m["id"] for m in json.load(open(D["manifest"], encoding="utf-8"))}
        stats = P.person_stats([it["host"] for it in items], items[0]["lang"] if items else "vi")
        for it in items:
            eng = str(it["engine"]).lower(); sel = sel_all.get(it["item_id"])
            if f"{it['prefix']}_{it['item_id']}" in goc or not sel or any(v is None for v in sel["parts"].values()) or sel["pass"]:
                continue
            if it.get("role") != "train" or eng in held or eng in giu or str(it.get("family") or "").lower() in giu:
                dem[(s, eng, "bo: de danh / giu kin")] += 1
                continue
            it2 = dict(it, prefix="p5tr_" + it["prefix"]); rid = f"{it2['prefix']}_{it['item_id']}"
            if rid in have:
                dem[(s, eng, "da co")] += 1
                continue
            if a.limit and sum(v for k, v in dem.items() if k[2] == "moi") >= a.limit:
                break
            rng = random.Random(f"{a.seed}|{it['item_id']}")
            try:
                y = Q.load16(it["host"]["wav"]).astype(float)
                if it["op"] == "may_ca_file":
                    out, edit, expected, tricks = SP.build_whole(it, sel, y, stats, rng)
                else:
                    out, edit, expected, tricks = SP.build_segment(it, sel, y, rng)
                if it["tier"] == "ky" and rng.random() < a.reencode_p:
                    out, how = SP.reencode(out, rng); tricks.append(how)
                e = SP.make_entry(it2, out, edit, expected, tricks, sel, RA, extra_meta={"p5_bo_goc": s, "p5_chi_de_hoc": True})
            except Exception as ex:                            # noqa: BLE001 - mot muc hong khong dung ca buoc
                print(f"  bo {it['item_id']}: {type(ex).__name__} {str(ex)[:120]}", flush=True); dem[(s, eng, "loi")] += 1
                continue
            man.append(e); have.add(rid); dem[(s, eng, "moi")] += 1
            if len(man) % 100 == 0:
                SP.save_manifest(mp, man); print(len(man), flush=True)
    SP.save_manifest(mp, man)
    for k in sorted(dem):
        print(*k, dem[k])
    c = collections.Counter((m["meta"]["lang"], m["meta"]["engine"], "ca tep" if m["meta"]["edits"][0].get("kind") != "segment" else "doan") for m in man)
    print("XONG", len(man), "muc ->", mp)
    for k in sorted(c):
        print("  ", *k, c[k])


if __name__ == "__main__":
    main()
