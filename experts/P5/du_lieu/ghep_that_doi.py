# -*- coding: utf-8 -*-
"""P5 · MAU AM DOI CHUNG cho kenh giong may: moi doan may (may_thay / may_chen, role=train) cua ttsmulti_<lang> -> mot tep
SONG SINH: cung host, cung cho cat (edit.cut_host), cung muc che giau (dress: vung / trung_binh / ky = LTAS + bang thong +
vang + room tone), cung xac suat ma hoa lai — nhung doan chen la LOI THAT cua CHINH nguoi do lay tu ban ghi KHAC (khong
phai host, khong phai tep mau giong), do dai gan bang doan may. Nhan 03_ghep_giong_that (ghep_thay / ghep_chen).
Ly do (24/11, E3): hoc doan may ghep vao host VIVOS lam mo hinh hoc duong tat 'doan bi xu ly / lech am sac = may' ->
lam that YouTube (vsasv) bi cham cao. Cap song sinh chi khac nhau o MAY hay NGUOI -> buoc hoc dau vet giong may.
  OMP_NUM_THREADS=4 nice -n 15 .venv/bin/python experts/P5/du_lieu/ghep_that_doi.py --lang vi
Ra: data_labels/v6/p5_ghep_that_doi/manifest.json (+ <kind>/<id>.wav); meta.twin_of = id tep may tuong ung."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
from v6 import common as C  # noqa: E402
from v6.tts_multi import plan as P  # noqa: E402
from v6.tts_multi import qa as Q  # noqa: E402
from v6.tts_multi import splice as S  # noqa: E402

OUT = os.path.join(BASE, "data_labels", "v6", "p5_ghep_that_doi")
SR = S.SR


def donor_span(words: list, dur: float, rng: random.Random) -> tuple[int, int] | None:
    """Day tu lien tiep co do dai gan `dur` nhat (chon ngau nhien trong 3 day gan nhat)."""
    cands = []
    for i in range(len(words)):
        for j in range(i, len(words)):
            d = words[j][2] - words[i][1]
            if d > dur * 1.6:
                break
            cands.append((abs(d - dur), i, j))
    if not cands:
        return None
    cands.sort()
    _, i, j = rng.choice(cands[:3])
    return i, j


def build(it: dict, tts: dict, donors: list, rng: random.Random, reencode_p: float):
    ed = tts["meta"]["edits"][0]
    a, b = ed["cut_host"]
    dur = max(0.3, ed["end"] - ed["start"])
    pool = [h for h in donors if h.get("words") and len(h["words"]) >= 2]
    rng.shuffle(pool)
    for h in pool:
        sp = donor_span(h["words"], dur, rng)
        if sp is None:
            continue
        i, j = sp
        dy = Q.load16(h["wav"]).astype(float)
        ws, we = h["words"][i][1], h["words"][j][2]
        prev_end = h["words"][i - 1][2] if i > 0 else max(0.0, ws - 0.12)
        next_start = h["words"][j + 1][1] if j + 1 < len(h["words"]) else min(len(dy) / SR, we + 0.12)
        t0 = S.quiet_point(dy, max(prev_end, ws - 0.12), ws)
        t1 = S.quiet_point(dy, we, min(next_start, we + 0.12))
        seg = dy[int(t0 * SR):int(t1 * SR)]
        if len(seg) < int(0.2 * SR):
            continue
        y = Q.load16(it["host"]["wav"]).astype(float)
        hw = it["host"]["words"]
        env = S.host_env(y) if it["tier"] == "ky" else {}
        seg, fade, info, tricks = S.dress(seg, y, a, b, it["tier"], hw, rng, env)
        seg, lim = S.limit_peak(seg)
        out, joints = S.eq_join([y[:int(a * SR)], seg, y[int(b * SR):]], fade)
        if it["tier"] == "ky" and rng.random() < reencode_p:
            out, how = S.reencode(out, rng)
            tricks.append(how)
        op = "ghep_chen" if it["op"] == "may_chen" else "ghep_thay"
        donor_words = " ".join(w[0] for w in h["words"][i:j + 1])
        edit = {"level2": "03_ghep_giong_that", "sub": "chen_that" if op == "ghep_chen" else "thay_that", "op": op,
                "kind": "segment", "start": round(joints[0] / SR, 4), "end": round(joints[1] / SR, 4),
                "removed": ed.get("removed", ""), "inserted": donor_words, "donor_file": h["file"],
                "donor_where": "ban_ghi_khac", "donor_cut": [round(t0, 3), round(t1, 3)], "n_words": j - i + 1,
                "fade_ms": fade, "cut_host": [a, b], "tier": it["tier"], **info, **({"ha_dinh_doan_db": lim} if lim else {})}
        return out, edit, tricks
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["vi", "en"], required=True)
    ap.add_argument("--reencode-p", type=float, default=0.5)
    a = ap.parse_args()
    set_name = f"ttsmulti_{a.lang}"
    D = P.set_dirs(set_name, None)
    items = {it["item_id"]: it for it in P.read_plan(D["plan"])}
    man = json.load(open(D["manifest"], encoding="utf-8"))
    by = Q._host_index(list(items.values()), a.lang)
    mp = os.path.join(OUT, "manifest.json")
    out_man = [r for r in (json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else []) if r["meta"]["lang"] != a.lang]
    n = miss = 0
    for r in man:
        ed = r["meta"]["edits"][0]
        if ed["op"] == "may_ca_file" or ed.get("role") == "heldout":
            continue
        iid = r["id"].split("_", 1)[1]
        it = items[iid]
        excl = {it["host"]["file"]} | {x["src_file"] for x in it["refs"]}
        donors = [h for h in by.get(it["host"]["person"], []) if h["file"] not in excl]
        rng = random.Random(f"p5gd|{r['id']}")
        res = build(it, r, donors, rng, a.reencode_p)
        if res is None:
            miss += 1
            continue
        wav, edit, tricks = res
        kind = ("ghep_chen" if edit["op"] == "ghep_chen" else "ghep_thay") + ("" if it["tier"] == "trung_binh" else "_" + it["tier"])
        rid = "p5gd_" + r["id"]
        d = os.path.join(OUT, kind)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, rid + ".wav")
        w, pk = S.finalize_peak(wav, S.edit_region(edit), any(str(t).startswith(("aac", "mp3", "opus")) for t in tricks))
        S.write_pcm16(path, w)
        m = r["meta"]
        hw = it["host"]["words"]
        ca, cb = edit["cut_host"]
        exp = " ".join([x[0] for x in hw if x[2] <= ca + 0.02] + edit["inserted"].split() + [x[0] for x in hw if x[1] >= cb - 0.02])
        meta = {"host_file": m["host_file"], "speaker": m["speaker"], "person": m["person"], "source": m["source"],
                "orig_text": m["orig_text"], "expected_text": exp, "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"],
                "edits": [{**edit, **pk}], "lang": a.lang, "kenh": "goc", "muc_che_giau": it["tier"], "thu_thuat": tricks,
                "so_thao_tac": 1, "twin_of": r["id"], "wp": "P5_doi_chung", **({"group": m["group"]} if m.get("group") else {})}
        out_man.append({"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": C.rel_v4(path), "meta": meta})
        n += 1
    with open(mp, "w", encoding="utf-8") as fo:
        json.dump(out_man, fo, ensure_ascii=False, indent=0)
    print(f"{a.lang}: {n} tep doi chung · thieu nguoi cho {miss} · manifest {len(out_man)}")


if __name__ == "__main__":
    main()
