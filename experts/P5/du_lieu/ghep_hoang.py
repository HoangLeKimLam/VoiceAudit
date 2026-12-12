# -*- coding: utf-8 -*-
"""P5 · 07/12: bo AM BAN KHO `p5_ghep_hoang` = SONG SINH GIONG THAT cua bo `p5_may_hoang` (doan may tren nen ngoai doi, may_hoang.py):
CUNG tep nen (vox / ami / edacc), CUNG vi tri cat, CUNG muc che giau / cach mac ao (v6.tts_multi.splice), chi khac la khuc chen la GIONG THAT
cua CHINH nguoi mau ma khuc may da nhai (clip tham chieu `refs` cua muc ke hoach cua tep may cho) -> cung giong, cung nen, chi khac may / that.
Ly do: doan may cua p5_may_hoang la giong KHAC nguoi cua tep nen -> mo hinh co the hoc 'doi nguoi noi = may'. Song sinh buoc phai phan biet bang
chat giong may (nhu p5_ghep_that da lam cho muc 'ky': bao nham 0,35 -> 0,14). Nhan = 03_ghep_giong_that (viec cua P4; voi dau may cua P5 la AM BAN,
Req 6: ghep that khong duoc goi la may). Vua de HOC (P5_E6_THEM_BO) vua de CHAM bao nham tren nen ngoai doi. id = 'p5gh_<tep nen>'.
  .venv/bin/python experts/P5/du_lieu/ghep_hoang.py [--limit N]"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

from ghep_that import cat_that  # noqa: E402
from v6.tts_multi import plan as P  # noqa: E402
from v6.tts_multi import qa as Q  # noqa: E402
from v6.tts_multi import splice as SP  # noqa: E402

SR = 16000
GOC = "p5_may_hoang"
TEN = "p5_ghep_hoang"
RA = os.path.join(BASE, "data_labels", "v6", TEN)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reencode-p", type=float, default=0.5); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--lan", type=int, default=1, help=">= 2: song sinh cua bo p5_may_hoang<lan> -> bo p5_ghep_hoang<lan>, id p5gh<lan>_<tep nen>")
    a = ap.parse_args()
    global GOC, TEN, RA
    if a.lan >= 2:
        GOC = f"p5_may_hoang{a.lan}"; TEN = f"p5_ghep_hoang{a.lan}"; RA = os.path.join(BASE, "data_labels", "v6", TEN)
    tien_to = "p5gh_" if a.lan == 1 else f"p5gh{a.lan}_"; hat = f"{a.seed}|gh" if a.lan == 1 else f"{a.seed}|gh{a.lan}"
    os.makedirs(RA, exist_ok=True); mp = os.path.join(RA, "manifest.json")
    man = SP.load_manifest(mp) if os.path.exists(mp) else []
    have = {m["id"] for m in man}; dem = collections.Counter()
    goc = json.load(open(os.path.join(BASE, "data_labels", "v6", GOC, "manifest.json"), encoding="utf-8"))
    ke_hoach = {}                                                  # bo -> {id muc: muc ke hoach}
    hosts = {}
    for lang in ("vi", "en"):
        for h in P.load_hosts(lang, sources=("vox",) if lang == "vi" else ("ami", "edacc")):
            hosts[h["file"]] = h
    for g in goc:
        gm = g["meta"]; ge = gm["edits"][0]; rid = tien_to + gm["host_file"]
        if rid in have:
            continue
        if a.limit and dem["moi"] >= a.limit:
            break
        s = ge["donor_set"]
        if s not in ke_hoach:
            ke_hoach[s] = {f"{it['prefix']}_{it['item_id']}": it for it in P.read_plan(P.set_dirs(s)["plan"])}
        it = ke_hoach[s].get(ge["donor_file"]); h = hosts.get(gm["host_file"])
        if it is None or h is None:
            dem["bo: thieu muc ke hoach / tep nen"] += 1
            continue
        tier = gm["muc_che_giau"]; rng = random.Random(f"{hat}|{gm['host_file']}")
        try:
            y = Q.load16(h["wav"]).astype(float); dur = float(ge["end"]) - float(ge["start"])
            seg = cut = ref = None
            dh = it.get("host") or {}; nguoi = {dh.get("cluster"), dh.get("person"), ge.get("donor_person")} - {None}
            ung = [r for r in it.get("refs", []) if r.get("src_cluster") in nguoi]      # clip THAT cua CHINH nguoi cho (cung fold voi tep nen)
            if dh.get("wav"):                                      # du phong: ban ghi that goc cua nguoi cho (muc ke hoach nhai nguoi khac)
                ung.append({"wav": dh["wav"], "src_file": dh.get("file"), "stratum": "tep_goc_nguoi_cho", "ref_id": None})
            for r in ung:
                if not os.path.exists(r["wav"]):
                    continue
                seg, cut = cat_that(Q.load16(r["wav"]).astype(float), dur, rng)
                if seg is not None:
                    ref = r
                    break
            if seg is None:
                dem["bo: khong co clip that du dai"] += 1
                continue
            aa, bb = float(ge["cut_host"][0]), float(ge["cut_host"][1])
            env = SP.host_env(y) if tier == "ky" else {}
            seg, fade, info, tricks = SP.dress(seg, y, aa, bb, tier, h["words"], rng, env)
            seg, lim_db = SP.limit_peak(seg)
            if lim_db:
                info["ha_dinh_doan_db"] = lim_db
            out, joints = SP.eq_join([y[:int(aa * SR)], seg, y[int(bb * SR):]], fade)
            if tier == "ky" and rng.random() < a.reencode_p:
                out, how = SP.reencode(out, rng); tricks.append(how)
            chen = ge["op"] == "may_chen"
            edit = {"level2": "03_ghep_giong_that", "sub": "chen_that" if chen else "thay_that", "op": "ghep_chen" if chen else "ghep_thay",
                    "kind": "segment", "start": round(joints[0] / SR, 4), "end": round(joints[1] / SR, 4), "removed": ge.get("removed", ""),
                    "inserted": "", "donor_file": ref.get("src_file"), "donor_where": ref.get("stratum"), "donor_ref_id": ref.get("ref_id"),
                    "donor_cut": cut, "donor_person": ge.get("donor_person"), "fade_ms": fade, "cut_host": [round(aa, 4), round(bb, 4)], "tier": tier, **info}
            kind = ("ghep_chen" if chen else "ghep_thay") + ("" if tier == "trung_binh" else f"_{tier}")
            d = os.path.join(RA, kind); os.makedirs(d, exist_ok=True); path = os.path.join(d, rid + ".wav")
            w, pk = SP.finalize_peak(out, SP.edit_region(edit), any(str(t).startswith("tay_") for t in tricks))
            SP.write_pcm16(path, w); edit.update(pk)
            meta = {"host_file": h["file"], "speaker": h["cluster"], "person": h["person"], "source": h["source"],
                    "orig_text": gm.get("orig_text"), "expected_text": str(gm.get("expected_text", "")).replace("<doan may khac giong>", "<doan giong that khac nguoi>"),
                    "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "edits": [edit], "lang": gm["lang"], "kenh": "goc",
                    "fold": int(gm["fold"]), "person_fold": int(gm["person_fold"]), "muc_che_giau": tier, "thu_thuat": tricks, "so_thao_tac": 1,
                    "giong_khac_nguoi": True, "p5_song_sinh_may": g["id"], "p5_bo_goc": GOC, "sinh": "experts/P5/du_lieu/ghep_hoang.py (07/12)",
                    **({"host_info": h["info"]} if h.get("info") else {}), **SP.host_extra_meta(h)}
            SP.mark_lockbox(rid, meta, TEN)
            e = {"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": SP.C.rel_v4(path), "meta": meta}
        except Exception as ex:                                # noqa: BLE001 - mot muc hong khong dung ca buoc
            print(f"  bo {g['id']}: {type(ex).__name__} {str(ex)[:140]}", flush=True); dem["loi"] += 1
            continue
        man.append(e); have.add(rid); dem["moi"] += 1
        if len(man) % 100 == 0:
            SP.save_manifest(mp, man); print(len(man), flush=True)
    SP.save_manifest(mp, man)
    for k in sorted(dem):
        print(k, dem[k])
    c = collections.Counter((m["meta"]["source"], m["meta"]["muc_che_giau"]) for m in man)
    print("XONG", len(man), "muc ->", mp, "· lockbox", sum(bool(m["meta"].get("lockbox")) for m in man))
    for k in sorted(c):
        print("  ", *k, c[k])
    dd = [m["meta"]["edits"][0]["end"] - m["meta"]["edits"][0]["start"] for m in man]
    if dd:
        print(f"   do dai doan chen: trung vi {np.median(dd):.2f} s · min {min(dd):.2f} · max {max(dd):.2f}")


if __name__ == "__main__":
    main()
