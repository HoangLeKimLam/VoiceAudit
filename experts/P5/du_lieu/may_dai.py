# -*- coding: utf-8 -*-
"""P5 · 07/12: bo `p5_may_dai` = doan GIONG MAY DAI (1,8-4,5 s, co ngat nghi tu nhien) chen / thay vao tep that.
Ly do (07/12): doan may trong natvi dai TB 2,3 s (max 4,5), 23-74 % co ngat nghi ben trong; doan may cua bo P5 dai ~1 s, 5-10 % co ngat ->
Req 10 / 11 tren natvi (0,71-0,74 / 0,79-0,82) thap hon han bo P5 (92 % doan bat duoc dung mep), va bo P5 khong co thuoc do cho doan dai.
Cach lam (KHONG sinh TTS moi): voi moi muc doan may da co (may_thay / may_chen trong ttsmulti / p5tts2 / p5tts3; cong cu DA HOC), lay CUNG tep
nen, CUNG vi tri cat (edits.cut_host), CUNG cach mac ao / noi (v6.tts_multi.splice), nhung doan chen la mot KHUC DAI cat tu mot tep MAY CA TEP
cua CHINH nguoi do (uu tien cung cong cu; gom ca tep may ca tep truot cong QA trong p5_tts_truot - van la giong may). Khuc cat bat dau o dau
mot cum tieng noi, hai mep ve diem im nhat (nhu ghep_that.cat_that) -> giu nguyen cac cho ngat ben trong.
Nhan = 03_chen_giong_may (kind segment); engine = cong cu cua tep cho. id = 'p5md_' + id muc doan goc. Khong dung cong cu de danh / ho giu kin / lockbox.
  .venv/bin/python experts/P5/du_lieu/may_dai.py [--giu-kin kokoro] [--limit N]"""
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
from v6.data import lockbox as LB  # noqa: E402
from v6.tts_multi import plan as P  # noqa: E402
from v6.tts_multi import qa as Q  # noqa: E402
from v6.tts_multi import splice as SP  # noqa: E402

SR = 16000
BO_GOC = ("ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en")
BO_CHO = BO_GOC + ("p5_tts_truot",)
TEN = "p5_may_dai"
RA = os.path.join(BASE, "data_labels", "v6", TEN)
V4 = os.path.join(BASE, "data_labels", "realistic_v4")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--giu-kin", default="kokoro"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reencode-p", type=float, default=0.5); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dai", default="1.8,4.5")
    a = ap.parse_args(); d0, d1 = [float(x) for x in a.dai.split(",")]
    held = set(LB.heldout_engines()); giu = set(filter(None, a.giu_kin.split(",")))
    EJ = json.load(open(os.path.join(BASE, "v6", "tts_multi", "engines.json"), encoding="utf-8"))
    HO = {k.lower(): v.get("family") for k, v in EJ.items() if isinstance(v, dict) and not k.startswith("_")}

    def cam(m: dict) -> bool:
        eng = {str(n).lower() for n in LB.engines_of(m)}
        return bool(eng & held or eng & giu or any(HO.get(n) in giu for n in eng) or m.get("lockbox") or LB.heldout_role(m))
    cho = collections.defaultdict(list)                           # (nguoi, ngon ngu) -> [(id, cong cu, wav, muc che giau, bo)]
    for s in BO_CHO:
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]; ed = m["edits"][0]
            if ed.get("level2") != "03_chen_giong_may" or ed.get("kind") == "segment" or cam(m):
                continue
            cho[(m.get("person"), m.get("lang"))].append((e["id"], str(m.get("engine")).lower(), os.path.join(V4, e["wav"]), m.get("muc_che_giau"), s))
    os.makedirs(RA, exist_ok=True); mp = os.path.join(RA, "manifest.json")
    man = SP.load_manifest(mp) if os.path.exists(mp) else []
    have = {m["id"] for m in man}; dem = collections.Counter(); dung = collections.Counter(m["meta"]["engine"] for m in man)
    da_co = {(m["meta"]["host_file"], tuple(m["meta"]["edits"][0]["cut_host"])) for m in man}
    for s in BO_GOC:
        D = P.set_dirs(s); items = {f"{it['prefix']}_{it['item_id']}": it for it in P.read_plan(D["plan"])}
        for g in json.load(open(D["manifest"], encoding="utf-8")):
            it = items.get(g["id"]); gm = g["meta"]; ge = gm["edits"][0]
            if it is None or ge.get("kind") != "segment" or it["op"] not in ("may_thay", "may_chen") or not ge.get("cut_host"):
                continue
            if it.get("role") != "train" or cam(gm):
                dem[(s, "bo: de danh / giu kin / lockbox")] += 1
                continue
            h, tier = it["host"], it["tier"]; khoa = (h["file"], tuple(ge["cut_host"])); rid = "p5md_" + g["id"]
            if rid in have or khoa in da_co:
                dem[(s, "da co / trung vi tri")] += 1
                continue
            ung = cho.get((gm.get("person"), gm.get("lang")), [])
            if not ung:
                dem[(s, "bo: nguoi nay khong co tep may ca tep")] += 1
                continue
            if a.limit and sum(v for k, v in dem.items() if k[1] == "moi") >= a.limit:
                break
            rng = random.Random(f"{a.seed}|md|{it['item_id']}"); eng0 = str(it["engine"]).lower()
            # uu tien: cung cong cu voi muc goc -> khong phai muc 'ky' (da qua ma hoa lai) -> cong cu it duoc dung nhat
            ung = sorted(ung, key=lambda u: (u[1] != eng0, u[3] == "ky", dung[u[1]], rng.random()))
            try:
                y = Q.load16(h["wav"]).astype(float); dur = rng.uniform(d0, d1)
                seg = cut = src = None
                for u in ung[:4]:
                    if not os.path.exists(u[2]):
                        continue
                    seg, cut = cat_that(Q.load16(u[2]).astype(float), dur, rng)
                    if seg is not None and len(seg) >= int(1.5 * SR):
                        src = u
                        break
                    seg = None
                if seg is None:
                    dem[(s, "bo: tep may ca tep qua ngan")] += 1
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
                edit = {"level2": "03_chen_giong_may", "sub": ge.get("sub"), "op": ge.get("op"), "kind": "segment",
                        "start": round(joints[0] / SR, 4), "end": round(joints[1] / SR, 4), "removed": ge.get("removed", ""), "inserted": "",
                        "engine": src[1], "role": "train", "clone": ge.get("clone"), "donor_file": src[0], "donor_set": src[4], "donor_cut": cut,
                        "fade_ms": fade, "cut_host": [round(aa, 4), round(bb, 4)], "tier": tier, **info}
                kind = it["op"] + ("" if tier == "trung_binh" else f"_{tier}")
                d = os.path.join(RA, kind); os.makedirs(d, exist_ok=True); path = os.path.join(d, rid + ".wav")
                w, pk = SP.finalize_peak(out, SP.edit_region(edit), any(str(t).startswith("tay_") for t in tricks))
                SP.write_pcm16(path, w); edit.update(pk)
                ws = [x[0] for x in h["words"]]; e0 = it["edit"]
                meta = {"host_file": h["file"], "speaker": h["cluster"], "person": h["person"], "source": h["source"],
                        "orig_text": h.get("ref") if h.get("extra") else h.get("text"),
                        "expected_text": " ".join(ws[:int(e0["k"])] + ["<doan may dai>"] + ws[int(e0["m"]) + 1:]),
                        "level1": ["03_ghep_chen"], "level2": ["03_chen_giong_may"], "edits": [edit], "lang": it["lang"], "kenh": "goc",
                        "fold": int(it["fold"]), "person_fold": int(it["person_fold"]), "muc_che_giau": tier, "thu_thuat": tricks, "so_thao_tac": 1,
                        "engine": src[1], "engine_role": "train", "engine_family": HO.get(src[1]), "qa_pass": None,
                        "p5_doan_goc": g["id"], "p5_bo_goc": s, "p5_tep_cho": src[0], "sinh": "experts/P5/du_lieu/may_dai.py (07/12)",
                        **({"host_info": h["info"]} if h.get("info") else {}), **SP.host_extra_meta(h)}
                SP.mark_lockbox(rid, meta, TEN)
                e = {"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": SP.C.rel_v4(path), "meta": meta}
            except Exception as ex:                            # noqa: BLE001 - mot muc hong khong dung ca buoc
                print(f"  bo {g['id']}: {type(ex).__name__} {str(ex)[:140]}", flush=True); dem[(s, "loi")] += 1
                continue
            man.append(e); have.add(rid); da_co.add(khoa); dem[(s, "moi")] += 1; dung[src[1]] += 1
            if len(man) % 100 == 0:
                SP.save_manifest(mp, man); print(len(man), flush=True)
    SP.save_manifest(mp, man)
    for k in sorted(dem):
        print(*k, dem[k])
    c = collections.Counter((m["meta"]["lang"], m["meta"]["engine"]) for m in man)
    print("XONG", len(man), "muc ->", mp, "· lockbox", sum(bool(m["meta"].get("lockbox")) for m in man))
    for k in sorted(c):
        print("  ", *k, c[k])
    dd = [m["meta"]["edits"][0]["end"] - m["meta"]["edits"][0]["start"] for m in man]
    if dd:
        print(f"   do dai doan may: trung vi {np.median(dd):.2f} s · min {min(dd):.2f} · max {max(dd):.2f} · theo muc: {dict(collections.Counter(m['meta']['muc_che_giau'] for m in man))}")


if __name__ == "__main__":
    main()
