# -*- coding: utf-8 -*-
"""P5 · 07/12: bo AM BAN KHO `p5_ghep_that` = SONG SINH GIONG THAT cua cac doan may (may_thay / may_chen) trong ttsmulti_vi/en, p5tts2_vi/en,
p5tts3_vi/en: CUNG tep nen, CUNG vi tri cat (edits.cut_host), CUNG cach mac ao / noi (v6.tts_multi.splice: dress, limit_peak, eq_join, reencode),
chi khac la doan chen la GIONG THAT cua chinh nguoi do lay tu ban ghi khac (clip tham chieu `refs` cua muc ke hoach - cai ma TTS dung de nhai giong).
Nhan = 03_ghep_giong_that (ghep giong that la viec cua P4; voi dau giong may cua P5 day la AM BAN - Req 6: ghep that khong duoc goi la may).
Ly do (07/12): dong 'may mot doan' sai cua dau giong may nam DUNG CHO SUA cua tep ghep giong that / nhieu cuc bo / doi giong cuc bo (dinh 0,45-0,8);
diem tuong phan (e3_moi/tuong_phan.py) tang bat cong cu la nhung natvi 8a tut 0,95 -> 0,80 vi cac dong nay. Bo cua P5 chua co am ban ghep giong
that nao (chi natvi cua P0) -> khong chon duoc tham so tren bo P5 va mo hinh co the dang dua vao VET GHEP thay vi CHAT GIONG MAY.
Song sinh -> mo hinh buoc phai phan biet bang chat giong. Vua de HOC (them vao P5_E6_THEM_BO) vua de CHAM bao nham (cham_bo_moi.py).
Chi lay muc cua cong cu DA HOC (bo cong cu de danh cua P0 va ho giu kin cua P5); moi (tep nen, vi tri) mot muc. id = 'p5gt_' + id muc may.
  .venv/bin/python experts/P5/du_lieu/ghep_that.py [--giu-kin kokoro] [--limit N]"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

from v6.data import lockbox as LB  # noqa: E402
from v6.tts_multi import plan as P  # noqa: E402
from v6.tts_multi import qa as Q  # noqa: E402
from v6.tts_multi import splice as SP  # noqa: E402

SR = 16000
BO_GOC = ("ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en")
TEN = "p5_ghep_that"
RA = os.path.join(BASE, "data_labels", "v6", TEN)


def cat_that(ref: np.ndarray, dur: float, rng: random.Random):
    """Cat mot doan tieng noi that dai ~dur tu clip tham chieu: bat dau o dau mot cum tieng noi, hai mep ve diem im nhat (+-0,12 s).
    Clip ngan hon dur -> lay ca phan co tieng noi (>= 0,4 s va >= 60 % dur), khong thi None."""
    b = Q.energy_bursts(np.asarray(ref, np.float32))
    if not b:
        return None, None
    L = len(ref) / SR
    on = [s for s, _ in b if s + dur <= b[-1][1] + 0.05]
    if on:
        t0 = rng.choice(on); t1 = t0 + dur
        t0 = SP.quiet_point(ref, max(0.0, t0 - 0.12), t0 + 0.02); t1 = SP.quiet_point(ref, t1 - 0.02, min(L, t1 + 0.12))
    else:
        t0, t1 = max(0.0, b[0][0] - 0.03), min(L, b[-1][1] + 0.03)
        if t1 - t0 < max(0.4, 0.6 * dur):
            return None, None
    seg = np.asarray(ref[int(t0 * SR):int(t1 * SR)], float)
    return (seg, [round(t0, 3), round(t1, 3)]) if len(seg) >= int(0.4 * SR) else (None, None)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--giu-kin", default="kokoro"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reencode-p", type=float, default=0.5); ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    held = set(LB.heldout_engines()); giu = set(filter(None, a.giu_kin.split(",")))
    os.makedirs(RA, exist_ok=True); mp = os.path.join(RA, "manifest.json")
    man = SP.load_manifest(mp) if os.path.exists(mp) else []
    have = {m["id"] for m in man}; dem = collections.Counter()
    da_co = {(m["meta"]["host_file"], tuple(m["meta"]["edits"][0]["cut_host"])) for m in man}
    for s in BO_GOC:
        D = P.set_dirs(s); items = {f"{it['prefix']}_{it['item_id']}": it for it in P.read_plan(D["plan"])}
        for g in json.load(open(D["manifest"], encoding="utf-8")):
            it = items.get(g["id"]); ge = g["meta"]["edits"][0]
            if it is None or ge.get("kind") != "segment" or it["op"] not in ("may_thay", "may_chen") or not ge.get("cut_host"):
                continue
            eng = str(it["engine"]).lower()
            if it.get("role") != "train" or eng in held or eng in giu or str(it.get("family") or "").lower() in giu or g["meta"].get("lockbox"):
                dem[(s, "bo: de danh / giu kin / lockbox")] += 1
                continue
            h, tier = it["host"], it["tier"]; khoa = (h["file"], tuple(ge["cut_host"])); rid = "p5gt_" + g["id"]
            if rid in have or khoa in da_co:
                dem[(s, "da co / trung vi tri")] += 1
                continue
            if a.limit and sum(v for k, v in dem.items() if k[1] == "moi") >= a.limit:
                break
            rng = random.Random(f"{a.seed}|gt|{it['item_id']}")
            try:
                y = Q.load16(h["wav"]).astype(float); dur = float(ge["end"]) - float(ge["start"])
                seg = cut = ref = None
                for r in it["refs"]:                                   # clip that cua CHINH nguoi do, tu ban ghi khac tep nen
                    if r.get("src_cluster") not in (h["cluster"], h["person"]) or r.get("src_file") == h["file"] or not os.path.exists(r["wav"]):
                        continue
                    seg, cut = cat_that(Q.load16(r["wav"]).astype(float), dur, rng)
                    if seg is not None:
                        ref = r
                        break
                if seg is None:
                    dem[(s, "bo: khong co clip that du dai")] += 1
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
                chen = it["op"] == "may_chen"
                edit = {"level2": "03_ghep_giong_that", "sub": "chen_that" if chen else "thay_that", "op": "ghep_chen" if chen else "ghep_thay",
                        "kind": "segment", "start": round(joints[0] / SR, 4), "end": round(joints[1] / SR, 4), "removed": ge.get("removed", ""),
                        "inserted": "", "donor_file": ref.get("src_file"), "donor_where": ref.get("stratum"), "donor_ref_id": ref.get("ref_id"),
                        "donor_cut": cut, "n_words": ge.get("n_words"), "fade_ms": fade, "cut_host": [round(aa, 4), round(bb, 4)], "tier": tier, **info}
                kind = ("ghep_chen" if chen else "ghep_thay") + ("" if tier == "trung_binh" else f"_{tier}")
                d = os.path.join(RA, kind); os.makedirs(d, exist_ok=True); path = os.path.join(d, rid + ".wav")
                w, pk = SP.finalize_peak(out, SP.edit_region(edit), any(str(t).startswith("tay_") for t in tricks))
                SP.write_pcm16(path, w); edit.update(pk)
                ws = [x[0] for x in h["words"]]; e0 = it["edit"]
                meta = {"host_file": h["file"], "speaker": h["cluster"], "person": h["person"], "source": h["source"],
                        "orig_text": h.get("ref") if h.get("extra") else h.get("text"),
                        "expected_text": " ".join(ws[:int(e0["k"])] + ["<doan giong that>"] + ws[int(e0["m"]) + 1:]),
                        "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "edits": [edit], "lang": it["lang"], "kenh": "goc",
                        "fold": int(it["fold"]), "person_fold": int(it["person_fold"]), "muc_che_giau": tier, "thu_thuat": tricks, "so_thao_tac": 1,
                        "p5_song_sinh_may": g["id"], "p5_bo_goc": s, "sinh": "experts/P5/du_lieu/ghep_that.py (07/12)",
                        **({"host_info": h["info"]} if h.get("info") else {}), **SP.host_extra_meta(h)}
                SP.mark_lockbox(rid, meta, TEN)
                e = {"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": SP.C.rel_v4(path), "meta": meta}
            except Exception as ex:                            # noqa: BLE001 - mot muc hong khong dung ca buoc
                print(f"  bo {g['id']}: {type(ex).__name__} {str(ex)[:140]}", flush=True); dem[(s, "loi")] += 1
                continue
            man.append(e); have.add(rid); da_co.add(khoa); dem[(s, "moi")] += 1
            if len(man) % 100 == 0:
                SP.save_manifest(mp, man); print(len(man), flush=True)
    SP.save_manifest(mp, man)
    for k in sorted(dem):
        print(*k, dem[k])
    c = collections.Counter((m["meta"]["lang"], m["kind"]) for m in man)
    print("XONG", len(man), "muc ->", mp, "· lockbox", sum(bool(m["meta"].get("lockbox")) for m in man))
    for k in sorted(c):
        print("  ", *k, c[k])
    dd = [m["meta"]["edits"][0]["end"] - m["meta"]["edits"][0]["start"] for m in man]
    if dd:
        print(f"   do dai doan chen: trung vi {np.median(dd):.2f} s · min {min(dd):.2f} · max {max(dd):.2f}")


if __name__ == "__main__":
    main()
