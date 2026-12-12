# -*- coding: utf-8 -*-
"""P5 · 07/12: bo `p5_may_hoang` = doan GIONG MAY chen / thay vao tep that NGOAI DOI (vox tieng Viet; ami / edacc tieng Anh).
Ly do (do 07/12 tren ban tron 14 luot, FA 0,25 %): ty le bat doan may cua chinh cong cu DA HOC phu thuoc NEN chu khong phai do dai -
  vi: nen VIVOS (doc sach) 0,93 (n = 424)  ·  nen vox (YouTube) 0,48 (n = 48; ca doan dai p5_may_dai 0,48, n = 40)
  en: nen voxp 0,83 (n = 348)  ·  ami 0,66 (n = 38)  ·  edacc 0,47 (n = 17)
va tap hoc chi co ~50 muc doan may tren nen vox, ~55 tren ami / edacc (ke hoach TTS bi gioi han boi so NGUOI duoc phep nhai: vox 17 nguoi).
Thuoc natvi / naten (noi tinh Req) lai toan nen ngoai doi (vox / celeb / vsasv; ami / edacc / voxp).
Cach lam (KHONG sinh TTS moi, KHONG nhai them ai): lay tep that trong kho host (data/natural_v6: vox · ami · edacc) CHUA dung trong natvi / naten
va cac bo P5; chen / thay mot KHUC cat tu tep MAY CA TEP da qua cong QA cua cong cu DA HOC (ttsmulti / p5tts2 / p5tts3) co nguoi mau CUNG FOLD
voi nguoi cua tep nen (giu nguyen tach fold theo nguoi) - giong may KHAC nguoi cua tep nen (bac 'khac giong', nhu cong cu giong co dinh).
Vi tri cat theo moc tu cua tep nen (thay cum tu k..m / chen o khoang lang), mac ao / noi / ma hoa lai bang DUNG ma v6.tts_multi.splice.
Khuc may: 50 % ngan 0,5-1,5 s, 50 % dai 1,8-4,2 s (giu cho ngat nghi ben trong). Nhan = 03_chen_giong_may (kind segment); id = 'p5mh_<tep nen>'.
Khong dung: cong cu de danh / ho giu kin / lockbox lam khuc may; nguon celeb (quyet dinh 2 chua cho); tep nen cua natvi / naten.
  .venv/bin/python experts/P5/du_lieu/may_hoang.py [--toi-da vox=600,ami=300,edacc=300] [--limit N]"""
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
BO_CHO = ("ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en")       # khuc may: chi muc DA QUA cong QA
BO_DA_DUNG = ("natvi", "naten") + BO_CHO + ("p5_may_dai", "p5_ghep_that", "p5_tts_truot", "p5_xu_ly", "p5tts4_en")
NGUON = {"vox": "vi", "ami": "en", "edacc": "en"}
TEN = "p5_may_hoang"
RA = os.path.join(BASE, "data_labels", "v6", TEN)
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
EDGE_S = 0.5


def vi_tri(h: dict, y: np.ndarray, op: str, tier: str, rng: random.Random):
    """Chon cho cat tren tep nen theo moc tu -> (a, b, k, m) giay / chi so tu; None neu khong co cho hop le."""
    ws, dur = h["words"], len(y) / SR; n = len(ws)
    if op == "may_chen":
        js = [j for j in range(2, n - 1) if EDGE_S <= ws[j - 1][2] and ws[j][1] <= dur - EDGE_S]
        ps = [j for j in js if P._is_pause(h, ws, j)]
        js = ps or js
        if not js:
            return None
        j = rng.choice(js)
        a = SP.quiet_point(y, ws[j - 1][2], ws[j][1]) if tier != "vung" else (ws[j - 1][2] + ws[j][1]) / 2
        return a, a, j, j - 1
    dich = rng.uniform(0.3, max(0.35, min(2.5, 0.35 * dur)))
    for _ in range(30):
        k = rng.randrange(1, max(2, n - 2)); m = k
        while m + 1 < n - 1 and ws[m][2] - ws[k][1] < dich:
            m += 1
        if ws[k][1] < EDGE_S or ws[m][2] > dur - EDGE_S or ws[m][2] - ws[k][1] > 0.5 * dur or m + 1 >= n:
            continue
        if tier != "vung":
            a = SP.quiet_point(y, ws[k - 1][2], ws[k][1]); b = SP.quiet_point(y, ws[m][2], ws[m + 1][1])
        else:
            a = (ws[k - 1][2] + ws[k][1]) / 2; b = (ws[m][2] + ws[m + 1][1]) / 2
        if b - a >= 0.15:
            return a, b, k, m
    return None


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--giu-kin", default="kokoro"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reencode-p", type=float, default=0.5); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--toi-da", default="vox=600,ami=300,edacc=300"); ap.add_argument("--nguoi-toi-da", type=float, default=0.12, help="moi nguoi <= ty le nay cua han muc nguon")
    ap.add_argument("--lan", type=int, default=1, help=">= 2: dung LAI cac tep nen cua bo p5_may_hoang (lan 1) voi cho cat / khuc may / cong cu KHAC -> bo p5_may_hoang<lan>, id p5mh<lan>_<tep nen>")
    a = ap.parse_args(); han = {k: int(v) for k, v in (x.split("=") for x in a.toi_da.split(","))}
    global TEN, RA
    lan1 = {}                                                     # tep nen -> cho cat [a, b] cua cac lan truoc (lan nay phai cach >= 1 s)
    if a.lan >= 2:
        for q in range(1, a.lan):
            for e in json.load(open(os.path.join(BASE, "data_labels", "v6", "p5_may_hoang" + ("" if q == 1 else str(q)), "manifest.json"), encoding="utf-8")):
                lan1.setdefault(e["meta"]["host_file"], []).append(e["meta"]["edits"][0]["cut_host"])
        TEN = f"p5_may_hoang{a.lan}"; RA = os.path.join(BASE, "data_labels", "v6", TEN)
    tien_to = "p5mh_" if a.lan == 1 else f"p5mh{a.lan}_"; hat = f"{a.seed}|mh" if a.lan == 1 else f"{a.seed}|mh{a.lan}"
    held = set(LB.heldout_engines()); giu = set(filter(None, a.giu_kin.split(",")))
    EJ = json.load(open(os.path.join(BASE, "v6", "tts_multi", "engines.json"), encoding="utf-8"))
    HO = {k.lower(): v.get("family") for k, v in EJ.items() if isinstance(v, dict) and not k.startswith("_")}

    def cam(m: dict) -> bool:
        eng = {str(n).lower() for n in LB.engines_of(m)}
        return bool(eng & held or eng & giu or any(HO.get(n) in giu for n in eng) or m.get("lockbox") or LB.heldout_role(m))
    cho = collections.defaultdict(list)                           # (ngon ngu, fold nguoi) -> [(id, cong cu, wav, bo, nguoi, muc che giau)]
    for s in BO_CHO:
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]; ed = m["edits"][0]
            if ed.get("level2") != "03_chen_giong_may" or ed.get("kind") == "segment" or cam(m) or m.get("qa_pass") is False or not m.get("person"):
                continue
            cho[(m.get("lang"), P.person_fold(m["person"]))].append((e["id"], str(m.get("engine")).lower(), os.path.join(V4, e["wav"]), s, m["person"], m.get("muc_che_giau")))
    da_dung = set()
    for s in BO_DA_DUNG:
        mp = os.path.join(BASE, "data_labels", "v6", s, "manifest.json")
        if os.path.exists(mp):
            da_dung |= {e["meta"].get("host_file") for e in json.load(open(mp, encoding="utf-8"))}
    os.makedirs(RA, exist_ok=True); mp = os.path.join(RA, "manifest.json")
    man = SP.load_manifest(mp) if os.path.exists(mp) else []
    have = {m["id"] for m in man}; dem = collections.Counter(); dung = collections.Counter(m["meta"]["engine"] for m in man)
    theo_nguon = collections.Counter(m["meta"]["source"] for m in man); theo_nguoi = collections.Counter(m["meta"]["person"] for m in man)
    for src, lang in NGUON.items():
        hosts = [h for h in P.load_hosts(lang, sources=(src,)) if h["file"] not in da_dung and h.get("words") and len(h["words"]) >= 6 and 4.0 <= float(h["dur"]) <= 25.0
                 and (a.lan == 1 or h["file"] in lan1)]
        random.Random(f"{hat}|{src}").shuffle(hosts)
        cap = max(2, int(a.nguoi_toi_da * han.get(src, 0)))
        for h in hosts:
            if theo_nguon[src] >= han.get(src, 0) or (a.limit and sum(v for k, v in dem.items() if k[1] == "moi") >= a.limit):
                break
            rid = tien_to + h["file"]
            if rid in have:
                continue
            if theo_nguoi[h["person"]] >= cap:
                dem[(src, "bo: nguoi da du han muc")] += 1
                continue
            fo = P.person_fold(h["person"]); ung = cho.get((lang, fo), [])
            if not ung:
                dem[(src, "bo: fold nay khong co tep may ca tep")] += 1
                continue
            rng = random.Random(f"{hat}|{h['file']}")
            op = "may_thay" if rng.random() < 0.5 else "may_chen"; tier = rng.choice(P.TIERS)
            dur = rng.uniform(0.5, 1.5) if rng.random() < 0.5 else rng.uniform(1.8, 4.2)
            try:
                y = Q.load16(h["wav"]).astype(float)
                vt = vi_tri(h, y, op, tier, rng)
                for _ in range(12):                                # lan >= 2: cho cat phai cach cho cat cac lan truoc >= 1 s
                    if vt is None or all(vt[1] + 1.0 <= c[0] or vt[0] >= c[1] + 1.0 for c in lan1.get(h["file"], [])):
                        break
                    vt = vi_tri(h, y, op, tier, rng)
                else:
                    vt = None
                if vt is None:
                    dem[(src, "bo: khong co cho cat hop le")] += 1
                    continue
                aa, bb, k, m_ = vt
                ung = sorted(ung, key=lambda u: (dung[u[1]], u[5] == "ky", rng.random()))   # cong cu it duoc dung nhat truoc; tranh tep cho muc 'ky' (da ma hoa lai)
                seg = cut = src_u = None
                for u in ung[:5]:
                    if not os.path.exists(u[2]):
                        continue
                    seg, cut = cat_that(Q.load16(u[2]).astype(float), dur, rng)
                    if seg is not None:
                        src_u = u
                        break
                if seg is None:
                    dem[(src, "bo: tep may ca tep qua ngan")] += 1
                    continue
                ws = h["words"]
                env = SP.host_env(y) if tier == "ky" else {}
                seg, fade, info, tricks = SP.dress(seg, y, aa, bb, tier, ws, rng, env)
                seg, lim_db = SP.limit_peak(seg)
                if lim_db:
                    info["ha_dinh_doan_db"] = lim_db
                out, joints = SP.eq_join([y[:int(aa * SR)], seg, y[int(bb * SR):]], fade)
                if tier == "ky" and rng.random() < a.reencode_p:
                    out, how = SP.reencode(out, rng); tricks.append(how)
                removed = " ".join(w[0] for w in ws[k:m_ + 1]) if op == "may_thay" else ""
                edit = {"level2": "03_chen_giong_may", "sub": "chen_them" if op == "may_chen" else "thay_the", "op": op, "kind": "segment",
                        "start": round(joints[0] / SR, 4), "end": round(joints[1] / SR, 4), "removed": removed, "inserted": "",
                        "engine": src_u[1], "role": "train", "clone": False, "donor_file": src_u[0], "donor_set": src_u[3], "donor_cut": cut,
                        "donor_person": src_u[4], "fade_ms": fade, "cut_host": [round(aa, 4), round(bb, 4)], "tier": tier, **info}
                kind = op + ("" if tier == "trung_binh" else f"_{tier}")
                d = os.path.join(RA, kind); os.makedirs(d, exist_ok=True); path = os.path.join(d, rid + ".wav")
                w, pk = SP.finalize_peak(out, SP.edit_region(edit), any(str(t).startswith("tay_") for t in tricks))
                SP.write_pcm16(path, w); edit.update(pk)
                wl = [x[0] for x in ws]
                meta = {"host_file": h["file"], "speaker": h["cluster"], "person": h["person"], "source": h["source"],
                        "orig_text": h.get("ref") if h.get("extra") else h.get("text"),
                        "expected_text": " ".join(wl[:k] + ["<doan may khac giong>"] + wl[m_ + 1:]),
                        "level1": ["03_ghep_chen"], "level2": ["03_chen_giong_may"], "edits": [edit], "lang": lang, "kenh": "goc",
                        "fold": int(fo), "person_fold": int(fo), "muc_che_giau": tier, "thu_thuat": tricks, "so_thao_tac": 1,
                        "engine": src_u[1], "engine_role": "train", "engine_family": HO.get(src_u[1]), "qa_pass": None,
                        "giong_khac_nguoi": True, "p5_tep_cho": src_u[0], "p5_nguoi_cho": src_u[4], "sinh": "experts/P5/du_lieu/may_hoang.py (07/12)" + ("" if a.lan == 1 else f" --lan {a.lan}"),
                        **({"host_info": h["info"]} if h.get("info") else {}), **SP.host_extra_meta(h)}
                SP.mark_lockbox(rid, meta, TEN)
                e = {"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": SP.C.rel_v4(path), "meta": meta}
            except Exception as ex:                            # noqa: BLE001 - mot muc hong khong dung ca buoc
                print(f"  bo {h['file']}: {type(ex).__name__} {str(ex)[:140]}", flush=True); dem[(src, "loi")] += 1
                continue
            man.append(e); have.add(rid); dem[(src, "moi")] += 1; dung[src_u[1]] += 1; theo_nguon[src] += 1; theo_nguoi[h["person"]] += 1
            if len(man) % 100 == 0:
                SP.save_manifest(mp, man); print(len(man), flush=True)
    SP.save_manifest(mp, man)
    for k in sorted(dem):
        print(*k, dem[k])
    c = collections.Counter((m["meta"]["source"], m["meta"]["engine"]) for m in man)
    print("XONG", len(man), "muc ->", mp, "· lockbox", sum(bool(m["meta"].get("lockbox")) for m in man),
          "· nguoi", len({m["meta"]["person"] for m in man}), "· theo nguon", dict(collections.Counter(m["meta"]["source"] for m in man)))
    for k in sorted(c):
        print("  ", *k, c[k])
    dd = [m["meta"]["edits"][0]["end"] - m["meta"]["edits"][0]["start"] for m in man]
    if dd:
        print(f"   do dai doan may: trung vi {np.median(dd):.2f} s · min {min(dd):.2f} · max {max(dd):.2f} · >= 1,8 s: {np.mean(np.array(dd) >= 1.8):.2f} · "
              f"theo muc: {dict(collections.Counter(m['meta']['muc_che_giau'] for m in man))} · theo thao tac: {dict(collections.Counter(m['meta']['edits'][0]['op'] for m in man))}")


if __name__ == "__main__":
    main()
