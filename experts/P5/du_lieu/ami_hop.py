# -*- coding: utf-8 -*-
"""P5 · PHU DU LIEU tu HOP THAT AMI (diarizers-community/ami test, CC BY 4.0; data/ami_hf/hop/<hop>.{ihm,sdm}.wav + turns.json):
tep DAI (3 nhom: 20-60 s / 1-3 phut / 3-10 phut) · HOI THOAI 2-4 nguoi · HAI KENH (hai micro mot canh / kenh im / giong het).
Moi cua so hop that -> cac bien the:
  that       : nguyen ban (01)                                   - mau am dai, nhieu nguoi
  may        : CHEN (o khoang lang giua luot >= 0,4 s) hoac THAY (mot luot 1-5 s khong chong cua nguoi X) bang GIONG MAY nhai X
               (giong mau = doan host cua X o BUOI HOP KHAC; cau = loi X noi o buoi khac, 4-14 tu) - sinh tren GPU (buoc gen)
  ghep_that  : chen loi THAT cua X lay tu buoi khac vao cung cho (Req 6, 03_ghep_giong_that)
Fold: cua so co may / ghep -> fold cua X (nguoi bi nhai / nguoi cho loi); cua so that -> fold nguoi noi nhieu nhat.
GIOI HAN (ghi trong bao cao): giong that cua nguoi khac trong cung buoi hop co the da xuat hien khi hoc o fold khac.
  .venv/bin/python experts/P5/du_lieu/ami_hop.py ke_hoach      -> data_labels/v6/p5_ami_hop/_work/{plan.jsonl, jobs/<may>.jsonl, refs/}
  .venv/bin/python experts/P5/du_lieu/ami_hop.py dung          -> ghep sau khi co ung vien (cand/<may>/) -> manifest.json"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
from v6 import common as C  # noqa: E402
from v6.boundary import detect as D  # noqa: E402

HOP = os.path.join(BASE, "data", "ami_hf", "hop")
SET = "p5_ami_hop"
OUT = os.path.join(BASE, "data_labels", "v6", SET)
W = os.path.join(OUT, "_work")
SR = 16000
GROUPS = {"ngan": (20, 60), "vua": (60, 180), "dai": (180, 600)}
PER_GROUP = 3                       # cua so / nhom do dai / buoi hop
ENG_TRAIN = ["f5_en", "xtts_v2"]    # sinh tren Kaggle (k_f5 / k_xtts)
N_CAND = 2


def hosts_en() -> dict:
    by = collections.defaultdict(list)
    for l in open(os.path.join(BASE, "data", "natural_v6", "hosts_en", "hosts.jsonl"), encoding="utf-8"):
        h = json.loads(l)
        if h["source"] == "ami":
            h["meeting"] = h["cluster"].split(":")[1]
            h["wav"] = os.path.join(BASE, "data", "natural_v6", "hosts_en", "ami", h["file"] + ".wav")
            h["text"] = (h.get("ref") or h["text"]).lower()          # loi CHUAN cua AMI (khong dung ban ASR co loi)
            by[h["person"].split(":")[1]].append(h)
    return by


def turns(m: str) -> list[tuple[float, float, str]]:
    t = json.load(open(os.path.join(HOP, m + ".turns.json")))
    return sorted(zip(t["start"], t["end"], t["spk"]))


def windows(m: str, dur: float, rng: random.Random) -> list[dict]:
    T = turns(m)
    out = []
    for g, (lo, hi) in GROUPS.items():
        for _ in range(PER_GROUP):
            L = rng.uniform(lo, min(hi, dur - 1))
            s = rng.uniform(0, max(0.0, dur - L))
            tt = [x for x in T if x[0] >= s and x[1] <= s + L]
            spk = collections.Counter()
            for a, b, p in tt:
                spk[p] += b - a
            if len(spk) < 2:
                continue
            out.append({"meeting": m, "group": g, "start": round(s, 2), "end": round(s + L, 2), "turns": tt,
                        "speakers": sorted(spk), "main": spk.most_common(1)[0][0]})
    return out


def pick_edit(w: dict, op: str, rng: random.Random):
    """Chon cho sua: chen = khoang lang >= 0,4 s giua hai luot (khong ai noi); thay = luot 1-5 s khong chong."""
    T = w["turns"]
    if op == "chen":
        gaps = []
        for (a1, b1, p1), (a2, b2, p2) in zip(T, T[1:]):
            g0, g1 = max(b1, max([x[1] for x in T if x[0] < a2] or [b1])), a2
            if g1 - g0 >= 0.4:
                gaps.append((g0, g1, p1 if rng.random() < 0.5 else p2))
        if not gaps:
            return None
        g0, g1, who = rng.choice(gaps)
        return {"at": round((g0 + g1) / 2, 3), "who": who}
    cand = []
    for a, b, p in T:
        if 1.0 <= b - a <= 5.0 and not any(x is not None and x[2] != p and x[0] < b and x[1] > a for x in T):
            cand.append((a, b, p))
    if not cand:
        return None
    a, b, p = rng.choice(cand)
    return {"cut": [round(a, 3), round(b, 3)], "who": p}


def ke_hoach() -> None:
    rng = random.Random(2711)
    H = hosts_en()
    os.makedirs(os.path.join(W, "jobs"), exist_ok=True)
    os.makedirs(os.path.join(W, "refs"), exist_ok=True)
    plan, jobs = [], collections.defaultdict(list)
    k = 0
    for wavp in sorted(glob.glob(os.path.join(HOP, "*.ihm.wav"))):
        m = os.path.basename(wavp).split(".")[0]
        dur = sf.info(wavp).duration
        for w in windows(m, dur, rng):
            k += 1
            wid = f"p5ah_{m}_{w['group']}_{k:04d}"
            item = {"item_id": wid, **{x: w[x] for x in ("meeting", "group", "start", "end", "speakers", "main")},
                    "turns": [list(x) for x in w["turns"]], "mic": rng.choice(["ihm", "sdm"]),
                    "hai_kenh": rng.choice([None, None, "hai_micro_mot_canh", "kenh_im", "giong_het"])}
            op = rng.choice(["chen", "thay"])
            e = pick_edit(w, op, rng)
            if e and e["who"] in H:
                X = e["who"]
                others = [h for h in H[X] if h["meeting"] != m]
                refs = [h for h in others if 3.0 <= float(h["dur"]) <= 10.0]
                texts = [h for h in others if 4 <= len(h["text"].split()) <= 14]
                if refs and texts:
                    ref, tx = rng.choice(refs), rng.choice(texts)
                    eng = ENG_TRAIN[k % len(ENG_TRAIN)]
                    item["edit"] = {"op": "may_" + op, **e, "engine": eng, "ref_file": ref["file"], "text": tx["text"],
                                    "text_src": tx["file"], "donor": rng.choice([h for h in others if h["file"] != ref["file"]] or others)["file"]}
                    jobs[eng].append({"job_id": f"{wid}_{eng}", "text": tx["text"], "lang": "en", "ref_wav": ref["wav"],
                                      "ref_text": ref["text"], "seed": rng.randrange(10 ** 6), "n_candidates": N_CAND})
            plan.append(item)
    with open(os.path.join(W, "plan.jsonl"), "w", encoding="utf-8") as fo:
        for it in plan:
            fo.write(json.dumps(it, ensure_ascii=False) + "\n")
    for eng, J in jobs.items():
        with open(os.path.join(W, "jobs", f"{eng}.jsonl"), "w", encoding="utf-8") as fo:
            for j in J:
                fo.write(json.dumps(j, ensure_ascii=False) + "\n")
    c = collections.Counter(it["group"] for it in plan)
    print(f"{len(plan)} cua so {dict(c)} · co sua may {sum('edit' in it for it in plan)} · viec sinh {dict((e, len(J)) for e, J in jobs.items())}"
          f" · hai kenh {collections.Counter(it['hai_kenh'] for it in plan)}")


CER_MAX, COS_MIN = 0.30, 0.60
TIERS = ("vung", "trung_binh", "ky")


def chon_ung_vien(job_id: str, eng: str, text: str, ref_wav: str, S) -> tuple[str, dict] | None:
    """QA gon: CER (ASR) <= CER_MAX va cos giong (resemblyzer) voi doan mau >= COS_MIN; chon CER thap roi cos cao."""
    from v6.tts_multi import plan as P
    from v6.tts_multi import qa as Q
    d = os.path.join(W, "cand", eng)
    fs = sorted(glob.glob(os.path.join(d, job_id + "_c*.wav")))
    if not fs:
        return None
    e_ref = S.embed(Q.load16(ref_wav).astype(np.float32))
    best = None
    for f in fs:
        y = Q.load16(f).astype(np.float32)
        if len(y) < 0.5 * 16000 or not np.isfinite(y).all() or np.abs(y).max() < 1e-4:   # ung vien hong (NaN / rong)
            continue
        from v6.tts_multi import splice as Sp
        if len(Sp.trim_silence(y.astype(float))) > 5.5 * 16000:    # doan may <= 5 s (+ le)
            continue
        hyp, _ = S.asr(y, "en", text)
        c = Q.cer(P.norm_text(text, "en"), P.norm_text(hyp, "en"))
        e = S.embed(y)
        cos = float(np.dot(e, e_ref) / (np.linalg.norm(e) * np.linalg.norm(e_ref) + 1e-9))
        r = {"wav": f, "cer": round(c, 3), "cos": round(cos, 3), "asr": hyp}
        if c <= CER_MAX and cos >= COS_MIN and (best is None or (c, -cos) < (best[1]["cer"], -best[1]["cos"])):
            best = (f, r)
    return best


def load_mic(m: str, mic: str, a: float, b: float) -> np.ndarray:
    y, _ = sf.read(os.path.join(HOP, f"{m}.{mic}.wav"), start=int(a * SR), frames=int((b - a) * SR), dtype="float32")
    return y.astype(float)


def chen(y: np.ndarray, seg: np.ndarray, a: float, b: float, tier: str, rng: random.Random):
    """Chen / thay doan seg vao y o [a, b] (s, tuong doi; a == b la chen) -> (y moi, [start, end], info, tricks)."""
    from v6.tts_multi import splice as Sp
    ctx = y[max(0, int((a - 5) * SR)):int((b + 5) * SR)]
    env = Sp.host_env(ctx) if tier == "ky" else {}
    seg2, fade, info, tricks = Sp.dress(seg, y, a, b, tier, None, rng, env)
    seg2, _ = Sp.limit_peak(seg2)
    out, joints = Sp.eq_join([y[:int(a * SR)], seg2, y[int(b * SR):]], fade)
    return out, [round(joints[0] / SR, 3), round(joints[1] / SR, 3)], info, tricks


def dung() -> None:
    from v6.tts_multi import qa as Q
    from v6.tts_multi import splice as Sp
    S = Q.Scorers()
    H = {h["file"]: h for hs in hosts_en().values() for h in hs}
    plan = [json.loads(l) for l in open(os.path.join(W, "plan.jsonl"), encoding="utf-8")]
    man, n_ok, n_bo = [], 0, 0
    for it in plan:
        rng = random.Random("p5ah|" + it["item_id"])
        m, s0, s1, mic = it["meeting"], it["start"], it["end"], it["mic"]
        y = load_mic(m, mic, s0, s1)
        base = {"source": "ami", "lang": "en", "hop": m, "cua_so": [s0, s1], "mic": mic, "nhom_do_dai": it["group"],
                "speakers": ["ami:" + x for x in it["speakers"]], "so_nguoi": len(it["speakers"]), "kenh": "goc",
                "wp": "P5_phu_hop_ami", "license": "CC BY 4.0 (AMI Meeting Corpus, diarizers-community/ami)"}
        variants = [("that", None, None)]
        e = it.get("edit")
        if e:
            who = "ami:" + e["who"]
            a, b = ((e["at"], e["at"]) if "at" in e else tuple(e["cut"]))
            a, b = a - s0, b - s0
            tier = rng.choice(TIERS)
            pick = chon_ung_vien(f"{it['item_id']}_{e['engine']}", e["engine"], e["text"], H[e["ref_file"]]["wav"], S)
            if pick:
                variants.append(("may", pick, (a, b, tier, who)))
                n_ok += 1
            else:
                n_bo += 1
            dn = H.get(e["donor"])
            if dn and float(dn["dur"]) > 5.0:           # doan chen <= 5 s: doi sang doan khac (buoi khac) cua cung nguoi
                pool = sorted((h for h in H.values() if h["person"] == who and h["meeting"] != m and 1.0 <= float(h["dur"]) <= 5.0),
                              key=lambda h: h["file"])
                dn = random.Random("p5ahd|" + it["item_id"]).choice(pool) if pool else None
            if dn:
                variants.append(("ghep", dn, (a, b, tier, who)))
        for kind, src, arg in variants:
            meta = dict(base)
            if kind == "that":
                out, edits = y, []
                meta.update(person="ami:" + it["main"], speaker="ami:" + it["main"], level1=["01_nguyen_ban"], level2=[])
                k = "hop_that"
            else:
                a, b, tier, who = arg
                op = ("chen" if a == b else "thay")
                if kind == "may":
                    seg = Sp.trim_silence(Q.load16(src[0]).astype(float))
                else:
                    seg = Sp.trim_silence(Q.load16(src["wav"]).astype(float))
                out, (st, en), info, tricks = chen(y, seg, a, b, tier, rng)
                if kind == "may":
                    ed = {"level2": "03_chen_giong_may", "kind": "segment", "op": "may_" + op,
                          "sub": "chen_them" if op == "chen" else "thay_the", "start": st, "end": en, "inserted": e["text"],
                          "engine": e["engine"], "tts": e["engine"], "role": "train", "ref_person": who, "ref_file": e["ref_file"],
                          "tier": tier, "qa": {k2: src[1][k2] for k2 in ("cer", "cos")}, **info}
                    meta.update(level1=["03_ghep_chen"], level2=["03_chen_giong_may"])
                else:
                    ed = {"level2": "03_ghep_giong_that", "kind": "segment", "op": "ghep_" + op,
                          "sub": "chen_that" if op == "chen" else "thay_that", "start": st, "end": en, "inserted": src["text"],
                          "donor_file": src["file"], "donor_where": "buoi_hop_khac", "tier": tier, **info}
                    meta.update(level1=["03_ghep_chen"], level2=["03_ghep_giong_that"])
                edits = [ed]
                meta.update(person=who, speaker=who, muc_che_giau=tier, thu_thuat=tricks)
                k = f"hop_{ed['op']}"
            meta["edits"] = edits
            rid = f"{it['item_id']}_{kind}"
            two = it.get("hai_kenh")
            if two:
                if two == "kenh_im":
                    w2 = np.stack([out, np.zeros_like(out)], 1)
                elif two == "giong_het":
                    w2 = np.stack([out, out], 1)
                else:                                   # hai micro mot canh: kenh 2 = micro kia, cung chinh sua, cung moc
                    other = "sdm" if mic == "ihm" else "ihm"
                    y2 = load_mic(m, other, s0, s1)
                    if kind == "that":
                        o2 = y2
                    else:
                        o2, _, _, _ = chen(y2, seg, a, b, "ky", random.Random("p5ah2|" + rid))
                    n = min(len(out), len(o2)); w2 = np.stack([out[:n], o2[:n]], 1)
                meta["hai_kenh"] = two
                k += "_2k"
            else:
                w2 = out
            d = os.path.join(OUT, k); os.makedirs(d, exist_ok=True)
            path = os.path.join(d, rid + ".wav")
            pk = float(np.abs(w2).max()) or 1.0
            sf.write(path, (w2 / pk * 0.97 if pk > 0.97 else w2).astype(np.float32), SR, subtype="PCM_16")
            Sp.mark_lockbox(rid, meta, SET)
            man.append({"id": rid, "kind": k, "cfg": "goc", "src": rid, "wav": C.rel_v4(path), "meta": meta})
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fo:
        json.dump(man, fo, ensure_ascii=False, indent=0)
    print(f"{len(man)} tep · may dat QA {n_ok} · bo {n_bo} · {collections.Counter(x['kind'] for x in man)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["ke_hoach", "dung"])
    a = ap.parse_args()
    if a.buoc == "ke_hoach":
        ke_hoach()
    else:
        dung()


if __name__ == "__main__":
    main()
