# -*- coding: utf-8 -*-
"""P5 · hieu chinh cong giong nguoi (qa g2_spk) bang doan THAT cung do dai.
spk_z cua qa = (cos(doan, tam <= 6 ban ghi that khac) - median cos LOO cua chinh cac ban ghi do) / MAD — ban ghi that la
CA TEP dai, doan TTS chi ~3-5 s -> embedding doan ngan nhieu hon, z bi keo am du giong dung. Phep do: cat tu CHINH tep host
(that, cung nguoi, khong nam trong tap tam) doan dai bang ung vien TTS cua muc do, cham qua cung refs.speaker -> phan bo z
cua giong THAT o cung do dai. Nguong = phan vi --q cua phan bo nay (theo ngon ngu, theo nhom do dai).
  OMP_NUM_THREADS=4 nice -n 15 .venv/bin/python experts/P5/phan_tich/hieu_chinh_spk.py --set ttsmulti_vi [--n-clip 2]
Ra: <work>/qa/spk_cal.json (z/cos doan that + doan TTS theo nhom do dai, de xuat nguong)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
from v6.tts_multi import plan as P  # noqa: E402
from v6.tts_multi import qa as Q  # noqa: E402

BINS = [(0, 2.5), (2.5, 4.0), (4.0, 6.0), (6.0, 99)]


def bin_of(s: float) -> str:
    for a, b in BINS:
        if a <= s < b:
            return f"{a}-{b}"
    return "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["ttsmulti_vi", "ttsmulti_en"])
    ap.add_argument("--n-clip", type=int, default=2)
    ap.add_argument("--q", type=float, default=10.0, help="phan vi (%%) cua z doan that lam nguong")
    ap.add_argument("--full", action="store_true", help="cham doan that qua MOI cong (qa.score_candidate + qa.gates), "
                    "doan cat theo moc tu, loi = loi host trong doan -> ty le giong that qua tung cong")
    a = ap.parse_args()
    D = P.set_dirs(a.set, None)
    items = P.read_plan(D["plan"])
    lang = Q._lang_of(a.set, items)
    S = Q.Scorers()
    refs = Q.PersonRefs(Q._host_index(items, lang), S, lang, os.path.join(D["qa"], "person_refs.json"))
    # do dai ung vien TTS theo muc (lay tu qa/<may>.jsonl)
    tts = {}
    for f in glob.glob(os.path.join(D["qa"], "*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("spk_basis") == "ban_ghi_khac" and r.get("spk_z") is not None:
                tts.setdefault(r["item_id"], []).append((r["seconds"], r["spk_z"], r["spk_cos"], r["params"]["engine"]))
    rng = random.Random(0)
    if a.full:
        return full(a, D, items, lang, S, refs, tts, rng)
    real, seen = [], set()
    for it in items:
        h = it["host"]
        if not it.get("clone", True) or it["item_id"] not in tts:
            continue
        exclude = {h["file"]} | {r["src_file"] for r in it["refs"]}
        if not refs.genuine(h["person"], exclude) or len(refs.genuine(h["person"], exclude)) < 3:
            continue
        key = (h["file"], round(np.median([t[0] for t in tts[it["item_id"]]]), 1))
        if key in seen:
            continue
        seen.add(key)
        y = Q.load16(h["wav"])
        T = len(y) / Q.SR
        for _ in range(a.n_clip):
            d = min(rng.choice(tts[it["item_id"]])[0], T)
            s0 = rng.uniform(0, max(0.0, T - d))
            seg = y[int(s0 * Q.SR):int((s0 + d) * Q.SR)]
            sp = refs.speaker(h["person"], exclude, S.embed(seg))
            if sp["spk_z"] is not None:
                real.append({"sec": round(d, 2), "z": sp["spk_z"], "cos": sp["spk_cos"], "person": h["person"]})
        if len(real) % 100 < a.n_clip:
            print(f"{len(real)} doan that", flush=True)
    refs.save()
    out = {"set": a.set, "q": a.q, "gate_now": Q.GATES["spk_z_min"], "bins": {}}
    allt = [t for v in tts.values() for t in v]
    for b in [f"{x}-{y}" for x, y in BINS] + ["all"]:
        R = [r["z"] for r in real if b == "all" or bin_of(r["sec"]) == b]
        if len(R) < 20:
            continue
        thr = float(np.percentile(R, a.q))
        row = {"n_real": len(R), "real_z_p5_10_50": np.percentile(R, [5, 10, 50]).round(2).tolist(),
               "real_pass_now": round(float(np.mean(np.array(R) >= Q.GATES["spk_z_min"])), 3), "thr": round(thr, 2),
               "tts_pass": {}}
        for e in sorted({t[3] for t in allt}):
            Z = [t[1] for t in allt if t[3] == e and (b == "all" or bin_of(t[0]) == b)]
            if Z:
                row["tts_pass"][e] = [len(Z), round(float(np.mean(np.array(Z) >= Q.GATES["spk_z_min"])), 3),
                                      round(float(np.mean(np.array(Z) >= thr)), 3)]
        out["bins"][b] = row
        print(b, json.dumps(row, ensure_ascii=False), flush=True)
    out["real"] = real
    Q._atomic_json(os.path.join(D["qa"], "spk_cal.json"), out)


def full(a, D, items, lang, S, refs, tts, rng) -> None:
    import soundfile as sf
    from collections import Counter
    stats = P.person_stats([h for hs in refs.by_person.values() for h in hs], lang)
    prior = Q._prior(refs)
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"hc_{os.getpid()}.wav")
    fail, n, rows, seen = Counter(), 0, [], set()
    for it in items:
        h = it["host"]
        ws = h.get("words") or []
        if not it.get("clone", True) or it["item_id"] not in tts or len(ws) < 4 or h["file"] in seen:
            continue
        seen.add(h["file"])
        exclude = {h["file"]} | {r["src_file"] for r in it["refs"]}
        y = Q.load16(h["wav"])
        d = rng.choice(tts[it["item_id"]])[0]
        i0 = rng.randrange(len(ws))
        j = i0
        while j + 1 < len(ws) and ws[j][2] - ws[i0][1] < d:
            j += 1
        s0, s1 = max(0.0, ws[i0][1] - 0.1), min(len(y) / Q.SR, ws[j][2] + 0.1)
        sf.write(tmp, y[int(s0 * Q.SR):int(s1 * Q.SR)], Q.SR)
        text = " ".join(w[0] for w in ws[i0:j + 1])
        r = Q.score_candidate(tmp, text, lang, S, refs, h["person"], exclude, stats.get(h["person"], {}).get("syll_dur", 0.22),
                              refs.file_info(h)["ovr"], prior, None, host_file=h["file"])
        g = Q.gates(r, lang, True)
        n += 1
        for k, v in g.items():
            fail[k] += int(not v)
        rows.append({"sec": r["seconds"], "gates": g, "pros_z": r["prosody_z"], "pros_zmax": r["pros_zmax"],
                     "cer": r["cer"], "dur_ratio": r["dur_ratio"], "sig": r["dnsmos_sig"], "max_sil": r["max_sil"]})
        if n % 50 == 0:
            print(n, {k: round(v / n, 3) for k, v in fail.items()}, flush=True)
    allp = sum(all(r["gates"].values()) for r in rows)
    out = {"set": a.set, "n": n, "fail_rate": {k: round(v / max(1, n), 3) for k, v in fail.items()},
           "pass_all": round(allp / max(1, n), 3), "rows": rows}
    print("XONG", json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    Q._atomic_json(os.path.join(D["qa"], "gate_cal_real.json"), out)


if __name__ == "__main__":
    main()
