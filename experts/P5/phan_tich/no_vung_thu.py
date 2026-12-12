# -*- coding: utf-8 -*-
"""P5 · 07/12: chon tham so DIEM NO VUNG (e3_moi/no_vung.py) tren bo P5 - giai ma DUNG nhu thuoc (cat mot nguong, dong 0,4-8 s) tren diem da bien doi.
Nhom duong (R10 = ca hai mep <= 0,5 s · IoU dong tot nhat · bat = co dong de len doan): P5 da hoc vi/en, P5 DOAN DAI vi/en (p5_may_dai), cong cu la.
Nhom am (ty le tep co >= 1 dong): tep that natvi/naten (so tep), song sinh ghep giong that (p5_ghep_that), p5_sua02b, vcmulti. natvi: chi bao cao.
  .venv/bin/python experts/P5/phan_tich/no_vung_thu.py <oof_e6_*.pkl trong e6_l4>"""
import json, os, pickle, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); E6D = os.path.join(os.path.dirname(HERE), "e6_l4"); BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e3_moi"))
import numpy as np
from v6.data import lockbox as LB
from no_vung import mav, no_vung
DT = 0.02; TTS = "03_chen_giong_may"
BO_P5 = ("ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en", "p5_may_dai")
BO_AM = ("p5_ghep_that", "p5_sua02b", "vcmulti")


def dong(s, thr):
    e = np.diff(np.r_[0, (s >= thr).astype(np.int8), 0])
    return [(a * DT, b * DT) for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0]) if 0.4 <= (b - a) * DT <= 8.0]


def iou(x, y):
    i = min(x[1], y[1]) - max(x[0], y[0]); u = max(x[1], y[1]) - min(x[0], y[0]); return max(0.0, i) / u if u > 0 else 0.0


def main():
    oof = sys.argv[1]; it = json.load(open(os.path.join(E6D, oof.replace("oof_", "items_").replace(".pkl", ".json")))); O = pickle.load(open(os.path.join(E6D, oof), "rb"))
    held = set(LB.heldout_engines()); meta = {}
    for s in ("natvi", "naten") + BO_P5 + BO_AM:
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            if e["id"] in it and e["id"] in O:
                meta[e["id"]] = e["meta"]
    P = {i: np.asarray(O[i], np.float32)[:, 0] for i in meta}; Q = {i: mav(p, 25) for i, p in P.items()}
    real = defaultdict(list)
    for i, m in meta.items():
        v = it[i]
        if v["set"] in ("v6natvi", "v6naten") and not m.get("level2") and str(m.get("source")) != "vss":
            real[(v["lang"], v["fold"])].append(i)
    thr = {(lg, f): float(np.quantile([Q[i].max() for (l2, g), x in real.items() if l2 == lg and g != f for i in x], 0.9975)) for lg in ("vi", "en") for f in range(5)}
    seg, am = [], []
    for i, m in meta.items():
        v = it[i]; eds = [e for e in m.get("edits", []) if e.get("level2") == TTS]
        if v["set"] in BO_AM:
            if not eds:
                am.append((i, {"p5_ghep_that": "song sinh that", "p5_sua02b": "sua02b", "vcmulti": "vcmulti"}[v["set"]] + (" ky" if v["set"] == "p5_ghep_that" and (m.get("muc_che_giau") == "ky") else "")))
            continue
        if not eds or any(e.get("kind") == "global" or e.get("start") is None for e in eds):
            continue
        eng = {str(x).lower() for x in LB.engines_of(m)}
        nh = ("natvi (bao cao)" if v["set"] == "v6natvi" else "naten (bao cao)") if v["set"] in ("v6natvi", "v6naten") else "DAI " + v["lang"] if v["set"] == "p5_may_dai" \
            else "la " + "/".join(sorted(eng & held)) + " " + v["lang"] if eng & held else "giu kin " + v["lang"] if not v.get("train", True) else "da hoc " + v["lang"]
        for e in eds:
            seg.append((i, (float(e["start"]), float(e["end"])), nh))
    nhom = sorted({s[2] for s in seg}); nam = sorted({x[1] for x in am})
    cach = [("cu", None)] + [(f"no k{k} L{L}", (k, L, 0)) for k in (5,) for L in (0.2, 0.3)] + [(f"no20 k{k} L{L}", (k, L, 20)) for k in (5, 9) for L in (0.15, 0.2, 0.3, 0.4)]
    print(f"# {oof} · nguong TB vi {np.mean([thr[('vi', f)] for f in range(5)]):.3f} en {np.mean([thr[('en', f)] for f in range(5)]):.3f}\n")
    print("| cach | " + " | ".join(f"{n} ({sum(s[2] == n for s in seg)})" for n in nhom) + " | tep that co dong | " + " | ".join(f"BN {n} ({sum(x[1] == n for x in am)})" for n in nam) + " |")
    print("|---|" + "---|" * (len(nhom) + 1 + len(nam)))
    for ten, ts in cach:
        f = (lambda i: Q[i]) if ts is None else (lambda i: no_vung(P[i], ts[0], ts[1], Q[i], ts[2]))
        dec = {}
        def rows(i):
            if i not in dec:
                dec[i] = dong(f(i), thr[(it[i]["lang"], it[i]["fold"])])
            return dec[i]
        c = defaultdict(lambda: defaultdict(float))
        for i, tr, nh in seg:
            rs = rows(i); c[nh]["n"] += 1; ov = [v for v in (iou(x, tr) for x in rs) if v > 0]
            c[nh]["k10"] += any(abs(x[0] - tr[0]) <= 0.5 and abs(x[1] - tr[1]) <= 0.5 for x in rs)
            if ov:
                c[nh]["n11"] += 1; c[nh]["s11"] += max(ov)
        nr = sum(len(rows(i)) > 0 for x in real.values() for i in x); ca = defaultdict(list)
        for i, nh in am:
            ca[nh].append(len(rows(i)) > 0)
        print(f"| {ten} | " + " | ".join(f"{c[n]['k10'] / max(1, c[n]['n']):.3f} · {c[n]['s11'] / max(1, c[n]['n11']):.3f} · {c[n]['n11'] / max(1, c[n]['n']):.2f}" for n in nhom)
              + f" | {nr} | " + " | ".join(f"{np.mean(ca[n]):.3f}" for n in nam) + " |", flush=True)
    print("\n(o duong: R10 · IoU · bat)")


if __name__ == "__main__":
    main()
