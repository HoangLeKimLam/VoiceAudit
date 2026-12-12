# -*- coding: utf-8 -*-
"""P5 · 07/12: MEP DOAN giong may (Req 10 = hai mep lech <= 500 ms, Req 11 = IoU) - thu giai ma HAI NGUONG (hysteresis).
Ly do: thuoc (fusion.decode_regions) cat doan = khung lien tuc co diem lam muot 25 khung >= nguong FA 0,25 %. Nguong cao + trung binh truot
0,5 s -> mep doan bi co vao / doan bi cat doi; Req 10 natvi chi 0,68-0,77 (dich 0,78).
Cach thu: PHAT HIEN nhu cu (dinh diem lam muot 25 khung >= nguong FA), nhung MEP lay o cho diem lam muot NGAN (k2 khung) cat muc thap L,
noi khe < G khung. Cung so tep that bi bao (FA khong doi vi dinh phat hien khong doi).
Chon tren BO CUA P5 (doan may cua cong cu da hoc, cham kieu OOF); natvi / naten chi in de bao cao.
  .venv/bin/python experts/P5/phan_tich/mep_doan.py <oof_e6_*.pkl trong e6_l4> [--fa 0.0025]"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); E6D = os.path.join(os.path.dirname(HERE), "e6_l4")
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

from v6.data import lockbox as LB  # noqa: E402

DT = 0.02
BO_P5 = ("ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en", "p5_may_dai")   # 07/12: p5_may_dai = doan may DAI 1,8-4,5 s (du_lieu/may_dai.py)


def mav(p, k):
    return np.convolve(p, np.ones(k) / k, mode="same") if k > 1 and len(p) >= k else p


def vung(mask):
    e = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(e == 1)[0], np.where(e == -1)[0]))


def giai_cu(p, thr):
    q = mav(p, 25)
    return [(a * DT, b * DT) for a, b in vung(q >= thr) if 0.4 <= (b - a) * DT <= 8.0]


def giai_2nguong(p, thr, k2, L, G):
    """Dinh: q25 >= thr. Mep: vung r_k2 >= L (noi khe < G khung) chua dinh do; khong co vung nao chua dinh -> giu vung cu."""
    q = mav(p, 25); r = mav(p, k2); out = []
    cand = vung(r >= L)
    if G > 0 and cand:
        g = [list(cand[0])]
        for a, b in cand[1:]:
            if a - g[-1][1] < G:
                g[-1][1] = b
            else:
                g.append([a, b])
        cand = [tuple(x) for x in g]
    for a, b in vung(q >= thr):
        hit = [(c, d) for c, d in cand if c < b and d > a]
        if hit:
            a2, b2 = min(c for c, _ in hit), max(d for _, d in hit)
        else:
            a2, b2 = a, b
        if not out or (a2, b2) != out[-1]:
            out.append((a2, b2))
    return [(a * DT, b * DT) for a, b in out if 0.4 <= (b - a) * DT <= 8.0]


def dong(q, G):
    """Dong hinh thai muc xam (gian roi co, cua so G khung): lap cho LOM hep hon G khung len bang dinh thap hon o hai ben; khong day mep ngoai."""
    from scipy.ndimage import grey_closing
    return grey_closing(q, size=G) if G > 1 and len(q) >= G else q


def giai_dong(p, thr, G, L=None, k2=9):
    """Lap lom G khung tren diem lam muot 25 khung roi cat nguong; L != None -> mep lay o muc thap L cua diem lam muot ngan (k2) da dong."""
    q = dong(mav(p, 25), G)
    if L is None:
        return [(a * DT, b * DT) for a, b in vung(q >= thr) if 0.4 <= (b - a) * DT <= 8.0]
    r = dong(mav(p, k2), G); out = []; cand = vung(r >= L)
    for a, b in vung(q >= thr):
        hit = [(c, d) for c, d in cand if c < b and d > a]
        a2, b2 = (min(c for c, _ in hit), max(d for _, d in hit)) if hit else (a, b)
        if not out or (a2, b2) != out[-1]:
            out.append((a2, b2))
    return [(a * DT, b * DT) for a, b in out if 0.4 <= (b - a) * DT <= 8.0]


def iou(x, y):
    i = min(x[1], y[1]) - max(x[0], y[0]); u = max(x[1], y[1]) - min(x[0], y[0])
    return max(0.0, i) / u if u > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("oof"); ap.add_argument("--fa", type=float, default=0.0025); ap.add_argument("--im", action="store_true")
    a = ap.parse_args()
    it = json.load(open(os.path.join(E6D, a.oof.replace("oof_", "items_").replace(".pkl", ".json"))))
    O = pickle.load(open(os.path.join(E6D, a.oof), "rb"))
    held = set(LB.heldout_engines()); meta = {}
    for s in ("natvi", "naten") + BO_P5:
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            if e["id"] in it and e["id"] in O:
                meta[e["id"]] = e["meta"]
    P = {i: np.asarray(O[i], np.float32)[:, 0] for i in meta}
    real = defaultdict(list)
    for i, m in meta.items():
        v = it[i]
        if v["set"] in ("v6natvi", "v6naten") and not m.get("level2") and str(m.get("source")) != "vss":
            real[(v["lang"], v["fold"])].append(i)
    thr = {(lg, f): float(np.quantile([mav(P[i], 25).max() for (l2, g), x in real.items() if l2 == lg and g != f for i in x], 1 - a.fa))
           for lg in ("vi", "en") for f in range(5)}
    print(f"# {a.oof} · nguong FA {a.fa}: vi {np.mean([thr[('vi', f)] for f in range(5)]):.3f} · en {np.mean([thr[('en', f)] for f in range(5)]):.3f}")
    # doan may that: (id, (start, end), nhom)
    seg = []
    for i, m in meta.items():
        eds = [e for e in m.get("edits", []) if e.get("level2") == "03_chen_giong_may"]
        if not eds or any(e.get("kind") == "global" or e.get("start") is None for e in eds):
            continue
        v = it[i]; eng = {str(x).lower() for x in LB.engines_of(m)}
        if v["set"] in ("v6natvi", "v6naten"):
            nh = v["set"] + " (bao cao)"
        elif v["set"] == "p5_may_dai":
            nh = "P5 · DOAN DAI " + v["lang"]
        elif eng & held:
            nh = "P5 · de danh " + "/".join(sorted(eng & held)) + " " + v["lang"]
        elif not v.get("train", True):
            nh = "P5 · giu kin " + v["lang"]
        else:
            nh = "P5 · da hoc " + v["lang"]
        for e in eds:
            seg.append((i, (float(e["start"]), float(e["end"])), nh))
    cach = {"cu (q25 >= nguong)": lambda p, t: giai_cu(p, t)}
    cach["2 nguong k5 L0.3 G0"] = lambda p, t: giai_2nguong(p, t, 5, 0.3, 0)
    for G in (15, 25, 40, 50, 75, 100):
        cach[f"dong G{G}"] = (lambda p, t, G=G: giai_dong(p, t, G))
    for G in (25, 50, 75):
        for L in (0.2, 0.3, 0.4):
            cach[f"dong G{G} + mep L{L}"] = (lambda p, t, G=G, L=L: giai_dong(p, t, G, L))
    nhom = sorted({s[2] for s in seg}); R = {}

    def chay(ten, f, P, thr):
        c = defaultdict(lambda: defaultdict(float)); dec = {}
        for i, tr, nh in seg:
            if i not in dec:
                dec[i] = f(P[i], thr[(it[i]["lang"], it[i]["fold"])])
            rows = dec[i]; c[nh]["n"] += 1
            ov = [iou(x, tr) for x in rows]; ov = [v for v in ov if v > 0]
            c[nh]["k10"] += any(abs(x[0] - tr[0]) <= 0.5 and abs(x[1] - tr[1]) <= 0.5 for x in rows)
            if ov:
                c[nh]["n11"] += 1; c[nh]["s11"] += max(ov)
        # so dong tren tep that (kiem FA + so dong)
        nr = sum(len(f(P[i], thr[(lg, fo)])) > 0 for (lg, fo), x in real.items() for i in x)
        nd = sum(len(v) for v in dec.values())
        R[ten] = (c, nr, nd)
    for ten, f in cach.items():
        chay(ten, f, P, thr)
    if a.im:                                                       # 07/12: noi diem tho qua khung IM LANG (e3_moi/im_lang.py) roi giai ma nhu cu; nguong tinh lai tren diem da noi
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e3_moi"))
        import im_lang as IM
        C = IM.tai(); thieu = sum(i not in C for i in P)
        for g in (25, 50, 100):
            P2 = {i: (IM.noi(P[i], IM.cua(C, i, len(P[i])), g) if i in C else P[i]) for i in P}
            thr2 = {(lg, f): float(np.quantile([mav(P2[i], 25).max() for (l2, gg), x in real.items() if l2 == lg and gg != f for i in x], 1 - a.fa))
                    for lg in ("vi", "en") for f in range(5)}
            chay(f"noi im lang <= {g * 0.02:.1f} s (nguong vi {np.mean([thr2[('vi', f)] for f in range(5)]):.3f} en {np.mean([thr2[('en', f)] for f in range(5)]):.3f}; thieu mat na {thieu})",
                 lambda p, t: giai_cu(p, t), P2, thr2)
    print("\n| cach giai ma | " + " | ".join(f"{n} (n={int(R['cu (q25 >= nguong)'][0][n]['n'])})" for n in nhom) + " | tep that co dong | so dong tren tep co doan may |")
    print("|---|" + "---|" * (len(nhom) + 2))
    for ten, (c, nr, nd) in R.items():
        print(f"| {ten} | " + " | ".join(f"R10 {c[n]['k10'] / max(1, c[n]['n']):.3f} · IoU {c[n]['s11'] / max(1, c[n]['n11']):.3f} · bat {c[n]['n11'] / max(1, c[n]['n']):.2f}" for n in nhom) + f" | {nr} | {nd} |")


if __name__ == "__main__":
    main()
