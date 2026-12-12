# -*- coding: utf-8 -*-
"""P5 · 06/12: cham THEO DUNG REQ (lanes/P5/CLAUDE.md dong 22-24): 'vi va en, co >= 2 cong cu chua thay (tut <= 10 diem)';
cong cu chua thay = cong cu P5 giu kin khi hoc (ghi trong the; hien: Kokoro) + cong cu de danh cua P0 (vieneu, styletts2).
Tung cong cu chua thay: ty le bat doan may (va ca tep) o ngan sach FA 0,25 % - SO VOI TB cac cong cu DA HOC cung ngon ngu
-> tut = da hoc - chua thay (diem %). Cung nguong / cach bat voi so_sanh.py --thuoc-moi (nguong tu tep that natvi/naten
khong VSS, fold khac; tru bo natvi/naten). Ban goc (khong qua kenh) va qua kenh (p5_xu_ly) tach rieng.
  .venv/bin/python experts/P5/phan_tich/cong_cu_chua_thay.py <oof_e6_*.pkl trong e6_l4> [--giu-kin kokoro,...]"""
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

TTS = "03_chen_giong_may"
BO = ("natvi", "naten", "ttsmulti_vi", "ttsmulti_en", "p5_xu_ly", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en")


def mav(p, k=25):
    return np.convolve(p, np.ones(k) / k, mode="same") if len(p) >= k else p


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("oof"); ap.add_argument("--fa", type=float, default=0.0025)
    ap.add_argument("--giu-kin", default="kokoro", help="ho / cong cu P5 giu kin khi hoc (ghi trong the)")
    ap.add_argument("--k", type=int, default=25, help="cua so lam muot (khung 20 ms); 25 = nhu lam_muot.py")
    ap.add_argument("--chi-tiet", action="store_true", help="in them tung cong cu DA HOC (xem cong cu nao keo TB xuong)")
    ap.add_argument("--bo-phu", default="", help="bo tai tong hop vocoder / codec (vd p5_codec_doan,p5_voc_doan): in RIENG ty le bat doan theo tung vocoder")
    ap.add_argument("--tp", nargs="?", const="", default=None, help="diem tuong phan cho phan doan: --tp hoac --tp eps,qq,lam")
    a = ap.parse_args()
    it = json.load(open(os.path.join(E6D, a.oof.replace("oof_", "items_").replace(".pkl", ".json"))))
    if not os.path.exists(os.path.join(E6D, a.oof.replace("oof_", "items_").replace(".pkl", ".json"))):
        raise SystemExit("thieu items")
    O = pickle.load(open(os.path.join(E6D, a.oof), "rb"))
    E = json.load(open(os.path.join(BASE, "v6", "tts_multi", "engines.json"), encoding="utf-8"))
    HO = {k.lower(): v.get("family") for k, v in E.items() if isinstance(v, dict) and not k.startswith("_")}
    giu = set(filter(None, a.giu_kin.split(",")))
    held = LB.heldout_engines()
    meta = {}
    for s in BO:                                       # chi bo TTS (nhu so_sanh.py): KHONG tinh doan vocoder p5_voc* vao muc 'da hoc'
        if not os.path.isdir(os.path.join(BASE, "data_labels", "v6", s)):
            continue
        mp = os.path.join(BASE, "data_labels", "v6", s, "manifest.json")
        if os.path.exists(mp):
            for e in json.load(open(mp, encoding="utf-8")):
                if e["id"] in it:
                    meta[e["id"]] = e["meta"]
    S = {i: mav(np.asarray(O[i], np.float32)[:, 0], a.k) for i in it if i in O}
    if a.tp is not None:                             # 07/12: diem tuong phan (e3_moi/tuong_phan.py) cho phan DOAN
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e3_moi")); import tuong_phan as TPM
        f_tp = TPM.tu_chuoi(a.tp); S_goc = S; S = {i: f_tp(v) for i, v in S.items()}
    real = defaultdict(list)
    for i, v in it.items():
        if v["set"] in ("v6natvi", "v6naten") and i in meta and not meta[i].get("level2") and i in S and str(meta[i].get("source")) != "vss":
            real[(v["lang"], v["fold"])].append(S[i].max())
    thr = {(lg, f): float(np.quantile(sum((x for (l2, g), x in real.items() if l2 == lg and g != f), []), 1 - a.fa)) for lg in ("vi", "en") for f in range(5)}
    S_ct, thr_ct = S, thr                              # phan CA TEP: luon dung diem lam muot goc (tuong phan chi cho phan doan)
    if a.tp is not None:
        S_ct = S_goc; rg = defaultdict(list)
        for i, v in it.items():
            if v["set"] in ("v6natvi", "v6naten") and i in meta and not meta[i].get("level2") and i in S_ct and str(meta[i].get("source")) != "vss":
                rg[(v["lang"], v["fold"])].append(S_ct[i].max())
        thr_ct = {(lg, f): float(np.quantile(sum((x for (l2, g), x in rg.items() if l2 == lg and g != f), []), 1 - a.fa)) for lg in ("vi", "en") for f in range(5)}
    R = defaultdict(list)
    for i, v in it.items():
        if i not in S or i not in meta or v["set"] in ("v6natvi", "v6naten"):
            continue
        eds = [e for e in meta[i].get("edits", []) if e.get("level2") == TTS]
        if not eds:
            continue
        e, q = eds[0], S[i]; t = thr[(v["lang"], v["fold"])]
        eng = str(e.get("engine") or e.get("tts") or "?").lower()
        vai = "CHUA THAY (P0 de danh)" if (eng in held or LB.heldout_role(meta[i])) else ("CHUA THAY (P5 giu kin)" if HO.get(eng) in giu or eng in giu else "da hoc")
        kenh = "qua kenh" if v["set"] == "p5_xu_ly" else "goc"
        if e.get("kind") == "global" or e.get("start") is None or e.get("op") == "may_ca_file":
            loai, ok = "ca tep", np.quantile(S_ct[i], 0.9) >= thr_ct[(v["lang"], v["fold"])]
        else:
            tt = (np.arange(len(q)) + 0.5) * 0.02; w = (tt >= e["start"]) & (tt <= e["end"])
            loai, ok = "doan", bool(w.any() and q[w].max() >= t)
        R[(v["lang"], kenh, loai, vai, eng)].append(ok)
    print(f"# {a.oof} · FA {a.fa}{' · DIEM TUONG PHAN (doan)' if a.tp is not None else ''} · giu kin {sorted(giu)} · de danh P0 {sorted(held)}\n")
    for kenh in ("goc", "qua kenh"):
        for loai in ("doan", "ca tep"):
            print(f"\n## {kenh} · {loai}\n\n| ngon ngu | cong cu | vai | n | bat | tut so voi TB da hoc |\n|---|---|---|---|---|---|")
            for lg in ("vi", "en"):
                ks = [k for k in R if k[0] == lg and k[1] == kenh and k[2] == loai]
                seen = [x for k in ks if k[3] == "da hoc" for x in R[k]]
                base = float(np.mean(seen)) if seen else float("nan")
                print(f"| {lg} | (TB moi cong cu da hoc) | da hoc | {len(seen)} | {base:.3f} | |")
                for k in sorted((k for k in ks if k[3] == "da hoc" and a.chi_tiet), key=lambda k: k[4]):
                    print(f"| {lg} | · {k[4]} | da hoc | {len(R[k])} | {float(np.mean(R[k])):.3f} | |")
                for k in sorted((k for k in ks if k[3] != "da hoc"), key=lambda k: k[4]):
                    r = float(np.mean(R[k]))
                    print(f"| {lg} | {k[4]} | {k[3]} | {len(R[k])} | {r:.3f} | {100 * (base - r):+.0f}{' ✗' if base - r > 0.10 else ' ✓'} |")
    if a.bo_phu:                                       # 06/12: giong that qua vocoder / codec - KHONG thuoc bang Req, chi de xem mo hinh co bat duoc bo giai ma la khong
        Rp = defaultdict(list)
        for s_ in a.bo_phu.split(","):
            mp = os.path.join(BASE, "data_labels", "v6", s_, "manifest.json")
            if not os.path.exists(mp):
                continue
            for e in json.load(open(mp, encoding="utf-8")):
                i = e["id"]; ed = [x for x in e["meta"].get("edits", []) if x.get("level2") == TTS]
                if i not in S or not ed or ed[0].get("start") is None:
                    continue
                v, q = it[i], S[i]; tt = (np.arange(len(q)) + 0.5) * 0.02; w = (tt >= ed[0]["start"]) & (tt <= ed[0]["end"])
                Rp[(s_, v["lang"], str(ed[0].get("engine")), "da hoc" if v["train"] else "CHUA hoc")].append(bool(w.any() and q[w].max() >= thr[(v["lang"], v["fold"])]))
        print("\n## bo phu: giong that tai tong hop qua vocoder / codec (bat doan)\n\n| bo | ngon ngu | bo giai ma | luot nay | n | bat |\n|---|---|---|---|---|---|")
        for k in sorted(Rp):
            print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(Rp[k])} | {float(np.mean(Rp[k])):.3f} |")


if __name__ == "__main__":
    main()
