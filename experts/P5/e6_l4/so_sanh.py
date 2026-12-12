# -*- coding: utf-8 -*-
"""P5 · so E6 (lop 4) voi E1 (kho cu) va E4 tren CUNG tap con 9014 tep co dac trung lop 4. Moi mo hinh: lam muot trung binh
truot 25 khung; nguong theo ngon ngu = phan vi (1 - FA) cua diem lon nhat tep THAT tu nhien (natvi/naten, nhan rong) trong tap con,
o cac fold KHAC fold cua tep. Bat doan = diem lon nhat trong vung may >= nguong; bao nham = tep khong co may co diem lon nhat >= nguong.
  .venv/bin/python experts/P5/e6_l4/so_sanh.py [--fa 0.0025] [--e6 oof_e6.pkl]"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

from v6.data import lockbox as LB  # noqa: E402

E3 = os.path.join(os.path.dirname(HERE), "e3_moi")
E1 = os.path.join(os.path.dirname(HERE), "e1_sach")
TTS = "03_chen_giong_may"


def mav(p: np.ndarray, k: int = 25) -> np.ndarray:
    c = np.cumsum(np.pad(p.astype(np.float64), (k // 2, k - 1 - k // 2), mode="edge"))
    return (c[k - 1:] - np.concatenate([[0], c[:-k]]))[: len(p)] / k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fa", type=float, default=0.0025)
    ap.add_argument("--e6", default="oof_e6.pkl")
    ap.add_argument("--nguong-chung", action="store_true", help="nguong theo ngon ngu tu MOI tep that co diem (bo qua fold) - dung cho mo hinh mot fold (E7)")
    ap.add_argument("--chi-tep", default="", help="chi tinh tren id co trong tep items nay (vd ../e7_ft/items_e7.json)")
    ap.add_argument("--them", default="", help="them mo hinh: ten=duong_oof (tuong doi thu muc nay)")
    ap.add_argument("--chua-thay", default="", help="them cong cu coi nhu chua thay (vd viettts khi hoc voi P5_E6_CHI_CHAM=p5tts2_vi)")
    ap.add_argument("--thuoc-moi", action="store_true", help="05/12: nguong bo tep that VSS; dong bat / bao nham CHI tren bo P5 (bo natvi / naten = tap cham)")
    a = ap.parse_args()
    it = json.load(open(os.path.join(HERE, a.e6.replace("oof_", "items_").replace(".pkl", ".json"))))
    if a.chi_tep:
        keep = set(json.load(open(os.path.join(HERE, a.chi_tep))))
        it = {i: v for i, v in it.items() if i in keep}
    meta, kind = {}, {}
    for s in ("natvi", "naten", "ttsmulti_vi", "ttsmulti_en", "p5_vivos_that", "p5_ghep_that_doi", "p5_libri_that", "p5_xu_ly", "p5tts2_vi",
              "p5tts2_en", "p5_ami_hop", "p5tts3_vi", "p5tts3_en", "p5_sua02", "p5_sua02b"):     # 05/12: + p5_sua02 (am tinh 02 cua P5) · 29/11: them p5tts2_en (truoc bi sot), AMI, Qwen3-TTS
        mp = os.path.join(BASE, "data_labels", "v6", s, "manifest.json")
        if not os.path.exists(mp):
            continue
        for e in json.load(open(mp, encoding="utf-8")):
            if e["id"] in it:
                meta[e["id"]], kind[e["id"]] = e["meta"], e["kind"]
    ld = lambda d, f: pickle.load(open(os.path.join(d, f), "rb"))  # noqa: E731
    M = {"E1 (kho cu)": {**ld(E1, "oof_e1_tam.pkl"), **ld(E3, "oof_e3_moi_e1lai.pkl")},
         "E4": {**ld(E3, "oof_e3_e4.pkl"), **ld(E3, "oof_e3_moi_e4.pkl")},
         "E6 (lop 4)": ld(HERE, a.e6)}
    for t in filter(None, a.them.split(",")):
        k, v = t.split("=", 1)
        M[k] = ld(HERE, v)
    held = LB.heldout_engines() | set(filter(None, a.chua_thay.split(",")))
    rows = defaultdict(dict)
    for name, O in M.items():
        S = {i: mav(O[i][:, 0]) for i in it if i in O}
        real = defaultdict(list)
        for i, v in it.items():
            if v["set"] in ("v6natvi", "v6naten") and i in meta and not meta[i].get("level2") and i in S \
                    and not (a.thuoc_moi and str(meta[i].get("source")) == "vss"):
                real[(v["lang"], v["fold"])].append(S[i].max())
        thr = {(lg, f): float(np.quantile(sum((x for (l2, g), x in real.items() if l2 == lg and (a.nguong_chung or g != f)), []), 1 - a.fa))
               for lg in ("vi", "en") for f in range(5)}
        R = defaultdict(list)
        for i, v in it.items():
            if i not in S or i not in meta:
                continue
            m, q = meta[i], S[i]
            if a.thuoc_moi and v["set"] in ("v6natvi", "v6naten"):
                continue
            t = thr[(v["lang"], v["fold"])]
            eds = [e for e in m.get("edits", []) if e.get("level2") == TTS]
            nat = v["set"] in ("v6natvi", "v6naten")
            if eds:
                e = eds[0]
                eng = e.get("engine") or e.get("tts") or "?"
                unseen = eng in held or bool(LB.heldout_role(m))
                eng_tag = f" [{eng}]" if eng in set(filter(None, a.chua_thay.split(","))) else ""
                grp = ("bo cham natvi (viXTTS, P0)" if nat else ("cong cu CHUA THAY" if unseen else "cong cu da hoc")) + " · " + v["lang"] + \
                    (" · qua kenh" if v["set"] == "p5_xu_ly" else "") + eng_tag
                if e.get("kind") == "global" or e.get("start") is None or e.get("op") == "may_ca_file":
                    R[grp + " · ca tep"].append(np.quantile(q, 0.9) >= t)
                else:
                    tt = (np.arange(len(q)) + 0.5) * 0.02
                    w = (tt >= e["start"]) & (tt <= e["end"])
                    R[grp + " · doan"].append(bool(w.any() and q[w].max() >= t))
            else:
                k = kind[i]
                if not m.get("level2"):
                    g = "BAO NHAM · that" + {"p5_vivos_that": " VIVOS", "p5_libri_that": " LibriSpeech (sach)"}.get(v["set"], "") + \
                        (" mac ao " + m.get("muc_che_giau", "") if k.startswith("that_mac_ao") else "") + \
                        (" qua kenh" if v["set"] == "p5_xu_ly" and not k.startswith("that_mac_ao") else "") + \
                        (" (tu nhien)" if v["set"] in ("v6natvi", "v6naten") else "")
                elif "03_ghep_giong_that" in (m.get("level2") or []) or k.startswith(("ghep", "da_ghep")):
                    g = "BAO NHAM · ghep giong that (Req 6)"
                elif k.startswith(("giong", "doi_giong")):
                    g = "BAO NHAM · doi giong 02"
                else:
                    g = "BAO NHAM · sua khac (nen, xoa...)"
                R[g + " · " + v["lang"]].append(q.max() >= t)
        for g, x in R.items():
            rows[g][name] = (len(x), float(np.mean(x)))
    names = list(M)
    print(f"FA = {a.fa}\n\n| nhom | n | " + " | ".join(names) + " |\n|---|---|" + "---|" * len(names))
    for g in sorted(rows, key=lambda s: (s.startswith("BAO"), s)):
        n = max(v[0] for v in rows[g].values())
        print(f"| {g} | {n} | " + " | ".join(f"{rows[g][k][1]:.3f}" if k in rows[g] else "-" for k in names) + " |")


if __name__ == "__main__":
    main()
