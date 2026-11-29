# -*- coding: utf-8 -*-
"""P4 25/10 (CONTEXT §19.4) — danh gia detector chi bien v2 (oof/bien_<tag>*.pkl) dung moi thuoc cua lane:
  (1) arm `bien_<tag>` (dung rieng) va `fu_<tag>` (tron logit trung binh voi fuse1 cot ghep / xoa, nhu fuse1 = FT-2 ⊕ TCN):
      C.danh_gia -> LEDGER + gt_p4_<arm>; bao_3_dong (3 dong ngansach3)
  (2) T4.5: do_dieu_kien tren p4_dieukien / p4_dieukien_kenh / p4_dieukien_loc (chi tron pkl cua CHINH arm)
  (3) bo mo phong (suatay, khacthietbi, xoakhop, khacnguoi): % bat dung theo loai x ngon ngu, nguong DK.nguong cua arm
  (4) tep dai: do_tep_dai --arms fuse1 <arm>
  PYTHONPATH=. python -X utf8 experts/P4/danh_gia_bien.py --tag v2g   -> experts/P4/dem/BIEN_<tag>.md (tong hop) + cac bang rieng"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from collections import defaultdict

import numpy as np

from experts.P4 import common as C

DK_SETS = ("p4_dieukien", "p4_dieukien_kenh", "p4_dieukien_loc")
MP_SETS = ("p4_suatay_mophong", "p4_khacthietbi_mophong", "p4_xoakhop_mophong", "p4_khacnguoi_mophong")
LONG = ("amilong", "p4_tepdai_dev_en", "p4_tepdai_dev_vi")
EPS = 1e-4


def lg(p):
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def tron(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    T = min(len(a), len(b))
    return (1 / (1 + np.exp(-(lg(a[:T, :2]) + lg(b[:T, :2])) / 2))).astype(np.float16)


def lam_tron(tag: str) -> None:
    f1 = C.fuse1(); v = pickle.load(open(os.path.join(C.OOF_DIR, f"bien_{tag}.pkl"), "rb"))
    C.save_oof(f"fu_{tag}", {i: tron(f1[i], v[i]) for i in v if i in f1})
    for bo in DK_SETS + MP_SETS + LONG:
        pv, pf = os.path.join(C.OOF_DIR, f"bien_{tag}_{bo}.pkl"), os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl")
        if os.path.exists(pv) and os.path.exists(pf):
            V, F = pickle.load(open(pv, "rb")), pickle.load(open(pf, "rb"))
            C.save_oof(f"fu_{tag}_{bo}", {i: tron(F[i], V[i]) for i in V if i in F})


def bang_mp(arm: str) -> list:
    from experts.P4 import do_dieu_kien as DK
    from v6.natural import req_check as RC
    items = C.items_nat()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    nat = {i: v[:, :2] for i, v in C.fuse1().items()} if arm == "fuse1" else pickle.load(open(os.path.join(C.OOF_DIR, f"{arm}.pkl"), "rb"))
    th = DK.nguong(nat, {i: v for i, v in real.items() if i in nat})
    L = []
    for bo in MP_SETS:
        p = os.path.join(C.OOF_DIR, f"{arm}_{bo}.pkl")
        if not os.path.exists(p):
            continue
        S = pickle.load(open(p, "rb"))
        cnt = defaultdict(lambda: [0, 0])
        for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")):
            if r["id"] not in S:
                continue
            P = np.asarray(S[r["id"]], np.float32)[:, :2]
            rows = [{**x, "kind": "segment"} for x in C.D.decode_file(P, th[(r["meta"]["lang"], C.D.person_fold(r["meta"]))], len(P) * C.DT)]
            for e in r["meta"].get("edits", []):
                if str(e.get("level2", "")).startswith("03") and RC.is_segment(e):
                    k = (str(r["meta"]["lang"])[:2], RC.edit_type(e)); cnt[k][1] += 1; cnt[k][0] += RC.edit_detected(e, rows)
        L.append(f"| {bo} | {arm} | " + " | ".join(f"{cnt[(l, t)][0]}/{cnt[(l, t)][1]} = {cnt[(l, t)][0] / cnt[(l, t)][1]:.0%}" if cnt[(l, t)][1] else "-"
                                                  for l in ("vi", "en") for t in ("ghep", "xoa")) + " |")
    return L


def sh(cmd: str, log: str) -> None:
    subprocess.run(f"{cmd} > {log} 2>&1", shell=True, cwd=C.BASE)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); a = ap.parse_args()
    PY = f"PYTHONPATH=. {sys.executable} -X utf8"; L_ = os.path.join(C.P4, "dem", "log")
    lam_tron(a.tag)
    out = [f"# Detector chi bien {a.tag} — tong hop (CONTEXT §19.4)", ""]
    for arm in (f"bien_{a.tag}", f"fu_{a.tag}"):
        C.danh_gia(arm, f"detector chi bien {a.tag} {'(dung rieng)' if arm.startswith('bien') else '(tron logit voi fuse1)'} — danh_gia_bien 25/10")
        sh(f"{PY} -m v6.product.ghep_thu --name p4_{arm} --col ghep=experts/P4/oof/{arm}.pkl:0 --col xoa=experts/P4/oof/{arm}.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025", f"{L_}/gt_{arm}.log")
        sh(f"{PY} -B experts/P4/bao_3_dong.py --bound gt_p4_{arm} --out experts/P4/dem/bao_3_dong_p4_{arm}_ns3.md", f"{L_}/b3_{arm}.log")
        out += [f"## {arm}", "", "### 3 dong (ngansach3)", ""] + [l.rstrip() for l in open(os.path.join(C.DEM, f"bao_3_dong_p4_{arm}_ns3.md"), encoding="utf-8") if l.startswith("|")] + [""]
        for bo in DK_SETS:
            pb = os.path.join(C.OOF_DIR, f"{arm}_{bo}.pkl")
            if os.path.exists(pb):
                sh(f"{PY} -m experts.P4.do_dieu_kien --tag {arm}_{bo} --bo {bo} --oof experts/P4/oof/{arm}.pkl {pb} --rescore none", f"{L_}/dk_{arm}_{bo}.log")
                out += [f"### T4.5 {bo}", ""] + [l.rstrip() for l in open(os.path.join(C.DEM, f"DIEU_KIEN_{arm}_{bo}.md"), encoding="utf-8") if l.startswith("|")] + [""]
        out += ["### Bo mo phong (% bat dung)", "", "| bo | arm | vi ghep | vi xoa | en ghep | en xoa |", "|---|---|---|---|---|---|"] + bang_mp("fuse1") + bang_mp(arm) + [""]
        out += ["### Tep dai (nguong tep ngan, khong lencal)", ""]
        for bo in LONG:
            if os.path.exists(os.path.join(C.OOF_DIR, f"{arm}_{bo}.pkl")):
                sh(f"{PY} -m experts.P4.do_tep_dai --bo {bo} --arms fuse1 {arm}", f"{L_}/td_{arm}_{bo}.log")
                out += [f"{bo}:"] + [l.rstrip() for l in open(os.path.join(C.DEM, f"TEP_DAI_{bo}.md"), encoding="utf-8") if l.startswith("| ") and arm in l] + [""]
    p = os.path.join(C.DEM, f"BIEN_{a.tag}.md")
    open(p, "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out)); print("->", p)


if __name__ == "__main__":
    main()
