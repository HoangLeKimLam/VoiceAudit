# -*- coding: utf-8 -*-
"""ghep_khac buoc 1 — giai phau cot ghep (cot 0) tren p4_catlang_B (CHI CHAM; chi doc diem da cham cua harness thuc_te, ban TR3 = FTBE o cot 0).
Moi thao tac ghep: max cot 0 / nen verify (cot 2) trong +-0,5 s quanh moi mep vs tau ghep (cung thuoc bao.py), co dong ghep giao khong, nhom:
  dat | duoi_nguong (ca 2 mep < tau) | mat_dong (co mep >= tau ma khong dong ghep giao) | nham_loai (chi dong xoa giao) | khac
So sanh: cung phep do tren natvi / naten goc OOF (h32tr3_vft4v) cung ngon ngu.
  python experts/P4/n1116/ghep_khac/giai_phau.py [--bo p4_catlang_B] [--md ...]"""
from __future__ import annotations

import argparse
import collections
import os
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te"))
import bao as B  # noqa: E402
import tt  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402

W = 0.5


def mx(P: np.ndarray, c: int, t: float) -> float:
    a, b = max(0, int((t - W) / C.DT)), int((t + W) / C.DT) + 1
    return float(P[a:b, c].max()) if b > a and a < len(P) else float("nan")


def mot(P: np.ndarray, th: tuple, e: dict) -> dict:
    rows = C.D.decode_file(P[:, :2], th, len(P) * C.DT)
    g = [r for r in rows if RC.row_type(r) == "ghep" and RC.seg_match(e, r, "ghep")]
    x = [r for r in rows if RC.row_type(r) == "xoa" and RC.iou((r["start"], r["end"]), (e["start"], e["end"])) > 0]
    m = [mx(P, 0, e["start"]), mx(P, 0, e["end"])]; v = [mx(P, 2, e["start"]), mx(P, 2, e["end"])] if P.shape[1] > 2 else [np.nan] * 2
    tau = th[0]
    if g:
        nh = "dat"
    elif max(m) >= tau:
        nh = "mat_dong"
    elif x:
        nh = "nham_loai"
    else:
        nh = "duoi_nguong"
    return {"nh": nh, "m": m, "v": v, "tau": tau, "nrow": len(rows), "len": e["end"] - e["start"]}


def bang(K: list, ten: str) -> list:
    L = []
    for lg in ("vi", "en"):
        k = [r for r in K if r["lang"] == lg]
        if not k:
            continue
        c = collections.Counter(r["nh"] for r in k); n = len(k)
        r_ = np.array([max(r["m"]) / r["tau"] for r in k]); lo = np.array([min(r["m"]) for r in k])
        vmax = np.array([max(r["v"]) for r in k])
        L.append(f"| {ten} | {lg} | {n} | " + " | ".join(f"{c[h]} ({c[h] / n:.0%})" for h in ("dat", "duoi_nguong", "mat_dong", "nham_loai"))
                 + f" | {np.median([r['tau'] for r in k]):.3f} | {np.median([max(r['m']) for r in k]):.3f} | {np.mean(r_ < 0.5):.0%} | {np.mean([max(r['m']) < 0.1 for r in k]):.0%}"
                 + f" | {np.nanmedian(vmax):.3f} | {np.nanmean(vmax < 0.1):.0%} | {np.median(lo):.3f} |")
    return L


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--bo", default="p4_catlang_B"); ap.add_argument("--ban", default="TR3")
    ap.add_argument("--md", default=os.path.join(C.P4, "dem", "N1116_GHEP_KHAC_GP.md")); a = ap.parse_args()
    th, _ = B.muc_nat(a.ban)
    S = B.bo_diem(a.ban, a.bo); R = tt.gop_bo(a.bo); tb = tt.tep_bo(a.bo); K = []
    for i, P0 in S.items():
        meta = tb[i][1]; P = np.asarray(R[i]["P"], np.float32)
        for e in meta.get("edits", []):
            if RC.edit_type(e) != "ghep":
                continue
            r = mot(P, th[(meta["lang"], tb[i][2])], e)
            K.append({**r, "id": i, "lang": meta["lang"], "op": e["op"], "dw": e.get("donor_where"), "bt": meta.get("bien_the")})
    # natvi / naten goc cung thuoc (P = OOF ban + nen vft4vh cot 0)
    items = C.items_nat(); nat = B.nat(a.ban); vh = tt.oof("vft4vh"); KN = []
    for i, it in items.items():
        if it["set"] not in C.NAT or it["cfg"] != "goc" or i not in nat or str(it["meta"].get("source")) == "vss":
            continue
        for e in it["meta"].get("edits", []):
            if str(e.get("level2", "")).startswith("03") and RC.edit_type(e) == "ghep" and RC.is_segment(e):
                P = nat[i]; v = np.asarray(vh[i], np.float32)[:, :1]; m = min(len(P), len(v))
                KN.append({**mot(np.c_[P[:m], v[:m]], th[(it["meta"]["lang"], it["fold"])], e), "lang": it["meta"]["lang"], "op": e["op"], "dw": "nat", "bt": it["kind"]})
    H = ["| tap | lang | n | dat | duoi_nguong | mat_dong | nham_loai | tau TV | max cot0 mep TV | max/tau < 0,5 | max < 0,1 | nen verify max TV | nen < 0,1 | mep thap TV |", "|---" * 14 + "|"]
    L = [f"# ghep_khac — giai phau cot 0 tren {a.bo} (ban {a.ban}, +-{W} s quanh mep, tau = nguong ghep 0,5 %/kenh fold cua tep)", ""] + H
    L += bang(K, a.bo) + bang(KN, "nat goc (OOF, bo VSS)")
    for key, nm in (("dw", "nguon doan ghep"), ("bt", "kieu noi"), ("op", "thao tac")):
        L += ["", f"## {a.bo} theo {nm}", ""] + H
        for val in sorted({r[key] for r in K}, key=str):
            L += bang([r for r in K if r[key] == val], f"{nm}={val}")
    L += ["", f"## tung thao tac en ({a.bo})", "", "| id | op | nguon | kieu | nhom | tau | cot0 mep (dau / cuoi) | nen verify (dau / cuoi) | so dong tep |", "|---" * 9 + "|"]
    for r in sorted((r for r in K if r["lang"] == "en"), key=lambda r: (r["nh"], r["id"])):
        L.append(f"| {r['id']} | {r['op']} | {r['dw']} | {r['bt']} | {r['nh']} | {r['tau']:.3f} | {r['m'][0]:.3f} / {r['m'][1]:.3f} | {r['v'][0]:.3f} / {r['v'][1]:.3f} | {r['nrow']} |")
    L += ["", "## nen verify (cot 2, truoc gop) max quanh MEP CAO HON / THAP HON — ty le thao tac theo bin; 'can' = lg(tau) - lg(nen) trung vi (logit can them de vuot tau)", "",
          "| tap | lang | mep | n | < 2e-4 (khong dinh) | 2e-4–0,02 | 0,02–0,1 (duoi cong g) | 0,1–tau | >= tau | can TV |", "|---" * 10 + "|"]
    lgt = lambda p: float(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))))  # noqa: E731
    for nm, KK in ((a.bo, K), ("nat goc", KN)):
        for lg in ("vi", "en"):
            for mep, f in (("cao", max), ("thap", min)):
                k = [r for r in KK if r["lang"] == lg]
                v = np.array([f(r["v"]) for r in k]); t = np.array([r["tau"] for r in k]); n = len(v)
                if not n:
                    continue
                bins = [(v < 2e-4), (v >= 2e-4) & (v < 0.02), (v >= 0.02) & (v < 0.1), (v >= 0.1) & (v < t), v >= t]
                L.append(f"| {nm} | {lg} | {mep} | {n} | " + " | ".join(f"{b.mean():.0%}" for b in bins) + f" | {np.median([lgt(a_) - lgt(b_) for a_, b_ in zip(t, v)]):.1f} |")
    import pickle
    pickle.dump({"K": K, "KN": KN}, open(os.path.join(C.P4, "cache", "n1116_ghep_khac", f"gp_{a.bo}_{a.ban}.pkl"), "wb"))
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L[:40])); print("->", a.md)


if __name__ == "__main__":
    main()
