# -*- coding: utf-8 -*-
"""H1 sinh doi — CONG dat truoc (lanes/P4/moi_1116/BAO_h1_sinh_doi.md §1; khong doi sau khi thay so). Doc json thuoc cuoi tc.py da ghi
(cache/n1113_thuoc_cuoi/cuoi_<bound>.json) va bang bao_kv; ghi QUA / TRUOT (sang) hoac NHAN_QUA / NHAN_TRUOT (cong nhan) vao cache/n1118_h1.
  sang --ref P --moi P --md M          : TB 3 nen, LoRA seed 0
  xn   --ref P --moi P --md M --tt_ref R.md   (CONG NHAN, luat Long 18/11 21:55: chi seed 0 = cong sang loc + bo thuc te bao_kv seed 0)\n       --tt_moi R.md --dinh_ref J --dinh_moi J --md_tt M2
  dinh --ban FTBE|H1 --ra J            : (ngoai cong) dinh cot xoa >= tau tren tep THAT p4_dd_tepdai_vi: so tep / dinh, ti le roi vao ngat lang (luat phan_loai)"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
TC = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
CD = os.environ.get("H1_CONG_CD") or os.path.join(KHO, "experts", "P4", "cache", "n1118_h1")   # H1_CONG_CD: chi de smoke
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
COT = ("vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan")


def doc(pat: str, s: str) -> dict:
    return json.load(open(os.path.join(TC, f"cuoi_{pat.format(s=s)}.json")))


def natvi(a) -> tuple[list, dict]:
    """Ba dieu kien natvi (so FBGME3_FTBE3, thuoc cuoi) + Δ theo seed."""
    R = {s: doc(a.ref, s) for s in SEEDS}; M = {s: doc(a.moi, s) for s in SEEDS}
    d = lambda k, lg, ss=SEEDS: float(np.mean([M[s][lg][k] for s in ss]) - np.mean([R[s][lg][k] for s in ss]))  # noqa: E731
    vu = lambda X: sum(X[s]["vi"]["vg"] + X[s]["vi"]["v03"] for s in SEEDS)  # noqa: E731
    ok = [("7b vi HOẶC 7b en (TB 3 nền) ≥ +0,02", d("7b", "vi") >= 0.02 or d("7b", "en") >= 0.02, f"7b vi {d('7b', 'vi'):+.4f} · 7b en {d('7b', 'en'):+.4f}"),
          ("7a vi ≥ −0,005", d("7a", "vi") >= -0.005, f"{d('7a', 'vi'):+.4f}"),
          ("vu oan natvi vi (vg + v03, tổng 3 nền) ≤ +1", vu(M) - vu(R) <= 1, f"{vu(R)} → {vu(M)} ({vu(M) - vu(R):+d})")]
    per = {s: {f"{k} {lg}": M[s][lg][k] - R[s][lg][k] for k in ("7a", "7b", "10g", "10x") for lg in ("vi", "en")} for s in SEEDS}
    return ok, {"d7b": {lg: d("7b", lg) for lg in ("vi", "en")}, "per": per}


def ghi(md: str, tieu: str, ok: list, ten: str, them: list = ()) -> bool:
    qua = all(o for _, o, _ in ok)
    L = ["", f"**{tieu}**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + list(them) + ["", f"⇒ **{'QUA' if qua else 'TRƯỢT'}**", ""]
    open(md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    for x in (f"{ten}QUA", f"{ten}TRUOT"):
        if os.path.exists(os.path.join(CD, x)):
            os.remove(os.path.join(CD, x))
    open(os.path.join(CD, f"{ten}{'QUA' if qua else 'TRUOT'}"), "w").write("\n".join(f"{k}: {v} {o}" for k, o, v in ok) + "\n")
    return qua


def sang(a) -> None:
    ok, x = natvi(a)
    per = [f"- Δ theo nền ({s}): " + ", ".join(f"{k} {v:+.4f}" for k, v in x["per"][s].items()) for s in SEEDS]
    ghi(a.md, "Cổng sàng lọc H1 (đặt trước; LoRA seed 0 trên 3 nền, thước cuối, so FBGME3_FTBE3)", ok, "", per)


def bang_tt(p: str) -> dict:
    """{(bo, ban): [(k, n) | None] x 8} — chi bang chinh (dung truoc «Muc goc» / «Tach fold»)."""
    R = {}
    for ln in open(p, encoding="utf-8"):
        if ln.startswith(("Muc goc", "Tach fold")):
            break
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11:
            R[c[0]] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
    return R


def xn(a) -> None:
    ok, x = natvi(a)
    R0, R1 = bang_tt(a.tt_ref), bang_tt(a.tt_moi); tut, vu = [], []
    for bo in R1:
        if bo not in R0 or bo.startswith("p4_dd_"):                       # dd_tepdai_vi: ngoai cong (bo sung do)
            continue
        for j, nm in enumerate(COT):
            v, r0 = R1[bo][j], R0[bo][j]
            if v is None or r0 is None or not v[1] or not r0[1]:
                continue
            d = v[0] / v[1] - r0[0] / r0[1]; dk = v[0] - r0[0]
            if ("vu oan" in nm and d > 0.02 and dk > 1) or ("vu oan" not in nm and d < -0.02 and dk < -1):
                tut.append(f"{bo} {nm}: {r0[0]}/{r0[1]} → {v[0]}/{v[1]}")
        if bo.startswith("p4_that_ngoai_"):
            s0 = sum(R0[bo][j][0] for j in (3, 7) if R0[bo][j]); s1 = sum(R1[bo][j][0] for j in (3, 7) if R1[bo][j])
            if s1 - s0 > 1:
                vu.append(f"{bo}: {s0} → {s1}")
    ok += [("bộ thực tế: không ô tụt > 2 điểm % và > 1 tệp (vu oan: tăng)", not tut, f"{len(tut)} ô" + "".join(f"\n  - {t}" for t in tut)),
           ("vu oan tệp thật ngoài (p4_that_ngoai_*) không tăng > 1 tệp / bộ", not vu, f"{len(vu)} bộ" + "".join(f"\n  - {t}" for t in vu))]
    # bo sung (ngoai cong)
    them = [f"- Δ theo nền ({s}): " + ", ".join(f"{k} {v:+.4f}" for k, v in x["per"][s].items()) for s in SEEDS]
    dd = "p4_dd_tepdai_vi"
    if dd in R0 and dd in R1:
        them.append(f"- (ngoài cổng) vu oan p4_dd_tepdai_vi (vi): {R0[dd][3]} → {R1[dd][3]}")
    for nm, p in (("FTBE", a.dinh_ref), ("H1", a.dinh_moi)):
        if p and os.path.exists(p):
            j = json.load(open(p)); them.append(f"- (ngoài cổng) {nm} p4_dd_tepdai_vi: tệp có đỉnh ≥ τ {j['tep_vuot']}/{j['tep']}, đỉnh ≥ τ {j['dinh']}, "
                                                f"rơi vào ngắt lặng {j['ngat']} ({j['ngat'] / max(j['dinh'], 1):.0%})")
    open(a.md_tt, "w", encoding="utf-8").write("# N1118 H1 — bộ thực tế (bao_kv, τ vi bỏ VSS, nền vft4v, LoRA H1 seed 0)\n\n## FBG_FTBE (đối chứng)\n\n"
                                               + open(a.tt_ref, encoding="utf-8").read() + "\n## FBG_H1\n\n" + open(a.tt_moi, encoding="utf-8").read())
    ghi(a.md, "Cổng NHẬN H1 (luật Long 18/11 21:55: chỉ LoRA seed 0 — ba điều kiện sàng lọc trên 3 nền + bộ thực tế bao_kv seed 0)", ok, "NHAN_", them)
    ghi(a.md_tt, "Cổng NHẬN H1 (bản sao, xem N1118_H1_TC.md)", ok, "NHAN_", them)


def dinh(a) -> None:
    for p in (KHO, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te"), os.path.join(KHO, "experts", "P4", "n1116", "nen_cuc_bo"),
              os.path.join(KHO, "experts", "P4", "n1116", "nen_cuc_bo", "tep_dai")):
        sys.path.insert(0, p)
    import bao_kv as B
    import phan_loai as PL
    import tt
    from tt import S
    from experts.P4 import common as C
    bo = "p4_dd_tepdai_vi"; tb = tt.tep_bo(bo); P = B.bo_diem(a.ban, bo); th, _ = B.muc_nat(a.ban); n = dict(tep=0, tep_vuot=0, dinh=0, ngat=0)
    for i in sorted(P):
        if not (tb[i][3].startswith("nguyen") and str(tb[i][1].get("lang", ""))[:2] == "vi"):
            continue
        c = np.asarray(P[i], np.float32)[:, 1]; tau = th[("vi", tb[i][2])][1]; pk = [int(t) for t in C.peaks(c, k=10 ** 6, floor=0.5) if c[t] >= tau]
        n["tep"] += 1; n["tep_vuot"] += bool(pk); n["dinh"] += len(pk)
        if pk:
            x = S.doc_wav(tb[i][0])
            for t in pk:
                tt_ = (t + 0.5) * C.DT; sl = lambda u, v: x[max(0, int((tt_ + u) * 16000)):max(0, int((tt_ + v) * 16000))]  # noqa: E731
                w = sl(-0.15, 0.15); fr = [PL.db(w[k:k + 320]) for k in range(0, max(1, len(w) - 320), 160)] or [PL.db(w)]
                n["ngat"] += min(fr) < PL.db(sl(-1.5, 1.5)) - 20                       # = luat ngat_lang cua phan_loai (khong xet nhac / doi nguoi noi)
    json.dump(n, open(a.ra, "w")); print(a.ban, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["sang", "xn", "dinh"]); ap.add_argument("--ref"); ap.add_argument("--moi"); ap.add_argument("--md")
    ap.add_argument("--tt_ref"); ap.add_argument("--tt_moi"); ap.add_argument("--md_tt"); ap.add_argument("--dinh_ref"); ap.add_argument("--dinh_moi")
    ap.add_argument("--ban"); ap.add_argument("--ra"); a = ap.parse_args()
    {"sang": sang, "xn": xn, "dinh": dinh}[a.cmd](a)
