# -*- coding: utf-8 -*-
"""giai_phau_1118: GIAI PHAU tung thao tac tren BO THUC TE, dung harness tau BO VSS `nen_cuc_bo/bao_kv.py` (chi import, khong sua),
ban FBG_FTBE (= cot 0 vi FBG, cot 1 FTBE seed vft4v; cot 0 en = TR3 — en cot 0 cua ung vien co bg, KHONG co o day).
Chi doc diem day DA CHAM (cache n1116_thuc_te / n1117_ket_hop), khong nghe, khong doc am thanh.

Moi thao tac 03: lang, op (thay / chen / xoa), cond (dieu kien; "goc" = tep nguon cham lai cung che do), bat (decode_file + edit_detected),
nhom: ok | khong_ung_vien (max +-0,5 s < 0,02) | duoi_tau | mot_mep (ghep: 1 mep >= tau) | vuot_tau_khong_dong (giai ma) ;
z = max / tau quanh moi (xoa) hoac quanh tung mep (ghep), lech = vi tri dinh cao nhat - moc that (s).
Moi tep that: co dong khong, dong loai nao (ghep / xoa), max z cot 0 / cot 1.
  python experts/P4/n1116/giai_phau_1118/gp_tt.py --bo p4_xoakhop_mophong p4_dieukien_kenh ... -> cache/n1118_giai_phau/tt_<bo>.pkl"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "nen_cuc_bo"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gp_nat import CD, UNG, _win  # noqa: E402

BAN = "FBG_FTBE"


def nhom_xoa(det: bool, z: float, raw: float) -> str:
    return "ok" if det else "vuot_tau_khong_dong" if z >= 1 else "duoi_tau" if raw >= UNG else "khong_ung_vien"


def nhom_ghep(det: bool, zs: float, zt: float, rs: float, rt: float) -> str:
    if det:
        return "ok"
    if zs >= 1 and zt >= 1:
        return "vuot_tau_khong_dong"
    if zs >= 1 or zt >= 1:
        return "mot_mep"
    return "duoi_tau" if max(rs, rt) >= UNG else "khong_ung_vien"


def _tep(P, thr, meta, cond, i, fold, kind="") -> tuple:
    from v6.boundary import detect as D
    from v6.natural import req_check as RC
    P = np.asarray(P, np.float32); dur = len(P) * D.DT
    rows = D.decode_file(P, thr, dur); ty = sorted({RC.row_type(x) for x in rows})
    eds = [e for e in meta.get("edits", []) if str(e.get("level2", "")).startswith("03") and RC.is_segment(e)]
    lang = str(meta.get("lang", ""))[:2]
    T = dict(id=i, cond=cond, lang=lang, fold=fold, dur=dur, real=not eds, bao=bool(rows), loai=ty,
             z0=float(P[:, 0].max()) / thr[0], z1=float(P[:, 1].max()) / thr[1])
    E = []
    for e in eds:
        typ = RC.edit_type(e); det = RC.edit_detected(e, rows)
        if typ == "xoa":
            j = RC.joint_of(e); raw = _win(P[:, 1], j); lo = max(0, int((j - .5) / D.DT))
            k = lo + int(np.argmax(P[lo:int((j + .5) / D.DT) + 1, 1])) if raw > 0 else lo
            gx = any(RC.row_type(x) == "ghep" and RC.joint_dist(j, x) <= .5 for x in rows)
            E.append(dict(id=i, cond=cond, lang=lang, op="xoa", fold=fold, bat=det, raw=raw, z=raw / thr[1], lech=(k + .5) * D.DT - j,
                          z0=_win(P[:, 0], j) / thr[0], nham=gx and not det, cat=nhom_xoa(det, raw / thr[1], raw)))
        elif typ == "ghep":
            s, t = float(e["start"]), float(e["end"]); rs, rt = _win(P[:, 0], s), _win(P[:, 0], t)
            op = "chen" if "chen" in kind else "thay"
            E.append(dict(id=i, cond=cond, lang=lang, op=op, fold=fold, bat=det, rs=rs, rt=rt, zs=rs / thr[0], zt=rt / thr[0],
                          z1=max(_win(P[:, 1], s), _win(P[:, 1], t)) / thr[1], dur_doan=t - s,
                          cat=nhom_ghep(det, rs / thr[0], rt / thr[0], rs, rt)))
    return T, E


def chay(bo: str) -> str:
    import bao_kv as B
    import tt
    from v6.boundary import detect as D
    th, _ = B.muc_nat(BAN); P = B.bo_diem(BAN, bo); tb = tt.tep_bo(bo)
    ops = {}
    if bo == "p4_dieukien_kenh":                                          # dieu kien: kem tep goc cham lai cung che do
        import json
        G = B.bo_diem(BAN, bo + "__goc"); tg = tt.tep_bo(bo + "__goc")
        man = {r["id"]: r for r in json.load(open(os.path.join(KHO, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))}
        for i in G:
            ops[("goc", i)] = (G[i], tg[i][1], i, tg[i][2], tg[i][3])
        for i in P:
            r = man.get(i)
            if r is None or r["src"] not in G:
                continue
            ops[(i[:-len(r["src"]) - 1].split("_", 1)[1], i)] = (P[i], tb[i][1], i, tb[i][2], tb[i][3])
    else:
        for i in P:
            ops[("x", i)] = (P[i], tb[i][1], i, tb[i][2], tb[i][3])
    TT, EE = [], []
    for (cond, _), (p, meta, i, f, kind) in ops.items():
        lang = str(meta.get("lang", ""))[:2]
        T, E = _tep(p, th[(lang, D.person_fold(meta))], meta, cond, i, f, kind); TT.append(T); EE += E
    out = dict(bo=bo, ban=BAN, tep=TT, op=EE)
    p = os.path.join(CD, f"tt_{bo}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    import collections
    c = collections.Counter((e["cond"], e["lang"], e["op"], e["cat"]) for e in EE)
    print(bo, len(TT), "tep", len(EE), "thao tac;", sorted(c.items())[:12], flush=True)
    return p


def selftest() -> None:
    assert nhom_xoa(True, 0.1, 0.01) == "ok" and nhom_xoa(False, 1.2, 0.99) == "vuot_tau_khong_dong"
    assert nhom_xoa(False, 0.5, 0.4) == "duoi_tau" and nhom_xoa(False, 0.01, 0.01) == "khong_ung_vien"
    assert nhom_ghep(False, 1.1, 0.3, .9, .2) == "mot_mep" and nhom_ghep(False, 1.1, 1.0, .9, .9) == "vuot_tau_khong_dong"
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bo", nargs="*", default=[]); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    for b in a.bo:
        chay(b)
