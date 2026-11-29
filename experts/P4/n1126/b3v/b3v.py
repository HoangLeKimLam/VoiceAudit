# -*- coding: utf-8 -*-
"""B3V (lanes/P4/moi_1116/BAO_B3V.md, 26/11): cot xoa CHAM DAY tu LoRA B4V (_w6b4v, seed 0, da hoc 26/11) CHI cho tieng Viet; en giu cot ung vien.
  lai          : oof/db4v.pkl (dm.py cot) -> oof/db4vv_<s>.pkl (vi = cot day, en = h6w6b2m3_<s>) va oof/db4vlv_<s>.pkl (vi = cot day x LOAI)
  gop  --bo .. : cache/n1116_thuc_te/ft/day_ft_b3v_<bo>.pkl {id: (logit _w6b4v, logit LOAI, TB logit _w6b2 x3)}
  chay --ra db4vv|db4vlv --md M --bo .. : bang thuc te -> cache/n1118_vong/tt_rows_<ra>.json
  cong --md M  : cong dat truoc (natvi muc 1-4 cho ca hai nhanh; thuc te muc 5-8 cho nhanh qua natvi)"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import types

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop",
          "experts/P4/h6i8_v1", "experts/P4/n1122/day_tb", "experts/P4/n1122/loai"):
    sys.path.insert(0, os.path.join(KHO, p))
sys.path.insert(0, KHO)
TT = os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "ft"); OOF = os.path.join(KHO, "experts", "P4", "oof")
FT8 = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong", "ft8"); TC = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
VONG = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong"); CD = os.path.join(KHO, "experts", "P4", "cache", "n1126_b3v")
S3 = ("vft4v", "vft4vs1", "vft4vs2"); NH = ("db4vv", "db4vlv")


def lai(a) -> None:
    import ap as AP
    from experts.P4 import common as C
    items = C.items_nat(); D = pickle.load(open(os.path.join(OOF, "db4v.pkl"), "rb")); Ld = pickle.load(open(os.path.join(FT8, "day_ft_loai_tatca.pkl"), "rb"))
    for s in S3:
        U = pickle.load(open(os.path.join(OOF, f"h6w6b2m3_{s}.pkl"), "rb")); o1, o2 = {}, {}
        for i, P in U.items():
            P = np.asarray(P, np.float32); q1, q2 = P.copy(), P.copy()
            if items[i]["meta"]["lang"] == "vi":
                c = np.asarray(D[i], np.float32)[:, 1]; q1[:, 1] = c; q2[:, 1] = AP.ap_dung(c.copy(), np.asarray(Ld[i], np.float32))
            o1[i], o2[i] = q1.astype(np.float16), q2.astype(np.float16)
        for nm, o in (("db4vv", o1), ("db4vlv", o2)):
            p = os.path.join(OOF, f"{nm}_{s}.pkl"); pickle.dump(o, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print("lai", s, len(U), flush=True)


def gop(a) -> None:
    for b in a.bo:
        Db = pickle.load(open(os.path.join(TT, f"day_ft_w6b4v_{b}.pkl"), "rb")); Lo = pickle.load(open(os.path.join(TT, f"day_ft_loai_{b}.pkl"), "rb"))
        Dm = pickle.load(open(os.path.join(TT, f"day_ft_w6b2m3_{b}.pkl"), "rb")); out = {}
        for i in set(Db) & set(Lo) & set(Dm):
            out[i] = (np.asarray(Db[i], np.float32), np.asarray(Lo[i], np.float32), np.asarray(Dm[i], np.float32))
        p = os.path.join(TT, f"day_ft_b3v_{b}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"gop b3v {b}: {len(out)} tep (thieu {len(Db) - len(out)})", flush=True)


def chay(a) -> None:
    import ap as AP
    import dm
    import ft8_tt
    import bao_kv as B
    Q = json.load(open(os.path.join(OOF, "db4v_q75.json"))); qtb = float(np.mean([Q[f"vi|{f}"] for f in range(5)]))

    def ftbe(r, lang, ftd, fold, H, M):
        if ftd is None:
            return np.asarray(r["P"], np.float32)[:, 1]
        if lang != "vi":
            return ft8_tt.ftbe(r, lang, ftd[2], fold, H, M)                    # en: y het cot ung vien W6B2M3
        c = dm.ra_cot(ftd[0], Q.get(f"vi|{fold}", qtb))
        return AP.ap_dung(c, ftd[1]) if a.ra == "db4vlv" else c
    B.FT = types.SimpleNamespace(FD=TT, TAG="_b3v", HSF=os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "hs_ft_w6b2m3.json"), ftbe=ftbe)
    goc = B.tt.oof
    B.tt.oof = lambda n: goc(f"{a.ra}_vft4v" if n == "h6ftbe_vft4v" else n)
    import v18
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_" + a.ra, cong=[]))


def cong(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "b4v")); import cong as CB
    U = CB.R("p4_w6b2m3"); L = ["", "**Cổng B3V (đặt trước, BAO_B3V.md): cột xoá chấm dày B4V chỉ cho vi − ứng viên W6B2M3** (thước cuối 3 nền)", ""]
    os.makedirs(CD, exist_ok=True); qn = {}
    for nh in NH:
        R = CB.R(f"p4_{nh}"); d = [R[s]["vi"]["7b"] - U[s]["vi"]["7b"] for s in S3]
        ok = [("1. 7b vi TB ≥ ứng viên + 0,02 VÀ dương ≥ 2/3 nền", CB.m(R, "vi", "7b") - CB.m(U, "vi", "7b") >= 0.02 and sum(x > 0 for x in d) >= 2,
               f"{CB.m(U, 'vi', '7b'):.4f} → {CB.m(R, 'vi', '7b'):.4f}; theo nền " + " / ".join(f"{x:+.3f}" for x in d)),
              ("2. 7a vi, 10g vi, 11g vi ≥ −0,005; 7b en ≥ −0,005", min(CB.m(R, lg, k) - CB.m(U, lg, k) for lg, k in (("vi", "7a"), ("vi", "10g"), ("vi", "11g"), ("en", "7b"))) >= -0.005,
               ", ".join(f"{k} {lg} {CB.m(R, lg, k) - CB.m(U, lg, k):+.4f}" for lg, k in (("vi", "7a"), ("vi", "10g"), ("vi", "11g"), ("en", "7b")))),
              ("3. vu oan vi (vg + v03, tổng 3 nền) ≤ +1", CB.vu(R, "vi") - CB.vu(U, "vi") <= 1, f"{CB.vu(U, 'vi')} → {CB.vu(R, 'vi')}")]
        q = all(o for _, o, _ in ok); qn[nh] = q
        L += [f"**{nh}** (natvi)", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + [CB.bao_them(U, R), "", f"⇒ natvi {nh}: {'QUA' if q else 'TRƯỢT'}", ""]
        if q and os.path.exists(os.path.join(VONG, f"tt_rows_{nh}.json")):
            R0 = json.load(open(os.path.join(VONG, "tt_rows_w6b2m3.json"))); R1 = json.load(open(os.path.join(VONG, f"tt_rows_{nh}.json")))
            keys = [k for k in R0 if k.endswith("|FBGE_FTBE") and k in R1]
            cell = lambda k, j: (R1[k][j], R0[k][j]) if (R0[k][j] and R1[k][j] and R0[k][j][1]) else None  # noqa: E731
            nv = [k for k in keys if (k.startswith("p4_that_ngoai_") or k.startswith("p4_tepdai_dev_vi")) and cell(k, 3)]
            tang = [f"{k.split('|')[0]} {cell(k, 3)[1][0]} → {cell(k, 3)[0][0]}" for k in nv if cell(k, 3)[0][0] - cell(k, 3)[1][0] > 1]
            s0, s1 = sum(cell(k, 3)[1][0] for k in nv), sum(cell(k, 3)[0][0] for k in nv)
            g = {}
            for j in (2, 3):
                a0 = a1 = n = 0
                for k in keys:
                    c = cell(k, j)
                    if c:
                        a0 += c[1][0]; a1 += c[0][0]; n += c[1][1]
                g[j] = (a0, a1, n)
            tut = [f"{k.split('|')[0]} {CB.O[j]}: {cell(k, j)[1][0]}/{cell(k, j)[1][1]} → {cell(k, j)[0][0]}/{cell(k, j)[0][1]}" for k in keys for j in range(8)
                   if cell(k, j) and "vu oan" not in CB.O[j] and cell(k, j)[0][0] / cell(k, j)[0][1] - cell(k, j)[1][0] / cell(k, j)[1][1] < -0.02 and cell(k, j)[0][0] - cell(k, j)[1][0] < -1]
            ok2 = [("5. vu oan tệp thật vi ngoài miền: tổng không tăng, không bộ nào > +1", s1 <= s0 and not tang, f"{s0} → {s1}" + (f"; {', '.join(tang)}" if tang else "")),
                   ("6. gộp vu oan vi tăng ≤ 1 điểm %", g[3][2] and (g[3][1] - g[3][0]) / g[3][2] <= 0.01, f"{g[3][0]}/{g[3][2]} → {g[3][1]}/{g[3][2]}"),
                   ("7. gộp xoá vi không giảm", g[2][1] >= g[2][0], f"{g[2][0]}/{g[2][2]} → {g[2][1]}/{g[2][2]}"),
                   ("8. không ô bắt nào tụt > 2 điểm % và > 1 tệp", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut))]
            q2 = all(o for _, o, _ in ok2)
            L += [f"**{nh}** (thực tế, nền vft4v)", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok2] + ["", f"⇒ **{nh}: {'QUA — đề nghị Long nhận' if q2 else 'TRƯỢT'}**", ""]
            open(os.path.join(CD, f"{'QUA' if q2 else 'TRUOT'}_{nh}"), "w").write("x")
    for nh in NH:
        open(os.path.join(CD, f"{'QUA' if qn[nh] else 'TRUOT'}_NAT_{nh}"), "w").write("x")
    open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["lai", "gop", "chay", "cong"]); ap.add_argument("--bo", nargs="+", default=[])
    ap.add_argument("--ra", default="db4vv"); ap.add_argument("--md", default=""); a = ap.parse_args()
    {"lai": lai, "gop": gop, "chay": chay, "cong": cong}[a.cmd](a)
