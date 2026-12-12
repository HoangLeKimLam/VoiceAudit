# -*- coding: utf-8 -*-
"""05/12 (CONTEXT #474 (i)): vi sao nen W6B2M3 tren BO THUC TE: vu oan vi 43/1590 (tt_rows_w6b2m3 22/11) -> 51/1590 (w6b2m3lt0 05/12).
Ma harness + moi cache diem deu cu hon 22/11; dau vao DUY NHAT doi = manifest natvi / naten (chep de 04/12, ban 01/12 cua P0; ban 20/10 sao luu).
Ta thay detect.load_items de doc natvi / naten tu thu muc chi dinh (KHONG sua ma dung chung, KHONG sua nhan).
  nguong                      -> nguong vi / en (lang, fold) cua harness (bao_kv.muc_nat FBGE_FTBE) theo manifest 2010 vs hien tai + tep that doi
  chay --man 2010|nay --ten T -> chay lai harness (= luoi_tt chay khong luoi) -> cache/n1118_vong/tt_rows_<T>.json
  tep                         -> tung tep that bo thuc te (vi) bi bao o nen nay ma khong bao o 2010: diem max vs nguong cu / moi"""
from __future__ import annotations

import argparse
import json
import os
import sys

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop",
          "experts/P4/h6i8_v1"):
    sys.path.insert(0, os.path.join(KHO, p))
sys.path.insert(0, KHO)
MAN = {"2010": "/data/work/longvnm/local/VoiceAudit_dl/nhan_0412_toi/sao_luu_manifest_2010", "nay": os.path.join(KHO, "data_labels", "v6")}
BO = ("p4_tepdai_dev_vi p4_tepdai_dev_en p4_vangtruoc p4_that_ngoai_icsi p4_that_ngoai_cven p4_that_ngoai_vlsp p4_that_ngoai_vlsp2 p4_that_ngoai_fosd "
      "p4_that_ngoai_fosd2 p4_that_ngoai_yodas2 p4_that_ngoai_cvvi p4_that_ngoai_datahive p4_suatay_claude p4_suatay_mophong p4_dieukien_kenh p4_catlang_B "
      "p4_xoakhop_mophong p4_tachkenh").split()


def dat_man(m: str) -> None:
    """detect.load_items doc natvi / naten tu MAN[m] (cac bo khac giu nguyen)."""
    from v6.boundary import detect as D
    goc = getattr(D, "_load_items_goc", D.load_items); D._load_items_goc = goc
    if m == "nay":
        D.load_items = goc; return
    import builtins
    op = builtins.open

    def load_items(keep=None):
        def open_(p, *a, **k):
            for s in ("natvi", "naten"):
                if os.path.normpath(str(p)) == os.path.normpath(os.path.join(D.BASE, "data_labels", "v6", s, "manifest.json")):
                    p = os.path.join(MAN[m], s, "manifest.json")
            return op(p, *a, **k)
        builtins.open = open_
        try:
            return goc(keep)
        finally:
            builtins.open = op
    D.load_items = load_items


def env() -> None:
    for k, v in dict(HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", FT8_K="6", FT8_DOAN="6", FT8_TAM="0.75", FT8_ONLINE="1", FT8_HOP="2",
                     FT_CD=os.path.join(KHO, "experts/P4/cache/n1118_vong/ft8"), FT_TAG="_w6b2m3").items():
        os.environ.setdefault(k, v)


def nguong(a) -> None:
    env()
    import importlib
    out = {}
    for m in ("2010", "nay"):
        dat_man(m)
        import bao_kv as B
        import ft8_tt
        import v18  # noqa: F401  (B.nat duoc v18.tt_bang boc; o day goi thang muc_nat cua FBGE_FTBE qua tt_bang.nat_ -> lap lai logic: dung B.nat goc + OOF ung vien)
        B = importlib.reload(B); B.FT = ft8_tt; goc = B.tt.oof
        B.tt.oof = lambda n_, goc=goc: goc("h6w6b2m3_vft4v" if n_ == "h6ftbe_vft4v" else n_)
        from experts.P4 import common as C
        it = C.items_nat()
        th, _ = B.muc_nat("FBG_FTBE")
        real = {i for i, x in it.items() if x["set"] in C.NAT and x["cfg"] == "goc" and x["real"] and not (x["meta"]["lang"] == "vi" and x["meta"].get("source") == "vss")}
        out[m] = (th, real, {i: (x["meta"]["lang"], x["fold"]) for i, x in it.items() if i in real})
    (t0, r0, l0), (t1, r1, l1) = out["2010"], out["nay"]
    print("nguong FBG_FTBE (cot 1 = xoa vi la cot de LoRA W6B2M3; FBGE chi doi cot 0 en):")
    for k in sorted(t0):
        print(f"  {k}: ghep {t0[k][0]:.4f} -> {t1[k][0]:.4f} | xoa {t0[k][1]:.4f} -> {t1[k][1]:.4f}")
    for lg in ("vi", "en"):
        ra = sorted(i for i in r1 - r0 if l1[i][0] == lg); rb = sorted(i for i in r0 - r1 if l0[i][0] == lg)
        print(f"tep that {lg}: 2010 {sum(1 for i in r0 if l0[i][0] == lg)} -> nay {sum(1 for i in r1 if l1[i][0] == lg)}; them {len(ra)} {ra[:12]}; bot {len(rb)} {rb[:12]}")
    json.dump({m: {"th": {f"{k[0]}|{k[1]}": v for k, v in o[0].items()}, "real": sorted(o[1])} for m, o in out.items()},
              open(os.path.join(KHO, "experts/P4/cache/n1205_troi_nen_nguong.json"), "w"))


def chay(a) -> None:
    env(); dat_man(a.man)
    import bao_kv as B
    import ft8_tt
    import v18
    B.FT = ft8_tt; goc = B.tt.oof
    B.tt.oof = lambda n_: goc("h6w6b2m3_vft4v" if n_ == "h6ftbe_vft4v" else n_)
    import numpy as np
    from experts.P4 import common as C
    kt0, cap = B.ket_tep, {}

    def ket_tep(scores, th, recs, cond_of):                              # ghi tung tep that (bao?, max cot 0 / 1, nguong fold)
        out = kt0(scores, th, recs, cond_of)
        for k in out:
            if k["op"] == "that" and not k["id"].startswith("v6nat"):
                r = next(x for x in recs if x["id"] == k["id"]); t = th[(r["meta"]["lang"], C.D.person_fold(r["meta"]))]
                mx = np.asarray(scores[k["id"]], np.float32)[:, :2].max(0)
                cap[k["id"]] = [bool(k["bao"]), k["lang"], float(mx[0]), float(mx[1]), float(t[0]), float(t[1]), int(C.D.person_fold(r["meta"]))]
        return out
    B.ket_tep = ket_tep
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_" + a.ten, cong=[]))
    json.dump(cap, open(os.path.join(KHO, f"experts/P4/cache/n1205_troi_nen_{a.ten}.json"), "w"))


def so(a) -> None:
    """tep that vi doi trang thai bao giua 2 lan chay (2010 vs nay): cot nao vuot, nguong cu / moi."""
    A = json.load(open(os.path.join(KHO, "experts/P4/cache/n1205_troi_nen_tn_m2010.json")))
    Bn = json.load(open(os.path.join(KHO, "experts/P4/cache/n1205_troi_nen_tn_mnay.json")))
    for lg in ("vi", "en"):
        ids = [i for i in Bn if Bn[i][1] == lg and i in A]
        them = [i for i in ids if Bn[i][0] and not A[i][0]]; bot = [i for i in ids if A[i][0] and not Bn[i][0]]
        print(f"{lg}: tep that {len(ids)}; bao 2010 {sum(A[i][0] for i in ids)} -> nay {sum(Bn[i][0] for i in ids)}; them {len(them)}, bot {len(bot)}")
        for i in them + bot:
            x, y = A[i], Bn[i]; kenh = ("xoa" if y[3] >= y[5] else "") + ("ghep" if y[2] >= y[4] else "") if i in them else ("xoa" if x[3] >= x[5] else "") + ("ghep" if x[2] >= x[4] else "")
            print(f"  {'+' if i in them else '-'} {i} f{y[6]} kenh {kenh or '?'}: max ghep {y[2]:.4f} (nguong {x[4]:.4f} -> {y[4]:.4f}), max xoa {y[3]:.4f} (nguong {x[5]:.4f} -> {y[5]:.4f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["nguong", "chay", "so"]); ap.add_argument("--man", default="2010")
    ap.add_argument("--ten"); ap.add_argument("--md"); ap.add_argument("--bo", nargs="+", default=BO)
    a = ap.parse_args(); {"nguong": nguong, "chay": chay, "so": so}[a.cmd](a)
