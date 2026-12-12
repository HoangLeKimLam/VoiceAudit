# -*- coding: utf-8 -*-
"""05/12 tt_du: BO THUC TE (harness v18.tt_bang / bao_kv, ban FBGE_FTBE, nhu w6b2m3lt0) tren nen INT8 DU TEP (cay VA_i8du).
Vi sao phai cham lai tep thuc te: tep bo thuc te da cham int8 (tt.cham, che do san pham) tu truoc, nhung lop verify_v1 (verify_v*_folds),
hang so gop muon (hang_so.json, hs_tr3.json, hs_ft_w6b2m3.json) va nguong natvi deu HOC TREN OOF natvi; chuoi DU hoc lai chung
-> diem tep thuc te doi (natvi: verify doi p99 0,2 ngay ca o 5 924 tep KHONG doi nen). FT-4v tho (khung) KHONG doi -> cache khung MOT lan
(dung chung: CU phat lai / DU / DU + dau ghep int8 = cot ft4q[:, 0]).
Chay TRONG cay (TT_CAY, mac dinh VA_i8du; PYTHONPATH = .gac chot chan); ma nay o kho goc, chi import ma cua cay.
  hs   [--xoa_tu HSD]                           : verify 5 fold (ft4vh, ft4vq) + hang_so + hs_tr3 + hs_ft_w6b2m3 tu OOF cua cay -> OUT/hs
  kiem --fold k --n 8                           : che do san pham (verify / hang so cay) tren n tep natvi vs OOF cay + 2 tep thuc te CU phat lai
  cham --fold k --chi that|sua --shard j --nshard m [--ghep h|q] : (CPU 1 luong) khung (cache VA_i8du) -> P cay + CU phat lai vs tr3 CU
  tt   --ten T --md M [--cu]                    : harness, moi dau vao theo cay (--cu: kho goc, khong va) -> OUT/tt_rows_<T>.json + bat_<T>.json
  bang --du T --cu T0 --md M                    : CU vs DU theo bo / ngon ngu / kenh + muc 6b (#480)"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"
DU = "/data/work/longvnm/local/VA_i8du"
CAY = os.path.realpath(os.environ.get("TT_CAY", DU))
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en",
          "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1", ""):
    sys.path.insert(0, os.path.join(CAY, p))
sys.path.append(os.path.join(CAY, "experts/P4/n1115/dong_goi"))
OUT = os.path.join(CAY, "experts/P4/cache/n1205_tt_du"); HSD = os.path.join(OUT, "hs")
KD = os.path.join(DU, "experts/P4/cache/n1205_tt_du/khung")                       # cache khung: luon o VA_i8du (cay khac chi doc)
TR_CU = os.path.join(CAY, "experts/P4/cache/n1116_thuc_te/tr3")                    # tr3 CU (trong cay = lien ket toi kho goc)
BO = ("p4_tepdai_dev_vi p4_tepdai_dev_en p4_vangtruoc p4_that_ngoai_icsi p4_that_ngoai_cven p4_that_ngoai_vlsp p4_that_ngoai_vlsp2 p4_that_ngoai_fosd "
      "p4_that_ngoai_fosd2 p4_that_ngoai_yodas2 p4_that_ngoai_cvvi p4_that_ngoai_datahive p4_suatay_claude p4_suatay_mophong p4_dieukien_kenh p4_catlang_B "
      "p4_xoakhop_mophong p4_tachkenh").split()                                    # = luoi_tt.BO (lan chay w6b2m3lt0)
ENV = dict(HF_HUB_OFFLINE="1", FT8_K="6", FT8_DOAN="6", FT8_TAM="0.75", FT8_ONLINE="1", FT8_HOP="2", FT_TAG="_w6b2m3",
           FT_CD=os.path.join(CAY, "experts/P4/cache/n1118_vong/ft8"))


def luu(o, p: str) -> None:
    os.makedirs(os.path.dirname(p), exist_ok=True); pickle.dump(o, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)


# ---------------------------------------------------------------- 1. verify + hang so hoc lai tu OOF cay
def hs(a) -> None:
    os.makedirs(HSD, exist_ok=True)
    import shutil
    import verify_folds as VF
    VF.OUT = HSD
    for tag in ("ft4vh", "ft4vq"):
        if a.xoa_tu and tag == "ft4vq":                                   # cay chi doi cot ghep (VA_i8g): cot xoa = cua cay goc
            shutil.copy2(os.path.join(a.xoa_tu, "verify_vft4vq_folds.pkl"), HSD); continue
        sys.argv = ["verify_folds.py", "--tag", tag, "--jobs", str(a.jobs)]; VF.main()
    import hang_so as H
    from experts.P4 import common as C
    H.OUT = os.path.join(HSD, "hang_so.json")
    if a.xoa_tu:                                                         # OOF cot xoa thieu trong cay -> cua VA_i8du
        H.oof = lambda n: pickle.load(open(next(p for p in (os.path.join(C.OOF_DIR, f"{n}.pkl"), os.path.join(DU, "experts/P4/oof", f"{n}.pkl"))
                                                if os.path.exists(p)), "rb"))
    H.main()
    import tt
    tt.HS = os.path.join(HSD, "hs_tr3.json"); tt.hs()
    if a.xoa_tu:
        shutil.copy2(os.path.join(a.xoa_tu, "hs_ft_w6b2m3.json"), HSD)
    else:
        for k, v in ENV.items():
            os.environ.setdefault(k, v)
        import ft8_tt
        ft8_tt.HSF = os.path.join(HSD, "hs_ft_w6b2m3.json"); ft8_tt.hs()
    for f in ("hang_so.json", "hs_tr3.json", "hs_ft_w6b2m3.json"):            # so hang so CU (kho goc) -> chi de doc
        cu = {"hang_so.json": "experts/P4/h6i8_v1/weights/hang_so.json"}.get(f, f"experts/P4/cache/n1116_thuc_te/{f}")
        A, B = json.load(open(os.path.join(GOC, cu))), json.load(open(os.path.join(HSD, f)))
        print(f"{f}: CU vs cay, max|Δ| moi nhom: {so_json(A, B)}", flush=True)


def so_json(A, B, k="") -> dict:
    if isinstance(A, dict):
        out = {}
        for x in A:
            for kk, v in so_json(A[x], B.get(x), x if not k else k).items():
                out[kk] = max(out.get(kk, 0.0), v)
        return out
    if isinstance(A, list):
        return {k: max([0.0] + [v for a_, b_ in zip(A, B or []) for v in so_json(a_, b_, k).values()])}
    try:
        return {k: abs(float(A) - float(B))}
    except (TypeError, ValueError):
        return {k: 0.0 if A == B else float("inf")}


# ---------------------------------------------------------------- 2. mo hinh fold k: CU (goi trong cay = lien ket CU) + ban cua cay
FT2_THAY = os.path.join(CAY, "experts/P4/h6i8_v1/weights/ft_ft2_cuoi.pt")


def _ft2_thay(tt) -> None:
    """.tmp_v6/cache/ft_ft2_f{k}.pt da xoa 18/11 (DA_XOA_1811_tmpv6.txt; tien le n1126/s3/cham_ngoai.py) -> dau FT-2 san pham.
    Chi DUNG khi tep thieu FT-2 fp (ft2 None = moi tep p4_dieukien_kenh, 1 845 tep): tr3 CU cua bo nay cham 17/11 bang dau fold k
    -> CU phat lai lech; luu CU' (cung dau thay) vao tr3_cuthay de so DU voi CU' (job 9b_tt_75 / 85). Natvi va 17 bo con lai co FT-2 fp."""
    g = tt.S._duong
    if getattr(g, "thay", False):
        return

    def d_(fold):
        d = dict(g(fold))
        if fold != 5 and not os.path.exists(d["ft2"]):
            d["ft2"] = FT2_THAY
        return d
    d_.thay = True; tt.S._duong = d_


@functools.lru_cache(maxsize=1)
def nap(fold: int) -> tuple:
    import tt
    _ft2_thay(tt)
    M, Mg = tt.nap_tr3(fold)
    V = {t: pickle.load(open(os.path.join(HSD, f"verify_v{t}_folds.pkl"), "rb")) for t in ("ft4vh", "ft4vq")}
    ver = lambda v: (v["M"][fold]["mg"], v["M"][fold]["mx"], v["ridges"][fold])  # noqa: E731  (= score.nap)
    H = {k: {int(f): x for f, x in d.items()} for k, d in json.load(open(os.path.join(HSD, "hang_so.json"), encoding="utf-8")).items()}
    tv = {int(f): x for f, x in json.load(open(os.path.join(HSD, "hs_tr3.json"))).items()}
    Md = {**M, "ver_h": ver(V["ft4vh"]), "ver_q": ver(V["ft4vq"]), "hs": H}
    return (M, Mg), (Md, {**Md, "zf": Mg["zf"], "hs": {**H, "tv": tv}})


def sau_khung(x, fu, lang, z, ft2, k, M, Mg, ghep="h") -> dict:
    """= tt.cham_tep sau khung (fu, ft2 da f16). ghep q: cot ghep di qua dau FT-4v int8 (k['ft4q'])."""
    import tt
    S = tt.S; T0 = S.n_frames(len(x)); out = np.zeros((T0, 4), np.float32); raw = None
    for chan, ft4, ver in ((0, k["ft4" + ghep], M["ver_h"]), (1, k["ft4q"], M["ver_q"])):
        f1p = S.fuse1p(fu, ft2, S.f16(ft4)); n = min(len(fu), len(f1p)); p6 = fu[:n].copy(); p6[:, :2] = f1p[:n]
        v = S.verify(x, z, p6, ver, chans=(chan,))[:, chan]
        if chan == 0:
            c = S.cot_ghep(v, x, lang, Mg)
        elif lang == "vi":
            c, raw = tt.h6_tho(v, x, M)
        else:
            c = S.cot_xoa(v, x, lang, M)
        m = min(T0, len(c)); out[:m, chan] = c[:m]; out[:m, 2 + chan] = v[:m]
    return {"P": out.astype(np.float16), "h6": raw}


def khung(K: dict, key: str, x, M, can_z: bool, can_ft2: bool) -> dict:
    """khung tt.khung, luu f16 (moi dau ra deu qua S.f16 truoc khi dung -> khong mat gi); tra float32 TU BAN LUU."""
    import tt
    if key not in K:
        K[key] = {n: np.asarray(v, np.float32).astype(np.float16) for n, v in tt.khung(x, M, can_z, can_ft2).items()}
    return {n: v.astype(np.float32) for n, v in K[key].items()}


def lech(r: dict, ref: dict) -> tuple:
    """(max|Δ| P, h6 trung?)"""
    a, b = np.asarray(r["P"], np.float32), np.asarray(ref["P"], np.float32); m = min(len(a), len(b))
    d = float(np.abs(a[:m] - b[:m]).max()) if m else 0.0
    if len(a) != len(b):
        d = max(d, 9.0)
    h, g = r["h6"], ref.get("h6")
    ok = (h is None) == (g is None) and (h is None or all(np.array_equal(np.asarray(h[k]), np.asarray(g[k]), equal_nan=True) for k in h))
    return d, ok


# ---------------------------------------------------------------- 3. kiem: che do san pham cua cay vs OOF cua cay
def kiem(a) -> None:
    import torch
    torch.set_num_threads(1)
    import tt
    from experts.P4 import common as C
    S = tt.S; items = C.items_nat(); fu = C.fuse1(); f = a.fold
    F2 = pickle.load(open(os.path.join(CAY, ".tmp_v6", "cache", f"boundary_oof_ft2_f{f}.pkl"), "rb"))
    oc = lambda n, g=False: pickle.load(open(os.path.join(GOC if g else CAY, "experts/P4/oof", f"{n}.pkl"), "rb"))  # noqa: E731
    O = {n: oc(n) for n in ("vft4vh", "vft4vq", "h32tr3_vft4v", "h6i8f_vft4v")}; Og = {n: oc(n, True) for n in ("vft4vh", "vft4vq")}
    nen = {h: pickle.load(open(os.path.join(CAY, ".tmp_v6/cache", f"boundary_oof_ft4v{h}_f{f}.pkl"), "rb")) for h in "hq"}
    doi = set()
    for p in glob.glob(os.path.join(GOC, "experts/P4/cache/n1204_int8", "ft4vh_f*_s*of*.pkl")):
        doi |= set(pickle.load(open(p, "rb")))
    rng = np.random.default_rng(0); L = []
    for lg in ("vi", "en"):
        for d_ in (True, False):
            for real in (True, False):
                c = sorted(i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["fold"] == f and it["wav"] and i in O["vft4vh"]
                           and i in F2 and i in nen["h"] and it["meta"].get("lang") == lg and bool(it["real"]) == real and (i in doi) == d_
                           and not (lg == "vi" and it["meta"].get("source") == "vss"))
                if not c:   # vd fold 1: moi tep vi doi nen 04/12 deu la vss -> o rong, bo qua
                    print(f"o rong, bo qua: {lg} doi_nen={int(d_)} that={int(real)}", flush=True); continue
                L += list(rng.choice(c, min(len(c), max(1, a.n // 8)), replace=False))
    (Mc, Mgc), (Md, Mgd) = nap(f); dmax = {}; K = {}
    print("| id | lang | that | doi nen 04/12 | FT-4v h / q vs nen cay | verify ghep / xoa cay | cot ghep TR3 / xoa H6-X0 cay | verify ghep / xoa CU (kho goc) |\n|---|---|---|---|---|---|---|---|")
    for i in L:
        it = items[i]; x = S.doc_wav(it["wav"]); lang = it["meta"]["lang"]
        k = khung(K, i, x, Mc, False, False); z, ft2, fi = C.frames(i), S.f16(F2[i]), S.f16(fu[i])
        r, rc = sau_khung(x, fi, lang, z, ft2, k, Md, Mgd)["P"].astype(np.float32), sau_khung(x, fi, lang, z, ft2, k, Mc, Mgc)["P"].astype(np.float32)

        def dd(u, v, cu, cv, ten):
            v = np.asarray(v, np.float32); m = min(len(u), len(v)); x_ = float(np.abs(u[:m, cu] - v[:m, cv]).max())
            dmax[ten] = max(dmax.get(ten, 0.0), x_); return x_
        fh = dd(S.f16(k["ft4h"]), nen["h"][i], slice(0, 2), slice(0, 2), "FT-4v h vs nen cay"); fq = dd(S.f16(k["ft4q"]), nen["q"][i], slice(0, 2), slice(0, 2), "FT-4v q vs nen cay")
        vg, vx = dd(r, O["vft4vh"][i], 2, 0, "verify ghep cay"), dd(r, O["vft4vq"][i], 3, 1, "verify xoa cay")
        cg, cx = dd(r, O["h32tr3_vft4v"][i], 0, 0, "cot ghep TR3 cay"), dd(r, O["h6i8f_vft4v"][i], 1, 1, "cot xoa cay")
        ug, ux = dd(rc, Og["vft4vh"][i], 2, 0, f"verify ghep CU ({'doi' if i in doi else 'khong doi'} nen)"), dd(rc, Og["vft4vq"][i], 3, 1, f"verify xoa CU ({'doi' if i in doi else 'khong doi'} nen)")
        print(f"| {i} | {lang} | {int(it['real'])} | {int(i in doi)} | {fh:.2e} / {fq:.2e} | {vg:.2e} / {vx:.2e} | {cg:.2e} / {cx:.2e} | {ug:.2e} / {ux:.2e} |", flush=True)
    # 2 tep thuc te ngan cung fold: CU phat lai tu khung vs tr3 CU (kiem duong cham)
    for b in [b for b in ("p4_that_ngoai_cvvi", "p4_that_ngoai_fosd", "p4_that_ngoai_cven", "p4_vangtruoc", "p4_catlang_B") if cu_tr3(b, f)][:2]:
        R = cu_tr3(b, f); tb = tt.tep_bo(b); i = min(R, key=lambda j: len(R[j]["P"])); p2 = os.path.join(C.OOF_DIR, f"ft_ft2_f{f}_{b}.pkl")
        F2b = pickle.load(open(p2, "rb")) if os.path.exists(p2) else {}; f1 = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{b}.pkl"), "rb"))
        x = S.doc_wav(tb[i][0]); fz = os.path.join(C.D.FR, i + ".npy"); z = np.load(fz).astype(np.float32) if os.path.exists(fz) else None; ft2 = F2b.get(i)
        k = khung(K, i, x, Mc, z is None, ft2 is None)
        r = sau_khung(x, S.f16(f1[i]), str(tb[i][1].get("lang", ""))[:2], k["z"] if z is None else z, S.f16(k["ft2"] if ft2 is None else ft2), k, Mc, Mgc)
        d, ok = lech(r, R[i]); dmax["thuc te CU phat lai P"] = max(dmax.get("thuc te CU phat lai P", 0.0), d)
        print(f"thuc te {b} {i}: CU phat lai tu khung vs tr3 CU: max|Δ| P {d:.2e}, h6 trung {ok}", flush=True)
        if not ok:
            dmax["thuc te CU phat lai h6"] = 1.0
    print("\nmax|Δ| theo muc:", json.dumps(dmax, indent=1), flush=True)
    json.dump(dmax, open(os.path.join(OUT, f"kiem_f{f}.json"), "w"), indent=1)
    xau = [k_ for k_ in ("verify ghep cay", "verify xoa cay", "FT-4v h vs nen cay", "FT-4v q vs nen cay", "thuc te CU phat lai P", "thuc te CU phat lai h6")
           if dmax.get(k_, 0.0) > a.tol]
    if xau:
        sys.exit(f"KIEM TRUOT (> {a.tol}): {xau}")
    print("KIEM QUA", flush=True)


# ---------------------------------------------------------------- 4. cham bo thuc te
def cu_tr3(bo: str, fold: int) -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(TR_CU, f"{bo}_f{fold}_s*of*.pkl"))):
        out.update(pickle.load(open(p, "rb")))
    return out


def bo_cua(fold: int) -> list:
    """tt_rows chi giu fold 1-4 o bo thuong; p4_dieukien_kenh du fold. Khong cham __goc: harness khong co day_ft_w6b2m3_..__goc
    -> 'goc cham lai cung che do: 0 tep' -> dong :goc dung OOF natvi (cay) — nhu w6b2m3lt0."""
    return [b for b in BO if fold or b == "p4_dieukien_kenh"]


def ke_hoach(fold: int, chi: str, nshard: int) -> list:
    """[[(bo, id)] x nshard]: tep CU tr3 fold k (dung tap tep CU, ke ca mau con dieu kien), tach that / sua, chia deu theo thoi luong (LPT)."""
    import tt
    from experts.P4 import do_dieu_kien as DK
    L = []
    for b in bo_cua(fold):
        tb, R = tt.tep_bo(b), cu_tr3(b, fold)
        L += [(len(R[i]["P"]), b, i) for i in R if (DK.op_of(tb[i][3]) == "that") == (chi == "that")]
    sh, tai = [[] for _ in range(nshard)], np.zeros(nshard)
    for n, b, i in sorted(L, key=lambda x: (-x[0], x[1], x[2])):
        k = int(np.argmin(tai)); sh[k].append((b, i)); tai[k] += n
    return [sorted(s) for s in sh]


def cham(a) -> None:
    import torch
    torch.set_num_threads(1)
    import tt
    from experts.P4 import common as C
    S = tt.S; f = a.fold
    sh = ke_hoach(f, a.chi, a.nshard)[a.shard]
    kp = os.path.join(KD, a.chi, f"f{f}_s{a.shard}of{a.nshard}.pkl"); K = pickle.load(open(kp, "rb")) if os.path.exists(kp) else {}
    od = os.path.join(OUT, f"tr3_{a.ghep}")
    op = lambda b: os.path.join(od, f"{b}_f{f}_s{a.chi}{a.shard}of{a.nshard}.pkl")  # noqa: E731  (khop tt.gop_bo glob <bo>_f[0-9]_s*of*.pkl)
    O = {b: (pickle.load(open(op(b), "rb")) if os.path.exists(op(b)) else {}) for b in {b for b, _ in sh}}
    op2 = lambda b: os.path.join(OUT, "tr3_cuthay", f"{b}_f{f}_s{a.chi}{a.shard}of{a.nshard}.pkl")  # noqa: E731  (CU' : tep thieu FT-2 fp)
    O2 = {b: (pickle.load(open(op2(b), "rb")) if os.path.exists(op2(b)) else {}) for b in O}; n_th, d_th = 0, 0.0
    (Mc, Mgc), (Md, Mgd) = nap(f)
    tb = functools.lru_cache(None)(tt.tep_bo)
    f1 = functools.lru_cache(None)(lambda b: C.fuse1() if b.endswith("__goc") else pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{b}.pkl"), "rb")))
    f2 = functools.lru_cache(None)(lambda b: {} if b.endswith("__goc") else (lambda p: pickle.load(open(p, "rb")) if os.path.exists(p) else {})(
        os.path.join(C.OOF_DIR, f"ft_ft2_f{f}_{b}.pkl")))
    cu = functools.lru_cache(None)(lambda b: cu_tr3(b, f))
    t0, giay, moi, n_cu, d_cu, h_cu, lu = time.time(), 0.0, 0, 0, 0.0, 0, time.time()
    for n, (b, i) in enumerate(sh):
        if i in O[b]:
            continue
        wav, meta, fo, _ = tb(b)[i]; assert fo == f, (b, i, fo)
        fz = os.path.join(C.D.FR, i + ".npy"); z = np.load(fz).astype(np.float32) if os.path.exists(fz) else None; ft2 = f2(b).get(i)
        x = S.doc_wav(wav); lang = str(meta.get("lang", ""))[:2]; key = f"{b}|{i}"; moi += key not in K
        if a.ghep == "q":
            assert key in K, f"thieu khung {key} (cot ghep int8 chi doc cache khung)"
        k = khung(K, key, x, Mc, z is None, ft2 is None)
        z_, ft2_, fu = (k["z"] if z is None else z), S.f16(k["ft2"] if ft2 is None else ft2), S.f16(f1(b)[i])
        O[b][i] = sau_khung(x, fu, lang, z_, ft2_, k, Md, Mgd, a.ghep); giay += len(x) / 16000
        if a.ghep == "h" and ft2 is None:                                  # FT-2 dau thay (_ft2_thay): CU' luu rieng, do lech so tr3 CU
            O2[b][i] = sau_khung(x, fu, lang, z_, ft2_, k, Mc, Mgc); n_th += 1; d_th = max(d_th, lech(O2[b][i], cu(b)[i])[0])
        elif a.ghep == "h":                                                # CU phat lai tu cung khung (goi CU) phai trung tr3 CU
            d, ok = lech(sau_khung(x, fu, lang, z_, ft2_, k, Mc, Mgc), cu(b)[i]); n_cu += 1; d_cu = max(d_cu, d); h_cu += not ok
            if d > 1e-3 or not ok:
                print(f"  CU LECH {b} {i}: max|Δ| P {d:.3e}, h6 trung {ok}", flush=True)
        if n % 10 == 9 or time.time() - lu > 600:
            if a.ghep == "h":
                luu(K, kp)
            for bb in O:
                luu(O[bb], op(bb))
                if O2[bb]:
                    luu(O2[bb], op2(bb))
            lu = time.time()
            print(f"  {n + 1}/{len(sh)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s (RTF {(time.time() - t0) / max(giay, 1):.3f}); CU phat lai {n_cu} tep max|Δ| {d_cu:.2e}, h6 lech {h_cu}", flush=True)
    if a.ghep == "h":
        luu(K, kp)
    for bb in O:
        luu(O[bb], op(bb))
        if O2[bb]:
            luu(O2[bb], op2(bb))
    print(f"cham fold {f} {a.chi} shard {a.shard}/{a.nshard} ghep {a.ghep}: {len(sh)} tep, khung moi {moi}, {giay:.0f} s am, {time.time() - t0:.0f} s; "
          f"CU phat lai {n_cu} tep: max|Δ| P {d_cu:.2e}, h6 lech {h_cu}; FT-2 dau thay (CU' luu tr3_cuthay) {n_th} tep: max|Δ| CU' vs tr3 CU {d_th:.2e}", flush=True)


# ---------------------------------------------------------------- 5. harness
def doc_P(bo: str, ghep: str, goc: str = "") -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(goc or OUT, f"tr3_{ghep}", f"{bo}_f[0-9]_s*of*.pkl"))):
        out.update(pickle.load(open(p, "rb")))
    return out


def tt_(a) -> None:
    for k, v in ENV.items():
        os.environ.setdefault(k, v)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import bao_kv as B
    import ft8_tt
    import tt
    import v18
    from experts.P4 import common as C
    B.FT = ft8_tt; goc = B.tt.oof
    B.tt.oof = lambda n_: goc("h6w6b2m3_vft4v" if n_ == "h6ftbe_vft4v" else n_)   # = luoi_tt chay --nat h6w6b2m3_vft4v
    if not a.cu:
        ft8_tt.HSF = os.path.join(HSD, "hs_ft_w6b2m3.json")
        tt.S.WD = HSD                                                       # bao_kv.bo_diem doc hang_so.json["h6"] (M6) tu day; harness khong nap mo hinh
        tt.gop_bo = lambda bo, ten="tr3": doc_P(bo, a.ghep)
    thay = getattr(a, "thay", "")
    if thay:                                                               # CU' = CU, rieng tep thieu FT-2 fp lay P phat lai voi dau FT-2 thay (_ft2_thay)
        g0 = tt.gop_bo
        tt.gop_bo = lambda bo, ten="tr3": {**g0(bo, ten), **doc_P(bo, "cuthay", thay)}
    v18.CD = OUT; os.makedirs(OUT, exist_ok=True)
    id_bo = {i: b for b in BO for i in tt.tep_bo(b)}
    kt0, cap = B.ket_tep, {}
    a2x = getattr(a, "a2x", "")
    if a2x:                                                                # giai ma A2X + A1R (thuoc cuoi) thay decode_file cua harness
        kt0, tim = a2x_harness(B, tt, a2x)

    def ket_tep(scores, th, recs, cond_of):                                 # ghi tung tep that: bao?, kenh cua dong 03 (via), max cot / nguong
        out = kt0(scores, th, recs, cond_of)
        for k in out:
            if k["op"] != "that" or k["cond"] in ("nat", "vss"):
                continue
            r = next(x for x in recs if x["id"] == k["id"]); fo = C.D.person_fold(r["meta"]); t = th[(r["meta"]["lang"], fo)]
            P = np.asarray(scores[k["id"]], np.float32); mx = P[:, :2].max(0)
            if a2x:
                rows, T = tim(k["id"], scores[k["id"]]); t = T[(r["meta"]["lang"], fo)]
            else:
                rows = C.D.decode_file(P, t, len(P) * C.DT)
            bo = id_bo.get(k["id"], "?") if k["cond"] == "x" else f"p4_dieukien_kenh:{k['cond']}"
            cap[f"{bo}|{k['id']}"] = {"bo": bo, "lang": k["lang"], "fold": int(fo), "bao": bool(k["bao"]),
                                     "g": any(x_["via"] == "ranh_gioi_ghep" for x_ in rows), "x": any(x_["via"] == "ranh_gioi_xoa" for x_ in rows),
                                     "m": [float(mx[0]), float(mx[1])], "t": [float(t[0]), float(t[1])]}
        return out
    B.ket_tep = ket_tep
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=BO, tag="_" + a.ten, cong=[]))
    json.dump(cap, open(os.path.join(OUT, f"bat_{a.ten}.json"), "w"))
    if a.cu and not a2x:                                                   # kiem driver: phai trung tt_rows_w6b2m3lt0 (05/12, cung ma + manifest)
        x, y = (json.load(open(p)) for p in (os.path.join(GOC, "experts/P4/cache/n1118_vong/tt_rows_w6b2m3lt0.json"), os.path.join(OUT, f"tt_rows_{a.ten}.json")))
        k = [q for q in x if q.endswith("|FBGE_FTBE")]; l_ = [q for q in k if x[q] != y.get(q)]
        print(f"driver CU vs tt_rows_w6b2m3lt0: {len(k) - len(l_)}/{len(k)} bo khop; lech {l_}", flush=True)
        dk = lambda q: q.startswith("p4_dieukien_kenh") and ":goc|" not in q  # noqa: E731
        if thay:                                                           # CU': chi o dieu kien (tru :goc) duoc lech
            print(f"CU' (FT-2 dau thay): o dieu kien lech {[q for q in l_ if dk(q)]}", flush=True); l_ = [q for q in l_ if not dk(q)]
        if l_:
            sys.exit(1)


# ---------------------------------------------------------------- 5b. giai ma A2X + A1R (thuoc cuoi) cho harness
# A2X = wx.giai_ma("A2X") = KCD.patch_a1 (A1: chon lai mep dong ghep, ZA1_PKL) + wx.patch_x (A2X: tep <= 20 s ha nguong ghep q - q2, them dong
# cap; en lay dinh tren max(cot 0, cot 1)); ca hai va F9.Ctx9.rows03. A1R = ZA1_PKL tro toi giai_ma_hoc_<bound>.pkl (gmh.py do).
# Thuoc cuoi = F9.PHAN_VI "higher" (gmh.py do). Harness khong co Ctx9 -> dung Ctx9 "tay" (Ctx9.__new__) chi gom cac truong rows03 / th / t can:
# PB = fuse1 (T, 6) voi cot 0, 1 thay bang diem harness, f16 (= ghep_thu replace); nguong = tep that natvi (Ctx9.real) cua chinh diem harness.
def pb1(base, c0, c1) -> np.ndarray:
    """= ghep_thu.merge_frames (mode replace) cho 1 tep: tung cot cat ve ngan hon, phan con lai tu nen; f16 roi f32 (= Ctx9.PB)."""
    Q = np.asarray(base, np.float32).copy()
    for c, L in ((0, c0), (1, c1)):
        L = np.asarray(L, np.float32); n = min(len(Q), len(L)); Q[:n, c] = L[:n]
    return Q.astype(np.float16).astype(np.float32)


def ctx_tay(PB: dict, lang: dict, fold: dict, real: list):
    from v6.boundary import fuse9 as F9
    c = F9.Ctx9.__new__(F9.Ctx9)
    c.ids, c.PB, c.lang, c.fold, c.real = list(PB), PB, lang, fold, list(real)
    c._th, c._r3, c._rr = {}, {}, {}
    c.mb = {i: PB[i][:, :2].max(0) for i in c.real}
    return c


def a2x_rows(ctx, za1: str, q: float = 0.005) -> tuple:
    """({id: dong 03}, {(lang, fold): (nguong ghep, nguong xoa) tai q}) duoi A2X + A1R(za1), PHAN_VI higher; tra lai trang thai cu."""
    from v6.boundary import fuse9 as F9
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    pv, z0 = F9.PHAN_VI, KCD.ZA1_PKL
    F9.PHAN_VI, KCD.ZA1_PKL = "higher", za1
    u = wx.giai_ma("A2X")
    try:
        R = ctx.rows03(q)
        t = [ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, q) for c in (0, 1)]
    finally:
        u(); F9.PHAN_VI, KCD.ZA1_PKL = pv, z0
    return R, {k: (t[0][k], t[1][k]) for k in t[0]}


def _khoa(rows: list) -> list:
    return [(round(float(x["start"]), 6), round(float(x["end"]), 6), x["via"], x["level2"]) for x in rows]


def a2x_harness(B, tt, za1: str) -> tuple:
    """Boc B.main: truoc khi harness chay, moi ban: S = natvi (B.nat) + moi bo (B.bo_diem) -> Ctx9 tay -> dong A2X + A1R.
    Tra (ket_tep thay B.ket_tep, tim(id, P) -> (dong, nguong)); tim kiem P harness dua vao TRUNG HET voi P da giai (khong thi dung)."""
    from v6.boundary import detect as D
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    from experts.P4 import common as C
    from experts.P4 import do_dieu_kien as DK
    G2, CUR = {}, [None]
    m0 = B.main
    m_nat = B.muc_nat                                                      # 06/12: ghi ban DANG cham — bao_kv.main goi muc_nat(ban) dau moi vong ban, truoc moi ket_tep
    def muc_nat_(ban):                                                     # -> tim lay dong A2X cua DUNG ban do: cung P mot tep van co the khac dong vi nguong A2X tinh
        if ban in G2:                                                      #    tren CA ban (tep that natvi), khong chi tep do (v6naten_giong_cuc_bo_0052, 9b_tt_94).
            CUR[0] = ban                                                   #    (khong boc bo_diem: v18.tt_bang goi no voi ten ban khac)
        return m_nat(ban)
    B.muc_nat = muc_nat_

    def main_():
        av = sys.argv; bans = av[av.index("--ban") + 1: av.index("--md")]; bos = av[av.index("--bo") + 1:]
        items = D.load_items(); nat = [i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc"]
        drop = F9.ids_bo(items, nat, F9.BO_NGUON)
        f1 = dict(C.fuse1()); lang, fold = {}, {}
        for b in bos:
            p = os.path.join(C.OOF_DIR, f"fuse1_{b}.pkl")
            if os.path.exists(p):
                f1.update(pickle.load(open(p, "rb")))
            for i, v in tt.tep_bo(b).items():
                lang[i], fold[i] = str(v[1].get("lang", ""))[:2], int(v[2])
        for i in nat:
            it = items[i]; lang[i] = str(it["meta"].get("lang") or ("en" if it["set"] == "v6naten" else "vi"))[:2]; fold[i] = it["fold"]
        for ban in bans:
            S = {}
            for src in [("nat", None)] + [(b, x) for b in bos for x in ((b, b + "__goc") if b == "p4_dieukien_kenh" else (b,))]:
                for i, P in (B.nat(ban) if src[0] == "nat" else B.bo_diem(ban, src[1])).items():
                    P = np.asarray(P, np.float32)
                    assert i not in S or np.array_equal(S[i], P), f"a2x: {i} hai bo khac diem"
                    S[i] = P
            real = [i for i in nat if i in S and items[i]["real"] and items[i]["set"] in F.NAT_SETS and i not in drop
                    and str(items[i]["meta"].get("person") or items[i]["meta"].get("speaker")) not in F9.LOAI_NGUOI]
            thieu = [i for i in S if i not in f1]
            assert not thieu, f"a2x: thieu fuse1 (cot 2-5) {len(thieu)} tep, vd {thieu[:3]}"
            PB = {i: pb1(f1[i], S[i][:, 0], S[i][:, 1]) for i in S}
            t0 = time.time(); R, T = a2x_rows(ctx_tay(PB, {i: lang[i] for i in S}, {i: fold[i] for i in S}, real), za1)
            G2[ban] = (S, R, T)
            print(f"a2x {ban}: {len(S)} tep ({len(real)} tep that natvi dat nguong), giai {time.time() - t0:.0f} s, ZA1 {za1}", flush=True)
        m0()
    B.main = main_

    def tim(i, P):
        P = np.asarray(P, np.float32)
        if CUR[0] in G2:                                                   # ban dang cham: P phai trung diem da giai cua chinh ban do
            S, R, T = G2[CUR[0]]
            assert i in S and np.array_equal(S[i], P), f"a2x: {i} khong trung diem da giai cua ban {CUR[0]}"
            return R[i], T
        hit = [b for b, (S, _, _) in G2.items() if i in S and np.array_equal(S[i], P)]
        assert hit, f"a2x: {i} khong trung diem da giai"
        assert all(_khoa(G2[b][1][i]) == _khoa(G2[hit[0]][1][i]) for b in hit[1:]), f"a2x: {i} trung diem nhieu ban ma dong khac"
        return G2[hit[0]][1][i], G2[hit[0]][2]

    def ket_tep(scores, th, recs, cond_of):                                 # = bao_kv.ket_tep / DK.cham_tep, dong lay tu A2X
        ket = []
        for r in recs:
            i = r["id"]
            if i not in scores:
                continue
            rows = tim(i, scores[i])[0]
            eds = [e for e in r["meta"].get("edits", []) if str(e.get("level2", "")).startswith("03")]
            ket.append({"cond": cond_of(r), "lang": r["meta"]["lang"], "op": DK.op_of(r["kind"]),
                        "bat": (all(RC.edit_detected(e, rows) for e in eds) if eds else None), "bao": bool(rows), "id": i})
        return ket
    return ket_tep, tim


def a2x_kiem(a) -> None:
    """Kiem tren natvi (bound gmh): (a) pb1 tu OOF = PB cua bound ghep_thu; (b) Ctx9 tay = Ctx9 that (cung PB) duoi A2X + A1R: dong 03 trung
    tung tep; (c) Ctx9 that + wx.do_bound = so gmh cuoi_A1R (moi chi so). Lech -> exit 1."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4 import common as C
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    oof = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))  # noqa: E731
    g, x, f1 = oof(a.cot0), oof(a.cot1), C.fuse1()
    ctx = F9.Ctx9(a.bnd, a.bnd, "h2", F.NAT_SETS, drop_real_src=("vss",))
    da = max(float(np.abs(pb1(f1[i], np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]) - ctx.PB[i]).max()) for i in ctx.ids)
    print(f"(a) PB tu {a.cot0}:0 + {a.cot1}:1 + fuse1 vs bound {a.bnd}: {len(ctx.ids)} tep, max|Δ| {da:.2e}", flush=True)
    PB = {i: pb1(f1[i], np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]) for i in ctx.ids}
    R0 = a2x_rows(ctx, a.a2x)[0]; R1 = a2x_rows(ctx_tay(PB, ctx.lang, ctx.fold, ctx.real), a.a2x)[0]
    lech = [i for i in ctx.ids if _khoa(R0[i]) != _khoa(R1[i])]
    bao = {lg: (sum(bool(R0[i]) for i in ctx.real if ctx.lang[i] == lg), sum(1 for i in ctx.real if ctx.lang[i] == lg)) for lg in ("vi", "en")}
    print(f"(b) Ctx9 tay vs Ctx9 that, A2X + A1R: {len(ctx.ids)} tep, tep lech dong 03: {len(lech)} {lech[:5]}; tep that bi bao (dong 03): "
          + ", ".join(f"{lg} {k}/{n}" for lg, (k, n) in bao.items()), flush=True)
    del ctx
    z0 = (F9.PHAN_VI, F.TACH_XOA, KCD.ZA1_PKL); wx.BAND = (); F9.PHAN_VI, F.TACH_XOA, KCD.ZA1_PKL = "higher", True, a.a2x   # = gmh.py do, nhanh A1R
    try:
        r = wx.do_bound(a.bnd, {"A2X"})
    finally:
        F9.PHAN_VI, F.TACH_XOA, KCD.ZA1_PKL = z0
    ref = json.load(open(a.gmh)); dc = max(abs(float(r[("A2X", 0.005, lg)][k]) - float(v)) for lg in ("vi", "en") for k, v in ref[lg].items())
    print(f"(c) wx.do_bound A2X + A1R vs {a.gmh}: max|Δ| moi chi so {dc:.2e}; vu oan v03 vi {r[('A2X', 0.005, 'vi')]['v03']} / en {r[('A2X', 0.005, 'en')]['v03']}", flush=True)
    if da > 1e-3 or lech or dc > 1e-9:
        sys.exit("A2X KIEM TRUOT")
    print("A2X KIEM QUA", flush=True)


# ---------------------------------------------------------------- 6. bang CU vs DU
O_ =["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]


def bang(a) -> None:
    R0, R1 = (json.load(open(p)) for p in (a.cu_rows, a.du_rows))
    C0, C1 = (json.load(open(p)) for p in (a.cu_bat, a.du_bat))
    keys = [k for k in R0 if k.endswith("|FBGE_FTBE") and k in R1 and k.startswith(a.bo_loc)]
    tinh = lambda c: (c["fold"] >= 1 or c["bo"].startswith("p4_dieukien_kenh")) and c["bo"].startswith(a.bo_loc)  # noqa: E731  (luat tt_rows)
    C0 = {k: v for k, v in C0.items() if tinh(v)}; C1 = {k: v for k, v in C1.items() if tinh(v)}
    L = [f"## Kết quả ({a.nhan})", "", "Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` "
         "(bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.", ""]
    L += ["### Tổng theo ngôn ngữ", "", "| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |", "|---|---|---|---|---|---|---|"]
    for j, lg in ((3, "vi"), (7, "en")):
        a0 = sum(R0[k][j][0] for k in keys if R0[k][j]); a1 = sum(R1[k][j][0] for k in keys if R1[k][j]); n = sum(R0[k][j][1] for k in keys if R0[k][j])
        kn = lambda C: [sum(1 for c in C.values() if c["lang"] == lg and c["bao"] and c["g"] == g_ and c["x"] == x_) for g_, x_ in ((1, 0), (0, 1), (1, 1))]  # noqa: E731
        L.append(f"| {lg} | {n} | {a0} ({a0 / n:.1%}) | {a1} ({a1 / n:.1%}) | {(a1 - a0) / n * 100:+.2f} | {' / '.join(map(str, kn(C1)))} | {' / '.join(map(str, kn(C0)))} |")
    L += ["", "### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)", "", "| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |", "|---|---|---|---|---|"]
    by = lambda C, b, lg, ch: sum(1 for c in C.values() if c["bo"] == b and c["lang"] == lg and c["bao"] and c[ch])  # noqa: E731
    for k in keys:
        b = k.split("|")[0]; c = []
        for j, lg in ((3, "vi"), (7, "en")):
            u, v = R0[k][j], R1[k][j]
            if not u or not u[1]:
                c += ["-", "-"]; continue
            c += [f"{u[0]}/{u[1]} → {v[0]}/{v[1]}" + (f" (**{v[0] - u[0]:+d}**)" if v[0] != u[0] else ""), f"{by(C1, b, lg, 'g')} / {by(C1, b, lg, 'x')}"]
        L.append(f"| {b} | " + " | ".join(c) + " |")
    if not a.chi_that:                                                     # bao giua: tep sua chua cham -> khong in bang bat
        L += ["", "### Bắt trên tệp sửa của bộ thực tế (thay / chèn / xoá), CU → DU", "", "| bộ | " + " | ".join(n for n in O_ if "vu oan" not in n) + " |", "|---|" + "---|" * 6]
    for k in ([] if a.chi_that else keys):
        c =[f"{R0[k][j][0]}/{R0[k][j][1]} → {R1[k][j][0]}/{R1[k][j][1]}" if R0[k][j] and R1[k][j] and R0[k][j][1] else "-" for j in (0, 1, 2, 4, 5, 6)]
        if any(x != "-" for x in c):
            L.append(f"| {k.split('|')[0]} | " + " | ".join(c) + " |")
    doi = sorted(k for k in set(C0) & set(C1) if C0[k]["bao"] != C1[k]["bao"])
    L += ["", f"### Tệp thật đổi trạng thái ({len(doi)} tệp; + = DU mới báo, − = DU hết báo)", "",
          "| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |", "|---|---|---|---|---|---|---|---|"]
    for k in doi:
        u, v = C0[k], C1[k]; kenh = ("G" if (v if v["bao"] else u)["g"] else "") + ("X" if (v if v["bao"] else u)["x"] else "")
        L.append(f"| {'+' if v['bao'] else '−'} | {v['bo']} | `{k.split('|', 1)[1]}` | {v['lang']} | {v['fold']} | {kenh} | "
                 f"{u['m'][0]:.4f} / {u['t'][0]:.4f} → {v['m'][0]:.4f} / {v['t'][0]:.4f} | {u['m'][1]:.4f} / {u['t'][1]:.4f} → {v['m'][1]:.4f} / {v['t'][1]:.4f} |")
    # muc 6b theo CONTEXT #480: vu oan moi ngon ngu tang <= 1 diem % so nen cung manifest + khong bo nao them >= 3 tep that bi bao
    vu = {}
    for j, lg in ((3, "vi"), (7, "en")):
        a0 = sum(R0[k][j][0] for k in keys if R0[k][j]); a1 = sum(R1[k][j][0] for k in keys if R1[k][j]); n = sum(R0[k][j][1] for k in keys if R0[k][j]); vu[lg] = (a0, a1, n)
    them = [f"{k.split('|')[0]} {lg}: +{R1[k][j][0] - R0[k][j][0]}" for k in keys for j, lg in ((3, "vi"), (7, "en")) if R0[k][j] and R1[k][j] and R1[k][j][0] - R0[k][j][0] >= 3]
    ok = all((v[1] - v[0]) / v[2] <= 0.01 for v in vu.values()) and not them
    L += ["", "### Mục 6b (định nghĩa #480, chỉ để thông tin)", "",
          "- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: " + "; ".join(f"{lg} {v[0]}/{v[2]} → {v[1]}/{v[2]} ({(v[1] - v[0]) / v[2] * 100:+.2f})" for lg, v in vu.items()),
          f"- không bộ nào thêm ≥ 3 tệp thật bị báo: {'không có' if not them else '; '.join(them)}", f"- ⇒ 6b (#480): **{'QUA' if ok else 'TRƯỢT'}**", ""]
    s = "\n".join(L); print(s); open(a.md, "a", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["hs", "kiem", "cham", "tt", "bang", "a2x_kiem"])
    ap.add_argument("--fold", type=int, default=1); ap.add_argument("--chi", choices=["that", "sua"], default="that")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--ghep", choices=["h", "q"], default="h")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--tol", type=float, default=1e-3); ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--xoa_tu", default=""); ap.add_argument("--ten", default="w6b2m3du"); ap.add_argument("--md"); ap.add_argument("--cu", action="store_true")
    ap.add_argument("--cu_rows"); ap.add_argument("--du_rows"); ap.add_argument("--cu_bat"); ap.add_argument("--du_bat"); ap.add_argument("--nhan", default="CU → DU")
    ap.add_argument("--chi_that", action="store_true"); ap.add_argument("--bo_loc", default=""); ap.add_argument("--thay", default="")
    ap.add_argument("--a2x", default=""); ap.add_argument("--bnd", default="gt_p4_w6b2m3_vft4v_ns005"); ap.add_argument("--cot0", default="fbgme3_vft4v")
    ap.add_argument("--cot1", default="h6w6b2m3_vft4v"); ap.add_argument("--gmh", default="")
    a = ap.parse_args()
    {"hs": hs, "kiem": kiem, "cham": cham, "tt": tt_, "bang": bang, "a2x_kiem": a2x_kiem}[a.cmd](a)
