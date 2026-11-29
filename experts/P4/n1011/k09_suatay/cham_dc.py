# -*- coding: utf-8 -*-
"""k09 huong B: dau cong cu cat thanh DAC TRUNG + UNG VIEN cua verify (mot ngan sach). Lop boc cham_bo_moi (khong sua tep goc):
  - moi ung vien (t, c) them 8 cot: max diem dc (k09_suatay_dc*, OOF) +-3 khung; ung vien dau cat gan nhat +-3 khung (co / khong, llr, do sau,
    gai LPC, tach san nhieu, chuoi 0, kieu) — NaN neu khong co;
  - them toi da 4 ung vien XOA tai dinh dc >= 0,05 cach ung vien xoa san co >= MAXD (dac trung verify tinh day du tai do);
  - --them-hoc p4_catlang_A (dev, OOF theo fold nguoi noi) de verify thay ca cat-giua-lang va ban rut_lang (01);
  - p6 catlang_A = oof/k09_suatay_fu_<tag>_p4_catlang_A.pkl (ft_catA.py); C.danh_gia tat (khong ghi LEDGER); bang MOPHONG ghi vao cache k09.
  .venv/bin/python -m experts.P4.n1011.k09_suatay.cham_dc --ban k09_suatay_vdc --p6-tron ft4v --cham-nat --them-hoc p4_catlang_A --bo ... --jobs 1
  .venv/bin/python -m experts.P4.n1011.k09_suatay.cham_dc so --arm k09_suatay_vdc:vft4v k09_suatay_vdcs1:vft4vs1    -> cache/.../CONG_B.md, cong_b.json
  .venv/bin/python -m experts.P4.n1011.k09_suatay.cham_dc selftest"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

from experts.P4 import arm_verify as V
from experts.P4 import cham_bo_moi as CB
from experts.P4 import common as C
from experts.P4.lo_chu_v import fk
from experts.P4.n1011.k09_suatay import dau_cat as K

NX = 8
DC: dict = {}
CAND: dict = {}
_ORIG = V.file_feats


def nap(bos: list) -> None:
    DC.update(K._nap(f"{K.KHOA}_dc")); CAND.update(pickle.load(open(os.path.join(K.CDIR, "dt_nat.pkl"), "rb")))
    for b in bos:
        pd, pc = os.path.join(C.OOF_DIR, f"{K.KHOA}_dc_{b}.pkl"), os.path.join(K.CDIR, f"dt_{b}.pkl")
        assert os.path.exists(pd) and os.path.exists(pc), f"thieu dac trung dau cat cho {b} (chay dau_cat tinh / hoc truoc)"
        DC.update(K._nap(f"{K.KHOA}_dc_{b}")); CAND.update(pickle.load(open(pc, "rb")))


def cot_them(i: str, t: np.ndarray, T: int) -> np.ndarray:
    """(N, NX) dac trung dau cat tai cac khung ung vien t (ham thuan tren DC / CAND)."""
    d = np.asarray(DC.get(i, np.zeros(0)), np.float32)
    ct, cX = (CAND[i][0], CAND[i][1]) if i in CAND else (np.zeros(0, np.int64), np.zeros((0, K.NFD), np.float32))
    cf = np.array([fk(int(s)) for s in ct], np.int64)
    out = np.full((len(t), NX), np.nan, np.float32)
    for r, tt in enumerate(t):
        tt = int(tt)
        seg = d[max(0, tt - 3):tt + 4]
        out[r, 0] = float(seg.max()) if len(seg) else 0.0
        if len(cf):
            k = int(np.argmin(np.abs(cf - tt)))
            if abs(cf[k] - tt) <= 3:
                x = cX[k]
                out[r, 1:] = [1.0, x[0], x[4], x[6], x[9], x[15], x[16]]
                continue
        out[r, 1] = 0.0
    return out


def feats_dc(i: str, it: dict, p6: np.ndarray, surp, aug_seed=None) -> dict:
    o = _ORIG(i, it, p6, surp, aug_seed)
    T = o["T"]
    d = np.asarray(DC.get(i, np.zeros(0)), np.float32)[:T]
    co = o["t"][o["c"] == 1]
    moi = [int(t) for t in C.peaks(d, k=4, floor=0.05) if not len(co) or np.abs(co - t).min() >= C.D.MAXD] if len(d) else []
    if moi:
        import soundfile as sf
        x, _ = sf.read(it["wav"], dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
        z = C.frames(i)
        X2 = np.array([V.peak_feats(x, z, p6[:T], surp, t, 1) for t in moi], np.float32).reshape(-1, V.NF)
        o = {"X": np.vstack([o["X"], X2]), "y": np.concatenate([o["y"], [V.labels_at(it["meta"], t, 1) for t in moi]]).astype(np.int8),
             "t": np.concatenate([o["t"], moi]).astype(np.int32), "c": np.concatenate([o["c"], [1] * len(moi)]).astype(np.int8), "T": T}
    return {**o, "X": np.hstack([o["X"], cot_them(i, o["t"], T)])}


def chay() -> None:
    argv = sys.argv[1:]
    bos = argv[argv.index("--bo") + 1:] if "--bo" in argv else []
    bos = [b for b in bos if not b.startswith("--")]
    them = argv[argv.index("--them-hoc") + 1] if "--them-hoc" in argv else ""
    tag = argv[argv.index("--p6-tron") + 1]
    nap(sorted(set(bos + ([them] if them else []))))
    for b in set(bos + ([them] if them else [])):                       # p6 cho bo khong co fu_<tag>_<bo> chuan (catlang_A) tu ft_catA.py
        p = os.path.join(C.OOF_DIR, f"{K.KHOA}_fu_{tag}_{b}.pkl")
        if not os.path.exists(os.path.join(C.OOF_DIR, f"fu_{tag}_{b}.pkl")):
            assert os.path.exists(p), f"thieu p6 {p} (chay ft_catA.py chambo + fu)"
            CB.P6_OV[b] = pickle.load(open(p, "rb"))
    V.file_feats = feats_dc
    C.danh_gia = lambda *a, **k: {}                                   # khong ghi LEDGER chung
    C.DEM = K.CDIR                                                     # bang MOPHONG_<ban>_<bo>.md vao cache k09
    sys.argv = [sys.argv[0]] + argv
    CB.main()


# ---------------- so sanh DK (dev proxy) ----------------
def so(arms: list, bao: bool = False) -> None:
    """arms: ['<ban moi>:<nen>']. Dev (bao=False): DK nguong tep that KHONG VSS fold khac 0,4 %/cot rieng moi ban; nat + p4_catlang_A (nen fcombo,
    khong co vft4v o bo nay) + p4_suatay_mophong -> CONG_B.md + cong_b.json. Bao (bao=True): nguong moi tep that (quy uoc MOPHONG / T4.7),
    cac bo BO_BAO + suatay_mophong -> BAO_B.md."""
    it = C.items_nat(); real = K.real_nat(it, vss=bao); rn = K.recs_nat(it)
    from experts.P4 import do_dieu_kien as DK
    L = [f"# k09 hướng B — verify + đặc trưng dấu cắt ({'bảng báo, ngưỡng mọi tệp thật (quy ước MOPHONG / T4.7)' if bao else 'DK proxy dev, ngưỡng tệp thật không VSS'}"
         " fold khác 0,4 %/cột, tự ghi)", ""]
    kq = {}
    for spec in arms:
        moi, nen = spec.split(":")
        bl = [("nat", moi, nen, nen)] + ([(b, f"{moi}_{b}", f"{nen}_{b}", nen) for b in ("p4_suatay_mophong",) + K.BO_BAO] if bao else
                                         [("p4_suatay_mophong", f"{moi}_p4_suatay_mophong", f"{nen}_p4_suatay_mophong", nen),
                                          ("p4_catlang_A", f"{moi}_p4_catlang_A", "fcombo_p4_catlang_A", "fcombo_v_vbal")])
        th_m = DK.nguong(K._nap(moi), real, 0.004)
        res = {}
        for ten, ban, ref, nat_ref in bl:
            if not (os.path.exists(os.path.join(C.OOF_DIR, ban + ".pkl")) and os.path.exists(os.path.join(C.OOF_DIR, ref + ".pkl"))):
                continue
            rc = rn if ten == "nat" else K.recs_bo(ten)
            for lab, th, bo in (("base", DK.nguong(K._nap(nat_ref), real, 0.004), ref), ("moi", th_m, ban)):
                for k, v in K._bat(K._nap(bo), rc, th).items():
                    res.setdefault(k, {})[lab] = v
        r = {k: (len(v["base"]), sum(v["base"]), sum(v.get("moi", []))) for k, v in res.items() if "base" in v}
        if bao:
            L += [f"## {moi} vs {nen}", "", "| bộ | ngôn ngữ | n | base | mới |", "|---|---|---|---|---|"]
            for nh in sorted({k[0].split("_S")[0].split("_rut")[0] for k in r}):
                for lg in ("vi", "en"):
                    n, b0, b1 = K._gom(r, lambda x: x.split("_S")[0].split("_rut")[0] == nh, ("thay", "chen", "xoa"), lg)
                    if n:
                        L.append(f"| {nh} | {lg} | {n} | {b0:.1%} | {b1:.1%} |")
            L += ["", "Chi tiết:", ""] + K._bang(r) + [""]
            continue
        dev = [100 * (b1 - b0) for b0, b1 in (K._gom(r, lambda x: x.startswith("p4_catlang_A") and "rut_lang" not in x, ("xoa",))[1:],
                                             K._gom(r, "p4_suatay_mophong", ("xoa",))[1:])]
        nat_min = min(100 * (b1 - b0) for lg in ("vi", "en") for ops in (("xoa",), ("thay", "chen")) for _, b0, b1 in [K._gom(r, "nat", ops, lg)])
        rut = 100 * (lambda g: g[2] - g[1])(K._gom(r, lambda x: "rut_lang" in x, ("that",)))
        kq[spec] = {"dev": dev, "nat_min": nat_min, "rut": rut}
        L += [f"## {moi} vs {nen}: dev xoá Δ {dev[0]:+.1f} (catlang_A vs fcombo) / {dev[1]:+.1f} (suatay_mophong) điểm; nat Δ xấu nhất {nat_min:+.1f}; "
              f"rut_lang vu oan Δ {rut:+.1f}", ""] + K._bang(r) + [""]
    if not bao:
        ok = all(np.mean(v["dev"]) >= 5 and v["nat_min"] >= -0.5 and v["rut"] <= 10 for v in kq.values())
        L += [f"**Cổng proxy B (khoá trước: TB dev xoá ≥ +5 điểm, nat ghép / xoá Δ ≥ −0,5, rut_lang ≤ +10, mọi seed): {'ĐẠT' if ok else 'TRƯỢT'}**"]
        json.dump({"ok": bool(ok), "kq": kq}, open(os.path.join(K.CDIR, "cong_b.json"), "w"))
    open(os.path.join(K.CDIR, "BAO_B.md" if bao else "CONG_B.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


def selftest() -> None:
    DC["x"] = np.zeros(100, np.float16); DC["x"][40] = 0.8
    CAND["x"] = (np.array([int((40 * 0.02 + 0.0125) * 16000)]), np.arange(K.NFD, dtype=np.float32)[None, :], 100)
    o = cot_them("x", np.array([40, 41, 90]), 100)
    assert o.shape == (3, NX) and abs(o[0, 0] - 0.8) < 1e-3 and o[0, 1] == 1 and o[0, 2] == 0 and o[0, 3] == 4 and o[0, 7] == 16
    assert o[2, 1] == 0 and np.isnan(o[2, 2]) and o[2, 0] == 0
    assert cot_them("khong", np.array([5]), 10)[0, 1] == 0
    print("cham_dc selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    elif sys.argv[1:2] == ["so"]:
        so([x for x in sys.argv[sys.argv.index("--arm") + 1:] if x != "--bao"], "--bao" in sys.argv)
    elif sys.argv[1:2] == ["thu1"]:                                    # smoke: 3 tep natvi cua chuoi thu (K09_GIOI) qua feats_dc
        nap([])
        it = C.items_nat(); CB.P6_OV["nat"] = K._nap("fu_ft4v"); p6 = CB.p6_thay(C.fuse1(), "nat")
        ids = [i for i in CAND if i in p6 and it.get(i, {}).get("wav")][:3]
        for i in ids:
            o = feats_dc(i, {"wav": it[i]["wav"], "meta": it[i]["meta"]}, np.asarray(p6[i], np.float32), None)
            assert o["X"].shape[1] == V.NF + NX and len(o["X"]) == len(o["y"]) == len(o["t"]), o["X"].shape
            print(i, o["X"].shape, "them xoa", int((o["c"] == 1).sum()))
        print("cham_dc thu1 dat")
    else:
        chay()
