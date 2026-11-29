# -*- coding: utf-8 -*-
"""thuc_te (lanes/P4/moi_1116): cham lai BO THU THUC TE (MOPHONG / TEP_DAI) cho TR3 (+ W2BE / FTBE sau) o che do SAN PHAM fold k.
Tep ngoai natvi / naten -> khong co bang ung vien OOF -> cham tu wav bang ham cua goi h6i8_v1/score.py (khong sua, chi import):
  hs[0] int8 -> FT-4v fp32 (ghep) / int8 (xoa); FT-2 fp cua ft_ft2_f{k}_<bo> (thieu -> FT-2 int8 tu tinh) -> fuse1' -> verify fold k (cache/n1115_dong_goi, kiem trung bit OOF)
  -> gop muon tai dinh: ghep vi = zipwh bag3 voi Zipformer TR (n1115_tr_zip/zc/m_s{0,1,2}_f{k}) + hang so TR3 (tinh lai o day, phat lai
  vs h32tr3_vft4v); ghep en = W; xoa vi = H6, xoa en = X0 (hang so h6i8_v1/weights/hang_so.json). z = xlsr_frames (nhu OOF verify).
Mo hinh fold k = person_fold(meta) cua tep (nhu cham_bo_moi). Chi seed 0 (vft4v).
  hs                                   -> cache/n1116_thuc_te/hs_tr3.json + bang phat lai
  cham --bo B1,B2[:goc] --fold k [--shard j --nshard m] [--limit n] [--goc]  (LUON 1 luong torch: int8 dong phu thuoc so luong) -> cache/n1116_thuc_te/tr3/<B>_f{k}_s{j}of{m}.pkl
        {id: {"P": (T, 4) f16 [ghep TR3, xoa TR3, nen ghep (verify), nen xoa (verify)], "h6": logit tho H6 tai dinh (vi) | None}}
  kiem --fold k --n 6                  -> cham lai n tep natvi / naten fold k, so voi OOF h32tr3_vft4v[:,0] / h6i8f_vft4v[:,1]
  kiem chinh la phep thu cua ma nay (so OOF that)."""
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

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "h6i8_v1"))
import score as S  # noqa: E402
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1116_thuc_te")
TRZ = os.path.join(C.P4, "cache", "n1115_tr_zip", "zc")
HS = os.path.join(CD, "hs_tr3.json")
oof = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))  # noqa: E731


# ---------------------------------------------------------------- hang so G6 TR3 (= hang_so.py phan "tv", bang + du doan zip TR)
def hs() -> None:
    sys.path.insert(0, os.path.join(C.P4, "n1115", "dong_goi"))
    import hang_so as H
    DB = os.path.join(TRZ, "h32_bag3"); t6 = H.tab_(DB); n = len(t6["id"])
    wh, zf = H.nap_pred(DB, n), H.nap_pred(os.path.join(DB, "a2z"), n)
    vh = oof("vft4vh"); pv = H.lay(vh, t6, 0); lv = S.P.lg_x(pv); ok6 = (pv > 2e-4) & ~np.isnan(wh) & ~np.isnan(zf)
    thatvi = t6["vi"] & t6["real"] & ~t6["vss"] & ok6; T = {}
    for f in range(6):
        r = thatvi & (t6["fold"] != f)
        T[f] = {"sv": float(np.percentile(lv[r], 99) - np.median(lv[r])), "wh": H.q(wh[r]), "zf": H.q(zf[r]), "n_ref": int(r.sum())}
    os.makedirs(CD, exist_ok=True); json.dump(T, open(HS, "w"), indent=1)
    B = {}
    for k, (i, t) in enumerate(zip(t6["id"], t6["t"])):
        B.setdefault(i, {})[int(t)] = k
    hg, items, d = oof("h32tr3_vft4v"), C.items_nat(), []
    for i in hg:
        it = items[i]
        if it["meta"].get("lang") != "vi":
            continue
        c0 = np.asarray(vh[i], np.float32)[:, 0]; D = S.P.dinh(c0); add = np.full(len(D), np.nan); c = T[it["fold"]]
        for j, t in enumerate(D):
            k = next((B.get(i, {})[t + e] for e in (0, 1, -1, 2, -2) if t + e in B.get(i, {})), None)
            if k is not None and ok6[k]:
                add[j] = 0.5 * S.zs(wh[k], [c["sv"], *c["wh"]]) + 0.5 * S.zs(zf[k], [c["sv"], *c["zf"]])
        a = S.gop(c0, D, add, S.G_CONG); b = np.asarray(hg[i], np.float32)[:, 0]; m = min(len(a), len(b))
        d.append(float(np.abs(S.f16(a[:m]) - b[:m]).max()))
    d = np.array(d)
    print(f"-> {HS}\nphat lai ghep vi TR3 vs h32tr3_vft4v: {len(d)} tep, max|Δ| {d.max():.2e}, lech > 1e-3: {(d > 1e-3).sum()}")


# ---------------------------------------------------------------- mo hinh fold k
@functools.lru_cache(maxsize=1)
def nap_tr3(fold: int) -> tuple:
    """(M cho cot xoa = goi H6I8 nguyen, Mg cho cot ghep = M voi Zipformer TR + hang so TR3)."""
    import torch
    S.nap.cache_clear()                                                # giu 1 fold trong RAM (~5 GB / fold)
    M = S.nap(fold); zt = []
    for s in (0, 1, 2):
        z = S.P.mo_hinh_z("cpu"); z.load_state_dict(torch.load(os.path.join(TRZ, f"m_s{s}_f{fold}.pt"), map_location="cpu", weights_only=True)); zt.append(z.eval())
    tv = {int(f): v for f, v in json.load(open(HS)).items()}
    return M, {**M, "zf": zt, "hs": {**M["hs"], "tv": tv}}


def khung(x: np.ndarray, M: dict, can_z: bool, can_ft2: bool = True) -> dict:
    """= S.dau_khung; bo tang dong 6-11 khi da co z (xlsr_frames), bo ca tang dong 0-5 + FT-2 khi da co FT-2 fp."""
    import torch
    K, H0 = S.khuc(len(x)), S.hs0_khuc(x, {})
    acc = {k: [] for k in ("ft4h", "ft4q", "ft2", "h12")}
    with torch.no_grad():
        for (s0, a, b), h0 in zip(K, H0):
            h0 = h0.float(); h = h0
            for li, layer in enumerate(M["dong"] if (can_z or can_ft2) else []):
                if li == 6:
                    h6 = h
                    if not can_z:
                        break
                o = layer(h); h = o[0] if isinstance(o, tuple) else o
            acc["ft4h"].append(M["Hh"].chunk_probs(h0)[a:b]); acc["ft4q"].append(M["Hq"].chunk_probs(h0)[a:b])
            if can_ft2:
                acc["ft2"].append(M["H2"].chunk_probs(h6)[a:b])
            if can_z:
                acc["h12"].append(h[0].numpy()[a:b])
    out = {k: S.HT.FTHead.smooth_cols(np.concatenate(acc[k])) for k in ("ft4h", "ft4q", "ft2") if acc[k]}
    if can_z:
        h12 = np.concatenate(acc["h12"]).astype(np.float32); out["z"] = S.f16((h12 - np.median(h12, axis=0, keepdims=True)) @ M["W"])
    return out


def cham_tep(wav: str, fuse1: np.ndarray, lang: str, z: np.ndarray | None, fold: int, ft2: np.ndarray | None = None) -> dict:
    """ft2: FT-2 fp (T, 6) cua OOF / ft_ft2_f{k}_<bo> (dung cap voi fuse1 fp); None -> FT-2 int8 tu tinh (lech dinh nghia, ghi bao cao)."""
    import torch
    assert torch.get_num_threads() == 1, "int8 dong (fbgemm) doi ket qua theo so luong: OOF ft4vq cham 1 luong (kiem 16/11: 4 luong lech 0,61)"
    M, Mg = nap_tr3(fold); x = S.doc_wav(wav); raw = None; T0 = S.n_frames(len(x)); fu = S.f16(fuse1)
    k = khung(x, M, z is None, ft2 is None); z = k["z"] if z is None else z; ft2 = S.f16(k["ft2"] if ft2 is None else ft2); out = np.zeros((T0, 4), np.float32)
    for chan, ft4, ver in ((0, k["ft4h"], M["ver_h"]), (1, k["ft4q"], M["ver_q"])):
        f1p = S.fuse1p(fu, ft2, S.f16(ft4)); n = min(len(fu), len(f1p)); p6 = fu[:n].copy(); p6[:, :2] = f1p[:n]
        v = S.verify(x, z, p6, ver, chans=(chan,))[:, chan]
        if chan == 0:
            c = S.cot_ghep(v, x, lang, Mg)
        elif lang == "vi":
            c, raw = h6_tho(v, x, M)
        else:
            c = S.cot_xoa(v, x, lang, M)
        m = min(T0, len(c)); out[:m, chan] = c[:m]; out[:m, 2 + chan] = v[:m]
    return {"P": out.astype(np.float16), "h6": raw}


def h6_tho(c1: np.ndarray, x: np.ndarray, M: dict) -> tuple:
    """= S.cot_xoa nhanh vi (che do san pham), tra them logit tho thanh vien tai dinh {D, a2z, x1x, x1g} (de ghep FTBE / W2BE sau)."""
    D = S.P.dinh_x(c1); c = M["hs"]["h6"][M["fold"]]; xx, xg = S.tv_x1(M, x, D)
    a2z = S.tv_zf(M, x, D, seeds=(0,), ep16=False)[0]
    Z = np.vstack([S.zs(a2z, c["a2z"]), S.zs(xx, c["x1x"]), S.zs(xg, c["x1g"])])
    with np.errstate(all="ignore"):
        add = np.where(np.isnan(Z).all(0), np.nan, np.nanmean(Z, 0)) if len(D) else np.zeros(0)
    return S.gop(c1, D, add, 0.0), {"D": np.asarray(D, np.int32), "a2z": a2z, "x1x": xx, "x1g": xg}


def tep_bo(bo: str) -> dict:
    """{id: (wav, meta, fold, kind)} cua bo, bo tap khoa (nhu cham_bo_moi.dac_trung). "<bo>__goc" = cac tep nguon natvi / naten cua bo dieu kien."""
    from v6.boundary import detect as D
    if bo.endswith("__goc"):
        items = C.items_nat(); man = json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo[:-5], "manifest.json"), encoding="utf-8"))
        return {r["src"]: (items[r["src"]]["wav"], items[r["src"]]["meta"], items[r["src"]]["fold"], items[r["src"]]["kind"]) for r in man if r["src"] in items}
    recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
    return {r["id"]: (os.path.normpath(os.path.join(D.V4, r["wav"])), r["meta"], D.person_fold(r["meta"]), r["kind"]) for r in recs if not r["meta"].get("lockbox")}


def cham(a) -> None:
    import torch
    torch.set_num_threads(1)
    tb = tep_bo(a.bo); f1 = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{a.bo}.pkl"), "rb"))
    pf2 = os.path.join(C.OOF_DIR, f"ft_ft2_f{a.fold}_{a.bo}.pkl"); F2 = pickle.load(open(pf2, "rb")) if os.path.exists(pf2) else {}
    if a.goc:                                                          # tep nguon natvi / naten cua bo dieu kien: cung che do (FT-2 int8 nhu tep dieu kien)
        tb, f1, F2 = tep_bo(a.bo + "__goc"), C.fuse1(), {}
    src = {r["id"]: r.get("src") or r["id"] for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", a.bo, "manifest.json"), encoding="utf-8"))}
    ds = sorted((i for i, v in tb.items() if v[2] == a.fold and i in f1), key=lambda i: (src.get(i, i), i))
    if a.bo == "p4_dieukien_kenh":                                     # mau con theo TEP NGUON (bam md5, cung tap cho goc va dieu kien): ti le trong cache/n1116_thuc_te/dk_frac.txt
        import hashlib
        h = lambda i: int(hashlib.md5(src.get(i, i).encode()).hexdigest(), 16) / 16 ** 32  # noqa: E731
        fr = float(open(os.path.join(CD, "dk_frac.txt")).read()) if os.path.exists(os.path.join(CD, "dk_frac.txt")) else 1.0
        ds = sorted((i for i in ds if h(i) < fr), key=lambda i: (h(i), i))
    ds = ds[a.shard::a.nshard][: a.limit or None]
    od = os.path.join(CD, "tr3"); os.makedirs(od, exist_ok=True)
    p = os.path.join(od, f"{a.bo}{'__goc' if a.goc else ''}_f{a.fold}_s{a.shard}of{a.nshard}.pkl")
    out = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
    t0, dur, thieu_z, thieu_f2 = time.time(), 0.0, 0, 0
    for n, i in enumerate(ds):
        if i in out:
            continue
        wav, meta, f, _ = tb[i]; fz = os.path.join(C.D.FR, i + ".npy")
        z = np.load(fz).astype(np.float32) if os.path.exists(fz) else None; thieu_z += z is None
        out[i] = cham_tep(wav, f1[i], str(meta.get("lang", ""))[:2], z, f, F2.get(i)); thieu_f2 += i not in F2; dur += len(out[i]["P"]) * S.DT
        if n % 10 == 0 or time.time() - t0 > 600 and n % 2 == 0:
            pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
            print(f"  {n + 1}/{len(ds)} tep, {dur:.0f} s am, {time.time() - t0:.0f} s, RTF {(time.time() - t0) / max(dur, 1):.3f}", flush=True)
    pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"cham {a.bo}{' (goc)' if a.goc else ''} fold {a.fold} shard {a.shard}/{a.nshard}: {len(ds)} tep, {dur:.0f} s am, {time.time() - t0:.0f} s, "
          f"thieu z {thieu_z}, FT-2 int8 (khong co fp) {thieu_f2} -> {p}", flush=True)


def kiem(a) -> None:
    """che do san pham (FT-2 fp cua OOF, 1 luong) tren n tep natvi / naten fold k (nua that nua sua moi ngon ngu) vs OOF bang ung vien."""
    import torch
    torch.set_num_threads(1)
    F2 = pickle.load(open(os.path.join(C.BASE, ".tmp_v6", "cache", f"boundary_oof_ft2_f{a.fold}.pkl"), "rb"))
    items, fu, hg, hx = C.items_nat(), C.fuse1(), oof("h32tr3_vft4v"), oof("h6i8f_vft4v"); vh, vq = oof("vft4vh"), oof("vft4vq")
    rng = np.random.default_rng(0); L = []
    for lg in ("vi", "en"):
        for real in (True, False):
            c = sorted(i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["fold"] == a.fold and it["wav"]
                       and it["meta"].get("lang") == lg and bool(it["real"]) == real and i in hg)
            L += list(rng.choice(c, a.n // 4, replace=False))
    print("| id | lang | that | nen ghep max\\|Δ\\| | ghep max OOF / moi | nen xoa max\\|Δ\\| | xoa max OOF / moi |\n|---|---|---|---|---|---|---|")
    for i in L:
        it = items[i]; r = cham_tep(it["wav"], fu[i], it["meta"]["lang"], C.frames(i), a.fold, F2[i])["P"].astype(np.float32)
        g, x_ = np.asarray(hg[i], np.float32)[:, 0], np.asarray(hx[i], np.float32)[:, 1]; m = min(len(r), len(g))
        dv0 = np.abs(r[:m, 2] - np.asarray(vh[i], np.float32)[:m, 0]).max(); dv1 = np.abs(r[:m, 3] - np.asarray(vq[i], np.float32)[:m, 1]).max()
        print(f"| {i} | {it['meta']['lang']} | {int(it['real'])} | {dv0:.3f} | {g[:m].max():.3f} / {r[:m, 0].max():.3f} | {dv1:.3f} | {x_[:m].max():.3f} / {r[:m, 1].max():.3f} |", flush=True)


def gop_bo(bo: str, ten: str = "tr3") -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(CD, ten, f"{bo}_f[0-9]_s*of*.pkl"))):
        out.update(pickle.load(open(p, "rb")))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["hs", "cham", "kiem"])
    ap.add_argument("--bo", default=""); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--goc", action="store_true")
    a = ap.parse_args()
    if a.buoc == "cham":                                               # --bo B1,B2,B3:goc ... : cung mot tien trinh (nap mo hinh fold k MOT lan)
        for b in a.bo.split(","):
            cham(argparse.Namespace(**{**vars(a), "bo": b.split(":")[0], "goc": a.goc or b.endswith(":goc")}))
    else:
        {"hs": hs, "kiem": lambda: kiem(a)}[a.buoc]()
