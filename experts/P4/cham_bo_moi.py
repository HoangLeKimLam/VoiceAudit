# -*- coding: utf-8 -*-
"""P4 - CHAM CHUYEN GIA H1 (verify_v1 = fcombo, hoac ban tang cuong acombo) tren BO MOI (khong co trong cache hoc), giu OOF:
mo hinh fold k hoc tren cache natvi / naten fold != k (cung cong thuc arm_verify.fit: ghep = trung binh logit 3 seed HGB, xoa = HGB can lop tron logit voi p6),
roi cham tep moi co person_fold = k. Dac trung tep moi = arm_verify.file_feats (p6 = experts/P4/oof/fuse1_<bo>.pkl tu trich_khung.py,
khung z trong xlsr_frames, do bat ngo = Ridge fold k hoc tren tep that fold != k nhu arm_surprise).
  python -m experts.P4.cham_bo_moi --bo p4_dieukien p4_suatay_mophong p4_khacthietbi_mophong --ban fcombo [--jobs 32]
      -> experts/P4/oof/<ban>_<bo>.pkl ; mo phong: experts/P4/dem/MOPHONG_<ban>_<bo>.md (nen fuse1 vs arm cung nguong)
  T4.5: python -m experts.P4.do_dieu_kien --tag <ban> --bo p4_dieukien --oof experts/P4/oof/<arm natvi/naten>.pkl experts/P4/oof/<ban>_p4_dieukien.pkl --rescore none
  Bien the cot XOA (24/10, vong (a), sau nhom soi: xoa bi fuse1 chan o ca de cu lan tron logit):
    --mix-xoa W   trong so logit HGB trong cot xoa (mac dinh 0,5 = nhu fcombo; 1,0 = chi HGB)
    --de-cu-xoa z them ung vien xoa tu buoc nhay khung XLS-R (verify_v1.score.nominate_z), cach >= 0,3 s dinh fuse1 -> dac trung natvi / naten
                  tinh lai (khong dung cache); hoc + cham cung tap ung vien mo rong
    --p6-tron T   (25/10, §19.4) thay cot 0 / 1 cua p6 (de cu + dac trung) bang oof/fu_<T>.pkl (fuse1 tron detector chi bien) cho natvi / naten
                  va oof/fu_<T>_<bo>.pkl cho bo cham; dac trung natvi / naten tinh lai
  python -m experts.P4.cham_bo_moi selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

from experts.P4 import arm_surprise as S
from experts.P4 import arm_verify as V
from experts.P4 import common as C

SEEDS = (0, 1, 2)
EPS = 1e-4


def _logit(p):
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ra_khung(o: dict, pv: np.ndarray, chan: int, P: np.ndarray) -> None:
    """dat diem dinh vao P[:, chan] nhu arm_verify.fit: khung dinh = p, hai khung ke = 0,7 p (lay max) (ham thuan)."""
    m = o["c"] == chan
    for t, p in zip(o["t"][m], pv):
        P[t, chan] = max(P[t, chan], p)
        for dt in (-1, 1):
            if 0 <= t + dt < len(P):
                P[t + dt, chan] = max(P[t + dt, chan], 0.7 * p)


def surprise_folds(items: dict) -> list:
    """Ridge fold k (K 4, alpha 10) hoc tren tep that natvi / naten fold != k, lay mau 30 % (nhu arm_surprise)."""
    from sklearn.linear_model import Ridge
    real = [i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]]
    rng, out = np.random.default_rng(0), []
    for f in range(5):
        Xs, Ys = [], []
        for i in real:
            if items[i]["fold"] == f:
                continue
            X, Y = S.lagged(C.frames(i), 4)
            keep = rng.random(len(X)) < 0.3
            Xs.append(X[keep]); Ys.append(Y[keep])
        out.append(Ridge(alpha=10.0).fit(np.vstack(Xs), np.vstack(Ys)))
    return out


def nap_ft(tag: str, bo: str | None = None) -> dict:
    """diem khung OOF cua mot thanh vien FT (FT-2 / FT-3r): gop 5 fold -> {id: (T, 6)} (natvi / naten khi bo None, nguoc lai bo cham)."""
    out = {}
    for k in range(5):
        p = (os.path.join(C.BASE, ".tmp_v6", "cache", f"boundary_oof_{tag}_f{k}.pkl") if bo is None
             else os.path.join(C.OOF_DIR, f"ft_{tag}_f{k}_{bo}.pkl"))
        if os.path.exists(p):
            out.update(pickle.load(open(p, "rb")))
    return out


def dt_ft(o: dict, mems: list, i: str) -> dict:
    """(09/11, --ft-dt) noi vao X dac trung cac thanh vien FT tai moi ung vien (t, c): logit tai dinh, logit max ±3 khung, z cuc bo ±50 khung
    cua cot c; + trung binh / do lech logit tai dinh qua cac thanh vien. Thieu tep -> NaN (HGB tu xu ly) (ham thuan)."""
    rows = []
    for t, c in zip(o["t"], o["c"]):
        r, at = [], []
        for m in mems:
            s = m.get(i)
            if s is None or t >= len(s):
                r += [np.nan] * 3; continue
            s = np.asarray(s[:, c], np.float32); loc = s[max(0, t - 50):t + 50]
            a = float(_logit(s[t])); at.append(a)
            r += [a, float(_logit(s[max(0, t - 3):t + 4].max())), float((s[t] - loc.mean()) / (loc.std() + 1e-6))]
        rows.append(r + ([float(np.mean(at)), float(np.std(at))] if at else [np.nan, np.nan]))
    return {**o, "X": np.hstack([o["X"], np.array(rows, np.float32).reshape(len(o["t"]), 3 * len(mems) + 2)])}


P6_OV: dict = {}                                                      # --p6-tron: {"nat": {id: (T, 2)}, bo: {id: (T, 2)}}


def p6_thay(p6: dict, key: str) -> dict:
    """thay cot 0 / 1 cua p6 bang P6_OV[key] (cat cung do dai) (ham thuan tren dau vao)."""
    ov = P6_OV.get(key)
    if not ov:
        return p6
    out = {}
    for i, v in p6.items():
        if i in ov:
            T = min(len(v), len(ov[i])); w = np.asarray(v[:T], np.float32).copy(); w[:, :2] = np.asarray(ov[i][:T, :2], np.float32); out[i] = w
        else:
            out[i] = v
    return out


def them_de_cu_z(i: str, it: dict, p6: np.ndarray, surp: np.ndarray | None) -> dict:
    """V.file_feats + ung vien XOA tu nominate_z (buoc nhay khung XLS-R), bo ung vien cach dinh fuse1 < 0,3 s."""
    from experts.P4.verify_v1.score import nominate_z
    import soundfile as sf
    o = V.file_feats(i, it, p6, surp)
    z = C.frames(i); T = o["T"]
    co = o["t"][o["c"] == 1]
    k = 8 * int(np.ceil(T * C.DT / 16)) if T * C.DT > 16 else 8
    moi = [int(t) for t in C.peaks(nominate_z(z[:T])[:, 1], k=k) if not len(co) or np.abs(co - t).min() >= C.D.MAXD]
    if moi:
        x, _ = sf.read(it["wav"], dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
        X2 = np.array([V.peak_feats(x, z, p6[:T], surp, t, 1) for t in moi], np.float32).reshape(-1, V.NF)
        o = {"X": np.vstack([o["X"], X2]), "y": np.concatenate([o["y"], [V.labels_at(it["meta"], t, 1) for t in moi]]).astype(np.int8),
             "t": np.concatenate([o["t"], moi]).astype(np.int32), "c": np.concatenate([o["c"], [1] * len(moi)]).astype(np.int8), "T": T}
    return o


def dac_trung_nat(ridges: list, jobs: int, feats=V.file_feats) -> dict:
    """Dac trung natvi / naten goc co wav (nhu cache verify_feats nhung tinh lai, cho bien the ung vien khac)."""
    from joblib import Parallel, delayed
    items = C.items_nat(); p6 = p6_thay(C.fuse1(), "nat")
    its = {i: {"wav": it["wav"], "meta": it["meta"], "fold": it["fold"], "kind": it["kind"]} for i, it in items.items()
           if it["set"] in C.NAT and it["cfg"] == "goc" and it["wav"] and i in p6 and os.path.exists(os.path.join(C.D.FR, i + ".npy"))}
    sp = {i: S.surprise(C.frames(i), ridges[it["fold"]], 4, 4.0) for i, it in its.items()}
    return dict(zip(its, Parallel(n_jobs=jobs, batch_size=16, verbose=2)(delayed(feats)(i, it, p6[i].astype(np.float32), sp[i]) for i, it in its.items())))


def dac_trung(bo: str, ridges: list, jobs: int, feats=V.file_feats) -> tuple:
    from joblib import Parallel, delayed
    recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
    p6 = p6_thay(pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb")), bo)
    its = {}
    for r in recs:
        if r["id"] in p6 and os.path.exists(os.path.join(C.D.FR, r["id"] + ".npy")) and not r["meta"].get("lockbox"):   # tap khoa: khong cham
            its[r["id"]] = {"wav": os.path.normpath(os.path.join(C.D.V4, r["wav"])), "meta": r["meta"], "fold": C.D.person_fold(r["meta"]), "kind": r["kind"]}
    sp = {i: S.surprise(C.frames(i), ridges[it["fold"]], 4, 4.0) for i, it in its.items()}
    F = dict(zip(its, Parallel(n_jobs=jobs, batch_size=16, verbose=2)(
        delayed(feats)(i, it, p6[i].astype(np.float32), sp[i]) for i, it in its.items())))
    print(f"{bo}: {len(F)}/{len(recs)} tep co du p6 + khung", flush=True)
    return its, F, p6


def hoc_fold(F: dict, items: dict, f: int, aug: dict, them: dict | None = None, fold_them: dict | None = None) -> tuple:
    """mo hinh fold f: hoc tren cache natvi / naten fold != f (+ ban tang cuong cung fold goc, + tap hoc them `them` theo fold_them)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    them, fold_them = them or {}, fold_them or {}
    tr = [i for i in F if items[i]["fold"] != f] + [k for k in aug if items[k[:-4]]["fold"] != f] + [k for k in them if fold_them[k] != f]
    G = {**F, **aug, **them}
    def XY(chan):
        return (np.vstack([G[i]["X"][G[i]["c"] == chan] for i in tr]), np.concatenate([G[i]["y"][G[i]["c"] == chan] for i in tr]))
    Xg, yg = XY(0)
    Xx, yx = XY(1)
    mg = [HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=s).fit(Xg, yg) for s in SEEDS]
    mx = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0, class_weight="balanced").fit(Xx, yx)
    return mg, mx


def cham(o: dict, mg: list, mx, w_xoa: float = 0.5) -> np.ndarray:
    """(T, 2): cot ghep = trung binh logit cua 3 ban P (moi seed), cot xoa = w*logit(HGB can lop) + (1-w)*logit(p6 cot 1) (w 0,5 = nhu fcombo)."""
    T = o["T"]
    Ps = []
    for m in mg:
        P = np.zeros((T, 2), np.float32)
        if (o["c"] == 0).any():
            ra_khung(o, m.predict_proba(o["X"][o["c"] == 0])[:, 1], 0, P)
        Ps.append(P[:, 0])
    out = np.zeros((T, 2), np.float32)
    out[:, 0] = 1 / (1 + np.exp(-np.mean([_logit(p) for p in Ps], 0)))
    if (o["c"] == 1).any():
        Xm = o["X"][o["c"] == 1]
        pv = 1 / (1 + np.exp(-(w_xoa * _logit(mx.predict_proba(Xm)[:, 1]) + (1 - w_xoa) * _logit(Xm[:, 1]))))
        P = np.zeros((T, 2), np.float32)
        ra_khung(o, pv, 1, P)
        out[:, 1] = P[:, 1]                                          # khong co dinh xoa -> 0, nhu arm_verify.fit
    return out


def bang_mophong(bo: str, its: dict, scores_new: dict, p6: dict, arm_nat: str, ban: str) -> None:
    from experts.P4 import do_dieu_kien as DK
    items = C.items_nat()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    L = [f"# {bo}: nen fuse1 vs {ban} (H1, OOF theo fold nguoi noi), ngansach3, nguong tu tep that natvi / naten fold khac", ""]
    for lab, nat, new in (("fuse1", {i: v[:, :2] for i, v in C.fuse1().items()}, {i: p6[i][:, :2] for i in its}),
                          (ban, pickle.load(open(os.path.join(C.OOF_DIR, f"{arm_nat}.pkl"), "rb")), scores_new)):
        th = DK.nguong(nat, real)
        ket = []
        for i, it in its.items():
            bat, bao = DK.cham_tep(new[i], th[(it["meta"]["lang"], it["fold"])], it["meta"])
            ket.append({"cond": lab, "lang": it["meta"]["lang"], "op": DK.op_of(it["kind"]), "bat": bat, "bao": bao, "id": i})
        L.append(DK.bang(ket, f"{bo} — {lab}"))
    p = os.path.join(C.DEM, f"MOPHONG_{ban}_{bo}.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bo", nargs="*", default=["p4_dieukien", "p4_suatay_mophong", "p4_khacthietbi_mophong"])
    ap.add_argument("--ban", default="fcombo", help="fcombo (nhu verify_v1) | acombo (+ ban tang cuong) | ten tuy y khi --them-hoc")
    ap.add_argument("--them-hoc", dest="them_hoc", default="", help="bo du lieu HOC them (vd p4_hoc_giongnguoi): chi hoc, khong cham")
    ap.add_argument("--cham-nat", dest="cham_nat", action="store_true", help="cham lai OOF natvi / naten (tep trong cache) -> oof/<ban>.pkl + LEDGER")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--mix-xoa", dest="mix_xoa", type=float, default=0.5)
    ap.add_argument("--de-cu-xoa", dest="de_cu_xoa", choices=["", "z"], default="")
    ap.add_argument("--p6-tron", dest="p6_tron", default="")
    ap.add_argument("--ft-dt", dest="ft_dt", default="", help="(09/11) thanh vien FT lam DAC TRUNG verify, vd ft2,ft3b,ft3d (ensemble-as-features)")
    a = ap.parse_args()
    if a.p6_tron:
        P6_OV["nat"] = pickle.load(open(os.path.join(C.OOF_DIR, f"fu_{a.p6_tron}.pkl"), "rb"))
        for b in a.bo:
            pb = os.path.join(C.OOF_DIR, f"fu_{a.p6_tron}_{b}.pkl")
            if os.path.exists(pb):
                P6_OV[b] = pickle.load(open(pb, "rb"))
    items = C.items_nat()
    feats = them_de_cu_z if a.de_cu_xoa == "z" else V.file_feats
    ridges = surprise_folds(items)
    Fc = dac_trung_nat(ridges, a.jobs, feats) if (a.de_cu_xoa or a.p6_tron) else pickle.load(open(V.CACHE, "rb"))
    print(f"natvi / naten: {len(Fc)} tep, {sum(int((o['c'] == 1).sum()) for o in Fc.values())} ung vien xoa, {sum(int(o['y'][o['c'] == 1].sum()) for o in Fc.values())} duong", flush=True)
    aug = {k: v for k, v in pickle.load(open(V.CACHE_A, "rb")).items() if k[:-4] in Fc} if a.ban == "acombo" else {}
    arm_nat = {"fcombo": "fcombo_v_vbal", "acombo": "acombo_v_vbal"}.get(a.ban, a.ban)
    them, fold_them = {}, {}
    if a.them_hoc:
        its_h, them, _ = dac_trung(a.them_hoc, ridges, a.jobs, feats)
        fold_them = {i: it["fold"] for i, it in its_h.items()}
        print(f"tap hoc them {a.them_hoc}: {len(them)} tep, {sum(int(o['y'].sum()) for o in them.values())} dinh duong", flush=True)
    bo = {b: dac_trung(b, ridges, a.jobs, feats) for b in a.bo}
    if a.ft_dt:
        tags = a.ft_dt.split(",")
        mem = [nap_ft(t) for t in tags]
        Fc = {i: dt_ft(o, mem, i) for i, o in Fc.items()}
        for b, (its, Fn, p6b) in list(bo.items()):
            mb = [nap_ft(t, b) for t in tags]
            bo[b] = (its, {i: dt_ft(o, mb, i) for i, o in Fn.items()}, p6b)
        if them:                                                      # tap hoc them cung phai co diem thanh vien (thieu -> NaN = loi tat «NaN = am»)
            mh = [nap_ft(t, a.them_hoc) for t in tags]
            thieu = sum(i not in m for m in mh for i in them)
            assert thieu == 0, f"--ft-dt: tap hoc them {a.them_hoc} thieu diem thanh vien o {thieu} (tep x thanh vien) — chay ft3.py chambo truoc"
            them = {i: dt_ft(o, mh, i) for i, o in them.items()}
        print(f"--ft-dt {tags}: X natvi / naten {next(iter(Fc.values()))['X'].shape[1]} cot; thieu thanh vien o "
              f"{sum(i not in m for m in mem for i in Fc)} (tep x thanh vien)", flush=True)
    out_b = {b: {} for b in a.bo}
    oof_nat = {}
    for f in range(5):
        mg, mx = hoc_fold(Fc, items, f, aug, them, fold_them)
        if a.cham_nat:
            for i in [i for i in Fc if items[i]["fold"] == f]:
                oof_nat[i] = cham(Fc[i], mg, mx, a.mix_xoa)
        for b, (its, Fn, _) in bo.items():
            for i in [i for i, it in its.items() if it["fold"] == f]:
                out_b[b][i] = cham(Fn[i], mg, mx, a.mix_xoa).astype(np.float16)
        print(f"  fold {f} xong", flush=True)
    if a.cham_nat:
        C.save_oof(arm_nat, oof_nat)
        C.danh_gia(arm_nat, f"H1 nhu fcombo + {'tang cuong' if aug else ''}{' + hoc them ' + a.them_hoc if a.them_hoc else ''}"
                   f"{' mix xoa ' + str(a.mix_xoa) if a.mix_xoa != 0.5 else ''}{' de cu xoa ' + a.de_cu_xoa if a.de_cu_xoa else ''}{' p6 = fu_' + a.p6_tron if a.p6_tron else ''}{' ft-dt ' + a.ft_dt if a.ft_dt else ''} (cham_bo_moi)")
    for b, (its, _, p6) in bo.items():
        C.save_oof(f"{a.ban}_{b}", out_b[b])
        if b != "p4_dieukien":
            bang_mophong(b, its, out_b[b], p6, arm_nat, a.ban)


def selftest() -> None:
    P = np.zeros((10, 2), np.float32)
    o = {"c": np.array([0, 0], np.int8), "t": np.array([3, 4], np.int32)}
    ra_khung(o, np.array([0.9, 0.5]), 0, P)
    assert abs(P[3, 0] - 0.9) < 1e-6 and abs(P[4, 0] - 0.63) < 1e-6 and abs(P[2, 0] - 0.63) < 1e-6 and abs(P[5, 0] - 0.35) < 1e-6
    class M:                                                         # HGB gia: p = 0,9
        def predict_proba(self, X): return np.tile([0.1, 0.9], (len(X), 1))
    o = {"T": 10, "X": np.zeros((2, V.NF), np.float32), "y": np.zeros(2, np.int8), "t": np.array([2, 7], np.int32), "c": np.array([0, 1], np.int8)}
    o["X"][1, 1] = 0.1                                               # p6 cot 1 tai dinh xoa = 0,1
    a, b = cham(o, [M()], M(), 0.5), cham(o, [M()], M(), 1.0)
    assert abs(a[7, 1] - 1 / (1 + np.exp(-(_logit(0.9) + _logit(0.1)) / 2))) < 1e-5 and abs(b[7, 1] - 0.9) < 1e-5 and a[2, 0] == b[2, 0]
    print("cham_bo_moi selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
