# -*- coding: utf-8 -*-
"""r4_suatay (n1112) — CHI BAO SO: dung lai NEN ZW+X0+W+X (1 seed thanh vien) tren mot bo cham moi (mac dinh p4_suatay_claude).
Khong hoc, khong chon. Hang so gop lay NGUYEN tu bang ung vien dev (nhu a2z.gop zipwh, wx.gop W, q03 x0.gop), mo hinh fold k = person_fold.
  suy  [--bo B]            : ung vien (dinh cot 0 / cot 1 cua vft4v{,s1,s2}_<B>) -> A1 whisper + A2Z Zipformer -> cache/pred_<B>.pkl
  gop  [--bo B]            : oof/n1112_r4_suatay_zwxx0_<s>_<B>.pkl (cot 0 = zipwh vi / W en, cot 1 = X0)
  kiem                     : ap ham gop len dong dev -> so voi q02_zwx_<s> / q03x0_<s> (phai trung float16)
  cham [--bo B] --out md   : thuoc q08: (b) 0,5 % tu nat cua CHINH ban, v1 / v1+A2 / v1+A2X (X: cap tren max(c0, c1) chi en)"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ  # noqa: E402
from experts.P4.n1111.q03_xoa_tvien import x0 as X0  # noqa: E402

SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
CD = os.path.join(C.P4, "cache", "n1112_r4_suatay")
LAM = 0.5
TAG = os.environ.get("R4_TAG", "")                                      # "" = NEN; "_a1r4" = thanh vien A1 hoc lai (hoc.py)
A1M = os.path.join(CD, "a1r4") if TAG else A1.CD
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731


def recs_of(bo: str) -> list:
    return [r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("lockbox")]


def wav_of(r: dict) -> str:
    return os.path.normpath(os.path.join(C.D.V4, r["wav"]))


# ---------------------------------------------------------------- suy
def suy(a) -> None:
    import torch
    torch.set_num_threads(a.thr); dev = "cuda" if torch.cuda.is_available() and a.gpu else "cpu"
    V = {s: pickle.load(open(os.path.join(C.OOF_DIR, f"{s}_{a.bo}.pkl"), "rb")) for s in SEEDS}
    recs = [r for r in recs_of(a.bo) if all(r["id"] in v for v in V.values())]
    F = A1.fe(); out = {}; t0 = time.time()
    by = collections.defaultdict(list)
    for r in recs:
        by[C.D.person_fold(r["meta"])].append(r)
    for f, rs in sorted(by.items()):
        m1 = A1.mo_hinh(dev); m1.load_state_dict(torch.load(os.path.join(A1M, f"m_f{f}.pt"), map_location=dev)); m1.eval()
        mz = AZ.mo_hinh(dev, nap=False); mz.load_state_dict(torch.load(os.path.join(AZ.CD, f"m_f{f}.pt"), map_location=dev, weights_only=True)); mz.eval()
        for r in rs:
            i = r["id"]; T = min(len(v[i]) for v in V.values()); x = A1.doc_wav(wav_of(r))
            t0c = np.unique(np.concatenate([A1.dinh(np.asarray(v[i][:T, 0], np.float32)) for v in V.values()]))
            t1c = np.unique(np.concatenate([X0.dinh(np.asarray(v[i][:T, 1], np.float32)) for v in V.values()]))
            o = {"fold": f, "lang": r["meta"]["lang"]}
            with torch.no_grad():
                for nm, ts in (("c0", t0c), ("c1", t1c)):
                    if not len(ts):
                        o[nm] = {}; continue
                    d = {int(t): [np.nan, np.nan] for t in ts}
                    W, st, kk = A1.cua_so(len(x), ts)
                    if W == A1.L:
                        p = m1(torch.from_numpy(A1.mel(F, [x[s:s + W] for s in st]).astype(np.float32)).to(dev), torch.from_numpy(kk).to(dev)).cpu().numpy()
                        for t, v_ in zip(ts, p):
                            d[int(t)][0] = float(v_)
                    Wz, sz, kz = AZ.cua_so(len(x), ts)
                    if Wz == AZ.L:
                        p = mz(torch.from_numpy(AZ.fbank([x[s:s + Wz] for s in sz]).astype(np.float32)).to(dev), torch.from_numpy(AZ.k_ra(kz)).to(dev)).cpu().numpy()
                        for t, v_ in zip(ts, p):
                            d[int(t)][1] = float(v_)
                    o[nm] = d                                              # t -> [A1, A2Z]
            out[i] = o
        print(f"fold {f}: {len(rs)} tep, {time.time() - t0:.0f}s", flush=True)
    os.makedirs(CD, exist_ok=True)
    pickle.dump(out, open(os.path.join(CD, f"pred_{a.bo}{TAG}.pkl"), "wb"))
    print(f"suy {a.bo}: {len(out)} tep, c0 {sum(len(o['c0']) for o in out.values())}, c1 {sum(len(o['c1']) for o in out.values())} ung vien")


# ---------------------------------------------------------------- hang so gop (chi tu dev, nhu ma goc)
def a1_dev(n: int) -> np.ndarray:
    if not TAG:
        return A1.nap_pred("")
    from experts.P4.n1112.r4_suatay import hoc as HO
    return HO.nap(n)


def x0_pred() -> dict:
    P = dict(np.load(os.path.join(X0.CD, "pred.npz")))
    if TAG:
        P["a1"] = np.load(os.path.join(A1M, "x0_a1.npy"))
    return P


def _q(x):
    return np.median(x), np.percentile(x, 99)


def hang_so(s: str) -> dict:
    """{'zw': {f: (sv, [(med, p99) zip, (med, p99) a1])}, 'w': {f: (sv, med, p99)}, 'x0': {(vi, f): [(k, med) a2z, (k, med) a1]}}"""
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb"))
    nz, nw = AZ.nap_pred(AZ.CD, ""), a1_dev(len(tab["id"]))
    # zipwh (a2z.gop, nen = vft4v raw)
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"{s}.pkl"), "rb"))
    pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = A1._lg(pv); ok = (pv > 2e-4) & ~np.isnan(nz) & ~np.isnan(nw)
    thatvi = tab["vi"] & tab["real"] & ~tab["vss"] & ok
    zw = {}
    for f in range(5):
        r = thatvi & (tab["fold"] != f); m_, q_ = _q(lv[r])
        zw[f] = (q_ - m_, [_q(nz[r]), _q(nw[r])])
    # W (wx.them, nen = m01_nen_vi_<s>; en cot 0 = vft)
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"m01_nen_vi_{s}.pkl"), "rb"))
    pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = A1._lg(pv); ok = (pv > 2e-4) & ~np.isnan(nw) & ~tab["vi"]; that = ~tab["vi"] & tab["real"] & ok
    w = {}
    for f in range(5):
        r = that & (tab["fold"] != f); m_, q_ = _q(lv[r]); mn, qn = _q(nw[r])
        w[f] = (q_ - m_, mn, qn)
    # X0 (x0.gop / z_theo_fold)
    t3 = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); P = x0_pred()
    pv = np.array([float(v[i][t, 1]) if t < len(v[i]) else np.nan for i, t in zip(t3["id"], t3["t"])])
    lv = X0.lg(pv); that = t3["real"] & (pv >= X0.SAN); x0 = {}
    for vi in (True, False):
        L = t3["vi"] == vi; ref = that & L & ~(t3["vss"] & vi)
        for f in range(5):
            ks = []
            for m in (P["a2z"], P["a1"]):
                r = ref & (t3["fold"] != f) & ~np.isnan(m)
                ks.append(None if r.sum() < 20 else ((np.percentile(lv[r], 99) - np.median(lv[r])) / (np.percentile(m[r], 99) - np.median(m[r])), np.median(m[r])))
            x0[(vi, f)] = ks
    return {"zw": zw, "w": w, "x0": x0}


def add_of(K: dict, cot: str, lang: str, f: int, a1: float, az: float) -> float:
    """luong cong vao logit nen tai mot dinh (nan = khong doi dinh)."""
    vi = lang == "vi"
    if cot == "c0":
        if vi:
            sv, ((mz, qz), (mw, qw)) = K["zw"][f]
            return LAM * sv * ((az - mz) / (qz - mz) + (a1 - mw) / (qw - mw))
        sv, mn, qn = K["w"][f]
        return LAM * sv * (a1 - mn) / (qn - mn)
    kz, k1 = K["x0"][(vi, f)]
    z2 = np.nan if kz is None else kz[0] * (az - kz[1])
    if vi:
        return LAM * z2
    z1 = np.nan if k1 is None else k1[0] * (a1 - k1[1])
    return LAM * 0.5 * (z1 + z2)


def ap_cot(c: np.ndarray, dinh: np.ndarray, lgf, adds: dict) -> np.ndarray:
    """doi cot tai dinh (hai khung ke cung ti le) — y het a1.gop / a2z.gop / x0.gop."""
    nc = c.copy(); Ds = set(dinh.tolist())
    for t in dinh:
        ad = adds.get(int(t), np.nan)
        if np.isnan(ad):
            continue
        p = sig(lgf(c[t]) + ad); nc[t] = p
        for d in (-1, 1):
            if 0 <= t + d < len(nc) and (t + d) not in Ds:
                nc[t + d] = min(c[t + d] * p / c[t], p)
    return nc


def dung(sc: np.ndarray, lang: str, f: int, pred: dict, K: dict) -> np.ndarray:
    s = np.asarray(sc, np.float32).copy()
    c0, c1 = s[:, 0].copy(), s[:, 1].copy()
    a0 = {t: add_of(K, "c0", lang, f, *v) for t, v in pred["c0"].items()}
    a1_ = {t: add_of(K, "c1", lang, f, *v) for t, v in pred["c1"].items()}
    s[:, 0] = ap_cot(c0, A1.dinh(c0), A1._lg, a0)
    s[:, 1] = ap_cot(c1, X0.dinh(c1), X0.lg, a1_)
    return s


def gop(a) -> None:
    pred = pickle.load(open(os.path.join(CD, f"pred_{a.bo}{TAG}.pkl"), "rb"))
    for s in SEEDS:
        K = hang_so(s); v = pickle.load(open(os.path.join(C.OOF_DIR, f"{s}_{a.bo}.pkl"), "rb"))
        out = {i: dung(v[i], o["lang"], o["fold"], o, K) for i, o in pred.items()}
        print(f"gop {s} -> {C.save_oof(f'n1112_r4_suatay{TAG}_zwxx0_{s}_{a.bo}', out)} ({len(out)} tep)", flush=True)


def gopdev(a) -> None:
    """OOF dev day du cua chong (cot 0 = zipwh vi / W en, cot 1 = X0) voi du doan A1 theo TAG -> oof/n1112_r4_suatay{TAG}_dev_<s>.pkl.
    TAG "" phai trung q02_zwx (cot 0) / q03x0 (cot 1) tren MOI tep."""
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); nz, nw = AZ.nap_pred(AZ.CD, ""), a1_dev(len(tab["id"]))
    t3 = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); P = x0_pred(); items = C.items_nat()
    c0p = collections.defaultdict(dict); c1p = collections.defaultdict(dict)
    for k, (i, t) in enumerate(zip(tab["id"], tab["t"])):
        c0p[i][int(t)] = [nw[k], nz[k]]
    for k, (i, t) in enumerate(zip(t3["id"], t3["t"])):
        c1p[i][int(t)] = [P["a1"][k], P["a2z"][k]]
    for s in SEEDS:
        K = hang_so(s); v = pickle.load(open(os.path.join(C.OOF_DIR, f"{s}.pkl"), "rb"))
        zwx = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_zwx_{s}.pkl"), "rb")); x0 = pickle.load(open(os.path.join(C.OOF_DIR, f"q03x0_{s}.pkl"), "rb"))
        out, d0, d1 = {}, 0.0, 0.0
        for i, z in zwx.items():
            o = np.asarray(z, np.float32).copy(); o[:, 1] = np.asarray(x0[i], np.float32)[:, 1]
            if i in c0p or i in c1p:
                it = items[i]
                n = dung(v[i], it["meta"]["lang"], int(it["fold"]), {"c0": c0p.get(i, {}), "c1": c1p.get(i, {})}, K)
                if i in c0p:
                    o[:, 0] = n[:, 0]
                if i in c1p:
                    o[:, 1] = n[:, 1]
                if not TAG:
                    h = o.astype(np.float16).astype(np.float32)
                    d0 = max(d0, float(np.abs(h[:, 0] - np.asarray(z, np.float32)[:, 0]).max())); d1 = max(d1, float(np.abs(h[:, 1] - np.asarray(x0[i], np.float32)[:, 1]).max()))
            out[i] = o
        print(f"gopdev {s}{TAG}: {len(out)} tep" + ("" if TAG else f", kiem max|d| cot0 {d0:.2e} cot1 {d1:.2e}") + f" -> {C.save_oof(f'n1112_r4_suatay{TAG}_dev_{s}', out)}", flush=True)


def kiem(a) -> None:
    """Ap ham gop cho dong dev (du doan dev san co) -> phai trung q02_zwx (cot 0) / q03x0 (cot 1)."""
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); nz, nw = AZ.nap_pred(AZ.CD, ""), A1.nap_pred("")
    t3 = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); P = np.load(os.path.join(X0.CD, "pred.npz"))
    items = C.items_nat(); rng = np.random.default_rng(0)
    ids = sorted(set(tab["id"].tolist()) & set(t3["id"].tolist())); ids = [ids[k] for k in rng.choice(len(ids), a.n, replace=False)]
    c0p = collections.defaultdict(dict); c1p = collections.defaultdict(dict)
    S = set(ids)
    for k, (i, t) in enumerate(zip(tab["id"], tab["t"])):
        if i in S:
            c0p[i][int(t)] = [nw[k], nz[k]]
    for k, (i, t) in enumerate(zip(t3["id"], t3["t"])):
        if i in S:
            c1p[i][int(t)] = [P["a1"][k], P["a2z"][k]]
    for s in SEEDS:
        K = hang_so(s)
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"{s}.pkl"), "rb"))
        zwx = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_zwx_{s}.pkl"), "rb")); x0 = pickle.load(open(os.path.join(C.OOF_DIR, f"q03x0_{s}.pkl"), "rb"))
        d0 = d1 = 0.0; nl = collections.Counter()
        for i in ids:
            it = items[i]; lang = it["meta"]["lang"]; nl[lang] += 1
            o = dung(v[i], lang, int(it["fold"]), {"c0": c0p[i], "c1": c1p[i]}, K).astype(np.float16).astype(np.float32)
            d0 = max(d0, float(np.abs(o[:, 0] - np.asarray(zwx[i], np.float32)[:, 0]).max()))
            d1 = max(d1, float(np.abs(o[:, 1] - np.asarray(x0[i], np.float32)[:, 1]).max()))
        print(f"kiem {s}: {dict(nl)} tep dev, max|d| cot0 {d0:.2e}, cot1 {d1:.2e}", flush=True)


# ---------------------------------------------------------------- cham (thuoc q08)
def cham(a) -> None:
    from experts.P4 import do_dieu_kien as DK
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KC
    from v6.natural import req_check as RC
    items = C.items_nat(); realB = KC._real_nat(items); f1n = C.fuse1()
    f1b = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{a.bo}.pkl"), "rb")); recs = recs_of(a.bo)

    def nat_of(arm, s):
        if arm == "vft4v":
            return pickle.load(open(os.path.join(C.OOF_DIR, f"{s}.pkl"), "rb")), pickle.load(open(os.path.join(C.OOF_DIR, f"{s}_{a.bo}.pkl"), "rb"))
        z = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_zwx_{s}.pkl"), "rb")); x = pickle.load(open(os.path.join(C.OOF_DIR, f"q03x0_{s}.pkl"), "rb"))
        nat = {i: np.c_[np.asarray(z[i], np.float32)[:, :1], np.asarray(x[i], np.float32)[:, 1:2]] for i in z if i in x}
        sc = pickle.load(open(os.path.join(C.OOF_DIR, f"n1112_r4_suatay{arm[5:]}_zwxx0_{s}_{a.bo}.pkl"), "rb"))
        if arm != "zwxx0":
            nat = pickle.load(open(os.path.join(C.OOF_DIR, f"n1112_r4_suatay{arm[5:]}_dev_{s}.pkl"), "rb"))
        return nat, sc

    def capx(P, F, lang, x):
        c0 = np.maximum(P[:, 0], P[:, 1]) if (x and lang == "en") else P[:, 0]
        return KC.diem_cap(np.c_[c0, np.asarray(F, np.float32)[:, 1:5]], KC.DIEM)

    def nguong_cap(nat, x):
        capn = {i: capx(np.asarray(nat[i], np.float32), f1n[i], realB[i][0], x)[0] for i in realB if i in nat and i in f1n and len(nat[i]) == len(f1n[i])}
        return {(lg, f): float(np.quantile([capn[i] for i, (l, fo) in realB.items() if i in capn and l == lg and fo != f], 1 - KC.Q2))
                for lg in ("vi", "en") for f in range(5)}

    rows_out, L = [], []
    for arm in ("vft4v", "zwxx0") + ((f"zwxx0{TAG}",) if TAG else ()):
        for s in SEEDS:
            nat, sc = nat_of(arm, s)
            th, th1 = DK.nguong(nat, realB, 0.005), DK.nguong(nat, realB, 0.005 - KC.Q2)
            tps = {x: nguong_cap(nat, x) for x in (False, True)}
            agg = collections.defaultdict(lambda: [0, 0])
            for r in recs:
                i = r["id"]
                if i not in sc:
                    continue
                P = np.asarray(sc[i], np.float32)[:, :2]; lang = r["meta"]["lang"]; key = (lang, C.D.person_fold(r["meta"])); dur = len(P) * C.DT
                eds = [e for e in r["meta"]["edits"] if str(e.get("level2", "")).startswith("03")]
                v1 = C.D.decode_file(P, th[key], dur); res = {"v1": v1}
                for x, nm in ((False, "v1+A2"), (True, "v1+A2X")):
                    rw = v1
                    if dur <= KC.DMAX:
                        rw = C.D.decode_file(P, (th1[key][0], th[key][1]), dur)
                        if i in f1b and len(f1b[i]) == len(P):
                            rw = KC.them_cap(rw, capx(P, f1b[i], lang, x), tps[x][key], th1[key][0], dur)
                    res[nm] = rw
                op = DK.op_of(r["kind"]); typ = RC.edit_type(eds[0]); col = 1 if typ == "xoa" else 0
                ms = [eds[0]["start"]] if typ == "xoa" else [eds[0]["start"], eds[0]["end"]]
                win = lambda t: P[max(0, int((t - 0.5) / C.DT)):int((t + 0.5) / C.DT) + 1, col]  # noqa: E731
                marg = float(A1._lg(max(float(win(t).max()) for t in ms)) - A1._lg(th[key][col]))
                hit = {}
                for mode, rw in res.items():
                    rw = [{**y, "kind": "segment"} for y in rw]; b = all(RC.edit_detected(e, rw) for e in eds); hit[mode] = b
                    for k in ((mode, lang, op), (mode, lang, "chung")):
                        agg[k][0] += b; agg[k][1] += 1
                rows_out.append(dict(arm=arm, seed=s, id=i, lang=lang, op=op, marg=marg, **hit))
            for mode in ("v1", "v1+A2", "v1+A2X"):
                L.append(f"| {arm} | {s} | {mode} | " + " | ".join(f"{agg[(mode, lg, op)][0]}/{agg[(mode, lg, op)][1]}" for lg in ("vi", "en") for op in ("thay", "chen", "xoa", "chung")) + " |")
            print(L[-1], flush=True)
    pickle.dump(rows_out, open(os.path.join(CD, f"cham_{a.bo}{TAG}.pkl"), "wb"))
    H = ["| arm | seed | giải mã | vi thay | vi chen | vi xoa | vi chung | en thay | en chen | en xoa | en chung |", "|" + "---|" * 11]
    open(a.out, "w", encoding="utf-8").write(f"# r4_suatay — {a.bo} (CHỈ BÁO), {time.strftime('%d/%m %H:%M')}; (b) @ 0,5 %/kênh, thước q08\n\n" + "\n".join(H + L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--bo", default="p4_suatay_claude"); ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=300); ap.add_argument("--thr", type=int, default=4); ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    {"suy": suy, "gop": gop, "gopdev": gopdev, "kiem": kiem, "cham": cham}[a.cmd](a)
