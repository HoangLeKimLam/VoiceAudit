# -*- coding: utf-8 -*-
"""r3_dieukien (lanes/P4/nghien_cuu_1112/r3_dieukien.md): T4.5 tren NEN ZW+X0+W+X va ung vien ZB (Zip = TB logit zip + zipaug q07).
Ma tran tep dieu kien dung y nhu ban nop: cot 0 vi = zipwh (a2z.gop), cot 0 en = W (wx.gop), cot 1 = X0 (q03 x0.gop);
hang so lay tu bang ung vien tep tu nhien (fold khac). Thanh vien cham lai tep dieu kien bang mo hinh fold = person_fold (OOF).
  ung                 : bang ung vien tep dieu kien (dinh cot 0 > 2e-4 hop dinh cot 1 >= 0,02, hop 3 seed vft) -> cache/ung.pkl
  suy --bo B [--lim N]: GPU: a1 / zip / zipaug tai moi ung vien -> cache/suy_<bo>.npz ; --kiem: cham lai ung vien TU NHIEN, so pred_f*.npy
  kiem                : ap() len tep tu nhien phai tai lap q02_zwx cot 0 + q03x0 cot 1
  zb                  : oof n1112_r3_dieukien_zb_<s>.pkl (= q02_zwx, dong vi thay bang zipwh voi Zip = TB(zip, zipaug))
  buoc0               : cong buoc 0 ZB (diem q07 dk co san, nen vft, 8 o vi)
  tong [--ban REF ZB] : bang T4.5 gop 3 seed + KTC + tran T1 (nguong theo dk) / T2 (phu ung vien) -> dem/N1112_R3_DIEUKIEN.md
  selftest"""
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

D1 = os.path.join(C.P4, "cache", "n1111_m01_nen_vi"); DZ = os.path.join(D1, "a2z")
Q3 = os.path.join(C.P4, "cache", "n1111_q03_xoa_tvien"); Q7 = os.path.join(C.P4, "cache", "n1111_q07_dieukien")
CD = os.path.join(C.P4, "cache", "n1112_r3_dieukien")
NENS = ("vft4v", "vft4vs1", "vft4vs2")
BOS = ("p4_dieukien", "p4_dieukien_kenh", "m08_dieukien2")
LAM, SAN0, SAN1, Q = 0.5, 2e-4, 0.02, 0.005
MEMS = ("a1", "zip", "zipaug")


def lg(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def dinh(c, san):
    """cuc dai dia phuong; cot 0: > 2e-4 (a1.dinh), cot 1: >= 0,02 (x0.dinh) (ham thuan)."""
    c = np.asarray(c, np.float32); l = np.r_[-1, c[:-1]]; r = np.r_[c[1:], -1]
    m = (c > san) if san == SAN0 else (c >= san)
    return np.where(m & (c >= l) & (c >= r))[0]


def ap(c, f, cst, diem, san):
    """doi c tai dinh: p = sigmoid(logit c[t] + sum_j LAM * a_j * (x_j - md_j) / s_j); hai khung ke cung ti le (nhu a2z / wx / x0.gop)."""
    c0 = np.asarray(c, np.float32).copy(); nc = c0.copy(); D = dinh(c0, san); Ds = set(D.tolist())
    for t in D:
        xs = diem(int(t))
        if xs is None:
            continue
        add = sum(LAM * a * (x - md) / s for x, (a, md, s) in zip(xs, cst[f]))
        p = 1 / (1 + np.exp(-(lg(c0[t]) + add))); nc[t] = p
        for d in (-1, 1):
            if 0 <= t + d < len(nc) and (t + d) not in Ds:
                nc[t + d] = min(c0[t + d] * p / c0[t], p)
    return nc


# ---------------------------------------------------------------- hang so tu bang ung vien tu nhien
def _pq(x, r):
    return float(np.percentile(x[r], 99) - np.median(x[r]))


def nap_tu_nhien():
    """bang m01 (cot 0) + du doan a1 / zip / zipaug; bang q03 (cot 1) + du doan a1 / zip."""
    from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
    t0 = pickle.load(open(os.path.join(D1, "ung.pkl"), "rb"))
    P0 = {"a1": A1.nap_pred(""), "zip": AZ.nap_pred(DZ, ""), "zipaug": np.load(os.path.join(Q7, "pred_zipaug.npy"))}
    P0["zb"] = 0.5 * (P0["zip"] + P0["zipaug"])
    t1 = pickle.load(open(os.path.join(Q3, "ung.pkl"), "rb")); z = np.load(os.path.join(Q3, "pred.npz"))
    return t0, P0, t1, {"a1": z["a1"], "zip": z["a2z"]}


def hang_so(nen: str, ban: str, T=None) -> dict:
    """cst[(cot, lang)][f] = [(a, md, s) moi thanh vien] + ten thanh vien; ban REF: zipwh = (zip, a1); ZB: (zb, a1)."""
    t0, P0, t1, P1 = T or nap_tu_nhien()
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb"))
    m = pickle.load(open(os.path.join(C.OOF_DIR, f"m01_nen_vi_{nen}.pkl"), "rb"))
    col = lambda src, tab, k: np.array([float(src[i][t, k]) if (i in src and t < len(src[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])  # noqa: E731
    out = {}
    # zipwh vi (a2z.gop: lv tu vft, that vi khong VSS, ok = p > 2e-4 & du thanh vien)
    mem = (["zb"] if ban == "ZB" else ["zip"]) + ["a1"]
    pv = col(v, t0, 0); ok = (pv > SAN0) & np.all([~np.isnan(P0[x]) for x in mem], 0); lv = lg(pv)
    ref = t0["vi"] & t0["real"] & ~t0["vss"] & ok
    out[(0, "vi")] = ({f: [(_pq(lv, ref & (t0["fold"] != f)), float(np.median(P0[x][ref & (t0["fold"] != f)])), _pq(P0[x], ref & (t0["fold"] != f)))
                           for x in mem] for f in range(5)}, mem)
    # W en (wx.gop: lv tu m01_nen_vi, that en, ok = p > 2e-4 & co a1)
    pv = col(m, t0, 0); ok = (pv > SAN0) & ~np.isnan(P0["a1"]) & ~t0["vi"]; lv = lg(pv); ref = ~t0["vi"] & t0["real"] & ok
    out[(0, "en")] = ({f: [(_pq(lv, ref & (t0["fold"] != f)), float(np.median(P0["a1"][ref & (t0["fold"] != f)])), _pq(P0["a1"], ref & (t0["fold"] != f)))]
                       for f in range(5)}, ["a1"])
    # X0 (x0.gop: lv tu m01_nen_vi cot 1, ref = that & p >= 0,02 & lang & ~(vss & vi); z = k (m - md); en = TB(z a1, z zip))
    pv = col(m, t1, 1); lv = lg(pv); that = t1["real"] & (pv >= SAN1)
    for lang, ms in (("vi", ["zip"]), ("en", ["a1", "zip"])):
        L = t1["vi"] == (lang == "vi"); rf = that & L & ~(t1["vss"] & (lang == "vi")); d = {}
        for f in range(5):
            row = []
            for x in ms:
                r = rf & (t1["fold"] != f) & ~np.isnan(P1[x])
                row.append((_pq(lv, r) / _pq(P1[x], r) / len(ms), float(np.median(P1[x][r])), 1.0))
            d[f] = row
        out[(1, lang)] = (d, ms)
    return out


def ap_tep(s, f, lang, cst, diem) -> np.ndarray:
    """s (T, >=2) nen vft -> [cot 0 sau zipwh / W, cot 1 sau X0]; diem(cot, t) -> {ten: logit} | None."""
    s = np.asarray(s, np.float32)
    out = s[:, :2].copy()
    for k, san in ((0, SAN0), (1, SAN1)):
        c, ms = cst[(k, lang)]
        out[:, k] = ap(s[:, k], f, c, lambda t, k=k, ms=ms: (lambda d: None if d is None or any(x not in d or np.isnan(d[x]) for x in ms) else [d[x] for x in ms])(diem(k, t)), san)
    return out


# ---------------------------------------------------------------- bang ung vien tep dieu kien
def man(bo: str) -> list:
    return json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))


def cond_of(r: dict) -> str:
    return r["id"][: -len(r["src"]) - 1].split("_", 1)[1]


def ung(a) -> None:
    os.makedirs(CD, exist_ok=True); t0 = time.time(); R = collections.defaultdict(list); wav = {}
    for bo in BOS:
        V = [pickle.load(open(os.path.join(C.OOF_DIR, f"{n}_{bo}.pkl"), "rb")) for n in NENS]
        for r in man(bo):
            if not all(r["id"] in v for v in V):
                continue
            T = min(len(v[r["id"]]) for v in V)
            ts = np.unique(np.concatenate([dinh(v[r["id"]][:T, 0], SAN0) for v in V] + [dinh(v[r["id"]][:T, 1], SAN1) for v in V]))
            wav[r["id"]] = os.path.normpath(os.path.join(C.D.V4, r["wav"]))
            for t in ts:
                R["id"].append(r["id"]); R["t"].append(int(t)); R["fold"].append(C.D.person_fold(r["meta"])); R["bo"].append(bo)
        print(f"ung {bo}: {len(set(R['id']))} tep tich luy, {len(R['id'])} ung vien, {time.time() - t0:.0f}s", flush=True)
    tab = {k: np.array(v) for k, v in R.items()}; tab["wav"] = wav
    pickle.dump(tab, open(os.path.join(CD, "ung.pkl"), "wb"))
    print(f"ung: {len(wav)} tep, {len(tab['id'])} ung vien")


def _models(f: int, dev: str):
    import torch
    from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
    ms = {}
    for m, (mk, p) in {"a1": (A1.mo_hinh, os.path.join(D1, f"m_f{f}.pt")), "zip": (lambda d: AZ.mo_hinh(d, nap=False), os.path.join(DZ, f"m_f{f}.pt")),
                       "zipaug": (lambda d: AZ.mo_hinh(d, nap=False), os.path.join(Q7, "hocz", f"mq07_f{f}.pt"))}.items():
        mo = mk(dev); mo.load_state_dict(torch.load(p, map_location=dev, weights_only=True)); mo.eval(); ms[m] = mo
    return ms


def _cham(ms, F, x, ts, dev) -> dict:
    """{ten: logit (len ts)} cho mot tep; cua so ngan hon L -> nan (nhu x0.suy / q07 cham_dk)."""
    import torch
    from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
    out = {m: np.full(len(ts), np.nan) for m in ms}
    w1, s1, k1 = A1.cua_so(len(x), ts); w2, s2, k2 = AZ.cua_so(len(x), ts)
    with torch.no_grad():
        if w1 == A1.L:
            M = torch.from_numpy(A1.mel(F, [x[s:s + w1] for s in s1]).astype(np.float16).astype(np.float32)).to(dev)
            out["a1"] = ms["a1"](M, torch.from_numpy(k1).to(dev)).cpu().numpy()
        if w2 == AZ.L:
            Fz = AZ.fbank([x[s:s + w2] for s in s2]); fb = np.zeros((len(ts), 200, 80), np.float16); fb[:, : Fz.shape[1]] = Fz[:, :200]
            fb = torch.from_numpy(fb.astype(np.float32)).to(dev); kk = torch.from_numpy(AZ.k_ra(k2)).to(dev)
            for m in ("zip", "zipaug"):
                out[m] = ms[m](fb, kk).cpu().numpy()
    return out


def suy(a) -> None:
    import torch
    from experts.P4.n1111.m01_nen_vi import a1 as A1
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"; F = A1.fe(); t0 = time.time()
    if a.kiem:                                                          # cham lai ung vien tu nhien (bang m01) -> so voi pred OOF
        tab = pickle.load(open(os.path.join(D1, "ung.pkl"), "rb")); items = C.items_nat()
        T0, P0, _, _ = nap_tu_nhien(); rng = np.random.default_rng(0); D = collections.defaultdict(list)
        for f in range(5):
            ms = _models(f, dev); ids = list(dict.fromkeys(tab["id"][tab["fold"] == f].tolist())); ids = [ids[k] for k in rng.choice(len(ids), a.lim, replace=False)]
            for i in ids:
                r = np.where(tab["id"] == i)[0]; o = _cham(ms, F, A1.doc_wav(items[i]["wav"]), tab["t"][r], dev)
                for m in MEMS:
                    D[m] += list(np.abs(o[m] - P0[m][r]))
        for m in MEMS:
            d = np.array(D[m]); d = d[~np.isnan(d)]
            print(f"kiem suy {m}: n {len(d)}, |delta| max {d.max():.4f}, p99 {np.percentile(d, 99):.4f} -> {'DAT' if d.max() <= 1e-2 else 'LECH'}", flush=True)
        return
    tab = pickle.load(open(os.path.join(CD, "ung.pkl"), "rb"))
    for bo in a.bo:
        sel = np.where(tab["bo"] == bo)[0]
        if a.lim:
            keep = set(list(dict.fromkeys(tab["id"][sel].tolist()))[: a.lim]); sel = np.array([k for k in sel if tab["id"][k] in keep])
        P = {m: np.full(len(tab["id"]), np.nan) for m in MEMS}
        for f in range(5):
            ms = _models(f, dev); s = sel[tab["fold"][sel] == f]; ids = list(dict.fromkeys(tab["id"][s].tolist()))
            for n, i in enumerate(ids):
                r = s[tab["id"][s] == i]; o = _cham(ms, F, A1.doc_wav(tab["wav"][i]), tab["t"][r], dev)
                for m in MEMS:
                    P[m][r] = o[m]
            vr = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
            print(f"suy {bo} fold {f}: {len(ids)} tep, {len(s)} ung vien, {time.time() - t0:.0f}s, VRAM dinh {vr:.0f} MiB", flush=True)
            del ms
        np.savez(os.path.join(CD, f"suy_{bo}{'_lim' if a.lim else ''}.npz"), idx=sel, **{m: P[m][sel] for m in MEMS})
        print(f"suy {bo}: thieu a1 {np.isnan(P['a1'][sel]).sum()}, zip {np.isnan(P['zip'][sel]).sum()} / {len(sel)}", flush=True)


# ---------------------------------------------------------------- kiem tai lap tren tep tu nhien
def kiem(a) -> None:
    T = nap_tu_nhien(); t0, P0, t1, P1 = T; items = C.items_nat()
    k0 = {(i, int(t)): k for k, (i, t) in enumerate(zip(t0["id"], t0["t"]))}; k1 = {(i, int(t)): k for k, (i, t) in enumerate(zip(t1["id"], t1["t"]))}
    for nen in a.nen:
        cst = hang_so(nen, "REF", T)
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb")); m = pickle.load(open(os.path.join(C.OOF_DIR, f"m01_nen_vi_{nen}.pkl"), "rb"))
        z = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_zwx_{nen}.pkl"), "rb")); x0 = pickle.load(open(os.path.join(C.OOF_DIR, f"q03x0_{nen}.pkl"), "rb"))
        mx, nlech, n, c1lech = 0.0, 0, 0, 0
        for i, it in items.items():
            if not (it["set"] in C.NAT and it["cfg"] == "goc" and i in v and i in z):
                continue
            lang = it["meta"]["lang"]
            base = np.asarray(v[i] if lang == "vi" else m[i], np.float32).copy(); base[:, 1] = np.asarray(m[i], np.float32)[:, 1]
            c1lech += not np.allclose(np.asarray(m[i], np.float32)[:, 1], np.asarray(v[i], np.float32)[:, 1], atol=1e-3)

            def diem(k, t, i=i):
                if k == 0:
                    j = k0.get((i, t)); return None if j is None else {x: P0[x][j] for x in ("a1", "zip")}
                j = k1.get((i, t)); return None if j is None else {x: P1[x][j] for x in ("a1", "zip")}
            o = ap_tep(base, int(it["fold"]), lang, cst, diem)
            d = max(float(np.abs(o[:, 0] - np.asarray(z[i], np.float32)[:, 0]).max()), float(np.abs(o[:, 1] - np.asarray(x0[i], np.float32)[:, 1]).max()))
            mx = max(mx, d); nlech += d > 1e-3; n += 1
        print(f"kiem {nen}: {n} tep, max|delta| {mx:.2e}, tep lech > 1e-3: {nlech}; cot 1 m01_nen_vi != vft: {c1lech} tep -> {'DAT' if nlech == 0 else 'LECH'}", flush=True)


# ---------------------------------------------------------------- ZB tren tep tu nhien (cho ghep_thu)
def zb(a) -> None:
    T = nap_tu_nhien(); t0, P0, _, _ = T; items = C.items_nat()
    k0 = {(i, int(t)): k for k, (i, t) in enumerate(zip(t0["id"], t0["t"]))}
    for nen in NENS:
        cst = hang_so(nen, "ZB", T); c, ms = cst[(0, "vi")]
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb")); w = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_zwx_{nen}.pkl"), "rb"))
        n = 0
        for i, it in items.items():
            if it["set"] in C.NAT and it["cfg"] == "goc" and it["meta"].get("lang") == "vi" and i in w:
                s = np.asarray(w[i], np.float32).copy()
                s[:, 0] = ap(np.asarray(v[i], np.float32)[:, 0], int(it["fold"]), c,
                             lambda t, i=i: (lambda j: None if j is None or any(np.isnan(P0[x][j]) for x in ms) else [P0[x][j] for x in ms])(k0.get((i, t))), SAN0)
                w[i] = s; n += 1
        print(f"zb {nen}: {n} tep vi -> {C.save_oof(f'n1112_r3_dieukien_zb_{nen}', w)}", flush=True)


# ---------------------------------------------------------------- T4.5
def _diem_dk(tab, S):
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    return lambda i: (lambda k, t: (lambda j: None if j is None else {m: S[m][j] for m in S})(key.get((i, t))))


def thu(bans: list, buoc0: bool = False) -> tuple:
    """F[(ban, bo, cond, lang, op)][src] = [(g, k) moi seed]; V[(ban, bo, cond, lang)] = [vu oan goc, dk, n]; O = tran T1; U = tran T2."""
    from experts.P4 import do_dieu_kien as DK
    items = C.items_nat(); T = nap_tu_nhien()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    tab = pickle.load(open(os.path.join(CD, "ung.pkl"), "rb"))
    S = {m: np.full(len(tab["id"]), np.nan) for m in MEMS}
    for bo in BOS:
        p = os.path.join(CD, f"suy_{bo}.npz")
        if os.path.exists(p):
            z = np.load(p)
            for m in MEMS:
                S[m][z["idx"]] = z[m]
    S["zb"] = 0.5 * (S["zip"] + S["zipaug"])
    diem = _diem_dk(tab, S)
    F = collections.defaultdict(lambda: collections.defaultdict(list)); V = collections.defaultdict(lambda: np.zeros(3, int))
    O = collections.defaultdict(lambda: collections.defaultdict(list)); U = collections.defaultdict(lambda: np.zeros(2, int))
    have = {bo for bo in BOS if os.path.exists(os.path.join(CD, f"suy_{bo}.npz"))}       # tep khong co ung vien van duoc cham (diem nen giu nguyen)
    for nen in NENS:
        m01 = pickle.load(open(os.path.join(C.OOF_DIR, f"m01_nen_vi_{nen}.pkl"), "rb"))
        nat = {"REF": (pickle.load(open(os.path.join(C.OOF_DIR, f"q02_zwx_{nen}.pkl"), "rb")), pickle.load(open(os.path.join(C.OOF_DIR, f"q03x0_{nen}.pkl"), "rb"))),
               "ZB": (pickle.load(open(os.path.join(C.OOF_DIR, f"n1112_r3_dieukien_zb_{nen}.pkl"), "rb")) if "ZB" in bans else None, None),
               "VFT": (m01, m01)}
        M, TH, CST = {}, {}, {}
        for b in bans:
            g0, g1 = nat[b]; g1 = g1 if g1 is not None else nat["REF"][1]
            M[b] = {i: np.stack([np.asarray(g0[i], np.float32)[:, 0], np.asarray(g1[i], np.float32)[:, 1]], 1) for i in g0}
            TH[b] = DK.nguong(M[b], real)
            CST[b] = hang_so(nen, b, T) if b != "VFT" else None
        for bo in [x for x in BOS if x in have]:
            vc = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}_{bo}.pkl"), "rb"))
            rows = []
            for r in man(bo):
                if r["id"] not in vc or r["src"] not in M[bans[0]]:
                    continue
                lang, f, op, c = r["meta"]["lang"], C.D.person_fold(r["meta"]), DK.op_of(r["kind"]), cond_of(r)
                for b in bans:
                    s = np.asarray(vc[r["id"]], np.float32)[:, :2] if b == "VFT" else ap_tep(vc[r["id"]], f, lang, CST[b], diem(r["id"]))
                    g, gb = DK.cham_tep(M[b][r["src"]], TH[b][(lang, f)], r["meta"]); k, kb = DK.cham_tep(s, TH[b][(lang, f)], r["meta"])
                    if op == "that":
                        V[(b, bo, c, lang)] += (gb, kb, 1)
                    else:
                        F[(b, bo, c, lang, op)][r["src"]].append((g, k))
                    rows.append((b, c, lang, op, f, r, s))
                if nen == NENS[0] and op != "that":                     # tran T2: phu ung vien +-100 ms (seed 0, nen vft, cot theo thao tac)
                    k = 1 if op == "xoa" else 0; san = SAN1 if k else SAN0; e = r["meta"]["edits"][0]
                    mocs = [e["joint"]] if k else [e["start"], e["end"]]
                    for nm, sc in (("goc", m01[r["src"]]), ("dk", vc[r["id"]])):
                        ts = dinh(np.asarray(sc, np.float32)[:, k], san) * C.DT
                        U[(bo, c, lang, op, nm)] += (int(all(np.any(np.abs(ts - x) <= C.TOL) for x in mocs)), 1)
            # tran T1: nguong theo dieu kien, in-sample (q 0,5 % tren tep that cua chinh dk, gop moi fold)
            for b in bans:
                mx = collections.defaultdict(list)
                for (bb, c, lang, op, f, r, s) in rows:
                    if bb == b and op == "that":
                        mx[(c, lang)].append(s.max(0))
                thc = {k: tuple(float(np.quantile(np.array(v)[:, j], 1 - Q)) for j in (0, 1)) for k, v in mx.items()}
                for (bb, c, lang, op, f, r, s) in rows:
                    if bb == b and op != "that" and (c, lang) in thc:
                        g, _ = DK.cham_tep(M[b][r["src"]], TH[b][(lang, f)], r["meta"]); k, _ = DK.cham_tep(s, thc[(c, lang)], r["meta"])
                        O[(b, bo, c, lang, op)][r["src"]].append((g, k))
        print(f"thu {nen} xong", flush=True)
    return F, V, O, U


def gop(F, key, srcs=None, rng=None, B=2000):
    A = np.array([np.sum(v, 0) for s, v in F[key].items() if srcs is None or s in srcs], float)
    if not len(A) or A[:, 0].sum() == 0:
        return (float("nan"),) * 4 + (0, 0, len(A))
    x = A[:, 1].sum() / A[:, 0].sum(); I = (rng or np.random.default_rng(0)).integers(0, len(A), (B, len(A))); Bb = A[I]
    xb = Bb[..., 1].sum(1) / np.maximum(Bb[..., 0].sum(1), 1)
    return x, float(np.quantile(xb, .025)), float(np.quantile(xb, .975)), float(np.mean(xb >= 0.6)), int(A[:, 0].sum()), int(A[:, 1].sum()), len(A)


NHOM = {"vang": ("vang03", "vang06", "vang10", "chong"), "ồn": ("on10", "on10b", "on10c", "on25", "on25b"),
        "kênh gọi / app": ("app_zalo_tin_nhan", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi", "app_whatsapp_telegram"),
        "nén ≥ 24 kbps": ("opus24", "mp3_32", "aac_24", "aac_32", "opus_32", "mp3_128"), "nén < 24 (báo riêng)": ("amrwb_12",)}
DICH = [("m08_dieukien2", c) for c in ("app_zalo_tin_nhan", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi", "on10", "on10b", "on10c")] + \
       [("p4_dieukien_kenh", c) for c in ("app_zalo_tin_nhan", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi", "app_whatsapp_telegram")]


def tong(a) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    F, V, O, U = thu(a.ban)
    pickle.dump({"F": {k: dict(v) for k, v in F.items()}, "V": dict(V), "O": {k: dict(v) for k, v in O.items()}, "U": dict(U)},
                open(os.path.join(CD, f"tong_{'_'.join(a.ban)}.pkl"), "wb"))
    L = [f"# N1112 r3_dieukien — T4.5 trên NỀN ZW+X0+W+X ({time.strftime('%d/%m %H:%M')})", "",
         "Kế hoạch / cổng: `lanes/P4/nghien_cuu_1112/r3_dieukien.md`. Mã: `experts/P4/n1112/r3_dieukien/r3.py`. Ma trận tệp điều kiện dựng như bản nộp "
         "(zipwh vi / W en / X0 xoá, hằng số từ tệp tự nhiên fold khác, thành viên OOF theo person_fold); ngưỡng `do_dieu_kien.nguong` 0,5 %/kênh từ tệp thật "
         "natvi / naten gốc fold khác của CHÍNH bản; × = tổng bắt dk / tổng bắt gốc, gộp 3 seed nền; KTC 95 % bootstrap ghép đôi theo nguồn (2 000 lần); "
         "P = P(× ≥ 0,6); `!` = < 0,60. Không có giải mã học A1 / A2X (như mọi bảng T4.5).", ""]
    conds = [(bo, c) for bo in BOS for c in sorted({k[2] for k in F if k[1] == bo})]
    nh = {c: n for n, cs in NHOM.items() for c in cs}
    for b in a.ban:
        L += [f"## Bản {b}", "", "| nhóm | bộ / dk | lang | thay: × (KTC) P | chèn | xoá | vu oan tệp thật gốc → dk (3 seed) |", "|---|---|---|---|---|---|---|"]
        for bo, c in sorted(conds, key=lambda x: (list(NHOM).index(nh.get(x[1], "nén < 24 (báo riêng)")), x[1], x[0])):
            for lang in ("vi", "en"):
                cells = []
                for o in ("thay", "chen", "xoa"):
                    x, lo, hi, p, kg, kd, n = gop(F, (b, bo, c, lang, o))
                    cells.append(f"{x:.2f} ({lo:.2f}–{hi:.2f}) P{p:.2f} [{kg}→{kd}]" + (" !" if x < 0.6 else ""))
                v = V[(b, bo, c, lang)]
                L.append(f"| {nh.get(c, '?')} | {bo.replace('p4_dieukien', 'p4dk')} / {c} | {lang} | " + " | ".join(cells) + f" | {v[0]} → {v[1]} / {v[2]} |")
        L.append("")
    b = a.ban[0]
    L += [f"## Trần cho ô vang / chồng (bản {b})", "",
          "T1 = ngưỡng THEO ĐIỀU KIỆN in-sample (q 0,5 % trên chính tệp thật của dk, gộp fold) — trần mọi cách hiệu chuẩn / ước RT60 mù trên nền này. "
          "T2 = phủ ứng viên: tỉ lệ thao tác có đỉnh (ghép: cả hai mép ±100 ms, cột 0 > 2e-4; xoá: mối nối ±100 ms, cột 1 ≥ 0,02), dk / gốc, seed vft4v — "
          "trần mọi thành viên chấm lại trên ứng viên của nền (nền bỏ sót thì thành viên không thấy).", "",
          "| bộ / dk | lang | × nền thay / chèn / xoá | T1 thay / chèn / xoá | T2 phủ dk / gốc: thay / chèn / xoá |", "|---|---|---|---|---|"]
    for bo, c in conds:
        if nh.get(c) not in ("vang", "ồn", "kênh gọi / app"):
            continue
        for lang in ("vi", "en"):
            x0 = [gop(F, (b, bo, c, lang, o))[0] for o in ("thay", "chen", "xoa")]
            x1 = [gop(O, (b, bo, c, lang, o))[0] for o in ("thay", "chen", "xoa")]
            u = []
            for o in ("thay", "chen", "xoa"):
                d, g = U[(bo, c, lang, o, "dk")], U[(bo, c, lang, o, "goc")]
                u.append(f"{d[0] / max(d[1], 1) / max(g[0] / max(g[1], 1), 1e-9):.2f} ({d[0]}/{g[0]})")
            L.append(f"| {bo.replace('p4_dieukien', 'p4dk')} / {c} | {lang} | " + " / ".join(f"{x:.2f}" for x in x0) + " | " + " / ".join(f"{x:.2f}" for x in x1) + " | " + " / ".join(u) + " |")
    # tom tat theo nhom: o te nhat
    L += ["", f"## Tóm tắt theo nhóm (bản {b}): ô thấp nhất và số ô < 0,60 / tổng ô", "", "| nhóm | ghép vi | ghép en | xoá vi | xoá en |", "|---|---|---|---|---|"]
    for n_, cs in NHOM.items():
        row = []
        for lang, ops in (("vi", ("thay", "chen")), ("en", ("thay", "chen")), ("vi", ("xoa",)), ("en", ("xoa",))):
            xs = [(gop(F, (b, bo, c, lang, o))[0], f"{bo.replace('p4_dieukien', 'p4dk')}/{c}/{o}") for bo, c in conds if c in cs for o in ops]
            xs = [x for x in xs if x[0] == x[0]]
            if not xs:
                row.append("–"); continue
            mn = min(xs); row.append(f"{mn[0]:.2f} ({mn[1]}); {sum(x < 0.6 for x, _ in xs)}/{len(xs)} < 0,6")
        L.append(f"| {n_} | " + " | ".join(row) + " |")
    if "ZB" in a.ban:
        L += ["", cong_nhan(F, V, a.ban)]
    md = "\n".join(L) + "\n"
    open(a.out, "w", encoding="utf-8").write(md); print(md)


def cong_nhan(F, V, bans) -> str:
    """muc 1-2 cong nhan ZB (dat truoc 17:16): Delta x ghep vi TB tren DICH, KTC ghep doi, theo seed; so o < 0,6; vang03."""
    rng = np.random.default_rng(1); keys = [(bo, c, o) for bo, c in DICH for o in ("thay", "chen")]
    srcs = sorted({s for bo, c, o in keys for s in F[("REF", bo, c, "vi", o)]})
    def dx(I=None, seed=None):
        d = []
        for bo, c, o in keys:
            r = []
            for b in ("REF", "ZB"):
                Fk = F[(b, bo, c, "vi", o)]
                A = np.array([np.asarray(Fk[s])[[seed] if seed is not None else slice(None)].sum(0) if s in Fk else (0, 0) for s in srcs], float)
                A = A[I] if I is not None else A
                r.append(A[:, 1].sum() / max(A[:, 0].sum(), 1))
            d.append(r[1] - r[0])
        return float(np.mean(d))
    m = dx(); bs = [dx(rng.integers(0, len(srcs), len(srcs))) for _ in range(500)]; lo = float(np.quantile(bs, .025))
    ps = [dx(seed=k) for k in range(3)]
    nb = {b: sum(gop(F, (b, bo, c, "vi", o))[0] < 0.6 for (bb, bo, c, lang, o) in F if bb == b and lang == "vi" and o in ("thay", "chen") and c != "amrwb_12") for b in ("REF", "ZB")}
    v3 = {b: np.mean([gop(F, (b, "p4_dieukien", "vang03", "vi", o))[0] for o in ("thay", "chen")]) for b in ("REF", "ZB")}
    c1 = m >= 0.02 and lo > 0 and min(ps) >= 0; c2 = nb["ZB"] <= nb["REF"] and v3["ZB"] >= v3["REF"] - 0.02
    return (f"**Cổng nhận ZB mục 1–2:** Δ× ghép vi TB {len(keys)} ô đích {m:+.3f} (KTC 95 % cận dưới {lo:+.3f}; theo seed " + " / ".join(f"{p:+.3f}" for p in ps)
            + f") [{'đạt' if c1 else 'BẠI'}]; ô ghép vi < 0,6: REF {nb['REF']} → ZB {nb['ZB']}; vang03 {v3['REF']:.2f} → {v3['ZB']:.2f} [{'đạt' if c2 else 'BẠI'}]. "
            "Mục 3 (7a / 7b / Req 10 / vu oan) và 4 (RTF) xem `r3_dieukien.md`.")


# ---------------------------------------------------------------- buoc 0 ZB (diem q07 co san)
def buoc0(a) -> None:
    from experts.P4 import do_dieu_kien as DK
    sys.path.insert(0, os.path.dirname(Q7))
    from experts.P4.n1111.q07_dieukien import aug as G
    items = C.items_nat(); T = nap_tu_nhien(); t0, P0, _, _ = T
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    k0 = {(i, int(t)): k for k, (i, t) in enumerate(zip(t0["id"], t0["t"]))}
    cnt = collections.defaultdict(lambda: [0, 0])
    o8 = [("m08_dieukien2", c) for c in ("on10b", "on10c", "app_zalo_tin_nhan", "app_goi_ghi_lai")] + [("p4_dieukien_kenh", c) for c in ("app_zalo_tin_nhan", "app_goi_ghi_lai")] + [("p4_dieukien", "vang03")]
    for nen in NENS:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb")); ban = {}
        for b in ("REF", "ZB"):
            c, ms = hang_so(nen, b, T)[(0, "vi")]
            nat = {}
            for i, it in items.items():
                if it["set"] in C.NAT and it["cfg"] == "goc" and i in v:
                    s = np.asarray(v[i], np.float32)[:, :2].copy()
                    if it["meta"]["lang"] == "vi":
                        s[:, 0] = ap(s[:, 0], int(it["fold"]), c, lambda t, i=i: (lambda j: None if j is None or any(np.isnan(P0[x][j]) for x in ms) else [P0[x][j] for x in ms])(k0.get((i, t))), SAN0)
                    nat[i] = s
            ban[b] = (nat, DK.nguong(nat, real), c, ms)
        for bo, cond in o8:
            vc = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}_{bo}.pkl"), "rb"))
            dd = {m: pickle.load(open(os.path.join(Q7, "dk", f"{bo}__{cond}__{m}.pkl"), "rb")) for m in ("a1", "zip", "zipaug")}
            dd["zb"] = {k: 0.5 * (dd["zip"][k] + dd["zipaug"][k]) for k in dd["zip"] if k in dd["zipaug"]}
            ids = {i for i, _ in dd["a1"]}
            for r in G.man(bo):
                if r["id"] not in ids or r["src"] not in v or r["meta"]["lang"] != "vi" or G.cond_of(r) != cond:
                    continue
                f, op = C.D.person_fold(r["meta"]), DK.op_of(r["kind"])
                if op not in ("thay", "chen"):
                    continue
                for b, (nat, th, c, ms) in ban.items():
                    nm = {"zb": "zb", "zip": "zip", "a1": "a1"}
                    s = np.asarray(vc[r["id"]], np.float32)[:, :2].copy()
                    s[:, 0] = ap(s[:, 0], f, c, lambda t, i=r["id"]: None if any((i, t) not in dd[nm[x]] for x in ms) else [dd[nm[x]][(i, t)] for x in ms], SAN0)
                    for k, sc in (("goc", nat[r["src"]]), ("dk", s)):
                        bat, _ = DK.cham_tep(sc, th[("vi", f)], r["meta"]); q = cnt[(b, bo, cond, k)]; q[1] += 1; q[0] += bool(bat)
        print(f"buoc0 {nen} xong", flush=True)
    x = {(b, bo, c): (cnt[(b, bo, c, 'dk')][0] / max(cnt[(b, bo, c, 'dk')][1], 1)) / max(cnt[(b, bo, c, 'goc')][0] / max(cnt[(b, bo, c, 'goc')][1], 1), 1e-9) for b in ("REF", "ZB") for bo, c in o8}
    L = ["| bộ / dk | × zipwh (REF) | × ZB | Δ |", "|---|---|---|---|"] + [f"| {bo} / {c} | {x[('REF', bo, c)]:.3f} | {x[('ZB', bo, c)]:.3f} | {x[('ZB', bo, c)] - x[('REF', bo, c)]:+.3f} |" for bo, c in o8]
    d = np.mean([x[("ZB", bo, c)] - x[("REF", bo, c)] for bo, c in o8[:-1]]); dv = x[("ZB",) + o8[-1]] - x[("REF",) + o8[-1]]
    L.append(f"\n**Bước 0 ZB:** Δ× TB 6 ô kênh / ồn {d:+.3f} (cần ≥ +0,02), vang03 {dv:+.3f} (cần ≥ −0,02) ⇒ {'ĐẠT' if d >= 0.02 and dv >= -0.02 else 'BẠI'}")
    md = "\n".join(L); print(md); open(os.path.join(CD, "buoc0.md"), "w", encoding="utf-8").write(md + "\n")


def rtf(a) -> None:
    """phuong phap q12 / q14 (khong sua q14): REF = q12_K1 (1 A1 + 1 Zip, G1, W khong cong, X0 0,02); ZB = them 1 Zip tren ung vien qua G1."""
    from experts.P4.n1111.q14_rtf_cong import q14
    q14.RCFG = {"q12_K1": (1, 1, False, 0.02), "ZB": (1, 2, False, 0.02)}; q14.OUT = CD
    q14.rtf(a)


def bao(a) -> None:
    """7a / 7b / Req 10 / vu oan @ 0,5 % (giai ma A2X) REF vs ZB, 3 seed (nhu bag.bao, khong sua wx.py)."""
    from experts.P4.n1111.q02_req10_en import wx
    wx.ARMS = (("STACK", "gt_p4_q02_zwxx0_{s}_ns005", "A2X"), ("ZB+X0+W+X", "gt_p4_n1112_r3_zb_{s}_ns005", "A2X"))
    _bd = wx.ba_dong
    wx.ba_dong = lambda b, g, f, langs=("vi", "en"): _bd(b, g, f, ("vi", "en"))
    md = os.path.join(C.DEM, "N1112_R3_DIEUKIEN_ZB.md")
    wx.bao(argparse.Namespace(out=md, limit=0, smoke=False, seeds=list(wx.SEEDS), ba=True, dai=False))
    t = open(md, encoding="utf-8").read().replace("# N1111 Q02 — W + X chính thức trên STACK", "# r3 ZB (Zip = TB zip + zipaug) trên chồng đầy đủ; STACK = REF ZW+X0+W+X", 1)
    open(md, "w", encoding="utf-8").write(t)


def selftest() -> None:
    c = np.full(30, 1e-5, np.float32); c[5] = 0.5; c[4] = c[6] = 0.3; c[20] = 0.01
    assert dinh(c, SAN0).tolist() == [5, 20] and dinh(c, SAN1).tolist() == [5]
    cst = {0: [(2.0, 0.0, 1.0)]}
    o = ap(c, 0, cst, lambda t: [1.0] if t == 5 else None, SAN0)
    p = 1 / (1 + np.exp(-(lg(0.5) + LAM * 2.0))); assert abs(o[5] - p) < 1e-6 and abs(o[4] - min(0.3 * p / 0.5, p)) < 1e-6 and o[20] == c[20]
    F = {("vi", "thay"): {"a": [(True, True)], "b": [(True, False)]}}
    assert gop(F, ("vi", "thay"))[0] == 0.5
    print("r3 selftest dat")


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("cmd"); ap_.add_argument("--bo", nargs="*", default=list(BOS)); ap_.add_argument("--lim", type=int, default=0)
    ap_.add_argument("--kiem", action="store_true"); ap_.add_argument("--nen", nargs="*", default=list(NENS))
    ap_.add_argument("--ban", nargs="*", default=["REF"]); ap_.add_argument("--out", default=os.path.join(C.DEM, "N1112_R3_DIEUKIEN.md"))
    a = ap_.parse_args()
    {"ung": ung, "suy": suy, "kiem": kiem, "zb": zb, "buoc0": buoc0, "tong": tong, "rtf": rtf, "bao": bao, "selftest": lambda a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
