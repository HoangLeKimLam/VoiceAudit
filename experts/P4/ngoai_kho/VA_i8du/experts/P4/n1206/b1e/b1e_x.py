# -*- coding: utf-8 -*-
"""06/12 B1E (lanes/P4/moi_0612/BAO_B1E.md): bang chung VAT LY «tep THAT mang vet cat tu nguon» + dinh gia GIA DINH (khong phai ket qua, cho P0).
Khong dung diem cot ghep / xoa de chon tep, khong dung nhan sua (tru de bao do nhay K2 tren moc xoa that).
  song                 -> cache/n1206_b1e/song.pkl : su kien K2a-d tren tep that natvi goc khong VSS + naten goc, vet cat tu tao, moc xoa that
  luoi                 -> cache/n1206_b1e/luoi.pkl : K1 (z luoi max / thoi diem / gia thuyet, p99 theo nguon x gia thuyet)
  kb                   -> cache/n1206_b1e/kb.json  : K1, K12 = K1 ∪ K2 (theo tieu chi dat truoc) + bang tung tep
  gia --bound B --tag T [--ref P]  (CHAY TRONG CAY VA_i8du) -> cache/n1206_b1e/gia_<T>.json : nhom dat nguong + thuoc cuoi A2X + A1R cho GOC / K1 / K12
  bao                  -> experts/P4/dem/N1206_B1E.md"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1206_b1e")
SR, B = 16000, 32                                   # khoi 2 ms
S3 = ("vft4v", "vft4vs1", "vft4vs2")
KINDS = ("K2a", "K2b", "K2c", "K2d")
TEN_K = {"K2a": "tắt tức thời", "K2b": "bật tức thời", "K2c": "nhảy mẫu trong lời", "K2d": "khe dưới sàn nhiễu giữa lời"}


def db(p):
    return 10 * np.log10(np.asarray(p, np.float64) + 1.0)


def gom(ts, v, khe=0.010):
    """gop cac lan ban cach nhau < khe (s) thanh 1 su kien (giu thoi diem dau, v lon nhat)."""
    out = []
    for t, x in zip(ts, v):
        if out and t - out[-1][2] < khe:
            out[-1][1] = max(out[-1][1], x); out[-1][2] = t
        else:
            out.append([t, x, t])
    return [(t, x) for t, x, _ in out]


def vi_tri(x, ts, S, N):
    a = max(int(ts * SR), 1); L, R = db(np.mean(x[max(a - 960, 0):a] ** 2)), db(np.mean(x[a:a + 960] ** 2))
    return "lời" if min(L, R) >= S - 20 else "lặng" if max(L, R) <= N + 6 else "mép"


def do_song(x):
    """x: mau int16 (float64). -> (S, N, [(kind, t, do_manh, vi_tri)]) theo BAO_B1E K2a-d."""
    n = len(x); nb = n // B
    if n < 8000:
        return 0.0, 0.0, []
    e10 = db((x[: n // 160 * 160].reshape(-1, 160) ** 2).mean(1)); S, N = float(np.percentile(e10, 95)), float(np.percentile(e10, 10))
    p2 = (x[: nb * B].reshape(nb, B) ** 2).mean(1); e2 = db(p2); ev = []
    j = np.arange(30, nb - 30); W = np.lib.stride_tricks.sliding_window_view(e2, 5)
    pre4, post4 = db((p2[j - 2] + p2[j - 1]) / 2), db((p2[j] + p2[j + 1]) / 2)
    nhay = e2[j - 1] - e2[j]
    for kind, m in (("K2a", (pre4 >= S - 10) & (W[j].max(1) <= N + 3) & (nhay >= 25)),
                    ("K2b", (W[j - 5].max(1) <= N + 3) & (post4 >= S - 10) & (-nhay >= 25))):
        ev += [(kind, t, v) for t, v in gom(j[m] * B / SR, np.abs(nhay[m]))]
    d2 = np.zeros(n); d2[1:-1] = x[2:] - 2 * x[1:-1] + x[:-2]
    c = np.concatenate([[0.0], np.cumsum(d2 ** 2)]); cx = np.concatenate([[0.0], np.cumsum(x ** 2)]); i = np.arange(800, n - 800)
    sig = np.sqrt(np.maximum(c[i + 161] - c[i - 160] - (c[i + 9] - c[i - 8]), 0) / 304) + 1e-9; r = np.abs(d2[i]) / sig
    ax = np.abs(x); clip = np.lib.stride_tricks.sliding_window_view(np.pad(ax, 2), 5).max(1)[i] >= 32000
    m = (r >= 20) & (db((cx[i + 161] - cx[i - 160]) / 321) >= S - 15) & ~clip
    ev += [("K2c", t, v) for t, v in gom(i[m] / SR, r[m])]
    lo = np.diff(np.r_[0, (e2 <= N - 10).astype(np.int8), 0]); st, en = np.where(lo == 1)[0], np.where(lo == -1)[0]
    for s0, e0 in zip(st, en):
        if 3 <= e0 - s0 <= 100 and s0 >= 30 and e0 <= nb - 30 and db(p2[s0 - 5:s0].mean()) >= S - 15 and db(p2[e0:e0 + 5].mean()) >= S - 15:
            ev.append(("K2d", s0 * B / SR, (e0 - s0) * 2.0))
    return S, N, [(k, round(float(t), 4), round(float(v), 2), vi_tri(x, t, S, N)) for k, t, v in sorted(ev, key=lambda z: z[1])]


def ds():
    """[(id, wav, nguon, lg, real, moc xoa)] natvi goc khong VSS + naten goc."""
    from experts.P4 import common as C
    items = C.items_nat(); out = []
    for i in sorted(items):
        it = items[i]; s = str(it["meta"].get("source"))
        if it["set"] not in ("v6natvi", "v6naten") or it["cfg"] != "goc" or not it.get("wav") or s == "vss":
            continue
        out.append((i, it["wav"], s, "vi" if it["set"] == "v6natvi" else "en", bool(it["real"]), C.joints2(it["meta"])[1]))
    return out


def doc(w):
    import soundfile as sf
    x, sr = sf.read(w, dtype="int16"); assert sr == SR, w
    return (x if x.ndim == 1 else x[:, 0]).astype(np.float64)


def song(a) -> None:
    os.makedirs(CD, exist_ok=True); D = ds(); out = {"that": {}, "tutao": {}, "xoa": {}}
    for k, (i, w, s, lg, real, xo) in enumerate(D):
        x = doc(w)
        if real:
            S, N, ev = do_song(x); out["that"][i] = {"src": s, "lg": lg, "S": S, "N": N, "dur": len(x) / SR, "ev": ev}
            rng = np.random.default_rng(k); n = len(x); s0 = int(rng.uniform(0.2, 0.6) * n); dl = min(int(rng.uniform(0.2, 1.0) * SR), max(n - s0 - SR, 0))
            if dl > 0:
                y = np.concatenate([x[:s0], x[s0 + dl:]]); S2, N2, ev2 = do_song(y); j = s0 / SR
                out["tutao"][i] = {"src": s, "lg": lg, "vt": vi_tri(y, j, S2, N2), "hit": sorted({e[0] for e in ev2 if abs(e[1] - j) <= 0.02})}
        elif xo:
            S, N, ev = do_song(x)
            out["xoa"][i] = {"src": s, "lg": lg, "moc": [(float(j), vi_tri(x, j, S, N), sorted({e[0] for e in ev if abs(e[1] - j) <= 0.02})) for j in xo]}
        if k % 500 == 0:
            print(f"  {k}/{len(D)}", flush=True)
    p = os.path.join(CD, "song.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print({kk: len(v) for kk, v in out.items()}, "->", p)


HV = ("MP3 48k/576", "MP3 44,1k/576", "AAC 44,1k/1024", "AAC 48k/1024", "AAC 44,1k/1024 sk (A3K)")


def luoi(a) -> None:
    D = [x for x in ds() if x[4]]; C4 = os.path.join(KHO, "experts", "P4", "cache")
    pk = os.path.join(C4, "n1206_luoimuk", "all.pkl"); vi = pickle.load(open(pk if os.path.exists(pk) else os.path.join(C4, "n1205_luoimu", "all.pkl"), "rb"))
    en = pickle.load(open(os.path.join(C4, "n1206_luoimuke", "all.pkl"), "rb"))
    Z = {}
    for i, _, s, lg, _, _ in D:
        hs = (vi if lg == "vi" else en).get(i)
        if not hs:
            continue
        Z[i] = {"src": s, "lg": lg, "h": []}
        for k, (rate, N, hop, z) in enumerate(hs):
            z = np.asarray(z, np.float32); t = int(np.argmax(z)) if len(z) else 0
            nm = HV[k] if lg == "vi" else "16k/512 KBD @128 (A3K)"
            Z[i]["h"].append((nm, float(z.max()) if len(z) else 0.0, round(t * hop, 3)))
    P = collections.defaultdict(list)
    for i, r in Z.items():
        for nm, zm, _ in r["h"]:
            P[(r["src"], nm)].append(zm)
    p99 = {k: float(np.quantile(v, 0.99, method="higher")) for k, v in P.items()}
    for i, r in Z.items():
        r["K1"] = [(nm, zm, t, p99[(r["src"], nm)]) for nm, zm, t in r["h"] if zm >= 10 and p99[(r["src"], nm)] < 5]
    out = {"Z": Z, "p99": p99, "n": {k: len(v) for k, v in P.items()}, "pmax": {k: float(np.max(v)) for k, v in P.items()}, "vi_cache": pk if os.path.exists(pk) else "n1205_luoimu"}
    p = os.path.join(CD, "luoi.pkl"); pickle.dump(out, open(p, "wb")); print("luoi:", len(Z), "tep;", sum(bool(r["K1"]) for r in Z.values()), "K1 ->", p)


def kb(a) -> None:
    So, Lu = pickle.load(open(os.path.join(CD, "song.pkl"), "rb")), pickle.load(open(os.path.join(CD, "luoi.pkl"), "rb"))
    T = So["that"]; nsrc = collections.Counter(r["src"] for r in T.values()); ban = collections.Counter()
    for i, r in T.items():
        for k in {e[0] for e in r["ev"]}:
            ban[(r["src"], k)] += 1
    hl = {(s, k): ban[(s, k)] / nsrc[s] <= 0.05 for s in nsrc for k in KINDS}          # cong dac hieu dat truoc
    k1 = sorted(i for i, r in Lu["Z"].items() if r["K1"])
    k2 = sorted(i for i, r in T.items() if any(hl[(r["src"], e[0])] for e in r["ev"]))
    k2x = sorted(i for i, r in T.items() if r["ev"])                                  # do nhay KHONG dat truoc: bo cong dac hieu
    json.dump({"K1": k1, "K2": k2, "K12": sorted(set(k1) | set(k2)), "K12X": sorted(set(k1) | set(k2x)), "hieu_luc": {f"{s}|{k}": v for (s, k), v in hl.items()},
               "ban": {f"{s}|{k}": ban[(s, k)] for s in nsrc for k in KINDS}, "nsrc": nsrc}, open(os.path.join(CD, "kb.json"), "w"), indent=1, ensure_ascii=False)
    print("K1", len(k1), "K2", len(k2), "K12", len(set(k1) | set(k2)))


def gia(a) -> None:
    """CHAY TRONG CAY: nhom dat nguong (top 5 tep that fold khac, moi lg / kenh / fold) + thuoc cuoi A2X + A1R cho GOC / K1 / K12."""
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem"))
    import s5b
    from v6.boundary import fuse9 as F9, fusion as F
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = ()
    KB = json.load(open(os.path.join(CD, "kb.json"))); out = {}
    for s in S3:
        b = a.bound.format(s=s); ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",)); G = {}
        for c in (0, 1):
            th = ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, 0.005)
            for lg in ("vi", "en"):
                for k in range(5):
                    pool = sorted((i for i in ctx.real if ctx.lang[i] == lg and ctx.fold[i] != k), key=lambda i: -ctx.mb[i][c])
                    G[f"{lg}|{c}|{k}"] = {"top": [(i, float(ctx.mb[i][c])) for i in pool[:5]], "th": th[(lg, k)], "n": len(pool)}
        R = {"nhom": G, "fold": {i: ctx.fold[i] for i in ctx.real}, "lang": {i: ctx.lang[i] for i in ctx.real}}
        goc = KCD.ZA1_PKL; KCD.ZA1_PKL = os.path.join(KHO, "experts", "P4", "cache", f"giai_ma_hoc_{b.replace('gt_p4_', '')}.pkl"); assert os.path.exists(KCD.ZA1_PKL), KCD.ZA1_PKL
        u = wx.giai_ma("A2X", KCD.Q2)
        try:
            for nm in a.kb.split(","):
                bo = set(KB[nm]) if nm != "GOC" else set(); c_ = copy.copy(ctx)
                c_.real = [i for i in ctx.real if i not in bo]; c_.ids = [i for i in ctx.ids if i not in bo]; c_._th, c_._r3, c_._rr = {}, {}, {}
                src = {i: str(c_.items[i]["meta"].get("source")) for i in c_.ids}
                sets = {"vi": [i for i in c_.ids if c_.items[i]["set"] == "v6natvi" and src[i] != "vss"], "en": [i for i in c_.ids if c_.items[i]["set"] == "v6naten"]}
                rec = {r["id"]: r for r in c_.records(0.005, 0.005, 0.0025, 0.0)}
                for lg, ids in sets.items():
                    rs = [rec[i] for i in ids]; m = {k: float(v) for k, v in KCD._chi(rs).items() if isinstance(v, (int, float, np.number))}
                    m.update({f"p0_{k}": v for k, v in s5b.chi(rs).items()})
                    m["loai_fold"] = dict(collections.Counter(int(ctx.fold[i]) for i in bo if i in ctx.real and ctx.lang[i] == lg))
                    R[f"{nm}|{lg}"] = m
                print(s, nm, {lg: round(R[f"{nm}|{lg}"]["7b"], 4) for lg in sets}, flush=True)
        finally:
            u(); KCD.ZA1_PKL = goc
        if a.ref and "GOC" in a.kb.split(","):
            ref = json.load(open(os.path.join(KHO, a.ref.format(s=s))))
            R["lech_ref"] = max(abs(R[f"GOC|{lg}"][k] - ref[lg][k]) for lg in ("vi", "en") for k in ("7a", "7b", "10g", "10x", "11g"))
            print(s, "lech GOC vs ref", R["lech_ref"], flush=True)
        out[s] = R; del ctx
    p = os.path.join(CD, f"gia_{a.tag}.json"); json.dump(out, open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p); print("->", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["song", "luoi", "kb", "gia", "bao"])
    ap.add_argument("--bound", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--ref", default=""); ap.add_argument("--kb", default="GOC,K1,K12")
    a = ap.parse_args()
    if a.cmd == "bao":
        sys.path.insert(0, HERE); import bao_b1e; bao_b1e.main()  # noqa: E401,E702
    else:
        {"song": song, "luoi": luoi, "kb": kb, "gia": gia}[a.cmd](a)
