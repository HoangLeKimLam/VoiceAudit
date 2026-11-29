# -*- coding: utf-8 -*-
"""r4_suatay buoc 3 — sinh TAP HOC «giong sua tay» (khong chep mau p4_suatay_claude; dac ta tu HUONG_DAN_SUA_TAY.md + thong ke mo ta).
Khac du lieu 03 may sinh cua dev: cat tai THUNG nang luong (ranh gioi tu / tieng nhin bang dang song, ke ca giua loi lien — khong can lang),
don vi 1-3 tu (doan dan ngan 0,1-2 s), fade 10 ms hai mep (p 0,5) hoac cat cung, KHONG khop am luong (p 0,8), donor cung nguoi (tep khac p 0,7 / cung tep).
Tep chu: natvi / naten nguyen_ban goc that, KHONG VSS, LOAI moi tep chu / nguon cua p4_suatay_claude va p4_suatay_mophong. fold = fold tep chu.
Ra (cache/n1112_r4_suatay/): hoc/<id>.wav, ung_r4.pkl (bang ung vien nhu a1 ung.pkl: id t k y yx fold vi real vss + wav), mel_r4.npy (float16).
Ung vien moi tep: moc ghep (y = 1), moc xoa (yx = 1, y = 0 — dung quy uoc bang A1), <= 4 thung tu nhien khong cat (>= 0,3 s xa moc, y = 0).
  python experts/P4/n1112/r4_suatay/sinh.py [--lap 4] [--lim N]
  python experts/P4/n1112/r4_suatay/sinh.py selftest"""
import argparse
import collections
import json
import os
import pickle
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a1 as A1  # noqa: E402

SR, HOP10 = 16000, 160
CD = os.path.join(C.P4, "cache", "n1112_r4_suatay")


def thung(x: np.ndarray) -> np.ndarray:
    """Moc (giay) tai thung nang luong 10 ms: cuc tieu, sau >= 4 dB so dinh hai ben trong 100 ms, cach nhau >= 100 ms, bo 0,3 s dau / cuoi (ham thuan)."""
    n = len(x) // HOP10
    e = 10 * np.log10((x[:n * HOP10].reshape(n, HOP10).astype(np.float64) ** 2).mean(1) + 1e-10)
    e = np.convolve(e, np.ones(3) / 3, "same"); out = []
    for k in range(30, n - 30):
        if e[k] > e[k - 1] or e[k] > e[k + 1]:
            continue
        if e[max(0, k - 10):k].max() - e[k] >= 4 and e[k + 1:k + 11].max() - e[k] >= 4 and (not out or k - out[-1] >= 10):
            out.append(k)
    return np.array(out) * 0.01


def fade(y: np.ndarray, dau: bool, cuoi: bool, ms: float = 10.0) -> np.ndarray:
    n = min(len(y) // 2, int(SR * ms / 1000)); y = y.copy()
    if n:
        r = np.linspace(0, 1, n, dtype=np.float32)
        if dau:
            y[:n] *= r
        if cuoi:
            y[-n:] *= r[::-1]
    return y


def doan(b: np.ndarray, rng, kmax: int, lmax: float):
    """chon k (1..kmax) don vi lien tiep giua cac thung -> (a, b) giay | None."""
    if len(b) < 2:
        return None
    for _ in range(30):
        k = int(min(rng.choice([1, 2, 3], p=[0.55, 0.3, 0.15]), kmax, len(b) - 1)); i = int(rng.integers(0, len(b) - k))
        a, c = b[i], b[i + k]
        if 0.1 <= c - a <= lmax:
            return float(a), float(c)
    return None


def sua(x, bx, d, bd, op: str, rng):
    """-> (y, moc ghep [s], moc xoa [s], meta) | None. fade 10 ms hai mep moi noi (p 0,5); khop am luong doan dan (p 0,2)."""
    muot = bool(rng.random() < 0.5); g, xo = [], []
    if op == "xoa":
        ab = doan(bx, rng, 3, 2.5)
        if ab is None:
            return None
        ia, ib = int(ab[0] * SR), int(ab[1] * SR)
        y = np.concatenate([fade(x[:ia], False, muot), fade(x[ib:], muot, False)]); xo = [ab[0]]
        return y, g, xo, {"op": op, "muot": muot, "dlen": ab[1] - ab[0]}
    sg = doan(bd, rng, 3, 2.0)
    if sg is None:
        return None
    seg = d[int(sg[0] * SR):int(sg[1] * SR)].copy()
    if rng.random() < 0.2:
        seg *= np.sqrt((np.mean(x ** 2) + 1e-10) / (np.mean(seg ** 2) + 1e-10))
    seg = fade(seg, muot, muot)
    if op == "chen":
        if not len(bx):
            return None
        a = float(rng.choice(bx)); ia = ib = int(a * SR)
    else:
        ab = doan(bx, rng, 2, 2.0)
        if ab is None:
            return None
        a = ab[0]; ia, ib = int(ab[0] * SR), int(ab[1] * SR)
    y = np.concatenate([fade(x[:ia], False, muot), seg, fade(x[ib:], muot, False)]); g = [a, a + len(seg) / SR]
    return y, g, xo, {"op": op, "muot": muot, "dlen": len(seg) / SR}


def loai_tru() -> set:
    s = set()
    for bo in ("p4_suatay_claude", "p4_suatay_mophong"):
        for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")):
            s.add(r["meta"].get("host_file"))
            for e in r["meta"].get("edits", []):
                s.add(e.get("donor_file"))
    from experts.P4 import claude_sua_tay as CS
    for p in json.load(open(f"{CS.GOI}/_claude/ke_hoach.json", encoding="utf-8")):
        s.update([p.get("goc"), p.get("nguon")])
    return {x for x in s if x}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", nargs="?", default="sinh"); ap.add_argument("--lap", type=int, default=4); ap.add_argument("--lim", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "selftest":
        t = np.arange(SR * 3) / SR; x = (np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 5 * t) > 0)).astype(np.float32) + 1e-3
        b = thung(x); assert len(b) >= 3 and np.all(np.diff(b) >= 0.1), b
        y, g, xo, m = sua(x, b, x, b, "thay", np.random.default_rng(0)); assert len(g) == 2 and g[1] > g[0]
        print("sinh selftest dat", b[:5]); return
    os.makedirs(os.path.join(CD, "hoc"), exist_ok=True); t0 = time.time()
    items = C.items_nat(); bo = loai_tru()
    hosts = sorted(i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["kind"] == "nguyen_ban" and it["real"] and it.get("wav")
                   and it["meta"].get("source") != "vss" and i not in bo and it["meta"].get("lang") in ("vi", "en"))
    if a.lim:
        hosts = hosts[:a.lim]
    per = collections.defaultdict(list)
    for i in hosts:
        per[items[i]["meta"]["person"]].append(i)
    print(f"tep chu: {len(hosts)} (loai {len(bo)} tep cua bo sua tay), {len(per)} nguoi", flush=True)
    rng = np.random.default_rng(1112); F = A1.fe(); R = collections.defaultdict(list); Ms = []; cache = {}

    def doc(i):
        if i not in cache:
            x = A1.doc_wav(items[i]["wav"]); cache.clear(); cache[i] = (x, thung(x))
        return cache[i]
    n = 0
    for i in hosts:
        it = items[i]
        for l in range(a.lap):
            op = ("thay", "chen", "xoa")[(hosts.index(i) + l) % 3]
            x, bx = doc(i)
            dn = [j for j in per[it["meta"]["person"]] if j != i]
            if dn and rng.random() < 0.7:
                j = str(rng.choice(dn)); d, bd = A1.doc_wav(items[j]["wav"]), None
                bd = thung(d)
            else:
                d, bd = x, bx
            o = sua(x, bx, d, bd, op, rng)
            if o is None:
                continue
            y, g, xo, m = o
            if len(y) < A1.L:
                continue
            nid = f"r4h_{i}_{l}_{op}"; sf.write(os.path.join(CD, "hoc", nid + ".wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
            y = A1.doc_wav(os.path.join(CD, "hoc", nid + ".wav"))                # dung dung ban da luu (luong tu 16 bit)
            moc = [(t, 1, 0) for t in g] + [(t, 0, 1) for t in xo]
            by = thung(y); neg = [t for t in by if min(abs(t - m_[0]) for m_ in moc) >= 0.3]
            moc += [(float(t), 0, 0) for t in rng.permutation(neg)[:4]]
            ts = np.array([int(round(t / C.DT)) for t, _, _ in moc])
            W, st, kk = A1.cua_so(len(y), ts)
            Ms.append(A1.mel(F, [y[s:s + W] for s in st]).astype(np.float16))
            for (t, yy, yx), tt, k in zip(moc, ts, kk):
                for key, v in (("id", nid), ("t", int(tt)), ("k", int(k)), ("y", yy), ("yx", yx), ("fold", int(it["fold"])), ("vi", it["meta"]["lang"] == "vi"),
                               ("real", False), ("vss", False), ("op", m["op"]), ("muot", m["muot"]), ("dlen", m["dlen"])):
                    R[key].append(v)
            n += 1
        if hosts.index(i) % 100 == 0:
            print(f"  {hosts.index(i)}/{len(hosts)} chu, {n} tep, {len(R['id'])} ung vien, {time.time() - t0:.0f}s", flush=True)
    tab = {k: np.array(v) for k, v in R.items()}
    np.save(os.path.join(CD, "mel_r4.npy"), np.concatenate(Ms)); pickle.dump(tab, open(os.path.join(CD, "ung_r4.pkl"), "wb"))
    print(f"sinh: {n} tep, {len(tab['id'])} ung vien (y {tab['y'].sum()}, yx {tab['yx'].sum()}, vi {tab['vi'].sum()}), {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
