# -*- coding: utf-8 -*-
"""DAY_TB (lanes/P4/moi_1116/BAO_DAY_TB.md, cong dat truoc 22/11): cot xoa = TB logit diem DAY cua LoRA ho W, bo neo ung vien H6.
  cot --ra dm6 --tags _w6b2 _w6b2_s1 _w6b2_s2 _w6 _w8 _w12   -> experts/P4/oof/<ra>.pkl ({id: (T, 2) fp16}; cot 1 = xoa, cot 0 = 0)
  boot --moi p4_dm6 --lg vi|en                              -> P(delta > 0) bootstrap gop 3 nen (tep that), so ung vien p4_w6b2m3
  selftest
Cot: voi moi (ngon ngu, fold f): Q75 = phan vi 0,75 max L tep THAT goc cung ngon ngu fold != f (vi bo VSS);
dinh = cuc dai cuc bo cua L (cach >= 0,3 s) co L >= Q75; cot = sigmoid(L - Q75) tai dinh, 0,7x hai khung ke, 0 cho khac."""
import argparse, ast, os, pickle, sys
import numpy as np
from scipy.signal import find_peaks

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
FT8 = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong", "ft8"); OOF = os.path.join(KHO, "experts", "P4", "oof")
S3 = ("vft4v", "vft4vs1", "vft4vs2"); UV = "p4_w6b2m3"


def nap_day(tag: str) -> dict:
    p = os.path.join(FT8, f"day_ft{tag}_tatca.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    d = pickle.load(open(os.path.join(FT8, f"day_ft{tag}.pkl"), "rb")); d.update(pickle.load(open(os.path.join(FT8, f"day_ft{tag}_con.pkl"), "rb")))
    return d


def ra_cot(L: np.ndarray, q: float) -> np.ndarray:
    """L (T,) logit -> cot thua (T,) float32."""
    out = np.zeros(len(L), np.float32)
    pk, _ = find_peaks(np.r_[-np.inf, L, -np.inf], distance=15, height=q); pk = pk - 1
    p = 1.0 / (1.0 + np.exp(-(L[pk] - q)))
    for d in (-1, 1):
        k = pk + d; m = (k >= 0) & (k < len(L)); out[k[m]] = np.maximum(out[k[m]], 0.7 * p[m])
    out[pk] = p
    return out


def cot(a) -> None:
    from experts.P4 import common as C
    items = C.items_nat(); mau = pickle.load(open(os.path.join(OOF, "h6w6b2m3_vft4v.pkl"), "rb"))
    D = [nap_day(t) for t in a.tags]
    thieu = [i for i in mau if any(i not in d for d in D)]; assert not thieu, f"thieu diem day {len(thieu)} tep, vd {thieu[:3]}"
    Lg = {}
    for i in mau:
        v = [np.asarray(d[i], np.float32) for d in D]; n = min(len(x) for x in v); Lg[i] = np.mean([x[:n] for x in v], 0)
    lang = {i: items[i]["meta"]["lang"] for i in mau}; fold = {i: items[i]["fold"] for i in mau}
    that = [i for i in mau if items[i]["real"] and not (lang[i] == "vi" and items[i]["meta"].get("source") == "vss")]
    mx = {i: float(Lg[i].max()) for i in that}
    Q = {(lg, f): float(np.quantile([mx[i] for i in that if lang[i] == lg and fold[i] != f], 0.75)) for lg in ("vi", "en") for f in range(5)}
    out = {}
    for i in mau:
        T = len(mau[i]); c = ra_cot(Lg[i], Q[(lang[i], fold[i])]); c = np.r_[c, np.zeros(max(0, T - len(c)), np.float32)][:T]
        out[i] = np.c_[np.zeros(T, np.float32), c].astype(np.float16)
    p = os.path.join(OOF, f"{a.ra}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    import json; json.dump({f"{lg}|{f}": v for (lg, f), v in Q.items()} | {"tags": a.tags}, open(os.path.join(OOF, f"{a.ra}_q75.json"), "w"))
    mc = {i: float(out[i][:, 1].max()) for i in that}
    for lg in ("vi", "en"):
        r = [i for i in that if lang[i] == lg]
        tau = [np.quantile([mc[i] for i in r if fold[i] != f], 0.995, method="higher") for f in range(5)]
        print(f"{a.ra} {lg}: Q75 {[round(Q[(lg, f)], 2) for f in range(5)]}; tep that {len(r)}, cot = 0 o {np.mean([mc[i] == 0 for i in r]):.2f}; tau fold {np.round(tau, 4).tolist()}; "
              f"tep that >= tau fold minh {sum(mc[i] >= tau[fold[i]] for i in r)}; max == 1.0: {sum(mc[i] >= 0.9995 for i in r)}", flush=True)


def boot(a, B=3000, Q=0.005, W=25) -> None:
    """Nhu b2_cong.boot_en, them ngon ngu: P(delta ty le bat moc xoa > 0), lay lai tep that, gop 3 nen."""
    from v6.boundary import detect as D
    items = D.load_items(); st = "v6naten" if a.lg == "en" else "v6natvi"
    OB = {(n, s): pickle.load(open(D.tagged(D.OOFP, f"gt_{n}_{s}_ns005"), "rb")) for n in (UV, a.moi) for s in S3}
    ob0 = OB[(UV, "vft4v")]
    ids = [i for i, it in items.items() if it["set"] == st and it["cfg"] == "goc" and i in ob0 and str(it["meta"].get("source")) != "vss"]
    real = [i for i in ids if items[i]["real"]]; moc = {}
    for i in ids:
        if items[i]["real"]:
            continue
        e = items[i]["meta"].get("edits") or []; e = ast.literal_eval(e) if isinstance(e, str) else e
        fs = [int(round(x["joint"] / 0.02)) for x in e if (str(x.get("op", "")).startswith("xoa") or x.get("sub") == "cat_bo") and x.get("joint") is not None]
        fs = [f for f in fs if 0 <= f < len(ob0[i]) + W]
        if fs:
            moc[i] = fs
    pos = list(moc); Fr = np.array([items[i]["fold"] for i in real]); Fp = np.array([items[i]["fold"] for i in pos])
    DA = {k: (np.array([float(ob[i][:, 1].max()) for i in real]),
              np.array([max(float(ob[i][max(0, f - W):f + W + 1, 1].max(initial=0.0)) for f in moc[i]) for i in pos])) for k, ob in OB.items()}

    def rate(k, w):
        mx, pk = DA[k]; th = np.array([np.quantile(np.repeat(mx[Fr != f], w[Fr != f]), 1 - Q, method="higher") for f in range(5)])
        return (pk >= th[Fp]).mean()
    rng = np.random.default_rng(0); o = np.zeros(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, len(real), len(real)), minlength=len(real)); o[b] = np.mean([rate((a.moi, s), w) - rate((UV, s), w) for s in S3])
    w1 = np.ones(len(real), int)
    print(f"boot {a.moi} {a.lg}: tep that {len(real)}, tep co moc xoa {len(pos)}; ty le bat (khong lay lai) moi {np.mean([rate((a.moi, s), w1) for s in S3]):.3f} "
          f"ung vien {np.mean([rate((UV, s), w1) for s in S3]):.3f}; P(delta > 0) {np.mean(o > 0):.3f}, delta {o.mean():+.3f} ± {o.std():.3f}")


def selftest() -> None:
    L = np.full(100, -5.0, np.float32); L[20] = 3.0; L[21] = 3.0; L[60] = 0.5; L[70] = 2.0; L[75] = 1.9
    c = ra_cot(L, 1.0)
    assert c[60] == 0 and c.max() == c[20] or c.max() == c[21]; assert abs(c.max() - 1 / (1 + np.exp(-2.0))) < 1e-6
    assert c[70] > 0 and c[75] == 0, "dinh cach < 0,3 s phai bi bo"; assert (c > 0).sum() <= 7
    assert ra_cot(np.full(10, -9.0, np.float32), 0.0).max() == 0
    print("dm selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cot", "boot", "selftest"]); ap.add_argument("--ra"); ap.add_argument("--tags", nargs="+")
    ap.add_argument("--moi"); ap.add_argument("--lg", default="vi"); a = ap.parse_args()
    {"cot": cot, "boot": boot, "selftest": lambda a: selftest()}[a.cmd](a)
