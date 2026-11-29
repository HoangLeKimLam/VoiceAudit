# -*- coding: utf-8 -*-
"""don_bay_1118: DAU NHO tai dinh (ghep / xoa / khac) tren 2 cot cua FBGME3_FTBE3 + 2 cot TR3 -> DIEU CHINH DIEM cot 0 / cot 1 (khong doi giai ma).
Dau: HistGradientBoosting 3 lop, OOF 5 fold theo nguoi (it["fold"]), hoc tren natvi / naten goc (bo tep that VSS). Nhan dinh: cach moc ghep / moi xoa
gan nhat <= 0,5 s -> loai do; tep that hoac cach moi moc > 1 s -> khac; 0,5-1 s bo.
Dang dieu chinh (KHAI TRUOC, khong quet): cap dinh "cung cao" = dinh cot 0 va dinh cot 1 cach <= 0,5 s, ca hai z >= 0,5 (z = diem / tau uoc, tau uoc =
phan vi 0,995 "higher" max tep that cung ngon ngu fold khac, vi bo VSS); q = P(xoa) / (P(xoa) + P(ghep)) tai dinh z cao hon cua cap.
  D (doi loai): E = max(z0, z1); dinh cot 1 -> E * min(1, 2q), dinh cot 0 -> E * min(1, 2(1-q))   [nang ben thang, ha ben thua]
  H (chi ha)  : dinh cot 1 x min(1, 2q), dinh cot 0 x min(1, 2(1-q))
  D1 (THEM SAU sang loc vft4v — phan ra 9q_04: lo 10g den tu phia cot 0): nhu D nhung cot 0 giu nguyen; chi xac nhan tren seed CHUA xem (s1, s2)
  A (am cung, don bay 2 re): moi dinh cot 1 (>= 0,02): x min(1, 2r), r = P(xoa) / (P(xoa) + P(khac)); cot 0 giu nguyen
"Nhan dinh" = nhan ca cua so +-7 khung quanh dinh (cot thua thot: dinh + 2 khung ke 0,7x).
  hoc --s S         : dac trung + dau 5 fold + OOF 3 dang -> experts/P4/oof/db{D,H,A}_<S>.pkl, cache/n1118_don_bay/hd_<S>.pkl, chan_<S>.json
  bang --s S.. --md : bang + cong natvi (dat truoc) tu cuoi_*.json cua tc.py -> md + cache/n1118_don_bay/CONG_<tag>.json
  selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1118_don_bay")
TC = os.path.join(C.P4, "cache", "n1113_thuoc_cuoi")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
W, HW, FL = 25, 7, 0.02                       # +-0,5 s; nua cua so nhan; san dinh
DANG = ("D", "H", "A")


def oof(n: str) -> dict:
    return pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))


def nap(s: str) -> dict:
    """{id: (T, 4)}: cot 0 ung vien, cot 1 ung vien, cot 0 TR3, cot 1 TR3 (h6i8f)."""
    a, b, c, d = oof(f"fbgme3_{s}"), oof(f"h6ftbe3_{s}"), oof(f"h32tr3_{s}"), oof(f"h6i8f_{s}")
    out = {}
    for i in a:
        m = min(len(a[i]), len(b[i]), len(c[i]), len(d[i]))
        out[i] = np.c_[a[i][:m, 0], b[i][:m, 1], c[i][:m, 0], d[i][:m, 1]].astype(np.float32)
    return out


def tau_of(P: dict, info: dict) -> dict:
    """{(lg, f): (tau0, tau1)} — nhu thuoc cuoi: tep that goc cung ngon ngu fold khac, vi bo VSS, phan vi 0,995 higher."""
    real = [i for i, v in info.items() if v["real"] and i in P]
    out = {}
    for lg in ("vi", "en"):
        for f in range(5):
            v = np.array([P[i][:, :2].max(0) for i in real if info[i]["lg"] == lg and info[i]["fold"] != f])
            out[(lg, f)] = tuple(float(np.quantile(v[:, c], 0.995, method="higher")) for c in (0, 1))
    return out


def dinh(p: np.ndarray, floor: float = FL) -> np.ndarray:
    from scipy.signal import find_peaks
    return find_peaks(p.astype(float), height=floor, distance=15)[0]


def _mx(a: np.ndarray, lo: int, hi: int) -> tuple:
    lo, hi = max(0, lo), min(len(a), hi)
    if hi <= lo:
        return 0.0, -1
    k = int(np.argmax(a[lo:hi])); return float(a[lo + k]), lo + k


def dac(P: np.ndarray, t: int, tau: tuple, lg: str, st: dict) -> list:
    """Dac trung tai khung t. st = thong ke muc tep (tinh mot lan)."""
    T = len(P); z = [P[:, 0] / tau[0], P[:, 1] / tau[1]]
    r0, k0 = _mx(P[:, 0], t - W, t + W + 1); r1, k1 = _mx(P[:, 1], t - W, t + W + 1)
    a0, _ = _mx(P[:, 2], t - W, t + W + 1); a1, _ = _mx(P[:, 3], t - W, t + W + 1)
    pl, kl = _mx(z[0], t - 250, t - 15); pr, kr = _mx(z[0], t + 16, t + 251)            # mep ghep thu hai (<= 5 s)
    xl, _ = _mx(z[1], t - 250, t - 15); xr, _ = _mx(z[1], t + 16, t + 251)
    return [r0 / tau[0], r1 / tau[1], r0, r1, a0, a1, r0 - a0, r1 - a1, (k1 - k0) if k0 >= 0 and k1 >= 0 else 99,
            max(pl, pr), (t - kl if pl >= pr else kr - t) if max(pl, pr) > 0 else 300, max(xl, xr),
            st["m0"], st["m1"], st["n0"], st["n1"], r0 / tau[0] / (st["m0"] + 1e-6), r1 / tau[1] / (st["m1"] + 1e-6),
            t / T, min(t, T - t) * C.DT, T * C.DT, float(lg == "en")]


def thong_ke(P: np.ndarray, tau: tuple) -> dict:
    return {"m0": float(P[:, 0].max()) / tau[0], "m1": float(P[:, 1].max()) / tau[1],
            "n0": int((P[dinh(P[:, 0])][:, 0] >= 0.5 * tau[0]).sum()), "n1": int((P[dinh(P[:, 1])][:, 1] >= 0.5 * tau[1]).sum())}


def thong_tin(items: dict) -> dict:
    return {i: {"lg": str(it["meta"].get("lang"))[:2], "fold": int(it["fold"]), "real": bool(it["real"]) and it["cfg"] == "goc"
                and not (it["meta"].get("lang") == "vi" and it["meta"].get("source") == "vss"),
                "goc": it["cfg"] == "goc", "vss_real": bool(it["real"]) and it["meta"].get("source") == "vss"} for i, it in items.items()}


def bang_hoc(P: dict, info: dict, items: dict, tau: dict) -> tuple:
    """Moi dinh (cot 0 hoac cot 1, >= 0,02) tren tep goc khong phai that VSS -> (X, y, fold, meta)."""
    X, y, F, M = [], [], [], []
    for i, v in info.items():
        if i not in P or not v["goc"] or v["vss_real"]:
            continue
        p = P[i]; ta = tau[(v["lg"], v["fold"])]; st = thong_ke(p, ta)
        g, x = ([], []) if v["real"] or items[i]["real"] else C.joints2(items[i]["meta"])
        for c in (0, 1):
            for t in dinh(p[:, c]):
                ts = (t + 0.5) * C.DT
                dg = min([abs(ts - u) for u in g], default=9.0); dx = min([abs(ts - u) for u in x], default=9.0)
                if min(dg, dx) <= 0.5:
                    lab = 1 if dx < dg else 0
                elif items[i]["real"] or min(dg, dx) > 1.0:
                    lab = 2
                else:
                    continue
                X.append(dac(p, int(t), ta, v["lg"], st) + [c]); y.append(lab); F.append(v["fold"]); M.append((i, int(t), c))
    return np.array(X, np.float32), np.array(y), np.array(F), M


def mo_hinh():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=False, random_state=0)


def du_doan(md, p: np.ndarray, sites: list, ta: tuple, lg: str, st: dict) -> np.ndarray:
    """sites = [(t, cot)] -> (n, 3) xac suat (mot lan goi predict_proba)."""
    if not sites:
        return np.zeros((0, 3))
    return md.predict_proba(np.array([dac(p, t, ta, lg, st) + [c] for t, c in sites], np.float32))


def cap(p: np.ndarray, ta: tuple) -> list:
    """Cap dinh (t0, t1) cung cao: |t0 - t1| <= 25 khung, z0, z1 >= 0,5; ghep tham lam theo max z giam dan, moi dinh dung mot lan."""
    d0 = [t for t in dinh(p[:, 0]) if p[t, 0] >= 0.5 * ta[0]]; d1 = [t for t in dinh(p[:, 1]) if p[t, 1] >= 0.5 * ta[1]]
    ung = sorted(((max(p[a, 0] / ta[0], p[b, 1] / ta[1]), a, b) for a in d0 for b in d1 if abs(a - b) <= W), reverse=True)
    u0, u1, out = set(), set(), []
    for _, a, b in ung:
        if a not in u0 and b not in u1:
            u0.add(a); u1.add(b); out.append((int(a), int(b)))
    return out


def ap(p: np.ndarray, md, ta: tuple, lg: str, dang: str) -> np.ndarray:
    """Tra (T, 2) da dieu chinh tu p (T, 4)."""
    q_ = p[:, :2].copy(); st = thong_ke(p, ta)

    def nhan(c, t, f):
        q_[max(0, t - HW):t + HW + 1, c] *= f
    if dang == "A":
        d1 = [int(t) for t in dinh(p[:, 1])]
        for t, pr in zip(d1, du_doan(md, p, [(t, 1) for t in d1], ta, lg, st)):
            nhan(1, t, min(1.0, 2 * pr[1] / max(pr[1] + pr[2], 1e-9)))
        return q_
    cs = cap(p, ta); z = [(p[a, 0] / ta[0], p[b, 1] / ta[1]) for a, b in cs]
    PR = du_doan(md, p, [(a, 0) if z0 >= z1 else (b, 1) for (a, b), (z0, z1) in zip(cs, z)], ta, lg, st)
    for (a, b), (z0, z1), pr in zip(cs, z, PR):
        q = pr[1] / max(pr[0] + pr[1], 1e-9)
        f1, f0 = min(1.0, 2 * q), min(1.0, 2 * (1 - q))
        if dang in ("D", "D1"):
            E = max(z0, z1); f1, f0 = E * f1 / z1, E * f0 / z0
        nhan(1, b, f1)
        if dang != "D1":                                                  # D1 (sinh SAU khi xem so vft4v, xac nhan tren s1 / s2): chi cot 1 cua D
            nhan(0, a, f0)
    return q_


def auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def hoc(a) -> None:
    os.makedirs(CD, exist_ok=True)
    items = C.items_nat(sets=C.NAT); info = thong_tin(items)
    for s in a.s:
        P = nap(s); tau = tau_of(P, info)
        X, y, F, M = bang_hoc(P, info, items, tau)
        print(f"{s}: {len(y)} dinh (ghep {int((y == 0).sum())}, xoa {int((y == 1).sum())}, khac {int((y == 2).sum())})", flush=True)
        MD, pr = {}, np.zeros((len(y), 3))
        for f in range(5):
            md = mo_hinh().fit(X[F != f], y[F != f]); MD[f] = md; pr[F == f] = md.predict_proba(X[F == f])
        q = pr[:, 1] / np.maximum(pr[:, 0] + pr[:, 1], 1e-9); r = pr[:, 1] / np.maximum(pr[:, 1] + pr[:, 2], 1e-9)
        lg = X[:, -2] == 1; ch = {"tau": {f"{k[0]}{k[1]}": v for k, v in tau.items()}}
        for nm, m in (("vi", ~lg), ("en", lg)):
            j = m & (y < 2); cf = j & (X[:, 0] >= 0.5) & (X[:, 1] >= 0.5)
            k1 = m & (X[:, -1] == 1) & (y > 0)
            ch[nm] = {"auc_q_moi": auc(y[j], q[j]), "auc_z1-z0_moi": auc(y[j], X[j, 1] - X[j, 0]), "n_moi": int(j.sum()),
                      "auc_q_cungcao": auc(y[cf], q[cf]), "auc_z1-z0_cungcao": auc(y[cf], X[cf, 1] - X[cf, 0]), "n_cungcao": int(cf.sum()),
                      "auc_r_dinh_cot1": auc(y[k1] == 1, r[k1]), "auc_z1_dinh_cot1": auc(y[k1] == 1, X[k1, 1]), "n_dinh_cot1": int(k1.sum())}
            print(s, nm, json.dumps(ch[nm]), flush=True)
        pickle.dump(MD, open(os.path.join(CD, f"hd_{s}.pkl"), "wb"))
        json.dump(ch, open(os.path.join(CD, f"chan_{s}.json"), "w"), indent=1)
        for dg in a.dang:
            out = {}
            for i, p in P.items():
                v = info.get(i)
                out[i] = ap(p, MD[v["fold"]], tau[(v["lg"], v["fold"])], v["lg"], dg) if v else p[:, :2]
            print(f"  -> {C.save_oof(f'db{dg}_{s}', out)}", flush=True)


# ------------------------------------------------------------- cong natvi (dat truoc, BRIEF don_bay_1118)
MET = ("7a", "7b", "10g", "10x", "11g", "vg", "v03")


def bang(a) -> None:
    arms = [x.split("=", 1) for x in a.arms]; ss = a.s
    R = {(nm, s): json.load(open(os.path.join(TC, f"cuoi_{p.format(s=s)}.json"))) for nm, p in arms for s in ss}
    L = [f"# {a.tieu_de}", "", f"Thước cuối (`tc.py --thuoc cuoi`, A2X @ 0,5 %/kênh; vi = (b) không VSS). Ô = TB {len(ss)} seed (vg, v03 = tổng) · dưới: {' / '.join(ss)}.", ""]
    for lg in ("vi", "en"):
        L += [f"**{lg}**", "", "| bản | " + " | ".join(MET) + " |", "|---|" + "---|" * len(MET)]
        for nm, _ in arms:
            c = []
            for k in MET:
                xs = [R[(nm, s)][lg][k] for s in ss]; dm = k in ("vg", "v03")
                c.append((f"{np.sum(xs):.0f}" if dm else f"{np.mean(xs):.4f}") + "<br>" + " / ".join(f"{x:.0f}" if dm else f"{x:.3f}" for x in xs))
            L.append(f"| {nm} | " + " | ".join(c) + " |")
        L.append("")
    g = lambda nm, k, lg: np.array([R[(nm, s)][lg][k] for s in ss], float)  # noqa: E731
    kq = {}
    for moi in a.moi:
        dd = lambda k, lg: g(moi, k, lg) - g(a.ref, k, lg)  # noqa: E731
        d = lambda k, lg: float(dd(k, lg).mean())  # noqa: E731
        t = lambda k, lg: float(g(moi, k, lg).sum() - g(a.ref, k, lg).sum())  # noqa: E731
        sd = lambda k, lg: " / ".join(f"{x:+.3f}" for x in dd(k, lg))  # noqa: E731
        ok = [("**7b en TB ≥ +0,02 HOẶC 7b vi TB ≥ +0,02**", d("7b", "en") >= 0.02 or d("7b", "vi") >= 0.02,
               f"en {d('7b', 'en'):+.4f} ({sd('7b', 'en')}) · vi {d('7b', 'vi'):+.4f} ({sd('7b', 'vi')})")]
        for lg in ("vi", "en"):
            ok += [(f"7a {lg} TB giảm ≤ 0,005", d("7a", lg) >= -0.005, f"{d('7a', lg):+.4f}"),
                   (f"10g {lg} TB giảm ≤ 0,005", d("10g", lg) >= -0.005, f"{d('10g', lg):+.4f}"),
                   (f"11g {lg} TB giảm ≤ 0,005", d("11g", lg) >= -0.005, f"{d('11g', lg):+.4f}"),
                   (f"vg {lg} (tổng) ≤ +1", t("vg", lg) <= 1, f"{t('vg', lg):+.0f}"),
                   (f"v03 {lg} (tổng) ≤ +1", t("v03", lg) <= 1, f"{t('v03', lg):+.0f}"),
                   (f"7b {lg} không seed nào giảm > 0,01", dd("7b", lg).min() >= -0.01, sd("7b", lg))]
        qua = all(o for _, o, _ in ok); kq[moi] = {"qua": qua, "truot": [k for k, o, _ in ok if not o], "d7b": {lg: d("7b", lg) for lg in ("vi", "en")}}
        L += [f"**Cổng natvi (đặt trước, BRIEF don_bay_1118): {moi} − {a.ref}** ({len(ss)} seed)", ""] + \
             [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{moi}: {'QUA' if qua else 'TRƯỢT'}**", ""]
    s_ = "\n".join(L); print(s_)
    open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s_ + "\n")
    p = os.path.join(CD, f"CONG_{a.tag}.json"); json.dump(kq, open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p)


def cham(a) -> None:
    """= tc.py --thuoc cuoi cho tung bound (tc.py co dinh 3 seed): cache/n1113_thuoc_cuoi/cuoi_<bound>.json, cung dinh dang."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4.n1111.q02_req10_en import wx
    wx.BAND = (); F9.PHAN_VI, F.TACH_XOA = "higher", True
    for b in a.bound:
        p = os.path.join(TC, f"cuoi_{b}.json")
        if not os.path.exists(p):
            r = wx.do_bound(b, {"A2X"})
            json.dump({lg: {k: v for k, v in r[("A2X", 0.005, lg)].items() if k != "per"} for lg in ("vi", "en")}, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
        print(b, json.load(open(p)), flush=True)


def tron(a) -> None:
    """CHAN DOAN (khong phai ung vien): oof/<ra>_<s> = cot 0 tu oof/<c0>_<s>, cot 1 tu oof/<c1>_<s> (phan ra phan nao cua dang gay lo / lai)."""
    for s in a.s:
        g, x = oof(f"{a.c0}_{s}"), oof(f"{a.c1}_{s}"); out = {}
        for i in g:
            m = min(len(g[i]), len(x[i])); out[i] = np.c_[np.asarray(g[i])[:m, 0], np.asarray(x[i])[:m, 1]]
        print(C.save_oof(f"{a.ra}_{s}", out))


def selftest() -> None:
    p = np.zeros((300, 4), np.float32); p[100, 0] = 0.9; p[99, 0] = p[101, 0] = 0.63; p[105, 1] = 0.8; p[200, 1] = 0.5
    assert cap(p, (0.9, 0.8)) == [(100, 105)]
    assert cap(p, (2.0, 0.8)) == []                                       # z0 0,45 < 0,5

    class M:
        def __init__(s, pr):
            s.pr = pr

        def predict_proba(s, X):
            return np.array([s.pr] * len(X))
    o = ap(p, M([0.1, 0.9, 0.0]), (0.9, 0.8), "vi", "D")                 # q 0,9 -> cot 1 = E (1,0) * tau1, cot 0 x 0,2
    assert abs(o[105, 1] - 0.8) < 1e-6 and abs(o[100, 0] - 0.9 * 0.2) < 1e-6 and abs(o[99, 0] - 0.63 * 0.2) < 1e-6, o[[99, 100, 105]]
    o = ap(p, M([0.1, 0.9, 0.0]), (0.9, 0.8), "vi", "D1")                # = D phia cot 1, cot 0 giu
    assert abs(o[105, 1] - 0.8) < 1e-6 and o[100, 0] == p[100, 0]
    o = ap(p, M([0.9, 0.1, 0.0]), (0.9, 0.8), "vi", "H")                 # q 0,1 -> cot 1 x 0,2, cot 0 giu
    assert abs(o[105, 1] - 0.16) < 1e-6 and o[100, 0] == p[100, 0] and o[200, 1] == p[200, 1]
    o = ap(p, M([0.0, 0.25, 0.75]), (0.9, 0.8), "vi", "A")               # r 0,25 -> moi dinh cot 1 x 0,5
    assert abs(o[105, 1] - 0.4) < 1e-6 and abs(o[200, 1] - 0.25) < 1e-6 and o[100, 0] == p[100, 0]
    print("selftest ok")


def main() -> None:
    ap_ = argparse.ArgumentParser(); sp = ap_.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("hoc"); h.add_argument("--s", nargs="+", default=list(SEEDS)); h.add_argument("--dang", nargs="+", default=list(DANG))
    b = sp.add_parser("bang"); b.add_argument("--arms", nargs="+", required=True); b.add_argument("--moi", nargs="+", required=True)
    b.add_argument("--ref", required=True); b.add_argument("--s", nargs="+", default=list(SEEDS)); b.add_argument("--md", required=True)
    b.add_argument("--tag", required=True); b.add_argument("--tieu_de", default="N1118 don_bay_1118")
    c = sp.add_parser("cham"); c.add_argument("--bound", nargs="+", required=True)
    t = sp.add_parser("tron"); t.add_argument("--ra", required=True); t.add_argument("--c0", required=True); t.add_argument("--c1", required=True)
    t.add_argument("--s", nargs="+", default=["vft4v"])
    sp.add_parser("selftest")
    a = ap_.parse_args()
    {"hoc": hoc, "bang": bang, "cham": cham, "tron": tron, "selftest": lambda a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
