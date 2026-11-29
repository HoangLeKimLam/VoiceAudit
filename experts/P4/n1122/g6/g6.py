# -*- coding: utf-8 -*-
"""G6 buoc 2 (lanes/P4/moi_1116/BAO_G6.md): cot 0 voi thanh vien G6 thay / gop bg. Ban sao logic kh.fbg -> ge.nat -> kh.mep (khong sua ma goc), chi doi vector w.
  nat --ban g6t|g6g|bg [--s ..] -> oof/fbgme3_<ban>_<s>.pkl ; ban bg = selftest (phai tai lap fbgme3_<s>)"""
import argparse, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "h6i8_v1"))
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ket_hop")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ghep_en"))
import kh as K  # noqa: E402
os.environ["M01_CD"] = K.M01
import ge as GE  # noqa: E402
from experts.P4 import common as C  # noqa: E402

S = GE.S
BG = GE.BG
G6CD = os.path.join(C.P4, "cache", "n1118_vong", "ft8")
BAN0 = ""


def g6_hang(n):
    src = "g6n" if BAN0.startswith("g6n") else "g6"                         # C1 (BAO_C1.md): g6nt / g6ng dung OOF _g6n tren tam_g6n
    T = pickle.load(open(os.path.join(C.P4, "cache", "n1122_c1" if src == "g6n" else "n1122_g6", f"tam_{src}.pkl"), "rb")); g = np.full(len(T["y"]), np.nan)
    for f in range(5):
        o = np.load(os.path.join(G6CD, f"oof_{src}_f{f}.npy")); g[o[:, 0].astype(int)] = o[:, 1]
    assert (T["nhom"][:n] == "a").all() and not np.isnan(g[:n]).any()
    return g[:n], T


def rz(x, ref):
    m, p = np.median(x[ref]), np.percentile(x[ref], 99); return (x - m) / (p - m)


def vec(ban, s, n):
    b = np.load(BG[s])[:n].astype(np.float64)
    if ban == "bg":
        return b
    g, T = g6_hang(n)
    if ban in ("g6t", "g6nt"):
        return g
    vi, real, vss = T["vi"][:n].astype(bool), T["real"][:n].astype(bool), T["vss"][:n].astype(bool); w = np.full(n, np.nan)
    for L, ref in ((vi, vi & real & ~vss), (~vi, ~vi & real)):
        w[L] = 0.5 * (rz(b, ref) + rz(g, ref))[L]
    return w


def vi_fbg(w, s, ra):
    from experts.P4.n1111.q06_i8_day import day as DY
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    assert TV.A1.CD == K.M01
    nm0, gop0 = TV.nap_mem, TV.gop
    TV.nap_mem = lambda ten: w if ten == "w2b" else nm0(ten)
    TV.gop = lambda nen, mem, g, r: gop0(nen, list(mem) + ["w2b"], g, r)
    try:
        al = os.path.join(C.OOF_DIR, f"{s}h_kh.pkl")
        if not os.path.lexists(al):
            os.symlink(f"{s}h.pkl", al)
        DY.day(f"{s}h_kh", f"{ra}_{s}", 0.1)
    finally:
        TV.nap_mem, TV.gop = nm0, gop0


def en_ge(w, s, vao, ra):
    t6 = GE.tab(); n = len(t6["id"]); items = C.items_nat(); oof = K.oof
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(t6["id"], t6["t"]))}
    H, pv = GE.hs_en(w, f"{s}h"); add = np.full(n, np.nan); ok = (pv > 2e-4) & ~np.isnan(w)
    for f in range(5):
        m = (t6["fold"] == f) & ok; add[m] = GE.LAM * S.zs(w[m], H[f])
    v = oof(f"{vao}_{s}"); out = {}; dem = dict(thay=0, cong_bo=0, thieu=0, tep=0)
    for i, sc in v.items():
        it = items.get(i); sc = np.asarray(sc, np.float32).copy()
        if it is not None and it["meta"].get("lang") == "en" and it["set"] in C.NAT and it["cfg"] == "goc":
            c0 = sc[:, 0].copy(); D = S.P.dinh(c0); A = np.full(len(D), np.nan); dem["tep"] += 1
            for j, t in enumerate(D):
                k = next((key[(i, int(t) + d)] for d in (0, 1, -1, 2, -2) if (i, int(t) + d) in key), None)
                if k is None or np.isnan(add[k]):
                    dem["thieu"] += 1; continue
                dem["cong_bo" if c0[t] < S.G_CONG else "thay"] += 1; A[j] = add[k]
            sc[:, 0] = S.gop(c0, D, A, S.G_CONG)
        out[i] = sc
    print(f"en {s}: {dem} -> {C.save_oof(f'{ra}_{s}', out)}", flush=True)


def nat(a):
    n = len(GE.tab()["id"])
    for s in a.s:
        w = vec(a.ban, s, n)
        vi_fbg(w, s, f"fbg3_{a.ban}")
        en_ge(w, s, f"fbg3_{a.ban}", f"fbge3_{a.ban}")
        K.mep(argparse.Namespace(s=[s], vao=f"fbge3_{a.ban}", ra=f"fbgme3_{a.ban}", kiem=False))
        x, y = K.oof(f"fbgme3_{a.ban}_{s}"), K.oof(f"fbgme3_{s}")
        d = max(float(np.abs(np.asarray(x[i], np.float32) - np.asarray(y[i], np.float32)).max()) for i in y)
        nd = sum(float(np.abs(np.asarray(x[i], np.float32) - np.asarray(y[i], np.float32)).max()) > 1e-3 for i in y)
        print(f"{a.ban} {s}: vs fbgme3_{s} max|Δ| {d:.2e}, tep doi {nd} / {len(y)}", flush=True)
        if a.ban == "bg":
            assert d < 1e-3 and set(x) == set(y), "selftest BAI"


def cong(a):
    import json
    TC = os.path.join(C.P4, "cache", "n1113_thuoc_cuoi"); SS = K.SEEDS
    R = lambda nm: {s: json.load(open(os.path.join(TC, f"cuoi_gt_p4_{nm}_{s}_ns005.json"))) for s in SS}  # noqa: E731
    ref = R("w6b2m3"); L = [f"", f"**Cổng natvi G6 bước 2 (đặt trước, BAO_G6.md) — so W6B2M3**", ""]; qua = []
    for ban in a.ban:
        m = R(f"w6b2m3_{ban}")
        d = lambda lg, k: np.array([m[s][lg][k] - ref[s][lg][k] for s in SS], float)  # noqa: E731
        c = lambda lg, k: float(sum(m[s][lg][k] for s in SS) - sum(ref[s][lg][k] for s in SS))  # noqa: E731
        g10, g7 = d("vi", "10g"), d("vi", "7a")
        ok = [("cải thiện: 10g vi ≥ +0,015 (≥ 2/3 nền > 0) HOẶC 7a vi ≥ +0,01 (≥ 2/3 nền > 0)",
               (g10.mean() >= 0.015 and (g10 > 0).sum() >= 2) or (g7.mean() >= 0.01 and (g7 > 0).sum() >= 2),
               f"10g vi {g10.mean():+.4f} ({' / '.join(f'{x:+.3f}' for x in g10)}), 7a vi {g7.mean():+.4f} ({' / '.join(f'{x:+.3f}' for x in g7)})")]
        for k in ("7a", "10g", "11g"):
            for lg in ("vi", "en"):
                ok.append((f"{k} {lg} ≥ −0,005", d(lg, k).mean() >= -0.005, f"{d(lg, k).mean():+.4f}"))
        for lg in ("vi", "en"):
            ok.append((f"7b {lg} ≥ −0,01", d(lg, "7b").mean() >= -0.01, f"{d(lg, '7b').mean():+.4f}"))
            ok.append((f"vu oan {lg} (vg + v03, tổng 3 nền) ≤ +1", c(lg, "vg") + c(lg, "v03") <= 1, f"{c(lg, 'vg') + c(lg, 'v03'):+.0f}"))
        ok.append(("Req 4 en không tăng", d("en", "4").mean() <= 0, f"{d('en', '4').mean():+.4f}"))
        q = all(o for _, o, _ in ok); qua += [ban] if q else []
        L += [f"*{ban}*", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{ban}: {'QUA' if q else 'TRƯỢT'}**", ""]
    s = "\n".join(L); print(s); open(os.path.join(KHO, a.md), "a", encoding="utf-8").write(s + "\n")
    od = os.path.join(C.P4, "cache", "n1122_c1" if a.ban[0].startswith("g6n") else "n1122_g6"); os.makedirs(od, exist_ok=True); open(os.path.join(od, "QUA_NAT" if qua else "TRUOT_NAT"), "w").write(",".join(qua))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["nat", "cong"]); ap.add_argument("--ban", nargs="+", required=True); ap.add_argument("--md")
    ap.add_argument("--s", nargs="+", default=list(K.SEEDS)); a = ap.parse_args()
    if a.cmd == "nat":
        assert len(a.ban) == 1 and a.ban[0] in ("bg", "g6t", "g6g", "g6nt", "g6ng"); a.ban = a.ban[0]; BAN0 = a.ban; nat(a)
    else:
        cong(a)
