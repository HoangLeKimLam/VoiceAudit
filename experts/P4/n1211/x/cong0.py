# -*- coding: utf-8 -*-
"""Luong X 11/12: cong buoc 0 (lanes/P4/moi_0612/BAO_X.md §2). Muc cot H6 nen DU, chi fold 0, 3 nen; CHI DOC cay VA_i8du, khong ghi tep nao.
  .venv/bin/python experts/P4/n1211/x/cong0.py kiem            # tai lap h6w6b2m3_<s> (ft = M3, z san pham)
  .venv/bin/python experts/P4/n1211/x/cong0.py cong [--x oof]  # nhanh NEN (W6B2 seed 0) vs nhanh X (fold 0 = oof_ft_w6b2x_p0)"""
import argparse, collections, os, pickle, sys
import numpy as np
TREE = "/data/work/longvnm/local/VA_i8du"; KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, TREE); sys.path.insert(0, os.path.join(TREE, "experts/P4/n1116/vong_1118"))
FT8 = os.path.join(TREE, "experts/P4/cache/n1118_vong/ft8")
os.environ["FT_CD"], os.environ["FT_TAG"] = FT8, "_w6b2m3"
import h6ft8 as H  # noqa: E402  (ban trong cay: KHO = cay, OOF / ung.pkl cua nen DU)
from experts.P4 import common as C  # noqa: E402
X0 = H.X0
S3 = ("vft4v", "vft4vs1", "vft4vs2"); DT, TOL, EPS = 0.02, 0.5, 2.44e-4
assert C.OOF_DIR.startswith(TREE), C.OOF_DIR


def lg(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - EPS); return np.log(p / (1 - p))


def z_ft(m, lv, ref, fold):
    """fold != 0: ref cac fold ngoai {0, f}; fold 0: ref = fold 0 cua chinh m (BAO_X §2)."""
    z = np.full(len(m), np.nan)
    for f in range(5):
        r = ref & ~np.isnan(m) & ((fold == 0) if f == 0 else ((fold != f) & (fold != 0)))
        k = (np.percentile(lv[r], 99) - np.median(lv[r])) / (np.percentile(m[r], 99) - np.median(m[r]))
        z[fold == f] = k * (m[fold == f] - np.median(m[r]))
    return z


def cot(s, tab, SRC, ft, prod):
    """cot xoa (float16) moi tep, nhu h6ft8.main voi --vi a2z,x1x,x1g,ft --en --enm ft --g 0."""
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    vids = set(tab["id"][tab["vi"]].tolist()); eids = set(tab["id"][~tab["vi"]].tolist()); E = ~tab["vi"]
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_zw_{s}q.pkl"), "rb")); dep = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_{s}.pkl"), "rb"))
    pv = np.array([float(v[i][t, 1]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = X0.lg(pv); ref = tab["real"] & (pv >= X0.SAN) & tab["vi"] & ~tab["vss"]
    zf = (lambda m, l, r: X0.z_theo_fold(m, l, r, tab["fold"])) if prod else (lambda m, l, r: z_ft(m, l, r, tab["fold"]))
    Z = np.nanmean([X0.z_theo_fold(SRC[k], lv, ref, tab["fold"]) for k in ("a2z", "x1x", "x1g")] + [zf(ft, lv, ref)], 0)
    pd_ = np.array([float(dep[i][t, 1]) if (i in dep and t < len(dep[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    ld = X0.lg(pd_); Ze = zf(ft, ld, tab["real"] & (pd_ >= X0.SAN) & E)
    n = collections.Counter(); out = {}
    for i, d in dep.items():
        c = np.asarray(d, np.float32)[:, 1].copy()
        if i in vids and i in v:
            c0 = np.asarray(v[i], np.float32)[:, 1].copy(); c1 = H.cot1(c0, X0.dinh(c0), i, key, Z, ~np.isnan(Z), 0.0, n); m = min(len(c), len(c1)); c[:m] = c1[:m]
        elif i in eids:
            c = H.cot1(c.copy(), X0.dinh(c), i, key, Ze, ~np.isnan(Ze), 0.0, n)
        out[i] = c.astype(np.float16)
    return out


def nap():
    tab = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); SRC = H.nguon(tab); n = len(tab["id"]); return tab, SRC, n


def kiem(a):
    tab, SRC, n = nap()
    for s in S3:
        o = cot(s, tab, SRC, SRC["ft"], True); g = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb"))
        d = max(float(np.abs(o[i].astype(np.float32) - np.asarray(g[i], np.float32)[:, 1]).max()) for i in o)
        print(f"kiem {s}: {len(o)} tep, max |Δ| cot xoa so h6w6b2m3 = {d:.6f}", flush=True)


def danh(O, it, RC):
    """{lang: (bat, n moi, tep that fold 0 >= nguong, nguong)} — fold 0, nguong hang 3 tep that fold != 0."""
    r = {}
    for lang in ("vi", "en"):
        ids = [i for i, v in it.items() if v["meta"].get("lang") == lang and i in O]
        mx = {i: float(lg(O[i]).max()) for i in ids if it[i]["real"]}
        thr = sorted((m for i, m in mx.items() if it[i]["fold"] != 0), reverse=True)[2]
        vo = sum(m >= thr for i, m in mx.items() if it[i]["fold"] == 0); bat = nm = 0
        for i in ids:
            if it[i]["real"] or it[i]["fold"] != 0:
                continue
            L = lg(O[i])
            for e in it[i]["meta"].get("edits", []):
                if RC.is_segment(e) and RC.edit_type(e) == "xoa":
                    f = int(RC.joint_of(e) / DT + 1e-6); w = int(TOL / DT); nm += 1; bat += float(L[max(0, f - w):f + w + 1].max(initial=-99.0)) >= thr
        r[lang] = (bat, nm, vo, thr)
    return r


def cong(a):
    from v6.natural import req_check as RC
    tab, SRC, n = nap()
    it = {i: v for i, v in C.items_nat().items() if v["set"] in C.NAT and v["cfg"] == "goc" and str(v["meta"].get("source")) != "vss"}
    f0 = np.load(os.path.join(FT8, "oof_ft_w6b2.npy"))[:n]; x = np.load(a.x)[:n]; z0 = tab["fold"] == 0
    assert not np.isnan(f0).any() and not np.isnan(x[z0]).any(), "thieu diem"
    f1 = f0.copy(); f1[z0] = x[z0]
    print(f"hang fold 0: {int(z0.sum())}; Pearson(nen, X) fold 0 = {np.corrcoef(f0[z0], x[z0])[0, 1]:.3f}", flush=True)
    T = collections.defaultdict(list)
    for s in S3:
        R = {nm: danh(cot(s, tab, SRC, ft, False), it, RC) for nm, ft in (("nen", f0), ("x", f1))}
        for lang in ("vi", "en"):
            (b0, m0, v0, t0), (b1, m1, v1, t1) = R["nen"][lang], R["x"][lang]; assert m0 == m1 and t0 == t1
            print(f"{s} {lang}: bat {b0} -> {b1} / {m0} (Δ {b1 - b0:+d}); tep that fold 0 >= nguong {v0} -> {v1}; nguong {t0:.3f}", flush=True)
            T[lang].append((b0, b1, v0, v1))
    for lang in ("vi", "en"):
        b0, b1, v0, v1 = np.mean(T[lang], 0)
        print(f"TB 3 nen {lang}: bat {b0:.1f} -> {b1:.1f} (Δ {b1 - b0:+.1f}); tep that fold 0 >= nguong {v0:.1f} -> {v1:.1f}")
    (vb0, vb1, vv0, vv1), (eb0, eb1, ev0, ev1) = np.mean(T["vi"], 0), np.mean(T["en"], 0)
    g = {"C0a vi >= +10": vb1 - vb0 >= 10, "C0b en >= -3": eb1 - eb0 >= -3, "C0c that vi <= +1": vv1 <= vv0 + 1, "C0c that en <= +1": ev1 <= ev0 + 1}
    print("CONG:", g, "=>", "QUA" if all(g.values()) else "TRUOT")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["kiem", "cong"]); ap.add_argument("--x", default=os.path.join(KHO, "experts/P4/cache/n1211_x/oof_ft_w6b2x_p0.npy"))
    a = ap.parse_args(); {"kiem": kiem, "cong": cong}[a.cmd](a)
