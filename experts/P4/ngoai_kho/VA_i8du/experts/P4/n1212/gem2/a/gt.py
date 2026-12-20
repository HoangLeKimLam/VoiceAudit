# -*- coding: utf-8 -*-
"""11/12 GEM-A — CHAY TRONG CAY VA_i8du (job chep file bang sed; GOC = kho goc, chi doc dac.pkl).
  hoc --bound B [--pp2] [--ra P]  A1R NHANH: = giai_ma_hoc.hoc nhung chi hoc bien the khong_ft (oof 5 fold + full) — la bien the duy nhat
                                  req10.patch / on_dinh.ghi_rec dung. --pp2: nhan y = 0,35 IoU + 0,65 1(|da - a| <= 0,5 & |db - b| <= 0,5)
                                  + 4 dac trung SSM / copy-move (goc/step0_pp2.compute_ssm_and_copymove_features) noi vao moi de cu.
  kiem --bound B                  hoc nhanh tren bound nen phai cho du doan TRUNG mo hinh A1R hien hanh (za1) tren moi de cu.
  tran --bound B                  tran PP2: moi dong ghep cong (nhanh vung / rong / capdp / gan) co nhan: v3 / A1R hien hanh / co san de cu
                                  dat ca hai mep <= 0,5 s (trong ~24 de cu) — vi va en.
  rec --bound B --za P --ra R     records A2X + A1R(P) f03 0,5 % -> cache/n1212_gem2a/rec_<R>.pkl  {lg: [records]}
  pb --bound B --ra R             = n1209/len5/pb.py tren bound B -> cache/n1212_gem2a/pb_<R>.pkl"""
import argparse, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
sys.path.insert(0, KHO)
GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"
CD = os.path.join(KHO, "experts", "P4", "cache", "n1212_gem2a")
from experts.P4 import giai_ma_hoc as GH  # noqa: E402
DT = GH.DT
_P2 = {"on": False}; _ID = {}; _V = {}


def ssm_dac():
    import importlib.util
    sp = importlib.util.spec_from_file_location("pp2", os.path.join(GOC, "experts/P4/n1211/gem/goc/step0_pp2_a1r_500ms_ssm.py")); G = importlib.util.module_from_spec(sp); sp.loader.exec_module(G)
    V = pickle.load(open(os.path.join(GOC, "experts/P4/cache/n1212_gem2a/dac.pkl"), "rb"))
    return G, V


_de_cu0 = GH.de_cu


def de_cu2(P, F, x, row0, br, t, th):
    """de cu goc + 4 dac trung SSM / copy-move. env = MFCC 1-12 CMVN tung tep; prosody = [log F0, MFCC 1-4] CMVN tung tep (dien giai: khong co formant)."""
    out = _de_cu0(P, F, x, row0, br, t, th)
    if not _P2["on"]:
        return out
    i = _ID[id(P)]; G, V = _V["G"], _V["V"]
    if i not in _V["c"]:
        d = V[i]; m = np.asarray(d["mfcc"], np.float32); f0 = np.asarray(d["f0"], np.float32)[:, None]
        z = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-6)  # noqa: E731
        _V["c"] = {i: (z(m[:, 1:]), z(np.concatenate([f0, m[:, 1:5]], 1)), np.asarray(d["v"], bool))}
    E, Pr, v = _V["c"][i]
    return [((a, b), f + G.compute_ssm_and_copymove_features(E, Pr, v, a, b).tolist()) for (a, b), f in out]


GH.de_cu = de_cu2


def ctx_of(bound):
    from v6.boundary import fuse9 as F9, fusion as Fu
    ctx = F9.Ctx9(bound, bound, "h2", Fu.NAT_SETS)
    for i in ctx.ids:
        _ID[id(ctx.PB[i])] = i
    return ctx


def hang(bound, f03=0.005, y_kieu="iou", ctx=None):
    """= vong hoc cua giai_ma_hoc.hoc, chi bien the khong_ft. -> X, y, fold, lg, nhom (dong), oracle info."""
    from v6.boundary import detect as D
    from experts.P4.do_dinh_vi import _edits03
    ctx = ctx or ctx_of(bound); t = GH._thr(ctx, f03); base = GH.BASE_V3
    ids = [i for i in ctx.ids if any(ty == "ghep" for _, ty in _edits03({"_m": ctx.items[i]["meta"]}))]
    rows = []; grp = []
    for i in ids:
        P = ctx.PB[i]; dur, tg = len(P) * D.DT, ctx.t(t[0], i)
        E = [(e["start"], e["end"]) for e, ty in _edits03({"_m": ctx.items[i]["meta"]}) if ty == "ghep"]
        for r in D.decode_file(P, (tg, ctx.t(t[1], i)), dur):
            if r.get("via") != "ranh_gioi_ghep":
                continue
            x, br, tt = GH.nhanh(r, P, dur, tg, base)
            ov = [GH._iou((x["start"], x["end"]), e) for e in E]; j = int(np.argmax(ov))
            if ov[j] <= 0:
                continue
            lg = ctx.items[i]["set"] == "v6natvi"; g0 = len(rows); ok5 = []
            for (a, b), f in GH.de_cu(P, None, x, r, br, tt, tg):
                io = GH._iou((a, b), E[j]); k5 = max(abs(a - E[j][0]), abs(b - E[j][1])) <= 0.5 + 1e-9; ok5.append(k5)
                rows.append((f, io if y_kieu == "iou" else 0.35 * io + 0.65 * float(k5), ctx.fold[i], lg))
            grp.append((i, br, g0, len(rows), lg, ok5, ctx.items[i]["meta"].get("source") == "vss"))
    X = np.nan_to_num(np.array([r[0] for r in rows], np.float32), nan=-1)
    y, fo, lg = (np.array([r[k] for r in rows]) for k in (1, 2, 3))
    return X, y, fo, lg, grp, ctx


def hoc(a):
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    _P2["on"] = a.pp2
    if a.pp2:
        _V["G"], _V["V"] = ssm_dac(); _V["c"] = {}
    X, y, fo, lg, grp, _ = hang(a.bound, y_kieu="tron" if a.pp2 else "iou")
    fit = lambda m: HGB(**GH.HGB_KW).fit(X[m], y[m])  # noqa: E731
    md = {"oof": {k: fit(fo != k) for k in range(5)}, "full": fit(np.ones(len(y), bool))}
    out = {"bound": a.bound, "f03": 0.005, "base": GH.BASE_V3, "hgb": GH.HGB_KW, "gate": GH.GATE, "n_dong": len(grp), "models": {"khong_ft": md},
           "n_de_cu": {"khong_ft": len(y)}, "pp2": a.pp2}
    p = a.ra or os.path.join(KHO, "experts", "P4", "cache", f"giai_ma_hoc_{a.bound.replace('gt_p4_', '')}.pkl")
    os.makedirs(os.path.dirname(p), exist_ok=True); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"khong_ft{' PP2' if a.pp2 else ''}: {len(y)} de cu tu {len(grp)} dong -> {p}", flush=True)


def kiem(a):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem")); import on_dinh as OD
    Z = pickle.load(open(OD.za1(a.bound), "rb"))["models"]["khong_ft"]
    X, y, fo, lg, grp, _ = hang(a.bound)
    p = os.path.join(CD, f"kiem_{a.bound}.pkl"); a.ra = p; hoc(a); N = pickle.load(open(p, "rb"))["models"]["khong_ft"]
    d = max(float(np.abs(Z["oof"][k].predict(X) - N["oof"][k].predict(X)).max()) for k in range(5))
    print(f"KIEM {a.bound}: {len(y)} de cu, max |du doan A1R hien hanh - hoc nhanh| = {d:.3e}", flush=True); assert d < 1e-9


def tran(a):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem")); import on_dinh as OD
    Z = pickle.load(open(OD.za1(a.bound), "rb"))["models"]["khong_ft"]["oof"]
    X, y, fo, lg, grp, ctx = hang(a.bound)
    from collections import Counter
    c = Counter()
    for i, br, g0, g1, L, ok5, vss in grp:
        if br not in GH.GATE or (L and vss):
            continue
        k = "vi" if L else "en"; c[k + "_n"] += 1; c[k + "_v3"] += ok5[0]; c[k + "_cs"] += any(ok5)
        s = Z[ctx.fold[i]].predict(X[g0:g1]); c[k + "_a1r"] += ok5[int(np.argmax(s))]
        c[k + "_cs_ko_a1r"] += any(ok5) and not ok5[int(np.argmax(s))]
    print("TRAN", a.bound, dict(c), flush=True)
    os.makedirs(CD, exist_ok=True); pickle.dump(dict(c), open(os.path.join(CD, f"tran_{a.bound}.pkl"), "wb"))


def rec(a):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem")); import on_dinh as OD
    if a.pp2:
        _P2["on"] = True; _V["G"], _V["V"] = ssm_dac(); _V["c"] = {}
        from v6.boundary import fuse9 as F9
        o_init = F9.Ctx9.__init__

        def init(self, *k, **kw):
            o_init(self, *k, **kw)
            for i in self.ids:
                _ID[id(self.PB[i])] = i
        F9.Ctx9.__init__ = init
    o = OD.ghi_rec(a.bound, a.za); d = {lg: [o[0.005][i] for i in ids] for lg, ids in o["sets"].items()}
    os.makedirs(CD, exist_ok=True); p = os.path.join(CD, f"rec_{a.ra}.pkl"); pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(a.ra, {lg: len(v) for lg, v in d.items()}, flush=True)


def pb(a):
    from v6.boundary import fuse9 as F9, fusion as F
    ctx = F9.Ctx9(a.bound, a.bound, "h2", F.NAT_SETS, drop_real_src=("vss",))
    t = [ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, 0.005) for c in (0, 1)]
    out = {i: np.stack([ctx.PB[i][:, c] - ctx.t(t[c], i) for c in (0, 1)], 1).astype(np.float16) for i in ctx.ids if ctx.lang[i] == "vi"}
    os.makedirs(CD, exist_ok=True); pickle.dump(out, open(os.path.join(CD, f"pb_{a.ra}.pkl"), "wb")); print(a.ra, len(out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["hoc", "kiem", "tran", "rec", "pb"]); ap.add_argument("--bound", required=True)
    ap.add_argument("--pp2", action="store_true"); ap.add_argument("--ra"); ap.add_argument("--za"); a = ap.parse_args()
    {"hoc": hoc, "kiem": kiem, "tran": tran, "rec": rec, "pb": pb}[a.cmd](a)
