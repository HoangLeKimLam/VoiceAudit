# -*- coding: utf-8 -*-
"""SC W45: kiem MA cot 0 vi W4 cua goi khi CO DINH thanh vien (tach khoi nhieu thanh vien san pham vs OOF). CHAY TRONG CAY.
  nat : moi tep vi natvi goc: nen vft4vh cot 0, thanh vien OOF cua bang ung vien (wh fp32, zf, w2b; khop +-2 khung, ok nhu thanh_vien.gop)
        -> ham goi: cu = f16(gop(v0, dinh, 0,5 z(wh) + 0,5 z(zf), g)), cot0_moi(v0, cu, w2b, hs_bg, g) (hang so weights/hs_tr3.json, hs_bg.json)
        g 0 vs oof/wgfbg0_vft4v; g 0,1 vs oof/fbg_vft4v (moc)
  tt --n N : bo thuc te: goi tr3(P[:, 2], g) voi Mg CUA HARNESS (du.nap(k)) vs w4tt (g 0) / P[:, 0] tr3_h (g 0,1)"""
import importlib.util, json, os, pickle, sys
import numpy as np
G = "/data/work/longvnm/local/VoiceAudit_longvnm"; CAY = os.getcwd(); sys.path.insert(0, CAY)
sp = importlib.util.spec_from_file_location("goi_score", os.path.join(G, "experts/P4/p4_ghep_xoa_v1/score.py")); SC = importlib.util.module_from_spec(sp); sp.loader.exec_module(SC)
oof = lambda n: pickle.load(open(os.path.join(CAY, "experts/P4/oof", f"{n}.pkl"), "rb"))  # noqa: E731


def nat():
    from experts.P4 import common as C
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    sys.path.insert(0, os.path.join(CAY, "experts/P4/n1116/ket_hop")); import kh as K
    it = C.items_nat(); tab = pickle.load(open(os.path.join(TV.A1.CD, "ung.pkl"), "rb")); n = len(tab["id"])
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    wh, zf = TV.nap_mem("wh"), TV.nap_mem("zf"); w2b = np.load(os.path.join(K.FBCD, "oof_ft_bg.npy"))[:n]
    v = oof("vft4vh"); pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    ok = (pv > 2e-4) & ~np.isnan(wh) & ~np.isnan(zf) & ~np.isnan(w2b)
    j_ = lambda p: json.load(open(os.path.join(G, "experts/P4/p4_ghep_xoa_v1/weights", p), encoding="utf-8"))  # noqa: E731
    htr, hbg = j_("hs_tr3.json"), j_("hs_bg.json")["vi"]
    for g, ref_ten in ((0.0, "wgfbg0_vft4v"), (0.1, "fbg_vft4v")):
        ref = oof(ref_ten); d, nt, nd = [], 0, 0
        for i in ref:
            x = it.get(i)
            if not (x and x["meta"].get("lang") == "vi" and x["set"] in C.NAT and x["cfg"] == "goc"):
                continue
            f = x["fold"]; c = htr[str(f)]; c0 = np.asarray(v[i], np.float32)[:, 0]; D = SC.P.dinh(c0); A = np.full(len(D), np.nan); w = {}
            for jj, t in enumerate(D):
                k = next((key[(i, int(t) + e)] for e in (0, 1, -1, 2, -2) if (i, int(t) + e) in key), None)
                if k is not None and ok[k]:
                    A[jj] = 0.5 * SC.S.zs(wh[k], [c["sv"], *c["wh"]]) + 0.5 * SC.S.zs(zf[k], [c["sv"], *c["zf"]]); w[int(t)] = float(w2b[k])
            cu = SC.S.f16(SC.S.gop(c0, D, A, g)); out = SC.S.f16(SC.cot0_moi(c0, cu, w, hbg[str(f)], g))
            r = np.asarray(ref[i], np.float32)[:, 0]; m = min(len(r), len(out)); e = float(np.abs(out[:m] - r[:m]).max()) if m else 0.0
            d.append(e); nt += 1; nd += e > 1e-3
        d = np.array(d); print(f"nat g {g} vs {ref_ten}: {nt} tep vi, max|Δ| {d.max():.2e}, tep > 1e-3: {nd}, p99 {np.quantile(d, 0.99):.2e}", flush=True)


def tt(nn):
    sys.path.insert(0, os.path.join(G, "experts/P4/n1205/tt_du")); import du
    for k_, v_ in du.ENV.items():
        os.environ.setdefault(k_, v_)
    import glob
    import torch
    import tt as TT
    torch.set_num_threads(1); rng = np.random.default_rng(0); R = []
    for f in range(5):
        W = {}
        for p in sorted(glob.glob(os.path.join(du.OUT, "w4tt", f"*_f{f}_s0of1.pkl"))):
            b = os.path.basename(p)[: -len(f"_f{f}_s0of1.pkl")]; W.update({(b, i): v for i, v in pickle.load(open(p, "rb")).items()})
        keys = sorted(W); L = [keys[j] for j in rng.choice(len(keys), min(nn, len(keys)), replace=False)]
        (_, _), (_, Mgd) = du.nap(f)
        for b, i in L:
            P = np.asarray(du.doc_P(b, "h")[i]["P"], np.float32); x = TT.S.doc_wav(TT.tep_bo(b)[i][0]); w = np.asarray(W[(b, i)], np.float32)
            c0 = SC.tr3(P[:, 2].copy(), x, "vi", Mgd, SC.G_VI); c1 = SC.tr3(P[:, 2].copy(), x, "vi", Mgd, SC.G_CONG); m = min(len(c0), len(w))
            d0, d1 = float(np.abs(c0[:m] - w[:m]).max()), float(np.abs(c1[:m] - P[:m, 0]).max()); R.append((d0, d1))
            print(f"tt fold {f} {b} {i}: {len(P) * SC.DT:.0f} s, khung W4 doi {int((w[:m] != P[:m, 0]).sum())}; goi(Mg harness) g 0 vs w4tt {d0:.2e}; g 0,1 vs tr3_h {d1:.2e}", flush=True)
    R = np.array(R); print(f"TT {len(R)} tep: g 0 vs w4tt max {R[:, 0].max():.2e}; g 0,1 vs tr3_h max {R[:, 1].max():.2e}", flush=True)


if __name__ == "__main__":
    nat() if sys.argv[1] == "nat" else tt(int(sys.argv[2]))
