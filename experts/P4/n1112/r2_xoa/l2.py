# -*- coding: utf-8 -*-
"""r2_xoa L2 (cong: lanes/P4/nghien_cuu_1112/r2_xoa.md §6): cot xoa tep vi = s + lam_f * TB z(A2Z, X1 dau xoa, X1 dau ghep); en = X0 (q03x0).
lam_f chon LONG theo fold: argmax 7b vi (Danh @ 0,5 %) tren 4 fold != f (tep that dat nguong + tep cham deu thuoc 4 fold do), luoi co dinh.
  chon <nen>  -> experts/P4/oof/n1112_r2_xoa_l2_<nen>.pkl (cot 0 = q03x0, cot 1 moi) + n1112/r2_xoa/l2_<nen>.json (lam theo fold)
  bao         -> experts/P4/dem/N1112_R2_XOA_L2.md (ghep_thu 3 seed, nhu bag.bao)
  rtf         -> RTF them cua X1 (phuong phap q12)"""
import json, os, pickle, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
LUOI = (0.5, 0.75, 1.0, 1.25, 1.5)
VI = ("a2z", "x1x", "x1g")


def cot1_vi(T, nen):
    """{lam: {id: cot1}} chi cho tep vi co trong bang ung vien (cong thuc x0.gop)."""
    v = pickle.load(open(os.path.join(T.C.OOF_DIR, f"m01_nen_vi_{nen}.pkl"), "rb"))
    pv = np.array([float(v[i][t, 1]) if t < len(v[i]) else np.nan for i, t in zip(T.TAB["id"], T.TAB["t"])])
    lv = T.X0.lg(pv); L = T.TAB["vi"]; ref = T.TAB["real"] & (pv >= T.X0.SAN) & L & ~T.TAB["vss"]
    Z = np.nanmean([T.zs(T.SRC[k], lv, ref) for k in VI], 0)
    ids = set(T.TAB["id"][L].tolist()); out = {}
    for lam in LUOI:
        o = {}
        for i in ids:
            c0 = np.asarray(v[i], np.float32)[:, 1].copy(); nc = c0.copy(); D = T.X0.dinh(c0); Ds = set(D.tolist())
            for t in D:
                k = T.KEY.get((i, int(t)))
                if k is None or np.isnan(Z[k]):
                    continue
                p = 1 / (1 + np.exp(-(lv[k] + lam * Z[k]))); nc[t] = p
                for d in (-1, 1):
                    if 0 <= t + d < len(nc) and (t + d) not in Ds:
                        nc[t + d] = min(c0[t + d] * p / c0[t], p)
            o[i] = nc
        out[lam] = o
    return out


def chon(nen):
    sys.argv = sys.argv[:1]
    import tran as T
    D = T.m10.dg.Danh(); c = D.ctx
    g = pickle.load(open(os.path.join(T.C.OOF_DIR, f"q02_zwx_{nen}.pkl"), "rb")); x0 = pickle.load(open(os.path.join(T.C.OOF_DIR, f"q03x0_{nen}.pkl"), "rb"))
    C1 = cot1_vi(T, nen)

    def cand(pick):
        out = {}
        for i in c.ids:
            if i in g:
                P = np.asarray(g[i], np.float32)[:, :2].copy(); s = pick(i)
                if s is not None:
                    n = min(len(P), len(s)); P[:n, 1] = np.asarray(s[:n], np.float32)
                out[i] = P
        return out
    x0c = lambda i: np.asarray(x0[i], np.float32)[:, 1] if i in x0 else None  # noqa: E731
    lamf, log = {}, []
    for f in range(5):
        ra = [i for i in D.real0 if c.fold[i] != f]; ex = frozenset(i for i in c.ids if c.fold[i] == f)
        sc = {}
        for lam in LUOI:
            D.dat(cand(lambda i, lam=lam: C1[lam].get(i, x0c(i)) if i in C1[lam] else x0c(i)), real=ra)
            sc[lam] = T.m10.do2(D, 0.005, ex)["vi"]["7b"]
        lamf[f] = max(LUOI, key=lambda l: (round(sc[l], 6), -l))
        log.append({"fold": f, "7b_vi_4fold": sc, "lam": lamf[f]}); print(f"{nen} fold {f}: " + " ".join(f"{l}:{sc[l]:.3f}" for l in LUOI) + f" -> lam {lamf[f]}", flush=True)
    json.dump(log, open(os.path.join(H, f"l2_{nen}.json"), "w"), indent=1)
    fin = {}
    for i, s in x0.items():
        P = np.asarray(s, np.float32).copy()
        if i in c.items and i in C1[LUOI[0]]:
            P[:, 1] = C1[lamf[c.fold[i]]][i][:len(P)]
        fin[i] = P
    print("->", T.C.save_oof(f"n1112_r2_xoa_l2_{nen}", fin), flush=True)
    D.dat(cand(lambda i: np.asarray(fin[i], np.float32)[:, 1] if i in fin else None), real=list(D.real0))
    r = T.m10.do2(D, 0.005); print(f"{nen} Danh (xem truoc, SAU khi khoa lam): 7b vi {r['vi']['7b']:.3f} en {r['en']['7b']:.3f} R10x vi {r['vi']['r10x']:.3f} vu oan vi {r['vi']['fa']}", flush=True)


def bao(md):
    import argparse
    sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm")
    from experts.P4.n1111.q02_req10_en import wx
    wx.ARMS = (("STACK", "gt_p4_q02_zwxx0_{s}_ns005", "A2X"), ("L2 A2Z+X1 vi", "gt_p4_r2xoa_l2_{s}_ns005", "A2X"))
    _bd = wx.ba_dong
    wx.ba_dong = lambda b, g, f, langs=("vi", "en"): _bd(b, g, f, ("vi", "en"))
    wx.bao(argparse.Namespace(out=md, limit=0, smoke=False, seeds=list(wx.SEEDS), ba=True, dai=False))
    t = open(md, encoding="utf-8").read().replace("# N1111 Q02 — W + X chính thức trên STACK", "# r2_xoa L2 — A2Z + X1 (chỉ vi, λ lồng theo fold) trên bản nộp ZW+X0+W+X; STACK = NỀN", 1)
    open(md, "w", encoding="utf-8").write(t)


def rtf():
    """X1 = them 1 luot Zipformer tren dinh X0 (cot 1 >= 0,02) cua tep vi; chi phi theo lo micro q12 (4 luong that, cot 0 = wall)."""
    import importlib.util
    q = "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1111/q12_rtf_bag/bao.py"
    sp = importlib.util.spec_from_file_location("q12bao", q); B = importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
    micro = B.nap("tv", 4)["micro"]; Q = B.quan_the(micro, None, 0)
    for nm, fil in (("vi goc không VSS (mọi tệp)", lambda x: x["lang"] == "vi"), ("vi thật không VSS", lambda x: x["lang"] == "vi" and x["that"])):
        xs = [B.chiphi(micro, "zf", x["nx"], 0) / x["d"] for x in Q.values() if fil(x)]; nen = [x["tg"][1] for x in Q.values() if fil(x)]
        print(f"| {nm} | N {len(xs)} | X1 thêm TB {np.mean(xs):.4f} (p90 {np.percentile(xs, 90):.4f}) | thành viên nền K=1 TB {np.mean(nen):.4f} | S-b K=1 0,0479 → {0.0479 + np.mean(xs):.4f} |", flush=True)


if __name__ == "__main__":
    {"chon": lambda: chon(sys.argv[2]), "bao": lambda: bao(sys.argv[2]), "rtf": rtf}[sys.argv[1]]()
