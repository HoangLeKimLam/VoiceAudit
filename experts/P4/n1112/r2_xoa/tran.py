# -*- coding: utf-8 -*-
"""r2_xoa B2: tran kenh xoa voi MOI thanh vien da co (0 GPU), tren thuoc Danh (duong bao_3_dong (b) vi / (b1) en, @ 0,5 %).
Cot ghep = q02_zwx_<nen> (ban nop), cot xoa = cong thuc x0.gop (thay dinh cot 1 cua m01_nen_vi_<nen>) voi z / lam tuy chon.
  python tran.py <nen> <ten_bien_the>...   (ten: x0 = ban nop; xem BIEN)
Lam chon SAU khi xem so = tran lac quan (in-sample), KHONG phai de xuat."""
import importlib.util, os, pickle, sys
import numpy as np

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE); os.chdir(BASE)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.q03_xoa_tvien import x0 as X0, x1 as X1  # noqa: E402  (chi goi)
M10 = "/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/m10_tran/m10.py"
sp = importlib.util.spec_from_file_location("m10", M10); m10 = importlib.util.module_from_spec(sp); sp.loader.exec_module(m10)

TAB = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb"))
PR = np.load(os.path.join(X0.CD, "pred.npz"))
X1X = X1.nap_pred("")                                                   # dau xoa X1
_g = np.full(len(TAB["id"]), np.nan)
for f in range(5):
    x = np.load(os.path.join(X1.CD, f"pred_f{f}.npy")); _g[x[:, 0].astype(int)] = x[:, 2]
X1G = _g                                                                # dau ghep X1 (cung lan hoc)
KEY = {(i, int(t)): k for k, (i, t) in enumerate(zip(TAB["id"], TAB["t"]))}


def zs(m, lv, ref):
    return X0.z_theo_fold(m, lv, ref, TAB["fold"])


# bien the: (z vi, z en) tu cac thanh vien; moi z chuan hoa theo fold nhu X0 roi lay TB
BIEN = {
    "x0": (("a2z",), ("a1", "a2z")),
    "x0_vi_a1a2z": (("a1", "a2z"), ("a1", "a2z")),
    "x0x1": (("a2z", "x1x"), ("a1", "a2z", "x1x")),
    "x0x1g": (("a2z", "x1x", "x1g"), ("a1", "a2z", "x1x", "x1g")),
    "x1any": (("x1x", "x1g"), ("a1", "x1x", "x1g")),
    "tat_ca": (("a1", "a2z", "x1x", "x1g"), ("a1", "a2z", "x1x", "x1g")),
}
SRC = {"a1": PR["a1"], "a2z": PR["a2z"], "x1x": X1X, "x1g": X1G}


def cot1(nen, ten, lam):
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"m01_nen_vi_{nen}.pkl"), "rb"))
    pv = np.array([float(v[i][t, 1]) if t < len(v[i]) else np.nan for i, t in zip(TAB["id"], TAB["t"])])
    lv = X0.lg(pv); that = TAB["real"] & (pv >= X0.SAN); Z = np.full(len(pv), np.nan)
    for vi in (True, False):
        L = TAB["vi"] == vi; ref = that & L & ~(TAB["vss"] & vi)
        Z[L] = np.nanmean([zs(SRC[k], lv, ref) for k in BIEN[ten][0 if vi else 1]], 0)[L] if True else 0
    out = {}
    for i, s in v.items():
        c0 = np.asarray(s, np.float32)[:, 1].copy(); nc = c0.copy()
        if i in TAB["wav"]:
            D = X0.dinh(c0); Ds = set(D.tolist())
            for t in D:
                k = KEY.get((i, int(t)))
                if k is None or np.isnan(Z[k]):
                    continue
                p = 1 / (1 + np.exp(-(lv[k] + lam * Z[k]))); nc[t] = p
                for d in (-1, 1):
                    if 0 <= t + d < len(nc) and (t + d) not in Ds:
                        nc[t + d] = min(c0[t + d] * p / c0[t], p)
        out[i] = nc
    return out


def main():
    nen = sys.argv[1]; D = m10.dg.Danh(); c = D.ctx
    g = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_zwx_{nen}.pkl"), "rb"))
    x0 = pickle.load(open(os.path.join(C.OOF_DIR, f"q03x0_{nen}.pkl"), "rb"))
    def chay(tag, c1):
        cand = {}
        for i in c.ids:
            if i in g:
                P = np.asarray(g[i], np.float32)[:, :2].copy()
                if i in c1:
                    n = min(len(P), len(c1[i])); P[:n, 1] = np.asarray(c1[i][:n], np.float32)
                cand[i] = P
        D.dat(cand); r = m10.do2(D, 0.005); v, e = r["vi"], r["en"]
        print(f"| {nen} | {tag} | {v['7b']:.3f} ({v['7bR']:.2f}/{v['7bP']:.2f}) | {e['7b']:.3f} ({e['7bR']:.2f}/{e['7bP']:.2f}) | {v['r10x']:.3f} / {e['r10x']:.3f} | "
              f"{v['7a']:.3f} / {e['7a']:.3f} | {v['fa']} ({v['fag']}g {v['fax']}x) / {e['fa']} |", flush=True)
    chay("NỀN q03x0 (pkl nộp)", {i: np.asarray(s, np.float32)[:, 1] for i, s in x0.items()})
    for arg in sys.argv[2:]:
        ten, lam = arg.split("@"); chay(f"{ten} λ {lam}", cot1(nen, ten, float(lam)))


if __name__ == "__main__":
    main()
