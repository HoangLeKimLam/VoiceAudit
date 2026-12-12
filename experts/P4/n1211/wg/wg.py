# -*- coding: utf-8 -*-
"""11/12 luong WG (CONTEXT #589 b, cong DAT SAU KHI THAY SO natvi — hau nghiem): cham W3V va W45 tren thuoc cuoi, tham so giu nhu luong W.
  W3V = W3 (NMS dieu kien LOAI, theta long fold da chot) chi ap vi; en = nen.
  W45 = records W4 G0 (bound gt_p4_w6b2m3mulcqgw4_<s>_ns005, A1R hoc lai, LEN) + MK1 vi ((W, m) long fold da chot); en = W4.
Vao: records nen n1210_chac, records W4 cache/n1211_w. Ra: n1211/wg/out/wg.md."""
import os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, os.path.join(KHO, "experts/P4/n1211/w"))
import w as Wm  # noqa: E402
from experts.P4 import common as C  # noqa: E402
S3, CH = Wm.S3, Wm.CH
TH3 = {0: 0.2, 1: 0.1, 2: 0.2, 3: 0.2, 4: 0.2}                                    # w3_cham.md (vi)
MK = {0: (2.0, 4.0), 1: (3.0, 2.0), 2: (2.0, 2.0), 3: (2.0, 4.0), 4: (2.0, 4.0)}   # w5b.md
W4 = os.path.join(KHO, "experts/P4/cache/n1211_w/rec_{lg}_w4_{R}_{s}.pkl")


def chi3(X, k):
    return [CH.chi(X[j].sum(0))[k] for j in range(3)]


def main():
    it = C.items_nat(); B = {lg: [Wm.rec(lg, s) for s in S3] for lg in ("vi", "en")}
    ids = {lg: [r["id"] for r in B[lg][0]] for lg in B}; fo = {lg: np.array([it[i]["fold"] for i in ids[lg]]) for lg in B}
    real = {lg: np.array([r["expected"] == "01" for r in B[lg][0]]) for lg in B}
    X0 = {lg: np.stack([CH.vec(x) for x in B[lg]]) for lg in B}
    L = ["# WG — chấm W3V và W45 (CONTEXT #589 b). CỔNG ĐẶT SAU KHI ĐÃ THẤY SỐ natvi (#583) — HẬU NGHIỆM", "",
         "## Nền tái lập (records `cache/n1210_chac/rec_{vi_f5_R1|en_f5_R0}_<s>.pkl`)", "", "| ngôn ngữ | chỉ tiêu | vft4v / vft4vs1 / vft4vs2 | TB |", "|---|---|---|---|"]
    for lg in B:
        for k in ("7a", "7b", "10P4", "11P4"):
            p = chi3(X0[lg], k); L.append(f"| {lg} | {k} | {' / '.join('%.4f' % v for v in p)} | {np.mean(p):.4f} |")
        t = [X0[lg][j][:, 0].sum() for j in range(3)]; L.append(f"| {lg} | tệp thật bị báo | {' / '.join('%d' % v for v in t)} | {np.mean(t):.1f} |")
    # W3V
    LO = pickle.load(open(os.path.join(Wm.FT8, "day_ft_loai_tatca.pkl"), "rb"))
    v3 = np.stack([CH.vec([Wm.bo(r, {k for k, p, _ in Wm.ung_vien(r, LO) if p < TH3[it[r["id"]]["fold"]]}) for r in B["vi"][j]]) for j in range(3)])
    # W45
    G6 = Wm.nap("_g6"); n4 = {}
    for lg, R in (("vi", "R1"), ("en", "R0")):
        d = [{r["id"]: r for r in pickle.load(open(W4.format(lg=lg, R=R, s=s), "rb"))} for s in S3]; n4[lg] = [[x[i] for i in ids[lg]] for x in d]
    w4v = np.stack([CH.vec(x) for x in n4["vi"]]); w4e = np.stack([CH.vec(x) for x in n4["en"]])
    w45 = np.stack([CH.vec([Wm.mk1(r, np.asarray(G6[r["id"]], np.float64), *MK[it[r["id"]]["fold"]]) for r in n4["vi"][j]]) for j in range(3)])
    base = lambda: {"vi0": X0["vi"], "en0": X0["en"], "vi_real": real["vi"], "en_real": real["en"]}  # noqa: E731
    out = {}
    for nm, vi, en, g2, tg in (("W4 (kiểm tái lập w4b.md, không phải ứng viên)", w4v, w4e, "10P4", None),
                               ("W3V", v3, X0["en"], "7b", "7b"), ("W45", w45, w4e, "10P4", "10P4")):
        L += ["", f"## {nm}", ""] + Wm.bang_g({**base(), "vi": vi, "en": en}, g2=g2)
        if tg:
            p0, p1 = chi3(X0["vi"], tg), chi3(vi, tg); ok = all(b >= a for a, b in zip(p0, p1))
            L += [f"Vế (ii) {tg} vi ≥ nền ở CẢ 3 nền: " + " · ".join(f"{s} {b:.4f} vs {a:.4f} {'✓' if b >= a else '✗'}" for s, a, b in zip(S3, p0, p1)) + f" ⇒ **{'QUA' if ok else 'TRƯỢT'}**", ""]
            out[nm] = ok
    s = "\n".join(L); print(s); open(os.path.join(KHO, "experts/P4/n1211/wg/out/wg.md"), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    main()
