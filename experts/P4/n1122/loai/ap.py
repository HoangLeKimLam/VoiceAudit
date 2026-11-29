# -*- coding: utf-8 -*-
"""LOAI buoc 2 (lanes/P4/moi_1116/BAO_LOAI.md, khai truoc 22/11 09:29): cot xoa ung vien h6w6b2m3_<s> x min(1, 2r) trong +-7 khung quanh moi dinh,
r = sigmoid(logit LOAI) tai khung dinh (diem day _loai, mo hinh fold cua tep). Cot 0 khong dung.
  cot   -> oof/w6b2m3l_<s>.pkl (3 nen)
  cong  -> cong natvi (thuoc cuoi, cache n1113_thuoc_cuoi) -> them vao --md, cache/n1122_loai/{QUA_NAT|TRUOT_NAT}
  selftest"""
import argparse, json, os, pickle, sys
import numpy as np
from scipy.signal import find_peaks
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
O = os.path.join(KHO, "experts", "P4", "oof"); FT8 = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong", "ft8")
CD = os.path.join(KHO, "experts", "P4", "cache", "n1122_loai"); S3 = ("vft4v", "vft4vs1", "vft4vs2")


def ap_dung(c1: np.ndarray, L: np.ndarray, w: int = 7) -> np.ndarray:
    """c1 (T,) cot xoa, L (T',) logit LOAI theo khung -> cot moi."""
    c = c1.astype(np.float32).copy(); g = np.ones(len(c), np.float32)
    pk, _ = find_peaks(np.r_[0, c, 0], height=0.02, distance=15); pk = pk - 1
    for k in pk:
        r = 1.0 / (1.0 + np.exp(-float(L[min(k, len(L) - 1)]))); h = min(1.0, 2 * r)
        g[max(0, k - w):k + w + 1] = np.minimum(g[max(0, k - w):k + w + 1], h)
    return c * g


def cot(a) -> None:
    Ld = pickle.load(open(os.path.join(FT8, "day_ft_loai_tatca.pkl"), "rb"))
    for s in S3:
        U = pickle.load(open(os.path.join(O, f"h6w6b2m3_{s}.pkl"), "rb")); out = {}; ha = 0
        for i, P in U.items():
            P = np.asarray(P, np.float32).copy()
            if i in Ld:
                n = P[:, 1].copy(); P[:, 1] = ap_dung(n, np.asarray(Ld[i], np.float32)); ha += int((P[:, 1] < n - 1e-6).any())
            out[i] = P.astype(np.float16)
        p = os.path.join(O, f"w6b2m3l_{s}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"{s}: {len(out)} tep, {ha} tep co dinh bi ha, thieu LOAI {sum(i not in Ld for i in U)}", flush=True)


def cong(a) -> None:
    TC = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
    R = {(n, s): json.load(open(os.path.join(TC, f"cuoi_gt_p4_{n}_{s}_ns005.json"))) for n in ("w6b2m3", "w6b2m3l") for s in S3}
    m = lambda n, lg, k: float(np.mean([R[(n, s)][lg][k] for s in S3]))  # noqa: E731
    d = lambda lg, k: m("w6b2m3l", lg, k) - m("w6b2m3", lg, k)  # noqa: E731
    ns = lambda lg: [R[("w6b2m3l", s)][lg]["7b"] - R[("w6b2m3", s)][lg]["7b"] for s in S3]  # noqa: E731
    vu = lambda n, lg: sum(R[(n, s)][lg]["vg"] + R[(n, s)][lg]["v03"] for s in S3)  # noqa: E731
    lgd = [lg for lg in ("vi", "en") if d(lg, "7b") >= 0.02]
    ok = [("1. 7b vi ≥ +0,02 hoặc 7b en ≥ +0,02; ngôn ngữ kia ≥ −0,01", bool(lgd) and all(d(lg, "7b") >= -0.01 for lg in ("vi", "en")), f"vi {d('vi', '7b'):+.4f}, en {d('en', '7b'):+.4f}"),
          ("2. 7a, 10g, 11g (vi, en) ≥ −0,005", min(d(lg, k) for lg in ("vi", "en") for k in ("7a", "10g", "11g")) >= -0.005,
           ", ".join(f"{k} {lg} {d(lg, k):+.4f}" for lg in ("vi", "en") for k in ("7a", "10g", "11g"))),
          ("3. vu oan (vg + v03, tổng 3 nền) ≤ +1 mỗi ngôn ngữ", all(vu("w6b2m3l", lg) - vu("w6b2m3", lg) <= 1 for lg in ("vi", "en")),
           ", ".join(f"{lg} {vu('w6b2m3', lg)} → {vu('w6b2m3l', lg)}" for lg in ("vi", "en"))),
          ("4. lãi 7b cùng dấu ở cả 3 nền (ngôn ngữ đạt mục 1)", bool(lgd) and all(all(x > 0 for x in ns(lg)) for lg in lgd), "; ".join(f"{lg} " + " / ".join(f"{x:+.3f}" for x in ns(lg)) for lg in ("vi", "en")))]
    qua = all(o for _, o, _ in ok)
    L = ["", "**Cổng natvi LOAI bước 2 (đặt trước, BAO_LOAI.md): W6B2M3L − W6B2M3**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + \
        [f"- (báo thêm) 10x vi {d('vi', '10x'):+.4f}, en {d('en', '10x'):+.4f}", "", f"⇒ **LOAI natvi: {'QUA' if qua else 'TRƯỢT'}** (ngôn ngữ đạt mục 1: {lgd})", ""]
    open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    for f in ("QUA_NAT", "TRUOT_NAT"):
        if os.path.exists(os.path.join(CD, f)):
            os.remove(os.path.join(CD, f))
    open(os.path.join(CD, "QUA_NAT" if qua else "TRUOT_NAT"), "w").write(",".join(lgd))


def selftest() -> None:
    c = np.zeros(100, np.float32); c[50] = 0.9; c[49] = c[51] = 0.6
    assert np.allclose(ap_dung(c, np.full(100, 5.0)), c), "r ~ 1 -> giu nguyen"
    x = ap_dung(c, np.full(100, -5.0)); assert x[50] < 0.02 and x[49] < 0.02 and x[20] == 0
    assert np.isclose(ap_dung(c, np.zeros(100))[50], 0.9), "r = 0,5 -> he so 1"
    print("loai ap selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cot", "cong", "selftest"]); ap.add_argument("--md"); a = ap.parse_args()
    {"cot": cot, "cong": cong, "selftest": lambda a: selftest()}[a.cmd](a)
