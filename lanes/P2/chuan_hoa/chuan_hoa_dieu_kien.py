# -*- coding: utf-8 -*-
"""P2 — PHEP THU «chuan hoa diem theo dieu kien ghi»: diem cua tung kenh tren tep THAT phu thuoc loai ghi am (nen yen, kenh, thiet bi) —
tep that ngoai doi co diem cao hon han tep that tu nhien nen nguong dat tren tep tu nhien khong giu duoc ngan sach vu oan.
Y: du doan «muc diem binh thuong cua tep that co vector gop nhu the nay» f(v) roi dat nguong tren PHAN DU logit(diem) - f(v).
f hoc CHI tren tep that (hoi quy ridge tren PCA cua vector gop XLS-R 6144 chieu). Khong lane nao phai hoc lai mo hinh.

Bien the (chuan hoa hoc tren / nguong dat tren):
  V0 khong / tu nhien (he thong hien tai)      V1 khong / tu nhien + cao (chi doi nguong)
  V2 tu nhien / tu nhien (KHONG dung bo cao)   V3 tu nhien + cao / tu nhien      V4 tu nhien + cao / tu nhien + cao
Fold: mo hinh va nguong cua fold k khong thay nguoi noi / nhom kenh fold k. Phan du dung de dat nguong la phan du NGOAI MAU (long 2 tang:
tep fold j != k duoc cham boi f hoc tren cac fold khong phai j, k). Ngan sach nhu diem F: ghep / xoa 1 %, den / voi 3 %, nen / giong 0,5 %.

Nhan tep o day la XAP XI: kenh «no» khi diem lon nhat cua tep >= nguong; 03 neu ghep / xoa no, 02 neu kenh khac no. Khong co luat dong,
vung xam, hieu chinh xac suat, nguong theo do dai cua san pham -> chi so sanh GIUA cac bien the; cot «san pham» de biet xap xi lech bao nhieu.
scrape* la tap kiem thu: THAM DO, khong chon tham so de cong bo.

  bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/chuan_hoa/chuan_hoa_dieu_kien.py        ·        ... selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
POOL = os.path.join(BASE, "data_labels", "realistic_v4", "xlsr_pooled")
KENH = ("ghep", "xoa", "den", "voi", "nen", "giong")
NGAN_SACH = np.array([0.01, 0.01, 0.03, 0.03, 0.005, 0.005])
N03 = 2                                                              # hai cot dau la kenh 03
BIEN_THE = (("V0", None, "tn"), ("V1", None, "tn+cao"), ("V2", "tn", "tn"), ("V3", "tn+cao", "tn"), ("V4", "tn+cao", "tn+cao"))
N_PCA = 32
ALPHAS = np.logspace(-1, 4, 11)
EPS = 1e-4
C04 = ("04", "tu_choi")
FA = ("02", "03")


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def nap_tu_nhien() -> dict:
    """natvi / naten goc: diem lon nhat 4 kenh khung + 2 dau (OOF), vector gop, fold, ngon ngu, nhan ky vong. hoc = tep that khong thuoc nhom vua doi nhan 01."""
    recs = pickle.load(open(os.path.join(CACHE, "p2_recs_ngansach3.pkl"), "rb"))
    ids = [r["id"] for r in recs]
    p = os.path.join(CACHE, "p2_gop_tunhien_goc_6144.npy")
    if os.path.exists(p) and len(np.load(p, mmap_mode="r")) == len(ids):
        V = np.load(p)
    else:
        V = np.stack([np.load(os.path.join(POOL, i + ".npy")).astype(np.float32) for i in ids])
        np.save(p, V)
    exp = np.array([r["expected"] for r in recs])
    return {"ids": ids, "V": V, "S": logit(np.stack([np.concatenate([r["mx"][:4], r["hp"][:2]]) for r in recs])), "fold": np.array([r["fold"] for r in recs]),
            "lang": np.array([r["lang"] for r in recs]), "exp": exp, "that": exp == "01", "hoc": (exp == "01") & ~np.array([bool(r["chuyen"]) for r in recs])}


def nap_cao(tag: str) -> dict:
    """Tep cao duoc cham o luot e2e (K1 khong 04): diem lon nhat tu scores.npz, vector gop tu trich_gop.py. hoc = tep that nguyen ban."""
    rows = json.load(open(os.path.join(BASE, ".tmp_v6", "results", f"e2e_v9F{tag}.json"), encoding="utf-8"))["rows"]
    root = os.path.join(BASE, ".tmp_v6", "e2e9", f"e2e_v9F{tag}_s0of1")
    vec = {}
    for s in ("scrapevi", "scrapeen"):
        z = np.load(os.path.join(CACHE, f"p2_gop_{s}.npz"))
        vec.update({str(i): v for i, v in zip(z["ids"], z["X"])})
    keep = [r for r in rows if r.get("k1") not in C04 and r["id"] in vec]
    S = []
    for r in keep:
        z = np.load(os.path.join(root, r["id"], "scores.npz"), allow_pickle=True)
        S.append([z["pb0"][:, 0].max(), z["pb0"][:, 1].max(), z["pr0"][:, 2].max(), z["pr0"][:, 3].max(), r["head"]["nen"], r["head"]["giong"]])
    exp = np.array([r["exp"] for r in keep])
    return {"ids": [r["id"] for r in keep], "V": np.stack([vec[r["id"]] for r in keep]), "S": logit(np.array(S)), "fold": np.array([r["fold"] for r in keep]),
            "lang": np.array([r["set"][-2:] for r in keep]), "exp": exp, "that": exp == "01", "hoc": np.array([r["kind"] == "nguyen_ban" for r in keep]),
            "got": np.array([r["got"] for r in keep]), "n_e2e": len(rows)}


def hoc_f(V: np.ndarray, S: np.ndarray):
    """f: vector gop -> muc diem logit cua tep that, tung kenh. Chuan hoa -> PCA -> ridge (alpha chon bang kiem cheo ben trong tap hoc)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), PCA(min(N_PCA, len(V) - 1), random_state=0), RidgeCV(alphas=ALPHAS, alpha_per_target=True)).fit(V, S)


def tap_hoc(N: dict, C: dict, nguon: str, bo_fold: tuple) -> tuple[np.ndarray, np.ndarray]:
    mn = N["hoc"] & ~np.isin(N["fold"], bo_fold)
    V, S = [N["V"][mn]], [N["S"][mn]]
    if nguon == "tn+cao":
        mc = C["hoc"] & ~np.isin(C["fold"], bo_fold)
        V.append(C["V"][mc])
        S.append(C["S"][mc])
    return np.concatenate(V), np.concatenate(S)


def phan_du(N: dict, C: dict, nguon: str | None) -> dict:
    """{"test": (Rn, Rc) phan du ngoai mau cua moi tep theo mo hinh fold cua no; "long": {k: (Rn, Rc)} phan du ngoai mau cua tep fold j != k khi khong duoc
    thay fold k (dung dat nguong cho fold k)}. nguon None: phan du = diem logit tho."""
    if nguon is None:
        return {"test": (N["S"], C["S"]), "long": {k: (N["S"], C["S"]) for k in range(5)}}
    test = (np.zeros_like(N["S"]), np.zeros_like(C["S"]))
    long_ = {}
    for k in range(5):
        f = hoc_f(*tap_hoc(N, C, nguon, (k,)))
        for D_, R in ((N, test[0]), (C, test[1])):
            m = D_["fold"] == k
            if m.any():
                R[m] = D_["S"][m] - f.predict(D_["V"][m])
        Rn, Rc = np.full_like(N["S"], np.nan), np.full_like(C["S"], np.nan)
        for j in range(5):
            if j == k:
                continue
            fj = hoc_f(*tap_hoc(N, C, nguon, (j, k)))
            for D_, R in ((N, Rn), (C, Rc)):
                m = D_["fold"] == j
                if m.any():
                    R[m] = D_["S"][m] - fj.predict(D_["V"][m])
        long_[k] = (Rn, Rc)
    return {"test": test, "long": long_}


def nguong(N: dict, C: dict, long_: dict, nguon_thr: str) -> dict:
    """{(ngon ngu, k): (6,) nguong} = phan vi 1 - ngan sach cua phan du tep that (tap «hoc») cung ngon ngu o cac fold khac k."""
    out = {}
    for k in range(5):
        Rn, Rc = long_[k]
        for lg in ("vi", "en"):
            v = [Rn[N["hoc"] & (N["lang"] == lg) & (N["fold"] != k)]]
            if nguon_thr == "tn+cao":
                v.append(Rc[C["hoc"] & (C["lang"] == lg) & (C["fold"] != k)])
            v = np.concatenate(v)
            out[(lg, k)] = np.array([np.quantile(v[:, c], 1 - NGAN_SACH[c]) for c in range(len(KENH))])
    return out


def no(R: np.ndarray, D_: dict, T: dict) -> np.ndarray:
    return R >= np.stack([T[(lg, int(k))] for lg, k in zip(D_["lang"], D_["fold"])])


def nhan(fire: np.ndarray) -> np.ndarray:
    return np.where(fire[:, :N03].any(1), "03", np.where(fire[:, N03:].any(1), "02", "01"))


def ti_le(m: np.ndarray) -> str:
    return f"{int(m.sum())}/{len(m)} = {m.mean() * 100:.1f} %" if len(m) else "—"


def bang(N: dict, C: dict, KQ: dict) -> list[str]:
    L = ["## 1. Nhãn tệp xấp xỉ theo từng biến thể\n",
         "| Biến thể | Chuẩn hoá học trên | Ngưỡng đặt trên | Tự nhiên: vu oan tệp thật vi / en (OOF) | Tự nhiên: bắt tệp sửa vi / en (OOF) | **Cào: vu oan tệp thật vi / en / chung** | **Cào: bắt tệp sửa** |",
         "|---|---|---|---|---|---|---|"]
    ten = {None: "—", "tn": "tự nhiên", "tn+cao": "tự nhiên + cào"}
    for v, ng, nt in BIEN_THE:
        ln, lc = nhan(KQ[v]["fn"]), nhan(KQ[v]["fc"])
        a = [ti_le(np.isin(ln[N["that"] & (N["lang"] == lg)], FA)) for lg in ("vi", "en")]
        b = [ti_le(np.isin(ln[~N["that"] & (N["lang"] == lg)], FA)) for lg in ("vi", "en")]
        c = [ti_le(np.isin(lc[C["that"] & (C["lang"] == lg)], FA)) for lg in ("vi", "en")] + [ti_le(np.isin(lc[C["that"]], FA))]
        L.append(f"| {v} | {ten[ng]} | {ten[nt]} | {a[0]} · {a[1]} | {b[0]} · {b[1]} | {c[0]} · {c[1]} · **{c[2]}** | **{ti_le(np.isin(lc[~C['that']], FA))}** |")
    L.append(f"| sản phẩm (lượt e2e thật) | | | | | {ti_le(np.isin(C['got'][C['that'] & (C['lang'] == 'vi')], FA))} · {ti_le(np.isin(C['got'][C['that'] & (C['lang'] == 'en')], FA))} · "
             f"**{ti_le(np.isin(C['got'][C['that']], FA))}** | **{ti_le(np.isin(C['got'][~C['that']], FA))}** |")
    return L


def bang_kenh(C: dict, N: dict, KQ: dict) -> list[str]:
    L = ["\n## 2. Từng kênh: số tệp thật cào bị kênh đó báo (trên " + str(int(C["that"].sum())) + " tệp) · tỷ lệ tệp thật tự nhiên bị báo (OOF; ngân sách ghi ở tiêu đề cột)\n",
         "| Biến thể | " + " | ".join(f"{k} ({q * 100:g} %)" for k, q in zip(KENH, NGAN_SACH)) + " |", "|---|" + "---|" * len(KENH)]
    for v, _, _ in BIEN_THE:
        fc, fn = KQ[v]["fc"][C["that"]], KQ[v]["fn"][N["hoc"]]
        L.append(f"| {v} | " + " | ".join(f"{int(fc[:, c].sum())} · {fn[:, c].mean() * 100:.1f} %" for c in range(len(KENH))) + " |")
    return L


def bang_giai_thich(N: dict, C: dict) -> list[str]:
    """f giai thich duoc bao nhieu phuong sai cua diem tren tep that (R2 ngoai mau, mo hinh chi hoc tu nhien / tu nhien + cao)?"""
    L = ["\n## 3. Điều kiện ghi giải thích được bao nhiêu mức điểm của tệp thật (R² ngoài mẫu của f)\n",
         "| f học trên | Đo trên | " + " | ".join(KENH) + " |", "|---|---|" + "---|" * len(KENH)]
    for ng in ("tn", "tn+cao"):
        R = phan_du(N, C, ng)["test"]
        for ten, D_, r in (("tệp thật tự nhiên", N, R[0]), ("tệp thật cào", C, R[1])):
            m = D_["hoc"]
            r2 = 1 - (r[m] ** 2).mean(0) / ((D_["S"][m] - D_["S"][m].mean(0)) ** 2).mean(0)
            L.append(f"| {'tự nhiên' if ng == 'tn' else 'tự nhiên + cào'} | {ten} | " + " | ".join(f"{x:.2f}" for x in r2) + " |")
    return L


def selftest() -> None:
    assert abs(logit(np.array([0.5]))[0]) < 1e-12 and np.isfinite(logit(np.array([0.0, 1.0]))).all()
    f = np.array([[0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1]], bool)
    assert list(nhan(f)) == ["01", "03", "02"] and ti_le(np.array([True, False])) == "1/2 = 50.0 %" and ti_le(np.array([], bool)) == "—"
    rng = np.random.default_rng(0)
    n = 400
    Z = rng.normal(size=(n, 5))                                      # du lieu gia hang thap (nhu vector gop that): 5 nhan to an -> 40 chieu
    V = (Z @ rng.normal(size=(5, 40)) + rng.normal(0, 0.05, (n, 40))).astype(np.float32)
    S = np.repeat((Z[:, :1] * 2 + rng.normal(0, 0.3, (n, 1))), 6, 1)
    D_ = {"V": V, "S": S, "fold": np.arange(n) % 5, "lang": np.array(["vi", "en"] * (n // 2)), "hoc": np.ones(n, bool), "that": np.ones(n, bool)}
    E = {"V": V[:0], "S": S[:0], "fold": np.zeros(0, int), "lang": np.zeros(0, str), "hoc": np.zeros(0, bool), "that": np.zeros(0, bool)}
    pd = phan_du(D_, E, "tn")
    assert pd["test"][0].std() < 0.5 * S.std() and np.isnan(pd["long"][0][0][D_["fold"] == 0]).all() and np.isfinite(pd["long"][0][0][D_["fold"] != 0]).all()
    T = nguong(D_, E, pd["long"], "tn")
    fa = no(pd["test"][0], D_, T).mean(0)
    assert set(T) == {(lg, k) for lg in ("vi", "en") for k in range(5)} and (fa < 0.12).all()
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay", choices=("chay", "selftest"))
    ap.add_argument("--tag-e2e", default="_p2_scrape_all_gpu")
    ap.add_argument("--out", default=os.path.join(BASE, "lanes", "P2", "chuan_hoa", "KET_QUA.md"))
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    N, C = nap_tu_nhien(), nap_cao(a.tag_e2e)
    print(f"tu nhien {len(N['ids'])} tep (that {int(N['that'].sum())}, dung hoc / dat nguong {int(N['hoc'].sum())}) · cao {len(C['ids'])} tep (that {int(C['that'].sum())}, "
          f"nguyen ban {int(C['hoc'].sum())}) · nap {time.time() - t0:.0f} s", flush=True)
    KQ, cache = {}, {}
    for v, ng, nt in BIEN_THE:
        if ng not in cache:
            cache[ng] = phan_du(N, C, ng)
        T = nguong(N, C, cache[ng]["long"], nt)
        KQ[v] = {"fn": no(cache[ng]["test"][0], N, T), "fc": no(cache[ng]["test"][1], C, T)}
        print(f"  xong {v} ({time.time() - t0:.0f} s)", flush=True)
    L = ["# Chuẩn hoá điểm theo điều kiện ghi — THĂM DÒ\n",
         f"Sinh bởi `lanes/P2/chuan_hoa/chuan_hoa_dieu_kien.py`. Tự nhiên: {len(N['ids'])} tệp natvi + naten (điểm OOF). Cào: {len(C['ids'])} tệp của lượt e2e `{a.tag_e2e}` (GPU fp32).",
         "Nhãn tệp ở đây là xấp xỉ «kênh nổ khi điểm lớn nhất ≥ ngưỡng»; chỉ so giữa các biến thể. Bộ cào là tập kiểm thử của nhóm.\n"]
    L += bang(N, C, KQ) + bang_kenh(C, N, KQ) + bang_giai_thich(N, C)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
