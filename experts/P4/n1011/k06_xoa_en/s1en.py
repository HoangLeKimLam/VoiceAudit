# -*- coding: utf-8 -*-
"""k06_xoa_en (11/11): BAN CHEP experts/P4/hieu_chuan_tang.py, chi doi KHO + ten ra (oof/k06_xoa_en_<ban>_s1en.pkl khi --chi en --w 1.0) de kiem lai S1-en tren ban KHONG dung de chon (#111/#114).
P4 10/11 (S1) - hieu chuan muc diem theo «tang tep»: vu oan don vao tang tep nhan dien duoc (nguon da bien tap, nhieu nguoi noi...) -> mot nguong
chung lang phi ngan sach (Neyman-Pearson). Hoc mu_c(x) = muc logit(max khung cot c) ky vong cua TEP THAT tu hiep bien K1 (do tu chinh am thanh luc nop:
do dai, bang thong, am luong, cat dinh, SNR, ti le tieng noi, so nguoi noi, so canh bao) bang hoi quy Huber, OOF theo fold nguoi noi (fold khac, cung
ngon ngu, bo tep that VSS); diem nop = sigmoid(logit(s) - w * (mu(x) - tb)). Khong doi hop dong H3, ngan sach giu nguyen (nguong van p99,5 tep that).
  .venv/bin/python experts/P4/hieu_chuan_tang.py --ban vft4v --w 1.0   -> experts/P4/oof/vft4v_s1w10.pkl"""
import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, KHO)
from v6.boundary import detect as D  # noqa: E402

NAT = ("v6natvi", "v6naten")
TEN = ("log_dai", "bang_thong", "am_luong", "cat_dinh", "snr", "snr_thieu", "ti_le_noi", "so_nguoi", "so_canh_bao")


def hiep_bien(m: dict) -> np.ndarray:
    k = m.get("k1") or {}
    me, ke = k.get("measures") or {}, ((k.get("measures") or {}).get("kenh") or [{}])[0]
    dai = float(me.get("do_dai_s") or 0) or 1.0
    snr = ke.get("snr_db")
    return np.array([np.log(dai), float(ke.get("bang_thong_hz") or 8000) / 1000, float(ke.get("am_luong_dbfs") or -30), float(ke.get("cat_dinh_pct") or 0),
                     float(snr) if snr is not None else 0.0, float(snr is None), float(ke.get("tieng_noi_s") or 0) / dai, float(ke.get("so_nguoi_noi") or 1),
                     float(len(k.get("warnings") or []))], np.float64)


def lg(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def main() -> None:
    from sklearn.linear_model import HuberRegressor
    ap = argparse.ArgumentParser(); ap.add_argument("--ban", required=True); ap.add_argument("--w", type=float, default=1.0); ap.add_argument("--chi", default="vi,en", help="ngon ngu ap hieu chuan"); a = ap.parse_args()
    it = D.load_items()
    oof = pickle.load(open(os.path.join(KHO, "experts", "P4", "oof", f"{a.ban}.pkl"), "rb"))
    ids = [i for i in oof if i in it and it[i]["set"] in NAT]
    X = {i: hiep_bien(it[i]["meta"]) for i in ids}
    lang = {i: "en" if it[i]["set"] == "v6naten" else "vi" for i in ids}
    real = [i for i in ids if it[i]["real"] and it[i]["cfg"] == "goc" and str(it[i]["meta"].get("source")) != "vss"]
    mu = {i: np.zeros(2) for i in ids}
    for L in ("vi", "en"):
        for f in range(5):
            tr = [i for i in real if lang[i] == L and it[i]["fold"] != f]
            Xt = np.stack([X[i] for i in tr]); m0, s0 = Xt.mean(0), Xt.std(0) + 1e-9
            te = [i for i in ids if lang[i] == L and it[i]["fold"] == f]
            Xe = (np.stack([X[i] for i in te]) - m0) / s0
            for c in (0, 1):
                y = lg([oof[i][:, c].astype(np.float32).max() for i in tr])
                h = HuberRegressor(alpha=1.0, max_iter=500).fit((Xt - m0) / s0, y)
                p = h.predict(Xe) - y.mean()
                for i, v in zip(te, p):
                    mu[i][c] = v
    out = {}
    for i, s in oof.items():
        if i in mu and lang[i] in a.chi.split(","):
            z = lg(s[:, :2].astype(np.float32)) - a.w * mu[i][None, :]
            o = s.copy().astype(np.float32); o[:, :2] = 1 / (1 + np.exp(-z)); out[i] = o.astype(np.float16)
        else:
            out[i] = s
    ten = f"{a.ban}_s1w{int(round(a.w * 10)):02d}" + ("" if a.chi == "vi,en" else "_" + a.chi.replace(",", ""))
    if a.chi == "en" and a.w == 1.0:
        ten = (a.ban if a.ban.startswith("k06_xoa_en_") else "k06_xoa_en_" + a.ban) + "_s1en"
    assert ten.startswith("k06_xoa_en_"), ten                         # BRIEF §5.4: chi ghi oof/<khoa>_*.pkl
    pickle.dump(out, open(os.path.join(KHO, "experts", "P4", "oof", f"{ten}.pkl"), "wb"))
    for L in ("vi", "en"):                                            # chan doan: mu tren tep SUA so tep that (lech phan bo hiep bien)
        su = [i for i in ids if lang[i] == L and not it[i]["real"] and str(it[i]["meta"].get("source")) != "vss"]
        print(f"{L}: mu tb tep that {np.mean([mu[i] for i in real if lang[i] == L], 0).round(3)} / tep sua {np.mean([mu[i] for i in su], 0).round(3)} (n {len(su)})")
    for L in ("vi", "en"):                                            # tuong quan mu OOF voi muc that tren tep that (fold rieng)
        rr = [i for i in real if lang[i] == L]
        for c in (0, 1):
            y = lg([oof[i][:, c].astype(np.float32).max() for i in rr]); p = np.array([mu[i][c] for i in rr])
            print(f"{L} cot {c}: tep that {len(rr)}, corr(mu OOF, logit max) {np.corrcoef(p, y)[0, 1]:+.3f}, sd mu {p.std():.3f}, sd y {y.std():.3f}, "
                  f"ti le max >= 0,999 {np.mean(y >= lg(0.999)):.2f}")
    print(f"-> experts/P4/oof/{ten}.pkl")


if __name__ == "__main__":
    main()
