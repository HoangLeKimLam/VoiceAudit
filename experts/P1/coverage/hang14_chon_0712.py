# -*- coding: utf-8 -*-
"""Hàng 14: chọn ứng viên C1 / C2 theo LUẬT CHỐT TRƯỚC trong hang14_0712.py (docstring); không đổi luật ở đây (NHAT_KY_P1 2.147).
Ra: OUT/CHON_HANG14.md (bảng), OUT/chon.json, OUT/nen14_lr.npz (mô hình chọn, bản train fold 0–1) nếu có ứng viên khả thi.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hang14_0712 as H  # noqa: E402

TH_GRID = (5, 7.5, 10, 12.5, 15, 20)


def nap() -> tuple:
    v4, th = H.du_lieu()
    A, B = (np.load(os.path.join(H.OUT, f"dt_{t}.npz")) for t in ("v4", "that"))
    ia, ib = {t: i for i, t in enumerate(A["tep"])}, {t: i for i, t in enumerate(B["tep"])}
    v4 = [r for r in v4 if not 9 <= r["p"] <= 11]                           # bỏ ca biên
    X = A["F"][[ia[r["tep"]] for r in v4]].astype(np.float64)
    Xt = B["F"][[ib[r["tep"]] for r in th]].astype(np.float64)
    return v4, X, th, Xt


def t_h() -> tuple:
    """Ngưỡng xác nhận HTDemucs theo luật: khớp cân bằng cao nhất trên v4 fold 0–2 (không biên); dùng được khi mỗi phía ≥ 90 %."""
    v4, _ = H.du_lieu()
    Hd = {r["tep"]: r["nen_A_pct"] for r in H._jl(os.path.join(H.OUT, "htd_v4.jsonl"))}
    R = [(r["p"], Hd[r["tep"]]) for r in v4 if not 9 <= r["p"] <= 11]
    best = None
    for t in TH_GRID:
        kd = np.mean([h > t for p, h in R if p > 11])
        ka = np.mean([h <= t for p, h in R if p < 9])
        if best is None or (kd + ka) / 2 > best[1]:
            best = (t, (kd + ka) / 2, kd, ka)
    return best[0], best[2] >= 0.9 and best[3] >= 0.9, best


def danh_gia(s_se, s_t, t, v4se, th, ht) -> dict:
    y = np.array([r["p"] for r in v4se])
    chan, chan_t = s_se > t, s_t > t
    lg = np.array([r["lang"] for r in th])
    xn = np.array([ht.get(r["tep"], False) for r in th])                   # HTDemucs xác nhận nền > t_h (cách P1)
    return {"bat": (int(chan[y > 11].sum()), int((y > 11).sum())), "oan_v4": (int(chan[y < 9].sum()), int((y < 9).sum())),
            **{f"oan_{l}": (int(chan_t[lg == l].sum()), int((lg == l).sum())) for l in ("vi", "en")},
            **{f"oanP1_{l}": (int((chan_t & ~xn)[lg == l].sum()), int((lg == l).sum())) for l in ("vi", "en")}}


def kha_thi(d: dict) -> bool:
    return all(k <= 0.02 * n for k, n in (d["oan_v4"], d["oan_vi"], d["oan_en"]))


def ung_vien(Z, p, tr, se, Zt):
    from sklearn.linear_model import LogisticRegression, Ridge
    for C in (0.01, 0.1, 1):
        m = LogisticRegression(C=C, max_iter=5000).fit(Z[tr], p[tr] > 11)
        yield "C1", C, m, m.predict_proba(Z[se])[:, 1], m.predict_proba(Zt)[:, 1], [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
    for a in (1, 10, 100):
        q = np.clip(p[tr] / 100, 0.005, 0.995)
        m = Ridge(alpha=a).fit(Z[tr], np.log(q / (1 - q)))
        pct = lambda Q: 100 / (1 + np.exp(-m.predict(Q)))                 # noqa: E731
        yield "C2", a, m, pct(Z[se]), pct(Zt), list(range(5, 21))


def main() -> None:
    v4, X, th, Xt = nap()
    p, k = np.array([r["p"] for r in v4]), np.array([r["fold"] for r in v4])
    tr, se = k <= 1, k == 2
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z, Zt = (X - mu) / sd, (Xt - mu) / sd
    th_h, dung_duoc, info = t_h()
    Ht = {r["tep"]: r["nen_A_pct"] > th_h for r in H._jl(os.path.join(H.OUT, "htd_that.jsonl"))} if dung_duoc else {}
    v4se = [r for r, s in zip(v4, se) if s]
    L = [f"# Hàng 14 · chọn trên v4 fold 2 (train fold 0–1), tệp thật dev 657", "",
         f"HTDemucs t_h = {th_h} % (khớp dương {info[2]:.3f}, khớp âm {info[3]:.3f}) → {'DÙNG ĐƯỢC' if dung_duoc else 'KHÔNG dùng'} làm phép đo độc lập", "",
         "| ứng viên | siêu tham số | t | bắt (p > 11) | chặn oan v4 (p < 9) | oan thật vi | oan thật en | oan P1 vi | oan P1 en | khả thi |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    chon = None
    for ten, hp, m, s_se, s_t, grid in ung_vien(Z, p, tr, se, Zt):
        tot = None
        for t in grid:
            d = danh_gia(s_se, s_t, t, v4se, th, Ht)
            kt = kha_thi(d)
            khoa = (kt, d["bat"][0], -(d["oan_v4"][0] + d["oan_vi"][0] + d["oan_en"][0]), ten == "C1", -hp, t)
            if tot is None or khoa > tot[0]:
                tot = (khoa, t, d, kt)
            if kt and (chon is None or khoa > chon[0]):
                chon = (khoa, ten, hp, t, d, m)
        _, t, d, kt = tot
        L.append(f"| {ten} | {hp} | {t} | {H._wilson(*d['bat'])} | {H._wilson(*d['oan_v4'])} | {H._wilson(*d['oan_vi'])} | "
                 f"{H._wilson(*d['oan_en'])} | {H._wilson(*d['oanP1_vi']) if Ht else '—'} | {H._wilson(*d['oanP1_en']) if Ht else '—'} | {'có' if kt else 'không'} |")
    if chon is None:
        L += ["", "**Không ứng viên nào khả thi → DỪNG theo luật, không nới.**"]
    else:
        _, ten, hp, t, d, m = chon
        L += ["", f"**Chọn: {ten} ({hp}), t = {t}** · bắt {H._wilson(*d['bat'])} · chặn oan v4 {H._wilson(*d['oan_v4'])}"]
        coef, b = (m.coef_[0], m.intercept_[0]) if ten == "C1" else (m.coef_, m.intercept_)
        np.savez(os.path.join(H.OUT, "nen14_lr.npz"), mu=mu, sd=sd, coef=np.asarray(coef, np.float64), b=np.float64(b),
                 kieu=np.array(ten), t=np.float64(t))
        json.dump({"ung_vien": ten, "sieu_tham_so": hp, "t": t, **{k2: list(v) for k2, v in d.items()}, "t_h": th_h, "htd_dung_duoc": bool(dung_duoc)},
                  open(os.path.join(H.OUT, "chon.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(H.OUT, "CHON_HANG14.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
