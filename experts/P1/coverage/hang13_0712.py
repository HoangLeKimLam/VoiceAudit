# -*- coding: utf-8 -*-
"""Hàng 13 (SNR < 10 dB → 04 «ồn quá»; 10–15 dB → cảnh báo), bước dev. Huấn duyệt 07/12; NHAT_KY_P1 2.153.

LUẬT CHỐT TRƯỚC (viết trước khi có số; thước giống do13_cuaso_cham_0112 / 2.116):
  * Dữ liệu: v4 dev = thu_h1_xlsr.du_lieu() ev, lọc e0 / e2 như DO13; tệp thật = .tmp_v6/x4cs13/ds.json[p1_tunhien_v1] (656 accept
    fold 0–2). `share` = cham_v3.share_that như DO13. `bh` (Brouhaha) = .tmp_v6/results/do13_pha_0112.jsonl. Không mở v5 / bộ mới.
  * CPU, BLAS 1 luồng (nhập do13_cuaso_cham_0112 trước để gọi threadpool_limits như TRACE13 B3). Kiểm: mốc X4 phải = 0,5414 ± 0,0005
    (DO13); lệch thì DỪNG, không chọn.
  * Ứng viên (đặc trưng năng lượng = hang14_c34_0712.nang_luong: lọc A, khung 30 ms, VAD năng lượng K1):
      S1 (không học) — SNR_ước = 10·log10((100 − e) / e), e = ước nền% theo 'nghi' / 'p10' / 'p20'; chặn khi SNR_ước < t,
         t ∈ {4; 4,5; …; 14} dB.
      S2 (mốc) — X4 = thu_h1b_snr.oof_cls (OOF 3 fold theo base), chặn khi điểm > T4 = thu_h1b_snr.moc (a* ≤ 2 %, mốc lỏng nhất).
      S3 (ghép) — LogisticRegression trên [điểm X4 OOF, logit 3 ước e, 6 phân vị dB, tỉ lệ khung không lời], chuẩn hoá theo fold học,
         C ∈ {0,01; 0,1; 1}, nhãn SNR < 10 (bỏ ca_bien), OOF 3 fold theo base trên v4 dev; chặn khi xác suất > t,
         t ∈ np.unique(quantile(xác suất ev, linspace(0,4; 1; 121))). Tệp thật: X4 học cả tập học (như DO13) + LR học cả v4 dev.
      S4 (HOẶC) — chặn khi điểm X4 > tx HOẶC SNR_ước(c) < ts; tx ∈ lưới quantile như thu_h1b_snr.moc, ts như S1.
  * Đếm (v4 dev, giống cham_v3.bang): (a*) chặn oan có trọng số phân bố thật (tệp không 04, không ca_bien, SNR ≥ 10).
    Bắt rõ = ca `snr_*`, 04, không ca_bien, SNR dựng ≤ 5 dB, chia 6 loại ồn.
      (i) nhãn dựng SNR cả tệp (P0 03/12: «SNR cả tệp, đáp án SNR tham chiếu») — DÙNG CHO CỔNG;
      (iii) thêm `bh` < 10; (iv) trung vị SNR_w tham chiếu < 10 (cách P1 ở 2.116) — chỉ báo.
    Tệp thật: cách nhóm = mọi tệp bị chặn là oan; cách P1 = bị chặn VÀ (`bh` ≥ 10 hoặc thiếu) — cách P1 dùng cho khả thi, báo cả hai.
  * Khả thi: (a*) ≤ 2 % VÀ chặn oan tệp thật cách P1 ≤ 2 % ở MỖI ngôn ngữ (k/n điểm).
    Chọn: min theo loại ồn của bắt rõ (i) cao nhất → bắt rõ gộp (i) cao hơn → (a*) thấp hơn → S1 < S2 < S3 < S4 → phần tử đầu theo lưới.
  * Cổng dev: ứng viên chọn khả thi VÀ mọi loại ồn (i) ≥ 90 % VÀ Wilson dưới bắt rõ gộp (i) ≥ 80 %.
    Qua → hỏi Huấn dựng bộ test ồn mới chưa mở. Trượt → DỪNG, báo, không nới.
  * Cảnh báo (chỉ khi qua cổng): ngưỡng cảnh báo lỏng nhất trên cùng điểm (S1 / S4: SNR_ước(c) < tw, tw ∈ {t … 20} bước 0,5;
    S2 / S3: điểm > tw theo lưới quantile của nó, tw ≤ t) sao cho (cảnh báo hoặc chặn) trên v4 dev SNR ≥ 15 (trọng số phân bố thật
    dải 15–20 / ≥ 20) ≤ 5 % VÀ trên tệp thật `bh` ≥ 15 ≤ 5 % mỗi ngôn ngữ. Báo tỉ lệ (cảnh báo hoặc chặn) ở dải 10–15 dB.
Lệnh: dt (đặc trưng năng lượng → OUT/nl13_{v4,that}.npz) · chon (→ OUT/CHON_HANG13.md, không ghi đè).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import do13_cuaso_cham_0112 as M  # noqa: E402  (threadpool_limits BLAS 1 luồng; sys.path tới build_cond)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import cham_v3 as C  # noqa: E402
import do13_cuaso_0112 as W  # noqa: E402
import hang14_c34_0712 as N  # noqa: E402
import huan_luyen as H  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
import thu_h1b_snr as B  # noqa: E402
from cham_dieu_kien import fold  # noqa: E402
from cham_tram import cases_of  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402

OUT = os.path.join(M.D15.R, "hang13_0712")
CACH = N.CACH
T_DB = [round(x, 1) for x in np.arange(4, 14.01, 0.5)]
T4_DO13 = 0.5414


def tap() -> tuple:
    """(da, Vp, tr, ev, acc, share, bh) đúng như do13_cuaso_cham_0112.cham."""
    da, Vp, tr, ev = X.du_lieu()
    cn, MN = cases_of(W.NAT), C.gop(W.NAT)
    share = C.share_that(MN, [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2])
    e0, e2 = X.e0_of(H.V4), X.e2_of(os.path.join(W.V6, H.V4, "_kiem", "du_doan_oof_2511c.jsonl"))
    ev = [f for f in ev if f in e0 and f in e2]
    acc = json.load(open(os.path.join(W.KHO, "ds.json"), encoding="utf-8"))[W.NAT]
    bh = {r["file"]: r["bh"] for r in M.jl(os.path.join(M.D15.R, "do13_pha_0112.jsonl"))}
    return da, Vp, tr, ev, acc, share, bh


def dt() -> None:
    os.makedirs(OUT, exist_ok=True)
    _, _, _, ev, acc, _, _ = tap()
    for ten, bo, L in (("v4", H.V4, ev), ("that", W.NAT, acc)):
        p = os.path.join(OUT, f"nl13_{ten}.npz")
        if os.path.exists(p):
            print("đã có", p)
            continue
        E, Q, R = [], [], []
        for f in L:
            y, sr = sf.read(os.path.join(W.V6, bo, f), dtype="float32", always_2d=True)
            assert sr == 16000, (f, sr)
            e, q, r = N.nang_luong(y.mean(1))
            E.append(e)
            Q.append(q)
            R.append(r)
        np.savez(p, tep=np.array(L), est=np.array(E), q=np.array(Q), nghi=np.array(R))
        print(ten, len(L), flush=True)


def nap_nl(ten: str, L: list) -> tuple:
    """(est n×3, đặc trưng năng lượng n×10) theo đúng thứ tự L."""
    D = np.load(os.path.join(OUT, f"nl13_{ten}.npz"))
    i = {t: k for k, t in enumerate(map(str, D["tep"]))}
    j = [i[f] for f in L]
    return D["est"][j], np.hstack([D["q"][j], N._logit(D["est"][j]), D["nghi"][j][:, None]])


def snr_uoc(e: np.ndarray) -> np.ndarray:
    q = np.clip(e, 1e-3, 100 - 1e-3)
    return 10 * np.log10((100 - q) / q)


def chuan_bi(ev, da, share, acc, bh) -> dict:
    """Mặt nạ numpy cho thước cham_v3.bang + bắt rõ theo loại + tệp thật."""
    cs4, NH = cases_of(H.V4), {r["file"]: r for r in M.jl(os.path.join(W.KHO, "nhan.jsonl"))}
    snr = np.array([da[f]["snr"] for f in ev])
    bien, is04 = np.array([da[f]["bien"] for f in ev]), np.array([da[f]["is04"] for f in ev])
    hl = ~bien & ~is04 & (snr >= 10)
    loai = np.array([cs4[f]["ca"].split(".")[0] for f in ev])
    ro = np.char.startswith(loai, "snr_") & is04 & ~bien & (snr <= 5)
    bh4 = np.array([np.nan if bh.get(f) is None else bh[f] for f in ev])
    bht = np.array([np.nan if bh.get(f) is None else bh[f] for f in acc])
    return {"bins": [hl & (snr >= a) & (snr < b) for a, b in C.DAI], "sh": np.array([share[b] for b in C.DAI]),
            "hl": hl, "loai": loai, "ro": {"i": ro, "iii": ro & (bh4 < 10), "iv": ro & np.array([M.snr_iv(NH[f]) < 10 for f in ev])},
            "lg": np.array([f[:2] for f in acc]), "oan": ~(bht < 10), "bht": bht, "snr": snr, "dai": C.DAI}


def danh_gia(q: np.ndarray, qt: np.ndarray, G: dict, cach: str = "i") -> dict:
    """q: chặn trên ev (bool), qt: chặn trên tệp thật (bool)."""
    rate = np.array([q[b].mean() if b.any() else 0.0 for b in G["bins"]])
    ro = G["ro"][cach]
    loai = {t: (int(q[ro & (G["loai"] == t)].sum()), int((ro & (G["loai"] == t)).sum())) for t in sorted(set(G["loai"][ro]))}
    that = {g: (int(qt[G["lg"] == g].sum()), int((qt & G["oan"])[G["lg"] == g].sum()), int((G["lg"] == g).sum())) for g in ("vi", "en")}
    return {"a_star": float((rate * G["sh"]).sum() / max(G["sh"].sum(), 1e-9)), "a": (int(q[G["hl"]].sum()), int(G["hl"].sum())),
            "loai": loai, "gop": (sum(v[0] for v in loai.values()), sum(v[1] for v in loai.values())), "that": that}


def kha_thi(d: dict) -> bool:
    return d["a_star"] <= 0.02 and all(v[1] <= 0.02 * v[2] for v in d["that"].values())


def khoa(d: dict, thu_tu: int) -> tuple:
    mn = min(k / n for k, n in d["loai"].values())
    return (kha_thi(d), mn, d["gop"][0] / d["gop"][1], -d["a_star"], -thu_tu)


def qua_cong(d: dict) -> bool:
    return kha_thi(d) and all(k >= 0.9 * n for k, n in d["loai"].values()) and wilson(*d["gop"])[0] >= 0.8


def x4(tr, ev, da, Vp, acc, share) -> tuple:
    """(điểm OOF ev, điểm tệp thật, T4, dict OOF) như DO13."""
    p4 = B.oof_cls(tr, ev, da, Vp)
    T4 = B.moc(p4, ev, da, share, False)
    m4 = B.khop_cls([f for f in tr if not da[f]["bien"]], {f: da[f]["snr"] < 10 for f in tr}, Vp)
    VN = X.vec(W.NAT)
    s4 = B.diem_cls(m4, np.stack([VN[f] for f in acc]))
    return np.array([p4[f] for f in ev]), np.asarray(s4, float), float(T4), p4


def s3(p4, F, s4t, Ft, ev, da) -> list:
    """[(C, xác suất OOF ev, xác suất tệp thật)]."""
    from sklearn.linear_model import LogisticRegression
    Z, Zt = np.hstack([p4[:, None], F]), np.hstack([s4t[:, None], Ft])
    y = np.array([da[f]["snr"] < 10 for f in ev])
    ok = ~np.array([da[f]["bien"] for f in ev])
    k = np.array([fold(da[f]["base"]) for f in ev])
    out = []
    for Cc in (0.01, 0.1, 1):
        p = np.zeros(len(ev))
        for j in (0, 1, 2):
            trm = (k != j) & ok
            mu, sd = Z[trm].mean(0), Z[trm].std(0) + 1e-6
            m = LogisticRegression(C=Cc, max_iter=5000).fit((Z[trm] - mu) / sd, y[trm])
            p[k == j] = m.predict_proba((Z[k == j] - mu) / sd)[:, 1]
        mu, sd = Z[ok].mean(0), Z[ok].std(0) + 1e-6
        m = LogisticRegression(C=Cc, max_iter=5000).fit((Z[ok] - mu) / sd, y[ok])
        out.append((Cc, p, m.predict_proba((Zt - mu) / sd)[:, 1]))
    return out


def ung_vien(p4, s4t, T4, E, Et, F, Ft, ev, da) -> list:
    """[(tên, siêu tham số, [(ngưỡng, q ev, q thật)], (điểm cảnh báo ev, thật — càng lớn càng ồn))] theo thứ tự S1 < S2 < S3 < S4."""
    S, St = snr_uoc(E), snr_uoc(Et)
    U = [("S1", c, [(t, S[:, i] < t, St[:, i] < t) for t in T_DB], (-S[:, i], -St[:, i])) for i, c in enumerate(CACH)]
    U.append(("S2", "X4", [(round(T4, 4), p4 > T4, s4t > T4)], (p4, s4t)))
    for Cc, p, pt in s3(p4, F, s4t, Ft, ev, da):
        g = np.unique(np.quantile(p, np.linspace(0.4, 1.0, 121)))
        U.append(("S3", Cc, [(float(t), p > t, pt > t) for t in g], (p, pt)))
    gx = np.unique(np.quantile(p4, np.linspace(0.4, 1.0, 121)))
    for i, c in enumerate(CACH):
        U.append(("S4", c, [((round(float(tx), 4), t), (p4 > tx) | (S[:, i] < t), (s4t > tx) | (St[:, i] < t)) for tx in gx for t in T_DB],
                  (-S[:, i], -St[:, i])))
    return U


def dong(ten, hp, t, d) -> str:
    th = d["that"]
    return (f"| {ten} | {hp} | {t} | {100 * d['a_star']:.2f} % | " + " | ".join(f"{k}/{n}" for k, n in d["loai"].values())
            + f" | {M.D15.wilson(*d['gop'])} | {th['vi'][1]}/{th['vi'][2]} · {th['en'][1]}/{th['en'][2]} | "
            f"{th['vi'][0]}/{th['vi'][2]} · {th['en'][0]}/{th['en'][2]} | {'có' if kha_thi(d) else 'không'} |")


def canh_bao(w_ev, w_t, grid, q, qt, G) -> tuple:
    """Ngưỡng cảnh báo lỏng nhất theo luật; w_*: điểm 'càng lớn càng ồn'; grid đã xếp từ chặt tới lỏng. → (tw, các số) hoặc None."""
    sh = G["sh"][2:]                                         # DAI: 10–12, 12–15, 15–20, ≥ 20
    tot = None
    for tw in grid:
        c, ct = (w_ev > tw) | q, (w_t > tw) | qt
        r = np.array([c[b].mean() if b.any() else 0.0 for b in G["bins"][2:]])
        oan = float((r * sh).sum() / max(sh.sum(), 1e-9))
        that = {g: (int((ct & (G["bht"] >= 15))[G["lg"] == g].sum()), int(((G["bht"] >= 15) & (G["lg"] == g)).sum())) for g in ("vi", "en")}
        if oan <= 0.05 and all(k <= 0.05 * n for k, n in that.values()):
            d1015 = G["hl"] & (G["snr"] < 15)
            tot = (tw, oan, that, (int(c[d1015].sum()), int(d1015.sum())))
    return tot


def chon() -> None:
    p_out = os.path.join(OUT, "CHON_HANG13.md")
    if os.path.exists(p_out):
        raise SystemExit(f"Đã có {p_out}; không ghi đè")
    da, Vp, tr, ev, acc, share, bh = tap()
    p4, s4t, T4, p4d = x4(tr, ev, da, Vp, acc, share)
    if abs(T4 - T4_DO13) > 5e-4:
        raise SystemExit(f"DỪNG: mốc X4 {T4:.4f} ≠ DO13 {T4_DO13} (BLAS / dữ liệu lệch)")
    G = chuan_bi(ev, da, share, acc, bh)
    d2 = danh_gia(p4 > T4, s4t > T4, G)
    a_ref = H.bang_snr({"X4": {f: p4d[f] > T4 for f in ev}}, {f: da[f] for f in ev}, share)[1]["X4"]["a_star"]
    assert abs(a_ref - d2["a_star"]) < 1e-9, (a_ref, d2["a_star"])          # thước numpy khớp cham_v3.bang
    E, F = nap_nl("v4", ev)
    Et, Ft = nap_nl("that", acc)
    U = ung_vien(p4, s4t, T4, E, Et, F, Ft, ev, da)
    loai = sorted(set(G["loai"][G["ro"]["i"]]))
    L = ["# Hàng 13 · bước dev (S1 đo vật lý, S2 X4, S3 ghép, S4 HOẶC) · v4 dev OOF + tệp thật dev 656", "",
         f"- BLAS 1 luồng. Mốc X4 T4 = {T4:.4f} (DO13 {T4_DO13}). (a*) thước numpy khớp `huan_luyen.bang_snr`.", "",
         "Bắt rõ theo (i) nhãn dựng SNR cả tệp. Tệp thật: «oan P1» = chặn VÀ `bh` ≥ 10 hoặc thiếu; «chặn (nhóm)» = mọi tệp bị chặn.", "",
         "| ứng viên | siêu tham số | ngưỡng | (a*) | " + " | ".join(loai) + " | bắt rõ gộp | oan P1 vi · en | chặn (nhóm) vi · en | khả thi |",
         "|---|---|---|---|" + "---|" * len(loai) + "---|---|---|---|"]
    best = None
    for o, (ten, hp, rows, _) in enumerate(U):
        tot = None
        for t, q, qt in rows:
            d = danh_gia(q, qt, G)
            k = khoa(d, o)
            if tot is None or k > tot[0]:
                tot = (k, t, d, q, qt)
            if best is None or k > best[0]:
                best = (k, ten, hp, t, d, q, qt, o)
        L.append(dong(ten, hp, tot[1], tot[2]))
    _, ten, hp, t, d, q, qt, o = best
    ok = qua_cong(d)
    L += ["", f"**Chọn: {ten} ({hp}), ngưỡng {t}** · khả thi {kha_thi(d)} · **cổng dev: {'QUA' if ok else 'TRƯỢT'}**", ""]
    L += chi_tiet(ten, q, qt, G, d)
    if ok:
        L += cb_dong(ten, t, U[o][3], q, qt, G)
    open(p_out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def chi_tiet(ten, q, qt, G, d) -> list:
    """Bắt rõ theo 3 cách đếm cho ứng viên chọn + chặn oan thô v4."""
    L = [f"- (a) thô v4 (SNR ≥ 10, không 04): {M.D15.wilson(*d['a'])}", ""]
    for c, nm in (("i", "(i) nhãn dựng — cổng"), ("iii", "(iii) thêm `bh` < 10"), ("iv", "(iv) SNR_w tham chiếu < 10 — cách P1 2.116")):
        dc = danh_gia(q, qt, G, c)
        L.append(f"- {nm}: gộp {M.D15.wilson(*dc['gop'])} · " + " · ".join(f"{t} {k}/{n}" for t, (k, n) in dc["loai"].items()))
    return L + [""]


def cb_dong(ten, t, Wd, q, qt, G) -> list:
    """Cảnh báo theo luật docstring; Wd = (điểm ev, điểm thật), càng lớn càng ồn."""
    w, wt = Wd
    if ten in ("S1", "S4"):
        ts = t if ten == "S1" else t[1]
        grid = [-x for x in np.arange(ts, 20.01, 0.5)]                    # SNR_ước < tw ⇔ −SNR_ước > −tw; tw tăng = lỏng dần
    else:
        grid = sorted((x for x in np.unique(np.quantile(w, np.linspace(0, 1, 201))) if x <= t), reverse=True)
    r = canh_bao(w, wt, grid, q, qt, G)
    if r is None:
        return ["## Cảnh báo 10–15 dB", "", "- Không ngưỡng cảnh báo nào đạt cảnh báo oan ≤ 5 %."]
    tw, oan, that, (k, n) = r
    return ["## Cảnh báo 10–15 dB", "", f"- Ngưỡng cảnh báo (điểm) {tw:.4f} · cảnh báo oan v4 ≥ 15 dB (trọng số) {100 * oan:.2f} % · "
            f"tệp thật `bh` ≥ 15: vi {that['vi'][0]}/{that['vi'][1]} · en {that['en'][0]}/{that['en'][1]} · "
            f"(cảnh báo hoặc chặn) ở v4 10–15 dB: {M.D15.wilson(k, n)}"]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"dt": dt, "chon": chon}[sys.argv[1]]()
