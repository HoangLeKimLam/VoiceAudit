# -*- coding: utf-8 -*-
"""Hàng 20 (nói chồng > 10 % thời lượng lời → cảnh báo): hiệu chỉnh trên xác suất mềm của seg-3.0 gốc. Huấn chọn hướng A 07/12;
NHAT_KY_P1 2.159.

LUẬT CHỐT TRƯỚC (viết trước khi có số):
  * Mô hình: seg-3.0 ONNX ĐANG Ở K1 (`k1x._seg()`, 2 luồng), cửa sổ 10 s không chồng, lô 4, cắt khung như k1x.overlap_share.
    Đầu ra là log-softmax 7 lớp powerset; P = exp. Không tinh chỉnh mạng.
  * Đặc trưng tệp (8): f1 tỉ lệ chồng cứng (= k1x.overlap_share, kiểm khớp); f2 tỉ lệ chồng mềm Σ P(4..6) / Σ (1 − P(0));
    f3–f5 phần khung lời (argmax > 0) có P(4..6) > 0,3 / 0,5 / 0,7; f6 trung bình P(4..6) trên khung argmax ≥ 4 (0 nếu không có);
    f7 số lần đổi lớp một-người (1↔2↔3) giữa hai khung liền kề cùng cửa sổ, chia giây lời; f8 phần khung lời.
  * Dữ liệu: HỌC = data/p1_train/noichong_ft_v1/train (2 000 hỗn hợp, kênh fold 1, 70 % cùng giới; bộ đã dùng tinh chỉnh 30/11).
    CHỌN = noichong_ft_v1/dev (138 cặp cùng giới, fold 2; bộ dev của 2.102). Nhãn r = noi_chong_pct_do (đo trên nguồn sạch).
    BÁO KÈM (đã mở, lạc quan): p1_noichong_v2 (khác giới, 120); tệp thật dev p1_tunhien_v1 accept (656; chỉ đếm số tệp bị cảnh báo).
    KHÔNG mở p1_noichong_v3.
  * Ứng viên: A0 = sản phẩm (f1 > 10 %). A0t = f1 > t. A1 = f2 > t (t ∈ {6; 7; …; 20} %, không học).
    A2 = LogisticRegression(class_weight balanced) trên 8 đặc trưng chuẩn hoá theo HỌC, nhãn r > 12 so với r < 8 (bỏ biên),
         C ∈ {0,01; 0,1; 1}; cảnh báo khi xác suất > t, t ∈ {0,30; 0,35; …; 0,90}.
  * Cổng 2.102 (trên CHỌN): dương r > 12, âm r < 8, biên |r − 10| ≤ 2 bỏ. Ô danh nghĩa 20 % và 40 % (phần dương) mỗi ô ≥ 90 %;
    Wilson dưới mọi dương ≥ 80 %; cảnh báo oan trên mọi âm ≤ 5 %.
    Chọn: qua cổng → số đúng (dương bắt + âm không cảnh báo) nhiều hơn → cảnh báo oan ít hơn → A0 < A0t < A1 < A2 → C nhỏ → t đầu lưới.
  * Qua cổng trên CHỌN VÀ trên p1_noichong_v2 (cùng cổng; phòng hỏng cặp khác giới) → hỏi Huấn mở p1_noichong_v3 MỘT lần.
    Không thì dừng, không nới.
Lệnh: dt (→ OUT/hc20_{hoc,chon,v2,that}.npz) · chon (→ OUT/CHON_HANG20.md, không ghi đè) · selftest.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [ROOT, os.path.join(HERE, "..", "build_cond")]
from cham_tram import cases_of  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402

V6 = os.path.join(ROOT, "data_labels", "v6")
FT = os.path.join(ROOT, "data", "p1_train", "noichong_ft_v1")
OUT = os.path.join(ROOT, ".tmp_v6", "results", "hang20_0712")
V2, NAT, NF, W = "p1_noichong_v2", "p1_tunhien_v1", 589, 160000
T_PCT = [t / 100 for t in range(6, 21)]
T_P = [round(x, 2) for x in np.arange(0.30, 0.901, 0.05)]


def dac_trung(y: np.ndarray) -> np.ndarray:
    from vaudit import k1x
    sess, n = k1x._seg(), len(y)
    pad = (-n) % W
    x = np.pad(y.astype(np.float32), (0, pad)).reshape(-1, 1, W)
    lp = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: x[i:i + 4]})[0].reshape(-1, 7) for i in range(0, len(x), 4)])
    lp = lp[:int(n / W * NF) + 1] if pad else lp
    P, cls = np.exp(lp), lp.argmax(1)
    sp, ov = cls > 0, cls >= 4
    ns, po = max(1, int(sp.sum())), P[:, 4:].sum(1)
    mot = (cls >= 1) & (cls <= 3)
    j = np.arange(1, len(cls))
    doi = mot[j] & mot[j - 1] & (cls[j] != cls[j - 1]) & (j % NF != 0)
    return np.array([ov.sum() / ns, po.sum() / max(float((1 - P[:, 0]).sum()), 1e-9),
                     (po[sp] > 0.3).sum() / ns, (po[sp] > 0.5).sum() / ns, (po[sp] > 0.7).sum() / ns,
                     float(po[ov].mean()) if ov.any() else 0.0, doi.sum() / max(sp.sum() / (NF / 10), 1e-9), sp.mean()])


def ds() -> dict:
    """tên → [(đường dẫn, r %, ô danh nghĩa %, ngôn ngữ)]; r = None với tệp thật."""
    o = lambda ca: int(ca.split(".")[1].split("pct")[0])  # noqa: E731
    out = {}
    for ten, mf in (("hoc", "manifest_train.json"), ("chon", "manifest_dev.json")):
        man = json.load(open(os.path.join(FT, mf), encoding="utf-8"))
        out[ten] = [(os.path.join(FT, m["file"]), m["noi_chong_pct_do"], o(m["ca"]) if "pct" in m.get("ca", "") else None, m["lang"]) for m in man]
    cs = cases_of(V2)
    pv = {p["file"].split(f"{V2}/", 1)[-1]: p for p in (json.loads(s) for s in open(os.path.join(V6, V2, "provenance.jsonl"), encoding="utf-8"))}
    out["v2"] = [(os.path.join(V6, V2, f), pv[f]["do_lai"]["noi_chong_pct_do"], o(c["ca"]), f.split("_")[-2]) for f, c in sorted(cs.items())]
    acc = json.load(open(os.path.join(ROOT, ".tmp_v6", "x4cs13", "ds.json"), encoding="utf-8"))[NAT]
    out["that"] = [(os.path.join(V6, NAT, f), None, None, f[:2]) for f in acc]
    return out


def dt() -> None:
    os.makedirs(OUT, exist_ok=True)
    for ten, L in ds().items():
        p = os.path.join(OUT, f"hc20_{ten}.npz")
        if os.path.exists(p):
            print("đã có", p)
            continue
        F = []
        for path, *_ in L:
            y, sr = sf.read(path, dtype="float32", always_2d=True)
            assert sr == 16000, (path, sr)
            F.append(dac_trung(y.mean(1)))
        np.savez(p, tep=np.array([x[0] for x in L]), F=np.array(F))
        print(ten, len(L), flush=True)


def nap(ten: str, L: list) -> np.ndarray:
    D = np.load(os.path.join(OUT, f"hc20_{ten}.npz"))
    assert list(map(str, D["tep"])) == [x[0] for x in L], ten
    return D["F"]


def danh_gia(w: np.ndarray, L: list) -> dict:
    r, o = np.array([x[1] for x in L], float), np.array([x[2] if x[2] is not None else -1 for x in L])
    du, am = r > 12, r < 8
    o_ = {c: (int(w[du & (o == c)].sum()), int((du & (o == c)).sum())) for c in (20, 40)}
    k, n, ko = int(w[du].sum()), int(du.sum()), int(w[am].sum())
    qua = all(a >= 0.9 * b for a, b in o_.values()) and wilson(k, n)[0] >= 0.8 and ko <= 0.05 * am.sum()
    return {"o": o_, "bat": (k, n), "oan": (ko, int(am.sum())), "dung": k + int(am.sum()) - ko, "qua": bool(qua)}


def ung_vien(D: dict) -> list:
    """[(tên, siêu tham số, [(t, cảnh báo CHỌN, cảnh báo v2, cảnh báo thật)])] theo thứ tự hoà."""
    from sklearn.linear_model import LogisticRegression
    F = {k: nap(k, L) for k, L in D.items()}
    U = [("A0", "f1", [(0.10, *(F[k][:, 0] > 0.10 for k in ("chon", "v2", "that")))])]
    U.append(("A0t", "f1", [(t, *(F[k][:, 0] > t for k in ("chon", "v2", "that"))) for t in T_PCT]))
    U.append(("A1", "f2", [(t, *(F[k][:, 1] > t for k in ("chon", "v2", "that"))) for t in T_PCT]))
    r = np.array([x[1] for x in D["hoc"]])
    m = (r > 12) | (r < 8)
    mu, sd = F["hoc"][m].mean(0), F["hoc"][m].std(0) + 1e-9
    for C in (0.01, 0.1, 1):
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit((F["hoc"][m] - mu) / sd, r[m] > 12)
        p = {k: lr.predict_proba((F[k] - mu) / sd)[:, 1] for k in ("chon", "v2", "that")}
        U.append(("A2", C, [(t, p["chon"] > t, p["v2"] > t, p["that"] > t) for t in T_P]))
    return U


def chon() -> None:
    p_out = os.path.join(OUT, "CHON_HANG20.md")
    if os.path.exists(p_out):
        raise SystemExit(f"Đã có {p_out}; không ghi đè")
    D = ds()
    L = ["# Hàng 20 · hiệu chỉnh seg-3.0 (xác suất mềm) · chọn trên dev cùng giới 138 (2.102); v2 khác giới + tệp thật chỉ báo kèm", "",
         "| ứng viên | siêu tham số | t | ô 20 % | ô 40 % | bắt dương | cảnh báo oan (r < 8) | qua cổng | v2: ô 20 / 40 · oan | v2 qua | thật: cảnh báo vi · en |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    lg = np.array([x[3] for x in D["that"]])
    best = None
    for o, (ten, hp, rows) in enumerate(ung_vien(D)):
        tot = None
        for t, wc, wv, wt in rows:
            d = danh_gia(wc, D["chon"])
            k = (d["qua"], d["dung"], -d["oan"][0], -o)
            if tot is None or k > tot[0]:
                tot = (k, t, d, danh_gia(wv, D["v2"]), wt)
            if best is None or k > best[0]:
                best = (k, ten, hp, t, d, danh_gia(wv, D["v2"]), wt)
        _, t, d, v, wt = tot
        L.append(dong(ten, hp, t, d, v, wt, lg))
    _, ten, hp, t, d, v, wt = best
    L += ["", f"**Chọn: {ten} ({hp}), t = {t}** · cổng CHỌN: **{'QUA' if d['qua'] else 'TRƯỢT'}** · cổng v2: {'QUA' if v['qua'] else 'TRƯỢT'} · "
              f"→ {'đề xuất hỏi Huấn mở p1_noichong_v3' if d['qua'] and v['qua'] else 'DỪNG, không mở test'}"]
    open(p_out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def dong(ten, hp, t, d, v, wt, lg) -> str:
    f = lambda kn: f"{kn[0]}/{kn[1]}"  # noqa: E731
    lo = wilson(*d["bat"])[0]
    return (f"| {ten} | {hp} | {t} | {f(d['o'][20])} | {f(d['o'][40])} | {f(d['bat'])} (Wilson dưới {100 * lo:.0f} %) | {f(d['oan'])} | "
            f"{'có' if d['qua'] else 'không'} | {f(v['o'][20])} · {f(v['o'][40])} · {f(v['oan'])} | {'có' if v['qua'] else 'không'} | "
            f"{int(wt[lg == 'vi'].sum())}/{int((lg == 'vi').sum())} · {int(wt[lg == 'en'].sum())}/{int((lg == 'en').sum())} |")


def selftest() -> None:
    """f1 phải khớp đúng k1x.overlap_share trên 3 tệp dev đầu (không xem nhãn)."""
    from vaudit import k1x
    for path, *_ in ds()["chon"][:3]:
        y, _ = sf.read(path, dtype="float32")
        a, b = dac_trung(y)[0], k1x.overlap_share(y)["noi_chong"]
        assert abs(a - b) < 1e-12, (path, a, b)
    print("selftest OK")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"dt": dt, "chon": chon, "selftest": selftest}[sys.argv[1]]()
