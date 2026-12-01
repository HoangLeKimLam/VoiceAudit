# -*- coding: utf-8 -*-
"""Hàng 13: chấm X4 theo cửa sổ so với X4 gộp (luật NHAT_KY_P1 2.116) — tệp riêng vì do13_cuaso_0112.py đang chạy khi viết.

  .venv/Scripts/python.exe experts/P1/coverage/do13_cuaso_cham_0112.py      → .tmp_v6/results/DO13_CUASO_0112.md (CPU, BLAS 1 luồng)
"""
from __future__ import annotations

import collections
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import do13_cuaso_0112 as W  # noqa: E402  (đặt sys.path tới build_cond)
import do15_doclap_0112 as D15  # noqa: E402
import cham_v3 as C  # noqa: E402
import huan_luyen as H  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
import thu_h1b_snr as B  # noqa: E402
from cham_dieu_kien import fold  # noqa: E402
from cham_tram import cases_of  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

threadpool_limits(limits=1, user_api="blas")             # TRACE13 B3: sau khi nhập thư viện
OUT = os.path.join(D15.R, "DO13_CUASO_0112.md")


def doc_vec() -> dict:
    """file → (mảng cửa sổ float16, phần lời sản phẩm, mốc t) cho mọi bộ."""
    out = {}
    for bo in (W.V4, W.V4B, W.NAT):
        z = np.load(os.path.join(W.KHO, f"vec_{bo}.npz"))
        idx, Xs, loi, t = z["idx"], z["X"], z["loi"], z["t"]
        cut = np.searchsorted(idx, np.arange(len(z["files"]) + 1))
        for i, f in enumerate(map(str, z["files"])):
            out[f] = (Xs[cut[i]:cut[i + 1]], loi[cut[i]:cut[i + 1]], t[cut[i]:cut[i + 1]])
    return out


def cs_hoc(files: list, NH: dict, Z: dict, seed: int = 113) -> tuple:
    """(vector, nhãn) cửa sổ học: có lời tham chiếu ≥ 50 %, |SNR_w − 10| ≥ 1 dB, tối đa 4 / tệp; bỏ tệp nhãn lệch > 0,3 dB."""
    rng, Xs, ys = random.Random(seed), [], []
    for f in sorted(files):
        r = NH[f]
        if r["lech"] is not None and abs(r["lech"]) > 0.3:
            continue
        assert np.allclose(r["t"], Z[f][2]), f
        ok = [j for j, (s, lr) in enumerate(zip(r["snr_w"], r["loi_ref"])) if lr >= 0.5 and abs(s - 10) >= 1]
        for j in rng.sample(ok, min(4, len(ok))):
            Xs.append(Z[f][0][j])
            ys.append(r["snr_w"][j] < 10)
    return np.stack(Xs).astype(np.float32), np.array(ys)


def khop(Xt: np.ndarray, y: np.ndarray) -> dict:
    """Như thu_h1b_snr.khop_cls nhưng nhận mảng."""
    V = {i: v for i, v in enumerate(Xt)}
    return B.khop_cls(list(V), {i: bool(v) for i, v in enumerate(y)}, V)


def diem_tep(m: dict, f: str, Z: dict) -> float:
    """Trung vị điểm cửa sổ có lời (sản phẩm, ≥ 50 % khung); không có thì mọi cửa sổ."""
    s = B.diem_cls(m, Z[f][0].astype(np.float32))
    sel = Z[f][1] >= 0.5
    return float(np.median(s[sel] if sel.any() else s))


def snr_iv(r: dict) -> float:
    """Cách đếm (iv): trung vị SNR_w tham chiếu trên cửa sổ có lời (tham chiếu)."""
    v = [s for s, lr in zip(r["snr_w"], r["loi_ref"]) if lr >= 0.5] or r["snr_w"]
    return float(np.median(v))


def oof_cs(tr: list, ev: list, da: dict, NH: dict, Z: dict) -> dict:
    p = {}
    for k in (0, 1, 2):
        m = khop(*cs_hoc([f for f in tr if fold(da[f]["base"]) != k], NH, Z))
        p.update({f: diem_tep(m, f, Z) for f in ev if fold(da[f]["base"]) == k})
        print("fold", k, "xong", flush=True)
    return p


def jl(p: str) -> list:
    return [json.loads(s) for s in open(p, encoding="utf-8")]


def theo_loai(files: list, cs: dict, q: dict) -> tuple:
    """({loại: (bắt, n)}, (bắt, n) gộp)."""
    c = collections.defaultdict(lambda: [0, 0])
    for f in files:
        c[cs[f]["ca"].split(".")[0]][0] += bool(q[f])
        c[cs[f]["ca"].split(".")[0]][1] += 1
    return dict(c), (sum(v[0] for v in c.values()), sum(v[1] for v in c.values()))


def bang_dem(ten: str, files: list, cs: dict, quyet: dict) -> tuple:
    """Dòng md cho một cách đếm + {phương pháp: (đạt mọi loại ≥ 90 % và Wilson gộp ≥ 80 %, tỉ lệ ngắt quãng)}."""
    from k1_axes_p1 import wilson
    loai = sorted({cs[f]["ca"].split(".")[0] for f in files})
    L = [f"### {ten} ({len(files)} tệp bắt rõ)", "", "| phương pháp | gộp | " + " | ".join(loai) + " |", "|---|---|" + "---|" * len(loai)]
    kq = {}
    for u, q in quyet.items():
        c, (k, n) = theo_loai(files, cs, q)
        L.append(f"| {u} | {D15.wilson(k, n)} | " + " | ".join(f"{c[x][0]}/{c[x][1]}" for x in loai) + " |")
        kq[u] = (all(c[x][0] >= 0.9 * c[x][1] for x in loai) and wilson(k, n)[0] >= 0.8,
                 c["snr_ngat_quang"][0] / max(c["snr_ngat_quang"][1], 1))
    return L + [""], kq


def cham() -> None:
    da, Vp, tr, ev = X.du_lieu()
    cn, MN = cases_of(W.NAT), C.gop(W.NAT)
    share = C.share_that(MN, [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2])
    e0, e2 = X.e0_of(H.V4), X.e2_of(os.path.join(W.V6, H.V4, "_kiem", "du_doan_oof_2511c.jsonl"))
    ev = [f for f in ev if f in e0 and f in e2]
    NH, Z = {r["file"]: r for r in jl(os.path.join(W.KHO, "nhan.jsonl"))}, doc_vec()
    assert all(f in NH and f in Z for f in tr), "thiếu nhãn / vector cửa sổ"
    acc = json.load(open(os.path.join(W.KHO, "ds.json"), encoding="utf-8"))[W.NAT]
    p4 = B.oof_cls(tr, ev, da, Vp)
    T4 = B.moc(p4, ev, da, share, False)
    pc = oof_cs(tr, ev, da, NH, Z)
    Tc = B.moc(pc, ev, da, share, False)
    quyet = {"X4 gộp": {f: p4[f] > T4 for f in ev}, "X4 cửa sổ": {f: pc[f] > Tc for f in ev}}
    Lb, tom = H.bang_snr(quyet, {f: da[f] for f in ev}, share)
    m4 = B.khop_cls([f for f in tr if not da[f]["bien"]], {f: da[f]["snr"] < 10 for f in tr}, Vp)
    VN, mc = X.vec(W.NAT), khop(*cs_hoc(tr, NH, Z))
    s4 = B.diem_cls(m4, np.stack([VN[f] for f in acc]))
    that = {"X4 gộp": {f: float(v) > T4 for f, v in zip(acc, s4)}, "X4 cửa sổ": {f: diem_tep(mc, f, Z) > Tc for f in acc}}
    bh = {r["file"]: r["bh"] for r in jl(os.path.join(D15.R, "do13_pha_0112.jsonl"))}
    cs4 = cases_of(H.V4)
    ro = [f for f in ev if cs4[f]["ca"].startswith("snr_") and da[f]["is04"] and not da[f]["bien"] and da[f]["snr"] <= 5]
    L = ["# Hàng 13: X4 theo cửa sổ 2 s (trung vị cửa sổ có lời) so với X4 gộp — dev v4 OOF (luật NHAT_KY_P1 2.116)", "",
         f"- BLAS 1 luồng. Mốc (luật `moc`, (a*) ≤ 2 %): X4 gộp t = {T4:.4f} (TRACE13 B3: 0,5414) · X4 cửa sổ t = {Tc:.4f}.",
         f"- Tệp nhãn cửa sổ lệch > 0,3 dB (không dùng học): {sum(1 for r in NH.values() if r['lech'] is not None and abs(r['lech']) > 0.3)}"
         f"/{len(NH)}.", "", "## Bảng chuẩn (`huan_luyen.bang_snr`, v4 dev)", ""] + Lb + ["", "## Bắt rõ (SNR dựng ≤ 5 dB, `snr_*`) theo loại ồn", ""]
    G = {}
    for ten, fs in (("(i) nhãn dựng", ro), ("(iii) `bh` < 10", [f for f in ro if bh.get(f) is not None and bh[f] < 10]),
                    ("(iv) trung vị SNR_w tham chiếu < 10 — cách P1", [f for f in ro if snr_iv(NH[f]) < 10])):
        Lx, G[ten] = bang_dem(ten, fs, cs4, quyet)
        L += Lx
    L += ["## Tệp thật dev (accept)", "", "| phương pháp | chặn «ồn quá» (cách nhóm) | chặn oan cách P1 (`bh` ≥ 10 hoặc thiếu) |", "|---|---|---|"]
    oan = {}
    for u, q in that.items():
        ch = [f for f in acc if q[f]]
        oan[u] = sum(bh.get(f) is None or bh[f] >= 10 for f in ch)
        L.append(f"| {u} | {D15.wilson(len(ch), len(acc))} | {D15.wilson(oan[u], len(acc))} |")
    g = G["(iv) trung vị SNR_w tham chiếu < 10 — cách P1"]
    ok = (g["X4 cửa sổ"][0] and tom["X4 cửa sổ"]["a_star"] <= 0.02 and oan["X4 cửa sổ"] <= 0.02 * len(acc)
          and g["X4 cửa sổ"][1] >= g["X4 gộp"][1])
    L += ["", f"**Cổng dev 2.116 (theo (iv)) cho X4 cửa sổ: {'QUA → đề xuất dựng bộ test ồn mới' if ok else 'TRƯỢT'}** · "
          f"(a*) {100 * tom['X4 cửa sổ']['a_star']:.2f} % · mọi loại ≥ 90 % và Wilson gộp ≥ 80 %: {g['X4 cửa sổ'][0]} · "
          f"chặn oan thật {oan['X4 cửa sổ']}/{len(acc)} · ngắt quãng {g['X4 cửa sổ'][1]:.3f} so với gộp {g['X4 gộp'][1]:.3f}"]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cham()
