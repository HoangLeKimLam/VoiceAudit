# -*- coding: utf-8 -*-
"""NHAT_KY 2.51 H1 (luật chốt trước): học lại bộ ước SNR / nền / RT60 trên vector XLS-R gộp (đúng đầu vào cond.assess). CHỈ dev.
  X1 = StandardScaler → PCA 64 → HistGradientBoostingRegressor · X2 = StandardScaler → PCA 64 → RidgeCV.
  Học v4 + v4b fold 0–2, OOF 3 fold theo base, chấm chỉ v4 dev. Mốc cùng tệp: E0 (cond.py «ồn quá») · E2 OOF (mlp_F1 VÀ S2 < 10 dB).
  Báo kèm: v3 dev, tệp thật p1_tunhien_v1 dev (hai cách đếm). RT60: OOF trên tệp vang + goc v4 dev, so gbm_F1.
  Tất định: `cpu <tag>` chạy Product.encode (int8 CPU) trên 60 tệp v4 dev → npz; `lat` so quyết định giữa các tiến trình.

  .venv/Scripts/python.exe experts/P1/build_cond/thu_h1_xlsr.py run | cpu <tag> | lat | selftest
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import cham_v3 as C  # noqa: E402
import huan_luyen as H  # noqa: E402
from cham_dieu_kien import NAT, V6, fold, jl, pct  # noqa: E402
from cham_tram import cases_of  # noqa: E402

RES = os.path.join(ROOT, ".tmp_v6", "results")
OUT = os.path.join(RES, "THU_H1_XLSR_2911.md")
NPZ = "xlsr_pooled_gpu_2611.npz"
UV = {"X2": 0, "X1": 1}                     # thứ tự đơn giản (hoà → X2)
N_CPU = 60
ON_QUA = "ồn quá"


def vec(bo: str) -> dict:
    z = np.load(os.path.join(V6, bo, "_kiem", NPZ))
    return dict(zip(map(str, z["files"]), z["X"].astype(np.float32)))


def mo_hinh(u: str):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    head = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, l2_regularization=1.0, random_state=0) if u == "X1" \
        else RidgeCV(alphas=np.logspace(-2, 3, 12))
    return make_pipeline(StandardScaler(), PCA(64, random_state=0), head)


def oof(u: str, tr: list, ev: list, y: dict, V: dict, base: dict) -> dict:
    """OOF 3 fold theo base: học trên tr (fold ≠ k), dự đoán ev (fold = k)."""
    p = {}
    for k in (0, 1, 2):
        trk = [f for f in tr if fold(base[f]) != k]
        tek = [f for f in ev if fold(base[f]) == k]
        assert trk and max(fold(base[f]) for f in trk) <= 2
        m = mo_hinh(u).fit(np.stack([V[f] for f in trk]), np.array([y[f] for f in trk]))
        p.update(zip(tek, m.predict(np.stack([V[f] for f in tek])).tolist()))
    return p


def e0_of(bo: str) -> dict:
    return {r["file"]: any(ON_QUA in x for x in r["ly_do"]) for r in jl(os.path.join(V6, bo, "_kiem", "cond_nhom_gpu_2611.jsonl"))}


def e2_of(path: str) -> dict:
    du: dict = {}
    for r in jl(path):
        du.setdefault(r["uv"], {})[r["file"]] = r["du"]
    return {f: max(du["mlp_F1"][f], du["S2"][f]) < 10 for f in du["mlp_F1"] if f in du["S2"]}


def du_lieu() -> tuple:
    da = {**H.dap_an(H.V4), **H.dap_an(H.V4B)}
    V = {**vec(H.V4), **vec(H.V4B)}
    tr = sorted(f for f in da if f in V)
    ev = [f for f in tr if "p1xv4b_" not in f]
    return da, V, tr, ev


def phan_snr(da, V, tr, ev, share) -> tuple:
    """Bảng SNR / nền trên v4 dev: X1, X2 OOF + E0 + E2 trên CÙNG tệp."""
    y = {f: float(np.clip(da[f]["snr"], -10, 40)) for f in tr}
    base = {f: da[f]["base"] for f in tr}
    e0, e2 = e0_of(H.V4), e2_of(os.path.join(V6, H.V4, "_kiem", "du_doan_oof_2511c.jsonl"))
    ev = [f for f in ev if f in e0 and f in e2]
    res, mae = {}, {}
    for u in UV:
        p = oof(u, tr, ev, y, V, base)
        res[u] = {f: bool(p[f] < 10) for f in ev}
        mae[u] = float(np.mean([abs(p[f] - y[f]) for f in ev]))
        print(u, f"MAE {mae[u]:.2f} dB", flush=True)
    res["E0"], res["E2"] = {f: e0[f] for f in ev}, {f: e2[f] for f in ev}
    Lb, tom = H.bang_snr(res, {f: da[f] for f in ev}, share)
    L = ["", f"## 1. SNR / nền: OOF v4 dev ({len(ev)} tệp; < 10 dB → 04)", ""] + Lb
    L += ["", "| ứng viên | MAE dB (OOF) |", "|---|---|"] + [f"| {u} | {mae[u]:.2f} |" for u in UV]
    u = H.chon({k: tom[k] for k in UV}, UV)
    L += ["", f"- **Luật chọn (chỉ X1 / X2): {'chọn ' + u if u else 'H1 không đạt (không ứng viên nào bắt rõ ≥ 80 %)'}**"]
    return L, u, y, base


def phan_rt60(da, V) -> tuple:
    """RT60 OOF trên tệp vang + goc v4 dev: X1, X2 (vector XLS-R) và gbm_F1 (số đo F1) trên CÙNG tệp."""
    M4 = H.so_do(H.V4)
    fr = sorted(f for f, d in H.dap_an(H.V4).items() if d["rt60"] is not None and f in V and f in M4)
    y = np.array([da[f]["rt60"] for f in fr])
    base = {f: da[f]["base"] for f in fr}
    X, cols = H.ma_tran(fr, M4, {}, "F1")
    P = {"gbm_F1": H.oof(fr, y, X, cols, "gbm", base)}
    for u in UV:
        p = oof(u, fr, fr, dict(zip(fr, y)), V, base)
        P[u] = np.array([p[f] for f in fr])
    lo, hi = y <= 0.9, y >= 1.1
    L = ["", f"## 4. RT60: OOF v4 dev ({len(fr)} tệp vang + goc)", "",
         "| ứng viên | MAE s | cảnh báo oan (thật ≤ 0,9 s, đoán > 1,0) | bỏ sót (thật ≥ 1,1 s, đoán ≤ 1,0) |", "|---|---|---|---|"]
    tom = {}
    for u, p in P.items():
        oan, sot = int(np.sum(p[lo] > 1.0)), int(np.sum(p[hi] <= 1.0))
        tom[u] = (oan / max(int(lo.sum()), 1), sot)
        L.append(f"| {u} | {np.mean(np.abs(p - y)):.3f} | {pct(oan, int(lo.sum()))} | {pct(sot, int(hi.sum()))} |")
    ok = [u for u in UV if tom[u][0] <= 0.05]
    u = min(ok, key=lambda x: (tom[x][1], UV[x])) if ok else None
    L += ["", f"- **Luật chọn RT60 (chỉ X1 / X2): {'chọn ' + u if u else 'H1 không đạt (cảnh báo oan > 5 %)'}**"]
    return L, u, fr, y, base


def lam(u: str, files: list, y: dict, V: dict):
    return mo_hinh(u).fit(np.stack([V[f] for f in files]), np.array([y[f] for f in files]))


def bao_v3(m_snr, share: dict) -> list:
    """Mô hình chọn khớp trên cả train → v3 dev (không dùng để chọn), cùng tệp với E0."""
    cs3 = cases_of(H.V3)
    prov3 = {p["file"].split(f"{H.V3}/", 1)[-1]: p for p in jl(os.path.join(V6, H.V3, "provenance.jsonl"))}
    da3, V3, e0 = C.dap_an_v3(cs3, prov3), vec(H.V3), e0_of(H.V3)
    f3 = [f for f in da3 if f in V3 and f in e0]
    p3 = m_snr.predict(np.stack([V3[f] for f in f3]))
    res3 = {"chon": dict(zip(f3, (p3 < 10).tolist())), "E0": {f: e0[f] for f in f3}}
    C.UV = tuple(res3)
    return ["", f"## 2. Ứng viên chọn khớp trên cả train → v3 dev ({len(f3)} tệp; không dùng để chọn)", ""] + C.bang(res3, da3, cs3, share)[0]


def bao_that(m_snr, acc: list) -> list:
    """Tệp thật p1_tunhien_v1 dev accept: chặn oan theo hai cách đếm, cho ứng viên chọn, E0 và E2 trên CÙNG tệp."""
    VN, AN, e0 = vec(NAT), H.dac_trung(NAT), e0_of(NAT)
    e2 = e2_of(os.path.join(V6, H.V4, "_kiem", "du_doan_that_2611.jsonl"))
    fa = [f for f in acc if f in VN and f in AN and f in e0 and f in e2]
    pa = m_snr.predict(np.stack([VN[f] for f in fa]))
    chan = {"chon": [f for f, v in zip(fa, pa) if v < 10], "E0": [f for f in fa if e0[f]], "E2": [f for f in fa if e2[f]]}
    L = ["", f"## 3. Tệp thật p1_tunhien_v1 (dev, accept; {len(fa)} tệp)", "",
         "| bộ đo | cách nhóm: chặn oan (mọi tệp bị chặn) | vi | en | cách P1: chặn oan (WADA không xác nhận < 10 dB) |", "|---|---|---|---|---|"]
    for u, b in chan.items():
        xn = sum(AN[f]["wada_db"] < 10 for f in b)
        L.append(f"| {u} | {pct(len(b), len(fa))} | {sum(f[:2] == 'vi' for f in b)} | {sum(f[:2] == 'en' for f in b)} | {pct(len(b) - xn, len(fa))} |")
    return L


def run() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    da, V, tr, ev = du_lieu()
    cn, MN = cases_of(NAT), C.gop(NAT)
    acc = [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2]
    share = C.share_that(MN, acc)
    L = ["# H1: học lại SNR / nền / RT60 trên vector XLS-R gộp (NHAT_KY 2.51, luật chốt trước)", "",
         f"- Học v4 + v4b fold 0–2 ({len(tr)} tệp, v4b {len(tr) - len(ev)}); chấm OOF chỉ v4 dev. Vector GPU fp32, TF32 tắt.",
         "- E0 = `vaudit/cond.py` («ồn quá», cùng vector) · E2 = mlp_F1 VÀ S2 < 10 dB (OOF `du_doan_oof_2511c.jsonl`)."]
    Ls, u, y, _ = phan_snr(da, V, tr, ev, share)
    Lr, ur, fr, yr, _ = phan_rt60(da, V)
    L += Ls
    if u:
        m = lam(u, tr, y, V)
        L += bao_v3(m, share) + bao_that(m, acc)
    L += Lr + ["", "- Chưa mở test. v5 đã mở hàng ồn / vang → H1 cần bộ test mới."]
    json.dump({"snr": u, "rt60": ur}, open(os.path.join(RES, "h1_chon_2911.json"), "w", encoding="utf-8"))
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def mau_cpu() -> list:
    import zlib
    _, _, _, ev = du_lieu()
    return sorted(ev, key=lambda f: zlib.crc32(f.encode()))[:N_CPU]


def cpu(tag: str) -> None:
    """Product.encode (int8 CPU, như sản phẩm) trên N_CPU tệp v4 dev; mỗi lần gọi là MỘT tiến trình."""
    import thu_cond_nhom as T
    from v6.product.pipeline import Product
    out = os.path.join(RES, f"h1_cpu_{tag}.npz")
    if os.path.exists(out):
        raise SystemExit(f"Đã có {out}")
    P = Product(None, None, None, "thresholds_v9F.json", True, 4, fold=None, switchable=False, strict=False)
    files = mau_cpu()
    X = np.stack([P.encode(T.tin_hieu(os.path.join(V6, H.V4, f)))[1] for f in files])
    np.savez(out, files=np.array(files), X=X)
    print(tag, X.shape)


def lat() -> None:
    """Quyết định giữa các tiến trình CPU (và so với GPU): E0 và ứng viên chọn."""
    import glob
    from vaudit import cond
    ch = json.load(open(os.path.join(RES, "h1_chon_2911.json"), encoding="utf-8"))
    da, V, tr, _ = du_lieu()
    m = lam(ch["snr"] or "X2", tr, {f: float(np.clip(da[f]["snr"], -10, 40)) for f in tr}, V)
    runs = {os.path.basename(p)[7:-4]: np.load(p) for p in sorted(glob.glob(os.path.join(RES, "h1_cpu_*.npz")))}
    files = [str(f) for f in next(iter(runs.values()))["files"]]
    G = np.stack([V[f] for f in files])
    dec = {"GPU": (m.predict(G) < 10, np.array([bool(cond.assess(v)[2]) for v in G]))}
    for t, z in runs.items():
        assert [str(f) for f in z["files"]] == files
        dec[t] = (m.predict(z["X"]) < 10, np.array([bool(cond.assess(v)[2]) for v in z["X"]]))
    L = [f"## 5. Tất định: {len(files)} tệp v4 dev, Product.encode int8 CPU ở {len(runs)} tiến trình", "",
         "| lượt | ứng viên chọn: số tệp chặn | lật so với GPU | E0: số tệp 04 | lật so với GPU |", "|---|---|---|---|---|"]
    for t, (a, b) in dec.items():
        L.append(f"| {t} | {int(a.sum())} | {int((a != dec['GPU'][0]).sum())} | {int(b.sum())} | {int((b != dec['GPU'][1]).sum())} |")
    print("\n".join(L))
    open(os.path.join(RES, "THU_H1_TAT_DINH_2911.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def selftest() -> None:
    rng = np.random.default_rng(0)
    dev_b = [b for b in (f"b{i}" for i in range(300)) if fold(b) <= 2][:30]
    files = [f"x{i}" for i in range(600)]
    base = {f: dev_b[i % 30] for i, f in enumerate(files)}
    s = rng.uniform(-5, 30, len(files))
    w = rng.normal(0, 1, 100)                                    # tín hiệu trải trên mọi chiều (sau chuẩn hoá vẫn là PC lớn nhất)
    V = {f: (v / 10 * w + rng.normal(0, 0.3, 100)).astype(np.float32) for f, v in zip(files, s)}
    y = dict(zip(files, s))
    for u in UV:
        p = oof(u, files, files, y, V, base)
        e = np.mean([abs(p[f] - y[f]) for f in files])
        assert e < 3.0 and set(p) == set(files), (u, e)
    bad = {**base, "x0": next(b for b in (f"c{i}" for i in range(99)) if fold(b) >= 3)}
    try:
        oof("X2", files, files, y, V, bad)
        raise AssertionError("phải chặn tệp fold ≥ 3 trong train")
    except AssertionError as ex:
        assert "phải chặn" not in str(ex)
    print("thu_h1_xlsr selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    {"run": run, "lat": lat, "selftest": selftest}[a[0]]() if a[0] != "cpu" else cpu(a[1])
