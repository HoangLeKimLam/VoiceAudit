# -*- coding: utf-8 -*-
"""Hàng 17 «Kiểu nói» (NHAT_KY 2.79, luật chốt trước): EfficientAT mn10_as → cảnh báo «kiểu nói ngoài phạm vi» cho hát / la hét EN.
Chia fold theo NGƯỜI NÓI (avid_spN / ca sĩ VocalSet / id video; p1_tunhien_v1 dùng base = kênh), fold 0–2 dev, 3–4 test.
  python kieunoi17_efat.py diem     (GPU nếu K1_GPU=1) → <RES>/kieunoi17/diem.npz
  python kieunoi17_efat.py chon     chỉ dev → <RES>/kieunoi17/CHON17.md + chon.json
  python kieunoi17_efat.py test     mở test MỘT lần theo chon.json → <RES>/kieunoi17/TEST17.md
  python kieunoi17_efat.py t1x      cảnh báo oan trên T1.x P1 (cần ffmpeg trong PATH) → <RES>/kieunoi17/T1X17.md
  python kieunoi17_efat.py selftest
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loai16_efat as L  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402

V6, RES = L.V6, os.path.join(L.ROOT, ".tmp_v6", "results", "kieunoi17_v2")   # v2: điểm đo lại sau khi sửa L._cua_so (2.131)
CHON = os.path.join(L.ROOT, ".tmp_v6", "results", "kieunoi17", "chon.json")       # lựa chọn đã chốt 2.79 (LR, t_lr): giữ nguyên, không chọn lại
HAT, LA = (27, 32, 33), (8, 9, 11, 14)             # AudioSet: Singing, Male / Female singing · Shout, Bellow, Yell, Screaming
OAN_TONG, OAN_MOT = 0.02, 0.01
DUONG = ("kieunoi.hat_en", "kieunoi.lahet_en")


def nguoi(base: str) -> str:
    if base.startswith("avid_sp") or base.startswith("vs_"):
        return "_".join(base.split("_")[:2])
    if base.startswith("p1n2_"):
        return base.rsplit("_", 1)[0].split("_", 2)[2]          # p1n2_<lang>_<id video có thể chứa _>_<k>
    return base                                               # p1_tunhien_v1: base = yt:<kênh>


def fold(base: str) -> int:
    return zlib.crc32(nguoi(base).encode()) % 5


def _tep() -> list:
    d1 = os.path.join(V6, "p1_kieunoi_en_v1")
    a = [dict(c, bo="kieunoi", path=os.path.join(d1, c["file"])) for c in json.load(open(os.path.join(d1, "cases.json"), encoding="utf-8"))]
    d2 = os.path.join(V6, "p1_tunhien_v1")
    b = [dict(c, bo="tunhien", ca="tunhien", path=os.path.join(d2, c["file"]))
         for c in json.load(open(os.path.join(d2, "cases.json"), encoding="utf-8")) if c["mong_doi"] == "accept"]
    return a + b


def _mot(path: str) -> tuple:
    return _mot_y(L._doc16(path))


def _mot_y(y16: np.ndarray) -> tuple:
    import soxr
    import torch
    m, mel, dev = L._efat()
    x = soxr.resample(np.asarray(y16, np.float32), 16000, 32000).astype(np.float32)
    w = int(L.CROP_S * 32000)
    P, F = [], []
    with torch.no_grad():
        for s in L._cua_so(len(x), 32000, L.MAX_WIN):
            lg, f = m(mel(torch.from_numpy(x[s:s + w])[None].to(dev)).unsqueeze(0))
            P.append(torch.sigmoid(lg[0]).float().cpu().numpy())
            F.append(f[0].float().cpu().numpy())
    return np.stack(P).max(0), np.stack(F).mean(0)


def diem() -> None:
    os.makedirs(RES, exist_ok=True)
    out = os.path.join(RES, "diem.npz")
    if os.path.exists(out):
        raise SystemExit(f"Đã có {out}")
    ts = _tep()
    P, F = [], []
    for i, t in enumerate(ts):
        p, f = _mot(t["path"])
        P.append(p)
        F.append(f)
        if i % 100 == 0:
            print(i, len(ts), t["path"][-60:], flush=True)
    meta = [{k: t[k] for k in ("file", "bo", "ca", "base")} for t in ts]
    np.savez(out, P=np.stack(P), F=np.stack(F), meta=json.dumps(meta, ensure_ascii=False))
    print("xong", len(ts), "tệp →", out)


def _nap() -> tuple:
    z = np.load(os.path.join(RES, "diem.npz"))
    meta = json.loads(str(z["meta"]))
    return z["P"], z["F"], meta


def _nguong(am: np.ndarray, muc: float) -> float:
    """t nhỏ nhất (trong các điểm âm và 0) sao cho tỉ lệ âm có điểm > t ≤ muc."""
    for t in sorted({0.0, *map(float, am)}):
        if np.mean(am > t) <= muc:
            return t
    return 1.0


def _z1(P: np.ndarray) -> tuple:
    return P[:, HAT].max(1), P[:, LA].max(1)


def _lr_oof(F, y, g) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(F, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(F[tr], y[tr])
        s[te] = m.predict_proba(F[te])[:, 1]
    return s


def _lr_fit(F, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(F, y)


def _bang(meta, idx, co, ten) -> list:
    """Dòng bảng: độ nhạy theo ca dương (kèm bản bỏ row_spoken) và cảnh báo oan theo nhóm âm."""
    L_ = [f"### {ten}", "", "| nhóm | k/n | Wilson 95 % |", "|---|---|---|"]
    nhom = {}
    for i in idx:
        c = meta[i]
        nhom.setdefault(c["ca"], []).append(co[i])
        if c["ca"] == "kieunoi.hat_en" and "spoken" not in c["base"]:
            nhom.setdefault("kieunoi.hat_en (bỏ row_spoken)", []).append(co[i])
    for k in sorted(nhom):
        v = nhom[k]
        lo, hi = wilson(int(sum(v)), len(v))
        L_.append(f"| {k} {'(bắt)' if k.startswith(DUONG) else '(cảnh báo oan)'} | {int(sum(v))}/{len(v)} | {100 * lo:.0f}–{100 * hi:.0f} % |")
    return L_ + [""]


def chon() -> None:
    P, F, meta = _nap()
    dev = np.array([fold(c["base"]) <= 2 for c in meta])
    y = np.array([c["ca"] in DUONG for c in meta])
    g = np.array([nguoi(c["base"]) for c in meta])
    sh, sl = _z1(P)
    th, tl = _nguong(sh[dev & ~y], OAN_MOT), _nguong(sl[dev & ~y], OAN_MOT)
    co_z1 = (sh > th) | (sl > tl)
    s_lr = np.zeros(len(y))
    s_lr[dev] = _lr_oof(F[dev], y[dev], g[dev])
    tlr = _nguong(s_lr[dev & ~y], OAN_TONG)
    co_lr = s_lr > tlr
    idx = np.flatnonzero(dev)
    nh = {"Z1": float(co_z1[dev & y].mean()), "LR": float(co_lr[dev & y].mean())}
    ch = "LR" if nh["LR"] > nh["Z1"] else "Z1"
    L_ = ["# Hàng 17 · chọn trên DEV (NHAT_KY 2.79)", "",
          f"- dev: {int(dev.sum())} tệp ({int((dev & y).sum())} dương) · Z1 t_h = {th:.4f}, t_l = {tl:.4f} · LR (OOF, CV theo người) t = {tlr:.4f}",
          f"- độ nhạy gộp dev: Z1 {nh['Z1']:.3f} · LR {nh['LR']:.3f} → **chọn {ch}**", ""]
    L_ += _bang(meta, idx, co_z1, "Z1 (dev)") + _bang(meta, idx, co_lr, "LR OOF (dev)")
    open(os.path.join(RES, "CHON17.md"), "w", encoding="utf-8").write("\n".join(L_) + "\n")
    json.dump({"chon": ch, "t_h": th, "t_l": tl, "t_lr": tlr}, open(os.path.join(RES, "chon.json"), "w", encoding="utf-8"))
    print("\n".join(L_))


def test() -> None:
    out = os.path.join(RES, "TEST17.md")
    if os.path.exists(out):
        raise SystemExit(f"Test đã mở: {out}")
    P, F, meta = _nap()
    c = json.load(open(CHON, encoding="utf-8"))
    dev = np.array([fold(x["base"]) <= 2 for x in meta])
    y = np.array([x["ca"] in DUONG for x in meta])
    if c["chon"] == "Z1":
        sh, sl = _z1(P)
        co = (sh > c["t_h"]) | (sl > c["t_l"])
    else:
        co = _lr_fit(F[dev], y[dev]).predict_proba(F)[:, 1] > c["t_lr"]
    L_ = [f"# Hàng 17 · TEST (fold 3–4) · {c['chon']} (NHAT_KY 2.79) · {os.path.basename(RES)}", "",
          "> v2: test ĐÃ MỞ ở 2.79; đây là đo lại với cửa sổ mới (2.131), lựa chọn và ngưỡng giữ nguyên, chỉ báo số.", ""] + _bang(meta, np.flatnonzero(~dev), co, f"{c['chon']} (test)")
    open(out, "w", encoding="utf-8").write("\n".join(L_) + "\n")
    print("\n".join(L_))


def t1x() -> None:
    """Cảnh báo oan của ứng viên đã chọn trên T1.x P1 (mọi tệp có must_not «kiểu nói ngoài phạm vi»). Không chỉnh ngưỡng."""
    import collections
    sys.path.insert(0, L.ROOT)
    from vaudit import k1
    P, F, meta = _nap()
    c = json.load(open(CHON, encoding="utf-8"))
    dev = np.array([fold(x["base"]) <= 2 for x in meta])
    y = np.array([x["ca"] in DUONG for x in meta])
    m = _lr_fit(F[dev], y[dev])
    rows = json.load(open(os.path.join(L.ROOT, ".tmp_v6", "results", "k1_axes_q3011p1set_k1moi.json"), encoding="utf-8"))
    d = os.path.join(V6, "k1axes", "p1_v1")
    dem, kd, vd = collections.Counter(), 0, []
    for r in rows:
        a = k1.decode(os.path.join(d, r["file"]), 1)
        if a is None or len(a) < 1600:
            kd += 1
            continue
        p, f = _mot_y(a[:, 0])
        co = bool(m.predict_proba(f[None])[0, 1] > c["t_lr"]) if c["chon"] == "LR" else \
            bool(p[list(HAT)].max() > c["t_h"] or p[list(LA)].max() > c["t_l"])
        nhan = r["decision"] != "04"
        dem["n"] += 1
        dem["oan"] += co
        dem["n_nhan"] += nhan
        dem["oan_nhan"] += co and nhan
        if co:
            vd.append(f"{r['ca']} {r['file']} (k1moi {r['decision']})")
    lo, hi = wilson(dem["oan"], dem["n"])
    lo2, hi2 = wilson(dem["oan_nhan"], dem["n_nhan"])
    nhom = collections.Counter(v.split()[0].split(".")[0] for v in vd)
    L_ = [f"# Hàng 17 · cảnh báo oan của {c['chon']} trên T1.x P1 (NHAT_KY 2.79; ngưỡng giữ nguyên)", "",
          f"- mọi tệp giải mã được: {dem['oan']}/{dem['n']} ({100 * lo:.1f}–{100 * hi:.1f} %) · không giải mã được: {kd}",
          f"- chỉ tệp k1moi không chặn 04: {dem['oan_nhan']}/{dem['n_nhan']} ({100 * lo2:.1f}–{100 * hi2:.1f} %)",
          f"- theo nhóm ca: {dict(nhom.most_common())}", "", "## Tệp bị cảnh báo", ""] + [f"- {v}" for v in vd]
    open(os.path.join(RES, "T1X17.md"), "w", encoding="utf-8").write("\n".join(L_) + "\n")
    print("\n".join(L_[:6]))


def selftest() -> None:
    assert nguoi("avid_sp10_s2_para1_veryloud") == "avid_sp10" and nguoi("vs_female1_f1_row_spoken") == "vs_female1"
    assert nguoi("p1n2_en_fdWcIWDQz_g_1") == "fdWcIWDQz_g" and nguoi("yt:UCx") == "yt:UCx"
    assert fold("avid_sp1_s2_para2_veryloud") == fold("avid_sp1_s2_para1_normal")
    am = np.array([0.1, 0.2, 0.3, 0.9])
    assert _nguong(am, 0.25) == 0.3 and _nguong(am, 0.0) == 0.9 and _nguong(np.zeros(3), 0.0) == 0.0
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"diem": diem, "chon": chon, "test": test, "t1x": t1x, "selftest": selftest}[sys.argv[1]]()
