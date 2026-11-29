# -*- coding: utf-8 -*-
"""P4 - E1 buoc 0 (CONG) cua lanes/P4/NGHIEN_CUU_0711.md §5: LUOI KHUNG AAC cu (1 024 mau o 16 / 44,1 / 48 kHz, cua so KBD) con trong wav 16 kHz,
bi lech tai moi cat (h05). Dung lai co che tham do h05 (VoiceAudit_dl/nc0711_ma/h05_luoi_nen/grid.py, joints.py) nhung tinh MOT LAN cho ca tep:
  A[m, phi] = do thua MDCT (mean log|X| - log mean|X| tren bin 200-4 000 Hz) cua khung bat dau m*N + phi  ->  quet s(t) bang tong tich luy.
  s(t) = min(cr, cl): do lech pha luoi nhin tu moi phia (cua so 1,5 s moi ben, bo +-60 ms), don vi MAD; = 0 khi khong phia nao co luoi (z < 5).
Cong (giao thuc §5 E1 buoc 0):
  1. dieu tra luoi tren MOI tep natvi / naten cfg goc (nguon x kind, nguon x thu_thuat);
  2. nguong = p99,5 max-ca-tep s tren tep THAT cung ngon ngu, fold khac (tep khong luoi = khong bao); bao rieng voxp;
  3. RTF tren tep 3 s va 300 s;
  QUA khi RTF <= 0,02 ca hai do dai VA bat >= 25 % moc xoa verify_v1 bo sot (vss + voxp xoa_loi).
  python -m experts.P4.e1_luoi_aac chay [--jobs 8]   -> experts/P4/dem/E1_CONG.md (+ bo dem experts/P4/cache/e1/)
  python -m experts.P4.e1_luoi_aac selftest           (ffmpeg tinh: nen AAC 44,1k -> 16k, xoa giua tep, s tai moi > noi khac)"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
from scipy.signal import oaconvolve, resample_poly

from experts.P4 import common as C

FF = os.path.join(os.path.dirname(C.BASE), "VoiceAudit_dl", "ffmpeg_static", "ffmpeg-7.0.2-amd64-static", "ffmpeg")
HYP = {"aac16": (1, 1, 1024), "aac44": (441, 160, 1024), "aac48": (3, 1, 1024)}
W, G, STEP, Z_CO, Z_COI = 1.5, 0.06, 0.1, 4.0, 5.0
CACHE = os.path.join(C.P4, "cache", "e1")


def kbd(N: int, alpha: float = 4.0) -> np.ndarray:
    k = np.kaiser(N + 1, np.pi * alpha)
    h = np.sqrt(np.cumsum(k[:N]) / k.sum())
    return np.concatenate([h, h[::-1]])


def mat(y: np.ndarray, fs: int, N: int, kstep: int = 1) -> np.ndarray:
    """A (M, N): do thua MDCT cua khung bat dau m*N + phi (pha tuyet doi tinh tu dau y)."""
    n = np.arange(2 * N)
    w = kbd(N)
    ks = np.arange(int(200 / fs * 2 * N), int(4000 / fs * 2 * N))[::kstep]
    L = S = None
    y = y.astype(np.float64)
    for k in ks:
        h = (w * np.cos(np.pi / N * (n + 0.5 + N / 2) * (k + 0.5)))[::-1]
        Y = np.abs(oaconvolve(y, h, mode="valid")) + 1e-7
        L = np.log(Y) if L is None else L + np.log(Y)
        S = Y if S is None else S + Y
    a = L / len(ks) - np.log(S / len(ks))
    M = len(a) // N
    return a[:M * N].reshape(M, N)


def peak(S: np.ndarray) -> tuple[int, float]:
    med = np.median(S); mad = 1.4826 * np.median(np.abs(S - med)) + 1e-9
    return int(np.argmin(S)), float((med - S.min()) / mad)


def up(x: np.ndarray, h: str) -> tuple[np.ndarray, int, int]:
    u, d, N = HYP[h]
    return (resample_poly(x, u, d) if u != d else x), 16000 * u // d, N


def chon(x: np.ndarray) -> dict:
    """dieu tra luoi tren <= 4 s giua tep: moi gia thuyet (z nua dau, z nua sau, lech pha).
    'h' = gia thuyet co max(z hai nua) lon nhat va >= Z_CO (de quet; tep da sua co the lech pha giua hai nua chinh vi cho cat);
    'h2' = gia thuyet co ca hai nua z >= Z_CO va cung pha (d <= 2) — dinh nghia «co luoi» cua h05 cho bang dieu tra."""
    a = max(0, len(x) // 2 - 32000); mid = x[a:a + 64000]
    out, best, best2 = {}, (None, 0.0), (None, 0.0)
    for h in HYP:
        y, fs, N = up(mid, h)
        A = mat(y, fs, N, kstep=2)
        if A.shape[0] < 8:
            continue
        m = A.shape[0] // 2
        pa, za = peak(A[:m].mean(0)); pb, zb = peak(A[m:].mean(0))
        d = abs(pa - pb) % N; d = min(d, N - d)
        out[h] = (round(za, 2), round(zb, 2), int(d))
        if max(za, zb) >= Z_CO and max(za, zb) > best[1]:
            best = (h, max(za, zb))
        if min(za, zb) >= Z_CO and d <= 2 and min(za, zb) > best2[1]:
            best2 = (h, min(za, zb))
    out["h"], out["h2"] = best[0], best2[0]
    return out


def win(Cm: np.ndarray, a: float, b: float, N: int) -> np.ndarray:
    """S(phi) = trung binh A tren khung bat dau trong [a, b - 2N] (mau, mien up)."""
    phi = np.arange(N)
    M = Cm.shape[0] - 1
    lo = np.clip(np.ceil((a - phi) / N).astype(int), 0, M - 1)
    hi = np.clip(np.floor((b - 2 * N - phi) / N).astype(int), 0, M - 1)
    hi = np.maximum(hi, lo)
    return (Cm[hi + 1, phi] - Cm[lo, phi]) / (hi - lo + 1)


def zs(S: np.ndarray) -> np.ndarray:
    med = np.median(S); mad = 1.4826 * np.median(np.abs(S - med)) + 1e-9
    return (S - med) / mad


def quet(x: np.ndarray, h: str) -> tuple[np.ndarray, np.ndarray]:
    """(t giay, s(t)) moi STEP giay tren ca tep."""
    y, fs, N = up(x, h)
    A = mat(y, fs, N)
    Cm = np.vstack([np.zeros((1, N)), np.cumsum(A, 0)])
    dur = len(x) / 16000
    ts = np.arange(W + G, dur - W - G + 1e-9, STEP)
    s = np.zeros(len(ts))
    for j, t in enumerate(ts):
        c = t * fs
        zl = zs(win(Cm, c - (W + G) * fs, c - G * fs, N)); zr = zs(win(Cm, c + G * fs, c + (W + G) * fs, N))
        if max(-zl.min(), -zr.min()) < Z_COI:
            continue
        pl, pr = int(np.argmin(zl)), int(np.argmin(zr))
        s[j] = min(zr[pl] - zr.min(), zl[pr] - zl.min())
    return ts, s


def mot_tep(i: str, wav: str, can_quet: bool) -> dict:
    x = sf.read(wav, dtype="float32")[0]
    r = {"id": i, "dur": len(x) / 16000, **chon(x)}
    if can_quet and r["h"]:
        ts, s = quet(x, r["h"])
        r["t"], r["s"] = ts.round(2).tolist(), s.round(3).tolist()
    return r


def run(jobs: int) -> None:
    from joblib import Parallel, delayed
    from experts.P4 import do_dieu_kien as DK
    from experts.P4.do_theo_nguon import wilson
    from v6.natural import req_check as RC
    os.makedirs(CACHE, exist_ok=True)
    items = {i: v for i, v in C.items_nat(keep=("edits", "level2", "lang", "source", "person", "speaker", "thu_thuat")).items()
             if v["set"] in C.NAT and v.get("cfg") == "goc" and v.get("wav")}
    real = {i for i, v in items.items() if v["real"]}
    xoa_ds = {i for i, v in items.items() if v["kind"] == "xoa_loi" and str(v["meta"].get("source")) in ("vss", "voxp")}
    t0 = time.time()
    p = os.path.join(CACHE, "tep.pkl")
    R = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
    todo = [i for i in items if i not in R]
    for k in range(0, len(todo), 400):                                 # luu tung lo -> chay lai duoc giua chung
        part = Parallel(n_jobs=jobs)(delayed(mot_tep)(i, items[i]["wav"], i in real or i in xoa_ds) for i in todo[k:k + 400])
        R.update({r["id"]: r for r in part})
        pickle.dump(R, open(p, "wb"))
        print(f"  {len(R)}/{len(items)} tep, {time.time() - t0:.0f} s", flush=True)
    src = lambda i: str(items[i]["meta"].get("source"))
    L = ["# E1 bước 0 — cổng «lưới khung AAC» (h05) · " + time.strftime("%d/%m/%Y %H:%M"), "",
         f"OOF natvi / naten cfg goc ({len(items)} tệp, ngoài tập khoá). Mã `experts/P4/e1_luoi_aac.py`; số chính thức kiểu ngansach3 (ngưỡng p99,5 max-cả-tệp, tệp thật cùng ngôn ngữ, fold khác).", ""]
    # 1. dieu tra luoi
    L += ["## 1. Có lưới — theo nguồn × kind (4 s giữa tệp, hai nửa 2 s)", "", "| nguồn | kind | n | có lưới ≥ 1 nửa (z ≥ 4) | hai nửa cùng pha (z ≥ 4, lệch ≤ 2 mẫu) | giả thuyết hay gặp |", "|---|---|---|---|---|---|"]
    from collections import Counter, defaultdict
    g = defaultdict(list)
    for i in items:
        g[(src(i), items[i]["kind"])].append((R[i]["h"], R[i]["h2"]))
    for (s_, k), hs in sorted(g.items()):
        c, c2 = sum(h is not None for h, _ in hs), sum(h2 is not None for _, h2 in hs)
        top = ", ".join(f"{h} {n}" for h, n in Counter(h for h, _ in hs if h).most_common(2))
        L.append(f"| {s_} | {k} | {len(hs)} | {c} ({c / len(hs):.0%}) | {c2} ({c2 / len(hs):.0%}) | {top} |")
    tt = defaultdict(lambda: [0, 0])
    for i in items:
        for tag in items[i]["meta"].get("thu_thuat") or []:
            key = tag.split("_+")[0].split("_-")[0]
            tt[key][1] += 1; tt[key][0] += R[i]["h"] is not None
    L += ["", "**Có lưới ≥ 1 nửa, theo thủ thuật của bộ sinh** (`meta.thu_thuat`, mọi nguồn): " + " · ".join(f"{k} {a}/{n} ({a / n:.0%})" for k, (a, n) in sorted(tt.items())), ""]
    # 2. nguong max-ca-tep
    mx = {i: (max(R[i]["s"]) if R[i].get("s") else -1e9) for i in real}
    lang = {i: items[i]["meta"]["lang"] for i in items}
    fold = {i: items[i]["fold"] for i in items}
    th = {(lg, f): float(np.quantile([mx[i] for i in real if lang[i] == lg and fold[i] != f], 0.995)) for lg in ("vi", "en") for f in range(5)}
    L += ["## 2. Ngưỡng max-cả-tệp (p99,5, fold khác) và tệp thật vượt ngưỡng", "", "| ngôn ngữ | ngưỡng s theo fold 0–4 | tệp thật có lưới | tệp thật vượt ngưỡng fold của nó |", "|---|---|---|---|"]
    for lg in ("vi", "en"):
        ri = [i for i in real if lang[i] == lg]
        L.append(f"| {lg} | {', '.join(f'{th[(lg, f)]:.2f}' for f in range(5))} | {sum(mx[i] > -1e9 for i in ri)} / {len(ri)} | "
                 f"{sum(mx[i] > th[(lg, fold[i])] for i in ri)} / {len(ri)} |")
    for s_ in ("vss", "voxp"):
        ri = [i for i in real if src(i) == s_]
        L.append(f"| riêng {s_} | | {sum(mx[i] > -1e9 for i in ri)} / {len(ri)} | {sum(mx[i] > th[(lang[i], fold[i])] for i in ri)} / {len(ri)} |")
    # 3. moc xoa: verify_v1 vs luoi
    nat = pickle.load(open(os.path.join(C.OOF_DIR, "fcombo_v_vbal.pkl"), "rb"))
    th_v = DK.nguong(nat, {i: (lang[i], fold[i]) for i in real})
    rows_ = defaultdict(lambda: [0, 0, 0, 0])                          # [n, verify bat, luoi bat, luoi bat trong so verify sot]
    for i in sorted(xoa_ds):
        if i not in nat:
            continue
        P = nat[i]
        rows = [{**x, "kind": "segment"} for x in C.D.decode_file(P, th_v[(lang[i], fold[i])], len(P) * C.DT)]
        for e in items[i]["meta"]["edits"]:
            if "joint" not in e:
                continue
            v = RC.edit_detected(e, rows)
            ts, s = np.array(R[i].get("t", [])), np.array(R[i].get("s", []))
            gl = bool(len(ts) and (s[np.abs(ts - e["joint"]) <= 0.5] > th[(lang[i], fold[i])]).any())
            for key in (src(i), "tong"):
                r = rows_[key]; r[0] += 1; r[1] += v; r[2] += gl; r[3] += gl and not v
    L += ["", "## 3. Mốc xoá `xoa_loi` (vss + voxp): verify_v1 (giải mã + ngưỡng ngansach3 chính thức) vs lưới (ngưỡng mục 2)", "",
          "| nguồn | mốc | verify_v1 bắt | lưới bắt | verify_v1 sót | **lưới bắt trong số verify_v1 sót** | CI 95 % |", "|---|---|---|---|---|---|---|"]
    for key in ("vss", "voxp", "tong"):
        n, v, gl, gv = rows_[key]
        sot = n - v
        lo, hi = wilson(gv, max(sot, 1))
        L.append(f"| {key} | {n} | {v} ({v / max(n, 1):.0%}) | {gl} ({gl / max(n, 1):.0%}) | {sot} | **{gv} / {sot} = {gv / max(sot, 1):.0%}** | [{lo:.0%}, {hi:.0%}] |")
    # 4. RTF
    def rtf(x):
        t = time.time(); r = chon(x)
        if r["h"]:
            quet(x, r["h"])
        return (time.time() - t) / (len(x) / 16000), r["h"]
    i3 = next(i for i in sorted(real) if src(i) == "voxp" and R[i]["h"] and R[i]["dur"] >= 3.0)
    x3 = sf.read(items[i3]["wav"], dtype="float32")[0][:3 * 16000]                 # 3 s dau cua mot tep voxp that co luoi
    pool = [i for i in sorted(real) if src(i) == "voxp" and R[i]["h"]]
    x300 = np.concatenate([sf.read(items[i]["wav"], dtype="float32")[0] for i in pool[:60]])[:300 * 16000]
    r3, r300 = rtf(x3), rtf(x300)
    L += ["", "## 4. RTF (1 luồng tính, máy dùng chung — chỉ để so với ngưỡng)", "",
          f"- tệp {len(x3) / 16000:.1f} s: RTF **{r3[0]:.3f}** (giả thuyết {r3[1]}) · tệp {len(x300) / 16000:.0f} s (nối {min(60, len(pool))} tệp voxp, lưới đổi pha giữa các tệp): RTF **{r300[0]:.3f}** (giả thuyết {r300[1]})", ""]
    n, v, gl, gv = rows_["tong"]
    tl = gv / max(n - v, 1)
    qua = r3[0] <= 0.02 and r300[0] <= 0.02 and tl >= 0.25 and n >= 100
    L += ["## 5. Kết luận cổng", "",
          f"- RTF ≤ 0,02 cả hai độ dài: **{'đạt' if max(r3[0], r300[0]) <= 0.02 else 'KHÔNG ĐẠT'}** ({r3[0]:.3f} / {r300[0]:.3f})",
          f"- bắt ≥ 25 % mốc xoá verify_v1 bỏ sót (vss + voxp `xoa_loi`, n ≥ 100): **{'đạt' if tl >= 0.25 and n >= 100 else 'KHÔNG ĐẠT'}** ({gv} / {n - v} = {tl:.0%}, n mốc {n})",
          f"- **{'QUA CỔNG → bước 1 (thêm 4 cột vào HGB kiểu fcombo) CHƯA chạy: cần một phiên sau viết mã bước 1' if qua else 'KHÔNG QUA CỔNG → dừng E1 theo giao thức (không chạy bước 1)'}**",
          "", f"Thời gian chạy: {time.time() - t0:.0f} s."]
    out = os.path.join(C.DEM, "E1_CONG.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", out)


def selftest() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 8) / 16000
    x = (0.1 * rng.normal(size=len(t)) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        a, b, c = (os.path.join(d, f) for f in ("a.wav", "b.m4a", "c.wav"))
        sf.write(a, x, 16000)
        subprocess.run([FF, "-v", "error", "-y", "-i", a, "-ar", "44100", "-c:a", "aac", "-b:a", "32k", b], check=True)
        subprocess.run([FF, "-v", "error", "-y", "-i", b, "-ar", "16000", "-ac", "1", c], check=True)
        y = sf.read(c, dtype="float32")[0]
    r = chon(y)
    assert r["h"] == "aac44", r
    z = np.concatenate([y[:4 * 16000], y[int(4.37 * 16000):]])              # xoa 0,37 s o giay 4
    ts, s = quet(z, "aac44")
    near = s[np.abs(ts - 4.0) <= 0.3].max(); far = s[np.abs(ts - 4.0) >= 2.0].max()
    assert near > far + 1.0, (near, far)
    print(f"e1_luoi_aac selftest dat (s tai moi {near:.2f} > noi khac {far:.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["chay", "selftest"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    run(a.jobs) if a.buoc == "chay" else selftest()
