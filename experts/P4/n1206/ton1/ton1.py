# -*- coding: utf-8 -*-
"""06/12 luong TON1 (lanes/P4/moi_0612/BAO_TON1.md): gian doan PHA cua vach pho nen on dinh (u dien, tieng thiet bi) tai cho cat. CPU, numpy / scipy.
  thu                     : smoke 1 tep + tu kiem (vach gia tao duoc tim ra, cat gia tao nhay z)
  trich --shard j --nshard m : moi tep natvi goc khong VSS (that + sua co xoa / ghep, nhu luoi_moi.ds) + tep that naten goc
                            -> cache/n1206_ton1/s{j}of{m}.pkl {id: {src, set, real, kind, fold, dur, vach [(f, M dB)], hop, z f16}}
                            tep sua chi trich, KHONG mo truoc khi qua T1 + T2 (doc qua «moi» o buoc 3).
                            Tep that vi co vach: them ban tu tao (noi thang / crossfade / chuoi ky a3r + doi chung) -> sim_s{j}of{m}.pkl
  phu                     : T1 (do phu) + T2 (vet cat tu tao)  -> stdout markdown
  moi                     : T3 (CHAY TRONG CAY VA_i8du: trang thai bat / sot MULCQG_DU A2X + A1R, 3 nen)"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import pickle
import sys
import time
import zlib

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1206_ton1")
SR = 16000
# --- tham so DAT TRUOC (BAO_TON1.md muc 1) ---
NW, NH = 2 * SR, SR // 2          # pho phat hien: Hann 2 s (bin 0,5 Hz), buoc 0,5 s
F_LO, F_HI, F_VI = 40.0, 7800.0, 1000.0
PRO, HEP, CO, CO_DB, ON = 10.0, 10.0, 0.7, 6.0, 0.2   # (c) trung vi do troi >= 10 dB; (a) +-2 Hz thap hon dinh >= 10 dB; (b) >= 70 % khung troi >= 6 dB, lech chuan tan so <= 0,2 Hz
BIEN, CHUAN = 3.0, True        # (a') lech chuan muc vach (dB) qua cac khung co mat <= 3 dB; z moi vach chia theo q25 cua chinh no (chi ha, khong nang)
NMAX = 8                            # toi da 8 vach / tep (troi nhat)
LB, HOP, W, CTX = 3200, 1600, 1.0, 3.0   # khoi pha 0,2 s Hann, buoc 0,1 s; cua so trai / phai 1 s; cua so uoc troi tan so +-3 s
NB_LO, NB_HI = 15.0, 40.0           # nhieu = TB |X|^2 cac bin cach vach 15-40 Hz (cung khoi)


def pho(x: np.ndarray):
    if len(x) < NW:
        return None
    fr = swv(x, NW)[::NH] * np.hanning(NW)
    return 10 * np.log10(np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-20)


def vach(x: np.ndarray) -> list:
    """[(f Hz, M dB)] vach hep on dinh (40-7800 Hz), troi nhat truoc, toi da NMAX."""
    P = pho(x)
    if P is None:
        return []
    k1 = int(F_HI / 0.5) + 30; P = P[:, :k1]
    Pm = np.median(P, 0); M = Pm - median_filter(Pm, size=41, mode="nearest"); f = np.arange(k1) * 0.5   # do troi cua pho trung vi qua khung
    ok = (f >= F_LO) & (f <= F_HI) & (M >= PRO) & (M == maximum_filter1d(M, 9))
    out = []
    for k in np.where(ok)[0]:
        if max(M[k - 4], M[k + 4]) > M[k] - HEP:
            continue
        seg = P[:, k - 2:k + 3] - np.median(P[:, k - 20:k + 21], 1, keepdims=True); co = seg.max(1) >= CO_DB   # do troi tung khung (nen = trung vi +-10 Hz)
        if co.mean() < CO:
            continue
        j = np.clip(seg.argmax(1), 1, 3); a, b, c = (seg[np.arange(len(seg)), j + d] for d in (-1, 0, 1))
        fp = (k - 2 + j + 0.5 * (a - c) / np.where(a - 2 * b + c == 0, -1e-9, a - 2 * b + c)) * 0.5
        if np.std(fp[co]) > ON or (BIEN is not None and np.std(P[co, k - 2:k + 3].max(1)) > BIEN):
            continue
        out.append((float(np.median(fp[co])), float(M[k])))
    return sorted(out, key=lambda v: -v[1])[:NMAX]


def z_vach(x: np.ndarray, vs: list) -> np.ndarray:
    """z(t) tai t = k * 0,1 s: moi vach -> |goc(R conj L)| / sigma (L, R = pha khoi trai / phai ngoai suy toi t, trong so 1 / nhieu);
    gop cac vach: chi2 (bac = so vach) -> z chuan (1 phia)."""
    nb = (len(x) - LB) // HOP + 1
    if nb < 1 or not vs:
        return np.zeros(max(nb, 0) + 1, np.float32)
    B = swv(x, LB)[::HOP][:nb] * np.hanning(LB); F = np.abs(np.fft.rfft(B, axis=1)) ** 2; fb = np.fft.rfftfreq(LB, 1 / SR)
    n0 = np.arange(nb) * HOP; tb = (n0 + LB / 2) / SR; K = np.arange(nb + 1); t = K * HOP / SR
    S = np.zeros(nb + 1); nv = 0
    for f, _ in vs:
        c = (B @ np.exp(-2j * np.pi * f * np.arange(LB) / SR)) * np.exp(-2j * np.pi * f * n0 / SR)
        d = np.abs(np.abs(fb - f)); N = F[:, (d >= NB_LO) & (d <= NB_HI)].mean(1) + 1e-20; w = 1 / N
        pr = np.zeros(nb, complex); pr[:nb - 2] = c[2:] * np.conj(c[:-2]) * w[2:] * w[:-2]
        cp = np.concatenate([[0], np.cumsum(pr)])
        zl = np.zeros(nb + 1)
        for k in K:
            a0, a1 = max(k - int(CTX * 10), 0), min(k + int(CTX * 10) - 2, nb)          # cap (b, b+2), b in [a0, a1)
            e0, e1 = max(k - 3, a0), min(k, a1)
            sp = cp[a1] - cp[a0] - (cp[e1] - cp[e0] if e1 > e0 else 0)
            rho = np.angle(sp) / 2 if abs(sp) > 0 else 0.0
            l0, l1, r0, r1 = max(k - 10, 0), k - 1, k, min(k + 9, nb)
            if l1 - l0 < 4 or r1 - r0 < 4:
                continue
            ph = np.exp(1j * rho * (t[k] - tb) * SR / HOP)
            sl, sr_ = w[l0:l1].sum(), w[r0:r1].sum()
            Lm = (w[l0:l1] * c[l0:l1] * ph[l0:l1]).sum() / sl; Rm = (w[r0:r1] * c[r0:r1] * ph[r0:r1]).sum() / sr_
            s2 = 1 / (2 * sl * abs(Lm) ** 2 + 1e-30) + 1 / (2 * sr_ * abs(Rm) ** 2 + 1e-30)
            zl[k] = abs(np.angle(Rm * np.conj(Lm))) / np.sqrt(s2)
        if CHUAN:
            q = np.quantile(zl[zl > 0], 0.25) if (zl > 0).any() else 0.0; zl *= 0.3186 / max(q, 0.3186)
        S += zl ** 2; nv += 1
    lp = chi2.logsf(S, nv); z = np.where(np.isfinite(lp), np.sqrt(np.maximum(-2 * lp, 0)), np.sqrt(S)); z[S == 0] = 0     # z ~ sqrt(-2 ln p) (p qua nho: ~ sqrt(S)), khong bao hoa
    return z.astype(np.float32)


def ds() -> list:
    """[(id, wav, src, set, real, kind, fold)]: natvi goc khong VSS (that + sua co xoa / ghep, = luoi_moi.ds) + naten goc tep THAT."""
    from experts.P4 import common as C
    it = C.items_nat(); out = []
    for i in sorted(it):
        m = it[i]; s = str(m["meta"].get("source"))
        if m["cfg"] != "goc" or not m.get("wav") or s == "vss" or m["set"] not in ("v6natvi", "v6naten"):
            continue
        g, x = C.joints2(m["meta"])
        if m["real"] or (m["set"] == "v6natvi" and (g or x)):
            out.append((i, m["wav"], s, m["set"], bool(m["real"]), m["kind"], m.get("fold")))
    return out


def mot(x: np.ndarray) -> dict:
    vs = vach(x); return {"vach": vs, "hop": HOP / SR, "z": z_vach(x, vs).astype(np.float16)}


def noi(x: np.ndarray, rng, fade_ms: float) -> tuple:
    """cat 1 doan 0,3-1,2 s o vi tri ngau nhien 25-65 % (KHONG chon diem lang / qua 0); fade 0 = noi thang, > 0 = crossfade tuyen tinh."""
    A = int(rng.uniform(0.25, 0.65) * len(x)); Bm = A + int(rng.uniform(0.3, 1.2) * SR); Lf = int(fade_ms * 16)
    if Bm + Lf >= len(x) - SR:
        return None
    if Lf == 0:
        return np.concatenate([x[:A], x[Bm:]]), A / SR
    ra = np.linspace(1, 0, Lf); return np.concatenate([x[:A - Lf], x[A - Lf:A] * ra + x[Bm:Bm + Lf] * (1 - ra), x[Bm + Lf:]]), (A - Lf / 2) / SR


def trich(a) -> None:
    import soundfile as sf
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1206", "a3r")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1205", "luoi_codec"))
    import a3r
    os.makedirs(CD, exist_ok=True); D = [v for j, v in enumerate(ds()) if j % a.nshard == a.shard]; out, sim, t0 = {}, [], time.time()
    for j, (i, w, s, st, real, kind, fold) in enumerate(D):
        x, sr = sf.read(w, dtype="float64"); assert sr == SR, (i, sr)
        x = x.mean(1) if x.ndim > 1 else x
        r = mot(x); r.update(src=s, set=st, real=real, kind=kind, fold=fold, dur=len(x) / SR); out[i] = r
        if real and st == "v6natvi" and r["vach"]:
            rng = np.random.default_rng(zlib.crc32(i.encode()))
            for loai, fd in (("noi_thang", 0.0), ("crossfade", float(rng.choice([20.0, 30.0, 50.0])))):
                v = noi(x, rng, fd)
                if v is not None:
                    sim.append(dict(id=i, src=s, fold=fold, loai=loai, fade=fd, moc=v[1], **mot(v[0])))
            kieu = str(rng.choice(a3r.TAY)); y, moc, fd = a3r.cat(x, rng); n0 = a3r.room_tone(len(x), rng)
            sim.append(dict(id=i, src=s, fold=fold, loai="ky", tay=kieu, fade=fd, moc=moc, **mot(a3r.tay(y + n0[:len(y)], kieu))))
            sim.append(dict(id=i, src=s, fold=fold, loai="doi", tay=kieu, **mot(a3r.tay(x + n0, kieu))))
        if j % 100 == 0:
            print(f"  {j}/{len(D)} tep, {len(sim)} ban sim, {time.time() - t0:.0f} s", flush=True)
    for ten, v in (("s", out), ("sim_s", sim)):
        p = os.path.join(CD, f"{ten}{a.shard}of{a.nshard}.pkl"); pickle.dump(v, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich {a.shard}/{a.nshard}: {len(D)} tep, {len(sim)} sim, {time.time() - t0:.0f} s", flush=True)


def nap(ten: str):
    ps = sorted(glob.glob(os.path.join(CD, f"{ten}[0-9]*of4.pkl")))
    if ten == "s":
        S = {}
        for p in ps:
            S.update(pickle.load(open(p, "rb")))
        return S
    return [r for p in ps for r in pickle.load(open(p, "rb"))]


def zmax(r: dict, t0: float | None = None, t1: float | None = None) -> float:
    z = np.asarray(r["z"], np.float32)
    if t0 is not None:
        z = z[max(int(t0 / r["hop"]), 0): int(t1 / r["hop"]) + 1]
    return float(z.max()) if len(z) else 0.0


def nguong(S: dict) -> tuple:
    """(nguong 0,5 % «higher» tren z max moi tep THAT vi natvi goc khong VSS (gop fold), mang z max)."""
    zt = np.array([zmax(r) for r in S.values() if r["real"] and r["set"] == "v6natvi"])
    return float(np.quantile(zt, 0.995, method="higher")), zt


def phu(a) -> None:
    S = {i: r for i, r in nap("s").items() if r["real"]}; th, zt = nguong(S)
    L = ["## T1 — độ phủ vạch (tệp thật gốc, không VSS)", "", "| bộ | nguồn | tệp | dài TB (s) | ≥ 1 vạch 40–1 000 Hz | ≥ 1 vạch 1–7,8 kHz | ≥ 1 vạch bất kỳ | số vạch TB (tệp có vạch) | z max: p50 / p99 / max (tệp có vạch) |", "|---|---|---|---|---|---|---|---|---|"]
    t1 = None
    for st in ("v6natvi", "v6naten"):
        R = [r for r in S.values() if r["set"] == st]
        for s in sorted({r["src"] for r in R}) + ["TẤT CẢ"]:
            v = [r for r in R if s in (r["src"], "TẤT CẢ")]
            lo = np.array([any(f <= F_VI for f, _ in r["vach"]) for r in v]); hi = np.array([any(f > F_VI for f, _ in r["vach"]) for r in v]); an = lo | hi
            zz = np.array([zmax(r) for r in v if r["vach"]]) if an.any() else np.zeros(1)
            L.append(f"| {st} | {s} | {len(v)} | {np.mean([r['dur'] for r in v]):.1f} | {lo.mean():.1%} ({lo.sum()}) | {hi.mean():.1%} ({hi.sum()}) | {an.mean():.1%} ({an.sum()}) | "
                     f"{np.mean([len(r['vach']) for r in v if r['vach']]) if an.any() else 0:.2f} | {np.median(zz):.2f} / {np.quantile(zz, .99):.2f} / {zz.max():.2f} |")
            if st == "v6natvi" and s == "TẤT CẢ":
                t1 = lo.mean()
    L += ["", f"**Cổng T1 (vi, ≥ 1 vạch 40–1 000 Hz) = {t1:.1%} ⇒ {'QUA' if t1 >= 0.15 else 'TRƯỢT'}** (cần ≥ 15 %)", ""]
    for st in ("v6natvi", "v6naten"):
        fs = collections.Counter(int(round(f)) for r in S.values() if r["set"] == st for f, _ in r["vach"])
        L.append(f"Tần số vạch hay gặp {st} (Hz làm tròn: số tệp): " + ", ".join(f"{f}: {n}" for f, n in fs.most_common(25)))
    fs = collections.Counter(min(int(round(f / 50.0)) * 50, 10 ** 6) for r in S.values() if r["set"] == "v6natvi" for f, _ in r["vach"] if abs(f / 50 - round(f / 50)) * 50 <= 1.0)
    L += ["", f"Vạch vi nằm trong ±1 Hz quanh bội 50 Hz: {sum(fs.values())} / {sum(len(r['vach']) for r in S.values() if r['set'] == 'v6natvi')}; "
          f"quanh bội 60 Hz: {sum(abs(f / 60 - round(f / 60)) * 60 <= 1.0 for r in S.values() if r['set'] == 'v6natvi' for f, _ in r['vach'])}", ""]
    L += [f"Ngưỡng z (0,5 % «higher», {len(zt)} tệp thật vi): **{th:.3f}**; tệp thật vi z max ≥ ngưỡng: {(zt >= th).sum()}; z max = 0 (không vạch): {(zt == 0).sum()}", ""]
    if t1 is None or t1 < 0.15:
        print("\n".join(L)); return
    sim = nap("sim_s"); L += ["## T2 — vết cắt tự tạo trên tệp thật vi có vạch", "", f"{len({r['id'] for r in sim})} tệp gốc có vạch được mô phỏng.", "",
                              "| kiểu | bản | còn vạch sau xử lý | bắt ±0,5 s (z ≥ ngưỡng) | z ±0,5 s: p50 / p90 | z max cả tệp ≥ ngưỡng |", "|---|---|---|---|---|---|"]
    kq = {}
    for lo_ in ("noi_thang", "crossfade", "ky", "doi"):
        v = [r for r in sim if r["loai"] == lo_]
        if not v:
            continue
        zm = np.array([zmax(r, r["moc"] - .5, r["moc"] + .5) for r in v]) if lo_ != "doi" else np.array([np.nan])
        fa = np.mean([zmax(r) >= th for r in v]); bat = np.mean(zm >= th) if lo_ != "doi" else np.nan; kq[lo_] = bat if lo_ != "doi" else fa
        L.append(f"| {lo_} | {len(v)} | {np.mean([bool(r['vach']) for r in v]):.1%} | {bat:.1%} | {np.nanmedian(zm):.2f} / {np.nanquantile(zm, .9):.2f} | {fa:.1%} |")
    for lo_ in ("ky", "doi"):
        for k in ("chuan_hoa", "aac_128", "aac_64", "mp3_96"):
            v = [r for r in sim if r["loai"] == lo_ and r.get("tay") == k]
            if v:
                L.append(f"| {lo_} / {k} | {len(v)} | {np.mean([bool(r['vach']) for r in v]):.1%} | "
                         + (f"{np.mean([zmax(r, r['moc'] - .5, r['moc'] + .5) >= th for r in v]):.1%}" if lo_ == "ky" else "–") + f" | | {np.mean([zmax(r) >= th for r in v]):.1%} |")
    for s in sorted({r["src"] for r in sim}):
        L.append(f"| nguồn {s}: nối thẳng / crossfade / kỹ bắt | | | " + " / ".join(
            f"{np.mean([zmax(r, r['moc'] - .5, r['moc'] + .5) >= th for r in sim if r['loai'] == k and r['src'] == s]):.1%}" for k in ("noi_thang", "crossfade", "ky")) + " | | |")
    g2 = kq.get("ky", 0) >= 0.5 and kq.get("crossfade", 0) >= 0.5 and kq.get("doi", 1) <= 0.02
    L += ["", f"**Cổng T2: kỹ {kq.get('ky', 0):.1%} (≥ 50 %), crossfade {kq.get('crossfade', 0):.1%} (≥ 50 %), đối chứng vượt ngưỡng {kq.get('doi', 1):.1%} (≤ 2 %) ⇒ {'QUA' if g2 else 'TRƯỢT'}**"]
    print("\n".join(L))


def thu(a) -> None:
    rng = np.random.default_rng(0); n = 8 * SR; tt = np.arange(n) / SR
    x = 0.003 * np.sin(2 * np.pi * 50.02 * tt + 1) + 0.002 * np.sin(2 * np.pi * 150.05 * tt) + 0.01 * rng.standard_normal(n)
    vs = vach(x); print("vach", vs); assert any(abs(f - 50) < 0.3 for f, _ in vs) and any(abs(f - 150) < 0.3 for f, _ in vs)
    z0 = z_vach(x, vs); y = np.concatenate([x[:4 * SR], x[4 * SR + 5011:]]); z1 = z_vach(y, vach(y))
    print("z sach max", z0.max(), "z cat max", z1.max(), "argmax t", z1.argmax() * HOP / SR)
    assert z1.max() > z0.max() and abs(z1.argmax() * HOP / SR - 4.0) <= 0.3
    import soundfile as sf
    D = ds(); t0 = time.time(); k = 0
    for i, w, s, st, real, kind, fold in D[::97][:12]:
        x, _ = sf.read(w, dtype="float64"); r = mot(x); k += 1
        print(i, s, real, f"{len(x) / SR:.1f}s", [(round(f, 2), round(m, 1)) for f, m in r["vach"]], f"zmax {zmax(r):.2f}")
    print(f"{k} tep {time.time() - t0:.1f} s")


def ctx_recs(bound: str):
    """= ky1.ctx_recs: (ctx, {id: record}) thuoc cuoi A2X + A1R, vi natvi goc khong VSS."""
    from experts.P4 import common as C
    from v6.boundary import fuse9 as F9, fusion as F
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = (); goc = KCD.ZA1_PKL
    KCD.ZA1_PKL = os.path.join(C.P4, "cache", f"giai_ma_hoc_{bound.replace('gt_p4_', '')}.pkl"); assert os.path.exists(KCD.ZA1_PKL), KCD.ZA1_PKL
    ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",)); u = wx.giai_ma("A2X")
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        u(); KCD.ZA1_PKL = goc
    return ctx, R


def moi(a) -> None:
    """T3: moi moi xoa vi natvi goc khong VSS (bo app_* — chi cfg goc), z vach max +-0,5 s quanh moc >= nguong; trang thai MULCQG_DU A2X + A1R theo 3 nen."""
    from v6.natural import req_check as RC
    S = nap("s"); th, zt = nguong(S); muc = lambda k: "ky" if k.endswith("_ky") else "vung" if k.endswith("_vung") else "da_thao_tac" if k.startswith("da_") else "thuong"  # noqa: E731
    g = collections.defaultdict(lambda: np.zeros(4)); n_seed = 0
    for s in ("vft4v", "vft4vs1", "vft4vs2"):
        ctx, R = ctx_recs(f"gt_p4_w6b2m3mulcqg_{s}_ns005"); n_seed += 1
        for i, r in S.items():
            if r["real"] or r["set"] != "v6natvi" or i not in ctx.items:
                continue
            rr = R.get(i)
            if rr is None or RC.constraint_reasons(rr) is not None or i in ctx.drop:
                continue
            m = ctx.items[i]; xs = [x for x in RC.live_rows(rr) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
            for e in m["meta"].get("edits") or []:
                if not RC.is_segment(e) or RC.edit_type(e) != "xoa":
                    continue
                j = RC.joint_of(e); hit = any(RC.seg_match(e, x, "xoa") for x in xs); l5 = zmax(r, j - .5, j + .5) >= th; fd = float(e.get("fade_ms") or 0)
                for k in ("TẤT CẢ", f"mức {muc(r['kind'])}", f"nguồn {r['src']}", f"fade {'≥ 20' if fd >= 20 else '< 20'} ms", f"tệp có vạch {bool(r['vach'])}",
                          f"mức {muc(r['kind'])} / có vạch {bool(r['vach'])}"):
                    g[k] += [1, hit, l5, (not hit) and l5]
    L = [f"## T3 — mối xoá vi thật (natvi gốc không VSS), ngưỡng {th:.3f} (= T1/T2), trạng thái MULCQG_DU A2X + A1R, TB {n_seed} nền", "",
         f"Tệp thật vi z max ≥ ngưỡng: {(zt >= th).sum()} / {len(zt)}", "", "| nhóm | mối (TB nền) | MULCQG_DU bắt | vạch ±0,5 s | vạch bắt trong số ĐANG SÓT |", "|---|---|---|---|---|"]
    for k, v in sorted(g.items()):
        v = v / n_seed; L.append(f"| {k} | {v[0]:.1f} | {v[1]:.1f} | {v[2]:.1f} | {v[3]:.1f} / {v[0] - v[1]:.1f} |")
    t, ky = g["TẤT CẢ"] / n_seed, g["mức ky"] / n_seed
    L += ["", f"**Cổng T3: bắt trong số đang sót {t[3]:.1f} (≥ 15), trong đó bậc kỹ {ky[3]:.1f} (≥ 5) ⇒ {'QUA' if t[3] >= 15 and ky[3] >= 5 else 'TRƯỢT'}**"]
    print("\n".join(L))


def nhay(a) -> None:
    """DO NHAY (KHONG dat truoc, KHONG duoc chon; sau khi T2 truot): buoc nao cua chuoi ky lam mat vach. Tep that vi co vach; ti le con >= 1 vach
    va do troi max con lai, theo: room tone muc ky / -10 dB / -20 dB (khong tay), tung kieu tay (khong room tone)."""
    import soundfile as sf
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1206", "a3r")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1205", "luoi_codec"))
    import a3r
    S = nap("s"); it = {d[0]: d[1] for d in ds()}; ids = [i for i, r in S.items() if r["real"] and r["set"] == "v6natvi" and r["vach"]]
    K = ("rt", "rt-10", "rt-20") + a3r.TAY; c = {k: [] for k in K}
    for j, i in enumerate(ids):
        x, _ = sf.read(it[i], dtype="float64"); rng = np.random.default_rng(zlib.crc32(i.encode())); n0 = a3r.room_tone(len(x), rng)
        for k in K:
            v = vach(x + n0 * {"rt": 1.0, "rt-10": 0.316, "rt-20": 0.1}[k] if k.startswith("rt") else a3r.tay(x, k)); c[k].append(max((M for _, M in v), default=0.0))
        if j % 20 == 0:
            print(f"  {j}/{len(ids)}", file=sys.stderr, flush=True)
    m0 = np.array([max(M for _, M in S[i]["vach"]) for i in ids])
    print(f"Độ nhạy (không đặt trước): {len(ids)} tệp thật vi có vạch; độ trội max gốc trung vị {np.median(m0):.1f} dB\n\n| xử lý | còn ≥ 1 vạch | độ trội max còn lại: trung vị |\n|---|---|---|")
    for k in K:
        v = np.array(c[k]); print(f"| {k} | {np.mean(v > 0):.1%} | {np.median(v):.1f} dB |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["thu", "trich", "phu", "moi", "nhay"]); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args(); {"thu": thu, "trich": trich, "phu": phu, "moi": moi, "nhay": nhay}[a.cmd](a)
