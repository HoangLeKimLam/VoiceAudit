# -*- coding: utf-8 -*-
"""06/12 A2S2 (lanes/P4/moi_0612/BAO_A2S2.md): MULCQG_DU + cong «trong loi» ban 2. Cong dat tai BUOC NHAY LUOI tau (khong tai dinh H6) va do bang
DO HUU THANH hai phia tau (khong phu thuoc dai dong). Mot tham so rho.
  dinh_vi(rs, t) -> tau      : gia thuyet codec thang = max z trong t +- 0,5 s (nhu zloc); tau = argmax z cua no trong t +- WS, tai tam khung (j + 1) hop
  huu_thanh(wav, tau) -> m   : min qua hai phia [tau - W, tau - G] / [tau + G, tau + W] cua max tuan_hoan cac khung 30 ms (buoc 10 ms) nam tron trong phia
  trong_loi2(wav, tau, rho)  : huu_thanh >= rho
  tang_s2(...)               : = a2s.tang_s, cong moi thay cong nang luong; rho None = tat cong (= MULCQG)
  chon | kiem | dung | dem | a1r --s S | bao --dem LOG | tt     (CAY VA_i8du, nhu a2s.py)"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys
import time

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "a2s"))
import a2s as A  # noqa: E402

CA, KHO, DT, S3, TOL = A.CA, A.KHO, A.DT, A.S3, A.TOL
CHON = os.path.join(CA, "n1206_a2s2", "chon.json")
RHOS = (0.3, 0.4, 0.5, 0.6, 0.7)            # DAT TRUOC
WS = 2.0                                     # cua so tim tau quanh dinh (s)
G_, W_ = 0.01, 0.10                          # moi phia: [tau - W, tau - G], [tau + G, tau + W]
FL, FH = 0.03, 0.01                          # khung 30 ms, buoc 10 ms
NG = "h6w6b2m3mulcqs2_{s}"; BND = "gt_p4_w6b2m3mulcqs2_{s}_ns005"


def dinh_vi(rs, t: float) -> float:
    """tau (s) cua buoc nhay luoi gan dinh t. rs = [{"hop", "z"}] (4 gia thuyet)."""
    def cat(r, w):
        h = r["hop"]; a = max(int((t - w) / h), 0)
        return np.asarray(r["z"], np.float32)[a: int((t + w) / h) + 1], a, h
    r = max(rs, key=lambda r: float(cat(r, 0.5)[0].max()) if len(cat(r, 0.5)[0]) else -1.0)
    z, a, h = cat(r, WS)
    return (a + int(np.argmax(z)) + 1) * h if len(z) else t       # z_cat: moc j tach khung < j - 2 / > j + 2; tam khung j = (j + 1) hop


def _doan(w, t0: float, t1: float):
    """(x mono float64, sr, giay bat dau) cua doan [t0, t1]; w = duong dan wav hoac mang mau 16 kHz."""
    if isinstance(w, str):
        f = sf.info(w); sr = f.samplerate; a = max(int(t0 * sr), 0); b = min(int(t1 * sr), f.frames)
        x = sf.read(w, start=a, stop=max(a, b), dtype="float64", always_2d=True)[0].mean(1)
    else:
        sr = 16000; a = max(int(t0 * sr), 0); x = np.asarray(w[a: max(int(t1 * sr), a)], np.float64)
    return x, sr, a / sr


def tuan_hoan(f: np.ndarray, sr: int) -> float:
    """max NCCF tai dinh cuc bo theo tre, tre 1/400 .. 1/60 s (60-400 Hz); khung lang so -> 0."""
    f = f - f.mean(); L = len(f); k0, k1 = int(sr / 400), int(sr / 60)
    num = np.correlate(f, f, "full")[L - 1:]; c = np.concatenate([[0.0], np.cumsum(f * f)])
    k = np.arange(k0 - 1, min(k1 + 2, L))
    r = num[k] / np.sqrt(c[L - k] * (c[L] - c[k]) + 1e-20)
    pk = (r[1:-1] >= r[:-2]) & (r[1:-1] >= r[2:])
    return float(r[1:-1][pk].max()) if pk.any() else 0.0


def huu_thanh(w, tau: float) -> float:
    """min(phia trai, phia phai) cua max tuan_hoan cac khung nam tron trong phia; phia khong co khung (mep tep) = -1. Khong loc (loc thong dai rung chuong vao lang)."""
    x, sr, t0 = _doan(w, tau - W_ - 0.01, tau + W_ + 0.01); n = int(round(FL * sr)); m = int(round((W_ - G_ - FL) / FH)) + 1

    def phia(a):
        v = [tuan_hoan(x[i: i + n], sr) for i in (int(round((a + j * FH - t0) * sr)) for j in range(m)) if i >= 0 and i + n <= len(x)]
        return max(v) if v else -1.0
    return min(phia(tau - W_), phia(tau + G_))


def trong_loi2(w, tau: float, rho: float) -> bool:
    return huu_thanh(w, tau) >= rho


def tang_s2(CB, c0, D, rs, z0_, pg, tg, n, wav, rho) -> np.ndarray:
    """= a2s.tang_s (luoi_tt.tang + cong), cong moi: dinh co add > 0 ma buoc nhay luoi gan nhat KHONG trong loi thi khong cong. rho None = tat cong."""
    c = c0.copy(); T = len(c)
    for t in sorted(set(int(x) for x in D)):
        lo, hi = max(t - 2, 0), min(t + 3, T)
        if lo >= hi:
            continue
        d = lo + int(np.argmax(c0[lo:hi])); add = max(0.0, CB.zloc(rs, d * DT - 0.5, d * DT + 0.5) - z0_); n["ung"] += 1
        if pg is not None and pg[max(d - int(0.5 / DT), 0): d + int(0.5 / DT) + 1].max() >= tg:
            n["bo_ghep"] += 1; continue
        if rho is not None and add > 0 and c0[d] > 0 and not trong_loi2(wav, dinh_vi(rs, d * DT), rho):
            n["bo_lang"] += 1; continue
        n["cong"] += CB.cong(c0, c, d, add, A.lg)
    return c


def rho_fold() -> dict:
    return {int(k): float(v) for k, v in json.load(open(CHON))["rho"].items()}


def _q(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def chon(a) -> None:
    from experts.P4 import common as C
    LD, CB, S, U, Z, items = A.nen(); print(f"Z0 theo fold: {Z}", flush=True)
    units, that, eN = [], [], []                 # units: (fold, [m cac dinh khop]); that: m dinh tep that; eN: |tau - moc| dinh natvi khop moi
    tg, am = 0.0, {}
    for s in S3:
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); PG, TG = LD.nguong_ghep(s)
        for i, r in S.items():
            if i not in o or i not in U:
                continue
            xs = C.joints2(items[i]["meta"])[1]
            if not items[i]["real"] and not xs:
                continue
            c0 = np.asarray(o[i], np.float32)[:, 1]; T = len(c0); P = []
            for t in sorted(set(U[i])):
                lo, hi = max(t - 2, 0), min(t + 3, T)
                if lo >= hi:
                    continue
                d = lo + int(np.argmax(c0[lo:hi]))
                if CB.zloc(r, d * DT - 0.5, d * DT + 0.5) - Z[CB.FOLD[i]] <= 0 or c0[d] <= 0:
                    continue
                if i in PG and PG[i][max(d - 25, 0): d + 26].max() >= TG[i]:
                    continue
                P.append(d * DT)
            if not P:
                continue
            t0 = time.time(); tau = [dinh_vi(r, p) for p in P]; m = [huu_thanh(items[i]["wav"], x) for x in tau]; tg += time.time() - t0
            am[i] = len(r[0]["z"]) * r[0]["hop"]; f = CB.FOLD[i]
            if items[i]["real"]:
                that += [(f, v) for v in m]
            for x in xs:
                k = [j for j, p in enumerate(P) if abs(p - x) <= TOL]
                if k:
                    units.append((f, [m[j] for j in k])); eN += [abs(tau[j] - x) for j in k]
    print(f"natvi: {len(units)} don vi, {len(that)} dinh tep that; dinh_vi + huu_thanh {tg:.1f} s tren {sum(am.values()):.0f} s am (3 nen)", flush=True)
    R, Zr = json.load(open(A.RLJ)), pickle.load(open(A.RLZ, "rb")); neg, lech = [], []
    for r in R:
        rs = [{"hop": h, "z": z} for _, _, h, z in Zr[r["id"]]]
        ng = "p4_hoc_am_mien" if r["id"].startswith("p4hm") else ("natvi" if r["vi"] else "naten")
        for dl in (0.0, -1.0, -0.5, 0.5, 1.0):
            c = r["tc"] + dl
            if CB.zloc(rs, c - 0.5, c + 0.5) - Z[r["fold"]] <= 0:
                continue
            tau = dinh_vi(rs, c); m = huu_thanh(r["wav"], tau)
            (neg if dl == 0 else lech).append((r["fold"], ng, m, tau - r["tc"], dl))
    Rf, L = {}, ["## Chọn ρ (tự sinh, `a2s2.py chon`)", "", f"Đơn vị natvi = (nền, mối xoá) có ≥ 1 đỉnh được cộng lưới trong ±{TOL} s: {len(units)}. "
                 f"Chỗ nối rút lặng được cộng (z ±0,5 s quanh chỗ nối > Z0): {len(neg)} / {len(R)}.", "",
                 "| fold k (ρ chọn bằng fold khác) | " + " | ".join(f"ρ={x}: giữ mối / chặn rút lặng" for x in RHOS) + " | ρ chọn |", "|---" * (len(RHOS) + 2) + "|"]
    giu1 = lambda ms, x: any(v >= x for v in ms)  # noqa: E731
    for k in range(5):
        uk, nk = [u for f, u in units if f != k], [m for f, _, m, _, _ in neg if f != k]
        giu = [float(np.mean([giu1(u, x) for u in uk])) for x in RHOS]; chan = [sum(m < x for m in nk) for x in RHOS]
        ok = [j for j in range(len(RHOS)) if giu[j] >= 0.98]
        Rf[k] = RHOS[max(ok, key=lambda j: (chan[j], -RHOS[j]))] if ok else RHOS[0]
        L.append(f"| {k} | " + " | ".join(f"{giu[j]:.3f} / {chan[j]}" for j in range(len(RHOS))) + f" | {Rf[k]}{'' if ok else ' (KHÔNG ρ nào giữ ≥ 98 % — CẢNH BÁO)'} |")
    L += ["", "Toàn bộ theo ρ (báo, không dùng để chọn):", "", "| ρ | mối natvi giữ | chỗ nối rút lặng bị chặn: tất cả | p4_hoc_am_mien | natvi (vi) | naten | đỉnh tệp thật natvi bị chặn |",
          "|---|---|---|---|---|---|---|"]
    for x in RHOS:
        g = lambda q: f"{sum(m < x for _, n_, m, _, _ in neg if q in (None, n_))} / {sum(q in (None, n_) for _, n_, _, _, _ in neg)}"  # noqa: E731
        L.append(f"| {x} | {np.mean([giu1(u, x) for _, u in units]):.3f} ({sum(giu1(u, x) for _, u in units)} / {len(units)}) | {g(None)} | {g('p4_hoc_am_mien')} | "
                 f"{g('natvi')} | {g('naten')} | {sum(m < x for _, m in that)} / {len(that)} |")
    vi = [(f, m) for f, n_, m, _, _ in neg if n_ == "natvi"]; nb = sum(m < Rf[f] for f, m in vi); ty = nb / max(len(vi), 1); qua = ty >= 0.70
    L += ["", f"ρ theo fold: {Rf}", "", f"**Cổng định giá (đặt trước): chặn ≥ 70 % chỗ nối rút lặng TIẾNG VIỆT được cộng lưới ở ρ đã chọn (theo fold): "
          f"{nb} / {len(vi)} = {100 * ty:.1f} % ⇒ {'QUA' if qua else 'TRƯỢT'}** (bản năng lượng A2S: 48 / 311 = 15 %)", ""]
    for nguon in ("p4_hoc_am_mien", "natvi", "naten"):
        v = [(f, m) for f, n_, m, _, _ in neg if n_ == nguon]
        L.append(f"- {nguon} ở ρ đã chọn: chặn {sum(m < Rf[f] for f, m in v)} / {len(v)}")
    L += ["", "### Sai số định vị τ̂ (ms; |τ̂ − vị trí thật|)", "", "| tập | n | trung vị | p75 | p90 | ≤ 50 ms | ≤ 100 ms | ≤ 250 ms |", "|---|---|---|---|---|---|---|---|"]
    for ten, e in [("rút lặng " + q, [abs(t) for _, n_, _, t, _ in neg if n_ == q]) for q in ("p4_hoc_am_mien", "natvi", "naten")] + [("mối xoá natvi (đỉnh khớp)", eN)]:
        e = 1000 * np.asarray(e, float)
        L.append(f"| {ten} | {len(e)} | {_q(e, 50):.0f} | {_q(e, 75):.0f} | {_q(e, 90):.0f} | {np.mean(e <= 50):.2f} | {np.mean(e <= 100):.2f} | {np.mean(e <= 250):.2f} |")
    L += ["", "### Độ nhạy (KHÔNG đặt trước, không dùng để chọn): tâm tìm kiếm lệch δ khỏi chỗ nối rút lặng (giả lập đỉnh H6 cách chỗ cắt)", "",
          "| δ (s) | nguồn | n được cộng | trung vị |τ̂ − tc| ms | τ̂ ≤ 100 ms | bị chặn ở ρ đã chọn |", "|---|---|---|---|---|---|"]
    for dl in (-1.0, -0.5, 0.5, 1.0):
        for q in ("natvi", "p4_hoc_am_mien", "naten"):
            v = [(f, m, abs(t)) for f, n_, m, t, d_ in lech if d_ == dl and n_ == q]
            if v:
                e = 1000 * np.asarray([t for _, _, t in v])
                L.append(f"| {dl:+.1f} | {q} | {len(v)} | {_q(e, 50):.0f} | {np.mean(e <= 100):.2f} | {sum(m < Rf[f] for f, m, _ in v)} / {len(v)} |")
    L += ["", f"Chi phí: dinh_vi + huu_thanh trên natvi {tg:.1f} s cho {sum(am.values()):.0f} s âm (3 nền gộp, chỉ đỉnh được cộng) ⇒ RTF thêm ≈ {tg / max(sum(am.values()), 1):.5f} (1 luồng, máy tải)."]
    os.makedirs(os.path.dirname(CHON), exist_ok=True)
    json.dump({"rho": Rf, "RHOS": RHOS, "vi_chan": nb, "vi_n": len(vi), "qua": bool(qua), "WS": WS, "W": W_, "G": G_}, open(CHON, "w"))
    print("\n".join(L), flush=True)


def dung_mot(s, ctx, Rf) -> tuple:
    from experts.P4 import common as C
    LD, CB, S, U, Z, items = ctx
    o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); out = dict(o); n = collections.Counter(); PG, TG = LD.nguong_ghep(s)
    for i, r in S.items():
        if i not in o or i not in U:
            continue
        f = CB.FOLD[i]; sc = np.asarray(o[i], np.float32).copy()
        sc[:, 1] = tang_s2(CB, sc[:, 1].copy(), U[i], r, Z[f], PG.get(i), TG.get(i), n, items[i]["wav"], Rf[f] if Rf else None); out[i] = sc.astype(np.float16)
    return out, n


def kiem(a) -> None:
    from experts.P4 import common as C
    out, n = dung_mot("vft4v", A.nen(), None); ref = pickle.load(open(os.path.join(C.OOF_DIR, "h6w6b2m3mulcqg_vft4v.pkl"), "rb"))
    lech = [i for i in ref if i in out and not np.array_equal(np.asarray(out[i], np.float16), np.asarray(ref[i], np.float16))]
    print(f"kiem rho None vs h6w6b2m3mulcqg_vft4v: {dict(n)}; tep lech {len(lech)} / {len(ref)} {lech[:5]}", flush=True)
    sys.exit(1 if lech else 0)


def dung(a) -> None:
    from experts.P4 import common as C
    ctx, Rf = A.nen(), rho_fold(); print(f"rho theo fold: {Rf}", flush=True)
    for s in S3:
        out, n = dung_mot(s, ctx, Rf); print(f"{NG.format(s=s)}: {dict(n)} -> {C.save_oof(NG.format(s=s), out)}", flush=True)


A.ARM["MULCQS_DU"] = (BND, "mulcqs2")           # a2s.dem / a2s.bao: nhanh thu 3 = ban nay (nhan "MULCQS_DU" doi thanh MULCQS2_DU bang sed trong job)


def dem(a) -> None:
    A.dem(a)


def bao(a) -> None:
    A.bao(a)


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    gmh.bnd = lambda s: BND.format(s=s); gmh.CD = os.path.join(gmh.CD, "mulcqs2")
    print("A1R ->", GH.hoc(BND.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def tt(a) -> None:
    """= a2s.tt, tang_s -> tang_s2, nat = h6w6b2m3mulcqs2_vft4v."""
    sys.path.insert(0, os.environ["A2S_DU"])
    import du
    for k, v in du.ENV.items():
        os.environ.setdefault(k, v)
    import bao_kv as B
    import luoi_tt as LT
    import tt as T_
    goc = B.tt.oof; nat = NG.format(s="vft4v")
    B.tt.oof = lambda n_: goc(nat if n_ == "h6w6b2m3_vft4v" else n_)
    CB, _, _, Z = LT.z0(); Rf = rho_fold(); print(f"Z0 theo fold: {Z}; rho theo fold: {Rf}", flush=True); d0 = B.bo_diem

    def bo_diem(ban, bo):
        P = d0(ban, bo)
        if ban != "FBG_FTBE" or not P:
            return P
        G, R, tb, th = LT.nap(bo), T_.gop_bo(bo), T_.tep_bo(bo), B.muc_nat("FBGE_FTBE")[0]; n = collections.Counter()
        for i, sc in P.items():
            if str(tb[i][1].get("lang", ""))[:2] != "vi":
                continue
            if i not in G or R[i].get("h6") is None:
                n["vi_thieu_luoi_h6"] += 1; continue
            f = tb[i][2]
            sc[:, 1] = tang_s2(CB, sc[:, 1].copy(), R[i]["h6"]["D"], G[i], Z[f], sc[:, 0].copy(), th[("vi", f)][0], n, tb[i][0], Rf[f])
        print(f"  luoi {bo}: {dict(n)}", flush=True)
        return P
    B.bo_diem = bo_diem
    du.tt_(argparse.Namespace(ten=a.ten, md=a.md, cu=False, ghep="h"))


def _tu_kiem() -> None:
    sr = 16000; rng = np.random.default_rng(0); t = np.arange(int(0.5 * sr)) / sr
    loi = lambda: sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 6)) * 0.3 + rng.normal(0, 0.02, len(t))  # noqa: E731
    x = np.concatenate([loi(), rng.normal(0, 0.003, int(0.3 * sr)), loi()])          # loi 0-0,5 | lang 0,5-0,8 | loi 0,8-1,3
    assert tuan_hoan(np.sin(2 * np.pi * 150 * t[:480]), sr) > 0.95 and tuan_hoan(rng.normal(0, 1, 480), sr) < 0.5
    assert huu_thanh(x, 0.25) > 0.9 and trong_loi2(x, 1.05, 0.7)                       # giua loi
    assert huu_thanh(x, 0.65) < 0.5                                                     # giua lang
    assert huu_thanh(x, 0.52) < 0.5                                                     # vua vao lang: phia phai lang
    assert huu_thanh(x, 0.0) == -1.0                                                    # mep tep: phia trai rong
    z1 = np.zeros(200, np.float32); z1[100] = 9; z2 = np.zeros(200, np.float32); z2[70] = 5; z2[20] = 20
    rs = [{"hop": 0.012, "z": z1}, {"hop": 0.02, "z": z2}]
    assert abs(dinh_vi(rs, 1.2) - 101 * 0.012) < 1e-9                                  # +-0,5 s: gia thuyet 1 = 9 > 5 -> tau o dinh z1
    assert abs(dinh_vi(rs, 0.6) - 21 * 0.02) < 1e-9                                    # +-0,5 s: gia thuyet 2 = 20 -> tim +-2 s, tau o dinh 20
    print("tu_kiem ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["chon", "kiem", "dung", "dem", "a1r", "bao", "tt", "tu_kiem"])
    ap.add_argument("--s", default="vft4v"); ap.add_argument("--dem"); ap.add_argument("--ten", default="mulcqs2_du"); ap.add_argument("--md")
    a = ap.parse_args()
    if a.cmd == "tu_kiem":
        _tu_kiem()
    else:
        globals()[a.cmd](a)
