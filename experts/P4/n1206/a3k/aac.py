# -*- coding: utf-8 -*-
"""06/12 A3K «luoi codec cho nguon AAC»: luoi.ma_tran / luoi_gpu.ma_tran_gpu voi CUA SO doi duoc (sin / KBD alpha 4 / Vorbis) va tan so goc bat ky
(gom 16 kHz = khong lay mau lai). Thong ke z_cat GIU NGUYEN (luoi.z_cat). Chi dung tep THAT + vet cat TU TAO tren tep that (khong nhan moi sua).
  quet --lg vi|en --k K [--h H1,H2..]  : zg / z doi pha gia tren K tep that moi nguon AAC (vox | voxp) cho tung gia thuyet (rate, N, cua so)"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts/P4/n1205/luoi_codec"))
import luoi as L  # noqa: E402

NGUON = {"vi": ("v6natvi", "v6nat_", ("celeb", "vsasv", "vox")), "en": ("v6naten", "v6naten_", ("voxp",))}


def cua_so(loai: str, N: int) -> np.ndarray:
    """cua so dai 2N thoa Princen-Bradley."""
    if loai == "sin":
        return np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N))
    if loai == "kbd":                                             # AAC khoi dai: alpha 4
        from scipy.signal.windows import kaiser_bessel_derived
        return kaiser_bessel_derived(2 * N, np.pi * 4.0)
    if loai == "vorbis":
        return np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N)) ** 2)
    raise ValueError(loai)


def ma_tran(x: np.ndarray, rate: int, N: int, loai: str = "sin", f0: float = 3000.0, f1: float = 7500.0, nguong: float = -4.0) -> np.ndarray:
    """= luoi.ma_tran (CPU, fp64) voi cua so `loai`."""
    w = cua_so(loai, N); k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N)
    n = (len(x) - 3 * N) // N; q = np.zeros((N, max(n, 0)), np.float32)
    if n < 1:
        return q
    base = N * np.arange(n)[:, None] + np.arange(2 * N)[None]
    for o in range(N):
        q[o] = (np.abs(L.mdct_khung(x[base + o] * w)[:, k0:k1]) < 10.0 ** nguong).mean(1)
    return q


def ma_tran_gpu(x: np.ndarray, rate: int, N: int, loai: str = "sin", f0: float = 3000.0, f1: float = 7500.0, nguong: float = -4.0,
                lo: int = 32768, dev: str = "cuda") -> np.ndarray:
    """= luoi_gpu.ma_tran_gpu voi cua so `loai` (fp32, lo nho hon de VRAM thap)."""
    import torch
    k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N)
    n = (len(x) - 3 * N) // N
    if n < 1:
        return np.zeros((N, max(n, 0)), np.float32)
    nn = np.arange(2 * N)[:, None]; k = np.arange(k0, k1)[None]; w = cua_so(loai, N)[:, None]
    B = torch.from_numpy((np.sqrt(2 / N) * w * np.cos(np.pi / N * (nn + 0.5 + N / 2) * (k + 0.5))).astype(np.float32)).to(dev)
    xt = torch.from_numpy(x.astype(np.float32)).to(dev); S = N * n
    qf = torch.empty(S, device=dev); th = 10.0 ** nguong
    for a in range(0, S, lo):
        b = min(a + lo, S); F = xt[a:b + 2 * N - 1].unfold(0, 2 * N, 1)
        qf[a:b] = ((F @ B).abs() < th).float().mean(1)
    return qf.view(n, N).t().contiguous().cpu().numpy()


def z_cat_thieu(q: np.ndarray, m: int = 25, canh: int = 2) -> dict:
    """= luoi.z_cat, nhung khung KHONG co thong tin (MAD qua do lech ~0: khong he so ~0 o moi do lech — khoi ngan, lang, vung mat luoi) la «thieu du lieu»:
    khong tinh vao nT / nP / n cua zg; moi phia can >= m khung CO thong tin."""
    N, n = q.shape; out = {"z": np.zeros(n, np.float32), "oT": np.zeros(n, np.int16), "oP": np.zeros(n, np.int16), "o": 0, "zg": 0.0}
    if n < 2 * m + 2 * canh + 2:
        return out
    med = np.median(q, 0); mad = 1.4826 * np.median(np.abs(q - med), 0); ok = mad > 1e-6; u = np.where(ok, (q - med) / (mad + 1e-6), 0.0)
    C = np.concatenate([np.zeros((N, 1)), np.cumsum(u, 1, dtype=np.float64)], 1); V = np.concatenate([[0], np.cumsum(ok)]); tot = C[:, n]; nv = V[n]
    out["o"] = int(np.argmax(tot)); out["zg"] = float(tot.max() / np.sqrt(max(nv, 1)))
    ts = np.arange(m + canh, n - m - canh); nT = V[ts - canh]; nP = nv - V[ts + canh + 1]; ts = ts[(nT >= m) & (nP >= m)]
    if not len(ts):
        return out
    ST = C[:, ts - canh]; SP = tot[:, None] - C[:, ts + canh + 1]; nT = V[ts - canh]; nP = nv - V[ts + canh + 1]
    oT, oP = ST.argmax(0), SP.argmax(0); j = np.arange(len(ts))
    z1 = (ST[oT, j] - ST[oP, j]) / np.sqrt(2 * nT); z2 = (SP[oP, j] - SP[oT, j]) / np.sqrt(2 * nP)
    out["z"][ts] = np.minimum(z1, z2); out["oT"][ts] = oT; out["oP"][ts] = oP
    return out


BIEN = ("zc25", "th25", "zcs", "ths")                                 # z_cat / thieu du lieu x m 25 khung / m = 0,58 s


def bien_the(q: np.ndarray, rate: int, N: int, b: str) -> dict:
    m = 25 if b.endswith("25") else max(4, round(0.58 * rate / N))
    return (L.z_cat if b.startswith("zc") else z_cat_thieu)(q, m=m)


def q_of(x16: np.ndarray, h: tuple, dev: str) -> np.ndarray:
    rate, N, loai, f0, f1 = h; loai, F = (loai.split("@")[0], int(loai.split("@")[1])) if "@" in loai else (loai, N); xu = len_tan(x16, rate)
    mt = lambda w: ma_tran(xu, rate, N, w, f0, f1) if dev == "cpu" else ma_tran_gpu(xu, rate, N, w, f0, f1)  # noqa: E731
    q = np.maximum(mt("sin"), mt("kbd")) if loai == "sk" else mt(loai)          # sk: cua so AAC doi theo khung (sin / KBD) -> max tung o
    return q if F == N else q.reshape(N // F, F, q.shape[1]).max(0)


def cat_tt(a) -> None:
    """chi tep THAT + vet cat tu tao (khong nhan moi sua)."""
    import pickle
    import soundfile as sf
    nguon = "vox" if a.lg == "vi" else "voxp"; D = [x for x in ds(a.lg) if x[2] == nguon and x[4]]; HS = [hgt(h) for h in a.h.split(",")]
    R = {}; t0 = time.time()
    for k, (i, w, *_) in enumerate(D):
        if k % a.nshard != a.shard:
            continue
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000; n = len(x); rng = np.random.default_rng(k)       # vet cat tu tao: seed = so thu tu tep
        s0 = int(rng.uniform(0.2, 0.6) * n); dl = min(int(rng.uniform(0.2, 1.0) * sr), max(n - s0 - sr, 0)); y = np.concatenate([x[:s0], x[s0 + dl:]]); j = s0 / sr
        for h in HS:
            qx, qy = q_of(x, h, a.dev), q_of(y, h, a.dev); hop = h[1] / h[0]
            for b in BIEN:
                rx, ry = bien_the(qx, h[0], h[1], b), bien_the(qy, h[0], h[1], b)
                lo, hi = max(int((j - 0.5) / hop), 0), int((j + 0.5) / hop) + 1
                R[(i, hs(h), b)] = (rx["zg"], float(rx["z"].max()), float(ry["z"][lo:hi].max()) if hi > lo else 0.0, dl / sr)
        if k % 50 == 0:
            print(f"  {k}/{len(D)} tep, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(KHO, "experts/P4/cache/n1206_a3k", f"cat_{a.lg}_{a.tag}_s{a.shard}of{a.nshard}.pkl")
    pickle.dump({"R": R, "ids": [x[0] for k, x in enumerate(D) if k % a.nshard == a.shard], "h": [hs(h) for h in HS]}, open(p, "wb")); print(f"-> {p}", flush=True)


def trich(a) -> None:
    import pickle
    import soundfile as sf
    nguon = "vox" if a.lg == "vi" else "voxp"; h = hgt(a.h); D = [x for x in ds(a.lg, a.tat) if a.tat or x[2] == nguon]; out, t0, giay = {}, time.time(), 0.0
    for k, (i, w, *_) in enumerate(D):
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000; giay += len(x) / sr; r = bien_the(q_of(x, h, a.dev), h[0], h[1], a.b)
        out[i] = {"zg": r["zg"], "z": r["z"].astype(np.float16), "hop": h[1] / h[0], "rate": h[0], "N": h[1], "h": a.h, "b": a.b}
        if k % 200 == 0:
            print(f"  {k}/{len(D)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(KHO, "experts/P4/cache/n1206_a3k", f"trich_{a.lg}{'_tat' if a.tat else ''}{'' if a.tag == 'a' else '_' + a.tag}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich {a.lg} {a.h} {a.b}: {len(D)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s (RTF {(time.time() - t0) / max(giay, 1):.4f}) -> {p}", flush=True)


def dinh_gia(a) -> None:
    """= luoi_moi.danh_gia (bound gt_p4_ghep_xoa_v1_0412nm, nguong 0,5 % higher tren MOI tep that cua bo, +-0,5 s), chi thay z cua nguon AAC bang ban chot.
    vi: celeb / vsasv giu z cu (cache/n1205_luoi). In cong P1 / P2."""
    import collections
    import glob
    import pickle
    from experts.P4 import common as C
    from v6.boundary import fuse9 as F9, fusion as F
    from v6.natural import req_check as RC
    nguon = "vox" if a.lg == "vi" else "voxp"; S = {}
    if a.lg == "vi":
        for p in sorted(glob.glob(os.path.join(KHO, "experts/P4/cache/n1205_luoi/s*of*.pkl"))):
            S.update(pickle.load(open(p, "rb")))
    items = C.items_nat(); moi = pickle.load(open(a.pkl or os.path.join(KHO, "experts/P4/cache/n1206_a3k", f"trich_{a.lg}.pkl"), "rb"))
    moi = {i: r for i, r in moi.items() if items[i]["meta"].get("source") == nguon}; S.update(moi)          # chi thay z nguon AAC
    D = [x for x in ds(a.lg) if x[0] in S]; assert all(S[x[0]] is moi.get(x[0]) for x in D if x[2] == nguon)
    b = "gt_p4_ghep_xoa_v1_0412nm"; ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS); REC = {r["id"]: r for r in ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))}

    def zmax(i, t0, t1):
        r = S[i]; a_, b_ = max(int(t0 / r["hop"]), 0), int(t1 / r["hop"]) + 1; w = np.asarray(r["z"], np.float32)[a_:b_]
        return float(w.max()) if len(w) else 0.0
    that = [x for x in D if x[4]]; zm = np.array([float(np.asarray(S[x[0]]["z"], np.float32).max()) for x in that])
    th = float(np.quantile(zm, 0.995, method="higher")); ta = [x for x in that if x[2] == nguon]
    zgA = np.array([S[x[0]]["zg"] for x in ta]); zmA = np.array([float(np.asarray(S[x[0]]["z"], np.float32).max()) for x in ta])
    g = collections.defaultdict(lambda: np.zeros(4))
    for i, _, s, kind, real in D:
        r = REC.get(i)
        if real or r is None or r["final"] == "04" or s != nguon:
            continue
        xs = [x for x in (r["rows"] or []) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
        for e in r["_m"].get("edits") or []:
            if RC.is_segment(e) and RC.edit_type(e) == "xoa":
                j = RC.joint_of(e); hit = any(RC.seg_match(e, x, "xoa") for x in xs); l5 = zmax(i, j - 0.5, j + 0.5) >= th
                for k in (kind, "TAT CA", "TAT CA khong ky" if "ky" not in kind else "-"):
                    g[k] += [1, hit, l5, (not hit) and l5]
    h0 = moi[ta[0][0]]; L = [f"# A3K định giá mối thật — {a.lg} ({nguon}), bản chốt {h0.get('h')} / {h0.get('b')} (chạy đúng một lần, {time.strftime('%d/%m %H:%M')})", "",
                         f"Tệp thật {nguon}: {len(ta)}; có lưới (zg ≥ 8) {np.mean(zgA >= 8):.2f}; zg trung vị {np.median(zgA):.1f}; z đổi pha giả p99 {np.quantile(zmA, .99):.2f}, max {zmA.max():.2f}.",
                         f"Ngưỡng 0,5 % (higher, {len(that)} tệp thật của bộ): {th:.2f}", "",
                         "| loại | mối | hệ thống bắt | lưới ±0,5 s | lưới bắt trong số ĐANG SÓT |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v[0]:.0f} | {v[1]:.0f} | {v[2]:.0f} | {v[3]:.0f} / {v[0] - v[1]:.0f} |" for k, v in sorted(g.items()) if k != "-"]
    if a.lg == "vi":
        v = g["TAT CA khong ky"]; ok1, ok2 = np.mean(zgA >= 8) >= 0.70, v[3] >= 15
        L += ["", f"**P1:** có lưới {np.mean(zgA >= 8):.2f} (cần ≥ 0,70) {'ĐẠT' if ok1 else 'TRƯỢT'}; bắt thêm {v[3]:.0f} / {v[0] - v[1]:.0f} mối vox không kỹ đang sót (cần ≥ 15) "
              f"{'ĐẠT' if ok2 else 'TRƯỢT'} ⇒ **P1 {'QUA' if ok1 and ok2 else 'TRƯỢT'}**"]
    else:
        v = g["TAT CA"]; p99 = np.quantile(zmA, .99); ok1, ok2 = p99 < 5.0, v[3] >= 15
        L += ["", f"**P2:** z đổi pha giả p99 {p99:.2f} (cần < 5,0) {'ĐẠT' if ok1 else 'TRƯỢT'}; bắt {v[3]:.0f} / {v[0] - v[1]:.0f} mối en đang sót (cần ≥ 15) "
              f"{'ĐẠT' if ok2 else 'TRƯỢT'} ⇒ **P2 {'QUA' if ok1 and ok2 else 'TRƯỢT'}**"]
    ra = a.md or os.path.join(KHO, "experts/P4/dem", f"N1206_A3K_DINH_GIA_{a.lg.upper()}.md"); open(ra, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    if ok1 and ok2 and not a.md:                                   # danh dau cho chuoi job buoc 3-4 (DEP)
        open(os.path.join(KHO, "experts/P4/cache/n1206_a3k", f"QUA_{a.lg}"), "w").write(time.strftime("%d/%m %H:%M") + "\n")


def gop(a) -> None:
    """cache san pham cung dinh dang n1205_luoimu: {id: [(rate, N, hop, z f16), ...]}. vi = 4 cu + ban chot; en = chi ban chot."""
    import pickle
    T = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1206_a3k", f"trich_{a.lg}_tat.pkl"), "rb")); moi = lambda r: (r["rate"], r["N"], r["hop"], r["z"])  # noqa: E731
    if a.lg == "vi":
        M = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1205_luoimu/all.pkl"), "rb")); assert set(M) <= set(T), len(set(M) - set(T))
        out = {i: list(v) + [moi(T[i])] for i, v in M.items()}
    else:
        out = {i: [moi(r)] for i, r in T.items()}
    cd = os.path.join(KHO, "experts/P4/cache", "n1206_luoimuk" + ("e" if a.lg == "en" else "")); os.makedirs(cd, exist_ok=True); p = os.path.join(cd, "all.pkl")
    pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(f"gop {a.lg}: {len(out)} tep, {len(next(iter(out.values())))} gia thuyet -> {p}", flush=True)


def z_cu_that_vi() -> list:
    """z max tep that celeb / vsasv cua ban cu (cache/n1205_luoi, MP3 48k/576 sin theo nguon) — giu nguyen khi tinh nguong 0,5 % vi (521 tep)."""
    import glob
    import pickle
    from experts.P4 import common as C
    items = C.items_nat(); S = {}
    for p in sorted(glob.glob(os.path.join(KHO, "experts/P4/cache/n1205_luoi/s*of*.pkl"))):
        S.update(pickle.load(open(p, "rb")))
    return [float(np.asarray(r["z"], np.float32).max()) for i, r in S.items() if items[i]["real"] and items[i]["meta"].get("source") in ("celeb", "vsasv")]


def bang_cat(lg: str, tag: str) -> None:
    import glob
    import pickle
    R, ids = {}, []
    for p in sorted(glob.glob(os.path.join(KHO, "experts/P4/cache/n1206_a3k", f"cat_{lg}_{tag}_s*of*.pkl"))):
        d = pickle.load(open(p, "rb")); R.update(d["R"]); ids += d["ids"]
    cu = z_cu_that_vi() if lg == "vi" else []
    print(f"\n{lg}: {len(ids)} tep that nguon AAC (+ {len(cu)} tep that MP3 giu z cu khi tinh nguong)\n")
    print("| gia thuyet | bien the | co luoi (zg>=8) | zg trung vi | z gia p99 | z gia max | nguong 0,5 % | bat vet cat tu tao | bat (z>=5) |\n|---|---|---|---|---|---|---|---|---|")
    for h in d["h"]:
        for b in BIEN:
            v = np.array([R[(i, h, b)] for i in ids]); th = float(np.quantile(np.concatenate([v[:, 1], cu]), 0.995, method="higher"))
            print(f"| {h} | {b} | {np.mean(v[:, 0] >= 8):.2f} | {np.median(v[:, 0]):.1f} | {np.quantile(v[:, 1], .99):.2f} | {v[:, 1].max():.2f} | {th:.2f} | "
                  f"{np.mean(v[:, 2] >= th):.3f} | {np.mean(v[:, 2] >= 5):.3f} |")


def len_tan(x16: np.ndarray, rate: int) -> np.ndarray:
    return L.len_tan(x16, rate)


def ds(lg: str, tat: bool = False) -> list:
    """[(id, wav, nguon, kind, real)] = luoi_moi.ds() cho lg (goc, khong VSS). tat: moi nguon tru vss (san pham khong biet nguon; en them edacc / ami)."""
    from experts.P4 import common as C
    bo, tien, ng = NGUON[lg]; items = C.items_nat(); out = []
    for i in sorted(items):
        it = items[i]; s = str(it["meta"].get("source"))
        if it["set"] != bo or it["cfg"] != "goc" or not it.get("wav") or (s == "vss" if tat else s not in ng):
            continue
        g, x = C.joints2(it["meta"])
        if it["real"] or g or x:
            out.append((i, it["wav"], s, i.rsplit("_", 1)[0].replace(tien, ""), bool(it["real"])))
    return out


def hgt(s: str) -> tuple:
    """"rate/N/cua_so[@F][/f0-f1]" -> (rate, N, cua_so[@F], f0, f1). @F: GAP do lech theo modulo F (max qua N / F lop) — Vorbis: khoi ngan lam luoi khoi dai
    nhay boi so cua (khoi ngan / 2) nhung KHONG doi pha modulo do (xem BAO_A3K)."""
    p = s.split("/"); f0, f1 = map(float, p[3].split("-")) if len(p) > 3 else (3000.0, 7500.0)
    return int(p[0]), int(p[1]), p[2], f0, f1


def hs(h: tuple) -> str:
    return f"{h[0]}/{h[1]}/{h[2]}" + ("" if (h[3], h[4]) == (3000.0, 7500.0) else f"/{h[3]:.0f}-{h[4]:.0f}")


def quet(a) -> None:
    import soundfile as sf
    nguon = "vox" if a.lg == "vi" else "voxp"
    D = [x for x in ds(a.lg) if x[2] == nguon and x[4]][: a.k]; HS = [hgt(h) for h in a.h.split(",")]
    print(f"quet {a.lg} {nguon}: {len(D)} tep that, {len(HS)} gia thuyet, dev {a.dev}", flush=True)
    R = {h: [] for h in HS}
    for i, w, *_ in D:
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000
        for h in HS:
            t0 = time.time(); q = q_of(x, h, a.dev)
            r = L.z_cat(q); v = q.mean(1) if q.size else np.zeros(1)
            R[h].append((r["zg"], float(r["z"].max()), L.z_lech(v)[1] if q.size else 0.0, time.time() - t0))
        print(i, " ".join(f"{hs(h)}:zg{R[h][-1][0]:.1f},z{R[h][-1][1]:.1f}" for h in HS), flush=True)
    print("\n| gia thuyet | tep | zg trung vi | co luoi (zg>=8) | z doi pha max: trung vi | max | z dinh profile TB | s/tep |\n|---|---|---|---|---|---|---|---|")
    for h, v in R.items():
        v = np.array(v)
        print(f"| {hs(h)} | {len(v)} | {np.median(v[:, 0]):.1f} | {np.mean(v[:, 0] >= 8):.2f} | {np.median(v[:, 1]):.2f} | {v[:, 1].max():.2f} | "
              f"{v[:, 2].mean():.3f} | {v[:, 3].mean():.1f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["quet", "cat_tt", "bang_cat", "trich", "dinh_gia", "gop"]); ap.add_argument("--lg", default="vi"); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--h", default="16000/1024/sin,16000/1024/kbd,16000/1024/vorbis"); ap.add_argument("--dev", default="cpu")
    ap.add_argument("--b", default="zc25"); ap.add_argument("--tat", action="store_true")
    ap.add_argument("--pkl"); ap.add_argument("--md"); ap.add_argument("--tag", default="a"); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "bang_cat":
        bang_cat(a.lg, a.tag)
    else:
        {"quet": quet, "cat_tt": cat_tt, "trich": trich, "dinh_gia": dinh_gia, "gop": gop}[a.cmd](a)
