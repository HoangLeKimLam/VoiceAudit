# -*- coding: utf-8 -*-
"""06/12 A3O «tim codec that cua cac tep chua thay luoi» (natvi goc khong VSS: celeb / vsasv / vox). Thong ke GIU NGUYEN luoi.z_cat (dai 3-7,5 kHz,
nguong 1e-4, m 25, canh 2); chi mo rong HO GIA THUYET (tan so, N, cua so, tien nhan, gap do lech). Chi tep THAT + vet cat TU TAO (khong nhan moi sua).
Gia thuyet = chuoi "rate/N/cua_so[@F][/pXX][/f0-f1]":
  cua_so: sin | kbd (alpha 4) | vorbis | sk (= max(q_sin, q_kbd) tung o, ban A3K) | celtL (Opus/CELT: cua so chong thap, vung chong L mau kieu Vorbis, 0 ngoai)
  @F: gap do lech modulo F (max qua N / F lop; khoi ngan Vorbis lam luoi khoi dai nhay boi so F)
  pXX: tien nhan x[n] - 0,XX x[n-1] o tan so `rate` (Opus khu nhan sau IMDCT -> nhan lai de he so ~0 hien ra)
  quet  --nhom ung|that [--h ...]          : zg / z max cho tep that (ung = tep that chua co luoi theo nguon + 15 doi chung / nguon)
  cat   --h ... --shard j --nshard m       : tep that + 1 vet cat tu tao / tep (nhu a3k cat_tt) -> cache/n1206_a3o/cat_s{j}of{m}.pkl
  bang_quet | chon                         : bang quet; chon tham lam bo bo sung (tieu chi dat truoc, BAO_A3O.md)
  trich --h ... --shard j --nshard m       : z cho MOI tep cua luoi_moi.ds() (that + co xoa / ghep) -> cache/n1206_a3o/tr_s{j}of{m}.pkl
  dinh_gia                                 : O1 / O2 (DINH_GIA_LUOI: bound gt_p4_ghep_xoa_v1_0412nm, nguong 0,5 % higher, +-0,5 s) — chay DUNG MOT LAN
  gop                                      : cache/n1206_luoimuo/all.pkl (dinh dang n1205_luoimu) = 4 cu + sk A3K + bo bo sung"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts/P4/n1205/luoi_codec"))
import luoi as L  # noqa: E402

CD = os.path.join(KHO, "experts/P4/cache/n1206_a3o")
CU = ("48000/576/sin", "44100/576/sin", "44100/1024/sin", "48000/1024/sin")        # = luoi_gpu.H (n1205_luoimu), thu tu giu nguyen
SK = "44100/1024/sk"                                                                # ban chot A3K (n1206_luoimuk thu 5)


def cua_so(loai: str, N: int) -> np.ndarray:
    n = np.arange(2 * N)
    if loai == "sin":
        return np.sin(np.pi * (n + 0.5) / (2 * N))
    if loai == "kbd":
        from scipy.signal.windows import kaiser_bessel_derived
        return kaiser_bessel_derived(2 * N, np.pi * 4.0)
    if loai == "vorbis":
        return np.sin(np.pi / 2 * np.sin(np.pi * (n + 0.5) / (2 * N)) ** 2)
    if loai.startswith("celt"):                                                     # Opus: 0 | len Vorbis dai Lc | 1 | xuong | 0 (Princen-Bradley)
        Lc = int(loai[4:]); a = (N - Lc) // 2; w = np.zeros(2 * N); r = np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(Lc) + 0.5) / (2 * Lc)) ** 2)
        w[a:a + Lc] = r; w[a + Lc:2 * N - a - Lc] = 1.0; w[2 * N - a - Lc:2 * N - a] = r[::-1]
        return w
    raise ValueError(loai)


def hgt(s: str) -> tuple:
    p = s.split("/"); rate, N, w = int(p[0]), int(p[1]), p[2]; pre, f0, f1, ng = 0.0, 3000.0, 7500.0, -4.0
    for t in p[3:]:
        if t.startswith("p"):
            pre = int(t[1:]) / 100
        elif t.startswith("t"):                                                     # tNN: nguong log10 = -NN / 10 (tham do, mac dinh -4)
            ng = -int(t[1:]) / 10
        else:
            f0, f1 = map(float, t.split("-"))
    w, F = (w.split("@")[0], int(w.split("@")[1])) if "@" in w else (w, N)
    return rate, N, w, F, pre, f0, f1, ng


def _mt(xu: np.ndarray, rate: int, N: int, w: np.ndarray, f0: float, f1: float, dev: str, lo: int = 32768, ng: float = -4.0) -> np.ndarray:
    """= luoi_gpu.ma_tran_gpu voi cua so w (fp32)."""
    import torch
    k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N); n = (len(xu) - 3 * N) // N
    if n < 1:
        return np.zeros((N, 0), np.float32)
    nn = np.arange(2 * N)[:, None]; k = np.arange(k0, k1)[None]
    B = torch.from_numpy((np.sqrt(2 / N) * w[:, None] * np.cos(np.pi / N * (nn + 0.5 + N / 2) * (k + 0.5))).astype(np.float32)).to(dev)
    xt = torch.from_numpy(xu.astype(np.float32)).to(dev); S = N * n; qf = torch.empty(S, device=dev)
    for a in range(0, S, lo):
        b = min(a + lo, S); qf[a:b] = ((xt[a:b + 2 * N - 1].unfold(0, 2 * N, 1) @ B).abs() < 10.0 ** ng).float().mean(1)
    return qf.view(n, N).t().contiguous().cpu().numpy()


def q_of(x16: np.ndarray, s: str, dev: str = os.environ.get("A3O_DEV", "cuda"), _c: dict = {}) -> np.ndarray:
    rate, N, w, F, pre, f0, f1, ng = hgt(s)
    if _c.get("x") is not x16 or _c.get("rate") != rate:                           # len_tan dung chung giua cac gia thuyet cung rate (giu tham chieu x)
        _c.update(x=x16, rate=rate, xu=L.len_tan(x16, rate))
    xu = _c["xu"]
    if pre:
        xu = np.concatenate([xu[:1], xu[1:] - pre * xu[:-1]])
    q = np.maximum(_mt(xu, rate, N, cua_so("sin", N), f0, f1, dev, ng=ng), _mt(xu, rate, N, cua_so("kbd", N), f0, f1, dev, ng=ng)) if w == "sk" \
        else _mt(xu, rate, N, cua_so(w, N), f0, f1, dev, ng=ng)
    return q if F == N else q.reshape(N // F, F, q.shape[1]).max(0)


def zcat(x16: np.ndarray, s: str, dev: str = os.environ.get("A3O_DEV", "cuda")) -> dict:
    r = L.z_cat(q_of(x16, s, dev)); rate, N = hgt(s)[:2]; r["hop"] = N / rate
    return r


def ds() -> list:
    """[(id, wav, nguon, kind, real, fold)] natvi goc khong VSS (celeb / vsasv / vox): tep that + tep co xoa / ghep (= luoi_moi.ds)."""
    from experts.P4 import common as C
    items = C.items_nat(); out = []
    for i in sorted(items):
        it = items[i]; s = str(it["meta"].get("source"))
        if it["set"] != "v6natvi" or it["cfg"] != "goc" or not it.get("wav") or s not in ("celeb", "vsasv", "vox"):
            continue
        g, x = C.joints2(it["meta"])
        if it["real"] or g or x:
            out.append((i, it["wav"], s, i.rsplit("_", 1)[0].replace("v6nat_", ""), bool(it["real"]), it.get("fold")))
    return out


def zg_nguon() -> dict:
    """zg theo GIA THUYET NGUON cu (n1205_luoi: celeb / vsasv 48k/576, vox 44,1k/1024 sin) + vox max voi KBD / sk cua A3K (cat_vi_a) — chi de chon tep quet."""
    S = {}
    for p in glob.glob(os.path.join(KHO, "experts/P4/cache/n1205_luoi/s*of*.pkl")):
        S.update({i: r["zg"] for i, r in pickle.load(open(p, "rb")).items()})
    for p in glob.glob(os.path.join(KHO, "experts/P4/cache/n1206_a3k/cat_vi_a_s*of2.pkl")):
        for (i, h, b), v in pickle.load(open(p, "rb"))["R"].items():
            if b == "zc25" and h in ("44100/1024/kbd", "44100/1024/sk"):
                S[i] = max(S[i], v[0])
    return S


def quet(a) -> None:
    import soundfile as sf
    Z = zg_nguon(); D = [x for x in ds() if x[4]]; rng = np.random.default_rng(0)
    ung = [x for x in D if Z[x[0]] < 8]; dc = []
    for s in ("celeb", "vsasv", "vox"):
        co = [x for x in D if x[2] == s and Z[x[0]] >= 8]; dc += [co[j] for j in sorted(rng.choice(len(co), min(15, len(co)), replace=False))]
    D = ung + dc if a.nhom == "ung" else D; HS = a.h.split(","); R = {}; t0 = time.time()
    print(f"quet: {len(ung)} tep that chua luoi theo nguon + {len(dc)} doi chung, {len(HS)} gia thuyet", flush=True)
    for k, (i, w, s, *_) in enumerate(D):
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000
        for h in HS:
            r = L.z_cat(q_of(x, h)); R[(i, h)] = (r["zg"], float(r["z"].max()))
        if k % 20 == 0:
            print(f"  {k}/{len(D)} tep, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(CD, f"quet_{a.tag}.pkl"); pickle.dump({"R": R, "ids": [x[0] for x in D], "src": {x[0]: x[2] for x in D}, "ung": [x[0] for x in ung], "h": HS},
                                                          open(p, "wb")); print("->", p, flush=True)
    bang_quet(a)


def bang_quet(a) -> None:
    d = pickle.load(open(os.path.join(CD, f"quet_{a.tag}.pkl"), "rb")); R, src = d["R"], d["src"]; HS = d["h"]
    cu = [h for h in CU + (SK,) if h in HS]
    khong = [i for i in d["ung"] if all(R[(i, h)][0] < 8 for h in cu)] if len(cu) == 5 else d["ung"]
    print(f"\ntep that KHONG luoi duoi {len(cu)} gia thuyet cu: {len(khong)} (" + ", ".join(f"{s} {sum(src[i] == s for i in khong)}" for s in ("celeb", "vsasv", "vox")) + ")\n")
    print("| gia thuyet | co luoi moi: celeb | vsasv | vox | tat ca | zg trung vi (khong luoi) | z gia max: p99 tep quet | max |\n|---|---|---|---|---|---|---|---|")
    for h in HS:
        zg = {i: R[(i, h)][0] for i in khong}; zm = np.array([R[(i, h)][1] for i in d["ids"]])
        f = lambda s: f"{sum(zg[i] >= 8 for i in khong if src[i] == s)}/{sum(src[i] == s for i in khong)}"  # noqa: E731
        print(f"| {h} | {f('celeb')} | {f('vsasv')} | {f('vox')} | {np.mean([v >= 8 for v in zg.values()]):.2f} | {np.median(list(zg.values())):.1f} | "
              f"{np.quantile(zm, .99):.2f} | {zm.max():.2f} |")


def cat(a) -> None:
    """521 tep that + 1 vet cat tu tao / tep (seed = thu tu tep that trong ds()): R[(id, h)] = (zg goc, z max goc, z max vet cat +-0,5 s)."""
    import soundfile as sf
    D = [x for x in ds() if x[4]]; HS = a.h.split(","); R = {}; t0 = time.time()
    for k, (i, w, *_) in enumerate(D):
        if k % a.nshard != a.shard:
            continue
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000; n = len(x); rng = np.random.default_rng(k)
        s0 = int(rng.uniform(0.2, 0.6) * n); dl = min(int(rng.uniform(0.2, 1.0) * sr), max(n - s0 - sr, 0)); y = np.concatenate([x[:s0], x[s0 + dl:]]); j = s0 / sr
        for h in HS:
            rx, ry = zcat(x, h), zcat(y, h); lo, hi = max(int((j - 0.5) / rx["hop"]), 0), int((j + 0.5) / rx["hop"]) + 1
            R[(i, h)] = (rx["zg"], float(rx["z"].max()), float(ry["z"][lo:hi].max()) if hi > lo and len(ry["z"][lo:hi]) else 0.0)
        if k % 60 == 0:
            print(f"  {k}/{len(D)} tep, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(CD, f"cat_{a.tag}_{a.phan}_s{a.shard}of{a.nshard}.pkl"); pickle.dump({"R": R, "h": HS}, open(p, "wb")); print("->", p, flush=True)


def _nap_cat(tag: str) -> tuple:
    R, HS = {}, []
    for p in sorted(glob.glob(os.path.join(CD, f"cat_{tag}_*_s*of*.pkl"))):                   # phan u0 (4 cu + sk) + phan be, cung vet cat (seed = thu tu tep)
        d = pickle.load(open(p, "rb")); R.update(d["R"]); HS += [h for h in d["h"] if h not in HS]
    ids = sorted({i for i, _ in R}); return R, HS, ids


def _hop(R, ids, U):
    """(nguong 0,5 % higher cua z max tep that, so vet cat bat) cho hop U."""
    zm = np.array([max(R[(i, h)][1] for h in U) for i in ids]); zc = np.array([max(R[(i, h)][2] for h in U) for i in ids])
    th = float(np.quantile(zm, 0.995, method="higher")); return th, int((zc >= th).sum())


def chon(a) -> None:
    """tieu chi dat truoc (BAO_A3O.md, buoc 2b): tham lam tren so vet cat tu tao bi bat o nguong 0,5 % cua hop."""
    R, HS, ids = _nap_cat(a.tag); U0 = list(CU) + [SK]; be = [h for h in HS if h not in U0]
    khong = [i for i in ids if all(R[(i, h)][0] < 8 for h in U0)]
    th0, b0 = _hop(R, ids, U0); print(f"{len(ids)} tep that; khong luoi duoi 5 gia thuyet dang co: {len(khong)}; U0: nguong {th0:.2f}, bat vet cat {b0} / {len(ids)}\n")
    print("| gia thuyet (them don le vao U0) | co luoi moi / khong luoi | z gia p99 | nguong hop | bat vet cat | Δ |\n|---|---|---|---|---|---|")
    for h in be:
        th, b = _hop(R, ids, U0 + [h]); zm = np.array([R[(i, h)][1] for i in ids])
        print(f"| {h} | {sum(R[(i, h)][0] >= 8 for i in khong)} / {len(khong)} | {np.quantile(zm, .99):.2f} | {th:.2f} | {b} | {b - b0:+d} |")
    S, b_cu = [], b0
    while len(S) < 4:
        best = None
        for h in [h for h in be if h not in S]:
            th, b = _hop(R, ids, U0 + S + [h]); moi = sum(max(R[(i, g)][0] for g in S + [h]) >= 8 for i in khong)
            zp = float(np.quantile([max(R[(i, g)][1] for g in S + [h]) for i in ids], .99)); key = (b, moi, -zp)
            if best is None or key > best[0]:
                best = (key, h, th)
        if best is None or best[0][0] - b_cu < 3:
            break
        S.append(best[1]); b_cu = best[0][0]; print(f"\nthem {best[1]}: bat {b_cu}, nguong {best[2]:.2f}, co luoi moi {best[0][1]} / {len(khong)}, p99 S {-best[0][2]:.2f}")
    print(f"\nCHOT S = {','.join(S) if S else '(rong)'}")
    if S:
        zg = [max(R[(i, h)][0] for h in S) for i in khong]; zp = np.quantile([max(R[(i, h)][1] for h in S) for i in ids], .99)
        print(f"O1 (tinh truoc dinh gia, chi tep that): co luoi moi {np.mean(np.array(zg) >= 8):.3f} ({sum(np.array(zg) >= 8)} / {len(khong)}), z gia p99 {zp:.2f}")


def trich(a) -> None:
    """z cho MOI tep ds() (that + sua) duoi cac gia thuyet a.h -> tr_{tag}_s{j}of{m}.pkl {id: [(rate, N, hop, z f16, zg), ...]}."""
    import soundfile as sf
    D = [x for k, x in enumerate(ds()) if k % a.nshard == a.shard]; HS = a.h.split(","); out, t0, giay = {}, time.time(), 0.0
    for k, (i, w, *_) in enumerate(D):
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000; giay += len(x) / sr; out[i] = []
        for h in HS:
            r = zcat(x, h); out[i].append((hgt(h)[0], hgt(h)[1], r["hop"], r["z"].astype(np.float16), r["zg"]))
        if k % 100 == 0:
            print(f"  {k}/{len(D)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(CD, f"tr_{a.tag}_s{a.shard}of{a.nshard}.pkl"); pickle.dump({"h": HS, "z": out}, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich {len(D)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s (RTF {(time.time() - t0) / max(giay, 1):.4f}, {len(HS)} gia thuyet) -> {p}", flush=True)


def nap_tr(tag: str, S: list) -> dict:
    """{id: [(rate, N, hop, z f16), ...]} chi cac gia thuyet S (theo thu tu S) tu tr_{tag}_* (trich ca be)."""
    Z1 = {}
    for p in sorted(glob.glob(os.path.join(CD, f"tr_{tag}_s*of*.pkl"))):
        d = pickle.load(open(p, "rb")); k = [d["h"].index(h) for h in S]; Z1.update({i: [v[j][:4] for j in k] for i, v in d["z"].items()})
    return Z1


def nap_z(tag: str, S: list) -> tuple:
    """(Z0, Z1): {id: [(hop, z) ...]} cho U0 = 4 cu (n1205_luoimu) + sk (A3K trich_vi_tat) va bo bo sung S."""
    M = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1205_luoimu/all.pkl"), "rb"))
    T = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1206_a3k/trich_vi_tat.pkl"), "rb"))
    Z0 = {i: [(hop, z) for _, _, hop, z in v] + [(T[i]["hop"], T[i]["z"])] for i, v in M.items()}
    return Z0, {i: [(hop, z) for _, _, hop, z in v] for i, v in nap_tr(tag, S).items()}


def dinh_gia(a) -> None:
    """O1 (tu cat_{tag}) + O2 (DINH_GIA_LUOI, khong nhan nguon, U0 vs U1 = U0 + S). Chay DUNG MOT LAN cho bo S chot."""
    import collections
    from experts.P4 import common as C
    from v6.boundary import fuse9 as F9, fusion as F
    from v6.natural import req_check as RC
    R, HS, ids = _nap_cat(a.tag); U0 = list(CU) + [SK]; S = a.h.split(","); assert all(h in HS for h in S)
    khong = [i for i in ids if all(R[(i, h)][0] < 8 for h in U0)]; zgS = np.array([max(R[(i, h)][0] for h in S) for i in khong])
    p99 = float(np.quantile([max(R[(i, h)][1] for h in S) for i in ids], .99)); o1 = np.mean(zgS >= 8) >= 0.40 and p99 < 5
    Z0, Z1 = nap_z(a.tr or a.tag, S); D = ds(); assert set(x[0] for x in D) == set(Z0) == set(Z1)
    items = C.items_nat()

    def zmax(Z, i, t0=None, t1=None):
        v = 0.0
        for hop, z in Z[i]:
            z = np.asarray(z, np.float32); w = z if t0 is None else z[max(int(t0 / hop), 0):int(t1 / hop) + 1]
            v = max(v, float(w.max()) if len(w) else 0.0)
        return v
    Z01 = {i: Z0[i] + Z1[i] for i in Z0}; that = [x[0] for x in D if x[4]]; assert len(that) == 521
    th = {k: float(np.quantile([zmax(Z, i) for i in that], 0.995, method="higher")) for k, Z in (("U0", Z0), ("U1", Z01))}
    b = "gt_p4_ghep_xoa_v1_0412nm"; ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS); REC = {r["id"]: r for r in ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))}
    g = collections.defaultdict(lambda: np.zeros(7))
    for i, _, s, kind, real, _ in D:
        r = REC.get(i)
        if real or r is None or r["final"] == "04":
            continue
        xs = [x for x in (r["rows"] or []) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
        for e in r["_m"].get("edits") or []:
            if RC.is_segment(e) and RC.edit_type(e) == "xoa":
                j = RC.joint_of(e); hit = any(RC.seg_match(e, x, "xoa") for x in xs)
                c0, c1 = zmax(Z0, i, j - 0.5, j + 0.5) >= th["U0"], zmax(Z01, i, j - 0.5, j + 0.5) >= th["U1"]
                for k in ((kind, s), ("TẤT CẢ", "mọi nguồn"), ("TẤT CẢ không kỹ", "mọi nguồn") if "ky" not in kind else ("-", "-"), ("không kỹ", s) if "ky" not in kind else ("-", "-")):
                    g[k] += [1, hit, c0, c1, (not hit) and c0, (not hit) and c1, (not hit) and c1 and not c0]
    v = g[("TẤT CẢ không kỹ", "mọi nguồn")]; o2v = v[5] - v[4]; o2 = o2v >= 20
    src = {x[0]: x[2] for x in D}
    Lg = [f"# A3O định giá — bộ bổ sung S = {', '.join(S)} " + ("(ĐỘ NHẠY — KHÔNG đặt trước, KHÔNG được chọn" if a.md else "(chạy đúng một lần") + f", {time.strftime('%d/%m %H:%M')})", "",
          f"Tệp thật vi không lưới dưới 4 cũ + sk: {len(khong)} / {len(ids)} (" + ", ".join(f"{s} {sum(src[i] == s for i in khong)} / {sum(src[i] == s for i in ids)}" for s in ("celeb", "vsasv", "vox")) + ")",
          f"S cho có lưới: {int((zgS >= 8).sum())} / {len(khong)} = {np.mean(zgS >= 8):.3f} (" + ", ".join(f"{s} {sum(z >= 8 for z, i in zip(zgS, khong) if src[i] == s)}" for s in ("celeb", "vsasv", "vox")) + f"); z đổi pha giả p99 (521 tệp thật, max qua S) {p99:.2f}",
          f"**O1:** {'QUA' if o1 else 'TRƯỢT'} (cần ≥ 0,40 và p99 < 5)", "",
          f"Ngưỡng 0,5 % (higher, 521 tệp thật, max z qua bộ): U0 = 4 cũ + sk {th['U0']:.2f}; U1 = U0 + S {th['U1']:.2f}", "",
          "| loại | nguồn | mối | hệ thống bắt | U0 bắt | U1 bắt | U0 bắt trong số sót | U1 bắt trong số sót | U1 mới (U0 không) |", "|---|---|---|---|---|---|---|---|---|"]
    Lg += [f"| {k[0]} | {k[1]} | " + " | ".join(f"{x:.0f}" for x in vv) + " |" for k, vv in sorted(g.items()) if k[0] != "-"]
    Lg += ["", f"**O2:** U1 bắt {v[5]:.0f} − U0 bắt {v[4]:.0f} = {o2v:+.0f} mối xoá vi không kỹ đang sót (gộp: U1 mới {v[6]:.0f}, mất {v[4] - (v[5] - v[6]):.0f}) — cần ≥ 20 ⇒ {'QUA' if o2 else 'TRƯỢT'}",
           "", f"⇒ **{'QUA cả hai ⇒ bước 4' if o1 and o2 else 'TRƯỢT ⇒ đóng'}**"]
    ra = a.md or os.path.join(KHO, "experts/P4/dem/N1206_A3O_DINH_GIA.md"); open(ra, "w", encoding="utf-8").write("\n".join(Lg) + "\n"); print("\n".join(Lg))
    if o1 and o2 and not a.md:
        open(os.path.join(CD, "QUA"), "w").write(time.strftime("%d/%m %H:%M") + "\n")


def gop(a) -> None:
    """cache/n1206_luoimuo/all.pkl {id: [(rate, N, hop, z f16), ...]} = n1205_luoimu (4 cu) + sk (A3K) + S = --h (dinh dang n1205_luoimu)."""
    M = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1205_luoimu/all.pkl"), "rb"))
    T = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1206_a3k/trich_vi_tat.pkl"), "rb")); Z1 = nap_tr(a.tag, a.h.split(","))
    assert set(M) == set(Z1) and set(M) <= set(T)
    out = {i: list(v) + [(T[i]["rate"], T[i]["N"], T[i]["hop"], T[i]["z"])] + Z1[i] for i, v in M.items()}
    cd = os.path.join(KHO, "experts/P4/cache/n1206_luoimuo"); os.makedirs(cd, exist_ok=True); p = os.path.join(cd, "all.pkl")
    pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(f"gop: {len(out)} tep, {len(next(iter(out.values())))} gia thuyet -> {p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--h", default=",".join(CU + (SK,))); ap.add_argument("--nhom", default="ung")
    ap.add_argument("--tag", default="a"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--phan", default="u0"); ap.add_argument("--tr"); ap.add_argument("--md")
    a = ap.parse_args(); globals()[a.cmd](a)
