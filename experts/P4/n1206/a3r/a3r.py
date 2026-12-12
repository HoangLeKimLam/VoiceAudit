# -*- coding: utf-8 -*-
"""06/12 A3R: vet luoi codec NGUON con lai sau khi ma hoa lai (moi xoa «ky»).
Bac «ky» cua bo sinh (meta.thu_thuat, 200/200 xoa_loi_ky natvi): cat o khoang lang dai + diem qua 0 + lam muot 20/30/50 ms
-> room tone ca tep -> «tay» MOT trong {chuan_hoa, aac_128, aac_64, mp3_96} (~1/4 moi loai).
  trich --shard j --nshard m : (GPU) tep that natvi goc khong VSS: ban sach + 2 cap (cat / khong cat) x 2 kieu tay ngau nhien,
                               moi ban: z_cat cua 4 thong ke (q0 / r10 / r30 / lg) theo gia thuyet codec cua nguon (luoi_moi.GT)
                               -> cache/n1206_a3r/sim_s{j}of{m}.pkl ; tep xoa_loi_ky -> ky_s{j}of{m}.pkl (KHONG mo truoc khi chot BAO)
  chon                       : chon thong ke tren fold 1-4, R1 tren fold 0 (chi du lieu tu tao + tep that)
  r2 --tk <stat>             : dinh gia moi ky that (dung mot lan)"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import subprocess
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
LC = os.path.join(KHO, "experts", "P4", "n1205", "luoi_codec")
sys.path.insert(0, KHO); sys.path.insert(0, LC)
import luoi as L  # noqa: E402
CD = os.path.join(KHO, "experts", "P4", "cache", "n1206_a3r")
TK = ("q0", "r10", "r30", "lg")
TAY = ("chuan_hoa", "aac_128", "aac_64", "mp3_96")
FOLD_KIEM = 0


def mdct_tk(x: np.ndarray, rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0, tt: int = 32, dev: str = os.environ.get("A3R_DEV", "cuda"), tks: tuple = TK) -> dict:
    """{tk: q (N, n)}: q0 = ti le |X| < 1e-4 (= luoi.ma_tran); rC = ti le |X| < C/100 * trung vi_o |X| (cung khung, cung bin);
    lg = -TB_k log10(|X| + 1e-9). X o MOI do lech o (khung bat dau o + N t), giong luoi_gpu.ma_tran_gpu."""
    import torch
    k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N); n = (len(x) - 3 * N) // N
    if n < 1:
        return {k: np.zeros((N, 0), np.float32) for k in tks}
    nn = np.arange(2 * N)[:, None]; k = np.arange(k0, k1)[None]; w = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N))[:, None]
    B = torch.from_numpy((np.sqrt(2 / N) * w * np.cos(np.pi / N * (nn + 0.5 + N / 2) * (k + 0.5))).astype(np.float32)).to(dev)
    xt = torch.from_numpy(x.astype(np.float32)).to(dev); out = {k_: torch.empty(n, N, device=dev) for k_ in tks}
    for t0 in range(0, n, tt):
        t1 = min(t0 + tt, n); a, b = N * t0, N * t1
        A = (xt[a:b + 2 * N - 1].unfold(0, 2 * N, 1) @ B).abs().view(t1 - t0, N, -1)      # [t, o, k]
        med = A.median(dim=1, keepdim=True).values if {"r10", "r30"} & set(tks) else None
        for k_ in tks:
            out[k_][t0:t1] = ((A < 1e-4).float().mean(2) if k_ == "q0" else -torch.log10(A + 1e-9).mean(2) if k_ == "lg"
                              else (A < int(k_[1:]) / 100 * med).float().mean(2))
    return {k_: v.t().contiguous().cpu().numpy() for k_, v in out.items()}


def zs(x16: np.ndarray, rate: int, N: int, tks: tuple = TK) -> dict:
    Q = mdct_tk(L.len_tan(x16, rate), rate, N, tks=tks)
    return {k: L.z_cat(q)["z"].astype(np.float16) for k, q in Q.items()}


def room_tone(n: int, rng) -> np.ndarray:
    """Nen mau doc -5 dB / oct, PSD dai 0,3-1 kHz ~ U(-74, -67) dB (welch, do tren tep ky: san 0,3-1 kHz -66,5..-74,7 dB so tep that -70..-81)."""
    from scipy.signal import welch
    f = np.fft.rfftfreq(n, 1 / 16000); g = np.maximum(f, 50.0) ** (-5 / 6.02 / 2)
    v = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * g, n)
    fr, P = welch(v, 16000, nperseg=512); cur = 10 * np.log10(P[(fr >= 300) & (fr < 1000)].mean())
    return v * 10 ** ((rng.uniform(-74, -67) - cur) / 20)


def tay(x: np.ndarray, kieu: str) -> np.ndarray:
    if kieu == "chuan_hoa":
        y = x * (10 ** (-3 / 20) / (np.abs(x).max() + 1e-9))
    else:
        c, br = kieu.split("_"); enc = {"aac": "-c:a aac -f adts", "mp3": "-c:a libmp3lame -f mp3"}[c]
        cmd = (f"ffmpeg -v error -f s16le -ar 16000 -ac 1 -i pipe:0 -b:a {br}k {enc} pipe:1 | "
               f"ffmpeg -v error -i pipe:0 -f s16le -ar 16000 -ac 1 pipe:1")
        raw = subprocess.run(cmd, shell=True, input=(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes(), capture_output=True, check=True).stdout
        y = np.frombuffer(raw, "<i2").astype(np.float64) / 32767
    return np.round(np.clip(y, -1, 1) * 32767) / 32767


def cat(x: np.ndarray, rng) -> tuple:
    """Cat o khoang lang dai + diem qua 0 + lam muot (giong bac ky). Tra (y, moc s, fade ms)."""
    r = np.sqrt((x[: len(x) // 320 * 320].reshape(-1, 320) ** 2).mean(1)); th = np.percentile(r, 25); lang = r <= th
    i0 = int(rng.uniform(0.15, 0.6) * len(r)); c = [j for j in range(len(r)) if lang[j]]
    a = min(c, key=lambda j: abs(j - i0)) if c else i0
    cb = [j for j in c if 12 <= j - a <= 75] or list(range(a + 12, min(a + 75, len(r) - 1)))
    b = cb[int(rng.integers(len(cb)))]
    zc = np.where(np.diff(np.signbit(x)))[0]
    A, Bm = (int(zc[np.argmin(np.abs(zc - p))]) if len(zc) else p for p in (a * 320 + 160, b * 320 + 160))
    fade = float(rng.choice([20.0, 30.0, 50.0])); Lf = int(fade * 16)
    ra = np.linspace(1, 0, Lf); y = np.concatenate([x[:A - Lf], x[A - Lf:A] * ra + x[Bm:Bm + Lf] * (1 - ra), x[Bm + Lf:]])
    return y, (A - Lf / 2) / 16000, fade


def ds_sim() -> list:
    """[(id, wav, src, kind, fold)] tep that (luoi_moi.ds) + tep xoa_loi_ky."""
    import luoi_moi as LM
    from experts.P4 import common as C
    it = C.items_nat(); man = {e["id"]: e["meta"] for e in json.load(open(os.path.join(KHO, "data_labels", "v6", "natvi", "manifest.json"), encoding="utf-8"))}
    return [(i, w, s, k, man[i].get("fold")) for i, w, s, k in LM.ds() if it[i]["real"] or k == "xoa_loi_ky"]


def trich(a) -> None:
    import soundfile as sf
    import luoi_moi as LM
    os.makedirs(CD, exist_ok=True); D = [x for j, x in enumerate(ds_sim()) if j % a.nshard == a.shard]
    sim, ky, t0, giay = [], {}, time.time(), 0.0
    for j, (i, w, s, kind, fold) in enumerate(D):
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000; rate, N = LM.GT[s]; hop = N / rate; giay += len(x) / sr
        if kind == "xoa_loi_ky":
            ky[i] = {"src": s, "hop": hop, "z": zs(x, rate, N)}; continue
        rng = np.random.default_rng(zlib.crc32(i.encode()))
        sim.append({"id": i, "src": s, "fold": fold, "loai": "sach", "hop": hop, "z": zs(x, rate, N)})
        for kieu in rng.choice(TAY, 2, replace=False):
            y, moc, fade = cat(x, rng); n0 = room_tone(len(x), rng)
            sim.append({"id": i, "src": s, "fold": fold, "loai": "cat", "tay": kieu, "fade": fade, "moc": moc, "hop": hop, "z": zs(tay(y + n0[:len(y)], kieu), rate, N)})
            sim.append({"id": i, "src": s, "fold": fold, "loai": "doi", "tay": kieu, "hop": hop, "z": zs(tay(x + n0, kieu), rate, N)})
        if j % 25 == 0:
            print(f"  {j}/{len(D)} tep, {giay:.0f} s am goc, {time.time() - t0:.0f} s", flush=True)
    for ten, v in (("sim", sim), ("ky", ky)):
        p = os.path.join(CD, f"{ten}_s{a.shard}of{a.nshard}.pkl"); pickle.dump(v, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich {a.shard}/{a.nshard}: {len(D)} tep, {len(sim)} ban, {len(ky)} ky, {time.time() - t0:.0f} s", flush=True)


def trich_mu(a) -> None:
    """Buoc 4: z cua thong ke chot a.tk cho MOI tep natvi goc khong VSS (luoi_moi.ds), 4 gia thuyet codec dat truoc (luoi_gpu.H, khong dung nhan nguon)
    -> cache/n1206_luoir/s{j}of{m}.pkl {id: [(rate, N, hop, z f16), ...]} (cung dang n1205_luoimu/all.pkl); gop -> all.pkl."""
    import soundfile as sf
    import luoi_gpu as LG
    import luoi_moi as LM
    cd = os.path.join(KHO, "experts", "P4", "cache", "n1206_luoir"); os.makedirs(cd, exist_ok=True)
    D = [x for j, x in enumerate(LM.ds()) if j % a.nshard == a.shard]; out, t0 = {}, time.time()
    for j, (i, w, s, _) in enumerate(D):
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000
        out[i] = [(rate, N, N / rate, zs(x, rate, N, (a.tk,))[a.tk]) for rate, N in LG.H]
        if j % 100 == 0:
            print(f"  {j}/{len(D)} tep, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(cd, f"s{a.shard}of{a.nshard}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich_mu {a.tk} {a.shard}/{a.nshard}: {len(D)} tep, {time.time() - t0:.0f} s -> {p}", flush=True)


def gop(a) -> None:
    cd = os.path.join(KHO, "experts", "P4", "cache", "n1206_luoir"); S = {}
    for p in sorted(glob.glob(os.path.join(cd, f"s*of{a.nshard}.pkl"))):
        S.update(pickle.load(open(p, "rb")))
    p = os.path.join(cd, "all.pkl"); pickle.dump(S, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(f"gop {len(S)} tep -> {p}")


def diag(a) -> None:
    """DO NHAY (khong dat truoc, khong duoc chon; sau khi R1 truot): buoc nao cua chuoi ky xoa luoi nguon. 30 tep that celeb + 15 vox (moi fold),
    moi tep 1 vet cat; dieu kien: cat tron / + room tone (muc ky, -10 dB, -20 dB) / + tay khong room tone / day du. Bao zg (luoi ca tep) va z cuc bo +-0,5 s."""
    import soundfile as sf
    import luoi_moi as LM
    D = [x for x in ds_sim() if x[3] != "xoa_loi_ky"]; D = [x for x in D if x[2] == "celeb"][::7][:30] + [x for x in D if x[2] == "vox"][::4][:15]
    DK = ("cat", "cat+rt-20", "cat+rt-10", "cat+rt", "cat+aac_128", "cat+aac_64", "cat+mp3_96", "cat+chuan_hoa", "cat+rt+aac_128", "cat+rt+chuan_hoa")
    R = {(s, d, tk): [] for s in ("celeb", "vox") for d in DK for tk in TK}; t0 = time.time()
    for i, w, s, _, _ in D:
        x, _ = sf.read(w, dtype="float64"); rate, N = LM.GT[s]; rng = np.random.default_rng(zlib.crc32(i.encode())); y, moc, _ = cat(x, rng)
        y = np.round(y * 32767) / 32767; n0 = room_tone(len(y), rng)
        for d in DK:
            v = y + (n0 * {"cat+rt-20": 0.1, "cat+rt-10": 0.316}.get(d, 1.0) if "rt" in d else 0)
            k = d.split("+")[-1]; v = tay(v, k) if k in TAY else np.round(np.clip(v, -1, 1) * 32767) / 32767
            Q = mdct_tk(L.len_tan(v, rate), rate, N)
            for tk, q in Q.items():
                r = L.z_cat(q); z = r["z"]; hop = N / rate
                R[(s, d, tk)].append((r["zg"], float(z[max(int((moc - .5) / hop), 0): int((moc + .5) / hop) + 1].max())))
        print(f"  {i} {time.time() - t0:.0f} s", flush=True)
    print("| nguon | dieu kien | " + " | ".join(f"{tk}: zg tv / co luoi / z moc tv / z moc>=5" for tk in TK) + " |")
    for (s, d) in dict.fromkeys((s, d) for s, d, _ in R):
        print(f"| {s} | {d} | " + " | ".join(f"{np.median([u[0] for u in R[(s, d, tk)]]):.1f} / {np.mean([u[0] >= 8 for u in R[(s, d, tk)]]):.2f} / "
                                              f"{np.median([u[1] for u in R[(s, d, tk)]]):.2f} / {np.mean([u[1] >= 5 for u in R[(s, d, tk)]]):.2f}" for tk in TK) + " |", flush=True)


def _auc(p: np.ndarray, n: np.ndarray) -> float:
    from scipy.stats import mannwhitneyu
    return float(mannwhitneyu(p, n).statistic / (len(p) * len(n)))


def zmax(r: dict, tk: str, t0: float | None = None, t1: float | None = None) -> float:
    z = np.asarray(r["z"][tk], np.float32)
    if t0 is not None:
        z = z[max(int(t0 / r["hop"]), 0): int(t1 / r["hop"]) + 1]
    return float(z.max()) if len(z) else 0.0


def chon(a) -> None:
    S = [r for p in sorted(glob.glob(os.path.join(CD, "sim_s*of*.pkl"))) for r in pickle.load(open(p, "rb"))]
    print(f"{len(S)} ban; | tk | phan | nguong 0,5 % (sach) | bat moc ±0,5 s | doi bao (ca tep) | AUC cat/doi ca tep | AUC theo tay (chuan_hoa / aac_128 / aac_64 / mp3_96) |")
    for tk in TK:
        for ten, fs in (("hoc 1-4", {1, 2, 3, 4}), ("kiem 0", {FOLD_KIEM})):
            R = [r for r in S if r["fold"] in fs]; sach = np.array([zmax(r, tk) for r in R if r["loai"] == "sach"])
            th = float(np.quantile(sach, 0.995, method="higher"))
            C_ = [r for r in R if r["loai"] == "cat"]; Dd = [r for r in R if r["loai"] == "doi"]
            bat = np.mean([zmax(r, tk, r["moc"] - .5, r["moc"] + .5) >= th for r in C_]); fa = np.mean([zmax(r, tk) >= th for r in Dd])
            au = _auc(np.array([zmax(r, tk) for r in C_]), np.array([zmax(r, tk) for r in Dd]))
            per = [_auc(np.array([zmax(r, tk) for r in C_ if r["tay"] == k]), np.array([zmax(r, tk) for r in Dd if r["tay"] == k])) for k in TAY]
            print(f"| {tk} | {ten} | {th:.2f} | {bat:.3f} | {fa:.3f} | {au:.3f} | " + " / ".join(f"{v:.3f}" for v in per) + " |", flush=True)


def r2(a) -> None:
    """Chep logic luoi_moi.danh_gia: nguong 0,5 % «higher» tren z max tep that (ban sach, gop fold), moi ky that ±0,5 s."""
    import collections
    from experts.P4 import common as C
    from v6.boundary import fuse9 as F9, fusion as F
    from v6.natural import req_check as RC
    tk = a.tk; S = [r for p in sorted(glob.glob(os.path.join(CD, "sim_s*of*.pkl"))) for r in pickle.load(open(p, "rb"))]
    K = {}
    for p in sorted(glob.glob(os.path.join(CD, "ky_s*of*.pkl"))):
        K.update(pickle.load(open(p, "rb")))
    sach = {r["id"]: r for r in S if r["loai"] == "sach"}; zt = np.array([zmax(r, tk) for r in sach.values()])
    th = float(np.quantile(zt, 0.995, method="higher"))
    items = C.items_nat(); b = "gt_p4_ghep_xoa_v1_0412nm"; ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS); REC = {r["id"]: r for r in ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))}
    g = collections.defaultdict(lambda: np.zeros(5)); tay_of = {}
    man = {e["id"]: e["meta"] for e in json.load(open(os.path.join(KHO, "data_labels", "v6", "natvi", "manifest.json"), encoding="utf-8"))}
    for i, r in K.items():
        rr = REC.get(i)
        if rr is None or rr["final"] == "04":
            continue
        tay_of[i] = next((t for t in man[i]["thu_thuat"] if t.startswith("tay_")), "-")
        xs = [x for x in (rr["rows"] or []) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
        for e in rr["_m"].get("edits") or []:
            if not RC.is_segment(e) or RC.edit_type(e) != "xoa":
                continue
            j = RC.joint_of(e); hit = any(RC.seg_match(e, x, "xoa") for x in xs); l5 = zmax(r, tk, j - 0.5, j + 0.5) >= th
            for k in (r["src"], tay_of[i], "TẤT CẢ"):
                g[k] += [1, hit, l5, (not hit) and l5, hit or l5]
    L_ = [f"tk {tk}, nguong 0,5 % = {th:.3f} ({len(zt)} tep that; z max tep that p99 {np.quantile(zt, .99):.2f}, max {zt.max():.2f}); "
          f"so tep that co z >= nguong: {(zt >= th).sum()}", "", "| nhom | moi | he thong bat | luoi ±0,5 s | luoi bat trong so DANG SOT | hop |", "|---|---|---|---|---|---|"]
    L_ += [f"| {k} | {v[0]:.0f} | {v[1]:.0f} | {v[2]:.0f} | {v[3]:.0f} / {v[0] - v[1]:.0f} | {v[4]:.0f} |" for k, v in sorted(g.items())]
    zk = np.array([zmax(r, tk) for r in K.values()])
    L_ += ["", f"z max ca tep ky: trung vi {np.median(zk):.2f}, p90 {np.quantile(zk, .9):.2f}; tep ky co z max >= nguong: {(zk >= th).sum()} / {len(zk)}"]
    print("\n".join(L_)); open(os.path.join(CD, f"r2_{tk}.md"), "w", encoding="utf-8").write("\n".join(L_) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich", "chon", "r2", "thu", "trich_mu", "gop", "diag"]); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--tk", default="lg")
    a = ap.parse_args()
    if a.cmd == "thu":   # tu kiem: q0 GPU == luoi.ma_tran (CPU) tren 1 tep ngan; cat/tay chay duoc
        import soundfile as sf
        D = ds_sim(); i, w, s, _, _ = next(x for x in D if x[2] == "celeb" and x[3] == "nguyen_ban")
        x, _ = sf.read(w, dtype="float64"); x = x[:16000 * 4]; rate, N = 48000, 576; xu = L.len_tan(x, rate)
        Q = mdct_tk(xu, rate, N); q = L.ma_tran(xu, rate, N); print("max|dq0|", float(np.abs(Q["q0"] - q).max()), Q["lg"].shape)
        rng = np.random.default_rng(0); y, moc, fade = cat(x, rng); print("cat", len(x), len(y), moc, fade)
        for k in TAY:
            print(k, len(tay(y + room_tone(len(y), rng), k)))
    else:
        {"trich": trich, "chon": chon, "r2": r2, "trich_mu": trich_mu, "gop": gop, "diag": diag}[a.cmd](a)
