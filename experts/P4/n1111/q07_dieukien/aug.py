# -*- coding: utf-8 -*-
"""q07_dieukien Y 1 (lanes/P4/nghien_cuu_1111b/q07_dieukien.md §4): hoc lai thanh vien khac nen A1 (whisper, a1.py) va A2 (Zipformer, a2z.py)
voi TANG CUONG DIEU KIEN, goi lai hoc() cua a1 / a2z (khong sua) qua bien moi truong M01_CD / M01Z_CD tro vao bang ung vien NHAN DOI:
hang 0..N-1 = cua so goc (y het cache m01), hang N..2N-1 = cung ung vien tren ban DIEU KIEN cua tep (mot dieu kien / tep, RNG crc32(id) ^ 0x07):
  50 %  kenh app: ban k04 da sinh san (experts/P4/cache/n1011_k04_kenh/kenh, NS 1/3 + AGC + AAC/opus/AMR-WB + mat goi; KHONG NS2 cua bo cham)
  con lai: on ngan hang m08 on/train (MS-SNSD / DEMAND, khong giao on/test cua m08_dieukien2, khong MUSAN-60), SNR U(5, 20) dB
Khong dung p4_dieukien / p4_dieukien_kenh / m08_dieukien2 de hoc hay chon; cac bo nay chi de DO (cham_dk / t45).
  sinh [--lim N]     : bang + mel (A1) + fbank (A2) nhan doi -> cache/n1111_q07_dieukien/{hoc,hocz} (smoke: --lim -> .../smoke)
  tach               : du doan OOF tren hang goc -> pred_<tv>.npy (theo ung.pkl m01) + AUC goc / dieu kien moi fold
  gop                : gop muon nhu a2z.gop (lam 0,5 / thanh vien) -> experts/P4/oof/q07_{a1aug,zipaug,zipwhaug}_<nen>.pkl
  cham_dk [--lim N]  : GPU: cham tep dieu kien vi bang A1 / A2 goc + aug (OOF theo person_fold) -> cache/.../dk/*.pkl
  t45                : T4.5 ghep vi (do_dieu_kien.nguong / cham_tep) cho nen / a1 / a1aug / zip / zipaug / zipwh / zipwhaug -> bang md
  selftest"""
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402

Q7 = os.path.join(C.P4, "cache", "n1111_q07_dieukien")
M01 = os.path.join(C.P4, "cache", "n1111_m01_nen_vi")
K04 = os.path.join(C.P4, "cache", "n1011_k04_kenh", "kenh")
ON = os.path.join(C.P4, "cache", "n1111_m08_kenh", "on", "train")
NENS = ("vft4v", "vft4vs1", "vft4vs2")
TAG = "q07"
LAM = 0.5
SR = 16000
DKS = [("p4_dieukien", "vang03"), ("p4_dieukien", "on10"), ("p4_dieukien_kenh", "app_zalo_tin_nhan"), ("p4_dieukien_kenh", "app_goi_ghi_lai"),
       ("m08_dieukien2", "on10b"), ("m08_dieukien2", "on10c"), ("m08_dieukien2", "app_zalo_tin_nhan"), ("m08_dieukien2", "app_goi_ghi_lai")]


def _mods():
    """a1 / a2z voi CD mac dinh cua m01 (chi dung ham thuan + mo_hinh)."""
    os.environ.pop("M01_CD", None); os.environ.pop("M01Z_CD", None)
    from experts.P4.n1111.m01_nen_vi import a1 as A, a2z as Z
    assert A.CD == M01 and Z.CD == os.path.join(M01, "a2z"), (A.CD, Z.CD)
    return A, Z


# ---------------------------------------------------------------- tang cuong (ham thuan theo id)
def chon(i: str, co_k04: bool, n_on: int) -> tuple:
    rng = np.random.default_rng(zlib.crc32(i.encode()) ^ 0x07)
    u, j, snr, off = rng.random(), int(rng.integers(n_on)), float(rng.uniform(5, 20)), float(rng.random())
    return ("kenh",) if (co_k04 and u < 0.5) else ("on", j, snr, off)


def tron_on(x: np.ndarray, nz: np.ndarray, snr: float, off: float) -> np.ndarray:
    n = len(x); k = int(off * len(nz))
    z = np.resize(np.roll(nz, -k), n).astype(np.float32)
    px, pz = float((x ** 2).mean()) + 1e-12, float((z ** 2).mean()) + 1e-12
    y = x + z * np.sqrt(px / pz / 10 ** (snr / 10))
    pk = float(np.abs(y).max())
    return (y / pk * 0.999 if pk > 0.999 else y).astype(np.float32)


def bien(i: str, x: np.ndarray, ons: list, k04: set) -> tuple[np.ndarray, str]:
    import soundfile as sf
    c = chon(i, i in k04, len(ons))
    if c[0] == "kenh":
        y, sr = sf.read(os.path.join(K04, i + ".flac"), dtype="float32")
        assert sr == SR
        y = y.mean(1) if y.ndim > 1 else y
        return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)].astype(np.float32), "kenh"
    return tron_on(x, ons[c[1]], c[2], c[3]), f"on{c[2]:.0f}"


def nap_on() -> list:
    import soundfile as sf
    fs = sorted(glob.glob(os.path.join(ON, "*.wav")))
    assert len(fs) >= 50, (ON, len(fs))
    out = []
    for f in fs:
        y, sr = sf.read(f, dtype="float32"); assert sr == SR
        out.append(y.mean(1) if y.ndim > 1 else y)
    return out


# ---------------------------------------------------------------- sinh bang nhan doi
def sinh(a) -> None:
    A, Z = _mods()
    tab = pickle.load(open(os.path.join(M01, "ung.pkl"), "rb")); N0 = len(tab["id"])
    ids = list(dict.fromkeys(tab["id"].tolist()))
    if a.lim:
        ids = ids[:: max(1, len(ids) // a.lim)][: a.lim]
    keep = set(ids); idx = np.array([k for k in range(N0) if tab["id"][k] in keep], np.int64); N = len(idx)
    dh, dz = (os.path.join(Q7, "smoke", "hoc"), os.path.join(Q7, "smoke", "hocz")) if a.lim else (os.path.join(Q7, "hoc"), os.path.join(Q7, "hocz"))
    os.makedirs(dh, exist_ok=True); os.makedirs(dz, exist_ok=True)
    M0 = np.load(os.path.join(M01, "mel.npy"), mmap_mode="r"); F0 = np.load(os.path.join(M01, "a2z", "fb.npy"), mmap_mode="r")
    K0 = np.load(os.path.join(M01, "a2z", "kz.npy"))
    assert len(M0) == N0 == len(F0) == len(K0), (len(M0), N0, len(F0))
    Mm = np.lib.format.open_memmap(os.path.join(dh, "mel.npy.tmp"), "w+", np.float16, (2 * N,) + M0.shape[1:])
    Fm = np.lib.format.open_memmap(os.path.join(dz, "fb.npy.tmp"), "w+", np.float16, (2 * N,) + F0.shape[1:])
    kz = np.zeros(2 * N, np.int64); kz[:N] = K0[idx]
    for s in range(0, N, 2000):                                          # nua dau = cache m01 nguyen ban
        e = min(s + 2000, N); Mm[s:e] = M0[idx[s:e]]; Fm[s:e] = F0[idx[s:e]]
    items = C.items_nat(); ons = nap_on(); k04 = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(K04, "*.flac"))}
    pos = {int(g): k for k, g in enumerate(idx)}; F = A.fe(); kieu = collections.Counter(); t0 = time.time()
    rows = collections.defaultdict(list)
    for g in idx:
        rows[tab["id"][g]].append(int(g))
    for n, i in enumerate(ids):
        r = np.array(rows[i]); x = A.doc_wav(items[i]["wav"])
        y, kk_ = bien(i, x, ons, k04); kieu[kk_[:4]] += 1
        W, st, kk = A.cua_so(len(y), tab["t"][r]); M = A.mel(F, [y[s:s + W] for s in st])
        assert M.shape[1:] == M0.shape[1:], (i, M.shape)
        W2, st2, kk2 = Z.cua_so(len(y), tab["t"][r]); Fz = Z.fbank([y[s:s + W2] for s in st2])
        for q, g in enumerate(r):
            j = N + pos[int(g)]
            Mm[j] = M[q].astype(np.float16)
            fz = np.zeros(F0.shape[1:], np.float16); fz[: Fz.shape[1]] = Fz[q, :200]; Fm[j] = fz
            kz[j] = Z.k_ra([kk2[q]])[0]
        if n % 500 == 0:
            print(f"  {n}/{len(ids)} tep, {time.time() - t0:.0f}s, {dict(kieu)}", flush=True)
    Mm.flush(); Fm.flush(); del Mm, Fm
    os.replace(os.path.join(dh, "mel.npy.tmp"), os.path.join(dh, "mel.npy")); os.replace(os.path.join(dz, "fb.npy.tmp"), os.path.join(dz, "fb.npy"))
    np.save(os.path.join(dz, "kz.npy"), kz)
    t2 = {k: np.concatenate([np.asarray(v)[idx], np.asarray(v)[idx]]) for k, v in tab.items()}
    t2["aug"] = np.r_[np.zeros(N, bool), np.ones(N, bool)]; t2["goc"] = np.r_[idx, idx]
    pickle.dump(t2, open(os.path.join(dh, "ung.pkl"), "wb"))
    print(f"sinh: {len(ids)} tep, {N} ung vien x 2 -> {dh}, {dz}; dieu kien {dict(kieu)}; {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- du doan goc -> theo ung.pkl m01
TV = {"a1aug": ("hoc", ""), "zipaug": ("hocz", "")}


def tach(a) -> None:
    from sklearn.metrics import roc_auc_score
    base = os.path.join(Q7, "smoke") if a.smoke else Q7
    t2 = pickle.load(open(os.path.join(base, "hoc", "ung.pkl"), "rb")); N0 = len(pickle.load(open(os.path.join(M01, "ung.pkl"), "rb"))["id"])
    for tv, (d, _) in TV.items():
        p2 = np.full(len(t2["id"]), np.nan)
        for f in range(5):
            fp = os.path.join(base, d, f"pred{TAG}_f{f}.npy")
            if os.path.exists(fp):
                x = np.load(fp); p2[x[0].astype(int)] = x[1]
        out = np.full(N0, np.nan); g = ~t2["aug"]; out[t2["goc"][g]] = p2[g]
        np.save(os.path.join(base, f"pred_{tv}.npy"), out)
        L = []
        for f in range(5):
            m = (t2["fold"] == f) & t2["vi"] & ~np.isnan(p2)
            if not m.any():
                continue
            au = [roc_auc_score(t2["y"][m & k], p2[m & k]) if len(np.unique(t2["y"][m & k])) == 2 else float("nan") for k in (~t2["aug"], t2["aug"])]
            L.append(f"f{f} vi goc {au[0]:.3f} / dk {au[1]:.3f}")
        print(f"tach {tv}: {int((~np.isnan(out)).sum())}/{N0} ung vien co du doan; AUC ung vien " + "; ".join(L))


# ---------------------------------------------------------------- gop muon (y het a2z.gop, thanh vien tuy y)
def preds(ten: str) -> np.ndarray:
    A, Z = _mods()
    if ten == "a1":
        return A.nap_pred("")
    if ten == "zip":
        return Z.nap_pred(Z.CD, "")
    return np.load(os.path.join(Q7, f"pred_{ten}.npy"))


BAN = {"a1aug": ["a1aug"], "zipaug": ["zipaug"], "zipwhaug": ["zipaug", "a1aug"],
       "a1": ["a1"], "zip": ["zip"], "zipwh": ["zip", "a1"]}


def hang_so(tab, lv, mem) -> dict:
    ok = np.isfinite(lv) & np.all([~np.isnan(x) for x in mem], 0)
    thatvi = tab["vi"] & tab["real"] & ~tab["vss"] & ok
    cst = {}
    for f in range(5):
        r = thatvi & (tab["fold"] != f); sv = np.percentile(lv[r], 99) - np.median(lv[r])
        cst[f] = [(sv, float(np.median(x[r])), float(np.percentile(x[r], 99) - np.median(x[r]))) for x in mem]
    return cst


def ap_gop(s: np.ndarray, f: int, cst: dict, diem) -> np.ndarray:
    """s (T, >=2) cot 0 nen; diem(t) -> list diem thanh vien | None. Chi doi dinh co du doan; hai khung ke cung ti le."""
    A, _ = _mods()
    s = np.asarray(s, np.float32).copy(); c0 = s[:, 0].copy(); nc = c0.copy(); D = A.dinh(c0); Ds = set(D.tolist())
    for t in D:
        xs = diem(int(t))
        if xs is None:
            continue
        add = sum(LAM * sv * (x - md) / sp for x, (sv, md, sp) in zip(xs, cst[f]))
        p = 1 / (1 + np.exp(-(A._lg(c0[t]) + add))); nc[t] = p
        for d in (-1, 1):
            if 0 <= t + d < len(nc) and (t + d) not in Ds:
                nc[t + d] = min(c0[t + d] * p / c0[t], p)
    s[:, 0] = nc
    return s


def gop(a) -> None:
    A, _ = _mods()
    tab = pickle.load(open(os.path.join(M01, "ung.pkl"), "rb")); items = C.items_nat()
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    for ban in a.ban:
        mem = [preds(m) for m in BAN[ban]]
        for nen in NENS:
            v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb"))
            pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
            lv = np.where(pv > 2e-4, A._lg(pv), np.nan); cst = hang_so(tab, lv, mem)
            out, nthay = {}, 0
            for i, s in v.items():
                it = items.get(i)
                if it is not None and it["meta"].get("lang") == "vi" and it["set"] in C.NAT and it["cfg"] == "goc":
                    def dm(t, i=i):
                        k = key.get((i, t))
                        return None if k is None or np.isnan(lv[k]) or any(np.isnan(x[k]) for x in mem) else [x[k] for x in mem]
                    s = ap_gop(s, int(it["fold"]), cst, dm); nthay += 1
                out[i] = np.asarray(s, np.float32)
            p = C.save_oof(f"q07_{ban}_{nen}", out)
            print(f"gop {ban} {nen}: {nthay} tep vi -> {p}", flush=True)


# ---------------------------------------------------------------- cham tep dieu kien (GPU), chi do
def man(bo: str) -> list:
    return json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))


def cond_of(r: dict) -> str:
    return r["id"][: -len(r["src"]) - 1].split("_", 1)[1]


def cham_dk(a) -> None:
    import torch
    A, Z = _mods()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(1)
    base = os.path.join(Q7, "smoke") if a.smoke else Q7
    od = os.path.join(base, "dk"); os.makedirs(od, exist_ok=True)
    F = A.fe(); t0 = time.time()
    W1, W2 = {}, {}                                                       # (bo, cond) -> list (id, t, fold, mel, fb, k1, k2)
    for bo, cond in DKS:
        V = [pickle.load(open(p, "rb")) for n in NENS if os.path.exists(p := os.path.join(C.OOF_DIR, f"{n}_{bo}.pkl"))]
        rec = [r for r in man(bo) if r["meta"]["lang"] == "vi" and cond_of(r) == cond and all(r["id"] in v for v in V)]
        if a.lim:
            rec = rec[: a.lim]
        L = []
        for r in rec:
            T = min(len(v[r["id"]]) for v in V)
            ts = np.unique(np.concatenate([A.dinh(np.asarray(v[r["id"]][:T, 0], np.float32)) for v in V]))
            if not len(ts):
                continue
            x = A.doc_wav(os.path.normpath(os.path.join(C.D.V4, r["wav"])))
            w1, s1, k1 = A.cua_so(len(x), ts); w2, s2, k2 = Z.cua_so(len(x), ts)
            if w1 < A.L or w2 < Z.L:
                continue
            M = A.mel(F, [x[s:s + w1] for s in s1]).astype(np.float16); Fz = Z.fbank([x[s:s + w2] for s in s2])
            fb = np.zeros((len(ts), 200, 80), np.float16); fb[:, : Fz.shape[1]] = Fz[:, :200]
            L.append((r["id"], ts, C.D.person_fold(r["meta"]), M, fb, k1, Z.k_ra(k2)))
        W1[(bo, cond)] = L
        print(f"  cua so {bo}/{cond}: {len(L)} tep, {sum(len(l[1]) for l in L)} ung vien, {time.time() - t0:.0f}s", flush=True)
    res = {(bo, c, m): {} for bo, c in DKS for m in ("a1", "a1aug", "zip", "zipaug")}
    for f in range(5):
        mods = {}
        for m, (mk, pth) in {"a1": (A.mo_hinh, os.path.join(M01, f"m_f{f}.pt")), "a1aug": (A.mo_hinh, os.path.join(base, "hoc", f"m{TAG}_f{f}.pt")),
                             "zip": (lambda d: Z.mo_hinh(d, nap=False), os.path.join(M01, "a2z", f"m_f{f}.pt")),
                             "zipaug": (lambda d: Z.mo_hinh(d, nap=False), os.path.join(base, "hocz", f"m{TAG}_f{f}.pt"))}.items():
            if not os.path.exists(pth):
                continue
            mo = mk(dev); mo.load_state_dict(torch.load(pth, map_location=dev, weights_only=True)); mo.eval(); mods[m] = mo
        with torch.no_grad():
            for (bo, cond), L in W1.items():
                for (i, ts, fo, M, fb, k1, k2) in L:
                    if fo != f:
                        continue
                    for m, mo in mods.items():
                        if m.startswith("a1"):
                            o = mo(torch.from_numpy(M.astype(np.float32)).to(dev), torch.from_numpy(k1).to(dev))
                        else:
                            o = mo(torch.from_numpy(fb.astype(np.float32)).to(dev), torch.from_numpy(k2).to(dev))
                        for t, s in zip(ts, o.cpu().numpy()):
                            res[(bo, cond, m)][(i, int(t))] = float(s)
        print(f"  fold {f}: {sorted(mods)} xong, {time.time() - t0:.0f}s", flush=True)
        del mods
    for (bo, c, m), d in res.items():
        pickle.dump(d, open(os.path.join(od, f"{bo}__{c}__{m}.pkl"), "wb"))
    print(f"cham_dk: {sum(len(d) for d in res.values())} diem -> {od}, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- T4.5 (do_dieu_kien), chi do
NAT_OOF = {"a1": "m01_nen_vi_{n}", "zip": "m01_a2z_zip_{n}", "zipwh": "m01_a2z_zipwh_{n}", "a1aug": "q07_a1aug_{n}", "zipaug": "q07_zipaug_{n}", "zipwhaug": "q07_zipwhaug_{n}"}


def t45(a) -> None:
    from experts.P4 import do_dieu_kien as DK
    A, _ = _mods()
    tab = pickle.load(open(os.path.join(M01, "ung.pkl"), "rb")); items = C.items_nat()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    P = {m: preds(m) for m in ("a1", "zip", "a1aug", "zipaug")}
    od = os.path.join(Q7, "dk"); cnt = collections.defaultdict(lambda: [0, 0])
    for nen in NENS:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv = np.where(pv > 2e-4, A._lg(pv), np.nan)
        ban = {"nen": (v, None)}
        for b, mem in BAN.items():
            p = os.path.join(C.OOF_DIR, NAT_OOF[b].format(n=nen) + ".pkl")
            if os.path.exists(p):
                ban[b] = (pickle.load(open(p, "rb")), hang_so(tab, lv, [P[m] for m in mem]))
        th = {b: DK.nguong(x[0], real) for b, x in ban.items()}
        for bo, cond in DKS:
            bp = os.path.join(C.OOF_DIR, f"{nen}_{bo}.pkl")
            dd = {m: pickle.load(open(q, "rb")) for m in ("a1", "a1aug", "zip", "zipaug") if os.path.exists(q := os.path.join(od, f"{bo}__{cond}__{m}.pkl"))}
            if not os.path.exists(bp) or not dd:
                continue
            vc = pickle.load(open(bp, "rb")); ids = {i for d in dd.values() for i, _ in d}
            for r in man(bo):
                if r["id"] not in ids or r["src"] not in v:
                    continue
                f = C.D.person_fold(r["meta"]); op = DK.op_of(r["kind"])
                for b, (vn, cst) in ban.items():
                    if b != "nen" and any(m not in dd for m in BAN[b]):
                        continue
                    sd = vc[r["id"]] if b == "nen" else ap_gop(vc[r["id"]], f, cst, lambda t, i=r["id"], b=b: (
                        None if any((i, t) not in dd[m] for m in BAN[b]) else [dd[m][(i, t)] for m in BAN[b]]))
                    for nm, s in (("goc", vn[r["src"]]), ("dk", sd)):
                        bat, bao = DK.cham_tep(s, th[b][("vi", f)], r["meta"])
                        c = cnt[(bo, cond, b, nen, nm, op)]; c[1] += 1; c[0] += bool(bao if op == "that" else bat)
        print(f"t45 {nen} xong", flush=True)
    bans = ["nen", "a1", "a1aug", "zip", "zipaug", "zipwh", "zipwhaug"]
    L = ["| bộ / dk | thao tác | " + " | ".join(bans) + " |", "|---|---|" + "---|" * len(bans)]
    for bo, cond in DKS:
        for op in ("thay", "chen", "that"):
            row = []
            for b in bans:
                g = [cnt.get((bo, cond, b, n, "goc", op), [0, 0]) for n in NENS]; d = [cnt.get((bo, cond, b, n, "dk", op), [0, 0]) for n in NENS]
                G, Dd = [sum(x[0] for x in g), sum(x[1] for x in g)], [sum(x[0] for x in d), sum(x[1] for x in d)]
                if not G[1]:
                    row.append("–"); continue
                row.append(f"{Dd[0]}" if op == "that" else f"×{(Dd[0] / Dd[1]) / (G[0] / G[1]):.2f} ({Dd[0]}/{G[0]})" if G[0] and Dd[1] else "nan")
            L.append(f"| {bo.replace('p4_dieukien', 'p4dk')} / {cond} | {'vu oan tệp thật' if op == 'that' else op} | " + " | ".join(row) + " |")
    out = "\n".join(L) + "\n"
    open(os.path.join(Q7, "t45.md"), "w", encoding="utf-8").write(out); pickle.dump(dict(cnt), open(os.path.join(Q7, "t45.pkl"), "wb"))
    print(out)


def selftest() -> None:
    assert chon("abc", True, 10) == chon("abc", True, 10)
    ks = collections.Counter(chon(f"id{k}", True, 10)[0] for k in range(2000))
    assert 0.45 < ks["kenh"] / 2000 < 0.55, ks
    assert all(chon(f"id{k}", False, 10)[0] == "on" for k in range(50))
    x = np.random.default_rng(0).normal(size=16000).astype(np.float32) * 0.1; nz = np.random.default_rng(1).normal(size=5000).astype(np.float32)
    y = tron_on(x, nz, 10.0, 0.3); r = 10 * np.log10((x ** 2).mean() / ((y - x) ** 2).mean())
    assert len(y) == len(x) and abs(r - 10) < 0.2, r
    print("aug selftest dat")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--lim", type=int, default=0); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ban", nargs="*", default=["a1aug", "zipaug", "zipwhaug"])
    a = ap.parse_args()
    {"sinh": sinh, "tach": tach, "gop": gop, "cham_dk": cham_dk, "t45": t45, "selftest": lambda a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
