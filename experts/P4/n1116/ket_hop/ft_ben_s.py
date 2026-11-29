# -*- coding: utf-8 -*-
"""ket_hop: BAN SAO ft_ben/ft_ben.py (17/11), chi them SEED: FT_SEED (ssl_ft.SEED: khoi tao dau) + thu tu lo hoc (rng + 100000*SEED, nhu ssl_ft);
hoc ghi m_<tag>_f*.pt / oof_<tag>_f*.npz vao cache/n1117_ket_hop (doc dac trung tu cache/n1116_ft_ben). FT_SEED 0 = y nhu ft_ben.
ft_ben (lanes/P4/moi_1116): LoRA w2v-BERT 2.0 (dung cong thuc ssl_ft: r16 tang 13-18, dau ssl_lon) BEN voi dieu kien thuc te.
  (1) tang cuong SAU KHI SUA tren doan hoc: vang RIR (rir_bank_day), on MUSAN noise, chuoi codec 1-3 lan (Opus / AMR-WB / AAC / MP3,
      v6/phone/channels.codec, ffmpeg tinh 7.0.2) + WebRTC NS / HPF / mat goi; 1 bien the / hang, co dinh theo hang (seed = hang).
  (2) am cung tu tep that DAI / hoi thoai (dinh cao nhat cua ban LoRA ssl_ft, fold = person_fold cua tep) + duong tren tep dai.
Hang cot xoa = tam_hn cua ssl_lon (chi doc); dac trung SACH = f12.npy cua ssl_ft (chi doc); ban tang cuong + hang moi: cache rieng.
Moi buoc hoc, moi hang lay ban sach hay tang cuong voi p 0,5 -> cung so buoc nhu ssl_ft.
  day --mo {ssl_ft|<tag>} --bo B[,B2]   (GPU) cham day -> cache/day_<mo>_<B>.pkl  (B: nat | dk_vang | dk_kenh | <ten manifest>)
  dao                                    (CPU) hang moi (am cung + duong tep dai) tu day_ssl_ft_<bo dao> -> cache/moi.pkl
  tang --bang {xoa|moi|ghep} --jobs 4    (CPU) am doan tang cuong (+ sach cho moi / ghep) -> cache/au_<bang>.npy, cl_<bang>.npy (N, L) int16
  cache --src au_xoa                     (GPU) hs[12] -> cache/f12_<src>.npy
  hoc --cot xoa --tag t [--folds 0,1]    (GPU) LoRA + dau, OOF (sach + tang cuong) -> cache/oof_<tag>.npz, m_<tag>_f{f}.pt
  oof --mo ssl_ft                        (GPU) cham hang fold f ban TANG CUONG bang mo hinh co san (doi chung "truoc")
  bao --mo t [--goc ssl_ft]              (CPU) AUC (a) + lat vang / kenh / tep dai o tau muc tep
  selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
for d in ("ssl_lon", "ssl_ft"):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", d))
from experts.P4 import common as C  # noqa: E402
import ssl_lon as SL  # noqa: E402
import ssl_ft as F  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1116_ft_ben")
RA = os.path.join(C.P4, "cache", "n1117_ket_hop")                    # ket_hop: noi ghi cua hoc
FTCD = F.CD
L, FR, HW, SR = F.L, F.FR, F.HW, 16000
PRE, POST = SR, SR // 4                       # tang cuong tren cua so rong hon (duoi vang tu truoc doan, mep codec) roi cat lai dung doan
DAO = ("amilong", "p4_cao_vi_dai", "p4_cao_vi_hoithoai", "p4_cao_vi_hoithoai_dz", "p4_cao_vi_hoithoai_ngoaile", "p4_cao_en_dai_d5", "p4_hn_vi")
FFMPEG = "/data/work/longvnm/local/VoiceAudit_dl/ffmpeg_static/ffmpeg-7.0.2-amd64-static"


# ------------------------------------------------------------------ tap tep
def man(b):
    return json.load(open(os.path.join(C.BASE, "data_labels", "v6", b, "manifest.json"), encoding="utf-8"))


TEN = {"dk_kenh": "p4_dieukien_kenh", "td_vi": "p4_tepdai_dev_vi", "td_en": "p4_tepdai_dev_en", "vangtruoc": "p4_vangtruoc"}


def tap(bo, moi_tep=False):
    """{id: {wav, fold, meta, kind, src}}. bo 'X:x' / 'X:g' = chi tep loai xoa* / ghep* + nguyen_ban. Bo DAO (tru amilong): chi tep THAT
    (khong sua) de cham day dao am cung, tru khi moi_tep (lay ca tep co sua de lay duong)."""
    if bo == "nat":
        return {i: {"wav": v["wav"], "fold": v["fold"], "meta": v["meta"], "kind": v["kind"], "src": i} for i, v in F.tap_day(argparse.Namespace(bo="")).items()}
    b, _, loai = bo.partition(":")
    if b == "dk_vang":                                                         # tep vang03/06/10 co moc xoa (mac dinh, = ssl_ft.dk_rows) / moc ghep (:g)
        R = [r for r in man("p4_dieukien") if r["id"].split("_")[1] in F.VANG and len(C.joints2(r["meta"])[0 if loai == "g" else 1])]
    else:
        R = [r for r in man(TEN.get(b, b)) if not r["meta"].get("lockbox")]   # amilong: bo 30 tep tap khoa
    if loai:
        R = [r for r in R if r["kind"] == "nguyen_ban" or r["kind"].startswith({"x": "xoa", "g": "ghep"}[loai])]
    if b in DAO and b != "amilong" and not moi_tep:
        R = [r for r in R if not r["meta"].get("edits")]
    return {r["id"]: {"wav": os.path.normpath(os.path.join(C.D.V4, r["wav"])), "fold": C.D.person_fold(r["meta"]), "meta": r["meta"], "kind": r["kind"],
                      "src": r.get("src")} for r in R}


# ------------------------------------------------------------------ mo hinh
def nap_w(mo, f):
    if mo == "ssl_ft":
        return os.path.join(FTCD, f"m_f{f}.pt")
    return os.path.join(CD, f"m_{mo}_f{f}.pt")


def day(a) -> None:
    """= ssl_ft.day, tong quat hoa tap tep va mo hinh; tep dai doc nguyen tep (toi da ~11 phut)."""
    import soundfile as sf
    import torch
    torch.set_num_threads(2); dev = "cuda"
    fx, m = SL.nap_bb("w2vbert", dev); m.encoder.layers = m.encoder.layers[:F.K + F.TOP]
    F.lora_wrap(m.encoder.layers[F.K:]); m.half().to(dev); top = m.encoder.layers[F.K:]; m.encoder.layers = m.encoder.layers[:F.K]
    torch.manual_seed(0); head = SL.dau(len(F.TAKE), 1024).to(dev).eval(); m.eval(); top.eval(); W = F.trainable(top, head)
    for bo in a.bo.split(","):
        ra = os.path.join(CD, f"day_{a.mo}_{bo.replace(':', '_')}{f'_lim{a.lim}' if a.lim else ''}.pkl")
        if os.path.exists(ra):
            print(f"da co {ra}", flush=True); continue
        items = tap(bo); ids = sorted(items, key=lambda i: (items[i]["fold"], -sf.info(items[i]["wav"]).frames))[: a.lim or None]
        out, t0, giay, fcur = {}, time.time(), 0.0, None
        for n, i in enumerate(ids):
            if items[i]["fold"] != fcur:
                fcur = items[i]["fold"]; S = torch.load(nap_w(a.mo, fcur), map_location=dev)
                for k, v in S.items():
                    W[k].data.copy_(v)
            x, sr = sf.read(items[i]["wav"], dtype="float32", always_2d=True); assert sr == SR, (i, sr); x = x.mean(1)
            nn_ = len(x); giay += nn_ / SR
            st = [0] if nn_ <= L else list(range(0, nn_ - L, SR)) + [nn_ - L]
            Tn = int(round(nn_ / SR / C.DT)); g = np.arange(0, Tn, 2)
            cen = np.array(st) / 320 + FR / 2; kk = np.abs(g[:, None] - cen[None]).argmin(1)
            pp = np.clip(np.round(g - np.array(st)[kk] / 320).astype(int), 0, FR - 1); sc = np.zeros(len(g), np.float32)
            with torch.no_grad():
                for b in range(0, len(st), 8):
                    inp = fx([F.doan(x, s) for s in st[b:b + 8]], sampling_rate=SR, return_tensors="pt")
                    inp = {k: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for k, v in inp.items()}
                    hs = F.chay_tren(top, m(**inp, output_hidden_states=True).hidden_states[F.K])
                    for j in range(b, min(b + 8, len(st))):
                        w = np.where(kk == j)[0]
                        if len(w):
                            sc[w] = head(F.cua_so([h[j - b:j - b + 1].expand(len(w), -1, -1) for h in hs], pp[w]).float()).float().cpu().numpy()
            out[i] = np.repeat(sc, 2)[:Tn].astype(np.float16)
            if n % 300 == 0:
                print(f"  {bo} {n}/{len(ids)} tep, {time.time() - t0:.0f}s, {giay / 3600:.2f} h, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
        pickle.dump(out, open(ra + ".tmp", "wb")); os.replace(ra + ".tmp", ra)
        dt = time.time() - t0
        print(f"day {a.mo} {bo}: {len(ids)} tep, {giay / 3600:.2f} h, {dt:.0f}s, RTF {dt / max(giay, 1):.4f}, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
              f"(reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)


# ------------------------------------------------------------------ bang hang
def bang(ten):
    """dict: id, tc, y (nhan cot cua bang), fold, s0, p, wav (mang duong dan theo hang) [+ y_xoa, y_ghep, nhom ...]."""
    if ten == "xoa":
        T = F.nap_tam(); Z = np.load(os.path.join(FTCD, "cat.npz"))
        return {**T, "s0": Z["s0"], "p": Z["p"], "wav": np.array([T["wav"][i] for i in T["id"]])}
    if ten == "ghep":
        T = pickle.load(open(os.path.join(C.P4, "cache", "n1116_ssl_ghep", "tam.pkl"), "rb"))
        T = {**T, "wav": np.array([T["wav"][i] for i in T["id"]])}
        return {**T, **dat_s0(T, 1)}
    return pickle.load(open(os.path.join(CD, f"{ten}.pkl"), "rb"))


def dat_s0(T, seed):
    """tam lech ngau nhien [1, 2] s trong doan (nhu ssl_ft.cache): s0 mau, p khung tam."""
    import soundfile as sf
    u = np.random.default_rng(seed).uniform(1.0, 2.0, len(T["id"])); dur = {}
    s0, p = np.zeros(len(u), np.int64), np.zeros(len(u), np.int64)
    for k, (w, tc) in enumerate(zip(T["wav"], T["tc"])):
        if w not in dur:
            dur[w] = sf.info(w).frames
        c = int(tc * SR); s0[k] = int(np.clip(c - u[k] * SR, 0, max(dur[w] - L, 0))); p[k] = min(int((c - s0[k]) / 320), FR - 1)
    return {"s0": s0, "p": p}


def dao(a) -> None:
    """Hang moi tu cac bo DAO: (i) am cung = <= k dinh cao nhat / tep cua day ssl_ft (k = 1 + dur/30 s, toi da 12), cach nhau >= 0,5 s,
    cach moi moc / doan sua >= 1 s; (ii) duong = moc xoa (y_xoa) / moc ghep (y_ghep) cua tep dai co sua. Fold = person_fold."""
    R = {k: [] for k in ("id", "tc", "y_xoa", "y_ghep", "fold", "vi", "real", "wav", "bo", "nhom")}
    for bo in DAO:
        items = tap(bo, moi_tep=True); P = pickle.load(open(os.path.join(CD, f"day_ssl_ft_{bo}.pkl"), "rb")); na = nd = 0
        for i, it in items.items():
            jg, jx = C.joints2(it["meta"])
            if i not in P and not (jg or jx):
                continue
            c = np.asarray(P[i], np.float32) if i in P else np.zeros(0, np.float32); cam = np.zeros(len(c), bool)
            for e in it["meta"].get("edits", []):
                s, t = e.get("start"), e.get("end", e.get("start"))
                if s is not None:
                    cam[max(int((s - 1) / C.DT), 0):int((t + 1) / C.DT) + 1] = True
            for j in list(jg) + list(jx):
                cam[max(int((j - 1) / C.DT), 0):int((j + 1) / C.DT) + 1] = True
            k = min(1 + int(len(c) * C.DT / 30), 12) if len(c) else 0; cc = np.where(cam, -np.inf, c); chon = []
            for t in np.argsort(-cc):
                if len(chon) >= k or not np.isfinite(cc[t]):
                    break
                if all(abs(t - u) * C.DT >= 0.5 for u in chon):
                    chon.append(t)
            lab = [(t * C.DT + C.DT / 2, 0, 0, "c") for t in chon] + [(j, 1, 0, "bx") for j in jx] + [(j, 0, 1, "bg") for j in jg]
            for tc, yx, yg, nh in lab:
                R["id"].append(i); R["tc"].append(tc); R["y_xoa"].append(yx); R["y_ghep"].append(yg); R["fold"].append(it["fold"])
                R["vi"].append(it["meta"].get("lang") == "vi"); R["real"].append(not (jg or jx)); R["wav"].append(it["wav"]); R["bo"].append(bo); R["nhom"].append(nh)
            na += len(chon); nd += len(jx) + len(jg)
        print(f"{bo}: {len(items)} tep, am cung {na}, duong {nd}", flush=True)
    T = {k: np.array(v) for k, v in R.items()}; T.update(dat_s0(T, 2))
    pickle.dump(T, open(os.path.join(CD, "moi.pkl"), "wb"))
    for f in range(5):
        m = T["fold"] == f
        print(f"fold {f}: {m.sum()} hang, am cung {(T['nhom'][m] == 'c').sum()}, duong xoa {T['y_xoa'][m].sum()}, duong ghep {T['y_ghep'][m].sum()}")


# ------------------------------------------------------------------ tang cuong
_G = {}


def _nap_tai_nguyen():
    if not _G:
        import glob
        import soundfile as sf
        z = np.load(os.path.join(C.P4, "cache", "rir_bank_day.npz"), allow_pickle=True); _G["rir"] = list(z["h"])
        ns = []
        for p in sorted(glob.glob(os.path.join(KHO, "data", "musan_noise", "noise", "*", "*.wav"))):
            x, sr = sf.read(p, dtype="float32", always_2d=True); x = x.mean(1)
            if sr != SR:
                from scipy.signal import resample_poly
                x = resample_poly(x, SR, sr).astype(np.float32)
            if len(x) > SR:
                ns.append(x)
        _G["noise"] = ns
        os.environ["PATH"] = FFMPEG + os.pathsep + os.environ["PATH"]
    return _G


CODEC = (("opus_voip", (12, 16, 24), 16000), ("opus", (24, 32, 48), 48000), ("amrwb", (12.65, 15.85, 23.85), 16000),
         ("aac", (24, 32, 48), 16000), ("aac", (64, 128), 44100), ("mp3", (32, 48), 16000), ("mp3", (64, 128), 44100))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def tang1(x, rng):
    """x: cua so float32 16 kHz -> (y cung do dai, ma thao tac). Thu tu vat ly: phong (vang) -> on -> thiet bi / kenh truyen."""
    from scipy.signal import fftconvolve
    from v6.phone import channels as CH
    G = _nap_tai_nguyen(); y = np.asarray(x, np.float32).copy(); r0 = rms(y); ma = []
    dung = [rng.random() < 0.5, rng.random() < 0.4, rng.random() < 0.6]
    if not any(dung):
        dung[int(rng.integers(3))] = True
    if dung[0]:
        h = G["rir"][int(rng.integers(len(G["rir"])))]; y = fftconvolve(y, h)[:len(y)].astype(np.float32); y *= r0 / rms(y); ma.append("vang")
    if dung[1]:
        nz = G["noise"][int(rng.integers(len(G["noise"])))]; o = int(rng.integers(len(nz)))
        nz = np.resize(np.roll(nz, -o), len(y)); snr = rng.uniform(5, 25); y = y + nz * (r0 / rms(nz)) * 10 ** (-snr / 20); ma.append(f"on{snr:.0f}")
    if dung[2]:
        if rng.random() < 0.3:
            y = CH.webrtc(y, int(rng.integers(1, 4)), bool(rng.random() < 0.5)); ma.append("webrtc")
        if rng.random() < 0.2:
            y = CH.hpf(y, rng.uniform(80, 200)); ma.append("hpf")
        for j in range(int(rng.integers(1, 4))):
            nm, kb, esr = CODEC[int(rng.integers(len(CODEC)))]; k = kb[int(rng.integers(len(kb)))]
            y = CH.codec(y, nm, k, esr); ma.append(f"{nm}{k}")
            if j == 0 and rng.random() < 0.15:
                y, _ = CH.packet_loss(y, rng.uniform(0.01, 0.05), rng); ma.append("mat")
    pk = float(np.abs(y).max()) if len(y) else 0.0
    if pk > 0.999:
        y = y * (0.999 / pk)
    return y.astype(np.float32), "+".join(ma)


def i16(x):
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def _tang_tep(arg):
    import soundfile as sf
    w, ks, s0s, seed = arg; n = sf.info(w).frames; out = []
    for k, s0 in zip(ks, s0s):
        a0, b0 = max(int(s0) - PRE, 0), min(int(s0) + L + POST, n)
        x, sr = sf.read(w, start=a0, stop=b0, dtype="float32", always_2d=True); x = x.mean(1); assert sr == SR
        try:
            y, ma = tang1(x, np.random.default_rng([seed, int(k)]))
        except Exception as e:                                                         # codec loi hiem -> giu ban sach, ghi lai
            y, ma = x, f"LOI:{str(e)[:60]}"
        o = int(s0) - a0; cut = lambda z: np.pad(z[o:o + L], (0, max(0, L - len(z[o:o + L]))))  # noqa: E731
        out.append((int(k), i16(cut(y)), i16(cut(x)), ma))
    return out


def tang(a) -> None:
    from multiprocessing import Pool
    T = bang(a.bang); N = len(T["id"]); rows = np.arange(N)[: a.lim or None]
    by = {}
    for k in rows:
        by.setdefault(T["wav"][k], []).append(k)
    jobs = [(w, ks, T["s0"][ks], {"xoa": 11, "moi": 12, "ghep": 13}[a.bang]) for w, ks in by.items()]
    au = np.lib.format.open_memmap(os.path.join(CD, f"au_{a.bang}{a.tag}.npy.tmp"), "w+", np.int16, (len(rows), L))
    cl = np.lib.format.open_memmap(os.path.join(CD, f"cl_{a.bang}{a.tag}.npy.tmp"), "w+", np.int16, (len(rows), L)) if a.bang != "xoa" else None
    ma = np.empty(len(rows), object); t0 = time.time(); n = 0
    with Pool(a.jobs) as pool:
        for res in pool.imap_unordered(_tang_tep, jobs, chunksize=4):
            for k, y, x, m in res:
                au[k] = y; ma[k] = m
                if cl is not None:
                    cl[k] = x
            n += len(res)
            if n % 2000 < len(res):
                print(f"  {n}/{len(rows)} hang, {time.time() - t0:.0f}s", flush=True)
    for z, nm in ((au, "au"), (cl, "cl")):
        if z is not None:
            z.flush(); del z; os.replace(os.path.join(CD, f"{nm}_{a.bang}{a.tag}.npy.tmp"), os.path.join(CD, f"{nm}_{a.bang}{a.tag}.npy"))
    pickle.dump(ma, open(os.path.join(CD, f"ma_{a.bang}{a.tag}.pkl"), "wb"))
    from collections import Counter
    c = Counter(t for m in ma for t in ("vang", "on", "webrtc", "hpf", "mat", "opus", "amrwb", "aac", "mp3", "LOI") if t in m)
    print(f"tang {a.bang}: {len(rows)} hang, {time.time() - t0:.0f}s; ty le thao tac " + ", ".join(f"{k} {v / len(rows):.2f}" for k, v in c.most_common()), flush=True)


# ------------------------------------------------------------------ cache hs[12] tu am doan
def cache(a) -> None:
    import torch
    torch.set_num_threads(2); dev = "cuda"
    X = np.load(os.path.join(CD, f"{a.src}.npy"), mmap_mode="r"); N = a.lim or len(X)
    fx, m = SL.nap_bb("w2vbert", dev); m.encoder.layers = m.encoder.layers[:F.K]
    tmp = os.path.join(CD, f"f12_{a.src}.npy.tmp"); out = np.lib.format.open_memmap(tmp, "w+", np.float16, (N, FR, 1024)); t0 = time.time()
    for b in range(0, N, 16):
        xs = np.asarray(X[b:min(b + 16, N)], np.float32) / 32767
        inp = fx(list(xs), sampling_rate=SR, return_tensors="pt"); assert inp["input_features"].shape[1] == FR
        inp = {k: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for k, v in inp.items()}
        with torch.no_grad():
            out[b:b + len(xs)] = m(**inp, output_hidden_states=True).hidden_states[F.K].cpu().numpy()
        if b % 8000 == 0:
            print(f"  {b}/{N}, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    out.flush(); del out; os.replace(tmp, os.path.join(CD, f"f12_{a.src}.npy"))
    print(f"cache {a.src}: {N} hang, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
          f"(reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)


# ------------------------------------------------------------------ hoc
def du_lieu(cot):
    """Ghep cac khoi hang cua cot: list (Fsach, Ftang, p, y, fold, ten) + bang chi so (khoi, hang)."""
    t0 = time.time(); K = []
    if cot == "xoa":
        T = bang("xoa"); K.append((np.load(os.path.join(FTCD, "f12.npy")), np.load(os.path.join(CD, "f12_au_xoa.npy")), T["p"], T["y"], T["fold"], "xoa"))
    else:                                                                       # cot ghep: bang ssl_ghep (a)(b) + am ngau nhien (b y 0) cua bang xoa (= (r) cua ssl_ghep)
        T = bang("ghep"); K.append((np.load(os.path.join(CD, "f12_cl_ghep.npy")), np.load(os.path.join(CD, "f12_au_ghep.npy")), T["p"], T["y"], T["fold"], "ghep"))
        X = bang("xoa"); r = np.where((X["nhom"] == "b") & (X["y"] == 0))[0]
        K.append((np.load(os.path.join(FTCD, "f12.npy"))[r], np.load(os.path.join(CD, "f12_au_xoa.npy"))[r],   # nap het roi lay hang: memmap ngau nhien tren NAS ~1 MB/s
                   X["p"][r], np.zeros(len(r), int), X["fold"][r], "xoa_am"))
    if os.path.exists(os.path.join(CD, "f12_cl_moi.npy")):
        M = bang("moi"); K.append((np.load(os.path.join(CD, "f12_cl_moi.npy")), np.load(os.path.join(CD, "f12_au_moi.npy")), M["p"], M[f"y_{cot}"], M["fold"], "moi"))
    print(f"nap {[(k[5], len(k[3])) for k in K]} {time.time() - t0:.0f}s", flush=True)
    return K


def lay(K, kb, kr, aug):
    """kb khoi, kr hang trong khoi, aug bool -> (B, FR, 1024) fp16."""
    out = np.empty((len(kb), FR, 1024), np.float16)
    for j in range(len(K)):
        for t in (0, 1):
            s = (kb == j) & (aug == t)
            if s.any():
                out[s] = K[j][t][kr[s]]
    return out


def hoc(a) -> None:
    import torch
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(2); dev = "cuda"; K = du_lieu(a.cot)
    kb = np.concatenate([np.full(len(k[3]), j) for j, k in enumerate(K)]); kr = np.concatenate([np.arange(len(k[3])) for k in K])
    P = np.concatenate([k[2] for k in K]); Y = np.concatenate([k[3] for k in K]).astype(np.float32); fold = np.concatenate([k[4] for k in K])
    for f in [int(x) for x in a.folds.split(",")]:
        ra = os.path.join(RA, f"oof_{a.tag}_f{f}.npz")
        if os.path.exists(ra):
            print(f"da co {ra}", flush=True); continue
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        tr = np.concatenate([tr] + [tr[kb[tr] == len(K) - 1]] * (a.lap_moi - 1)) if K[-1][5] == "moi" else tr   # lap hang tep dai / am cung
        layers, head = F.mo_hinh(dev, torch.float16); W = F.trainable(layers, head)
        opt = torch.optim.AdamW([{"params": [p for n, p in W.items() if n.startswith("L.")], "lr": a.lr},
                                 {"params": [head.w], "lr": 2e-2, "weight_decay": 0},
                                 {"params": [p for n, p in W.items() if n.startswith("H.") and n != "H.w"], "lr": 1e-3}], weight_decay=0.01)
        spe = len(tr) // a.bs; steps = a.steps or a.ep * spe
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, 2e-2, 1e-3], total_steps=steps, pct_start=0.1)
        sc = torch.amp.GradScaler(); t0, st = time.time(), 0
        print(f"fold {f}: hoc {len(tr)} (duong {int(Y[tr].sum())}), cham {len(te)}, {spe} buoc/epoch, tong {steps} buoc", flush=True)
        for ep in range(a.ep):
            layers.train(); head.train(); rng = np.random.default_rng(1000 * f + ep + 100000 * F.SEED)
            for bi, b in enumerate(np.array_split(rng.permutation(tr), spe)):
                if a.steps and st >= a.steps:
                    break
                b = np.sort(b); aug = rng.random(len(b)) < a.paug
                x = torch.from_numpy(lay(K, kb[b], kr[b], aug)).to(dev).float(); y = torch.from_numpy(Y[b]).to(dev)
                with torch.autocast(dev, torch.float16):
                    lo = torch.nn.functional.binary_cross_entropy_with_logits(head(F.cua_so(F.chay_tren(layers, x), P[b]).float()), y)
                opt.zero_grad(set_to_none=True); sc.scale(lo).backward(); sc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(W.values()), 1.0); sc.step(opt); sc.update(); sch.step(); st += 1
                if bi % 300 == 0 or (a.steps and bi < 5):
                    print(f"  ep {ep} buoc {bi}/{spe} loss {lo.item():.4f} {time.time() - t0:.0f}s ({(time.time() - t0) / st:.3f} s/buoc) "
                          f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
        layers.eval(); head.eval(); o = {}
        with torch.no_grad(), torch.autocast(dev, torch.float16):
            for t, nm in ((False, "sach"), (True, "tang")):
                v = np.full(len(te), np.nan, np.float32)
                for s in range(0, len(te), 64):
                    b = te[s:s + 64]; x = torch.from_numpy(lay(K, kb[b], kr[b], np.full(len(b), t))).to(dev).float()
                    v[s:s + 64] = head(F.cua_so(F.chay_tren(layers, x), P[b]).float()).float().cpu().numpy()
                o[nm] = v
        pm = os.path.join(RA, f"m_{a.tag}_f{f}.pt"); torch.save({n: p.detach().cpu() for n, p in W.items()}, pm + ".tmp"); os.replace(pm + ".tmp", pm)
        np.savez(ra + ".tmp.npz", kb=kb[te], kr=kr[te], **o); os.replace(ra + ".tmp.npz", ra)
        m0 = kb[te] == 0
        print(f"fold {f}: xong {time.time() - t0:.0f}s, AUC khoi 0 (moi nhom, khong loc) sach {roc_auc_score(Y[te][m0], o['sach'][m0]):.3f} "
              f"tang {roc_auc_score(Y[te][m0], o['tang'][m0]):.3f}; VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
              f"(reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
        del layers, head, opt; torch.cuda.empty_cache()


def oof(a) -> None:
    """Doi chung 'truoc': mo hinh co san (ssl_ft) cham hang fold f cua khoi 0 ban sach + tang cuong -> oof_<mo>_f{f}.npz."""
    import torch
    torch.set_num_threads(2); dev = "cuda"; K = du_lieu(a.cot)[:1]; P, fold = K[0][2], K[0][4]
    layers, head = F.mo_hinh(dev, torch.float16); W = F.trainable(layers, head); layers.eval(); head.eval()
    for f in range(5):
        S = torch.load(nap_w(a.mo, f), map_location=dev)
        for k, v in S.items():
            W[k].data.copy_(v)
        te = np.where(fold == f)[0]; o = {}
        with torch.no_grad(), torch.autocast(dev, torch.float16):
            for t, nm in ((0, "sach"), (1, "tang")):
                v = np.full(len(te), np.nan, np.float32)
                for s in range(0, len(te), 64):
                    b = te[s:s + 64]; x = torch.from_numpy(np.asarray(K[0][t][b])).to(dev).float()
                    v[s:s + 64] = head(F.cua_so(F.chay_tren(layers, x), P[b]).float()).float().cpu().numpy()
                o[nm] = v
        np.savez(os.path.join(CD, f"oof_{a.mo}_{a.cot}_f{f}.npz"), kb=np.zeros(len(te), int), kr=te, **o)
        print(f"oof {a.mo} fold {f}: {len(te)} hang", flush=True)


def ghep_oof(ten, N, khoi=0):
    o = {"sach": np.full(N, np.nan), "tang": np.full(N, np.nan)}
    for f in range(5):
        z = np.load(os.path.join(CD, f"oof_{ten}_f{f}.npz")); m = z["kb"] == khoi
        for k in o:
            o[k][z["kr"][m]] = z[k][m]
    return o


# ------------------------------------------------------------------ bao
def tau_nat(P, items, lgn):
    that = [i for i in P if i in items and items[i]["meta"]["lang"] == lgn and items[i]["real"] and not (lgn == "vi" and items[i]["meta"].get("source") == "vss")]
    return float(np.quantile([np.asarray(P[i], np.float32).max() for i in that], 0.995, method="higher"))


def bat(c, js, tau):
    c = np.asarray(c, np.float32)
    return [c[max(int(j / C.DT) - HW, 0):int(j / C.DT) + HW + 1].max() >= tau for j in js]


def lat(mo, cot=1):
    """Ty le bat moc (cot 1 = xoa, 0 = ghep) o tau muc tep (tau = phan vi 0,995 'higher' max tep THAT goc nat cung ngon ngu, vi bo VSS),
    tren: nat goc, vang03/06/10 (x muc goc cung tep nguon), kenh ung dung (+ vu oan tep nguyen ban qua kenh), tep dai dev (+ vu oan nguyen ban)."""
    items = C.items_nat(); R = {}
    P = pickle.load(open(os.path.join(FTCD, "day_ft.pkl") if mo == "ssl_ft" else os.path.join(CD, f"day_{mo}_nat.pkl"), "rb"))
    nap = lambda bo: pickle.load(open(os.path.join(FTCD, "day_ft_p4_dieukien.pkl"), "rb")) if (mo == "ssl_ft" and bo == "dk_vang") else (  # noqa: E731
        pickle.load(open(os.path.join(CD, f"day_{mo}_{bo}.pkl"), "rb")) if os.path.exists(os.path.join(CD, f"day_{mo}_{bo}.pkl")) else None)
    for lgn in ("vi", "en"):
        tau = tau_nat(P, items, lgn); R[(lgn, "tau")] = tau
        J = [(i, j) for i in P if items[i]["meta"]["lang"] == lgn for j in C.joints2(items[i]["meta"])[cot]]
        R[(lgn, "nat")] = (np.mean([b for i, j in J for b in bat(P[i], [j], tau)]), len(J))
        vb = "dk_vang" if cot == 1 else "dk_vang:g"; Q = nap(vb.replace(":", "_"))
        if Q is not None:
            itv = tap(vb)
            for cd in F.VANG:
                rr = [i for i in Q if i.split("_")[1] == cd and itv[i]["meta"]["lang"] == lgn and itv[i]["src"] in P]
                g = [b for i in rr for b in bat(P[itv[i]["src"]], C.joints2(items[itv[i]["src"]]["meta"])[cot], tau)]
                d = [b for i in rr for b in bat(Q[i], C.joints2(itv[i]["meta"])[cot], tau)]
                R[(lgn, cd)] = (np.mean(d), len(d), np.mean(g))
        for bo, ten in ((f"dk_kenh:{'xg'[cot == 0]}", "kenh"), (f"td_{lgn}:{'xg'[cot == 0]}", "dai"), (f"vangtruoc:{'xg'[cot == 0]}", "vtruoc")):
            Q = nap(bo.replace(":", "_"))
            if Q is None:
                continue
            it = tap(bo); ids = [i for i in Q if i in it and it[i]["meta"].get("lang") == lgn]
            co = [i for i in ids if C.joints2(it[i]["meta"])[cot]]
            d = [b for i in co for b in bat(Q[i], C.joints2(it[i]["meta"])[cot], tau)]
            vo = [float(np.asarray(Q[i], np.float32).max() >= tau) for i in ids if it[i]["kind"] == "nguyen_ban"]
            R[(lgn, ten)] = (np.mean(d) if d else np.nan, len(d), np.mean(vo) if vo else np.nan, len(vo))
            if ten == "kenh":                                                                      # muc goc: cung tep nguon nat (r["src"])
                g = [b for i in co if it[i]["src"] in P for b in bat(P[it[i]["src"]], C.joints2(items[it[i]["src"]]["meta"])[cot], tau)]
                R[(lgn, "kenh_goc")] = np.mean(g) if g else np.nan
    return R


def bao(a) -> None:
    T = bang(a.cot); N = len(T["id"]); y = T["y"] == 1; vi = T["vi"]; am = ~y & T["real"] & ~(T["vss"] & vi)
    S = {}
    for mo in a.mo.split(","):
        p = os.path.join(CD, f"oof_{mo}_f0.npz") if mo != "ssl_ft" else os.path.join(CD, f"oof_ssl_ft_{a.cot}_f0.npz")
        if os.path.exists(p):
            o = ghep_oof(mo if mo != "ssl_ft" else f"ssl_ft_{a.cot}", N)
            S[f"{mo} sach"], S[f"{mo} tang"] = o["sach"], o["tang"]
            if mo != "ssl_ft" and not np.isnan(o["sach"]).any():
                np.save(os.path.join(CD, f"oof_ft_{mo}.npy"), o["sach"])                    # cho h6fb.py (FB_TAG=<mo>)
    A = T["nhom"] == "a"; B = T["nhom"] == "b"
    print("| tap | n+ / n- | " + " | ".join(S) + " |\n|---|---|" + "---|" * len(S))
    for lgn, LL in (("vi", vi), ("en", ~vi)):
        for nm, G in (("(a) tat ca", A), ("(b) tat ca", B)):
            pos, neg = G & LL & y, G & LL & am; mm = pos | neg
            print(f"| {lgn} {nm} | {pos.sum()} / {neg.sum()} | " + " | ".join(f"{SL.auc(y[mm], s[mm]):.3f}" for s in S.values()) + " |")
    print()
    cot = 1 if a.cot == "xoa" else 0
    RR = {mo: lat(mo, cot) for mo in a.mo.split(",")}
    keys = sorted({k for R in RR.values() for k in R}, key=lambda k: (k[0], ["tau", "nat", "vang03", "vang06", "vang10", "kenh", "kenh_goc", "dai", "vtruoc"].index(k[1])))
    print("| ngon ngu | lat | " + " | ".join(RR) + " |\n|---|---|" + "---|" * len(RR))
    for k in keys:
        cells = []
        for R in RR.values():
            v = R.get(k)
            if v is None:
                cells.append("—")
            elif isinstance(v, tuple) and k[1].startswith("vang"):
                cells.append(f"{v[0]:.3f} (n {v[1]}, goc {v[2]:.3f}, x {v[0] / max(v[2], 1e-9):.2f})")
            elif isinstance(v, tuple) and len(v) == 4:
                cells.append(f"bat {v[0]:.3f} (n {v[1]}) / vu oan {v[2]:.3f} (n {v[3]})")
            elif isinstance(v, tuple):
                cells.append(f"{v[0]:.3f} (n {v[1]})")
            else:
                cells.append(f"{v:.3f}")
        print(f"| {k[0]} | {k[1]} | " + " | ".join(cells) + " |")


def selftest() -> None:
    _nap_tai_nguyen()
    rng = np.random.default_rng(0); x = (0.1 * rng.standard_normal(PRE + L + POST)).astype(np.float32)
    for s in range(6):
        y, ma = tang1(x, np.random.default_rng([11, s]))
        assert y.shape == x.shape and np.isfinite(y).all() and np.abs(y).max() <= 1, ma
        print(" ", ma)
    y1, m1 = tang1(x, np.random.default_rng([11, 3])); y2, m2 = tang1(x, np.random.default_rng([11, 3]))
    assert m1 == m2, "tang cuong phai co dinh theo hang"
    print("ft_ben selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--mo", default="ssl_ft"); ap.add_argument("--bo", default="nat")
    ap.add_argument("--bang", default="xoa"); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--src", default="au_xoa"); ap.add_argument("--cot", default="xoa"); ap.add_argument("--tag", default="")
    ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--ep", type=int, default=2); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--paug", type=float, default=0.5)
    ap.add_argument("--lap_moi", type=int, default=2)
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    {"day": day, "dao": dao, "tang": tang, "cache": cache, "hoc": hoc, "oof": oof, "bao": bao, "selftest": lambda a: selftest()}[a.cmd](a)
