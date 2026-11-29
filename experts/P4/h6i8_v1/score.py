# -*- coding: utf-8 -*-
"""P4 h6i8_v1 — chuyen gia kenh `ghep` / `xoa` (hop dong H3, CHUNG §4; luat P0 13/11): ban nop H6I8_DAYDU, seed 0.

score_file(wav, ctx, fold=5) -> {"ghep": (T,), "xoa": (T,)} float32, khung 20 ms, T = (len - 400) // 320 + 1 (cung moc fuse1).
ctx:
  "fuse1"   (T, 6) BAT BUOC: diem khung he thong (ghep, xoa, khu on, doi giong, doan ghep, giong may).
  "lang"    "vi" / "en" BAT BUOC (gop muon theo ngon ngu; khac -> chi verify, khong gop muon).
  "hidden_states"[0] hoac "hs0_khuc": hs[0] cua than XLS-R int8 chung. "hs0_khuc" = list hs[0] TUNG KHUC 32 s chong 2 s (dung y Product.encode,
            chinh xac); "hidden_states"[0] = (1, T, 1024) / (T, 1024) ca tep -> cat lai theo khuc (tep <= 32 s: chinh xac; dai hon: lech nho o mep khuc).
            Thieu ca hai -> tu tinh tu wav bang dau XLS-R int8 trong weights/ (nhu int8_ft4v.nap).
  "ft2", "z" (tuy chon, chi de kiem khop): FT-2 (T, 6) va khung L12 PCA 64 (T, 64) thay cho ban score.py tu tinh tu hs[0].
  "_bang"   (chi kiem khop) {tang: tap khung bang ung vien OOF cua tep} -> mo phong bang ung vien (khop +-1 / +-2) nhu luc cham OOF.
Chuoi (lanes/P4/dong_goi_1115/KIEM_KE.md):
  hs[0] -> dau FT-4v fp32 (ghep) / int8 (xoa); tang 0-11 XLS-R int8 dong lanh -> hs[6] -> FT-2 int8, hs[12] -> z
  fuse1' = sigma(0,5 lg FT4v + 0,5 (2 lg fuse1 - lg FT2))  (ft3_ghep.ghep)
  verify_v1 tren p6 = fuse1 voi cot 0/1 = fuse1'          (cham_bo_moi.cham; HGB vft4vh cho ghep, vft4vq cho xoa)
  ghep vi: + zipwh bag3 (whisper A1 x 3 seed + Zipformer x 3 seed, LAM 0,5, cong 0,1); ghep en: + W (whisper A1 seed 0, LAM 0,5, cong 0,1)
  xoa  vi: + H6 (a2z + X1 dau xoa + X1 dau ghep, nanmean z, LAM 1,0, khong cong); xoa en: + X0 (0,5 (z A1 + z a2z), LAM 0,5, cong 0,1)
fold 5 = mo hinh hoc toan bo du lieu + hang so z toan bo (weights/); --fold k (0-4, CHI kiem khop trong kho) = mo hinh fold k trong cache kho.
  python score.py <wav> --lang vi --fold-ctx <id>   (lay fuse1 OOF tu kho; can kho)    python score.py selftest"""
from __future__ import annotations

import copy
import functools
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _he_thong as HT  # noqa: E402
import _p4 as P  # noqa: E402

WD = os.path.join(HERE, "weights")
KHO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SR, HOP, WIN, DT = 16000, 320, 400, 0.02
CHUNK_S, OVL_S = 32.0, 2.0
G_CONG = 0.1                      # cong G1: dinh nen < g giu nguyen (zipwh, W, X0); H6 khong cong
EPS = 1e-4


def n_frames(n: int) -> int:
    return max(0, (n - WIN) // HOP + 1)


def lg(p):
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def f16(a) -> np.ndarray:
    """ep qua float16 nhu cac tep OOF trung gian (pkl float16)."""
    return np.asarray(a, np.float32).astype(np.float16).astype(np.float32)


# ================================================================ nap mo hinh
def _duong(fold: int) -> dict:
    if fold == 5:
        return {"ft4v": f"{WD}/ft_ft4v_f5.pt", "ft2": f"{WD}/ft_ft2_cuoi.pt", "ver_h": f"{WD}/verify_vft4vh.pkl", "ver_q": f"{WD}/verify_vft4vq.pkl",
                "a1": [f"{WD}/a1_m{t}_f5.pt" for t in ("", "_s1", "_s2")], "zf": [f"{WD}/a2z_m{t}_f5.pt" for t in ("", "_s1", "_s2")], "x1": f"{WD}/x1_m_f5.pt"}
    c, m = f"{KHO}/.tmp_v6/cache", f"{KHO}/experts/P4/cache"
    return {"ft4v": f"{c}/ft_ft4v_f{fold}.pt", "ft2": f"{c}/ft_ft2_f{fold}.pt", "ver_h": f"{m}/n1115_dong_goi/verify_vft4vh_folds.pkl",
            "ver_q": f"{m}/n1115_dong_goi/verify_vft4vq_folds.pkl", "a1": [f"{m}/n1111_m01_nen_vi/m{t}_f{fold}.pt" for t in ("", "_s1", "_s2")],
            "zf": [f"{m}/n1111_m01_nen_vi/a2z/m{t}_f{fold}.pt" for t in ("", "_s1", "_s2")], "x1": f"{m}/n1111_q03_xoa_tvien/x1/m_f{fold}.pt"}


@functools.lru_cache(maxsize=None)
def xlsr():
    """XLS-R 12 tang dau fp32 (Gustking/wav2vec2-large-xlsr-deepfake-audio-classification) + bo trich dac trung."""
    import torch
    from transformers import AutoFeatureExtractor, Wav2Vec2Config, Wav2Vec2Model
    cfg = Wav2Vec2Config.from_json_file(f"{WD}/xlsr12/config.json"); cfg.num_hidden_layers = 12
    m = Wav2Vec2Model(cfg).eval()
    m.load_state_dict(torch.load(f"{WD}/xlsr12/model.pt", map_location="cpu", weights_only=True))
    return m, AutoFeatureExtractor.from_pretrained(f"{WD}/xlsr12")


@functools.lru_cache(maxsize=None)
def dau_xlsr_int8():
    """dau than XLS-R int8 -> hs[0] (chi dung khi ctx khong co hs[0]); nhu int8_ft4v.nap: giu 1 tang, quantize_dynamic Linear qint8."""
    import torch
    m, fx = xlsr()
    q = copy.deepcopy(m); q.encoder.layers = q.encoder.layers[:1]
    return torch.quantization.quantize_dynamic(q, {torch.nn.Linear}, dtype=torch.qint8, inplace=True), fx


@functools.lru_cache(maxsize=None)
def nap(fold: int = 5) -> dict:
    import torch
    from transformers import WhisperFeatureExtractor
    d = _duong(fold); m, _ = xlsr()
    L12 = [copy.deepcopy(m.encoder.layers[i]) for i in range(12)]; ln = copy.deepcopy(m.encoder.layer_norm).float()
    M = {"fold": fold, "Hh": HT.FTHead(d["ft4v"], L12, ln, int8=False), "Hq": HT.FTHead(d["ft4v"], L12, ln, int8=True),
         "H2": HT.FTHead(d["ft2"], L12[6:], ln, int8=True),
         "dong": torch.quantization.quantize_dynamic(torch.nn.ModuleList(copy.deepcopy(L12)).eval(), {torch.nn.Linear}, dtype=torch.qint8)}
    assert M["Hh"].first == 0 and M["H2"].first == 6
    del L12
    M["W"] = np.load(f"{WD}/pca64.npz")["W"]
    for k in ("ver_h", "ver_q"):
        v = pickle.load(open(d[k], "rb"))
        M[k] = (v["mg"], v["mx"], v["ridge"]) if fold == 5 else (v["M"][fold]["mg"], v["M"][fold]["mx"], v["ridges"][fold])
    M["a1"], M["zf"] = [], []
    for p in d["a1"]:
        a = P.mo_hinh_a1("cpu", f"{WD}/whisper_small"); a.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); M["a1"].append(a.eval())
    for p in d["zf"]:
        z = P.mo_hinh_z("cpu"); z.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); M["zf"].append(z.eval())
    x = P.mo_hinh_z("cpu")
    x.h = torch.nn.Sequential(torch.nn.Linear(3 * 512, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2))   # X1: 2 dau (ghep, xoa)
    x.load_state_dict(torch.load(d["x1"], map_location="cpu", weights_only=True)); M["x1"] = x.eval()
    M["fe"] = WhisperFeatureExtractor.from_pretrained(f"{WD}/whisper_small")
    M["hs"] = {k: {int(f): v for f, v in d_.items()} for k, d_ in json.load(open(f"{WD}/hang_so.json", encoding="utf-8")).items()}
    return M


# ================================================================ tang 1: hs[0] -> FT-4v fp32 / int8, FT-2, z
def khuc(n: int) -> list:
    """[(s0, a, b)] khuc 32 s chong 2 s nhu Product.encode / int8_ft4v.diem (a, b: khung giu cua khuc; b None = het khuc)."""
    L, ov = int(CHUNK_S * SR), int(OVL_S * SR); starts = list(range(0, max(1, n - ov), L - ov)) or [0]
    h = int(round(ov / 2 / SR / DT)); out = []
    for ci, s0 in enumerate(starts):
        if len(range(s0, min(n, s0 + L))) < SR // 2:
            break
        last = ci == len(starts) - 1 or s0 + L >= n
        out.append((s0, 0 if ci == 0 else h, None if last else (L - ov) // (SR // 50) + h))
    return out


def hs0_khuc(x: np.ndarray, ctx: dict) -> list:
    """list tensor hs[0] (1, Tc, 1024) theo khuc."""
    import torch
    K = khuc(len(x))
    if ctx.get("hs0_khuc") is not None:
        return [torch.as_tensor(np.asarray(h, np.float32)).reshape(1, -1, 1024) for h in ctx["hs0_khuc"]]
    hs = ctx.get("hidden_states")
    if hs is not None:
        H = np.asarray(hs[0], np.float32).reshape(-1, 1024); out = []
        for s0, _, _ in K:
            t0 = s0 // HOP; Tc = n_frames(min(len(x), s0 + int(CHUNK_S * SR)) - s0)
            out.append(torch.from_numpy(H[t0:t0 + Tc])[None])
        return out
    mq, fx = dau_xlsr_int8(); out = []
    for s0, _, _ in K:
        seg = x[s0:s0 + int(CHUNK_S * SR)]
        with torch.no_grad():
            out.append(mq(fx(seg.astype(np.float32), sampling_rate=SR, return_tensors="pt").input_values, output_hidden_states=True).hidden_states[0])
    return out


def dau_khung(x: np.ndarray, ctx: dict, M: dict) -> dict:
    """{ft4h, ft4q, ft2: (T, 6) smooth_cols; z: (T, 64)} tu hs[0] (khuc nhu Product.encode, bo nua phan chong)."""
    import torch
    K, H0 = khuc(len(x)), hs0_khuc(x, ctx)
    acc = {k: [] for k in ("ft4h", "ft4q", "ft2", "h12")}
    with torch.no_grad():
        for (s0, a, b), h0 in zip(K, H0):
            h0 = h0.float(); h = h0
            for li, layer in enumerate(M["dong"]):
                if li == 6:
                    h6 = h
                o = layer(h); h = o[0] if isinstance(o, tuple) else o
            for k, v in (("ft4h", M["Hh"].chunk_probs(h0)), ("ft4q", M["Hq"].chunk_probs(h0)), ("ft2", M["H2"].chunk_probs(h6)), ("h12", h[0].numpy())):
                acc[k].append(v[a:b])
    out = {k: HT.FTHead.smooth_cols(np.concatenate(acc[k])) for k in ("ft4h", "ft4q", "ft2")}
    h12 = np.concatenate(acc["h12"]).astype(np.float32)
    out["z"] = f16((h12 - np.median(h12, axis=0, keepdims=True)) @ M["W"])              # = trich_khung.pca_z (float16)
    return out


def fuse1p(fuse1: np.ndarray, ft2: np.ndarray, ft4: np.ndarray) -> np.ndarray:
    """= ft3_ghep.ghep: (T, 2) float16-tron."""
    n = min(len(fuse1), len(ft2), len(ft4))
    z = 2 * lg(fuse1[:n, :2]) - lg(ft2[:n, :2])
    return f16(1 / (1 + np.exp(-(0.5 * lg(ft4[:n, :2]) + 0.5 * z))))


# ================================================================ tang 2: verify_v1
def verify(x: np.ndarray, z: np.ndarray, p6: np.ndarray, ver: tuple, chans=(0, 1)) -> np.ndarray:
    """= arm_verify.file_feats + cham_bo_moi.cham (chi tinh dac trung cho kenh trong chans). (T, 2), T = min(len z, len p6)."""
    mg, mx, ridge = ver
    surp = P.surprise(z, ridge, 4, 4.0)
    T = min(len(z), len(p6)); k = 8 * int(np.ceil(T * DT / 16)) if T * DT > 16 else 8
    rows, ts, cs = [], [], []
    for chan in chans:
        for t in P.peaks(p6[:T, chan], k=k):
            rows.append(P.peak_feats(x, z, p6[:T], surp, int(t), chan)); ts.append(int(t)); cs.append(chan)
    o = {"X": np.array(rows, np.float32).reshape(-1, P.NF), "t": np.array(ts, np.int32), "c": np.array(cs, np.int8), "T": T}
    return f16(P.cham(o, mg, mx))


# ================================================================ tang 3: thanh vien gop muon (diem tho tai khung)
def tv_a1(M: dict, x: np.ndarray, ts, seeds=(0, 1, 2), ep16: bool = True) -> np.ndarray:
    """(len(seeds), n) logit whisper A1; NaN neu tep < 1,2 s. ep16: mel ep float16 (nhu cache mel / f3.suy)."""
    import torch
    W, st, kk = P.cua_so_a1(len(x), ts)
    if W != P.L_A1 or not len(ts):
        return np.full((len(seeds), len(ts)), np.nan)
    Mel = P.mel(M["fe"], [x[s:s + W] for s in st]); Mel = f16(Mel) if ep16 else Mel.astype(np.float32)
    with torch.no_grad():
        return np.stack([M["a1"][s](torch.from_numpy(Mel), torch.from_numpy(kk)).numpy() for s in seeds]).astype(np.float64)


def _fb(x, ts, ep16: bool, pad: bool):
    W, st, kk = P.cua_so_z(len(x), ts)
    if W != P.L_Z or not len(ts):
        return None, None
    F = P.fbank([x[s:s + W] for s in st])
    if pad:                                                                # nhu x1.fb / f3.suy: dem 0 ve 200 khung
        G = np.zeros((len(ts), 200, 80), np.float32); G[:, :F.shape[1]] = F[:, :200]; F = G
    return (f16(F) if ep16 else F.astype(np.float32)), P.k_ra(kk)


def tv_zf(M: dict, x: np.ndarray, ts, seeds=(0, 1, 2), ep16: bool = True) -> np.ndarray:
    import torch
    F, k = _fb(x, ts, ep16, pad=ep16)
    if F is None:
        return np.full((len(seeds), len(ts)), np.nan)
    with torch.no_grad():
        return np.stack([M["zf"][s](torch.from_numpy(F), torch.from_numpy(k)).numpy() for s in seeds]).astype(np.float64)


def tv_x1(M: dict, x: np.ndarray, ts) -> tuple:
    """(logit dau xoa, logit dau ghep) cua X1; fbank 2 s dem 0, ep float16 (nhu fb_x.npy)."""
    import torch
    W, st, kk = P.cua_so_z(len(x), ts)
    if not len(ts):
        return np.zeros(0), np.zeros(0)
    F = P.fbank([x[s:s + W] for s in st]); G = np.zeros((len(ts), 200, 80), np.float32); G[:, :F.shape[1]] = F[:, :200]
    with torch.no_grad():
        o = M["x1"](torch.from_numpy(f16(G)), torch.from_numpy(P.k_ra(kk))).numpy().astype(np.float64)
    return o[:, 1], o[:, 0]


# ================================================================ tang 4: gop muon tai dinh (thanh_vien.gop / day.ap / h6i8.cot1)
def zs(m, c) -> np.ndarray:
    """z = s (m - tv) / (p99 - tv), c = [s, tv, p99] (= X0.z_theo_fold voi hang so da tinh)."""
    return c[0] * (np.asarray(m, np.float64) - c[1]) / (c[2] - c[1])


def gop(c: np.ndarray, D, add: np.ndarray, g: float) -> np.ndarray:
    """doi c tai dinh D[j]: p = sigma(lg c[t] + add[j]) (add NaN -> giu); dinh < g giu; hai khung ke cung ti le, khong vuot p."""
    nc = c.copy(); Ds = set(int(t) for t in D)
    for t, a in zip(D, add):
        t = int(t)
        if np.isnan(a) or c[t] < g:
            continue
        p = 1 / (1 + np.exp(-(P.lg_x(np.array([c[t]]))[0] + a))); nc[t] = p
        for d in (-1, 1):
            if 0 <= t + d < len(nc) and (t + d) not in Ds:
                nc[t + d] = min(c[t + d] * p / c[t], p)
    return nc


def khop_bang(D, bang: set | None) -> tuple:
    """(khung cham thanh vien, co bang) cho moi dinh: san pham = chinh dinh; mo phong OOF = khung bang khop dau tien trong (0, +1, -1, +2, -2)."""
    if bang is None:
        return [int(t) for t in D], [True] * len(D)
    ts, ok = [], []
    for t in D:
        k = next((int(t) + d for d in (0, 1, -1, 2, -2) if int(t) + d in bang), None)
        ts.append(int(t) if k is None else k); ok.append(k is not None)
    return ts, ok


def cot_ghep(c0: np.ndarray, x: np.ndarray, lang: str, M: dict, bang: dict | None = None) -> np.ndarray:
    hs = M["hs"]; f = M["fold"]; D = P.dinh(c0)
    if lang == "vi":                                                       # zipwh bag3 (thanh_vien.gop, he_so)
        ts, ok = khop_bang(D, (bang or {}).get("tv"))
        c = hs["tv"][f]; wh, zf = tv_a1(M, x, ts).mean(0), tv_zf(M, x, ts).mean(0)
        add = 0.5 * zs(wh, [c["sv"], *c["wh"]]) + 0.5 * zs(zf, [c["sv"], *c["zf"]])
    elif lang == "en":                                                     # W (wx.them, day.ap)
        ts, ok = khop_bang(D, (bang or {}).get("w"))
        c = hs["w"][f]; add = 0.5 * zs(tv_a1(M, x, ts, seeds=(0,))[0], [c["s"], *c["a1"]])
        if bang is not None and "w" in bang:                               # okw cua OOF: p nen TAI khung bang > 2e-4
            add = np.where(c0[np.minimum(ts, len(c0) - 1)] > 2e-4, add, np.nan)
    else:
        return c0
    return gop(c0, D, np.where(ok, add, np.nan), G_CONG)


def cot_xoa(c1: np.ndarray, x: np.ndarray, lang: str, M: dict, bang: dict | None = None) -> np.ndarray:
    hs = M["hs"]; f = M["fold"]; D = P.dinh_x(c1)
    if lang == "vi":                                                       # H6 (h6i8.py): nanmean z(a2z, x1x, x1g), LAM 1,0, khong cong
        ts, ok = khop_bang(D, (bang or {}).get("h6"))
        c = hs["h6"][f]; xx, xg = tv_x1(M, x, ts)
        Z = np.vstack([zs(tv_zf(M, x, ts, seeds=(0,), ep16=False)[0], c["a2z"]), zs(xx, c["x1x"]), zs(xg, c["x1g"])])
        with np.errstate(all="ignore"):
            add = np.where(np.isnan(Z).all(0), np.nan, np.nanmean(Z, 0)) if len(D) else np.zeros(0)
        g = 0.0
    elif lang == "en":                                                     # X0 (day.day): 0,5 (z A1 + z a2z), LAM 0,5, cong 0,1
        ts, ok = khop_bang(D, (bang or {}).get("x0"))
        c = hs["x0"][f]
        add = 0.5 * 0.5 * (zs(tv_a1(M, x, ts, seeds=(0,), ep16=False)[0], c["a1"]) + zs(tv_zf(M, x, ts, seeds=(0,), ep16=False)[0], c["a2z"]))
        g = G_CONG
    else:
        return c1
    return gop(c1, D, np.where(ok, add, np.nan), g)


# ================================================================ ca tep
def doc_wav(path: str) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x


def score_file(wav, ctx: dict, fold: int = 5, trung_gian: dict | None = None) -> dict:
    """wav: duong dan hoac mang 16 kHz. trung_gian (dict) -> ghi them cac tang giua (kiem khop)."""
    x = doc_wav(wav) if isinstance(wav, str) else np.asarray(wav, np.float32)
    M = nap(fold); T0 = n_frames(len(x)); lang = str(ctx.get("lang") or "")[:2]
    fu = f16(ctx["fuse1"])                                                 # OOF fuse1 luu float16
    k = dau_khung(x, ctx, M)
    ft2 = f16(ctx["ft2"] if ctx.get("ft2") is not None else k["ft2"])
    z = np.asarray(ctx["z"], np.float32) if ctx.get("z") is not None else k["z"]
    out = {}
    for ten, ft4, ver, chan in (("ghep", k["ft4h"], M["ver_h"], 0), ("xoa", k["ft4q"], M["ver_q"], 1)):
        f1p = fuse1p(fu, ft2, f16(ft4))                                     # ft4v luu float16 trong OOF
        n = min(len(fu), len(f1p)); p6 = fu[:n].copy(); p6[:, :2] = f1p[:n]
        v = verify(x, z, p6, ver, chans=(chan,))
        c = cot_ghep(v[:, 0], x, lang, M, ctx.get("_bang")) if chan == 0 else cot_xoa(v[:, 1], x, lang, M, ctx.get("_bang"))
        s = np.zeros(T0, np.float32); m = min(T0, len(c)); s[:m] = c[:m]; out[ten] = s
        if trung_gian is not None:
            trung_gian[ten] = {"ft4": f16(ft4), "fuse1p": f1p, "verify": v[:, chan], "cuoi": c}
    if trung_gian is not None:
        trung_gian.update(ft2=k["ft2"], z=k["z"])
    return out


def selftest() -> None:
    assert n_frames(158729) == 495 and n_frames(100) == 0
    assert khuc(10 * SR) == [(0, 0, None)] and [k[0] for k in khuc(70 * SR)] == [0, 30 * SR, 60 * SR]
    c = np.zeros(20, np.float32); c[5] = 0.5; c[4] = c[6] = 0.3; c[12] = 0.05
    D = P.dinh(c); assert D.tolist() == [5, 12]
    r = gop(c, D, np.array([np.log(9.0), 1.0]), 0.1)                       # dinh 5: logit 0 + ln 9 -> 0,9; dinh 12 < g giu
    assert abs(r[5] - 0.9) < 1e-6 and abs(r[4] - 0.54) < 1e-5 and r[12] == c[12]
    assert khop_bang([5, 12], {6, 7}) == ([6, 12], [True, False])
    assert abs(zs(3.0, [2.0, 1.0, 5.0]) - 1.0) < 1e-9
    f = np.full((8, 6), 0.3, np.float32); assert np.allclose(fuse1p(f, f, f), 0.3, atol=1e-3)   # FT-4v = FT-2 -> fuse1' = fuse1
    print("h6i8_v1.score selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest(); sys.exit()
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("wav"); ap.add_argument("--fold", type=int, default=5); ap.add_argument("--lang", default="")
    ap.add_argument("--id", default="", help="id trong kho: fuse1 OOF + lang tu manifest (can kho)"); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    ctx = {"lang": a.lang}
    if a.id:
        sys.path.insert(0, KHO)
        from experts.P4 import common as C
        ctx["fuse1"] = C.fuse1()[a.id]; ctx["lang"] = ctx["lang"] or C.items_nat()[a.id]["meta"].get("lang")
    r = score_file(a.wav, ctx, a.fold)
    for k, v in r.items():
        pk = [t for t in np.flatnonzero(v > 0.05) if v[t] == v[max(0, t - 1):t + 2].max()]
        print(k, "T", len(v), "max %.3f" % v.max(), "dinh > 0,05:", [(int(t), round(float(v[t]), 3)) for t in pk][:12])
