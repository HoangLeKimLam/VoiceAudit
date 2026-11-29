# -*- coding: utf-8 -*-
"""q06_rtf (lanes/P4/nghien_cuu_1111b/q06_rtf.md): diem khung FT-4v o INT8 NHU SAN PHAM, dung dau 12 tang DUNG (khong phai _l6 cua Product).
Than XLS-R int8 dong (Linear) -> hidden_states[0] -> FTHead(ft_ft4v_f{k}.pt, 12 tang 0-11, int8) -> smooth_cols; khuc 32 s chong 2 s nhu Product.encode.
Chi tep natvi / naten (v6natvi / v6naten) cua fold k co trong boundary_oof_ft4v_f{k}; tep khac giu nguyen diem fp cua OOF goc (ghi so luong).
  trich : --fold k --shard j --nshard m [--limit n] -> experts/P4/cache/n1111_q06/ft4vq_f{k}_s{j}of{m}.pkl {id: (T, 6) float16}
  gop   : --nshard m -> .tmp_v6/cache/boundary_oof_ft4vq_f{k}.pkl (TEP MOI = ban sao boundary_oof_ft4v_f{k} voi tep nat fold k thay bang int8) + bang lech
  smoke : fold 0, 3 tep: so voi OOF fp (corr cot ghep >= 0,85 hoac max|dp| <= 0,05) va so voi Product _l6 (phai lech)
Khong import v6 cua kho (v6 cua he thong P0 o he_thong_p1)."""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
HT = "/data/work/longvnm/local/VoiceAudit_dl/he_thong_p1"
NAME = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
CD = os.path.join(KHO, "experts", "P4", "cache", "n1111_q06")
CACHE = os.path.join(KHO, ".tmp_v6", "cache")
SR, CHUNK_S, OVL_S, DT = 16000, 32.0, 2.0, 0.02
SETS = {"natvi": "v6natvi", "naten": "v6naten"}


def ds_tep(fold: int) -> list:
    """[(id, wav tuyet doi)] tep natvi / naten (moi cfg, khong lockbox) fold k co trong boundary_oof_ft4v_f{k}, sap theo id (ham thuan theo dia)."""
    oof = pickle.load(open(os.path.join(CACHE, f"boundary_oof_ft4v_f{fold}.pkl"), "rb"))
    out = []
    for s in SETS:
        for e in json.load(open(os.path.join(KHO, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e.get("meta", {})
            if e["id"] in oof and int(m.get("fold", -1)) == fold and not m.get("lockbox") and e.get("wav"):
                out.append((e["id"], os.path.normpath(os.path.join(KHO, "data_labels", "realistic_v4", e["wav"]))))
    return sorted(out)


def chia(ds: list, j: int, m: int) -> list:
    """chia can bang theo do dai: sap giam dan theo kich thuoc tep, chia vong (ham thuan)."""
    ds = sorted(ds, key=lambda x: (-os.path.getsize(x[1]), x[0]))
    return ds[j::m]


def nap(threads: int = 1):
    import torch
    torch.set_num_threads(threads)
    sys.path.insert(0, HT)
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    full = AutoModelForAudioClassification.from_pretrained(NAME, low_cpu_mem_usage=True)
    m = full.wav2vec2.eval(); del full
    m.encoder.layers = m.encoder.layers[:12]
    L12 = [copy.deepcopy(m.encoder.layers[i]) for i in range(12)]
    ln = copy.deepcopy(m.encoder.layer_norm).float()
    # chi can hidden_states[0] (dau CNN + chieu + pos conv). GIU 1 tang: voi 0 tang, encoder stable-layer-norm tra hs[0] SAU layer_norm cuoi (sai — chan2 12/11)
    m.encoder.layers = m.encoder.layers[:1]
    mq = torch.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    return mq, L12, ln, AutoFeatureExtractor.from_pretrained(NAME)


def diem(mq, H, fx, y: np.ndarray) -> np.ndarray:
    """(T, 6) float32: khuc 32 s chong 2 s, ghep bo nua phan chong nhu Product.encode, roi FTHead.smooth_cols tren ca tep."""
    import torch
    from v6.product.fthead import FTHead
    n, L, ov = len(y), int(CHUNK_S * SR), int(OVL_S * SR)
    starts = list(range(0, max(1, n - ov), L - ov)) or [0]
    ps = []
    for ci, s0 in enumerate(starts):
        seg = y[s0:s0 + L]
        if len(seg) < SR // 2:
            break
        x = fx(seg.astype(np.float32), sampling_rate=SR, return_tensors="pt").input_values
        with torch.no_grad():
            h0 = mq(x, output_hidden_states=True).hidden_states[0]
            p = H.chunk_probs(h0)
        T = p.shape[0]
        a = 0 if ci == 0 else int(round(ov / 2 / SR / DT))
        b = T if ci == len(starts) - 1 or s0 + L >= n else (L - ov) // (SR // 50) + int(round(ov / 2 / SR / DT))
        ps.append(p[a:b])
    return FTHead.smooth_cols(np.concatenate(ps))


def doc(p: str) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(p, dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def trich(fold: int, j: int, m: int, limit: int = 0) -> str:
    from v6.product.fthead import FTHead  # noqa: F401  (kiem duong dan he thong truoc khi nap mo hinh)
    os.makedirs(CD, exist_ok=True)
    ds = chia(ds_tep(fold), j, m)[: limit or None]
    mq, L12, ln, fx = nap()
    from v6.product.fthead import FTHead
    H = FTHead(os.path.join(CACHE, f"ft_ft4v_f{fold}.pt"), L12, ln, int8=True)
    assert H.first == 0 and len(H.layers) == 12, (H.first, len(H.layers))
    out, t0, dur = {}, time.time(), 0.0
    for n, (i, w) in enumerate(ds):
        y = doc(w); dur += len(y) / SR
        out[i] = diem(mq, H, fx, y).astype(np.float16)
        if n % 25 == 0:
            print(f"  {n}/{len(ds)} tep, {dur:.0f} s am, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(CD, f"ft4vq_f{fold}_s{j}of{m}.pkl")
    pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich fold {fold} shard {j}/{m}: {len(out)} tep, {dur:.0f} s am, {time.time() - t0:.0f} s tuong -> {p}")
    return p


def lech(a: np.ndarray, b: np.ndarray) -> tuple:
    T = min(len(a), len(b)); x, y = a[:T, 0].astype(np.float32), b[:T, 0].astype(np.float32)
    return float(np.abs(x - y).max()), float(x.max()), float(y.max())


def gop(m: int) -> None:
    rows = []
    for k in range(5):
        orig = pickle.load(open(os.path.join(CACHE, f"boundary_oof_ft4v_f{k}.pkl"), "rb"))
        ds = dict(ds_tep(k)); new = {}
        for j in range(m):
            new.update(pickle.load(open(os.path.join(CD, f"ft4vq_f{k}_s{j}of{m}.pkl"), "rb")))
        thieu = sorted(set(ds) - set(new)); assert not thieu, f"fold {k}: thieu {len(thieu)} tep int8, vd {thieu[:3]}"
        d = [lech(new[i], orig[i]) for i in new]
        dm = np.array([x[0] for x in d]); mx_q = np.array([x[1] for x in d]); mx_f = np.array([x[2] for x in d])
        out = dict(orig); out.update(new)
        p = os.path.join(CACHE, f"boundary_oof_ft4vq_f{k}.pkl")
        pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        rows.append(f"| {k} | {len(new)} | {len(orig) - len(new)} | {np.median(dm):.4f} | {np.percentile(dm, 99):.4f} | {dm.max():.4f} | "
                    f"{int(((mx_f >= 0.5) != (mx_q >= 0.5)).sum())} | {np.corrcoef(mx_f, mx_q)[0, 1]:.4f} |")
    print("| fold | tep int8 | tep giu fp (ngoai nat) | max\\|Δp\\| cot ghep / tep: trung vi | p99 | max | tep doi phia 0,5 (max cot ghep) | corr max tep fp / int8 |")
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))


def smoke() -> None:
    sys.path.insert(0, HT)
    from v6.product.fthead import FTHead
    ds = chia(ds_tep(0), 0, 600)[:3]
    mq, L12, ln, fx = nap()
    ck = os.path.join(CACHE, "ft_ft4v_f0.pt")
    H, Hb = FTHead(ck, L12, ln, int8=True), FTHead(ck, L12[6:], ln, int8=True)
    orig = pickle.load(open(os.path.join(CACHE, "boundary_oof_ft4v_f0.pkl"), "rb"))
    ok = True
    for i, w in ds:
        y = doc(w); q = diem(mq, H, fx, y); b = diem(mq, Hb, fx, y); o = np.asarray(orig[i], np.float32)
        T = min(len(q), len(o)); c = float(np.corrcoef(q[:T, 0], o[:T, 0])[0, 1]) if o[:T, 0].std() > 0 else 1.0
        cb = float(np.corrcoef(b[:T, 0], q[:T, 0])[0, 1]) if q[:T, 0].std() > 0 else 0.0
        dm = lech(q, o)[0]; good = (c >= 0.85 or dm <= 0.05) and abs(len(q) - len(o)) <= 2
        ok &= good
        print(f"{i} {len(y) / SR:.1f}s T {len(q)}/{len(o)}: int8 vs OOF fp corr {c:.3f} max|Δp| {dm:.4f}; _l6 vs dung corr {cb:.3f} -> {'OK' if good else 'LECH'}")
    print("SMOKE_Q06_I8_XANH" if ok else "SMOKE_Q06_I8_DO")


def chan() -> None:
    """chan doan smoke DO: 3 tep smoke x {than fp32 / int8} x {dau fp32 / int8} so voi OOF fp; them chuan hoa ft.norm thay fx."""
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, HT)
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    from v6.product.fthead import FTHead
    from v6.boundary import ft as FTB
    ds = chia(ds_tep(0), 0, 600)[:3]
    full = AutoModelForAudioClassification.from_pretrained(NAME, low_cpu_mem_usage=True); m = full.wav2vec2.eval(); del full
    m.encoder.layers = m.encoder.layers[:12]
    L12 = [copy.deepcopy(m.encoder.layers[i]) for i in range(12)]; ln = copy.deepcopy(m.encoder.layer_norm).float()
    m.encoder.layers = torch.nn.ModuleList([])
    mq = torch.quantization.quantize_dynamic(copy.deepcopy(m), {torch.nn.Linear}, dtype=torch.qint8)
    fx = AutoFeatureExtractor.from_pretrained(NAME)
    ck = os.path.join(CACHE, "ft_ft4v_f0.pt")
    Hf, Hq = FTHead(ck, L12, ln, int8=False), FTHead(ck, L12, ln, int8=True)
    orig = pickle.load(open(os.path.join(CACHE, "boundary_oof_ft4v_f0.pkl"), "rb"))
    for i, w in ds:
        y = doc(w); o = np.asarray(orig[i], np.float32)
        r = []
        for tn, tm in (("than32", m), ("than8", mq)):
            for hn, H in (("dau32", Hf), ("dau8", Hq)):
                q = diem(tm, H, fx, y); T = min(len(q), len(o))
                r.append(f"{tn}+{hn} corr {np.corrcoef(q[:T, 0], o[:T, 0])[0, 1]:.3f} max|Δ| {np.abs(q[:T, 0] - o[:T, 0]).max():.3f} max p {q[:T, 0].max():.3f}")
        with torch.no_grad():                                           # chuan hoa nhu ft.infer_file (norm) thay fx, fp32
            h0 = m(torch.from_numpy(FTB.norm(y))[None], output_hidden_states=True).hidden_states[0]
            q = FTHead.smooth_cols(Hf.chunk_probs(h0)); T = min(len(q), len(o))
        r.append(f"norm+fp32 corr {np.corrcoef(q[:T, 0], o[:T, 0])[0, 1]:.3f} max|Δ| {np.abs(q[:T, 0] - o[:T, 0]).max():.3f}")
        print(f"{i} {len(y) / SR:.1f}s OOF max p {o[:, 0].max():.3f} | " + " | ".join(r), flush=True)


def chan2() -> None:
    """smoke DO ca fp32 -> kiem gia thuyet: id nam o NHIEU boundary_oof_ft4v_f*; ft3_ghep.nap_fold update theo f0..f4 nen fold CUOI chua id thang.
    Voi 3 tep smoke + 2 tep nguyen_ban: fold nao chua id, person_fold / meta.fold, fp32 cua tung mo hinh fold vs OOF hieu luc."""
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, HT)
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    from v6.product.fthead import FTHead
    from v6.boundary import detect as DD
    P = [pickle.load(open(os.path.join(CACHE, f"boundary_oof_ft4v_f{k}.pkl"), "rb")) for k in range(5)]
    print("so id moi fold:", [len(x) for x in P], "; id o >= 2 fold:", sum(1 for i in set().union(*P) if sum(i in x for x in P) >= 2))
    ds = chia(ds_tep(0), 0, 600)[:3] + [x for x in ds_tep(0) if "nguyen_ban" in x[0]][:2]
    man = {e["id"]: e for s in SETS for e in json.load(open(os.path.join(KHO, "data_labels", "v6", s, "manifest.json"), encoding="utf-8"))}
    full = AutoModelForAudioClassification.from_pretrained(NAME, low_cpu_mem_usage=True); m = full.wav2vec2.eval(); del full
    m.encoder.layers = m.encoder.layers[:12]
    L12 = [copy.deepcopy(m.encoder.layers[i]) for i in range(12)]; ln = copy.deepcopy(m.encoder.layer_norm).float()
    m.encoder.layers = torch.nn.ModuleList([]); fx = AutoFeatureExtractor.from_pretrained(NAME)
    H = [FTHead(os.path.join(CACHE, f"ft_ft4v_f{k}.pt"), L12, ln, int8=False) for k in range(5)]
    for i, w in ds:
        y = doc(w); co = [k for k in range(5) if i in P[k]]; o = np.asarray(P[co[-1]][i], np.float32)
        r = []
        for k in range(5):
            q = diem(m, H[k], fx, y); T = min(len(q), len(o))
            r.append(f"f{k} corr {np.corrcoef(q[:T, 0], o[:T, 0])[0, 1]:.3f} maxp {q[:T, 0].max():.3f}")
        print(f"{i}: o fold {co} (hieu luc f{co[-1]}, max p {o[:, 0].max():.3f}); person_fold {DD.person_fold(man[i]['meta'])} meta.fold {man[i]['meta'].get('fold')} | " + " | ".join(r), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["trich", "gop", "smoke", "chan", "chan2"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, HT)
    {"trich": lambda: trich(a.fold, a.shard, a.nshard, a.limit), "gop": lambda: gop(a.nshard), "smoke": smoke, "chan": chan, "chan2": chan2}[a.buoc]()
