# -*- coding: utf-8 -*-
"""H1 (lanes/P4/moi_1116/BAO_h1_sinh_doi.md): BAN SAO cua experts/P4/n1116/vong_1118/ssl_ft8.py (= ssl_ft.py + che do truc tuyen), cong thuc FTBE giu nguyen
(doan 3 s, tam U[1, 2] s, K 12, LoRA tang 13-18, dau {12,14,16,18}, bs 32, 2 epoch, lr, bang tam_hn, fold) + AM SINH DOI:
  moi hang DUONG xoa (y 1, op xoa_loi trong meta.edits) -> cung cua 3 s tren tep GOC (host = nguyen_ban, data/natural_v6/hosts*), tam = diem tuong ung
  (can trai bang tuong quan cheo dang song), nhan 0, cung fold; sampler dat cap chung lo; loss = BCE + H1_LAM * mean relu(H1_M - (s_duong - s_sinh_doi)).
  cap            : (CPU) can chinh + bang sinh doi -> cache/n1118_h1/sinh_doi.pkl + md kiem
  Ten tep theo --tag (seed nam trong tag: _h1 / _h1s1 / _h1s2; FT_SEED dat seed). CD = cache/n1118_h1. Duoi day la docstring goc.
ssl_ft (lanes/P4/moi_1116): TINH CHINH w2v-BERT 2.0 (LoRA r16 tren attention + 2 FFN cua tang 13-18) cho moi XOA,
tren bang tam (a) u (b) u am kho (c) cua ssl_lon (tam_hn.pkl, chi doc), fold theo nguoi, 1 seed.
Doan cat: 3,015 s am (L mau = dung 150 khung 20 ms) quanh tam, tam nam ngau nhien (co dinh theo hang) trong [1, 2] s cua doan;
dau = ssl_lon.dau tren 4 tang {12, 14, 16, 18}, cua so +-25 khung (+-0,5 s) quanh tam.
Tang 1-12 dong bang -> hs[12] cua moi doan tinh MOT lan (cache f12.npy), 5 fold dung chung; moi buoc hoc chi chay 6 tang tren.
  cache          : (GPU) hs[12] cho moi hang tam_hn -> cache/f12<tag>.npy (N, 150, 1024) fp16 + cat<tag>.npz (s0 mau, p khung)
  hoc --fold f   : (GPU) LoRA + dau tren fold != f, checkpoint moi epoch, OOF hang fold f -> cache/oof<tag>_f{f}.npy
  day            : (GPU) cham DAY tep that + tep co moc xoa: doan L buoc 1 s, moi khung chan lay tu doan co tam gan nhat -> day_ft<tag>.pkl
  bao            : (CPU) AUC so probe dong bang (oof_w2vbert_m / _hn) + ty le bat o tau muc tep (ssl_lon.bao_day)
  selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

HUB = os.path.join(os.environ.get("HF_HOME", ""), "hub")
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ssl_lon"))
from experts.P4 import common as C  # noqa: E402
import ssl_lon as SL  # noqa: E402  (chi dung ham: dau, auc, lg, bao_day, nap_bb)

CD = os.path.join(C.P4, "cache", "n1118_h1")
SEED = int(os.environ.get("FT_SEED", "0")); SFX = ""                     # H1: seed nam trong --tag   # dieu phoi 16/11: seed xac nhan (mac dinh 0 = y nhu cu)
SLCD = SL.CD
DOAN, TAM, ONLINE = float(os.environ.get("FT8_DOAN", "3")), float(os.environ.get("FT8_TAM", "0.5")), os.environ.get("FT8_ONLINE", "1") == "1"   # H1: mac dinh truc tuyen (f12.npy cua ssl_ft da bi xoa, 17,9 GB > han 15 GB)
FR = int(round(DOAN * 50)); L = 400 + (2 * FR - 1) * 160; HW = SL.HW         # 3 s: 48240 mau -> 300 khung fbank -> 150 khung 20 ms
HOP = int(float(os.environ.get("FT8_HOP", "1")) * 16000)
K = int(os.environ.get("FT8_K", "12")); TOP = 18 - K; TAKE = tuple(t - K for t in (12, 14, 16, 18))   # dau doc hs[12], hs[14], hs[16], hs[18]
LORA = ("self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v", "self_attn.linear_out",
        "ffn1.intermediate_dense", "ffn1.output_dense", "ffn2.intermediate_dense", "ffn2.output_dense")


def lora_wrap(layers, r=16, al=32, dr=0.1):
    import torch
    nn = torch.nn

    class Lora(nn.Module):
        def __init__(s, lin):
            super().__init__()
            s.lin = lin; s.A = nn.Parameter(torch.randn(r, lin.in_features) / lin.in_features ** 0.5); s.B = nn.Parameter(torch.zeros(lin.out_features, r))
            s.d = nn.Dropout(dr); s.k = al / r

        def forward(s, x):
            return s.lin(x) + (s.d(x) @ s.A.t().to(x.dtype) @ s.B.t().to(x.dtype)) * s.k
    for p in layers.parameters():
        p.requires_grad_(False)
    for ly in layers:
        for t in LORA:
            par, nm = t.split(".")
            setattr(getattr(ly, par), nm, Lora(getattr(getattr(ly, par), nm)))
    return layers


def chay_tren(layers, h):
    """h = hs[12] (B, FR, D) -> list 4 tang (hs12, hs14, hs16, hs18)."""
    import torch
    from torch.utils.checkpoint import checkpoint
    out = [h] if 0 in TAKE else []
    for j, ly in enumerate(layers):
        f = lambda z, ly=ly: ly(z, attention_mask=None, relative_position_embeddings=None, conv_attention_mask=None)[0]  # noqa: E731
        h = checkpoint(f, h, use_reentrant=False) if torch.is_grad_enabled() else f(h)          # gradient checkpointing tung tang
        if j + 1 in TAKE:
            out.append(h)
    return out


def cua_so(hs, p):
    """hs: list 4 x (B, FR, D), p: (B,) khung tam -> (B, 4, 51, D)."""
    import torch
    H = torch.nn.functional.pad(torch.stack(hs, 1), (0, 0, HW, HW))
    return torch.stack([H[b, :, int(q):int(q) + 2 * HW + 1] for b, q in enumerate(p)])


def nap_tam():
    return pickle.load(open(os.path.join(SLCD, "tam_hn.pkl"), "rb"))


def doan(x, s0):
    c = x[s0:s0 + L]
    return np.pad(c, (0, L - len(c))) if len(c) < L else c


def cache(a) -> None:
    import soundfile as sf
    import torch
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    torch.set_num_threads(1); dev = "cuda"
    T = nap_tam(); N = a.lim or len(T["id"]); rng = np.random.default_rng(0)
    fx, m = SL.nap_bb("w2vbert", dev); m.encoder.layers = m.encoder.layers[:K]
    out = np.lib.format.open_memmap(os.path.join(CD, f"f12{a.tag}.npy.tmp"), "w+", np.float16, (N, FR, 1024))
    s0s, ps = np.zeros(N, np.int64), np.zeros(N, np.int64)
    u = rng.uniform(DOAN / 2 - TAM, DOAN / 2 + TAM, len(T["id"]))
    by = {}
    for k in range(N):
        by.setdefault(T["id"][k], []).append(k)
    t0, giay = time.time(), 0.0
    for n, (i, rows) in enumerate(by.items()):
        x = doc_wav(T["wav"][i]); dur = len(x)
        for k in rows:
            c = int(T["tc"][k] * 16000); s0s[k] = int(np.clip(c - u[k] * 16000, 0, max(dur - L, 0)))
            ps[k] = min(int((c - s0s[k]) / 320), FR - 1)
        for b in range(0, len(rows), 16):
            rr = rows[b:b + 16]
            inp = fx([doan(x, s0s[k]) for k in rr], sampling_rate=16000, return_tensors="pt")
            assert inp["input_features"].shape[1] == FR, inp["input_features"].shape
            inp = {kk: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for kk, v in inp.items()}
            with torch.no_grad():
                h = m(**inp, output_hidden_states=True).hidden_states[K]
            out[rr] = h.cpu().numpy(); giay += len(rr) * L / 16000
        if n % 500 == 0:
            print(f"  {n}/{len(by)} tep, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    out.flush(); del out
    os.replace(os.path.join(CD, f"f12{a.tag}.npy.tmp"), os.path.join(CD, f"f12{a.tag}.npy"))
    np.savez(os.path.join(CD, f"cat{a.tag}.npz"), s0=s0s, p=ps)
    dt = time.time() - t0
    print(f"cache: {N} hang, {len(by)} tep, {giay / 3600:.2f} h doan, {dt:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
          f"(reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)


def mo_hinh(dev, dtype):
    """6 tang tren (13..18) + LoRA, va dau 4 tang. Tra (layers, head)."""
    import torch
    from transformers import AutoModel
    m = AutoModel.from_pretrained(SL.BB["w2vbert"][0], cache_dir=HUB, dtype=dtype)
    layers = lora_wrap(m.encoder.layers[K:K + TOP]); del m
    torch.manual_seed(SEED); head = SL.dau(len(TAKE), 1024)
    return layers.to(dev), head.to(dev)


def trainable(layers, head):
    return {**{"L." + n: p for n, p in layers.named_parameters() if p.requires_grad}, **{"H." + n: p for n, p in head.named_parameters()}}


M_H1, LAM_H1 = float(os.environ.get("H1_M", "1.0")), float(os.environ.get("H1_LAM", "1.0"))   # dat TRUOC khi chay (BAO_h1_sinh_doi §1)
SDP = os.path.join(CD, "sinh_doi.pkl")


def mo_rong(T, lim: int):
    """Them hang sinh doi vao cuoi bang: (T mo rong, N0 so hang goc, tw {hang duong k: hang sinh doi}, u tam trong doan).
    u hang goc = DUNG rng(0) cua cache()/ssl_ft; u sinh doi = u cua hang duong (cung vi tri tam trong doan -> phan trai cua cua so trung bit)."""
    N0 = lim or len(T["id"]); u0 = np.random.default_rng(0).uniform(DOAN / 2 - TAM, DOAN / 2 + TAM, len(T["id"]))
    D = pickle.load(open(SDP, "rb")); keep = D["k"] < N0; k = D["k"][keep]
    E = {"id": np.r_[T["id"][:N0], D["id"][keep]].astype(object), "tc": np.r_[T["tc"][:N0], D["tc"][keep]],
         "y": np.r_[T["y"][:N0], np.zeros(len(k), np.int64)], "fold": np.r_[T["fold"][:N0], T["fold"][k]], "wav": {**T["wav"], **D["wav"]}}
    assert (E["fold"][N0:] == T["fold"][k]).all() and (T["y"][k] == 1).all()
    return E, N0, {int(kk): N0 + j for j, kk in enumerate(k)}, np.r_[u0[:N0], u0[k]]


def truc_tuyen(T, u, dev: str):
    """(P khung tam, lay(b) -> hs[K] (B, FR, D) float tren dev): wav cua moi tep vao RAM (fp16), than dong bang (tang 1..K) chay moi lo.
    s0 / p tinh DUNG nhu cache() voi u cho truoc."""
    import torch
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    N = len(T["id"]); t0 = time.time()
    X = {i: doc_wav(T["wav"][i]).astype(np.float16) for i in dict.fromkeys(T["id"].tolist())}
    s0s, ps = np.zeros(N, np.int64), np.zeros(N, np.int64)
    for k in range(N):
        c = int(T["tc"][k] * 16000); s0s[k] = int(np.clip(c - u[k] * 16000, 0, max(len(X[T["id"][k]]) - L, 0))); ps[k] = min(int((c - s0s[k]) / 320), FR - 1)
    print(f"truc tuyen: {N} hang, {len(X)} tep, {sum(map(len, X.values())) / 16000 / 3600:.2f} h am vao RAM, {time.time() - t0:.0f}s; DOAN {DOAN} s FR {FR} L {L}, K {K}", flush=True)
    fx, m = SL.nap_bb("w2vbert", dev); m.encoder.layers = m.encoder.layers[:K]; m.eval()

    def lay(b):
        inp = fx([doan(X[T["id"][k]].astype(np.float32), s0s[k]) for k in b], sampling_rate=16000, return_tensors="pt")
        assert inp["input_features"].shape[1] == FR, inp["input_features"].shape
        inp = {kk: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for kk, v in inp.items()}
        with torch.no_grad():
            return m(**inp, output_hidden_states=True).hidden_states[K].float()
    return ps, lay


def hoc(a) -> None:
    import torch
    torch.set_num_threads(2); dev = "cuda"; f = a.fold
    t0 = time.time(); T = nap_tam(); E, N, tw, u = mo_rong(T, a.lim)
    P, lay = truc_tuyen(E, u, dev)                                         # H1: luon truc tuyen
    Y = E["y"].astype(np.float32); fold = E["fold"][:N]
    tr, te = np.where(fold != f)[0], np.where(fold == f)[0]                # chi hang GOC; sinh doi di kem hang duong cua no
    layers, head = mo_hinh(dev, torch.float16); W = trainable(layers, head)                # tang goc fp16 (dong bang), LoRA + dau fp32
    opt = torch.optim.AdamW([{"params": [p for n, p in W.items() if n.startswith("L.")], "lr": a.lr},
                             {"params": [head.w], "lr": 2e-2, "weight_decay": 0},
                             {"params": [p for n, p in W.items() if n.startswith("H.") and n != "H.w"], "lr": 1e-3}], weight_decay=0.01)
    spe = len(tr) // a.bs; steps = a.steps or a.ep * spe
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, 2e-2, 1e-3], total_steps=steps, pct_start=0.1)
    sc = torch.amp.GradScaler(); ck = os.path.join(CD, f"ck{a.tag}_f{f}.pt"); ep0 = 0
    if os.path.exists(ck):
        S = torch.load(ck, map_location=dev); [W[n].data.copy_(v) for n, v in S["W"].items()]
        opt.load_state_dict(S["opt"]); sch.load_state_dict(S["sch"]); sc.load_state_dict(S["sc"]); ep0 = S["ep"]
        print(f"tiep tu checkpoint epoch {ep0}", flush=True)
    t0, st, sb, sm = time.time(), 0, 0.0, 0.0
    print(f"fold {f}: hoc {len(tr)} (duong {int(Y[tr].sum())}, co sinh doi {sum(k in tw for k in tr)}), cham {len(te)}, {spe} buoc/epoch, tong {steps} buoc, "
          f"margin m {M_H1} lam {LAM_H1}, tham so hoc {sum(p.numel() for p in W.values()) / 1e6:.2f} M", flush=True)
    for ep in range(ep0, a.ep):
        layers.train(); head.train(); rng = np.random.default_rng(1000 * f + ep + 100000 * SEED)
        for bi, b in enumerate(np.array_split(rng.permutation(tr), spe)):  # lo goc y nhu ssl_ft; sinh doi noi them vao CHINH lo cua hang duong
            if a.steps and st >= a.steps:
                break
            b = np.sort(b); jp = [j for j, k in enumerate(b) if k in tw]; bb = np.r_[b, [tw[b[j]] for j in jp]].astype(np.int64)
            x = lay(bb); y = torch.from_numpy(Y[bb]).to(dev)
            with torch.autocast(dev, torch.float16):
                s_ = head(cua_so(chay_tren(layers, x), P[bb]).float()).float()
            lb = torch.nn.functional.binary_cross_entropy_with_logits(s_, y)
            lm = torch.relu(M_H1 - (s_[jp] - s_[len(b):])).mean() if jp else s_.sum() * 0
            lo = lb + LAM_H1 * lm; sb += lb.item(); sm += lm.item()
            opt.zero_grad(set_to_none=True); sc.scale(lo).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(W.values()), 1.0); sc.step(opt); sc.update(); sch.step(); st += 1
            if bi % 200 == 0 or (a.steps and bi < 5):
                print(f"  ep {ep} buoc {bi}/{spe} bce {lb.item():.4f} margin {lm.item():.4f} (TB {sb / st:.4f} / {sm / st:.4f}) cap/lo {len(jp)} {time.time() - t0:.0f}s ({(time.time() - t0) / st:.3f} s/buoc) "
                      f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
        if not a.steps:
            torch.save({"W": {n: p.detach() for n, p in W.items()}, "opt": opt.state_dict(), "sch": sch.state_dict(), "sc": sc.state_dict(), "ep": ep + 1}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)                                    # ghi tam roi doi ten (luat 17/11)
            print(f"  xong epoch {ep}, {time.time() - t0:.0f}s, luu {ck}", flush=True)
    layers.eval(); head.eval(); t1 = time.time()
    kp = np.array([k for k in te if k in tw], np.int64); ev = np.r_[te, [tw[k] for k in kp]].astype(np.int64); sco = np.full(len(ev), np.nan, np.float32)
    with torch.no_grad(), torch.autocast(dev, torch.float16):
        for s in range(0, len(ev), 64):
            b = ev[s:s + 64]; x = lay(b)
            sco[s:s + 64] = head(cua_so(chay_tren(layers, x), P[b]).float()).float().cpu().numpy()
    oof, osd = sco[:len(te)], sco[len(te):]
    if not a.steps or a.lim:
        torch.save({n: p.detach().cpu() for n, p in W.items()}, os.path.join(CD, f"m{a.tag}_f{f}.pt"))
        np.save(os.path.join(CD, f"oof{a.tag}_f{f}.npy"), np.c_[te, oof])
        np.save(os.path.join(CD, f"oofsd{a.tag}_f{f}.npy"), np.c_[kp, oof[np.searchsorted(te, kp)], osd])   # (hang duong, s duong, s sinh doi)
    from sklearn.metrics import roc_auc_score
    A = (T["nhom"][te] == "a"); am = ~(Y[te] == 1) & T["real"][te] & ~(T["vss"][te] & T["vi"][te]); m = A & T["vi"][te] & ((Y[te] == 1) | am)
    dp = oof[np.searchsorted(te, kp)] - osd
    print(f"fold {f}: cham {len(ev)} ({len(kp)} sinh doi) trong {time.time() - t1:.0f}s; AUC (a) vi fold nay {roc_auc_score(Y[te][m], oof[m]) if len(set(Y[te][m])) == 2 else float('nan'):.3f}; "
          f"cap s_duong > s_sinh_doi {np.mean(dp > 0) if len(dp) else float('nan'):.3f} (trung vi hieu {np.median(dp) if len(dp) else float('nan'):.2f}); "
          f"tong {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)


def ncc(h: np.ndarray, s: np.ndarray) -> np.ndarray:
    """tuong quan cheo CHUAN HOA cua doan s tren moi vi tri cua h (che do valid)."""
    from scipy.signal import fftconvolve
    num = fftconvolve(h, s[::-1], "valid"); e = np.sqrt(np.maximum(fftconvolve(h * h, np.ones(len(s)), "valid"), 1e-12))
    return num / (e * np.linalg.norm(s) + 1e-12)


def host_wav(m: dict) -> str:
    return os.path.join(C.BASE, "data", "natural_v6", "hosts" if m["lang"] == "vi" else "hosts_en", m["source"], m["host_file"] + ".wav")


def man_goc() -> dict:
    import json
    return {r["id"]: r for s in ("natvi", "naten") for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")) if r["cfg"] == "goc"}


def cap(a) -> None:
    """Can chinh moi moc xoa cua hang duong voi tep goc bang NCC dang song (KHONG doan quy uoc start/end/joint):
    trai = x[j-1 s, j-50 ms], phai = x[j+50 ms, j+1 s] (bo vung fade); lech trai / phai = vi tri dinh NCC tren host - vi tri tren tep sua.
    Sinh doi hop le neu dinh NCC trai >= 0,95; tam sinh doi = tc + lech trai (diem bat dau doan bi xoa tren tep goc + cung do lech tam-moc)."""
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    T = nap_tam(); MAN = man_goc(); nb = {r["meta"]["host_file"]: r for r in MAN.values() if r["kind"] == "nguyen_ban"}
    pos = np.where(T["y"] == 1)[0]; J = {}
    for k in pos:
        js = [e["joint"] for e in MAN[T["id"][k]]["meta"]["edits"] if e.get("op") == "xoa_loi"]
        J[k] = min(js, key=lambda j: abs(j - T["tc"][k]))
    R, t0, ktra_nb = {}, time.time(), []
    for n, (i, j) in enumerate(sorted({(T["id"][k], J[k]) for k in pos})):
        r = MAN[i]; m = r["meta"]; x = doc_wav(T["wav"][i]); h = doc_wav(host_wav(m)); jj = int(round(j * 16000))
        out = {}
        for nm, lo_, hi_ in (("L", -16000, -800), ("R", 800, 16000)):
            a0, a1 = max(0, jj + lo_), min(len(x), jj + hi_)
            if a1 - a0 < 4000 or a1 - a0 > len(h):
                out[nm] = (np.nan, np.nan); continue
            c = ncc(h, x[a0:a1]); q = int(np.argmax(c)); out[nm] = ((q - a0) / 16000, float(c[q]))
        R[(i, j)] = {"lagL": out["L"][0], "pkL": out["L"][1], "lagR": out["R"][0], "pkR": out["R"][1], "nedit": len(m["edits"]),
                     "dlen": (len(h) - len(x)) / 16000, "host": host_wav(m), "kind": r["kind"], "lang": m["lang"]}
        if m["host_file"] in nb and len(ktra_nb) < 200:
            y = doc_wav(os.path.join(C.D.V4, nb[m["host_file"]]["wav"])); ktra_nb.append(len(y) == len(h) and float(np.abs(y - h).max()) == 0.0)
        if n % 300 == 0:
            print(f"  {n} moc, {time.time() - t0:.0f}s", flush=True)
    ok = {key: v["pkL"] >= 0.95 for key, v in R.items()}
    K_ = np.array([k for k in pos if ok[(T["id"][k], J[k])]], np.int64)
    D = {"k": K_, "id": np.array(["host:" + os.path.basename(R[(T["id"][k], J[k])]["host"])[:-4] for k in K_], object),
         "tc": np.array([T["tc"][k] + R[(T["id"][k], J[k])]["lagL"] for k in K_]), "R": R, "J": J}
    D["wav"] = {"host:" + os.path.basename(v["host"])[:-4]: v["host"] for v in R.values()}
    pickle.dump(D, open(SDP + ".tmp", "wb")); os.replace(SDP + ".tmp", SDP)
    V = list(R.values()); f = lambda c: np.array([v[c] for v in V], float)  # noqa: E731
    pkL, pkR, lagL, lagR, dl, ne = f("pkL"), f("pkR"), f("lagL"), f("lagR"), f("dlen"), f("nedit")
    one = ne == 1; okR = pkR >= 0.95
    L = ["# H1 — kiểm căn chỉnh sinh đôi (NCC dạng sóng tệp sửa ↔ tệp gốc host)", "",
         f"- hàng dương (y 1) trong tam_hn: {len(pos)} → mốc xoá duy nhất {len(R)}; mọi hàng dương nằm ở mốc op xoa_loi (khoảng cách tc−joint ≤ 0,11 s).",
         f"- đỉnh NCC trái ≥ 0,95: {np.mean(pkL >= 0.95):.4f} ({int((pkL >= 0.95).sum())}/{len(R)}); trung vị {np.nanmedian(pkL):.4f}, p1 {np.nanpercentile(pkL, 1):.4f}",
         f"- đỉnh NCC phải ≥ 0,95: {np.mean(okR):.4f}; trung vị {np.nanmedian(pkR):.4f}",
         f"- lệch trái (host − sửa) = 0 mẫu: {np.mean(np.abs(lagL) < 1 / 16000):.4f}; |lệch trái| ≤ 1 ms: {np.mean(np.abs(lagL) <= 0.001):.4f}; lệch trái khác 0 (tệp nhiều sửa, sửa trước mốc): {int((np.abs(lagL) >= 1 / 16000).sum())}",
         f"- độ dài bị xoá (lệch phải − lệch trái), tệp 1 sửa: trung vị {np.nanmedian((lagR - lagL)[one]):.3f} s; khớp (len host − len sửa) ±1 ms: "
         f"{np.mean(np.abs((lagR - lagL) - dl)[one & okR] <= 0.001):.4f} ({int((one & okR).sum())} mốc)",
         f"- host thô (data/natural_v6/hosts*) ≡ nguyen_ban cùng host_file (bit, kiểm {len(ktra_nb)} tệp): {sum(ktra_nb)}/{len(ktra_nb)}",
         f"- sinh đôi được dùng: {len(K_)} / {len(pos)} hàng dương; tệp gốc {len(D['wav'])}",
         "", "Quy ước suy ra (đo, không đoán): `edits.start/end` = cửa ±0,25 s quanh `joint` trên TỆP SỬA (end − start = 0,5 s ở mọi mốc), không phải đoạn bị xoá; "
         "tiền tố trước `joint` trùng bit tệp gốc (lệch 0) nên điểm bắt đầu đoạn bị xoá trên tệp gốc = `joint` + lệch trái."]
    md = "\n".join(L) + "\n"; print(md); open(os.path.join(KHO, "experts", "P4", "dem", "N1118_H1_CAN_CHINH.md"), "w", encoding="utf-8").write(md)


VANG = ("vang03", "vang06", "vang10")


def dk_rows():
    import json
    dk = json.load(open(os.path.join(C.BASE, "data_labels", "v6", "p4_dieukien", "manifest.json"), encoding="utf-8"))
    return [r for r in dk if r["id"].split("_")[1] in VANG and len(C.joints2(r["meta"])[1])]


def tap_day(a) -> dict:
    """{id: {wav, fold}}: mac dinh tep goc natvi / naten that + co moc xoa; --bo p4_dieukien: tep vang03/06/10 co moc xoa (fold = fold nguoi noi)."""
    if a.bo:
        return {r["id"]: {"wav": os.path.normpath(os.path.join(C.D.V4, r["wav"])), "fold": C.D.person_fold(r["meta"])} for r in dk_rows()}
    items = C.items_nat()
    return {i: v for i, v in items.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v.get("wav") and v["meta"].get("lang") in ("vi", "en")
            and (v["real"] or len(C.joints2(v["meta"])[1]))}


def bao_vang(a) -> None:
    """Lat vang: ty le bat moc xoa o tau_ft muc tep (tep that goc natvi / naten, vi bo VSS) — tep nguon goc vs cung tep qua vang03/06/10."""
    items = C.items_nat(); P = pickle.load(open(os.path.join(CD, f"day_ft{a.tag}.pkl"), "rb")); Q = pickle.load(open(os.path.join(CD, f"day_ft{a.tag}_p4_dieukien.pkl"), "rb"))
    def bat(c, js, tau):
        c = np.asarray(c, np.float32); return [c[max(int(j / C.DT) - HW, 0):int(j / C.DT) + HW + 1].max() >= tau for j in js]
    print("| ngon ngu | dieu kien | tep | moc xoa | bat goc (cung tep nguon) | bat dieu kien | x muc goc |\n|---|---|---|---|---|---|---|")
    for lgn in ("vi", "en"):
        that = [i for i in P if items[i]["meta"]["lang"] == lgn and items[i]["real"] and not (lgn == "vi" and items[i]["meta"].get("source") == "vss")]
        tau = np.quantile([np.asarray(P[i], np.float32).max() for i in that], 0.995, method="higher")
        for cd in VANG:
            R = [r for r in dk_rows() if r["id"].split("_")[1] == cd and r["meta"]["lang"] == lgn and r["id"] in Q and r["src"] in P]
            g = [b for r in R for b in bat(P[r["src"]], C.joints2(items[r["src"]]["meta"])[1], tau)]
            d = [b for r in R for b in bat(Q[r["id"]], C.joints2(r["meta"])[1], tau)]
            if R:
                print(f"| {lgn} (tau {tau:.2f}) | {cd} | {len(R)} | {len(d)} | {np.mean(g):.3f} | {np.mean(d):.3f} | {np.mean(d) / max(np.mean(g), 1e-9):.2f} |")


def day(a) -> None:
    import soundfile as sf
    import torch
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    torch.set_num_threads(2); dev = "cuda"
    items = tap_day(a); ids = sorted(items, key=lambda i: (items[i]["fold"], -sf.info(items[i]["wav"]).frames))
    if a.lim:
        ids = ids[:a.lim]
    fx, m = SL.nap_bb("w2vbert", dev); m.encoder.layers = m.encoder.layers[:K + TOP]
    lora_wrap(m.encoder.layers[K:]); m.half().to(dev); top = m.encoder.layers[K:]; m.encoder.layers = m.encoder.layers[:K]
    torch.manual_seed(0); head = SL.dau(len(TAKE), 1024).to(dev).eval(); m.eval(); top.eval()
    W = trainable(top, head); fcur = None
    out, t0, giay = {}, time.time(), 0.0
    for n, i in enumerate(ids):
        if items[i]["fold"] != fcur:
            fcur = items[i]["fold"]; S = torch.load(os.path.join(CD, f"m{a.tag}_f{fcur}.pt"), map_location=dev)
            for k, v in S.items():
                W[k].data.copy_(v)
        x = doc_wav(items[i]["wav"]); nn_ = len(x); giay += nn_ / 16000
        st = [0] if nn_ <= L else list(range(0, nn_ - L, HOP)) + [nn_ - L]
        Tn = int(round(nn_ / 16000 / C.DT)); g = np.arange(0, Tn, 2)
        cen = np.array(st) / 320 + FR / 2; kk = np.abs(g[:, None] - cen[None]).argmin(1)
        pp = np.clip(np.round(g - np.array(st)[kk] / 320).astype(int), 0, FR - 1); sc = np.zeros(len(g), np.float32)
        with torch.no_grad():
            for b in range(0, len(st), 8):
                inp = fx([doan(x, s) for s in st[b:b + 8]], sampling_rate=16000, return_tensors="pt")
                inp = {k: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for k, v in inp.items()}
                hs = chay_tren(top, m(**inp, output_hidden_states=True).hidden_states[K])
                for j in range(b, min(b + 8, len(st))):
                    w = np.where(kk == j)[0]
                    if len(w):
                        sc[w] = head(cua_so([h[j - b:j - b + 1].expand(len(w), -1, -1) for h in hs], pp[w]).float()).float().cpu().numpy()
        out[i] = np.repeat(sc, 2)[:Tn].astype(np.float16)
        if n % 300 == 0:
            print(f"  {n}/{len(ids)} tep, {time.time() - t0:.0f}s, {giay / 3600:.2f} h, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    pickle.dump(out, open(os.path.join(CD, f"day_ft{a.tag}{'_' + a.bo if a.bo else ''}.pkl"), "wb"))
    dt = time.time() - t0
    print(f"day ft: {len(ids)} tep, {giay / 3600:.2f} h, {dt:.0f}s, RTF {dt / giay:.4f}, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
          f"(reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)


def ghep_oof(tag, N):
    o = np.full(N, np.nan)
    for f in range(5):
        x = np.load(os.path.join(CD, f"oof{tag}_f{f}.npy")); o[x[:, 0].astype(int)] = x[:, 1]
    return o


def bao(a) -> None:
    from scipy.stats import pearsonr
    T = nap_tam(); N = len(T["id"]); ft = ghep_oof(a.tag, N); np.save(os.path.join(CD, f"oof_ft{a.tag}.npy"), ft)
    sfx = a.tag[3:]; S = {"ft": ft, "ssl_ft (FTBE)": np.load(os.path.join(C.P4, "cache", "n1116_ssl_ft", f"oof_ft{'_' + sfx if sfx else ''}.npy"))[:N]}   # _h1 <-> LoRA FTBE cung seed
    for b in ("w2vbert_m", "w2vbert_hn"):
        p = os.path.join(SLCD, f"oof_{b}.npy")
        if os.path.exists(p):
            v = np.load(p)[:N]; S[b] = np.r_[v, np.full(N - len(v), np.nan)]
    y, vi = T["y"] == 1, T["vi"]; am = ~y & T["real"] & ~(T["vss"] & vi)
    A, B, Cc = T["nhom"] == "a", T["nhom"] == "b", T["nhom"] == "c"
    print("| tap | n+ / n- | " + " | ".join(S) + " | H6 |\n|---|---|" + "---|" * (len(S) + 1))
    for lgn, LL in (("vi", vi), ("en", ~vi)):
        rows = [("(a) tat ca", A, None, A), ("(a) xoa_loi_ky", A, T["kind"] == "xoa_loi_ky", A), ("(a) fade >= 20 ms", A, T["fade"] >= 20, A),
                ("(b) tat ca", B, None, B), ("(b) khong ung vien", B, T["h6m"] < 0.02, B), ("(b) duong vs am kho (c)", B, None, Cc)]
        for nm, G, Pm, Gn in rows:
            pos = G & LL & y & (Pm if Pm is not None else True); neg = Gn & LL & am; mm = pos | neg
            h = (T["h6"] if nm.startswith("(a)") else T["h6m"])[mm]
            print(f"| {lgn} {nm} | {pos.sum()} / {neg.sum()} | " + " | ".join(f"{SL.auc(y[mm], s[mm]):.3f}" for s in S.values()) + f" | {SL.auc(y[mm], h):.3f} |")
    for lgn, LL in (("vi", vi), ("en", ~vi)):
        mm = A & LL & (y | am); lh = SL.lg(T["h6"]); ok = mm & ~np.isnan(lh)
        print(f"- {lgn}: Pearson(ft, logit H6) tren (a) {pearsonr(ft[ok], lh[ok])[0]:.3f}; Pearson(ft, w2vbert_m) {pearsonr(ft[ok], S['w2vbert_m'][ok])[0]:.3f}")
    sd = np.concatenate([np.load(os.path.join(CD, f"oofsd{a.tag}_f{f}.npy")) for f in range(5)]); kk = sd[:, 0].astype(int); dp = sd[:, 1] - sd[:, 2]
    print(f"\nCap OOF (cua 3 s, dau tai tam): {len(sd)} cap; s_duong > s_sinh_doi: vi {np.mean(dp[T['vi'][kk]] > 0):.3f}, en {np.mean(dp[~T['vi'][kk]] > 0):.3f}; "
          f"trung vi hieu vi {np.median(dp[T['vi'][kk]]):.2f}, en {np.median(dp[~T['vi'][kk]]):.2f}; trung vi s_sinh_doi {np.median(sd[:, 2]):.2f}")
    if os.path.exists(os.path.join(CD, f"day_ft{a.tag}.pkl")):
        SL.CD = CD; SL.bao_day(argparse.Namespace(bb="ft", tag=a.tag))
        cap_day(a.tag, sfx)


def cap_day(tag: str, sfx: str) -> None:
    """Cap tren DIEM DAY (cung giao thuc bat): moc xoa tren tep sua vs diem tuong ung tren tep nguyen_ban cung host (chi host co nguyen_ban trong natvi / naten).
    max +-0,5 s; so LoRA FTBE (n1116_ssl_ft day_ft.pkl, seed 0) voi ban nay. Chi bao, ngoai cong."""
    D = pickle.load(open(SDP, "rb")); MAN = man_goc(); nb = {r["meta"]["host_file"]: i for i, r in MAN.items() if r["kind"] == "nguyen_ban"}
    items = C.items_nat(); Q = {"ft": pickle.load(open(os.path.join(CD, f"day_ft{tag}.pkl"), "rb"))}
    if not sfx:
        Q["ssl_ft (FTBE)"] = pickle.load(open(os.path.join(C.P4, "cache", "n1116_ssl_ft", "day_ft.pkl"), "rb"))
    mx = lambda c, t: float(np.asarray(c, np.float32)[max(int(t / C.DT) - HW, 0):int(t / C.DT) + HW + 1].max())  # noqa: E731
    for nm, P in Q.items():
        for lgn in ("vi", "en"):
            that = [i for i in P if items[i]["meta"]["lang"] == lgn and items[i]["real"] and not (lgn == "vi" and items[i]["meta"].get("source") == "vss")]
            tau = np.quantile([np.asarray(P[i], np.float32).max() for i in that], 0.995, method="higher"); r = []
            for (i, j), v in D["R"].items():
                h = nb.get(MAN[i]["meta"]["host_file"])
                if v["pkL"] >= 0.95 and h in P and i in P and v["lang"] == lgn:
                    r.append((mx(P[i], j), mx(P[h], j + v["lagL"])))
            r = np.array(r)
            if len(r):
                print(f"- day {nm} {lgn}: {len(r)} cap; tau {tau:.2f}; s_sua > s_goc {np.mean(r[:, 0] > r[:, 1]):.3f}; bat moc sua {np.mean(r[:, 0] >= tau):.3f}; "
                      f"diem tuong ung tren tep goc >= tau {np.mean(r[:, 1] >= tau):.3f}")


def selftest() -> None:
    import torch
    from transformers import Wav2Vec2BertConfig
    from transformers.models.wav2vec2_bert.modeling_wav2vec2_bert import Wav2Vec2BertEncoderLayer
    cfg = Wav2Vec2BertConfig(hidden_size=32, intermediate_size=64, num_attention_heads=4, position_embeddings_type="relative_key")
    lay = torch.nn.ModuleList([Wav2Vec2BertEncoderLayer(cfg) for _ in range(TOP)]).eval()
    h = torch.randn(2, FR, 32)
    with torch.no_grad():
        r0 = chay_tren(lay, h)
        lora_wrap(lay); r1 = chay_tren(lay.eval(), h)
    assert len(r0) == 4 and all(torch.allclose(u, v, atol=1e-5) for u, v in zip(r0, r1)), "LoRA B=0 phai giu nguyen dau ra"
    assert sum(p.requires_grad for p in lay.parameters()) == 2 * len(LORA) * TOP
    assert cua_so(r1, np.array([0, FR - 1])).shape == (2, 4, 2 * HW + 1, 32)
    x = np.arange(100.0); assert len(doan(x, 90)) == L and doan(x, 90)[9] == 99
    print("ssl_ft selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--tag", default=""); ap.add_argument("--ep", type=int, default=2); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--bo", default="")
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    {"cap": cap, "cache": cache, "hoc": hoc, "day": day, "bao": bao, "bao_vang": bao_vang, "selftest": lambda a: selftest()}[a.cmd](a)
