# -*- coding: utf-8 -*-
"""11/12 luong X (A3, lanes/P4/moi_0612/BAO_X.md): BAN SAO ssl_ft8.py, CHI doi mat mat cua hoc: BCE + LAM * l_top (nham duoi tep that).
  l_top = TB_{i duong} log(1 + sum_j exp(TAUS (M_j - s_i + MARG))), M_j = (1/BETA) logsumexp(BETA * logit cac hang am cua tep that j trong lo)
  (am = hang real, y 0, KHONG VSS). CD = cache/n1211_x. Docstring goc:
vong_1118 viec 2: BAN SAO cua experts/P4/n1116/ssl_ft/ssl_ft.py. Them (bien moi truong, mac dinh = nhu cu):
  FT8_DOAN (s, 3) do dai doan; FT8_TAM (s, 0,5) tam ngau nhien trong giua doan +- FT8_TAM; FT8_K (12) so tang dong bang (LoRA tang K+1..18);
  FT8_ONLINE (0) 1 = khong cache hs[K]: nap wav vao RAM, chay than day du moi buoc; FT8_HOP (s, 1) buoc doan khi cham day. CD = cache/n1118_vong/ft8.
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

CD = os.path.join(C.P4, "cache", "n1211_x")
LAM, BETA, TAUS, MARG = 0.2, 5.0, 2.0, 1.0                                # A3: CO DINH, ghi BAO_X.md truoc khi hoc
SEED = int(os.environ.get("FT_SEED", "0")); SFX = f"_s{SEED}" if SEED else ""   # dieu phoi 16/11: seed xac nhan (mac dinh 0 = y nhu cu)
SLCD = SL.CD
DOAN, TAM, ONLINE = float(os.environ.get("FT8_DOAN", "3")), float(os.environ.get("FT8_TAM", "0.5")), os.environ.get("FT8_ONLINE", "0") == "1"
FR = int(round(DOAN * 50)); L = 400 + (2 * FR - 1) * 160; HW = SL.HW         # 3 s: 48240 mau -> 300 khung fbank -> 150 khung 20 ms
HOP = int(float(os.environ.get("FT8_HOP", "1")) * 16000)
K = int(os.environ.get("FT8_K", "12")); TOP = 18 - K; TAKE = tuple(t - K for t in (12, 14, 16, 18))   # dau doc hs[12], hs[14], hs[16], hs[18]
LORA = ("self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v", "self_attn.linear_out",
        "ffn1.intermediate_dense", "ffn1.output_dense", "ffn2.intermediate_dense", "ffn2.output_dense")


def l_top(z, pos, neg, g):
    """z (B,) logit; pos / neg (B,) bool numpy; g (B,) ma tep. 0 neu lo khong co duong hoac khong co am tep that."""
    import torch
    if not pos.any() or not neg.any():
        return z.sum() * 0
    M = torch.stack([torch.logsumexp(BETA * z[torch.from_numpy(neg & (g == j))], 0) / BETA for j in np.unique(g[neg])])
    s = z[torch.from_numpy(pos)]
    d = TAUS * (M[None] - s[:, None] + MARG)
    return torch.logsumexp(torch.cat([torch.zeros_like(s)[:, None], d], 1), 1).mean()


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
    # 20/11 (B2): FT8_BANG = duong dan bang hoc khac (vd cache/n1120_b2/tam_b2.pkl = tam_hn + nhom d o CUOI); mac dinh y nhu cu
    return pickle.load(open(os.environ.get("FT8_BANG") or os.path.join(SLCD, "tam_hn.pkl"), "rb"))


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


def truc_tuyen(T, lim: int, dev: str):
    """(N, P khung tam, lay(b) -> hs[K] (B, FR, D) float tren dev): wav cua moi tep vao RAM (fp16), than dong bang (tang 1..K) chay moi lo.
    s0 / p tinh DUNG nhu cache() (rng 0, tam u ~ U(DOAN/2 +- TAM))."""
    import torch
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    N = lim or len(T["id"]); u = np.random.default_rng(0).uniform(DOAN / 2 - TAM, DOAN / 2 + TAM, len(T["id"])); t0 = time.time()
    X = {i: doc_wav(T["wav"][i]).astype(np.float16) for i in dict.fromkeys(T["id"][:N].tolist())}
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
    return N, ps, lay


def hoc(a) -> None:
    import torch
    torch.set_num_threads(2); dev = "cuda"; f = a.fold
    giu = int(os.environ.get("FT8_GIU_MB", "0"))                           # 19/11: chiem VRAM NGAY khi vao (nap RAM mat 5-7 phut, nguoi khac chen vao)
    if giu:
        x = torch.empty(giu << 20, dtype=torch.uint8, device=dev); del x   # cap phat roi tra ve cache cua PyTorch: van giu tren GPU
        print(f"giu {giu} MiB VRAM (reserved {torch.cuda.memory_reserved() >> 20})", flush=True)
    t0 = time.time(); T = nap_tam()
    if ONLINE:                                                             # vong_1118: khong cache, than chay moi buoc
        N, P, lay = truc_tuyen(T, a.lim, dev)
    else:
        F = np.load(os.path.join(CD, f"f12{a.tag}.npy")); N = len(F)          # nap HET vao RAM (doc tuan tu): memmap doc ngau nhien tren NAS chi ~1 MB/s
        print(f"nap f12 {F.shape} {time.time() - t0:.0f}s", flush=True)
        P = np.load(os.path.join(CD, f"cat{a.tag}.npz"))["p"]; lay = lambda b: torch.from_numpy(np.asarray(F[b])).to(dev).float()  # noqa: E731
    Y = T["y"][:N].astype(np.float32); fold = T["fold"][:N]
    NEG = T["real"][:N] & (Y == 0) & ~T["vss"][:N]; G = np.unique(T["id"][:N], return_inverse=True)[1]   # A3: am cua l_top khong lay VSS
    tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
    layers, head = mo_hinh(dev, torch.float16); W = trainable(layers, head)                # tang goc fp16 (dong bang), LoRA + dau fp32
    opt = torch.optim.AdamW([{"params": [p for n, p in W.items() if n.startswith("L.")], "lr": a.lr},
                             {"params": [head.w], "lr": 2e-2, "weight_decay": 0},
                             {"params": [p for n, p in W.items() if n.startswith("H.") and n != "H.w"], "lr": 1e-3}], weight_decay=0.01)
    spe = len(tr) // a.bs; steps = a.steps or a.ep * spe
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, 2e-2, 1e-3], total_steps=steps, pct_start=0.1)
    sc = torch.amp.GradScaler(); ck = os.path.join(CD, f"ck{a.tag}{SFX}_f{f}.pt"); ep0 = bi0 = 0
    ckn = int(os.environ.get("FT8_CK_BUOC", "200"))                       # 20/11: checkpoint GIUA epoch moi ckn buoc (huy giua chung chi mat <= ckn buoc)
    if os.path.exists(ck):
        S = torch.load(ck, map_location=dev); [W[n].data.copy_(v) for n, v in S["W"].items()]
        opt.load_state_dict(S["opt"]); sch.load_state_dict(S["sch"]); sc.load_state_dict(S["sc"]); ep0 = S["ep"]; bi0 = S.get("bi", 0)
        print(f"tiep tu checkpoint epoch {ep0} buoc {bi0}", flush=True)

    def luu(ep_, bi_):
        torch.save({"W": {n: p.detach() for n, p in W.items()}, "opt": opt.state_dict(), "sch": sch.state_dict(), "sc": sc.state_dict(), "ep": ep_, "bi": bi_}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)                                        # ghi tam roi doi ten (luat 17/11)
    t0, st = time.time(), 0
    print(f"fold {f}: hoc {len(tr)} (duong {int(Y[tr].sum())}), cham {len(te)}, {spe} buoc/epoch, tong {steps} buoc, "
          f"tham so hoc {sum(p.numel() for p in W.values()) / 1e6:.2f} M", flush=True)
    for ep in range(ep0, a.ep):
        layers.train(); head.train(); rng = np.random.default_rng(1000 * f + ep + 100000 * SEED)   # thu tu lo co dinh theo (fold, epoch) -> tiep giua epoch dung trinh tu
        for bi, b in enumerate(np.array_split(rng.permutation(tr), spe)):
            if ep == ep0 and bi < bi0:
                continue                                                   # lo da hoc truoc khi bi huy
            if a.steps and st >= a.steps:
                break
            b = np.sort(b); x = lay(b); y = torch.from_numpy(Y[b]).to(dev)
            with torch.autocast(dev, torch.float16):
                z = head(cua_so(chay_tren(layers, x), P[b]).float()).float()
            lb = torch.nn.functional.binary_cross_entropy_with_logits(z, y); lt = l_top(z, Y[b] == 1, NEG[b], G[b]); lo = lb + LAM * lt
            opt.zero_grad(set_to_none=True); sc.scale(lo).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(W.values()), 1.0); sc.step(opt); sc.update(); sch.step(); st += 1
            if bi % 200 == 0 or (a.steps and bi < 5):
                print(f"  ep {ep} buoc {bi}/{spe} loss {lo.item():.4f} (bce {lb.item():.4f} top {lt.item():.4f}) {time.time() - t0:.0f}s ({(time.time() - t0) / st:.3f} s/buoc) "
                      f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
            if not a.steps and ckn and (bi + 1) % ckn == 0 and bi + 1 < spe:
                luu(ep, bi + 1)
        if not a.steps:
            luu(ep + 1, 0)
            print(f"  xong epoch {ep}, {time.time() - t0:.0f}s, luu {ck}", flush=True)
    layers.eval(); head.eval(); oof = np.full(len(te), np.nan, np.float32); t1 = time.time()
    with torch.no_grad(), torch.autocast(dev, torch.float16):
        for s in range(0, len(te), 64):
            b = te[s:s + 64]; x = lay(b)
            oof[s:s + 64] = head(cua_so(chay_tren(layers, x), P[b]).float()).float().cpu().numpy()
    torch.save({n: p.detach().cpu() for n, p in W.items()}, os.path.join(CD, f"m{a.tag}{SFX}_f{f}.pt"))
    np.save(os.path.join(CD, f"oof{a.tag}{SFX}_f{f}.npy"), np.c_[te, oof])
    from sklearn.metrics import roc_auc_score
    A = (T["nhom"][te] == "a"); am = ~(Y[te] == 1) & T["real"][te] & ~(T["vss"][te] & T["vi"][te]); m = A & T["vi"][te] & ((Y[te] == 1) | am)
    print(f"fold {f}: cham {len(te)} trong {time.time() - t1:.0f}s; AUC (a) vi fold nay {roc_auc_score(Y[te][m], oof[m]) if len(set(Y[te][m])) == 2 else float('nan'):.3f}; "
          f"tong {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)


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
    S = {"ft": ft}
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
    if os.path.exists(os.path.join(CD, f"day_ft{a.tag}.pkl")):
        SL.CD = CD; SL.bao_day(argparse.Namespace(bb="ft", tag=a.tag))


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
    z = torch.tensor([10.0, 0.0, 0.0, -1.0]); pos = np.array([1, 0, 0, 0], bool); neg = ~pos; g = np.array([0, 1, 1, 2])
    assert l_top(z, pos, neg, g).item() < 1e-6                                                 # duong vuot moi am + MARG -> ~0
    z = torch.tensor([0.0, 0.0]); v = l_top(z, np.array([1, 0], bool), np.array([0, 1], bool), np.array([0, 1])).item()
    assert abs(v - np.log1p(np.exp(TAUS * MARG))) < 1e-5, v                                   # 1 am bang duong -> log(1 + e^(TAUS m))
    assert l_top(z, np.array([0, 0], bool), np.array([0, 1], bool), np.array([0, 1])).item() == 0
    print("ssl_ft selftest dat (them l_top)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--tag", default=""); ap.add_argument("--ep", type=int, default=2); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--bo", default="")
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    {"cache": cache, "hoc": hoc, "day": day, "bao": bao, "bao_vang": bao_vang, "selftest": lambda a: selftest()}[a.cmd](a)
