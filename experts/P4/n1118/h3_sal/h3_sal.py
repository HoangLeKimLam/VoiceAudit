# -*- coding: utf-8 -*-
"""h3_sal (lanes/P4/moi_1116/BAO_h3_sal.md): cong thuc SAL tren LoRA ben cot ghep "bg" (ft_ben / ket_hop ft_ben_s.py hoc --cot ghep).
SAL = Mao, Huang, Qian, "Localizing Speech Deepfakes Beyond Transitions via Segment-Aware Learning", ICASSP 2026, arXiv 2601.21925;
ma github.com/SentryMao/SAL (giay phep MIT, (c) 2026 Yuchen Mao). Chep LOGIC nhan 8 lop (src/trainers/label_generators.py SPLLabelGenerator)
va cach tron loss (sal_trainer: loss = CE_SPL + 10 BCE <=> BCE + 0,1 CE_SPL); CSM viet lai theo BAI (ban ma cong bo _mixup_batch tron
mau voi CHINH NO = phep dong nhat, xem BAO). Khong dung trong so SAL.
Giu NGUYEN cong thuc bg: 3 khoi hang (bang ghep ssl_ghep + am ngau nhien bang xoa + hang moi tep dai x2), tang cuong sau sua p 0,5 (am
tang cuong sinh lai bang chinh ft_ben._tang_tep, cung seed theo hang), LoRA r16 tang 13-18, dau ssl_lon.dau, 2 epoch, bs 32, lr 3e-4.
Khac bg: (0) hs[12] tinh TRUC TUYEN tu am (cache f12 da bi xoa 18/11, CONTEXT #332; tran cache 15 GB);
  (1) SPL: dau phu 8 lop theo khung 100 ms (LN + Linear tren hs[18], trung binh 5 khung 20 ms), lop = (sua|goc) x (dau|giua|cuoi|1 o)
      tren chuoi nhan "doan ghep" (edits 03 khong cat_bo: [start, end]); hang khong ro meta -> bo qua (-1);
  (2) CSM (bai: x = M x_A + (1 - M) x_B, p 0,2, 2 vong): moi lo chon int(0,2 B) hang, 2 vong = 2 diem cat a < b ~ U[0,2; 0,8] doan,
      x[a:b] := doan tieng THAT tu tep nguyen_ban (natvi / naten goc, bo VSS) cung ngon ngu, fold != fold hoc (fold theo nguoi), khac tep va
      khac host; 50 % cung nguoi (khac cau), 50 % khac nguoi; RMS khop +-2 dB; crossfade nua-cosine 0/5/20/30/50 ms theo phan bo natvi/naten.
      Nhan chinh tai khung p: 1 neu cach a hoac b <= 5 khung (0,1 s); 0 neu p trong [a, b); con lai giu nhan cu. Hang CSM dung am SACH.
Dau ra cuoi = diem dau chinh tai khung (y nhu bg) -> oof_ft_<tag>.npy (hang bang ssl_ghep) -> gop muon cot 0 nhu FBGME3.
  am [--lim N]          (CPU) am sach + tang cuong 3 khoi + ngan hang nguyen_ban + bang hang (nhan SPL, nguoi, host) -> CD
  selftest              (CPU) nhan SPL + CSM
  hoc --fold f          (GPU) [--steps n --lim N: smoke]; FT_SEED -> tag h3 / h3_s1 / h3_s2 -> m_<tag>_f.pt, oof_<tag>_f.npz
  oof --tag T           OOF 5 fold -> oof_ft_<T>.npy
  cot0 --tags T.. --s S.. --ra R   vi (TV.gop + w2b) -> salv<R>; en (KBE nhu ge.nat) -> sale<R>; MEPD -> salm<R>
  bang --arms .. --moi A --ref B --md M --cong sang|xn   bang thuoc cuoi + cong dat truoc (xn: ban LoRA seed 1, them 10g vi > 0 o >= 2/3 nen) -> M, CD/QUA|TRUOT (sang) / json (xn)
  day --bo B..          (GPU) cham day seed 0 tren tep vi + en bo thuc te -> CD/day_h3_<B>.pkl
  tt --md M --bo B..    (CPU) bao_kv: FBGE_FTBE vs SALE_FTBE + cong thuc te -> M, CD/CONG_tt.json
  xn --md M             cong NHAN (CONG_sang natvi seed 0 + CONG_tt thuc te seed 0) -> CD/XN_QUA | XN_TRUOT"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
for d in ("n1116/ssl_lon", "n1116/ssl_ft", "n1116/ket_hop", "n1116/ghep_en", "h6i8_v1"):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", d))
from experts.P4 import common as C  # noqa: E402
import ssl_lon as SL  # noqa: E402
import ssl_ft as F  # noqa: E402  (L, FR, HW, K, cua_so, chay_tren, mo_hinh, trainable, SEED)
import ft_ben_s as FB  # noqa: E402  (bang, tap, _tang_tep, DAO)

CD = os.path.join(C.P4, "cache", "n1118_h3")
SR, L, FR, NS, PD = 16000, F.L, F.FR, F.FR // 5, 5          # SPL: 30 o x 100 ms (5 khung 20 ms)
BLK = ("ghep", "xoa_am", "moi")
FADE, PFADE = (0, 5, 20, 30, 50), (0.39, 0.21, 0.27, 0.07, 0.06)  # fade_ms cua edits 03 natvi + naten (2702 / 1471 / 1847 / 462 / 439)
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
TAG = "h3" + (f"_s{F.SEED}" if F.SEED else "")
oof = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))  # noqa: E731


# ------------------------------------------------------------------ nhan
def doan_ghep(meta) -> list:
    return [(x["start"], x["end"]) for x in (meta or {}).get("edits", [])
            if x.get("kind") == "segment" and str(x.get("level2", "")).startswith("03") and x.get("sub") != "cat_bo" and x.get("start") is not None]


def mat_F(meta, s0) -> np.ndarray:
    """(FR,) int8: 1 = khung (tam) nam trong doan ghep, 0 = goc, -1 = khong ro meta."""
    if meta is None:
        return np.full(FR, -1, np.int8)
    t = s0 / SR + (np.arange(FR) + 0.5) * C.DT; f = np.zeros(FR, np.int8)
    for a, b in doan_ghep(meta):
        f[(t >= a) & (t < b)] = 1
    return f


def spl(f) -> np.ndarray:
    """(FR,) mat -> (NS,) lop SAL: sua(=F) dau 0 / giua 1 / cuoi 2 / 1 o 3; goc(=T) 4 / 5 / 6 / 7; -1 neu khong ro.
    = SPLLabelGenerator.seg2bd_label_new (SAL, MIT) tren chuoi o 100 ms (lay khung giua moi o)."""
    if (f < 0).any():
        return np.full(NS, -1, np.int64)
    g = np.asarray(f)[PD // 2::PD][:NS]; out = np.empty(NS, np.int64); i = 0
    while i < NS:
        j = i
        while j + 1 < NS and g[j + 1] == g[i]:
            j += 1
        b = 0 if g[i] == 1 else 4
        if i == j:
            out[i] = b + 3
        else:
            out[i], out[i + 1:j], out[j] = b, b + 1, b + 2
        i = j + 1
    return out


def csm(x, d, a, b, nf):
    """x[a:b] := d (do dai b - a + 2h, h = nf // 2, bat dau tai a - h), crossfade nua-cosine nf mau quanh a va b. Do dai giu nguyen."""
    h = nf // 2; y = x.copy(); w = np.ones(b - a + 2 * h, np.float32)
    if h:
        r = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 2 * h, dtype=np.float32))); w[:2 * h] = r; w[-2 * h:] = r[::-1]
    y[a - h:b + h] = (1 - w) * x[a - h:b + h] + w * d
    return y


def nhan_csm(p, y0, f0, a, b):
    """nhan chinh tai khung p + mat F sau CSM."""
    pa, pb = a / 320, b / 320; c = p + 0.5
    y = 1.0 if min(abs(c - pa), abs(c - pb)) <= 5 else (0.0 if pa <= c < pb else y0)
    f = f0.copy(); t = np.arange(FR) + 0.5
    if (f >= 0).all():
        f[(t >= pa) & (t < pb)] = 1
    return y, f


# ------------------------------------------------------------------ am (CPU)
def am(a) -> None:
    from multiprocessing import Pool
    import soundfile as sf
    from v6.boundary import detect as D
    sfx = "_smoke" if a.lim else ""; os.makedirs(CD, exist_ok=True)
    it = D.load_items(keep=("edits", "lang", "source", "person", "speaker", "host_file"))
    X = FB.bang("xoa"); r = np.where((X["nhom"] == "b") & (X["y"] == 0))[0]
    G = FB.bang("ghep"); M = FB.bang("moi")
    mm = {}
    for bo in FB.DAO:
        mm.update({i: v["meta"] for i, v in FB.tap(bo, moi_tep=True).items()})
    B = {"ghep": (G, np.arange(len(G["id"])), G["y"], 13), "xoa_am": (X, r, np.zeros(len(r), int), 11), "moi": (M, np.arange(len(M["id"])), M["y_ghep"], 12)}
    H = {}
    for nm, (T, rows, y, seed) in B.items():
        rows = rows[: a.lim or None]; y = np.asarray(y)[: len(rows)]; ids = T["id"][rows]
        meta = [(mm.get(i) if nm == "moi" else None) or (it[i]["meta"] if i in it else None) for i in ids]
        pf = [D.person_fold(m) if m else -1 for m in meta]; fold = T["fold"][rows]
        sai = sum(p != f for p, f in zip(pf, fold) if p >= 0)
        print(f"{nm}: {len(rows)} hang, khong ro meta {sum(m is None for m in meta)}, fold != person_fold {sai}", flush=True)
        assert sai == 0, "fold khong theo nguoi"
        H[nm] = {"id": ids, "p": T["p"][rows], "y": y.astype(np.float32), "fold": fold, "vi": np.asarray(T["vi"])[rows],
                 "f0": np.stack([mat_F(m, s) for m, s in zip(meta, T["s0"][rows])]),
                 "nguoi": np.array([str((m or {}).get("person") or (m or {}).get("speaker") or i) for m, i in zip(meta, ids)]),
                 "host": np.array([str((m or {}).get("host_file") or i) for m, i in zip(meta, ids)])}
        pos = {int(k): j for j, k in enumerate(rows)}; by = {}
        for k in rows:
            by.setdefault(T["wav"][k], []).append(k)
        jobs = [(w, ks, T["s0"][ks], seed) for w, ks in by.items()]
        out = {t: np.lib.format.open_memmap(os.path.join(CD, f"{t}_{nm}{sfx}.npy.tmp"), "w+", np.int16, (len(rows), L)) for t in ("au", "cl")}
        t0 = time.time(); n = 0
        with Pool(a.jobs) as pool:
            for res in pool.imap_unordered(FB._tang_tep, jobs, chunksize=4):
                for k, yy, xx, _ in res:
                    out["au"][pos[k]] = yy; out["cl"][pos[k]] = xx
                n += len(res)
                if n % 5000 < len(res):
                    print(f"  {nm} {n}/{len(rows)} hang, {time.time() - t0:.0f}s", flush=True)
        for t, z in out.items():
            z.flush(); del z
            os.replace(os.path.join(CD, f"{t}_{nm}{sfx}.npy.tmp"), os.path.join(CD, f"{t}_{nm}{sfx}.npy"))
        print(f"{nm}: am xong {time.time() - t0:.0f}s", flush=True)
    # ngan hang CSM: tep nguyen_ban natvi / naten goc, that, bo VSS
    nb = sorted(i for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v["kind"] == "nguyen_ban" and v["real"]
                and v["meta"].get("source") != "vss" and v["meta"].get("lang") in ("vi", "en"))[:: (25 if a.lim else 1)]
    nat = C.items_nat(); xs = []
    for i in nb:
        x, sr = sf.read(nat[i]["wav"], dtype="int16", always_2d=True); assert sr == SR; xs.append(x[:, 0])
    m = [it[i]["meta"] for i in nb]
    H["bank"] = {"id": np.array(nb), "off": np.cumsum([0] + [len(x) for x in xs]), "vi": np.array([x["lang"] == "vi" for x in m]),
                 "fold": np.array([D.person_fold(x) for x in m]), "nguoi": np.array([str(x.get("person") or x.get("speaker")) for x in m]),
                 "host": np.array([str(x.get("host_file") or i) for x, i in zip(m, nb)])}
    np.save(os.path.join(CD, f"bank{sfx}.npy"), np.concatenate(xs))
    pickle.dump(H, open(os.path.join(CD, f"hang{sfx}.pkl.tmp"), "wb")); os.replace(os.path.join(CD, f"hang{sfx}.pkl.tmp"), os.path.join(CD, f"hang{sfx}.pkl"))
    b = H["bank"]; print(f"bank: {len(nb)} tep (vi {b['vi'].sum()}), {b['off'][-1] / SR / 3600:.2f} h, {len(set(b['nguoi']))} nguoi", flush=True)


# ------------------------------------------------------------------ CSM theo lo
class Tron:
    def __init__(s, H, bank, f, rng):
        b = H["bank"]; s.b, s.au, s.rng = b, bank, rng
        dai = np.diff(b["off"]) > 0.6 * L + 2000                         # du dai cho doan cho dai nhat (0,6 doan + fade)
        s.ok = {v: np.where((b["fold"] != f) & (b["vi"] == v) & dai)[0] for v in (True, False)}
        assert all(len(x) for x in s.ok.values()) and not (b["fold"][np.concatenate(list(s.ok.values()))] == f).any()
        s.dem = np.zeros(2, int)                                          # cung nguoi / khac nguoi

    def mot(s, x, p, y0, f0, vi, nguoi, host):
        rng, b = s.rng, s.b; c = s.ok[bool(vi)]; c = c[b["host"][c] != host]
        cung = c[b["nguoi"][c] == nguoi]
        if rng.random() < 0.5 and len(cung):
            c = cung; s.dem[0] += 1
        else:
            c = c[b["nguoi"][c] != nguoi]; s.dem[1] += 1
        a_, b_ = np.sort((rng.uniform(0.2, 0.8, 2) * L).astype(int))
        if b_ - a_ < 5 * 320:
            b_ = a_ + 5 * 320
        nf = int(rng.choice(FADE, p=PFADE) * SR / 1000); h = nf // 2; n = b_ - a_ + 2 * h
        k = int(rng.choice(c)); lo, hi = b["off"][k], b["off"][k + 1]
        o = lo + int(rng.integers(0, hi - lo - n)); d = s.au[o:o + n].astype(np.float32) / 32767
        d = d * (FB.rms(x) / FB.rms(d)) * float(10 ** (rng.uniform(-2, 2) / 20))
        y, f = nhan_csm(p, y0, f0, a_, b_)
        return np.clip(csm(x, d, a_, b_, nf), -1, 1), y, f


# ------------------------------------------------------------------ hoc (GPU)
def hoc(a) -> None:
    import torch
    torch.set_num_threads(2); dev = "cuda"; f = a.fold; sfx = "_smoke" if a.lim else ""; tag = TAG + sfx
    t0 = time.time(); H = pickle.load(open(os.path.join(CD, f"hang{sfx}.pkl"), "rb")); bank = np.load(os.path.join(CD, f"bank{sfx}.npy"))
    A = {(t, nm): np.load(os.path.join(CD, f"{t}_{nm}{sfx}.npy")) for nm in BLK for t in ("cl", "au")}   # nap HET vao RAM (NAS doc ngau nhien cham)
    kb = np.concatenate([np.full(len(H[nm]["p"]), j) for j, nm in enumerate(BLK)]); kr = np.concatenate([np.arange(len(H[nm]["p"])) for nm in BLK])
    cat = lambda k: np.concatenate([H[nm][k] for nm in BLK])  # noqa: E731
    P, Y, fold, VI, F0, NG, HO = cat("p"), cat("y"), cat("fold"), cat("vi"), cat("f0"), cat("nguoi"), cat("host")
    print(f"nap {[(nm, len(H[nm]['p'])) for nm in BLK]} + bank {len(bank) / SR / 3600:.2f} h, {time.time() - t0:.0f}s; SPL ro {(F0 >= 0).all(1).mean():.3f} hang", flush=True)
    fx, body = SL.nap_bb("w2vbert", dev); body.encoder.layers = body.encoder.layers[:F.K]; body.eval()

    def than(xs):
        inp = fx(list(xs), sampling_rate=SR, return_tensors="pt"); assert inp["input_features"].shape[1] == FR
        inp = {k: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for k, v in inp.items()}
        with torch.no_grad():
            return body(**inp, output_hidden_states=True).hidden_states[F.K].float()

    def am_(idx, aug):
        out = np.empty((len(idx), L), np.float32)
        for j, (k, t) in enumerate(zip(idx, aug)):
            out[j] = A[("au" if t else "cl", BLK[kb[k]])][kr[k]] / 32767
        return out

    tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
    tr = np.concatenate([tr] + [tr[kb[tr] == 2]] * (a.lap_moi - 1))                  # = bg: lap hang moi x2
    layers, head = F.mo_hinh(dev, torch.float16); W = F.trainable(layers, head)
    sp = torch.nn.Sequential(torch.nn.LayerNorm(1024), torch.nn.Linear(1024, 8)).to(dev)
    opt = torch.optim.AdamW([{"params": [p for n, p in W.items() if n.startswith("L.")], "lr": a.lr},
                             {"params": [head.w], "lr": 2e-2, "weight_decay": 0},
                             {"params": [p for n, p in W.items() if n.startswith("H.") and n != "H.w"] + list(sp.parameters()), "lr": 1e-3}], weight_decay=0.01)
    spe = len(tr) // a.bs; steps = a.steps or a.ep * spe
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, 2e-2, 1e-3], total_steps=steps, pct_start=0.1)
    sc = torch.amp.GradScaler(); ck = os.path.join(CD, f"ck_{tag}_f{f}.pt"); ep0 = 0
    if os.path.exists(ck) and not a.steps:
        S = torch.load(ck, map_location=dev); [W[n].data.copy_(v) for n, v in S["W"].items()]; sp.load_state_dict(S["sp"])
        opt.load_state_dict(S["opt"]); sch.load_state_dict(S["sch"]); sc.load_state_dict(S["sc"]); ep0 = S["ep"]
        print(f"tiep tu checkpoint epoch {ep0}", flush=True)
    t0, st = time.time(), 0; ce = torch.nn.CrossEntropyLoss(ignore_index=-1)
    print(f"fold {f} tag {tag}: hoc {len(tr)} (duong {int(Y[tr].sum())}), cham {len(te)}, {spe} buoc/epoch, tong {steps} buoc; CSM {a.csm} x lo, lambda SPL {a.lam}", flush=True)
    for ep in range(ep0, a.ep):
        layers.train(); head.train(); sp.train(); rng = np.random.default_rng(1000 * f + ep + 100000 * F.SEED)   # = bg (thu tu lo + co tang cuong)
        tron = Tron(H, bank, f, np.random.default_rng([7, f, ep, F.SEED]))
        for bi, b in enumerate(np.array_split(rng.permutation(tr), spe)):
            if a.steps and st >= a.steps:
                break
            b = np.sort(b); aug = rng.random(len(b)) < a.paug
            ci = tron.rng.choice(len(b), int(len(b) * a.csm), replace=False); aug[ci] = False
            x = am_(b, aug); y = Y[b].copy(); fm = F0[b].copy()
            for j in ci:
                k = b[j]; x[j], y[j], fm[j] = tron.mot(x[j], P[k], Y[k], F0[k], VI[k], NG[k], HO[k])
            tg = torch.from_numpy(np.stack([spl(m) for m in fm])).to(dev)
            with torch.autocast(dev, torch.float16):
                hs = F.chay_tren(layers, than(x))
                lo1 = torch.nn.functional.binary_cross_entropy_with_logits(head(F.cua_so(hs, P[b]).float()), torch.from_numpy(y).to(dev))
                q = sp(hs[-1].float()[:, :NS * PD].reshape(len(b), NS, PD, -1).mean(2))
                lo2 = ce(q.reshape(-1, 8).float(), tg.reshape(-1)) if (tg >= 0).any() else q.sum() * 0
                lo = lo1 + a.lam * lo2
            opt.zero_grad(set_to_none=True); sc.scale(lo).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(W.values()) + list(sp.parameters()), 1.0); sc.step(opt); sc.update(); sch.step(); st += 1
            if bi % 300 == 0 or (a.steps and bi < 5):
                print(f"  ep {ep} buoc {bi}/{spe} loss {lo1.item():.4f} + spl {lo2.item():.4f} {time.time() - t0:.0f}s ({(time.time() - t0) / st:.3f} s/buoc) "
                      f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f}); "
                      f"CSM cung/khac nguoi {tron.dem.tolist()}", flush=True)
        if not a.steps:
            torch.save({"W": {n: p.detach() for n, p in W.items()}, "sp": sp.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                        "sc": sc.state_dict(), "ep": ep + 1}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
            print(f"  xong epoch {ep}, {time.time() - t0:.0f}s", flush=True)
    layers.eval(); head.eval(); te0 = te[kb[te] == 0]; v = np.full(len(te0), np.nan, np.float32); t1 = time.time()   # OOF: khoi 0 (bang ghep), am sach
    with torch.no_grad(), torch.autocast(dev, torch.float16):
        for s in range(0, len(te0), 64):
            bb = te0[s:s + 64]; v[s:s + 64] = head(F.cua_so(F.chay_tren(layers, than(am_(bb, np.zeros(len(bb), bool)))), P[bb]).float()).float().cpu().numpy()
    pm = os.path.join(CD, f"m_{tag}_f{f}.pt"); torch.save({n: p.detach().cpu() for n, p in W.items()}, pm + ".tmp"); os.replace(pm + ".tmp", pm)
    ra = os.path.join(CD, f"oof_{tag}_f{f}.npz"); np.savez(ra + ".tmp.npz", kr=kr[te0], sach=v); os.replace(ra + ".tmp.npz", ra)
    from sklearn.metrics import roc_auc_score
    yy = Y[te0]
    print(f"fold {f}: xong {time.time() - t0:.0f}s (cham {time.time() - t1:.0f}s), AUC khoi 0 sach {roc_auc_score(yy, v) if len(set(yy)) == 2 else float('nan'):.3f}; "
          f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
    if os.path.exists(ck):
        os.remove(ck)                                                     # checkpoint tam cua chinh minh


# ------------------------------------------------------------------ OOF -> cot 0
def oof_ft(a) -> None:
    N = len(pickle.load(open(os.path.join(C.P4, "cache", "n1116_ssl_ghep", "tam.pkl"), "rb"))["id"]); o = np.full(N, np.nan, np.float32)
    for f in range(5):
        z = np.load(os.path.join(CD, f"oof_{a.tag}_f{f}.npz")); o[z["kr"]] = z["sach"]
    assert not np.isnan(o).any(), "thieu hang OOF"
    np.save(os.path.join(CD, f"oof_ft_{a.tag}.npy"), o); print(f"oof_ft_{a.tag}: {N} hang")


def cot0(a) -> None:
    """= kh.fbg (vi) + ge.nat (en) + kh.mep, thanh vien w2b = oof_ft_<tag>; bi danh nen rieng <s>h_sal; trong so 0,5 z, cong g 0,1 (KHONG do lai)."""
    os.environ["M01_CD"] = os.path.join(C.P4, "cache", "n1115_tr_zip", "zc", "h32_bag3")
    from experts.P4.n1111.q06_i8_day import day as DY
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    import ge as G
    import kh as K
    import score as S
    t6 = G.tab(); n = len(t6["id"]); items = C.items_nat(); key = {(i, int(t)): k for k, (i, t) in enumerate(zip(t6["id"], t6["t"]))}
    nm0, gop0 = TV.nap_mem, TV.gop
    for tag, s in zip(a.tags, a.s):
        w = np.load(os.path.join(CD, f"oof_ft_{tag}.npy"))[:n]
        TV.nap_mem = lambda ten, w=w: w if ten == "w2b" else nm0(ten)
        TV.gop = lambda nen, mem, g, ra: gop0(nen, list(mem) + ["w2b"], g, ra)
        al = os.path.join(C.OOF_DIR, f"{s}h_sal.pkl")
        if not os.path.lexists(al):
            os.symlink(f"{s}h.pkl", al)
        DY.day(f"{s}h_sal", f"salv{a.ra}_{s}", 0.1)
        TV.nap_mem, TV.gop = nm0, gop0
        Hn, pv = G.hs_en(w, f"{s}h"); add = np.full(n, np.nan); ok = (pv > 2e-4) & ~np.isnan(w)
        for f in range(5):
            m = (t6["fold"] == f) & ok; add[m] = G.LAM * S.zs(w[m], Hn[f])
        v = oof(f"salv{a.ra}_{s}"); out = {}; dem = dict(thay=0, cong_bo=0, thieu=0, tep=0)
        for i, sc in v.items():
            it = items.get(i); sc = np.asarray(sc, np.float32).copy()
            if it is not None and it["meta"].get("lang") == "en" and it["set"] in C.NAT and it["cfg"] == "goc":
                c0 = sc[:, 0].copy(); D = S.P.dinh(c0); A = np.full(len(D), np.nan); dem["tep"] += 1
                for j, t in enumerate(D):
                    k = next((key[(i, int(t) + d)] for d in (0, 1, -1, 2, -2) if (i, int(t) + d) in key), None)
                    if k is None or np.isnan(add[k]):
                        dem["thieu"] += 1; continue
                    dem["cong_bo" if c0[t] < S.G_CONG else "thay"] += 1; A[j] = add[k]
                sc[:, 0] = S.gop(c0, D, A, S.G_CONG)
            out[i] = sc
        print(f"en {s} ({tag}): hang so fold 0 {np.round(Hn[0], 3).tolist()}, {dem} -> {C.save_oof(f'sale{a.ra}_{s}', out)}", flush=True)
    K.mep(argparse.Namespace(s=list(a.s), vao=f"sale{a.ra}", ra=f"salm{a.ra}", kiem=False))
    for s in a.s:                                                         # chi tep natvi / naten goc duoc doi so voi fbgme3
        x, y = oof(f"salm{a.ra}_{s}"), oof(f"fbgme3_{s}"); d = 0.0; nd = 0
        for i in y:
            it = items.get(i); dd = float(np.abs(np.asarray(x[i], np.float32) - np.asarray(y[i], np.float32)).max())
            if it is not None and it["set"] in C.NAT and it["cfg"] == "goc":
                nd += dd > 0
            else:
                d = max(d, dd)
        print(f"kiem {s}: ngoai natvi/naten goc max|Δ| vs fbgme3 {d:.1e}; {nd} tep nat goc doi", flush=True)
        assert d == 0.0 and set(x) == set(y)


# ------------------------------------------------------------------ bang + cong
MET = ("7a", "7b", "10g", "10x", "11g", "vg", "v03")


def bang(a) -> None:
    TC = os.path.join(C.P4, "cache", "n1113_thuoc_cuoi"); arms = [x.split("=", 1) for x in a.arms]
    R = {(nm, s): json.load(open(os.path.join(TC, f"cuoi_{p.format(s=s)}.json"))) for nm, p in arms for s in SEEDS}
    L_ = [f"# {a.tieu_de}", "", "Thước cuối (`tc.py --thuoc cuoi`, A2X @ 0,5 %/kênh; vi = (b) không VSS, en = naten). Ô = TB 3 nền (vg, v03 = tổng 3 nền) · dưới là vft4v / vft4vs1 / vft4vs2.", ""]
    for lg in ("vi", "en"):
        L_ += [f"**{lg}**", "", "| bản | " + " | ".join(MET) + " |", "|---|" + "---|" * len(MET)]
        for nm, _ in arms:
            c = []
            for k in MET:
                xs = [R[(nm, s)][lg][k] for s in SEEDS]; dm = k in ("vg", "v03")
                c.append((f"{np.sum(xs):.0f}" if dm else f"{np.mean(xs):.4f}") + "<br>" + " / ".join(f"{x:.0f}" if dm else f"{x:.3f}" for x in xs))
            L_.append(f"| {nm} | " + " | ".join(c) + " |")
        L_.append("")
    g = lambda nm, k, lg: np.array([R[(nm, s)][lg][k] for s in SEEDS], float)  # noqa: E731
    dlt = lambda k, lg: g(a.moi, k, lg) - g(a.ref, k, lg)  # noqa: E731
    d = lambda k, lg: float(dlt(k, lg).mean())  # noqa: E731
    t = lambda k, lg: float(dlt(k, lg).sum())  # noqa: E731
    sd = lambda k, lg: " / ".join(f"{x:+.3f}" for x in dlt(k, lg))  # noqa: E731
    ok = [("**10g vi TB ≥ +0,02**", d("10g", "vi") >= 0.02, f"{d('10g', 'vi'):+.4f} (theo nền {sd('10g', 'vi')})"),
          ("7a vi TB ≥ −0,005", d("7a", "vi") >= -0.005, f"{d('7a', 'vi'):+.4f}"),
          ("11g vi TB ≥ −0,005", d("11g", "vi") >= -0.005, f"{d('11g', 'vi'):+.4f}"),
          ("7a en TB ≥ −0,005", d("7a", "en") >= -0.005, f"{d('7a', 'en'):+.4f}"),
          ("10g en TB ≥ −0,005", d("10g", "en") >= -0.005, f"{d('10g', 'en'):+.4f}")] + \
         [(f"{k} {lg} (tổng 3 nền) ≤ +1", t(k, lg) <= 1, f"{t(k, lg):+.0f}") for lg in ("vi", "en") for k in ("vg", "v03")]
    if a.cong == "xn":
        dd = dlt("10g", "vi")                                             # luat 18/11 21:45 (CONTEXT #351): ban seed 1 tren 3 nen
        ok += [("10g vi dương ở ≥ 2/3 nền", bool((dd > 0).sum() >= 2), " / ".join(f"{x:+.4f}" for x in dd))]
    qua = all(o for _, o, _ in ok)
    L_ += [f"**Cổng {'sàng lọc' if a.cong == 'sang' else 'xác nhận (natvi)'} (đặt trước, BAO_h3_sal §2): {a.moi} − {a.ref}**", ""] + \
          [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{'QUA' if qua else 'TRƯỢT'}**", ""]
    s = "\n".join(L_); print(s); open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")
    json.dump({"qua": qua, "truot": [k for k, o, _ in ok if not o]}, open(os.path.join(CD, f"CONG_{a.cong}.json"), "w"), ensure_ascii=False)
    if a.cong == "sang":
        open(os.path.join(CD, "QUA" if qua else "TRUOT"), "w").write(f"{', '.join(k for k, o, _ in ok if not o)}\n")


# ------------------------------------------------------------------ bo thuc te
def day(a) -> None:
    sys.path.insert(0, os.path.join(C.P4, "n1116", "thuc_te")); import tt
    tmp = os.path.join(CD, "tmp"); os.makedirs(tmp, exist_ok=True)
    for f in range(5):
        lk = os.path.join(tmp, f"m_h3_f{f}.pt")
        if not os.path.lexists(lk):
            os.symlink(os.path.join(CD, f"m_h3_f{f}.pt"), lk)
    F.CD = tmp
    for b in a.bo:
        ra = os.path.join(CD, f"day_h3_{b}.pkl")
        if os.path.exists(ra):
            print("da co", ra, flush=True); continue
        T = {i: {"wav": v[0], "fold": v[2]} for i, v in tt.tep_bo(b).items() if str(v[1].get("lang", ""))[:2] in ("vi", "en")}
        F.tap_day = lambda _a, T=T: T
        F.day(argparse.Namespace(lim=a.lim, tag="_h3", bo=b))
        if not a.lim:
            os.replace(os.path.join(tmp, f"day_ft_h3_{b}.pkl"), ra)


O_ = ("vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan")


def tt_bang(a) -> None:
    """bao_kv (tau vi bo VSS): FBGE_FTBE (bg vi + en, = ge.tt) vs SALE_FTBE (H3 seed 0 vi + en), seed vft4v, khong MEPD (harness khong co)."""
    sys.path.insert(0, os.path.join(C.P4, "n1116", "nen_cuc_bo")); import bao_kv as B
    import ge as G
    import kh as K
    import score as S
    import tt
    nat0, diem0 = B.nat, B.bo_diem; t6 = G.tab(); n = len(t6["id"])
    cfg = {"FBGE_FTBE": (np.load(G.BG["vft4v"])[:n], "fbge3_vft4v", lambda bo: (os.path.join(K.CDK, f"day_ft_bg_{bo}.pkl"), os.path.join(G.CD, f"day_bg_en_{bo}.pkl"))),
           "SALE_FTBE": (np.load(os.path.join(CD, "oof_ft_h3.npy"))[:n], "sale0_vft4v", lambda bo: (os.path.join(CD, f"day_h3_{bo}.pkl"),) * 2)}
    HS = {k: (K.hang_so(w), G.hs_en(w, "vft4vh")[0]) for k, (w, _, _) in cfg.items()}

    def nat_(ban):
        if ban not in cfg:
            return nat0(ban)
        g, x = oof(cfg[ban][1]), oof("h6ftbe_vft4v"); out = {}
        for i in g:
            p, q = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(p), len(q)); out[i] = np.c_[p[:m], q[:m]]
        return out

    def bo_diem(ban, bo):
        if ban not in cfg:
            return diem0(ban, bo)
        P, R, tb = diem0("FTBE", bo), tt.gop_bo(bo), tt.tep_bo(bo); Hvi, Hen = HS[ban]
        Wd = [pickle.load(open(p, "rb")) if os.path.exists(p) else {} for p in cfg[ban][2](bo)]; thieu = [0, 0]
        for i in P:
            lang = str(tb[i][1].get("lang", ""))[:2]; r = np.asarray(R[i]["P"], np.float32)
            if lang not in ("vi", "en"):
                continue
            W = Wd[lang == "en"]
            if i not in W:
                thieu[lang == "en"] += 1; continue
            wd = np.asarray(W[i], np.float32); at = lambda D, wd=wd: np.array([wd[min(int(t), len(wd) - 1)] for t in D], np.float64)  # noqa: E731
            if lang == "vi":
                c = K.cot0_moi(r[:, 2], r[:, 0], at, Hvi[tb[i][2]])
            else:
                c0 = r[:, 0].copy(); D = S.P.dinh(c0); c = S.gop(c0, D, G.LAM * S.zs(at(D), Hen[tb[i][2]]), S.G_CONG)
            m = min(len(c), len(P[i])); P[i][:m, 0] = c[:m]
        if any(thieu):
            print(f"  CANH BAO {ban} {bo}: thieu diem day vi {thieu[0]}, en {thieu[1]} tep -> giu cot 0 TR3", flush=True)
        return P
    B.nat, B.bo_diem = nat_, bo_diem
    md = os.path.join(KHO, a.md); sys.argv = ["bao_kv.py", "--ban", "FBGE_FTBE", "SALE_FTBE", "--md", md, "--bo", *a.bo]
    B.main()
    rows = {}
    for ln in open(md, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11 and c[1] in cfg:
            rows[(c[0], c[1])] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
    tut, vu = [], []
    for (bo, ban), v in rows.items():
        if ban != "SALE_FTBE" or (bo, "FBGE_FTBE") not in rows:
            continue
        r0 = rows[(bo, "FBGE_FTBE")]
        for j, nm in enumerate(O_):
            if v[j] is None or r0[j] is None or not v[j][1] or not r0[j][1]:
                continue
            dp = v[j][0] / v[j][1] - r0[j][0] / r0[j][1]; dk = v[j][0] - r0[j][0]
            if ("vu oan" in nm and dp > 0.02 and dk > 1) or ("vu oan" not in nm and dp < -0.02 and dk < -1):
                tut.append(f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}")
        if bo.startswith(("p4_that_ngoai_", "p4_tepdai_dev_")):
            k0 = sum(r0[j][0] for j in (3, 7) if r0[j]); k1 = sum(v[j][0] for j in (3, 7) if v[j])
            if k1 - k0 > 1:
                vu.append(f"{bo}: vu oan {k0} → {k1} tệp")
    qua = not tut and not vu
    L_ = ["", "**Cổng thực tế (đặt trước, BAO_h3_sal §2): SALE_FTBE − FBGE_FTBE** (seed vft4v, chế độ sản phẩm, τ vi bỏ VSS, không MEPD)", "",
          f"- ô tụt > 2 điểm % và > 1 tệp (ô vu oan: tăng): {len(tut)} {'✅' if not tut else '❌'}"] + [f"  - {x}" for x in tut] + \
         [f"- vu oan tệp thật ngoài / tệp dài tăng > 1 tệp / bộ: {len(vu)} {'✅' if not vu else '❌'}"] + [f"  - {x}" for x in vu] + ["", f"⇒ **thực tế: {'QUA' if qua else 'TRƯỢT'}**", ""]
    open(md, "a", encoding="utf-8").write("\n".join(L_) + "\n"); print("\n".join(L_))
    json.dump({"qua": qua, "tut": tut, "vu": vu}, open(os.path.join(CD, "CONG_tt.json"), "w"), ensure_ascii=False)


def xn(a) -> None:
    n, t = (json.load(open(os.path.join(CD, f), encoding="utf-8")) for f in ("CONG_sang.json", "CONG_tt.json"))   # luat 18/11 21:55: 1 seed (0); sang + tt = cong nhan
    qua = n["qua"] and t["qua"]
    ly = n["truot"] + [f"thực tế: {x}" for x in t["tut"] + t["vu"]]
    s = (f"\n## Cổng nhận (natvi LoRA seed 0 × 3 nền + bộ thực tế seed 0): **{'QUA' if qua else 'TRƯỢT'}**\n\n" + "".join(f"- trượt: {x}\n" for x in ly) +
         "\nBảng thực tế: `experts/P4/dem/N1118_H3_THUC_TE.md`.\n")
    open(os.path.join(KHO, a.md), "a", encoding="utf-8").write(s); print(s)
    open(os.path.join(CD, "XN_QUA" if qua else "XN_TRUOT"), "w").write("; ".join(ly) + "\n")


# ------------------------------------------------------------------ selftest (CPU)
def selftest() -> None:
    f = np.zeros(FR, np.int8); f[40:70] = 1
    s = spl(f); assert s[8] == 0 and s[13] == 2 and (s[9:13] == 1).all() and s[0] == 4 and s[7] == 6 and s[14] == 4 and s[-1] == 6, s
    f2 = np.zeros(FR, np.int8); f2[52:57] = 1; assert spl(f2)[10] == 3                         # doan 1 o 100 ms
    assert (spl(np.full(FR, -1, np.int8)) == -1).all()
    x = np.zeros(L, np.float32); d = np.ones(100 * 320 + 160, np.float32)
    y = csm(x, d, 50 * 320, 150 * 320, 160)
    assert y[50 * 320 - 81] == 0 and y[50 * 320 + 80] == 1 and y[100 * 320] == 1 and abs(y[50 * 320] - 0.5) < 0.02 and y[150 * 320 + 81] == 0 and len(y) == L
    y2 = csm(x, np.ones(1600, np.float32), 1000, 2600, 0); assert y2[999] == 0 and y2[1000] == 1 and y2[2599] == 1 and y2[2600] == 0
    f0 = np.zeros(FR, np.int8)
    assert nhan_csm(75, 0.0, f0, 76 * 320, 120 * 320)[0] == 1          # sat moc moi
    assert nhan_csm(100, 1.0, f0, 76 * 320, 120 * 320)[0] == 0         # trong doan cho (tieng that)
    yy, ff = nhan_csm(30, 1.0, f0, 76 * 320, 120 * 320); assert yy == 1 and ff[80] == 1 and ff[30] == 0   # ngoai: giu nhan cu
    assert (nhan_csm(30, 0.0, np.full(FR, -1, np.int8), 76 * 320, 120 * 320)[1] == -1).all()
    m = {"edits": [{"kind": "segment", "level2": "03_ghep_giong_that", "sub": "thay_that", "start": 1.0, "end": 1.5},
                   {"kind": "segment", "level2": "03_xoa", "sub": "cat_bo", "joint": 2.0}]}
    mf = mat_F(m, 16000); assert mf[0] == 1 and mf[24] == 1 and mf[25] == 0 and mf.sum() == 25, mf.sum()
    print("h3_sal selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["am", "selftest", "hoc", "oof", "cot0", "bang", "day", "tt", "xn"])
    ap.add_argument("--lim", type=int, default=0); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--ep", type=int, default=2); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--paug", type=float, default=0.5); ap.add_argument("--lap_moi", type=int, default=2)
    ap.add_argument("--csm", type=float, default=0.2); ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--tag", default="h3"); ap.add_argument("--tags", nargs="+"); ap.add_argument("--s", nargs="+", default=list(SEEDS)); ap.add_argument("--ra", default="0")
    ap.add_argument("--arms", nargs="+"); ap.add_argument("--moi"); ap.add_argument("--ref"); ap.add_argument("--md"); ap.add_argument("--cong", default="sang")
    ap.add_argument("--tieu_de", default="N1118 H3 — SAL (nhãn vị trí + CSM) trên LoRA bg, cột 0"); ap.add_argument("--bo", nargs="+", default=[])
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    {"am": am, "selftest": lambda a: selftest(), "hoc": hoc, "oof": oof_ft, "cot0": cot0, "bang": bang, "day": day, "tt": tt_bang, "xn": xn}[a.cmd](a)
