# -*- coding: utf-8 -*-
"""dd_hoc (lanes/P4/moi_1116): LoRA w2v-BERT 2.0 cot XOA (cong thuc ssl_ft / FTBE, khong doi) hoc tren tam_hn cu ∪ bang MOI tu du lieu cao p4_dd_*.
Khong tang cuong (viec cua ft_ben); chi them DU LIEU cao: tep dai vi / en / Earnings-21, ban sua-roi-qua vang that / kenh / nen, VOiCES.
Bang moi (moi.pkl), cot xoa:
  duong  = moc xoa (C.joints2[1]) cua moi tep co sua trong DD (moc ghep KHONG dung, khong lam am);
  am (r) = k diem ngau nhien / tep THAT (khong sua) cua DD, k = min(1 + dur/30 s, 12);
  am (c) = k dinh cao nhat cua LoRA ssl_ft seed 0 (m_f{fold}.pt = thanh vien FTBE) cham DAY tep that do, cach nhau >= 0,5 s.
Fold = C.D.person_fold(meta) (= assign_fold(person): kenh YouTube / cuoc goi Earnings / nguoi Libri); khong trung nguoi natvi / naten (kiem o dao).
  day --mo ssl_ft|<tag> --bo B[,B2]   (GPU) = ft_ben.day, ghi vao cache cua minh (B trong DD: chi tep that)
  dao                                  (CPU) -> cache/moi.pkl
  cache                                (GPU) hs[12] hang moi -> cache/f12_moi.npy
  oof --mo ssl_ft                      (GPU) LoRA ssl_ft (fold cua hang) cham hang moi -> cache/oof_ssl_ft_moi.npy (doi chung dev)
  hoc --tag dd [--folds 0,1,..]        (GPU) FT_SEED=<s> cho seed; -> m_<tag>_f{f}.pt, oof_<tag>_f{f}.npz
  bao --tag dd                         (CPU) -> oof_ft_<tag>.npy (hang tam_hn, cho h6dd.py / ft_dd.py) + AUC tam_hn (a) / hang moi
  selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
for d in ("ssl_lon", "ssl_ft", "ft_ben"):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", d))
from experts.P4 import common as C  # noqa: E402
import ssl_lon as SL  # noqa: E402
import ssl_ft as F  # noqa: E402
import ft_ben as FB  # noqa: E402  (chi dung ham: day, tap, dat_s0 — khong sua)

CD = os.path.join(C.P4, "cache", "n1116_dd_hoc")
DD_ALL = ("p4_dd_tepdai_vi", "p4_dd_tepdai_en", "p4_dd_tepdai_en_earn", "p4_dd_dk_vi", "p4_dd_dk_en", "p4_dd_dk_en_earn", "p4_dd_voices")
DD = tuple(b for b in DD_ALL if "rc kiem_bo=0 lockbox=0" in (open(p).read() if os.path.exists(p := os.path.join(C.BASE, "data_labels", "v6", b, "kiem_bo.txt")) else ""))  # chi bo DAT kiem_bo
L, FR, SR = F.L, F.FR, 16000
FB.CD, FB.DAO = CD, DD          # ft_ben.day / tap: ra cache cua minh; bo DD -> chi tep that (khong sua) khi cham day


def day(a) -> None:
    FB.day(a)


def dao(a) -> None:
    natp = {str(v["meta"].get("person") or v["meta"].get("speaker")) for v in C.items_nat().values()}
    R = {k: [] for k in ("id", "tc", "y", "fold", "vi", "real", "wav", "bo", "nhom", "nguoi")}
    rng = np.random.default_rng(3)

    def them(i, it, tc, y, nh, bo):
        R["id"].append(i); R["tc"].append(tc); R["y"].append(y); R["fold"].append(it["fold"]); R["vi"].append(it["meta"].get("lang") == "vi")
        R["real"].append(nh != "bx"); R["wav"].append(it["wav"]); R["bo"].append(bo); R["nhom"].append(nh); R["nguoi"].append(str(it["meta"].get("person")))
    for bo in DD:
        pf = os.path.join(CD, f"day_ssl_ft_{bo}.pkl")
        if not os.path.exists(pf):
            print(f"{bo}: chua cham day -> bo qua", flush=True); continue
        items = FB.tap(bo, moi_tep=True); P = pickle.load(open(pf, "rb")); n = dict(bx=0, r=0, c=0)
        trung = {str(it["meta"].get("person")) for it in items.values()} & natp
        if trung:                                                              # fold = ham bam cua person -> nguoi chung van cung fold, khong ro ri
            print(f"  {bo}: {len(trung)} nguoi trung natvi / naten (cung fold do bam person): {sorted(trung)[:5]}", flush=True)
        for i, it in items.items():
            if it["meta"].get("edits"):
                for j in C.joints2(it["meta"])[1]:
                    them(i, it, float(j), 1, "bx", bo); n["bx"] += 1
                continue
            if i not in P:
                continue
            c = np.asarray(P[i], np.float32); dur = len(c) * C.DT; k = min(1 + int(dur / 30), 12)
            for tc in rng.uniform(0.5, max(dur - 0.5, 0.6), k):
                them(i, it, float(tc), 0, "r", bo); n["r"] += 1
            chon = []
            for t in np.argsort(-c):
                if len(chon) >= k:
                    break
                if all(abs(t - u) * C.DT >= 0.5 for u in chon):
                    chon.append(t)
            for t in chon:
                them(i, it, t * C.DT + C.DT / 2, 0, "c", bo); n["c"] += 1
        print(f"{bo}: {len(items)} tep (cham day {len(P)} tep that), nguoi {len({it['meta'].get('person') for it in items.values()})}, hang {n}", flush=True)
    T = {k: np.array(v) for k, v in R.items()}; T.update(FB.dat_s0(T, 4))
    pickle.dump(T, open(os.path.join(CD, "moi.pkl.tmp"), "wb")); os.replace(os.path.join(CD, "moi.pkl.tmp"), os.path.join(CD, "moi.pkl"))
    print("| fold | hang | duong (bx) | am ngau nhien (r) | am cung (c) | vi / en | nguoi |\n|---|---|---|---|---|---|---|")
    for f in range(5):
        m = T["fold"] == f
        print(f"| {f} | {m.sum()} | {(T['nhom'][m] == 'bx').sum()} | {(T['nhom'][m] == 'r').sum()} | {(T['nhom'][m] == 'c').sum()} | "
              f"{T['vi'][m].sum()} / {(~T['vi'][m]).sum()} | {len(set(T['nguoi'][m]))} |")


def nap_moi():
    return pickle.load(open(os.path.join(CD, "moi.pkl"), "rb"))


def cache(a) -> None:
    import soundfile as sf
    import torch
    torch.set_num_threads(2); dev = "cuda"; T = nap_moi(); N = a.lim or len(T["id"])
    fx, m = SL.nap_bb("w2vbert", dev); m.encoder.layers = m.encoder.layers[:F.K]
    tmp = os.path.join(CD, "f12_moi.npy.tmp"); out = np.lib.format.open_memmap(tmp, "w+", np.float16, (N, FR, 1024)); t0 = time.time()
    for b in range(0, N, 16):
        xs = []
        for k in range(b, min(b + 16, N)):
            x, sr = sf.read(T["wav"][k], start=int(T["s0"][k]), stop=int(T["s0"][k]) + L, dtype="float32", always_2d=True); assert sr == SR
            xs.append(F.doan(x.mean(1), 0))
        inp = fx(xs, sampling_rate=SR, return_tensors="pt"); assert inp["input_features"].shape[1] == FR
        inp = {k: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for k, v in inp.items()}
        with torch.no_grad():
            out[b:b + len(xs)] = m(**inp, output_hidden_states=True).hidden_states[F.K].cpu().numpy()
        if b % 4000 == 0:
            print(f"  {b}/{N}, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    out.flush(); del out; os.replace(tmp, os.path.join(CD, "f12_moi.npy" if not a.lim else f"f12_moi_lim{a.lim}.npy"))
    print(f"cache moi: {N} hang, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
          f"(reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)


def du_lieu():
    """2 khoi: (f12, p, y, fold) cua tam_hn (f12 ssl_ft, chi doc) va bang moi. Nap HET vao RAM (memmap ngau nhien tren NAS ~1 MB/s)."""
    t0 = time.time(); T = F.nap_tam(); Z = np.load(os.path.join(F.CD, "cat.npz")); M = nap_moi()
    K = [(np.load(os.path.join(F.CD, "f12.npy")), Z["p"], T["y"].astype(np.float32), T["fold"]),
         (np.load(os.path.join(CD, "f12_moi.npy")), M["p"], M["y"].astype(np.float32), M["fold"])]
    print(f"nap {[len(k[2]) for k in K]} hang, {time.time() - t0:.0f}s", flush=True)
    return K


def lay(K, kb, kr):
    out = np.empty((len(kb), FR, 1024), np.float16)
    for j in range(len(K)):
        s = kb == j
        if s.any():
            out[s] = K[j][0][kr[s]]
    return out


def diem(layers, head, K, kb, kr, P, dev):
    import torch
    v = np.full(len(kb), np.nan, np.float32)
    with torch.no_grad(), torch.autocast(dev, torch.float16):
        for s in range(0, len(kb), 64):
            x = torch.from_numpy(lay(K, kb[s:s + 64], kr[s:s + 64])).to(dev).float()
            v[s:s + 64] = head(F.cua_so(F.chay_tren(layers, x), P[s:s + 64]).float()).float().cpu().numpy()
    return v


def hoc(a) -> None:
    """= ssl_ft.hoc (cung kien truc, toi uu, 2 epoch, bs 32, lr) tren 2 khoi; so buoc = 2 epoch tren hop."""
    import torch
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(2); dev = "cuda"; K = du_lieu()
    kb = np.concatenate([np.full(len(k[2]), j) for j, k in enumerate(K)]); kr = np.concatenate([np.arange(len(k[2])) for k in K])
    P = np.concatenate([k[1] for k in K]); Y = np.concatenate([k[2] for k in K]); fold = np.concatenate([k[3] for k in K])
    for f in [int(x) for x in a.folds.split(",")]:
        ra = os.path.join(CD, f"oof_{a.tag}_f{f}.npz")
        if os.path.exists(ra):
            print(f"da co {ra}", flush=True); continue
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        layers, head = F.mo_hinh(dev, torch.float16); W = F.trainable(layers, head)
        opt = torch.optim.AdamW([{"params": [p for n, p in W.items() if n.startswith("L.")], "lr": a.lr},
                                 {"params": [head.w], "lr": 2e-2, "weight_decay": 0},
                                 {"params": [p for n, p in W.items() if n.startswith("H.") and n != "H.w"], "lr": 1e-3}], weight_decay=0.01)
        spe = len(tr) // a.bs; steps = a.steps or a.ep * spe
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, 2e-2, 1e-3], total_steps=steps, pct_start=0.1)
        sc = torch.amp.GradScaler(); t0, st = time.time(), 0
        print(f"fold {f} (seed {F.SEED}): hoc {len(tr)} (duong {int(Y[tr].sum())}; moi {(kb[tr] == 1).sum()}), cham {len(te)}, {spe} buoc/epoch, tong {steps}", flush=True)
        for ep in range(a.ep):
            layers.train(); head.train(); rng = np.random.default_rng(1000 * f + ep + 100000 * F.SEED)
            for bi, b in enumerate(np.array_split(rng.permutation(tr), spe)):
                if a.steps and st >= a.steps:
                    break
                b = np.sort(b); x = torch.from_numpy(lay(K, kb[b], kr[b])).to(dev).float(); y = torch.from_numpy(Y[b]).to(dev)
                with torch.autocast(dev, torch.float16):
                    lo = torch.nn.functional.binary_cross_entropy_with_logits(head(F.cua_so(F.chay_tren(layers, x), P[b]).float()), y)
                opt.zero_grad(set_to_none=True); sc.scale(lo).backward(); sc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(W.values()), 1.0); sc.step(opt); sc.update(); sch.step(); st += 1
                if bi % 300 == 0 or (a.steps and bi < 5):
                    print(f"  ep {ep} buoc {bi}/{spe} loss {lo.item():.4f} {time.time() - t0:.0f}s ({(time.time() - t0) / st:.3f} s/buoc) "
                          f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
        if a.steps:
            print("smoke xong (khong luu)", flush=True); return
        layers.eval(); head.eval(); o = diem(layers, head, K, kb[te], kr[te], P[te], dev)
        mp = os.path.join(CD, f"m_{a.tag}_f{f}.pt"); torch.save({n: p.detach().cpu() for n, p in W.items()}, mp + ".tmp"); os.replace(mp + ".tmp", mp)
        np.savez(ra.replace(".npz", ".tmp.npz"), kb=kb[te], kr=kr[te], s=o); os.replace(ra.replace(".npz", ".tmp.npz"), ra)
        au = [roc_auc_score(Y[te][kb[te] == j], o[kb[te] == j]) if len(set(Y[te][kb[te] == j])) == 2 else float("nan") for j in (0, 1)]
        print(f"fold {f}: xong {time.time() - t0:.0f}s; AUC (khong loc) tam_hn {au[0]:.3f}, moi {au[1]:.3f}; VRAM dinh "
              f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
        del layers, head, opt; torch.cuda.empty_cache()


def oof(a) -> None:
    """Doi chung dev: LoRA ssl_ft (fold cua hang) cham hang moi."""
    import torch
    torch.set_num_threads(2); dev = "cuda"; M = nap_moi(); X = np.load(os.path.join(CD, "f12_moi.npy")); K = [(X,)]
    layers, head = F.mo_hinh(dev, torch.float16); W = F.trainable(layers, head); layers.eval(); head.eval(); o = np.full(len(X), np.nan, np.float32)
    for f in range(5):
        te = np.where(M["fold"] == f)[0]
        if not len(te):
            continue
        S = torch.load(os.path.join(F.CD, f"m_f{f}.pt"), map_location=dev)
        for k, v in S.items():
            W[k].data.copy_(v)
        o[te] = diem(layers, head, K, np.zeros(len(te), int), te, M["p"][te], dev); print(f"oof ssl_ft fold {f}: {len(te)} hang", flush=True)
    np.save(os.path.join(CD, "oof_ssl_ft_moi.npy"), o)


def ghep(tag, N, khoi):
    o = np.full(N, np.nan)
    for f in range(5):
        z = np.load(os.path.join(CD, f"oof_{tag}_f{f}.npz")); m = z["kb"] == khoi; o[z["kr"][m]] = z["s"][m]
    return o


def bao(a) -> None:
    T = F.nap_tam(); N = len(T["id"]); ft = ghep(a.tag, N, 0); assert not np.isnan(ft).any()
    np.save(os.path.join(CD, f"oof_ft_{a.tag}.npy"), ft)
    old = np.load(os.path.join(F.CD, f"oof_ft{a.goc}.npy"))
    y, vi = T["y"] == 1, T["vi"]; am = ~y & T["real"] & ~(T["vss"] & vi); A, B, Cc = T["nhom"] == "a", T["nhom"] == "b", T["nhom"] == "c"
    print(f"## AUC OOF — ssl_ft{a.goc or ' seed 0'} (FTBE) vs {a.tag}\n\n| tap | n+ / n- | ssl_ft | {a.tag} |\n|---|---|---|---|")
    for lgn, LL in (("vi", vi), ("en", ~vi)):
        for nm, G, Gn in (("tam_hn (a)", A, A), ("tam_hn (b)", B, B), ("tam_hn (b) duong vs am kho (c)", B, Cc)):
            pos, neg = G & LL & y, Gn & LL & am; mm = pos | neg
            print(f"| {lgn} {nm} | {pos.sum()} / {neg.sum()} | {SL.auc(y[mm], old[mm]):.3f} | {SL.auc(y[mm], ft[mm]):.3f} |")
    M = nap_moi(); nm_ = ghep(a.tag, len(M["id"]), 1); om = np.load(os.path.join(CD, "oof_ssl_ft_moi.npy")); ym = M["y"] == 1
    ok = ~np.isnan(nm_) & ~np.isnan(om)
    print(f"\n## Hang moi (dev = phan cao, OOF fold khac; fold 0 khong co hang moi)\n\n| bo | duong / am ngau nhien / am cung | ssl_ft: AUC vs (r) / vs (c) | {a.tag}: AUC vs (r) / vs (c) |\n|---|---|---|---|")
    for bo in list(DD) + ["TAT CA vi", "TAT CA en"]:
        sel = ok & ((M["bo"] == bo) if bo in DD else (M["vi"] if bo.endswith("vi") else ~M["vi"]))
        p, r, c = sel & ym, sel & (M["nhom"] == "r"), sel & (M["nhom"] == "c")
        if not p.any():
            continue
        cell = lambda s, q: f"{SL.auc(ym[p | q], s[p | q]):.3f}" if q.any() else "—"  # noqa: E731
        print(f"| {bo} | {p.sum()} / {r.sum()} / {c.sum()} | {cell(om, r)} / {cell(om, c)} | {cell(nm_, r)} / {cell(nm_, c)} |")


def selftest() -> None:
    K = [(np.arange(3 * FR * 1024, dtype=np.float16).reshape(3, FR, 1024),), (-np.ones((2, FR, 1024), np.float16),)]
    o = lay(K, np.array([1, 0, 0]), np.array([1, 2, 0]))
    assert (o[0] == -1).all() and (o[1] == K[0][0][2]).all() and (o[2] == K[0][0][0]).all()
    print("dd_hoc selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--mo", default="ssl_ft"); ap.add_argument("--bo", default=",".join(DD))
    ap.add_argument("--lim", type=int, default=0); ap.add_argument("--tag", default="dd"); ap.add_argument("--goc", default="")
    ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--ep", type=int, default=2); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    {"day": day, "dao": dao, "cache": cache, "hoc": hoc, "oof": oof, "bao": bao, "selftest": lambda a: selftest()}[a.cmd](a)
