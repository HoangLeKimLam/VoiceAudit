# -*- coding: utf-8 -*-
"""ft_ben: BAN SAO cua experts/P4/n1116/ssl_ghep/ssl_ghep.py; thanh vien "w2b" = LoRA ben cot ghep cua ft_ben (cache/n1116_ft_ben/oof_ft_<tag>.npy), bi danh nen <s>h_fbg.
ssl_ghep (lanes/P4/moi_1116/BAO_ssl_ghep.md): w2v-BERT 2.0 dong bang (nhu ssl_lon) lam thanh vien COT GHEP (cot 0).
  tam   : (a) ung vien cot ghep h32_bag3/ung.pkl (nhan y), (b) moc ghep that -> cache/tam.pkl
  trich : (GPU) nhu ssl_lon.trich, ghi cache/f_w2vbert.npy (N, 4, 51, 1024) fp16
  hoc   : (GPU) dau ssl_lon.dau, OOF 5 fold theo nguoi, 1 seed; am ngau nhien (r) = hang nhom b y 0 cua ssl_lon (CHI DOC) -> cache/oof.npy
  bao   : cong G1 (AUC ung vien vi: nen + he_so(wh, zf) vs + w2b)
  day   : --s vft4v --ra <ten> [--bo]: day.py day voi thanh vien cot ghep vi = wh, zf (+ w2b neu khong --bo) -> oof/<ten>_<s>.pkl"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4.n1116.ssl_lon import ssl_lon as SL  # noqa: E402  (chi dung ham: dau, nap_bb, BB, HW, auc, lg)
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1116_ssl_ghep")                    # chi doc (tam.pkl)
FBCD = os.path.join(C.P4, "cache", "n1116_ft_ben")
M01 = os.path.join(C.P4, "cache", "n1115_tr_zip", "zc", "h32_bag3")     # bang ung vien + zf cua TR3
SLT, SLF = os.path.join(SL.CD, "tam.pkl"), os.path.join(SL.CD, "f_w2vbert.npy")
BB = "w2vbert"


def tam(a) -> None:
    items = C.items_nat(); u = pickle.load(open(os.path.join(M01, "ung.pkl"), "rb"))
    R = {"id": list(u["id"]), "tc": list((u["t"] + 0.5) * C.DT), "nhom": ["a"] * len(u["id"]), "y": list(u["y"].astype(int))}
    for i, it in sorted(items.items()):
        if it["set"] in C.NAT and it["cfg"] == "goc" and it.get("wav") and it["meta"].get("lang") in ("vi", "en"):
            for j in C.joints2(it["meta"])[0]:
                R["id"].append(i); R["tc"].append(j); R["nhom"].append("b"); R["y"].append(1)
    T = {k: np.array(v) for k, v in R.items()}; ids = T["id"]
    T["fold"] = np.array([items[i]["fold"] for i in ids]); T["vi"] = np.array([items[i]["meta"]["lang"] == "vi" for i in ids])
    T["real"] = np.array([bool(items[i]["real"]) for i in ids]); T["vss"] = np.array([items[i]["meta"].get("source") == "vss" for i in ids])
    T["wav"] = {i: items[i]["wav"] for i in set(ids.tolist())}
    assert (T["fold"][:len(u["id"])] == u["fold"]).all()
    os.makedirs(CD, exist_ok=True); pickle.dump(T, open(os.path.join(CD, "tam.pkl"), "wb"))
    for g in "ab":
        m = T["nhom"] == g
        print(f"nhom {g}: {m.sum()} tam, duong {T['y'][m].sum()} (vi {(T['y'][m] & T['vi'][m]).sum()}), tep {len(set(ids[m]))}")


def trich(a) -> None:
    import soundfile as sf
    import torch
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"; hf = dev == "cuda"
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    T = pickle.load(open(os.path.join(CD, "tam.pkl"), "rb")); L, HW = SL.BB[BB][1], SL.HW; N = len(T["id"])
    fx, m = SL.nap_bb(BB, dev); D = m.config.hidden_size
    tmp = os.path.join(CD, f"f_{BB}.npy.tmp")
    out = np.lib.format.open_memmap(tmp, "w+", np.float16, (N, len(L), 2 * HW + 1, D))
    ids = sorted(dict.fromkeys(T["id"].tolist()), key=lambda i: -sf.info(T["wav"][i]).frames)[: a.lim or None]
    t0, giay = time.time(), 0.0
    for n, i in enumerate(ids):
        r = np.where(T["id"] == i)[0]; x = doc_wav(T["wav"][i]); giay += len(x) / 16000
        inp = fx(x, sampling_rate=16000, return_tensors="pt")
        inp = {k: (v.to(dev).half() if v.dtype == torch.float32 and hf else v.to(dev)) for k, v in inp.items()}
        with torch.no_grad():
            hs = m(**inp, output_hidden_states=True).hidden_states
        H = torch.nn.functional.pad(torch.stack([hs[l][0] for l in L]), (0, 0, HW, HW)).cpu().numpy()
        for k in r:
            f = min(int(T["tc"][k] / C.DT), H.shape[1] - 2 * HW - 1); out[k] = H[:, f:f + 2 * HW + 1]
        if n % 500 == 0:
            print(f"  {n}/{len(ids)} tep, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20 if hf else 0:.0f} MiB", flush=True)
    out.flush(); del out
    if not a.lim:
        os.replace(tmp, os.path.join(CD, f"f_{BB}.npy"))
    dt = time.time() - t0
    print(f"trich: {len(ids)} tep, {giay / 3600:.2f} h am, {dt:.0f}s, RTF {dt / giay:.4f}, VRAM allocated {torch.cuda.max_memory_allocated() / 2**20 if hf else 0:.0f} MiB, "
          f"reserved {torch.cuda.max_memory_reserved() / 2**20 if hf else 0:.0f} MiB", flush=True)


def nap_r():
    """am ngau nhien cua ssl_lon (nhom b, y 0): (chi so hang trong f_w2vbert.npy cua ho, fold, vi)."""
    S = pickle.load(open(SLT, "rb")); r = np.where((S["nhom"] == "b") & (S["y"] == 0))[0]
    return r, S["fold"][r], S["vi"][r]


def hoc(a) -> None:
    import torch
    torch.manual_seed(a.seed); torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = pickle.load(open(os.path.join(CD, "tam.pkl"), "rb")); r, fr, _ = nap_r()
    t0 = time.time()
    F = np.concatenate([np.load(os.path.join(CD, f"f_{BB}.npy"), mmap_mode="r")[: a.lim or None], np.load(SLF, mmap_mode="r")[r[: a.lim or None]]])
    n1 = len(T["id"]) if not a.lim else a.lim
    Y = np.r_[T["y"][:n1], np.zeros(len(F) - n1)].astype(np.float32); fold = np.r_[T["fold"][:n1], fr[: len(F) - n1]]
    F = torch.from_numpy(F); Y = torch.from_numpy(Y); N = len(F); oof = np.full(N, np.nan)
    print(f"nap {tuple(F.shape)} {time.time() - t0:.0f}s, duong {int(Y.sum())}", flush=True)
    rng = np.random.default_rng(a.seed)
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        m = SL.dau(F.shape[1], F.shape[3]).to(dev)
        opt = torch.optim.AdamW([{"params": [m.w], "lr": 2e-2, "weight_decay": 0}, {"params": [p for n, p in m.named_parameters() if n != "w"]}], 1e-3, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-2, 1e-3], total_steps=a.ep * (len(tr) // a.bs), pct_start=0.1)
        m.train()
        for _ in range(a.ep):
            for b in np.array_split(rng.permutation(tr), len(tr) // a.bs):
                b = torch.from_numpy(b)
                with torch.autocast(dev, torch.float16, enabled=dev == "cuda"):
                    lo = torch.nn.functional.binary_cross_entropy_with_logits(m(F[b].to(dev).float()), Y[b].to(dev))
                opt.zero_grad(); lo.backward(); opt.step(); sch.step()
        m.eval()
        with torch.no_grad():
            for s in range(0, len(te), 512):
                b = torch.from_numpy(te[s:s + 512]); oof[te[s:s + 512]] = m(F[b].to(dev).float()).float().cpu().numpy()
        print(f"fold {f}: hoc {len(tr)}, cham {len(te)}, loss cuoi {lo.item():.4f}, tron tang {torch.softmax(m.w, 0).detach().cpu().numpy().round(2)}, "
              f"{time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20 if dev == 'cuda' else 0:.0f} MiB", flush=True)
    np.save(os.path.join(CD, f"oof{a.tag}.npy"), oof)


def w2b_mem(tag: str = "") -> np.ndarray:
    """diem probe theo hang cua bang ung vien h32_bag3/ung.pkl (nhom a = dung thu tu ung.pkl)."""
    u = pickle.load(open(os.path.join(M01, "ung.pkl"), "rb")); return np.load(os.path.join(FBCD, f"oof_ft_{tag}.npy"))[: len(u["id"])]   # ft_ben: LoRA ben cot ghep


def bao(a) -> None:
    os.environ["M01_CD"] = M01
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    assert TV.A1.CD == M01
    tab = pickle.load(open(os.path.join(M01, "ung.pkl"), "rb")); T = pickle.load(open(os.path.join(CD, "tam.pkl"), "rb"))
    M = {k: TV.nap_mem(k) for k in ("wh", "zf")}; M["w2b"] = w2b_mem(a.tag)
    v = pickle.load(open(os.path.join(C.OOF_DIR, "vft4vh.pkl"), "rb"))
    pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = TV.A1._lg(pv); ok = (pv > 2e-4) & np.all([~np.isnan(x) for x in M.values()], 0)
    s0 = lv + TV.he_so(tab, lv, ok, [M["wh"], M["zf"]]); s1 = lv + TV.he_so(tab, lv, ok, [M["wh"], M["zf"], M["w2b"]])
    y = tab["y"] == 1
    print("| tap | n+ / n- | nen vft4vh | wh | zf | **w2b** | S0 = nen + wh + zf | **S1 = S0 + w2b** | Δ | Pearson(w2b, zf) |\n|---|---|---|---|---|---|---|---|---|---|")
    for nm, L in (("vi", tab["vi"]), ("en", ~tab["vi"])):
        for sub, P in (("tat ca", None), ("p nen >= 0,1", pv >= 0.1), ("p nen < 0,1", pv < 0.1)):
            m = L & ~(tab["real"] & tab["vss"]) & ok & (P if P is not None else True)
            A = [SL.auc(y[m], s[m]) for s in (lv, M["wh"], M["zf"], M["w2b"], s0, s1)]
            print(f"| {nm} {sub} | {(y & m).sum()} / {(~y & m).sum()} | " + " | ".join(f"{x:.3f}" for x in A) + f" | {A[5] - A[4]:+.4f} | {np.corrcoef(M['w2b'][m], M['zf'][m])[0, 1]:.3f} |")
    m = tab["vi"] & ~(tab["real"] & tab["vss"]) & ok
    g = (m & y).sum() and SL.auc(y[m], s1[m]) - SL.auc(y[m], s0[m]) >= 0.01 and SL.auc(y[m], M["w2b"][m]) >= 0.80
    print("G1", "QUA" if g else "BAI")


def day(a) -> None:
    """day.py day nguyen ban, chi them thanh vien w2b vao TV.gop (vi cot 0). --bo: khong them -> phai trung h32tr3_<s>."""
    os.environ["M01_CD"] = M01
    from experts.P4.n1111.q06_i8_day import day as DY
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    assert TV.A1.CD == M01
    if not a.bo:
        nm0, gop0 = TV.nap_mem, TV.gop
        TV.nap_mem = lambda ten: w2b_mem(a.tag) if ten == "w2b" else nm0(ten)
        TV.gop = lambda nen, mem, g, ra: gop0(nen, list(mem) + ["w2b"], g, ra)
    for s in a.s.split(","):                    # nen bi danh <s>h_sgw (symlink) -> tep trung gian q06i8d_zw_<s>h_sgw la CUA MINH, khong ghi de q06i8d_zw_<s>h
        al = os.path.join(C.OOF_DIR, f"{s}h_fbg.pkl")                      # ft_ben: bi danh rieng -> tep trung gian q06i8d_zw_<s>h_fbg cua ft_ben
        if not os.path.lexists(al):
            os.symlink(f"{s}h.pkl", al)
        DY.day(f"{s}h_fbg", f"{a.ra}_{s}", a.g)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--lim", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ep", type=int, default=6); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--tag", default="")
    ap.add_argument("--s", default="vft4v,vft4vs1,vft4vs2"); ap.add_argument("--ra", default="sgw"); ap.add_argument("--bo", action="store_true"); ap.add_argument("--g", type=float, default=0.1)
    a = ap.parse_args()
    {"tam": tam, "trich": trich, "hoc": hoc, "bao": bao, "day": day}[a.cmd](a)
