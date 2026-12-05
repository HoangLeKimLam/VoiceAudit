# -*- coding: utf-8 -*-
"""Kiem khop score.py voi OOF trong kho (can kho + cache; CPU).
  thanh_phan --fold k --n N : LoRA bg / W6B2 (tung seed) tren DUNG doan cua hang bang hoc (s0 / p nhu luc hoc) vs OOF hang fold k;
                              MEPD: dac trung w2v-BERT ca tep vs f_w2vbert.npy + softmax dau cuoi tren hai ban dac trung
  dau_cuoi  --fold k --n N : score_file(fold k) che do san pham tren N tep natvi / naten fold k vs OOF fbge3 / fbgme3 cot 0, h6w6b2m3 cot 1.
              CHI tep co meta["fold"] == fold theo nguoi: 3 086 / 9 010 tep goc lech hai fold. FT-4v / FT-2 / moi thanh vien deu hoc theo fold
              NGUOI NOI (khong lo); nhung buoc int8 (n1111/q06_rtf/int8_ft4v.py ds_tep) chi tinh lai tep co meta.fold == k, tep con lai giu diem
              FP32 cua cung mo hinh -> khac duong tinh int8 cua score.py (sua 04/12: ban 30/11 ghi sai la «mo hinh fold khac»)."""
import argparse
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import score as SC  # noqa: E402

KHO = SC.KHO; sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi.a1 import doc_wav  # noqa: E402


def tq(a, b):
    m = ~np.isnan(a) & ~np.isnan(b)
    return f"n {m.sum()}, tuong quan {np.corrcoef(a[m], b[m])[0, 1]:.4f}, max|d| {np.abs(a[m] - b[m]).max():.3f}, TB|d| {np.abs(a[m] - b[m]).mean():.3f}"


def thanh_phan(a) -> None:
    import soundfile as sf
    R = SC.nap(a.fold); W = R["w2b"]; d = R["d"]; rng = np.random.default_rng(1)
    # W6B2: bang tam_b2, s0 / p nhu ssl_ft8.truc_tuyen (rng 0, u ~ U(3 +- 0,75))
    T = pickle.load(open(os.path.join(SC.CACHE, "n1120_b2", "tam_b2.pkl"), "rb")); u = np.random.default_rng(0).uniform(3.0 - 0.75, 3.0 + 0.75, len(T["id"]))
    O = [np.load(os.path.join(SC.CACHE, "n1118_vong", "ft8", f"oof_w6b2{t}_f{a.fold}.npy")) for t in ("", "_s1", "_s2")]
    te = O[0][:, 0].astype(int); ks = np.sort(rng.choice(te[T["nhom"][te] == "a"], a.n, replace=False)); goc = np.stack([[dict(zip(o[:, 0].astype(int), o[:, 1]))[k] for k in ks] for o in O])
    moi = np.zeros_like(goc); t0 = time.time()
    for j, k in enumerate(ks):
        x = doc_wav(T["wav"][T["id"][k]]); c = int(T["tc"][k] * 16000); s0 = int(np.clip(c - u[k] * 16000, 0, max(len(x) - SC.W6["L"], 0)))
        moi[:, j] = W.logit_lora(x, [0], d["w6"], SC.W6, vt=[(s0, min(int((c - s0) / 320), SC.W6["FR"] - 1))], tung=True)[:, 0]
    for s in range(3):
        print(f"W6B2 seed {s} (fold {a.fold}, {a.n} hang nhom a): {tq(goc[s], moi[s])}")
    print(f"W6B2 TB 3 seed: {tq(goc.mean(0), moi.mean(0))}  ({time.time() - t0:.0f} s)", flush=True)
    # bg: bang ssl_ghep/tam.pkl, s0 / p nhu ft_ben.dat_s0(T, 1)
    T = pickle.load(open(os.path.join(SC.CACHE, "n1116_ssl_ghep", "tam.pkl"), "rb")); u = np.random.default_rng(1).uniform(1.0, 2.0, len(T["id"]))
    oof = np.load(os.path.join(SC.CACHE, "n1116_ft_ben", "oof_ft_bg.npy"))
    ks = np.sort(rng.choice(np.where((T["fold"] == a.fold) & (T["nhom"] == "a") & ~np.isnan(oof[:len(T["id"])]))[0], a.n, replace=False)); moi = np.zeros(len(ks)); t0 = time.time()
    for j, k in enumerate(ks):
        w = T["wav"][T["id"][k]]; x = doc_wav(w); c = int(T["tc"][k] * 16000); s0 = int(np.clip(c - u[k] * 16000, 0, max(sf.info(w).frames - SC.BG["L"], 0)))
        moi[j] = W.logit_lora(x, [0], d["bg"], SC.BG, vt=[(s0, min(int((c - s0) / 320), SC.BG["FR"] - 1))])[0]
    print(f"bg (fold {a.fold}, {a.n} hang nhom a): {tq(oof[ks], moi)}  ({time.time() - t0:.0f} s)", flush=True)
    # MEPD: dac trung ca tep vs f_w2vbert.npy (cung bang tam.pkl), dau cuoi tren hai ban
    import torch
    F = np.load(os.path.join(SC.CACHE, "n1116_ssl_ghep", "f_w2vbert.npy"), mmap_mode="r"); W.mep(np.zeros(32000, np.float32), [10], d["mep"])
    ks = np.sort(rng.choice(np.where((T["fold"] == a.fold) & (T["nhom"] == "a"))[0], a.n, replace=False)); df, p0, p1, am = [], [], [], []
    for k in ks:
        x = doc_wav(T["wav"][T["id"][k]]); H = torch.nn.functional.pad(W._hs_tep(x), (0, 0, SC.HW, SC.HW)); f = min(int(T["tc"][k] / SC.DT), H.shape[1] - 2 * SC.HW - 1)
        mf = H[:, f:f + 2 * SC.HW + 1].float(); gf = torch.from_numpy(np.asarray(F[k], np.float32))
        df.append(float((mf - gf).abs().max()) / float(gf.abs().max()))
        with torch.no_grad():
            pa, pb = (torch.softmax(W.mep_dau(z[None]), 1)[0].numpy() for z in (gf, mf))
        p0.append(pa[0]); p1.append(pb[0]); am.append(int(pa[1:].argmax() == pb[1:].argmax()) if min(pa[0], pb[0]) < SC.PMIN else 1)
    p0, p1 = np.array(p0), np.array(p1)
    print(f"MEPD ({a.n} hang): dac trung lech tuong doi max {max(df):.4f}; P(khong) {tq(p0, p1)}; quyet dinh (P < 0,5) trung {np.mean((p0 < .5) == (p1 < .5)):.3f}, "
          f"lech argmax trung {np.mean(am):.3f}", flush=True)


def dau_cuoi(a) -> None:
    import torch
    items, fu = C.items_nat(), C.fuse1(); oof = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))  # noqa: E731
    g3, gm, x6 = oof("fbge3_vft4v"), oof("fbgme3_vft4v"), oof("h6w6b2m3_vft4v"); rng = np.random.default_rng(0); L = []
    F2 = pickle.load(open(os.path.join(KHO, ".tmp_v6", "cache", f"boundary_oof_ft2_f{a.fold}.pkl"), "rb"))      # FT-2 fp cua OOF (nhu tt.kiem)
    mx = lambda v, i, k: float(np.asarray(v[i], np.float32)[:, k].max())  # noqa: E731
    import json
    mf = {e["id"]: int(e.get("meta", {}).get("fold", -1)) for b_ in ("natvi", "naten")
          for e in json.load(open(os.path.join(KHO, "data_labels", "v6", b_, "manifest.json"), encoding="utf-8"))}
    for lg in ("vi", "en"):                                              # moi ngon ngu: tep co dinh ghep OOF > 0,3 / dinh xoa > 0,3 / tep that co dinh > 0,05
        c = sorted(i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["fold"] == a.fold and it["wav"]
                   and it["meta"].get("lang") == lg and i in g3 and i in x6
                   and mf.get(i) == a.fold)                                   # fold manifest (nen FT-4v / FT-2 cua P0) = fold theo nguoi (thanh vien P4)
        for chon in (lambda i: mx(gm, i, 0) > 0.3, lambda i: mx(x6, i, 1) > 0.3, lambda i: items[i]["real"] and max(mx(gm, i, 0), mx(x6, i, 1)) > 0.05):
            q = [i for i in c if chon(i) and i not in L]; L += list(rng.choice(q, min(len(q), a.n // 6), replace=False))
    print("| id | lang | that | s am | s cham | ghep truoc MEPD max\\|Δ\\| | ghep max\\|Δ\\| | ghep max OOF / moi | dinh ghep > 0,1 trung | xoa max\\|Δ\\| | xoa max OOF / moi | dinh xoa > 0,1 trung |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|")
    pk = lambda v: {int(t) for t in np.flatnonzero(v > 0.1) if v[t] == v[max(0, t - 1):t + 2].max()}  # noqa: E731
    tr = lambda u, w: f"{len(pk(u) & pk(w))}/{len(pk(u) | pk(w))}"  # noqa: E731
    for i in L:
        it = items[i]; tg = {}; t0 = time.time(); r = SC.score_file(it["wav"], {"fuse1": fu[i], "lang": it["meta"]["lang"], "ft2": F2[i], "z": C.frames(i)}, a.fold, trung_gian=tg); dt = time.time() - t0
        a0, b0, c1 = (np.asarray(v[i], np.float32)[:, k] for v, k in ((g3, 0), (gm, 0), (x6, 1)))
        m = min(len(r["ghep"]), len(a0)); dbg = np.abs(tg["ghep_bg"][:m] - a0[:m]).max(); dg = np.abs(r["ghep"][:m] - b0[:m]).max(); dx = np.abs(r["xoa"][:m] - c1[:m]).max()
        print(f"| {i} | {it['meta']['lang']} | {int(it['real'])} | {len(r['ghep']) * SC.DT:.1f} | {dt:.1f} | {dbg:.3f} | {dg:.3f} | {b0[:m].max():.3f} / {r['ghep'][:m].max():.3f} | "
              f"{tr(b0[:m], r['ghep'][:m])} | {dx:.3f} | {c1[:m].max():.3f} / {r['xoa'][:m].max():.3f} | {tr(c1[:m], r['xoa'][:m])} |", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["thanh_phan", "dau_cuoi"]); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n", type=int, default=16); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    {"thanh_phan": thanh_phan, "dau_cuoi": dau_cuoi}[a.cmd](a)
