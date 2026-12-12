# -*- coding: utf-8 -*-
"""dau_nho buoc 0 (05/12, CONTEXT #469 / dem/N1205_DAU_NHO.md): THUOC TRUNG GIAN fold 0 cho dau nho tren hidden state ctx cua P0.
Tap: natvi / naten fold 0, cfg goc, BO MOI tep nguon VSS. Cot: ghep (moc ranh gioi 03, D.joints c=1), xoa (moi xoa, c=2).
  AUC khung : duong = nhan D.labels == c (+-60 ms), am = nhan 0 (nen).
  R@b       : moc that -> max diem trong +-0,2 s; tep that -> max diem ca tep; nguong = phan vi (1-b) 'higher' cua tep that; R = ti le moc vuot.
So: FT-4v (fp32 GPU OOF, int8 'q'), FT-2 (P0, 6 tang hoc tu hs[6]), fuse1, TCN dong bang P0 (tcn_tcn_f0: PCA64 cua hs[12] dong bang + TCN) =
can duoi cua "dau tren hidden state dong bang 1 tang".
  python experts/P4/n1205/dau_nho/b0.py [--them ten=duong_dan_pkl ...] > experts/P4/cache/n1205_dau_nho/b0.md"""
from __future__ import annotations

import argparse
import json
import importlib.util
import os
import pickle
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from v6.boundary import detect as D  # noqa: E402

HT = "/data/work/longvnm/local/VoiceAudit_dl/he_thong_p1"
OC = os.path.join(KHO, ".tmp_v6", "cache")
CD = os.path.join(C.P4, "cache", "n1205_dau_nho")
W = int(round(0.2 / D.DT))
BUDGET = (0.01, 0.02, 0.05)


def tap(fold: int = 0) -> dict:
    it = C.items_nat()
    return {i: v for i, v in it.items() if v["fold"] == fold and v["cfg"] == "goc" and v["set"] in C.NAT and str(v["meta"].get("source")) != "vss"}


def tcn_dong_bang(ids: list, fold: int = 0) -> dict:
    import torch
    torch.set_num_threads(1)
    sp = importlib.util.spec_from_file_location("p0_tcn", os.path.join(HT, "v6", "boundary", "tcn.py")); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
    sd = torch.load(os.path.join(HT, ".tmp_v6", "cache", f"tcn_tcn_f{fold}.pt"), map_location="cpu", weights_only=True)
    m = T.TCN(n_cls=sd["out.weight"].shape[0]); m.load_state_dict(sd); m.eval()
    out = {}
    with torch.no_grad():
        for i in ids:
            z = C.frames(i); d = np.abs(np.diff(z, axis=0, prepend=z[:1]))
            x = torch.from_numpy(T.file_inputs(z, np.median(d, axis=0))).T[None]
            p = torch.softmax(m(x)[0], 0).numpy()
            out[i] = np.stack([D.smooth(p[c]) for c in (1, 2)], 1).astype(np.float32)
    return out


def oof(tag: str) -> dict:
    p = os.path.join(OC, f"boundary_oof_{tag}.pkl")
    return pickle.load(open(p, "rb"))


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def danh_gia(S: dict, it: dict, lg: str) -> dict:
    """S {id: (T, >=2) cot 0 ghep, 1 xoa}; chi tep co trong S. -> {(cot, chi so): gia tri}"""
    ids = [i for i in it if i in S and str(it[i]["meta"].get("lang", ""))[:2] == lg]
    r = {}
    for c, k in ((0, 1), (1, 2)):
        P, N, ev, re = [], [], [], []
        for i in ids:
            s = np.asarray(S[i][:, c], np.float32); T = len(s); y = D.labels(it[i]["meta"], T)
            P.append(s[y == k]); N.append(s[y == 0])
            if it[i]["real"]:
                re.append(float(s.max()))
            for t, cc in D.joints(it[i]["meta"]):
                if cc == k:
                    f = int(t / D.DT); ev.append(float(s[max(f - W, 0):min(f + W + 1, T)].max()) if 0 <= f < T + W else 0.0)
        r[(c, "auc")] = auc(np.concatenate(P), np.concatenate(N))
        re, ev = np.asarray(re), np.asarray(ev)
        for b in BUDGET:
            th = np.quantile(re, 1 - b, method="higher"); r[(c, f"R@{b:g}")] = float((ev > th).mean())
        r[(c, "n")] = (len(ev), len(re))
    return r


def bang(models: dict, it: dict) -> str:
    L = []
    for lg in ("vi", "en"):
        L += [f"### {lg} (fold 0, goc, khong VSS)", "", "| mo hinh | ghep AUC | ghep R@1% | R@2% | R@5% | xoa AUC | xoa R@1% | R@2% | R@5% | tep |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for nm, S in models.items():
            r = danh_gia(S, it, lg)
            L.append(f"| {nm} | " + " | ".join(f"{r[(c, k)]:.4f}" for c in (0, 1) for k in ("auc", *[f"R@{b:g}" for b in BUDGET])) +
                     f" | moc g/x {r[(0, 'n')][0]}/{r[(1, 'n')][0]}, that {r[(0, 'n')][1]} |")
        L.append("")
    return "\n".join(L)


def cong(M: dict, it: dict, ten: str) -> tuple[bool, list]:
    """CONG PILOT (dat truoc 05/12, dem/N1205_DAU_NHO.md): so voi dau san pham — ghep: FT-4v fp32, xoa: FT-4v int8 (q). mR = TB(R@2%, R@5%).
    vi: ghep AUC >= ref - 0,005 va mR >= ref - 0,04; xoa AUC >= ref - 0,01 va mR >= ref - 0,04.  en: mR ghep / xoa >= ref - 0,06."""
    ok, L = True, []
    for lg in ("vi", "en"):
        r = danh_gia(M[ten], it, lg); g = danh_gia(M["FT-4v (fp32)"], it, lg); q = danh_gia(M["FT-4v int8 (q)"], it, lg)
        mr = lambda d, c: (d[(c, "R@0.02")] + d[(c, "R@0.05")]) / 2      # noqa: E731
        dk = ([("ghep AUC", r[(0, "auc")], g[(0, "auc")] - 0.005), ("ghep mR", mr(r, 0), mr(g, 0) - 0.04),
               ("xoa AUC", r[(1, "auc")], q[(1, "auc")] - 0.01), ("xoa mR", mr(r, 1), mr(q, 1) - 0.04)] if lg == "vi" else
              [("ghep mR", mr(r, 0), mr(g, 0) - 0.06), ("xoa mR", mr(r, 1), mr(q, 1) - 0.06)])
        for nm, v, th in dk:
            ok &= v >= th; L.append(f"- {ten} {lg} {nm}: {v:.4f} vs san {th:.4f} {'✅' if v >= th else '❌'}")
    return ok, L


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--them", nargs="*", default=[]); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--cong", nargs="*", default=[], help="ten mo hinh (trong --them) can xet cong pilot"); a = ap.parse_args()
    it = tap(a.fold); ids = sorted(it)
    f1 = C.fuse1()
    M = {"FT-4v (fp32)": oof(f"ft4v_f{a.fold}"), "FT-4v int8 (q)": oof(f"ft4vq_f{a.fold}"), "FT-2 (P0)": oof(f"ft2_f{a.fold}"),
         "fuse1 (P0)": {i: f1[i] for i in ids if i in f1}, "TCN dong bang hs[12] PCA64 (P0)": tcn_dong_bang(ids, a.fold)}
    for x in a.them:
        k, p = x.split("=", 1); M[k] = pickle.load(open(p, "rb"))
    miss = {k: sum(i not in S for i in ids) for k, S in M.items()}
    it = {i: it[i] for i in ids if all(i in S for S in M.values())}          # cung mot tap tep cho moi mo hinh
    print(f"# dau_nho buoc 0 — thuoc trung gian fold {a.fold}\n\n{len(it)} tep chung (thieu theo mo hinh: {miss})\n")
    print(bang(M, it))
    qua = {}
    for ten in a.cong:
        ok, L = cong(M, it, ten); qua[ten] = ok
        print(f"\n**Cong pilot {ten}: {'QUA' if ok else 'TRUOT'}**\n\n" + "\n".join(L))
    if a.cong:
        json.dump(qua, open(os.path.join(CD, f"cong_pilot_f{a.fold}.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
