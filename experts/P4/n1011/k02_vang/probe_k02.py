# -*- coding: utf-8 -*-
"""k02_vang cong 0 (khong hoc): FT-4v (tag --tag, fold 0) co BEN voi vang CUNG HO no da hoc (rir_bank_day) ma GAY o ho "phong nho mic xa vong som manh"
(rir_k02, gan bo cham)? Cung tep nguon kho fold 0 cua p4_dieukien (ghep + xoa), cung ham nhan chap cua bo cham (sinh_dieu_kien.vang, giu RMS), chi DOI RIR:
  A = rir_bank_day RT 0,25-0,40 | B = rir_k02 RT 0,25-0,40 | C = RIR bo cham vang03 (sinh_dieu_kien.rir(0.3)) | kho.
Do: trung vi diem FT tai moc (+-3 khung, cot ghep / xoa) + AUC cuc bo (moc vs khung ngau nhien cach >= 0,5 s cung tep).
DAT (ghi experts/P4/cache/n1011_k02_vang/probe.ok) khi lech ho hoc ro: muc ghep C <= A - 0,10 HOAC AUC ghep C <= A - 0,03; nguoc lai ghi probe.bai.
  CUDA_VISIBLE_DEVICES=k .venv/bin/python experts/P4/n1011/k02_vang/probe_k02.py [--tag ft4v --n 60]"""
import argparse
import json
import os
import sys

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
sys.path.insert(1, os.path.join(KHO, "experts", "P4"))   # ft3.py
import numpy as np  # noqa: E402

from experts.P4 import common as C  # noqa: E402   (v6 cua kho: tep / moc)
from experts.P4 import do_dieu_kien as DK  # noqa: E402
from experts.P4 import sinh_dieu_kien as SD  # noqa: E402

OUTD = os.path.join(KHO, "experts", "P4", "cache", "n1011_k02_vang")


def chon(n: int, fold: int = 0) -> list:
    dk = json.load(open(os.path.join(C.BASE, "data_labels", "v6", "p4_dieukien", "manifest.json"), encoding="utf-8"))
    items = C.items_nat()
    out = []
    for r in dk:
        if not r["id"].startswith("p4dk_vang03_") or C.D.person_fold(r["meta"]) != fold or DK.op_of(r["kind"]) == "that":
            continue
        g, x = C.joints2(r["meta"]); xoa = DK.op_of(r["kind"]) == "xoa"
        w = items.get(r["src"], {}).get("wav")
        if w and os.path.exists(w):
            out.append((r["src"], w, int(xoa), x if xoa else g, r["meta"]["lang"]))
    rng = np.random.default_rng(0)
    gh, xo = [o for o in out if not o[2]], [o for o in out if o[2]]
    return [gh[k] for k in rng.permutation(len(gh))[: 2 * n // 3]] + [xo[k] for k in rng.permutation(len(xo))[: n // 3]]


def rirs(path: str, rng: np.random.Generator, k: int) -> list:
    B = np.load(path, allow_pickle=True)
    idx = np.flatnonzero((B["rt"] >= 0.25) & (B["rt"] <= 0.40))
    return [np.asarray(B["h"][i], np.float32) for i in rng.choice(idx, k)]


def auc(pos: list, neg: list) -> float:
    p, q = np.asarray(pos), np.asarray(neg)
    return float(((p[:, None] > q[None]).mean() + 0.5 * (p[:, None] == q[None]).mean())) if len(p) and len(q) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="ft4v"); ap.add_argument("--n", type=int, default=60); ap.add_argument("--ten", default="probe"); a = ap.parse_args()
    import soundfile as sf
    sel = chon(a.n)
    rng = np.random.default_rng(1)
    fam = {"A_bank_day": rirs(os.path.join(KHO, "experts", "P4", "cache", "rir_bank_day.npz"), rng, len(sel)),
           "B_rir_k02": rirs(os.path.join(OUTD, "rir_k02.npz"), rng, len(sel)),
           "C_bo_cham": [SD.rir(0.3)] * len(sel)}
    import ft3 as F3  # noqa: E402  (sau khi da lay tep: ft3 thay v6 bang v6 cua he thong P0)
    import torch
    FTM = F3.FTM
    FTM.cap_gpu_memory(); FTM.T.set_regions(2)
    sd = torch.load(os.path.join(FTM.CDIR, f"ft_{a.tag}_f0.pt"), map_location="cpu", weights_only=True)
    model = FTM.FT(FTM.n_train_of(sd), FTM.T.N_CLS, FTM.rank_of(sd)).to(FTM.DEV).eval()
    assert not model.load_state_dict(sd, strict=False).unexpected_keys
    res = {k: {0: ([], []), 1: ([], [])} for k in ["kho", *fam]}
    for n, (sid, w, c, js, lg) in enumerate(sel):
        x, _ = sf.read(w, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
        for k in res:
            y = x if k == "kho" else SD.vang(x, fam[k][n]).astype(np.float32)
            with torch.no_grad():
                p = FTM.infer_file(model, y)
            if p is None:
                continue
            s = F3.D.smooth(p[:, 1 + c])                                  # nhu ft3.chambo: cot 1 ghep, 2 xoa
            jf = [int(round(j / 0.02)) for j in js]
            pos = [float(s[max(0, j - 3):j + 4].max()) for j in jf if j < len(s)]
            far = [t for t in range(len(s)) if all(abs(t - j) >= 25 for j in jf)]
            res[k][c][0].extend(pos)
            if far:
                res[k][c][1].extend(float(s[t]) for t in np.random.default_rng(n).choice(far, min(20, len(far)), replace=False))
    L = [f"# k02 cong 0 — {a.tag} fold 0, {len(sel)} tep nguon (ghep {sum(1 for s in sel if not s[2])}, xoa {sum(s[2] for s in sel)}), chi doi RIR", "",
         "| ho RIR | ghep: trung vi tai moc | ghep AUC cuc bo | xoa: trung vi tai moc | xoa AUC cuc bo |", "|---|---|---|---|---|"]
    M = {}
    for k, v in res.items():
        M[k] = (np.median(v[0][0]), auc(*v[0]), np.median(v[1][0]) if v[1][0] else float("nan"), auc(*v[1]))
        L.append(f"| {k} | {M[k][0]:.3f} | {M[k][1]:.3f} | {M[k][2]:.3f} | {M[k][3]:.3f} |")
    A, Cc = M["A_bank_day"], M["C_bo_cham"]
    ok = Cc[0] <= A[0] - 0.10 or Cc[1] <= A[1] - 0.03
    L += ["", f"Cong 0 ({'DAT' if ok else 'BAI'}): lech ho hoc = muc ghep C {Cc[0]:.3f} vs A {A[0]:.3f}, AUC C {Cc[1]:.3f} vs A {A[1]:.3f} "
          "(dat khi muc C <= A - 0,10 hoac AUC C <= A - 0,03). B ~ C nghia la rir_k02 bat dung ho bo cham."]
    os.makedirs(OUTD, exist_ok=True)
    md = "\n".join(L) + "\n"
    open(os.path.join(OUTD, f"{a.ten}.md"), "w", encoding="utf-8").write(md)
    open(os.path.join(OUTD, f"{a.ten}.{'ok' if ok else 'bai'}"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
