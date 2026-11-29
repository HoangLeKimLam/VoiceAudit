# -*- coding: utf-8 -*-
"""ghep_khac: chi bao som (khong phai cong) — AUC Zipformer TR seed 0 vs KB seed 0 tren p4_catlang_B (CHI CHAM), mo hinh fold = person_fold.
DUONG = khung mep ghep that; AM = dinh nen (P[:,2] verify, da cham boi thuc_te) cach moi mep >= 1 s.
  python experts/P4/n1116/ghep_khac/probe.py [--folds 0,1,...]"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kb  # noqa: E402
import tt  # noqa: E402

S, C = kb.S, kb.C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", default="0,1,2,3,4"); a = ap.parse_args()
    from sklearn.metrics import roc_auc_score
    import torch
    torch.set_num_threads(1)
    TB, RR = tt.tep_bo("p4_catlang_B"), tt.gop_bo("p4_catlang_B"); out = {}
    for f in map(int, a.folds.split(",")):
        if not os.path.exists(os.path.join(kb.CD, "zc", f"m_s0_f{f}.pt")):
            continue
        Z = {}
        for ten, d in (("TR", kb.TRZ), ("KB", os.path.join(kb.CD, "zc"))):
            z = S.P.mo_hinh_z("cpu"); z.load_state_dict(torch.load(os.path.join(d, f"m_s0_f{f}.pt"), map_location="cpu", weights_only=True)); Z[ten] = z.eval()
        for i, (w, meta, fo, kind) in TB.items():
            if fo != f or i not in RR:
                continue
            P = np.asarray(RR[i]["P"], np.float32); x = S.doc_wav(w)
            mep = [int(round(e[k] / C.DT)) for e in meta.get("edits", []) if e.get("op") in ("ghep_thay", "ghep_chen") for k in ("start", "end")]
            am = [int(t) for t in S.P.dinh(P[:, 2]) if all(abs(int(t) - m) * C.DT >= 1.0 for m in mep) and all(abs(int(t) - m) * C.DT >= 1.0 for m in
                  [int(round(e.get("joint", -9) / C.DT)) for e in meta.get("edits", [])])]
            ts = mep + am
            if not ts:
                continue
            r = {k: S.tv_zf({"zf": [z]}, x, ts, seeds=(0,))[0] for k, z in Z.items()}
            for j, t in enumerate(ts):
                out.setdefault(meta["lang"], []).append((int(j < len(mep)), r["TR"][j], r["KB"][j], f))
    for lg, v in out.items():
        v = np.array(v, np.float64); ok = ~np.isnan(v[:, 1]) & ~np.isnan(v[:, 2]); v = v[ok]
        if len(np.unique(v[:, 0])) < 2:
            continue
        print(f"catlang_B {lg}: duong {int(v[:, 0].sum())} / am {int((v[:, 0] == 0).sum())}, folds {sorted(set(v[:, 3].astype(int)))}: "
              f"AUC TR s0 {roc_auc_score(v[:, 0], v[:, 1]):.3f}, KB s0 {roc_auc_score(v[:, 0], v[:, 2]):.3f}")


if __name__ == "__main__":
    main()
