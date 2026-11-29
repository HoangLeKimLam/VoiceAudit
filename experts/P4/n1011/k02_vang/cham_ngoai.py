# -*- coding: utf-8 -*-
"""k02_vang: cham MOI tep cua bo NGOAI (nguoi noi khong co trong tap hoc, vd ICSI) bang model FT fold 0 — ft3.chambo chi cham tep person_fold == fold,
ma ICSI khong co tep nao o fold 0. Ghi rieng (khong de tep ft_<tag>_f0_<bo>.pkl chuan):
  CUDA_VISIBLE_DEVICES=k .venv/bin/python experts/P4/n1011/k02_vang/cham_ngoai.py --tags ft4v k02vr --bo p4_that_ngoai_icsi
  -> experts/P4/cache/n1011_k02_vang/ft_<tag>_f0_<bo>_all.pkl  {id: (T, 6) float16} nhu chambo"""
import argparse
import json
import os
import pickle
import sys

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, os.path.join(KHO, "experts", "P4"))
import ft3 as F3  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

OUTD = os.path.join(KHO, "experts", "P4", "cache", "n1011_k02_vang")

if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--bo", default="p4_that_ngoai_icsi")
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    FTM = F3.FTM
    FTM.cap_gpu_memory(); FTM.T.set_regions(2)
    recs = [r for r in json.load(open(os.path.join(KHO, "data_labels", "v6", a.bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("lockbox")]
    recs = recs[:a.limit] if a.limit else recs
    os.makedirs(OUTD, exist_ok=True)
    for tag in a.tags:
        sd = torch.load(os.path.join(FTM.CDIR, f"ft_{tag}_f{a.fold}.pt"), map_location="cpu", weights_only=True)
        model = FTM.FT(FTM.n_train_of(sd), FTM.T.N_CLS, FTM.rank_of(sd)).to(FTM.DEV).eval()
        assert not model.load_state_dict(sd, strict=False).unexpected_keys
        out = {}
        for r in recs:
            w, _ = sf.read(os.path.normpath(os.path.join(KHO, "data_labels", "realistic_v4", r["wav"])), dtype="float32")
            w = w.mean(1) if w.ndim > 1 else w
            with torch.no_grad():
                p = FTM.infer_file(model, w)
            if p is not None and np.isfinite(p).all():
                out[r["id"]] = np.stack([F3.D.smooth(p[:, c]) for c in range(1, FTM.T.N_CLS)], 1).astype(np.float16)
        pth = os.path.join(OUTD, f"ft_{tag}_f{a.fold}_{a.bo}_all.pkl")
        pickle.dump(out, open(pth, "wb"))
        print(f"{tag}: {len(out)}/{len(recs)} tep -> {pth}", flush=True)
