# -*- coding: utf-8 -*-
"""k10_nguong (11/11) — cham MOI tep THAT cua bo tep that vi khong dung de hoc bang mo hinh FT fold F (bo nay khong vao tap hoc FT nao,
nen fold nao cung ngoai mau; ft3.py chambo chi cham nguoi noi fold F va fold 0 cua cac bo nay rong). GPU.
  CUDA_VISIBLE_DEVICES=k .venv/bin/python experts/P4/n1011/k10_nguong/cham_ngoai.py --tag k10ft4vy --fold 0 --bo p4_that_ngoai_yodas2 ...
  -> experts/P4/cache/n1011_k10_nguong/ngoai_<tag>_f<F>_<bo>.pkl  {id: (T, 6) float16}"""
import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # experts/P4
import ft3 as F3  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

FTM, D, KHO = F3.FTM, F3.D, F3.KHO
OUT = os.path.join(KHO, "experts", "P4", "cache", "n1011_k10_nguong")


def main() -> None:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--bo", nargs="+", required=True)
    a = ap.parse_args()
    FTM.cap_gpu_memory()
    FTM.T.set_regions(2)
    sd = torch.load(os.path.join(FTM.CDIR, f"ft_{a.tag}_f{a.fold}.pt"), map_location="cpu", weights_only=True)
    model = FTM.FT(FTM.n_train_of(sd), FTM.T.N_CLS, FTM.rank_of(sd)).to(FTM.DEV).eval()
    assert not model.load_state_dict(sd, strict=False).unexpected_keys
    os.makedirs(OUT, exist_ok=True)
    for bo in a.bo:
        recs = [r for r in json.load(open(os.path.join(KHO, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
                if not r["meta"].get("lockbox") and not r["meta"].get("level2")]
        out, t0 = {}, time.time()
        for r in recs:
            wav, _ = sf.read(os.path.normpath(os.path.join(KHO, "data_labels", "realistic_v4", r["wav"])), dtype="float32")
            wav = wav.mean(1) if wav.ndim > 1 else wav
            with torch.no_grad():
                p = FTM.infer_file(model, wav)
            if p is not None and np.isfinite(p).all():
                out[r["id"]] = np.stack([D.smooth(p[:, c]) for c in range(1, FTM.T.N_CLS)], 1).astype(np.float16)
        pth = os.path.join(OUT, f"ngoai_{a.tag}_f{a.fold}_{bo}.pkl")
        pickle.dump(out, open(pth, "wb"))
        print(f"{bo}: {len(out)}/{len(recs)} tep that -> {pth} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
