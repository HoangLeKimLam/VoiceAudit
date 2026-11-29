# -*- coding: utf-8 -*-
"""k09 huong B: cham FT (ft2 / ft4v / ft4vs1, checkpoint co san, OOF theo fold nguoi noi) tren p4_catlang_A — ban chep chambo cua ft3.py
(khong sua ft3.py), GHI TEN RIENG experts/P4/oof/k09_suatay_ft_<tag>_f<F>_<bo>.pkl; roi `fu` dung fuse1' nhu ft3_ghep:
  CUDA_VISIBLE_DEVICES=k .venv/bin/python experts/P4/n1011/k09_suatay/ft_catA.py chambo --tag ft4v --fold 0 [--bo p4_catlang_A] [--gioi N]
  .venv/bin/python -m experts.P4.n1011.k09_suatay.ft_catA fu --tag ft4v      -> oof/k09_suatay_fu_<tag>_<bo>.pkl  {id: (T, 2)}"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pickle
import sys
import time

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
OOF = os.path.join(KHO, "experts", "P4", "oof")


def chambo(fold: int, tag: str, bos: list, gioi: int = 0) -> None:
    spec = importlib.util.spec_from_file_location("p4_ft3", os.path.join(KHO, "experts", "P4", "ft3.py"))   # ft3 dua v6 cua he thong P0 len dau sys.path
    F3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(F3)
    import numpy as np
    import soundfile as sf
    import torch
    FTM, D = F3.FTM, F3.D
    FTM.cap_gpu_memory()
    FTM.T.set_regions(2)
    sd = torch.load(os.path.join(FTM.CDIR, f"ft_{tag}_f{fold}.pt"), map_location="cpu", weights_only=True)
    model = FTM.FT(FTM.n_train_of(sd), FTM.T.N_CLS, FTM.rank_of(sd)).to(FTM.DEV).eval()
    assert not model.load_state_dict(sd, strict=False).unexpected_keys
    for bo in bos:
        recs = [r for r in json.load(open(os.path.join(KHO, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
                if not r["meta"].get("lockbox") and D.person_fold(r["meta"]) == fold]
        recs = recs[:gioi] if gioi else recs
        out, t0 = {}, time.time()
        for r in recs:
            wav, _ = sf.read(os.path.normpath(os.path.join(KHO, "data_labels", "realistic_v4", r["wav"])), dtype="float32")
            wav = wav.mean(1) if wav.ndim > 1 else wav
            with torch.no_grad():
                p = FTM.infer_file(model, wav)
            if p is not None and np.isfinite(p).all():
                out[r["id"]] = np.stack([D.smooth(p[:, c]) for c in range(1, FTM.T.N_CLS)], 1).astype(np.float16)
        pth = os.path.join(OOF, f"k09_suatay{'_thu' if gioi else ''}_ft_{tag}_f{fold}_{bo}.pkl")
        pickle.dump(out, open(pth, "wb"))
        print(f"{bo}: {len(out)}/{len(recs)} tep (fold {fold}, {tag}) -> {pth} ({time.time() - t0:.0f} s)", flush=True)


def fu(tag: str, bos: list, thu: bool = False) -> None:
    from experts.P4.ft3_ghep import ghep
    k = "k09_suatay" + ("_thu" if thu else "")
    for bo in bos:
        nap = lambda t: {i: v for f in range(5) if os.path.exists(p := os.path.join(OOF, f"{k}_ft_{t}_f{f}_{bo}.pkl"))   # noqa: E731
                         for i, v in pickle.load(open(p, "rb")).items()}
        fb, a2, a3 = pickle.load(open(os.path.join(OOF, f"fuse1_{bo}.pkl"), "rb")), nap("ft2"), nap(tag)
        o = {i: ghep(fb[i], a2[i], a3[i]) for i in a3 if i in a2 and i in fb}
        pickle.dump(o, open(os.path.join(OOF, f"{k}_fu_{tag}_{bo}.pkl"), "wb"))
        print(f"fu {tag} {bo}: {len(o)}/{len(fb)} tep")
        assert thu or len(o) == len(fb), "thieu diem FT o mot so tep"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["chambo", "fu"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--bo", nargs="+", default=["p4_catlang_A"])
    ap.add_argument("--gioi", type=int, default=0)
    a = ap.parse_args()
    chambo(a.fold, a.tag, a.bo, a.gioi) if a.buoc == "chambo" else fu(a.tag, a.bo, bool(a.gioi))
