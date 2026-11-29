# -*- coding: utf-8 -*-
"""k08_tepdai - ban chep ft3.chambo (khong sua ft3.py) nhung GHI VAO THU MUC RIENG (ft3.chambo ghi cung experts/P4/oof/ft_<tag>_f<k>_<bo>.pkl).
  .venv/bin/python experts/P4/n1011/k08_tepdai/chambo_k08.py --tag ft4v --fold 0 --bo p4_hoc_tepdai_vi --out experts/P4/cache/n1011_k08_tepdai/oof
  [--max N]  (smoke: chi N tep dau cua fold)"""
import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import ft3 as F3  # noqa: E402  (ft3 tu dat sys.path he_thong_p1 + nap lai v6, nhu khi chay ft3.py)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402


def chambo_to(fold: int, tag: str, bo: str, out_dir: str, nmax: int = 0) -> str:
    import torch
    FTM, D = F3.FTM, F3.D
    FTM.cap_gpu_memory()
    FTM.T.set_regions(2)
    sd = torch.load(os.path.join(FTM.CDIR, f"ft_{tag}_f{fold}.pt"), map_location="cpu", weights_only=True)
    model = FTM.FT(FTM.n_train_of(sd), FTM.T.N_CLS, FTM.rank_of(sd)).to(FTM.DEV).eval()
    assert not model.load_state_dict(sd, strict=False).unexpected_keys
    recs = [r for r in json.load(open(os.path.join(F3.KHO, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
            if not r["meta"].get("lockbox") and D.person_fold(r["meta"]) == fold]
    recs = recs[:nmax] if nmax else recs
    out, t0 = {}, time.time()
    for r in recs:
        wav, _ = sf.read(os.path.normpath(os.path.join(F3.KHO, "data_labels", "realistic_v4", r["wav"])), dtype="float32")
        wav = wav.mean(1) if wav.ndim > 1 else wav
        with torch.no_grad():
            p = FTM.infer_file(model, wav)
        if p is not None and np.isfinite(p).all():
            out[r["id"]] = np.stack([D.smooth(p[:, c]) for c in range(1, FTM.T.N_CLS)], 1).astype(np.float16)
    os.makedirs(out_dir, exist_ok=True)
    pth = os.path.join(out_dir, f"ft_{tag}_f{fold}_{bo}.pkl")
    pickle.dump(out, open(pth + ".tmp", "wb")); os.replace(pth + ".tmp", pth)
    print(f"{bo}: {len(out)}/{len(recs)} tep (fold {fold}, {tag}) -> {pth} ({time.time() - t0:.0f} s)", flush=True)
    return pth


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--bo", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    chambo_to(a.fold, a.tag, a.bo, a.out, a.max)
