# -*- coding: utf-8 -*-
"""P4 - FT-3r pilot (h08 §7, lanes/P4/MOC_TRUNG_GIAN.md): LOP BOC MONG quanh v6/boundary/ft.py cua P0 (ban CHI DOC xuat tu lane/p1 ra
VoiceAudit_dl/he_thong_p1) — khong sua ma P0. Them:
  (1) FT3_THEM=<bo1,bo2>: bo HOC THEM (data_labels/v6/<bo>/manifest.json, vd p4_hoc_ft3) — chi vao tap hoc (fold != F), KHONG BAO GIO vao tap cham;
  (2) lenh `chambo`: cham cac bo cua P4 tren dung nguoi noi thuoc fold F (OOF) -> experts/P4/oof/ft_<tag>_f<F>_<bo>.pkl  (T, 6) float16 nhu fuse1.
Chay nhu SCRIPT (khong `-m experts...`) de goi `v6` cua he thong, khong lan voi `v6` cua kho:
  FT_MEM_FRAC=0.45 [FT3_THEM=p4_hoc_ft3] CUDA_VISIBLE_DEVICES=k .venv/bin/python experts/P4/ft3.py train --fold 0 --tag ft3b --layers 6 --rank 0 --epochs 8 --lr 3e-5
  ... experts/P4/ft3.py eval   --fold 0 --tag ft3b                 -> .tmp_v6/cache/boundary_oof_ft3b_f0.pkl (natvi / naten fold 0 cfg goc + chain / benign / amilong)
  ... experts/P4/ft3.py chambo --fold 0 --tag ft3b --bo p4_catlang_B p4_xoakhop_mophong ...
  ... experts/P4/ft3.py selftest"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

HT = os.environ.get("P4_HE_THONG", "/data/work/longvnm/local/VoiceAudit_dl/he_thong_p1")
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HT)
for k in [k for k in sys.modules if k == "v6" or k.startswith("v6.")]:
    del sys.modules[k]

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from v6.boundary import detect as D  # noqa: E402
from v6.boundary import ft as FTM  # noqa: E402

THEM = [s for s in os.environ.get("FT3_THEM", "").split(",") if s]
_light, _setup = FTM.light_items, FTM.setup
OFF = int(os.environ.get("FT3_SEED", "0"))                               # ft.py co dinh seed 100 + fold -> cong them OFF (thanh vien ensemble)
if OFF:
    import torch  # noqa: E402
    _ms, _dr = torch.manual_seed, np.random.default_rng
    torch.manual_seed = lambda s: _ms(s + OFF)
    np.random.default_rng = lambda s=None: _dr(None if s is None else s + OFF)


def light_items() -> dict:
    items = _light()
    for s in THEM:
        for e in json.load(open(os.path.join(KHO, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            if e.get("wav") and not m.get("lockbox"):
                items[e["id"]] = {"set": "v6x_" + s, "kind": e["kind"], "cfg": "goc", "fold": D.person_fold(m), "real": not m.get("level2"),
                                  "wav": os.path.normpath(os.path.join(KHO, "data_labels", "realistic_v4", e["wav"])),
                                  "meta": {k: m[k] for k in FTM.KEEP_META if k in m}}
    return items


def setup(fold: int, limit: int = 0) -> tuple:
    items, wp, tr, te, extra = _setup(fold, limit)
    te = [i for i in te if not items[i]["set"].startswith("v6x_")]      # bo hoc them: CHI hoc
    n_them = sum(items[i]["set"].startswith("v6x_") for i in tr)
    print(f"ft3: hoc them {THEM or '-'}: {n_them} tep vao tap hoc (fold != {fold}); tap cham {len(te)} tep", flush=True)
    return items, wp, tr, te, extra


FTM.light_items, FTM.setup = light_items, setup


def chambo(fold: int, tag: str, bos: list) -> None:
    import torch
    sys.stdout.reconfigure(encoding="utf-8")
    FTM.cap_gpu_memory()
    FTM.T.set_regions(2)                                                  # 7 lop nhu luc hoc (setup() goi; chambo khong qua setup)
    sd = torch.load(os.path.join(FTM.CDIR, f"ft_{tag}_f{fold}.pt"), map_location="cpu", weights_only=True)
    model = FTM.FT(FTM.n_train_of(sd), FTM.T.N_CLS, FTM.rank_of(sd)).to(FTM.DEV).eval()
    assert not model.load_state_dict(sd, strict=False).unexpected_keys
    for bo in bos:
        recs = [r for r in json.load(open(os.path.join(KHO, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
                if not r["meta"].get("lockbox") and D.person_fold(r["meta"]) == fold]
        out, t0 = {}, time.time()
        for r in recs:
            wav, _ = sf.read(os.path.normpath(os.path.join(KHO, "data_labels", "realistic_v4", r["wav"])), dtype="float32")
            wav = wav.mean(1) if wav.ndim > 1 else wav
            with torch.no_grad():
                p = FTM.infer_file(model, wav)
            if p is not None and np.isfinite(p).all():
                out[r["id"]] = np.stack([D.smooth(p[:, c]) for c in range(1, FTM.T.N_CLS)], 1).astype(np.float16)
        pth = os.path.join(KHO, "experts", "P4", "oof", f"ft_{tag}_f{fold}_{bo}.pkl")
        pickle.dump(out, open(pth, "wb"))
        print(f"{bo}: {len(out)}/{len(recs)} tep (fold {fold}) -> {pth} ({time.time() - t0:.0f} s)", flush=True)


def selftest() -> None:
    os.environ.setdefault("FT3_THEM", "")
    global THEM
    THEM = ["p4_catlang_A"]
    items = light_items()
    them = [i for i, it in items.items() if it["set"] == "v6x_p4_catlang_A"]
    assert them and all(os.path.exists(items[i]["wav"]) for i in them[:5]), len(them)
    _, _, tr, te, _ = setup(0)
    assert not any(i in te for i in them) and any(i in tr for i in them)
    print(f"ft3 selftest dat ({len(them)} tep them, {sum(i in tr for i in them)} vao hoc fold != 0, 0 vao cham)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    elif sys.argv[1:2] == ["chambo"]:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("step"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--tag", required=True)
        ap.add_argument("--bo", nargs="+", required=True)
        a = ap.parse_args()
        chambo(a.fold, a.tag, a.bo)
    else:
        sys.argv[0] = "ft"                                               # chay main cua ft.py trong CHINH module FTM (ham da va)
        src = open(FTM.__file__, encoding="utf-8").read()
        main = src[src.index('if __name__ == "__main__":'):].replace('if __name__ == "__main__":', "if True:")
        exec(compile(main, FTM.__file__, "exec"), FTM.__dict__)
