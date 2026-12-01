# -*- coding: utf-8 -*-
"""P5 · E6: kenh khung giong may tren dac trung XLS-R LOP 4 DAY DU 1024 chieu (Gustking, trich lai tren Kaggle k_l4,
data_labels/realistic_v4/xlsr_l4full_p5/<id>.npy float16 (T, 1024)). Chi 9014 tep co am thanh tai P5 (natvi/naten mau + 4 bo moi).
Ly do (25/11): phep do cap song sinh — lop 4 day du AUC vi 0,963 / en 0,955 vs dac trung dang dung (L12 PCA64) 0,860 / 0,897;
PCA128 lam mat tin hieu (0,914) -> giu du chieu, bo HGB, dung MLP nho (torch, CPU).
Mau: duong = khung giong may (bo khung lang cua bo moi); am = ngau nhien NEG_KEEP + MOI khung trong vung sua KHONG phai may
(+-0,1 s: doi giong 02, ghep that 03, cap song sinh...). Cong cu de danh (heldout) chi cham. 5 fold theo nguoi (detect.person_fold).
  OMP_NUM_THREADS=4 nice -n 15 taskset -c 0-3 .venv/bin/python experts/P5/e6_l4/train.py
Ra: oof_e6{TAG}.pkl {id: (T, 1) float16 xac suat tho, chua lam muot}."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from v6.boundary import detect as D  # noqa: E402
from v6.data import lockbox as LB  # noqa: E402
from v6.data.kiem_bo import dung_de_hoc  # noqa: E402

import importlib.util as _iu  # noqa: E402
_sp = _iu.spec_from_file_location("e1_train", os.path.join(os.path.dirname(HERE), "e1_sach", "train.py"))
_e1 = _iu.module_from_spec(_sp); _sp.loader.exec_module(_e1)
frame_labels = _e1.frame_labels

FR = os.path.join(D.V4, "xlsr_l4full_p5")
NEW_SETS = ("ttsmulti_vi", "ttsmulti_en", "p5_vivos_that", "p5_ghep_that_doi")
TTS = "03_chen_giong_may"
NEG_KEEP = float(os.environ.get("P5_E6_NEG", "0.12"))
EPOCHS = int(os.environ.get("P5_E6_EP", "4"))
TAG = os.environ.get("P5_TAG", "")
SEED = 0
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))


def silent(wav: str, T: int) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(wav, dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    hop, win = int(0.02 * sr), int(0.025 * sr)
    r = np.array([np.sqrt(np.mean(y[i * hop:i * hop + win] ** 2) + 1e-12) for i in range(T)])
    return 20 * np.log10(r / (np.percentile(r, 95) + 1e-12)) < -30.0


def load_z(i: str) -> np.ndarray:
    z = np.load(os.path.join(FR, i + ".npy")).astype(np.float32)
    z -= z.mean(0, keepdims=True)                                   # tru trung binh theo tep (khu kenh / nguoi)
    k = np.ones(5, np.float32) / 5                                  # trung binh truot 5 khung (100 ms)
    c = np.cumsum(np.pad(z, ((2, 2), (0, 0)), mode="edge"), 0)
    return (c[4:] - np.vstack([np.zeros((1, z.shape[1]), np.float32), c[:-5]]))[: len(z)] / 5 if len(z) >= 5 else z


def items() -> dict:
    out = {}
    old = D.load_items()
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            i = e["id"]
            if i in old and os.path.exists(os.path.join(FR, i + ".npy")):
                out[i] = {"set": "v6" + s, "meta": old[i]["meta"], "fold": old[i]["fold"], "train": True, "wav": None,
                          "lang": "en" if s == "naten" else "vi"}
    held = LB.heldout_engines()
    for s in NEW_SETS:
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            if not os.path.exists(os.path.join(FR, e["id"] + ".npy")):
                continue
            tr = dung_de_hoc(e) and not LB.heldout_role(m) and not (set(LB.engines_of(m)) & held)
            out[e["id"]] = {"set": s, "meta": m, "fold": D.person_fold(m), "train": tr,
                            "wav": os.path.normpath(os.path.join(D.V4, e["wav"])), "lang": m.get("lang", "vi")}
    return out


def main() -> None:
    t0 = time.time()
    it = items()
    rng = np.random.default_rng(SEED)
    ntr = sum(v["train"] for v in it.values())
    print(f"{len(it)} tep · hoc {ntr} · chi cham {len(it) - ntr}", flush=True)
    Xs, Ys, Fs = [], [], []
    for n, (i, v) in enumerate(sorted(it.items())):
        if not v["train"]:
            continue
        z = load_z(i)
        y = frame_labels(v["meta"], len(z))
        tt = (np.arange(len(y)) + 0.5) * D.DT
        keep = (y > 0) | (rng.random(len(y)) < NEG_KEEP)
        for e in v["meta"].get("edits", []):
            if e.get("level2") != TTS and e.get("start") is not None and e.get("end") is not None:
                keep |= (tt >= e["start"] - 0.1) & (tt <= e["end"] + 0.1) & (y == 0)
        if v["wav"] and y.any():
            keep &= ~(silent(v["wav"], len(z)) & (y > 0))
        Xs.append(z[keep].astype(np.float16)); Ys.append(y[keep]); Fs.append(np.full(int(keep.sum()), v["fold"], np.int8))
        if (n + 1) % 2000 == 0:
            print(f"  nap {n + 1}/{len(it)} {time.time() - t0:.0f}s", flush=True)
    X, Y, F = np.vstack(Xs), np.concatenate(Ys).astype(np.float32), np.concatenate(Fs)
    del Xs
    print(f"khung hoc {len(Y)} (duong {int(Y.sum())}) {time.time() - t0:.0f}s", flush=True)
    oof = {}
    for f in range(5):
        torch.manual_seed(SEED + f)
        tr = np.where(F != f)[0]
        mu = X[tr].astype(np.float32).mean(0); sd = X[tr].astype(np.float32).std(0) + 1e-4
        pw = float((Y[tr] == 0).sum() / max(1, (Y[tr] == 1).sum()) / 4)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
        mu_t, sd_t = torch.from_numpy(mu), torch.from_numpy(sd)
        for ep in range(EPOCHS):
            net.train(); perm = np.random.default_rng(SEED + 10 * f + ep).permutation(tr); tot = 0.0
            for b in range(0, len(perm), 2048):
                j = np.sort(perm[b:b + 2048])
                xb = (torch.from_numpy(X[j].astype(np.float32)) - mu_t) / sd_t
                loss = lossf(net(xb)[:, 0], torch.from_numpy(Y[j]))
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(j)
            print(f"  fold {f + 1} ep {ep + 1} loss {tot / len(perm):.4f} {time.time() - t0:.0f}s", flush=True)
        net.eval()
        with torch.inference_mode():
            for i in (i for i, v in it.items() if v["fold"] == f):
                p = torch.sigmoid(net((torch.from_numpy(load_z(i)) - mu_t) / sd_t))[:, 0].numpy()
                oof[i] = p[:, None].astype(np.float16)
    pickle.dump(oof, open(os.path.join(HERE, f"oof_e6{TAG}.pkl"), "wb"))
    json.dump({i: {k: v[k] for k in ("set", "fold", "train", "lang")} for i, v in it.items()},
              open(os.path.join(HERE, f"items_e6{TAG}.json"), "w"))
    print(f"xong {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
