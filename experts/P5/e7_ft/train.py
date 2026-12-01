# -*- coding: utf-8 -*-
"""P5 · E7: TINH CHINH XLS-R (Gustking) 4 lop dau + dau khung (MLP) cho kenh giong may — hoc DAU VET MAY truc tiep tu song am
thay vi dac trung dong bang (E6). Ly do (27/11): E6 lop 4 dong bang bat cong cu da hoc 0,73-0,84 nhung chua thay chi 0,14-0,28.
Mo hinh: feature encoder CNN DONG BANG, 5 lop transformer (lay hidden_states[4] = dau ra lop 4, truoc layer_norm cuoi), tru
trung binh theo doan cat (nhu E6 tru theo tep), MLP 1024 -> 256 -> 1. fp16 (autocast), AdamW (SSL 2e-5, dau 1e-3).
Du lieu = cung bo hoc E6 (experts/P5/e6_l4/train.py: items(), cong cu de danh chi cham). Cat ngau nhien CROP_S s:
  40 % quanh vung may · 30 % quanh vung sua KHONG phai may (am cung) · 30 % ngau nhien.
Ban dau (tiet kiem GPU): MOT fold — hoc fold != VAL_FOLD, cham MOI tep fold VAL_FOLD + moi tep chi cham (de danh, P5_E6_CHI_CHAM).
  CUDA_VISIBLE_DEVICES=1 .venv_gpu/bin/python experts/P5/e7_ft/train.py
Ra: oof_e7{TAG}.pkl {id: (T, 1) float16} cho tep duoc cham; items_e7{TAG}.json; ckpt_e7{TAG}.pt."""
from __future__ import annotations

import importlib.util as iu
import json
import os
import pickle
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

_sp = iu.spec_from_file_location("e6_train", os.path.join(os.path.dirname(HERE), "e6_l4", "train.py"))
E6 = iu.module_from_spec(_sp); _sp.loader.exec_module(E6)
from v6.boundary import detect as D  # noqa: E402

NAME = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
LAYER = 4
SR = 16000
CROP_S = float(os.environ.get("P5_E7_CROP", "4.0"))
BATCH = int(os.environ.get("P5_E7_BS", "16"))
EPOCHS = int(os.environ.get("P5_E7_EP", "4"))
VAL_FOLD = int(os.environ.get("P5_E7_FOLD", "0"))
TAG = os.environ.get("P5_TAG", "")
TTS = "03_chen_giong_may"
DEV = "cuda"


def wav_index(it: dict) -> dict:
    """id -> duong wav cho moi tep (kho chung theo manifest / v4 theo kind; bo moi co san trong item)."""
    W = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            W[e["id"]] = os.path.normpath(os.path.join(BASE, "data_labels", "v6", e["wav"]))
    for r in pickle.load(open(os.path.join(D.V4, "features_v4.pkl"), "rb")).values():
        W[r["id"]] = os.path.join(D.V4, r["kind"], r["id"] + ".wav")
    for i, v in it.items():
        if v.get("wav"):
            W[i] = v["wav"]
    return W


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Wav2Vec2Model
        m = Wav2Vec2Model.from_pretrained(NAME)
        m.encoder.layers = m.encoder.layers[:LAYER + 1]
        m.feature_extractor._freeze_parameters()
        m.config.mask_time_prob = 0.0
        self.ssl = m
        self.head = torch.nn.Sequential(torch.nn.Linear(1024, 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x (B, N) da chuan hoa (do_normalize)
        h = self.ssl(x, output_hidden_states=True).hidden_states[LAYER]
        h = h - h.mean(1, keepdim=True)
        return self.head(h)[..., 0]                             # (B, T) logit


def norm(y: np.ndarray) -> np.ndarray:
    return (y - y.mean()) / (y.std() + 1e-7)                    # nhu feature extractor (do_normalize)


def n_frames(n: int) -> int:
    for k, s in ((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)):
        n = (n - k) // s + 1
    return n


def regions(meta: dict) -> tuple[list, list]:
    pos, neg = [], []
    for e in meta.get("edits", []):
        if e.get("start") is None or e.get("end") is None:
            continue
        (pos if e.get("level2") == TTS else neg).append((float(e["start"]), float(e["end"])))
    return pos, neg


def crop(path: str, meta: dict, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    info = sf.info(path)
    dur = info.frames / SR
    L = min(CROP_S, dur)
    pos, neg = regions(meta)
    r = rng.random()
    if pos and r < 0.4:
        a, b = rng.choice(pos); c = rng.uniform(a, b)
    elif neg and r < 0.7:
        a, b = rng.choice(neg); c = rng.uniform(a, b)
    else:
        c = rng.uniform(0, dur)
    s = min(max(0.0, c - L / 2 + rng.uniform(-L / 4, L / 4)), max(0.0, dur - L))
    y, _ = sf.read(path, start=int(s * SR), frames=int(L * SR), dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    T = n_frames(len(y))
    yl = E6.frame_labels(meta, int(np.ceil((s + L) / D.DT)) + 2)
    f0 = int(round(s / D.DT))
    lab = yl[f0:f0 + T]
    if len(lab) < T:
        lab = np.pad(lab, (0, T - len(lab)))
    return y, lab.astype(np.float32)


def batch_of(items: list, W: dict, rng: random.Random):
    ys, ls = zip(*(crop(W[i], m, rng) for i, m in items))
    n = max(len(y) for y in ys); T = n_frames(n)
    X = np.zeros((len(ys), n), np.float32); Y = np.zeros((len(ys), T), np.float32); M = np.zeros((len(ys), T), np.float32)
    for k, (y, l) in enumerate(zip(ys, ls)):
        X[k, :len(y)] = norm(y); t = min(T, len(l), n_frames(len(y))); Y[k, :t] = l[:t]; M[k, :t] = 1
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)


@torch.no_grad()
def score(net: Net, path: str) -> np.ndarray:
    y, _ = sf.read(path, dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    with torch.autocast("cuda", dtype=torch.float16):
        p = torch.sigmoid(net(torch.from_numpy(norm(y))[None].to(DEV)))[0].float().cpu().numpy()
    return p


def main() -> None:
    t0 = time.time()
    torch.manual_seed(0); rng = random.Random(0)
    it = E6.items()
    W = wav_index(it)
    miss = [i for i in it if i not in W or not os.path.exists(W[i])]
    it = {i: v for i, v in it.items() if i not in miss}
    tr = [(i, v["meta"]) for i, v in sorted(it.items()) if v["train"] and v["fold"] != VAL_FOLD]
    te = [i for i, v in sorted(it.items()) if v["fold"] == VAL_FOLD or not v["train"]]
    npos = sum(bool(regions(m)[0]) or bool(E6.frame_labels(m, 5).any()) for _, m in tr)
    print(f"{len(it)} tep (thieu wav {len(miss)}) · hoc {len(tr)} (co may {npos}) · cham {len(te)}", flush=True)
    net = Net().to(DEV)
    ssl_p = [p for p in net.ssl.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": ssl_p, "lr": 2e-5}, {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    steps = EPOCHS * (len(tr) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-5, 1e-3], total_steps=steps, pct_start=0.1)
    # lay mau: tep co may duoc boc gap 3 (mau duong it hon nhieu)
    wts = [3.0 if (regions(m)[0] or E6.frame_labels(m, 5).any()) else 1.0 for _, m in tr]
    step = 0
    for ep in range(EPOCHS):
        net.train(); tot = 0.0
        for b in range(len(tr) // BATCH):
            items = rng.choices(tr, weights=wts, k=BATCH)
            X, Y, M = batch_of(items, W, rng)
            X, Y, M = X.to(DEV), Y.to(DEV), M.to(DEV)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = net(X)
            T = min(lg.shape[1], Y.shape[1])
            lg, Y, M = lg[:, :T].float(), Y[:, :T], M[:, :T]
            pw = ((1 - Y) * M).sum() / ((Y * M).sum() + 1) / 4
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(lg, Y, pos_weight=pw.clamp(1, 50), reduction="none") * M).sum() / M.sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            tot += float(loss)
            if (b + 1) % 200 == 0:
                print(f"  ep {ep + 1} buoc {b + 1}/{len(tr) // BATCH} loss {tot / (b + 1):.4f} {time.time() - t0:.0f}s", flush=True)
        torch.save({"head": net.head.state_dict(), "ssl": net.ssl.state_dict()}, os.path.join(HERE, f"ckpt_e7{TAG}.pt"))
        print(f"ep {ep + 1} xong loss {tot / max(1, len(tr) // BATCH):.4f} {time.time() - t0:.0f}s", flush=True)
    net.eval()
    oof = {}
    for k, i in enumerate(te):
        try:
            oof[i] = score(net, W[i])[:, None].astype(np.float16)
        except Exception as e:  # noqa: BLE001
            print("  loi cham", i, repr(e)[:120])
        if (k + 1) % 2000 == 0:
            print(f"  cham {k + 1}/{len(te)} {time.time() - t0:.0f}s", flush=True)
    pickle.dump(oof, open(os.path.join(HERE, f"oof_e7{TAG}.pkl"), "wb"))
    json.dump({i: {k: v[k] for k in ("set", "fold", "train", "lang")} for i, v in it.items() if i in oof},
              open(os.path.join(HERE, f"items_e7{TAG}.json"), "w"))
    print(f"xong {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
