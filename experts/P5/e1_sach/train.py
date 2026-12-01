# -*- coding: utf-8 -*-
"""P5 · E1 «hoc lai sach»: kenh khung giong_may (ttsr) + dau ca tep tts_file (ttsf), KHONG co 554 tep trai chinh sach.

Muc dich: kiem gia thuyet vu oan kenh VSS (vss:nguyenkhangofficial, fold 0) la do mo hinh baseline da hoc 209 tep nhai kenh do.
Du lieu: v6.boundary.detect.load_items (da bo chinh_sach / tam_loai / lockbox) -> 266 tep giong may (vox + VIVOS), 53 nguoi.
Fold: detect.person_fold (= fold ma ghep_thu / fuse9.Ctx9 dung) -> diem OOF dung thuoc.
  khung: dac trung detect.feats (192) -> HGB nhi phan (khung trong doan 03_chen_giong_may = 1; tep may_ca_file: moi khung = 1)
  dau  : (a) HGB tren vector gop XLS-R 6144 · (b) trung binh diem khung top-50 %
Ra (hop dong H3): oof_e1.pkl {id: (T, 1) float16} · heads_e1.pkl {"ids", "P": (N, 2)} cot 0 = (a), cot 1 = (b)
  python experts/P5/e1_sach/train.py            (hat giong 0 -> oof_e1.pkl, heads_e1.pkl)
  P5_SEED=1 python experts/P5/e1_sach/train.py  (hat giong khac -> oof_e1_s1.pkl, heads_e1_s1.pkl)
  P5_CENTER=1 ...  (23/11: tru trung binh TUNG TEP cua z truoc feats -> hau to _tam; z - mean(z) trung khop giua bo trich
                    cua P0 va bo tu dung lai cua P5 — chi lech nhau mot vector hang so moi tep)"""
from __future__ import annotations

import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from v6.boundary import detect as D  # noqa: E402

TTS = "03_chen_giong_may"
NEG_KEEP = 0.04
SEED = int(os.environ.get("P5_SEED", "0"))
CENTER = os.environ.get("P5_CENTER", "0") == "1"
SUF = ("" if SEED == 0 else f"_s{SEED}") + ("_tam" if CENTER else "")
POOL = os.path.join(D.V4, "xlsr_pooled")


def load_z(i: str) -> np.ndarray:
    z = np.load(os.path.join(D.FR, i + ".npy"))
    if CENTER:
        z = z.astype(np.float32)
        z = z - z.mean(0, keepdims=True)
    return z


def is_tts_file(meta: dict) -> bool:
    return TTS in (meta.get("level2") or []) or any(e.get("level2") == TTS for e in meta.get("edits", []))


def frame_labels(meta: dict, T: int) -> np.ndarray:
    y = np.zeros(T, np.int8)
    t = (np.arange(T) + 0.5) * D.DT
    for e in meta.get("edits", []):
        if e.get("level2") != TTS:
            continue
        if e.get("kind") == "global" or e.get("start") is None:
            y[:] = 1
        else:
            y[(t >= e["start"]) & (t <= e["end"])] = 1
    if not y.any() and is_tts_file(meta):          # tep giong may khong co moc -> ca tep
        y[:] = 1
    return y


def head_b(p: np.ndarray) -> float:
    s = np.sort(p)[::-1]
    return float(s[: max(1, len(s) // 2)].mean())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    items = D.load_items()
    ids = sorted(items)
    rng = np.random.default_rng(SEED)
    print(f"{len(ids)} tep · giong may {sum(is_tts_file(items[i]['meta']) for i in ids)}", flush=True)
    Xs, Ys, Fs, Ps, Hy, Hf, Hid = [], [], [], [], [], [], []
    for n, i in enumerate(ids):
        z = load_z(i)
        y = frame_labels(items[i]["meta"], len(z))
        keep = (y > 0) | (rng.random(len(y)) < NEG_KEEP)
        Xs.append(D.feats(z)[keep]); Ys.append(y[keep]); Fs.append(np.full(int(keep.sum()), items[i]["fold"], np.int8))
        pp = os.path.join(POOL, i + ".npy")
        if os.path.exists(pp):
            Ps.append(np.load(pp).astype(np.float32)); Hid.append(i); Hf.append(items[i]["fold"])
            Hy.append(int(is_tts_file(items[i]["meta"]) and y.mean() > 0.5))      # dau ca tep: duong = phan lon tep la may
        if (n + 1) % 5000 == 0:
            print(f"  nap {n + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    X, Y, F = np.vstack(Xs), np.concatenate(Ys), np.concatenate(Fs)
    P, Hy, Hf = np.vstack(Ps), np.array(Hy), np.array(Hf)
    del Xs
    print(f"khung hoc {len(Y)} (duong {int(Y.sum())}) · dau {len(Hy)} tep (duong {int(Hy.sum())})", flush=True)
    oof, head_a, head_bv = {}, {}, {}
    for f in range(5):
        tr = F != f
        w = np.where(Y[tr] == 1, (Y[tr] == 0).sum() / max(1, (Y[tr] == 1).sum()) / 4, 1.0)   # duong nang gap ~ (am/duong)/4
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED)
        m.fit(X[tr], Y[tr], sample_weight=w)
        hm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, l2_regularization=1.0, random_state=SEED, class_weight="balanced")
        hm.fit(P[Hf != f], Hy[Hf != f])
        te = [i for i in ids if items[i]["fold"] == f]
        for i in te:
            p = D.smooth(m.predict_proba(D.feats(load_z(i)))[:, 1])
            oof[i] = p[:, None].astype(np.float16)
            head_bv[i] = head_b(p)
        for k in np.where(Hf == f)[0]:
            head_a[Hid[k]] = float(hm.predict_proba(P[k:k + 1])[0, 1])
        print(f"  fold {f + 1}/5 xong ({len(te)} tep)  {time.time() - t0:.0f}s", flush=True)
    pickle.dump(oof, open(os.path.join(HERE, f"oof_e1{SUF}.pkl"), "wb"))
    hid = sorted(set(head_a) & set(head_bv))
    pickle.dump({"ids": hid, "P": np.array([[head_a[i], head_bv[i]] for i in hid], np.float32)}, open(os.path.join(HERE, f"heads_e1{SUF}.pkl"), "wb"))
    print(f"xong {time.time() - t0:.0f}s -> {HERE}", flush=True)


if __name__ == "__main__":
    main()
