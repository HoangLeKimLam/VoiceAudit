# -*- coding: utf-8 -*-
"""P5 · E3 «du lieu moi»: kenh khung giong may (ttsr) hoc nhu E1 (P5_CENTER: tru trung binh theo tep) + 3 bo moi cua P5:
  ttsmulti_vi / ttsmulti_en (24/11: 5 + 6 cong cu, loi ASR moi / loi chuan, QA hieu chinh) — CHI role=train vao hoc;
      role=heldout (vieneu, styletts2 = tap khoa) chi CHAM (diem OOF theo fold nguoi) de do cong cu chua thay;
  p5_vivos_that (1363 tep VIVOS that, gom ban goc cua moi host VIVOS) — mau am, giu khung nhieu hon (NEG_KEEP_VIVOS).
Dac trung bo moi: data_labels/realistic_v4/xlsr_frames_p5/<id>.npy (bo trich tu dung lai, k_feat tren Kaggle; khop .npy cua P0
sau khi tru trung binh theo tep). Fold = detect.person_fold (cung thuoc ghep_thu).
Ra: oof_e3.pkl {id: (T, 1)} cho MOI tep cu (ghep_thu) · oof_e3_moi.pkl cho tep cua 3 bo moi (ke ca heldout) · cung dinh dang E1.
  OMP_NUM_THREADS=4 nice -n 15 .venv/bin/python experts/P5/e3_moi/train.py   (roi lam_muot.py: experts/P5/e3_moi/lam_muot.py)"""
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
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from v6.boundary import detect as D  # noqa: E402
from v6.data import lockbox as LB  # noqa: E402
from v6.data.kiem_bo import dung_de_hoc  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1_sach"))
from train import frame_labels, is_tts_file  # noqa: E402  (experts/P5/e1_sach/train.py)

NEG_KEEP, NEG_KEEP_VIVOS = 0.04, 0.25
SEED = int(os.environ.get("P5_SEED", "0"))
# bien the tim nguyen nhan (24/11): P5_E3_NOFILE=1 bo may_ca_file khoi hoc khung · P5_E3_LANG=vi chi hoc bo moi tieng Viet
# · P5_TAG = hau to ten tep ra
NOFILE = os.environ.get("P5_E3_NOFILE") == "1"
LANG = os.environ.get("P5_E3_LANG", "")
TAG = os.environ.get("P5_TAG", "")
TIER_OFF = set(filter(None, os.environ.get("P5_E3_TIER_OFF", "").split(",")))   # vd ky: bo muc che giau nay khoi hoc
SRC_ON = set(filter(None, os.environ.get("P5_E3_SRC", "").split(",")))           # vd vivos: chi host nguon nay (bo moi may)
FR_P5 = os.path.join(D.V4, "xlsr_frames_p5")
NEW_SETS = ("ttsmulti_vi", "ttsmulti_en", "p5_vivos_that", "p5_ghep_that_doi")
SETS_ON = set(os.environ.get("P5_E3_SETS", ",".join(NEW_SETS)).split(","))   # bo moi duoc HOC
MASK_SIL = os.environ.get("P5_E3_MASK", "1") == "1"     # bo khung LANG (< -30 dB so voi p95 cua tep) khoi khung DUONG cua bo moi
SIL_DB = -30.0
# 25/11: E4 vu oan tren giong_cuc_bo (doi giong cuc bo = 02, P3) 6 -> 22 tep natvi. NEG_KEEP 0,04 chi giu 4 % khung am nen vung
# sua KHONG phai may (02 doi giong, 03 ghep that, nen...) gan nhu khong vao hoc. P5_E3_HARDNEG=1: giu MOI khung trong vung sua
# khong-phai-may (+-0,1 s) cua moi tep hoc (cu + moi) lam mau am cung.
HARDNEG = os.environ.get("P5_E3_HARDNEG") == "1"


def silent_frames(wav: str, T: int) -> np.ndarray:
    """True = khung 20 ms (cua so 25 ms, buoc 320 mau nhu wav2vec2) lang so voi phan vi 95 % nang luong tep."""
    import soundfile as sf
    y, sr = sf.read(wav, dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    hop, win = int(0.02 * sr), int(0.025 * sr)
    r = np.array([np.sqrt(np.mean(y[i * hop:i * hop + win] ** 2) + 1e-12) for i in range(T)])
    return 20 * np.log10(r / (np.percentile(r, 95) + 1e-12)) < SIL_DB


def center(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float32)
    return z - z.mean(0, keepdims=True)


def load_new() -> dict:
    out = {}
    for s in NEW_SETS:
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            if not dung_de_hoc(e) or not os.path.exists(os.path.join(FR_P5, e["id"] + ".npy")):
                continue
            tr = not (NOFILE and any(x.get("op") == "may_ca_file" for x in m.get("edits", []))) and \
                not (LANG and s.startswith("ttsmulti_") and not s.endswith(LANG)) and s in SETS_ON and \
                not (s.startswith("ttsmulti_") and (any(x.get("tier") in TIER_OFF for x in m.get("edits", [])) or
                                                    (SRC_ON and m.get("source") not in SRC_ON)))
            out[e["id"]] = {"set": s, "kind": e["kind"], "meta": m, "fold": D.person_fold(m), "train": tr,
                            "wav": os.path.normpath(os.path.join(D.V4, e["wav"]))}
    held = LB.heldout_engines()
    for i, it in out.items():         # chac chan: bat ky ten engine nao thuoc cong cu de danh -> chi cham
        if LB.heldout_role(it["meta"]) or set(LB.engines_of(it["meta"])) & held:
            it["train"] = False
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    items = D.load_items()
    new = load_new()
    ids = sorted(items)
    rng = np.random.default_rng(SEED)
    ntr = sum(v["train"] for v in new.values())
    print(f"cu {len(ids)} tep (may {sum(is_tts_file(items[i]['meta']) for i in ids)}) · moi {len(new)} (hoc {ntr}, chi cham "
          f"{len(new) - ntr}) {dict((s, sum(v['set'] == s for v in new.values())) for s in NEW_SETS)}", flush=True)
    Xs, Ys, Fs = [], [], []
    srcs = [(i, os.path.join(D.FR, i + ".npy"), items[i]["meta"], items[i]["fold"], NEG_KEEP) for i in ids] + \
           [(i, os.path.join(FR_P5, i + ".npy"), v["meta"], v["fold"], NEG_KEEP_VIVOS if v["set"] == "p5_vivos_that" else NEG_KEEP)
            for i, v in sorted(new.items()) if v["train"]]
    n_sil = n_hn = 0
    for n, (i, p, meta, fold, nk) in enumerate(srcs):
        z = center(np.load(p))
        y = frame_labels(meta, len(z))
        keep = (y > 0) | (rng.random(len(y)) < nk)
        if i in new and new[i]["set"] == "p5_ghep_that_doi":        # vung ghep LOI THAT: giu MOI khung (mau am cung)
            tt = (np.arange(len(y)) + 0.5) * D.DT
            for e in meta.get("edits", []):
                if e.get("start") is not None:
                    keep |= (tt >= e["start"] - 0.1) & (tt <= e["end"] + 0.1)
        if HARDNEG:
            tt = (np.arange(len(y)) + 0.5) * D.DT
            for e in meta.get("edits", []):
                if e.get("level2") != "03_chen_giong_may" and e.get("start") is not None and e.get("end") is not None:
                    r = (tt >= e["start"] - 0.1) & (tt <= e["end"] + 0.1) & (y == 0)
                    keep |= r
                    n_hn += int(r.sum())
        if MASK_SIL and i in new and y.any():
            sil = silent_frames(new[i]["wav"], len(z)) & (y > 0)
            keep &= ~sil
            n_sil += int(sil.sum())
        Xs.append(D.feats(z)[keep]); Ys.append(y[keep]); Fs.append(np.full(int(keep.sum()), fold, np.int8))
        if (n + 1) % 5000 == 0:
            print(f"  nap {n + 1}/{len(srcs)}  {time.time() - t0:.0f}s", flush=True)
    X, Y, F = np.vstack(Xs), np.concatenate(Ys), np.concatenate(Fs)
    del Xs
    print(f"khung hoc {len(Y)} (duong {int(Y.sum())}) · bo {n_sil} khung duong lang · am cung vung sua {n_hn}", flush=True)
    oof, oof_new = {}, {}
    for f in range(5):
        tr = F != f
        w = np.where(Y[tr] == 1, (Y[tr] == 0).sum() / max(1, (Y[tr] == 1).sum()) / 4, 1.0)
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED)
        m.fit(X[tr], Y[tr], sample_weight=w)
        for i in (i for i in ids if items[i]["fold"] == f):
            oof[i] = D.smooth(m.predict_proba(D.feats(center(np.load(os.path.join(D.FR, i + ".npy")))))[:, 1])[:, None].astype(np.float16)
        for i in (i for i, v in new.items() if v["fold"] == f):
            oof_new[i] = D.smooth(m.predict_proba(D.feats(center(np.load(os.path.join(FR_P5, i + ".npy")))))[:, 1])[:, None].astype(np.float16)
        print(f"  fold {f + 1}/5 xong  {time.time() - t0:.0f}s", flush=True)
    sfx = ("" if SEED == 0 else f"_s{SEED}") + TAG
    pickle.dump(oof, open(os.path.join(HERE, f"oof_e3{sfx}.pkl"), "wb"))
    pickle.dump(oof_new, open(os.path.join(HERE, f"oof_e3_moi{sfx}.pkl"), "wb"))
    print(f"xong {time.time() - t0:.0f}s -> {HERE}", flush=True)


if __name__ == "__main__":
    main()
