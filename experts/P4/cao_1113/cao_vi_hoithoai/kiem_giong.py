# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: kiem «khac nguoi» bang ECAPA (speechbrain/spkrec-ecapa-voxceleb, CPU) — cosine giua nhung giong cua hai luot.
Dung o sinh_hoithoai: ghep chi nhan khi cos(luot A, luot cho B) < NGUONG; xoa ghi cos(luot bi xoa, luot lien truoc).
Hieu chinh NGUONG tren DataHive (luot THAT 2 kenh): cap luot cung kenh vs khac kenh (luot 1-6 s) -> meta/kiem_giong.json.
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/kiem_giong.py calib"""
import glob
import json
import os
import sys

import numpy as np

R = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, f"{R}/experts/P4/cao_1113/cao_vi_hoithoai/pydeps")
S = f"{R}/data/scrape/cao_vi_hoithoai"
SR = 16000
_M = []


def emb(x: np.ndarray) -> np.ndarray:
    if not _M:
        import torch
        torch.set_num_threads(1)
        from speechbrain.inference.speaker import EncoderClassifier
        p = glob.glob("/data/work/longvnm/local/VoiceAudit_dl/.cache/hf/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/*/")[0]
        _M.append(EncoderClassifier.from_hparams(source=p, savedir=f"{R}/experts/P4/cao_1113/cao_vi_hoithoai/sb_ecapa", run_opts={"device": "cpu"}))
    import torch
    with torch.no_grad():
        e = _M[0].encode_batch(torch.from_numpy(x[None].astype(np.float32)))[0, 0].numpy()
    return e / (np.linalg.norm(e) + 1e-9)


def cos_doan(x: np.ndarray, a: tuple, b: tuple) -> float:
    """cosine ECAPA giua doan a=(s, e) va b=(s, e) (giay) cua cung tep x."""
    return float(emb(x[int(a[0] * SR):int(a[1] * SR)]) @ emb(x[int(b[0] * SR):int(b[1] * SR)]))


def calib():
    import soundfile as sf
    rng = np.random.default_rng(0)
    same, diff = [], []
    for f in sorted(glob.glob(f"{S}/xu_ly/dh_*.that.json")):
        rid = os.path.basename(f)[:-10]
        x, _ = sf.read(f"{S}/wav/{rid}.wav", dtype="float32")
        T = [t for t in json.load(open(f))["turns"] if 1.0 <= t[2] - t[1] <= 6.0]
        by = {}
        for t in T:
            by.setdefault(t[0], []).append(t)
        ks = sorted(by)
        if len(ks) < 2:
            continue
        for _ in range(25):
            k = ks[int(rng.integers(2))]
            i, j = rng.choice(len(by[k]), 2, replace=False)
            same.append(cos_doan(x, by[k][i][1:], by[k][j][1:]))
            a, b = by[ks[0]][int(rng.integers(len(by[ks[0]])))], by[ks[1]][int(rng.integers(len(by[ks[1]])))]
            diff.append(cos_doan(x, a[1:], b[1:]))
        print(rid, f"cung {np.mean(same[-25:]):.3f} khac {np.mean(diff[-25:]):.3f}", flush=True)
    same, diff = np.array(same), np.array(diff)
    res = {"n_cung": len(same), "n_khac": len(diff), "cung_p05": float(np.percentile(same, 5)), "cung_p10": float(np.percentile(same, 10)),
           "khac_p50": float(np.median(diff)), "khac_p90": float(np.percentile(diff, 90)), "khac_p95": float(np.percentile(diff, 95))}
    for thr in (0.3, 0.35, 0.4, 0.45, 0.5):
        res[f"thr{thr}"] = {"khac_qua": float((diff < thr).mean()), "cung_lot": float((same < thr).mean())}
    print(res)
    json.dump(res, open(f"{S}/meta/kiem_giong.json", "w"), indent=1)


if __name__ == "__main__":
    calib()
