# -*- coding: utf-8 -*-
"""P5 · SOAT TRUNG NGUOI giua cac kho (01/12). natvi lay nguoi tu Vietnam-Celeb ('celeb:'), du lieu hoc lay tu VoxVietnam ('vox:'),
VIVOS, LibriSpeech, AMI, EdAcc, VoxPopuli... Cung mot nguoi that co the mang hai ma khac nhau -> roi vao hai fold khac nhau -> ro.
Cach do: x-vector WavLM-base-plus-sv (MIT) tren <= 3 tep THAT (khong giong may, uu tien khong sua) moi nguoi, trung binh, cosine.
Ra: trung_nguoi.json {"cap": [[p1, p2, cos, fold1, fold2], ...]} (cos >= NGUONG, khac ma) + bang tom tat.
  python experts/P5/phan_tich/trung_nguoi.py [nguong=0.86]"""
from __future__ import annotations

import collections
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
WAV = os.environ.get("P5_WAV", os.path.join(os.path.dirname(BASE), "kaggle", "e7_stage", "wav"))


def nguoi(v: dict) -> str | None:
    m = v["meta"]
    if v["set"] == "v4" and str(m.get("speaker") or "").startswith("VIVOS"):
        return "vivos:" + m["speaker"]
    return m.get("person")


def main() -> None:
    import soundfile as sf
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector
    nguong = float(sys.argv[1]) if len(sys.argv) > 1 else 0.86
    os.environ.setdefault("P5_E6_FR", "xlsr_l4full_p5,xlsr300_l12")
    sp = importlib.util.spec_from_file_location("t", os.path.join(os.path.dirname(HERE), "e6_l4", "train.py"))
    M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
    it = M.items()
    ung = collections.defaultdict(list)
    for i, v in it.items():
        p = nguoi(v)
        if not p or M._e1.is_tts_file(v["meta"]) or not os.path.exists(os.path.join(WAV, i + ".flac")):
            continue
        ung[p].append((len(v["meta"].get("edits") or []), i, v["fold"], v["set"]))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    net = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()
    E, P, F, S = [], [], [], []
    for k, (p, L) in enumerate(sorted(ung.items())):
        L.sort()
        vs = []
        for _, i, f, s in L[:3]:
            y, sr = sf.read(os.path.join(WAV, i + ".flac"), dtype="float32")
            y = y.mean(1) if y.ndim > 1 else y
            if len(y) > 8 * sr:
                c = len(y) // 2; y = y[c - 4 * sr:c + 4 * sr]
            with torch.inference_mode():
                x = fe(y, sampling_rate=16000, return_tensors="pt")
                e = net(**x).embeddings[0]
            vs.append(torch.nn.functional.normalize(e, dim=-1).numpy())
        e = np.mean(vs, 0); E.append(e / np.linalg.norm(e)); P.append(p); F.append(L[0][2]); S.append(L[0][3])
        if (k + 1) % 50 == 0:
            print(k + 1, "/", len(ung), flush=True)
    E = np.stack(E); C = E @ E.T
    cap = []
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            if C[a, b] >= nguong:
                cap.append([P[a], P[b], round(float(C[a, b]), 3), int(F[a]), int(F[b]), S[a], S[b]])
    cap.sort(key=lambda r: -r[2])
    np.savez(os.path.join(HERE, "trung_nguoi_emb.npz"), E=E, P=np.array(P), F=np.array(F))
    json.dump({"nguong": nguong, "so_nguoi": len(P), "cap": cap}, open(os.path.join(HERE, "trung_nguoi.json"), "w"), ensure_ascii=False, indent=0)
    kn = collections.Counter((r[0].split(":")[0], r[1].split(":")[0], r[3] != r[4]) for r in cap)
    print(f"nguoi {len(P)} · cap cos >= {nguong}: {len(cap)} · khac fold: {sum(r[3] != r[4] for r in cap)}")
    for k, n in kn.most_common():
        print("  ", k, n)
    for r in cap[:25]:
        print("  ", r)
    # phan bo cos de chon nguong: lang gieng gan nhat moi nguoi
    np.fill_diagonal(C, -1); nn = C.max(1)
    print("cos lang gieng gan nhat: q50 %.3f q90 %.3f q99 %.3f max %.3f" % tuple(np.quantile(nn, [.5, .9, .99, 1])))


if __name__ == "__main__":
    main()
