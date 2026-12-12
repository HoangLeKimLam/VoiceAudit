# -*- coding: utf-8 -*-
"""P5 · 05/12: trich bo ma hoa openai/whisper-base (da ngu, vi + en) lop 4 va lop 6 (cuoi, sau layer_norm) (T, 512) float16, 50 khung/s
(= luoi 20 ms cua E6) cho MOI tep trong vu tru hoc / cham cua E6 (items() + p5_sua02b). Khuc 30 s co dinh nhu san pham; giu ceil(n / 320) khung.
Ly do: lot ung vien backbone thu hai TRONG ngan sach RTF 0,06 (bench_rtf2: whisper-base 6 lop 0,049; cat 4 lop re hon) - Kawa 2023:
dac trung Whisper giam EER In-the-Wild ~21 %. Ra data_labels/realistic_v4/wbase_l4_p5/<id>.npy, wbase_l6_p5/<id>.npy (bo qua tep da co).
  CUDA_VISIBLE_DEVICES=0 HF_HOME=... P5_E6_FR=xlsr_l4full_p5 P5_E6_THEM_BO=p5_voc_doan,p5_sua02,p5_sua02b .venv_gpu/bin/python experts/P5/du_lieu/trich_whisper.py"""
import importlib.util as iu, json, os, sys, time
import numpy as np, soundfile as sf, torch
from transformers import WhisperFeatureExtractor, WhisperModel
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sp = iu.spec_from_file_location("e6", os.path.join(BASE, "experts", "P5", "e6_l4", "train.py")); E6 = iu.module_from_spec(sp); sp.loader.exec_module(E6)
V4 = os.path.join(BASE, "data_labels", "realistic_v4"); V6 = os.path.join(BASE, "data_labels", "v6")
O = {6: os.path.join(V4, "wbase_l6_p5")}                       # 06/12: bo lop 4 (wbase_l4_p5 da xoa - thua lop 6 tren natvi, 13,8 GB)
for d in O.values():
    os.makedirs(d, exist_ok=True)
name = "openai/whisper-base"; dev = "cuda" if torch.cuda.is_available() else "cpu"
fe = WhisperFeatureExtractor.from_pretrained(name); enc = WhisperModel.from_pretrained(name).encoder.eval().to(dev)
CH, BS = 30 * 16000, 16

# duong dan am thanh: bo P5 co san trong items(); kho chung lay tu manifest v6/<bo>; v4 = realistic_v4/<kind>/<id>.wav
it = E6.items()
wav = {i: v["wav"] for i, v in it.items() if v["wav"]}
for s in ("natvi", "naten", "amilong", "cover", "cover2", "benign", "chain", "ttsvi", "ttsen", "aug"):
    mp = os.path.join(V6, s, "manifest.json")
    if os.path.exists(mp):
        for e in json.load(open(mp, encoding="utf-8")):
            if e["id"] in it and e["id"] not in wav:
                wav[e["id"]] = os.path.normpath(os.path.join(V4, e["wav"]))
for i, v in it.items():
    if i not in wav and v["set"] == "v4":
        wav[i] = os.path.join(V4, v["meta"].get("kind") or i.rsplit("_", 1)[0], i + ".wav")
todo = [i for i in sorted(it) if not all(os.path.exists(os.path.join(d, i + ".npy")) for d in O.values())]
thieu = [i for i in todo if i not in wav or not os.path.exists(wav[i])]
print(f"{len(it)} tep · can trich {len(todo)} · thieu am thanh {len(thieu)} {thieu[:3]}", flush=True)
todo = [i for i in todo if i not in thieu]


def doc(i):
    y, sr = sf.read(wav[i], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    assert sr == 16000, (i, sr)
    return y


def chay(segs):                                        # segs: list mang <= 30 s -> list {4: (T,512), 6: (T,512)}
    x = fe(segs, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
    with torch.inference_mode():
        h = enc(x, output_hidden_states=True).hidden_states
    return [{k: h[k][b].float().cpu().numpy() for k in O} for b in range(len(segs))]


t0 = time.time(); n = 0; buf = []


def xa(buf):
    outs = chay([y for _, y in buf])
    for (i, y), o in zip(buf, outs):
        T = int(np.ceil(len(y) / 320))
        for k, d in O.items():
            np.save(os.path.join(d, i + ".npy"), o[k][:T].astype(np.float16))


for i in todo:
    y = doc(i)
    if len(y) <= CH:
        buf.append((i, y))
        if len(buf) == BS:
            xa(buf); buf = []
    else:                                              # tep dai: tung khuc 30 s, noi lai
        parts = {k: [] for k in O}
        for a in range(0, len(y), CH):
            seg = y[a:a + CH]
            o = chay([seg])[0]; T = int(np.ceil(len(seg) / 320))
            for k in O:
                parts[k].append(o[k][:T])
        for k, d in O.items():
            np.save(os.path.join(d, i + ".npy"), np.concatenate(parts[k]).astype(np.float16))
    n += 1
    if n % 2000 == 0:
        print(f"  {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
if buf:
    xa(buf)
print("XONG trich", n, "tep", round(time.time() - t0), "s", flush=True)
