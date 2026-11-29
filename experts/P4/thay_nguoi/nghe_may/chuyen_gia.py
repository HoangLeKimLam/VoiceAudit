# -*- coding: utf-8 -*-
"""nghe_may: BO DO CHUYEN DUNG cho tung cau hoi (chi dao chu lane 15/11), tren CUNG cac cua so cua muc.jsonl:
  music     -> AST AudioSet  MIT/ast-finetuned-audioset-10-10-0.4593 (BSD-3), s = p(Music)
  tts       -> chong gia mao Gustking/wav2vec2-large-xlsr-deepfake-audio-classification (Apache-2.0, XLS-R tinh chinh ASVspoof2019), s = p(fake)
  spk       -> WavLM-base-plus-sv (microsoft, MIT): nhung x-vector moi khuc 2 s khong chong; s = 1 - cos nho nhat giua hai khuc
Cac mo hinh chay lan luot, giai phong VRAM giua chung. Am thanh khong roi may.
  HF_HUB_OFFLINE=1 .venv/bin/python -X utf8 -B experts/P4/thay_nguoi/nghe_may/chuyen_gia.py
-> experts/P4/cache/thay_nguoi_nghe_may/chuyen_gia.jsonl  {id, q: music_ast | tts_spoof | spk_wavlm, s}"""
import gc
import json
import os
import time

import soundfile as sf
import torch

OUT = "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/cache/thay_nguoi_nghe_may"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000
items = [json.loads(l) for l in open(os.path.join(OUT, "muc.jsonl"), encoding="utf-8")]
ra = os.path.join(OUT, "chuyen_gia.jsonl")
if os.environ.get("THU"):   # kiem nhanh tren CPU: 2 cua so moi loai cau, ghi tep rieng
    items = [it for q in ("music", "tts", "spk") for it in [x for x in items if q in x["q"]][:2]]
    ra = os.path.join(OUT, "thu", "chuyen_gia_thu.jsonl")
done = {(json.loads(l)["id"], json.loads(l)["q"]) for l in open(ra)} if os.path.exists(ra) else set()
t0 = time.time()


def chay(q_goc, q_moi, nap, diem):
    todo = [it for it in items if q_goc in it["q"] and (it["id"], q_moi) not in done]
    if not todo:
        return
    m = nap()
    with open(ra, "a") as f, torch.no_grad():
        for it in todo:
            y = sf.read(it["wav"], dtype="float32")[0]
            f.write(json.dumps({"id": it["id"], "q": q_moi, "s": round(float(diem(m, y)), 5)}) + "\n")
    pk = torch.cuda.max_memory_reserved() / 2**20 if DEV == "cuda" else 0
    print(f"{q_moi}: {len(todo)} cua so, {time.time() - t0:.0f} s, VRAM reserved dinh {pk:.0f} MiB", flush=True)
    del m
    gc.collect()
    torch.cuda.empty_cache() if DEV == "cuda" else None


def nap_ast():
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    M = "MIT/ast-finetuned-audioset-10-10-0.4593"
    m = ASTForAudioClassification.from_pretrained(M).eval().to(DEV)
    return ASTFeatureExtractor.from_pretrained(M), m, m.config.label2id["Music"]


def diem_ast(m, y):
    fe, net, k = m
    return torch.sigmoid(net(**fe(y, sampling_rate=SR, return_tensors="pt").to(DEV)).logits[0, k]).item()


def nap_spoof():
    from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
    M = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
    m = Wav2Vec2ForSequenceClassification.from_pretrained(M).eval().to(DEV)
    return AutoFeatureExtractor.from_pretrained(M), m, int(m.config.label2id.get("fake", 1))


def diem_spoof(m, y):
    fe, net, k = m
    x = fe(y, sampling_rate=SR, return_tensors="pt").to(DEV)
    return torch.softmax(net(**x).logits[0], -1)[k].item()


def nap_sv():
    from transformers import AutoFeatureExtractor, WavLMForXVector
    M = "microsoft/wavlm-base-plus-sv"
    return AutoFeatureExtractor.from_pretrained(M), WavLMForXVector.from_pretrained(M).eval().to(DEV)


def diem_sv(m, y):
    fe, net = m
    L = 2 * SR
    ks = [y[i:i + L] for i in range(0, len(y) - L + 1, L)]
    if len(ks) < 2:
        return 0.0
    e = net(**fe(ks, sampling_rate=SR, return_tensors="pt", padding=True).to(DEV)).embeddings
    e = torch.nn.functional.normalize(e, dim=-1)
    return 1.0 - (e @ e.T).min().item()


chay("music", "music_ast", nap_ast, diem_ast)
chay("tts", "tts_spoof", nap_spoof, diem_spoof)
chay("spk", "spk_wavlm", nap_sv, diem_sv)
print("HET", flush=True)
