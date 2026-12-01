# -*- coding: utf-8 -*-
"""P5 · moc thoi gian TUNG TU cho VIVOS bang DONG HANG CUONG BUC (CTC forced alignment) loi chuan <-> am thanh.
Mo hinh: nguyenvulebinh/wav2vec2-base-vietnamese-250h (cung mo hinh vaudit.asr, CC BY-NC 4.0 — dung noi bo).
Can de VIVOS lam host cho may_thay / may_chen (plan.pick_edit can words) va de tinh toc do am tiet (person_stats).
  OMP_NUM_THREADS=4 nice -n 15 python experts/P5/du_lieu/vivos_words.py [--limit N] [--top 40]
  --top N: chi N cau DAI nhat moi nguoi (cung cach chon voi v6.tts_multi.plan.load_vivos)
Ra: data/vivos_labeled/words_<split>.jsonl {file, words: [[tu, bat_dau, ket_thuc], ...], score, cer}
  score = trung binh log-xac suat khung tren duong dong hang (thap = loi chuan khong khop am thanh)
  cer   = ty le loi ky tu cua giai ma tham lam so voi loi chuan (kiem doc lap)
Chay lai: bo qua tep da co trong words_<split>.jsonl."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as TAF

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
OUT = os.path.join(BASE, "data", "vivos_labeled")
ASR_NAME = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top", type=int, default=0)
    a = ap.parse_args()
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    proc = Wav2Vec2Processor.from_pretrained(ASR_NAME)
    model = Wav2Vec2ForCTC.from_pretrained(ASR_NAME).eval()
    vocab = proc.tokenizer.get_vocab()
    blank, delim = proc.tokenizer.pad_token_id, vocab["|"]
    id2 = {v: k for k, v in vocab.items()}
    t0, n_all = time.time(), 0
    for split in ("train", "test"):
        meta = [json.loads(l) for l in open(os.path.join(OUT, f"metadata_{split}.jsonl"), encoding="utf-8")]
        if a.top:
            by: dict = {}
            for r in meta:
                by.setdefault(r["speaker_id"], []).append(r)
            meta = [r for spk in sorted(by) for r in sorted(by[spk], key=lambda x: (-float(x["duration"]), x["file"]))[:a.top]]
        op = os.path.join(OUT, f"words_{split}.jsonl")
        done = {json.loads(l)["file"] for l in open(op, encoding="utf-8") if l.strip()} if os.path.exists(op) else set()
        with open(op, "a", encoding="utf-8") as fo:
            for r in meta:
                if r["file"] in done:
                    continue
                if a.limit and n_all >= a.limit:
                    break
                y, sr = sf.read(os.path.join(OUT, r["file"]), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(1)
                words = unicodedata.normalize("NFC", r["sentence"]).split()
                wtok = [[vocab[c] for c in w if c in vocab and c != "|"] for w in words]
                keep = [(w, t) for w, t in zip(words, wtok) if t]
                if not keep:
                    continue
                tgt = []
                for k, (_, t) in enumerate(keep):
                    tgt += t + ([delim] if k < len(keep) - 1 else [])
                inp = proc(y, sampling_rate=sr, return_tensors="pt")
                with torch.inference_mode():
                    lp = torch.log_softmax(model(**inp).logits[0], -1)
                T = lp.shape[0]
                if T < len(tgt):
                    continue
                ali, sc = TAF.forced_align(lp[None], torch.tensor([tgt], dtype=torch.int32), blank=blank)
                ali, sc = ali[0].numpy(), sc[0].numpy()
                fs = len(y) / sr / T
                # gan moi khung khong-blank vao vi tri token trong tgt (CTC: token moi khi doi nhan hoac sau blank)
                pos, prev, spans = -1, blank, {}
                for f, lab in enumerate(ali):
                    if lab != blank and (lab != prev):
                        pos += 1
                    if lab != blank:
                        spans.setdefault(pos, [f, f])[1] = f
                    prev = lab
                out, p = [], 0
                for k, (w, t) in enumerate(keep):
                    fr = [spans[q] for q in range(p, p + len(t)) if q in spans]
                    p += len(t) + (1 if k < len(keep) - 1 else 0)
                    if fr:
                        out.append([w, round(fr[0][0] * fs, 3), round((fr[-1][1] + 1) * fs, 3)])
                greedy = lp.argmax(-1).numpy()
                hyp, pr = [], None
                for g in greedy:
                    if g != pr and g != blank:
                        hyp.append(" " if g == delim else id2[int(g)])
                    pr = g
                ref_s, hyp_s = "".join(w for w, _ in keep), "".join(hyp).replace(" ", "")
                fo.write(json.dumps({"file": r["file"], "words": out, "score": round(float(sc.mean()), 4),
                                     "cer": round(lev(ref_s, hyp_s) / max(1, len(ref_s)), 4)}, ensure_ascii=False) + "\n")
                n_all += 1
                if n_all % 500 == 0:
                    print(f"{n_all} cau {time.time() - t0:.0f}s", flush=True)
    print(f"xong {n_all} cau {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
