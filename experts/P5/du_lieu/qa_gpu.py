# -*- coding: utf-8 -*-
"""P5 · cham ung vien giong may (v6.tts_multi.qa.run_tts_qa) voi ASR + resemblyzer tren GPU — CUNG thuat toan:
  ASR = sao nguyen giai ma CTC tham lam cua vaudit.asr.transcribe_words (chi doi thiet bi); embed = resemblyzer
  VoiceEncoder('cuda'); DNSMOS / F0 / cong giu nguyen ham cua qa.Scorers. Env: va_gen/envs/qa (cung ban thu vien voi
  .venv chinh, chi torch cu128).
  CUDA_VISIBLE_DEVICES=0 nice -n 15 <qa_env>/bin/python experts/P5/du_lieu/qa_gpu.py --set ttsmulti_vi \
      --engines f5_vi,vixtts [--redo] [--limit N]
Moi bo MOT tien trinh (selection.json cua bo ghi chung)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from v6.tts_multi import qa as Q  # noqa: E402

SR = 16000


class GpuAsr:
    """vaudit.asr.transcribe_words tren GPU (mo hinh EN_ASR / VI_ASR cua qa)."""

    def __init__(self, device: str = "cuda") -> None:
        self.dev, self.m = device, {}

    def _get(self, name: str):
        if name not in self.m:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
            self.m = {name: (Wav2Vec2Processor.from_pretrained(name),
                             Wav2Vec2ForCTC.from_pretrained(name).eval().to(self.dev))}
        return self.m[name]

    def __call__(self, y: np.ndarray, lang: str, intended: str = ""):
        proc, model = self._get(Q.EN_ASR if lang == "en" else Q.VI_ASR)
        y = np.asarray(y, np.float32)
        inp = proc(y, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            logits = model(**{k: v.to(self.dev) for k, v in inp.items()}).logits[0]
        ids = logits.argmax(-1).cpu().numpy()
        frame_sec = len(y) / SR / len(ids)
        tok = proc.tokenizer
        pad_id, delim = tok.pad_token_id, tok.word_delimiter_token
        id2tok = {v: k for k, v in tok.get_vocab().items()}
        words, cur, cs, ce, prev = [], [], None, None, None
        for f, i in enumerate(ids):
            if i == prev:
                if cur and i != pad_id and id2tok.get(i) != delim:
                    ce = f
                continue
            prev = i
            if i == pad_id:
                continue
            t = id2tok.get(int(i), "")
            if t == delim or t == " ":
                if cur:
                    words.append(["".join(cur), cs * frame_sec, (ce + 1) * frame_sec])
                    cur, cs, ce = [], None, None
                continue
            if not cur:
                cs = f
            cur.append(t)
            ce = f
        if cur:
            words.append(["".join(cur), cs * frame_sec, (ce + 1) * frame_sec])
        return " ".join(w[0] for w in words), [[w, round(s, 3), round(e, 3)] for w, s, e in words]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--engines", required=True)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from resemblyzer import VoiceEncoder
    S = Q.Scorers(asr=GpuAsr())
    S._state["enc"] = VoiceEncoder("cuda", verbose=False)
    for eng in a.engines.split(","):
        t0 = time.time()
        out = Q.run_tts_qa(a.set, None, eng, a.limit, scorers=S, redo=a.redo)
        e = out["engines"].get(eng, {})
        print(eng, f"{time.time() - t0:.0f}s", json.dumps({k: e.get(k) for k in
              ("items", "pass", "pass_rate", "fail_gate", "spk_z_p10_50_90", "cer_p10_50_90")}, ensure_ascii=False),
              flush=True)


if __name__ == "__main__":
    main()
