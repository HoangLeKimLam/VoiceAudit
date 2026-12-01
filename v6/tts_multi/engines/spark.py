# -*- coding: utf-8 -*-
"""Bo chuyen Spark-TTS 0.5B (SparkAudio/Spark-TTS-0.5B; ma Apache-2.0, MO HINH CC BY-NC-SA 4.0: phi thuong mai, noi bo),
en (+zh), 16 kHz. Ho LLM (Qwen2.5-0.5B) + codec BiCodec (token ngu nghia + token toan cuc) — bo giai ma CODEC THAN KINH,
khac MOSS cua vieneu (de danh) va khac moi bo giai ma mel-vocoder da hoc. P5 tu chon 27/11.
Env rieng VA_GEN/venv_spark (torch 2.5.1+cu121, transformers 4.46.2); ma nguon VA_GEN/src/Spark-TTS (them vao sys.path).
Nhai giong: prompt_speech_path + prompt_text (loi doan mau). Ung vien k doi temperature / top_p; seed = job.seed + k."""
from __future__ import annotations

import os
import sys

import numpy as np

from v6.tts_multi.engines.base import MODELS, VA_GEN, BaseEngine, as_list, concat_refs, pick, set_seed

TEMP = [0.8, 0.7, 0.9, 0.8]
TOP_P = [0.95, 0.9, 0.95, 0.92]


class Engine(BaseEngine):
    kind = "tts"

    def load(self) -> None:
        src = self.opts.get("src_dir") or os.path.join(VA_GEN, "src", "Spark-TTS")
        if src not in sys.path:
            sys.path.insert(0, src)
        import torch
        from cli.SparkTTS import SparkTTS
        d = self.opts.get("model_dir") or os.path.join(MODELS, "Spark-TTS-0.5B")
        self.tts = SparkTTS(d, torch.device("cuda:0" if self.device == "cuda" else "cpu"))
        self.sr = int(self.tts.sample_rate)

    def synth(self, job: dict, k: int, seed: int):
        refs = as_list(job.get("ref_wav"))
        if not refs or not job.get("ref_text"):
            raise ValueError("Spark-TTS can ref_wav + ref_text")
        ref = concat_refs(refs, sr=16000)
        p = job.get("params", {})
        temp = float(p.get("temperature", pick(TEMP, k)))
        top_p = float(p.get("top_p", pick(TOP_P, k)))
        set_seed(seed)
        import torch
        with torch.no_grad():
            wav = self.tts.inference(job["text"], prompt_speech_path=ref, prompt_text=job["ref_text"],
                                     temperature=temp, top_k=50, top_p=top_p)
        wav = wav.detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav)
        params = {"temperature": temp, "top_p": top_p, "cloned": True, "model": "SparkAudio/Spark-TTS-0.5B", "n_refs": len(refs)}
        return np.asarray(wav, np.float32).reshape(-1), self.sr, params
