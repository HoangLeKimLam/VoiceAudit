# -*- coding: utf-8 -*-
"""Bo chuyen Qwen3-TTS-12Hz 1.7B (Apache-2.0). vi: beyoru/Qwen3-TTS-12Hz-1.7B-Vi (tinh chinh toan phan tu Base, vi + en);
en: Qwen/Qwen3-TTS-12Hz-1.7B-Base. Ho LM token codec nhieu tang + bo giai ma CODEC Qwen3-TTS-Tokenizer-12Hz (12,5 khung/s,
16 so ma) — khac MOSS (vieneu, de danh), khac StyleTTS2 / kNN-VC / Resemble-Enhance, khac moi bo giai ma da hoc
(HiFi-GAN XTTS, Vocos F5 / ZipVoice, VITS, HiFT CosyVoice, BiCodec Spark). P5 tu chon 29/11.
Env rieng VA_GEN/venv_qwen3tts (py3.12, torch 2.5.1+cu121, qwen-tts). Nhai giong ICL: ref_audio + ref_text (loi doan mau).
Ung vien k doi temperature / top_p; seed = job.seed + k. opts.model_vi / opts.model_en: duong hoac repo HF."""
from __future__ import annotations

import os

import numpy as np

from v6.tts_multi.engines.base import MODELS, BaseEngine, as_list, concat_refs, pick, set_seed

TEMP = [0.9, 0.8, 0.95, 0.85]
TOP_P = [1.0, 0.95, 0.98, 0.9]
REPO = {"vi": "beyoru/Qwen3-TTS-12Hz-1.7B-Vi", "en": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"}
LANG = {"vi": "Auto", "en": "English"}       # ban vi khong co the ngon ngu -> Auto (theo the mo hinh)


class Engine(BaseEngine):
    kind = "tts"

    def load(self) -> None:
        self.m = {}

    def _model(self, lang: str):
        if lang not in self.m:
            import torch
            from qwen_tts import Qwen3TTSModel
            loc = os.path.join(MODELS, REPO[lang].split("/")[-1])
            src = self.opts.get(f"model_{lang}") or (loc if os.path.isdir(loc) else REPO[lang])
            cuda = self.device == "cuda"
            # T4 khong co bf16 that -> fp16; CPU -> fp32. Khong flash-attn (T4) -> sdpa
            dt = (torch.float16 if cuda else torch.float32)
            self.m[lang] = Qwen3TTSModel.from_pretrained(src, device_map="cuda:0" if cuda else "cpu", dtype=dt,
                                                         attn_implementation="sdpa")
        return self.m[lang]

    def synth(self, job: dict, k: int, seed: int):
        refs = as_list(job.get("ref_wav"))
        if not refs or not job.get("ref_text"):
            raise ValueError("Qwen3-TTS (ICL) can ref_wav + ref_text")
        lang = job.get("lang") or ("vi" if "vi" in str(job.get("set", "")) else "en")
        ref = concat_refs(refs, sr=24000)
        p = job.get("params", {})
        temp = float(p.get("temperature", pick(TEMP, k)))
        top_p = float(p.get("top_p", pick(TOP_P, k)))
        set_seed(seed)
        import torch
        with torch.no_grad():
            wavs, sr = self._model(lang).generate_voice_clone(text=job["text"], language=LANG[lang], ref_audio=ref,
                                                              ref_text=job["ref_text"], temperature=temp, top_p=top_p,
                                                              top_k=50, repetition_penalty=1.05, max_new_tokens=600)
        params = {"temperature": temp, "top_p": top_p, "cloned": True, "model": REPO[lang], "n_refs": len(refs)}
        return np.asarray(wavs[0], np.float32).reshape(-1), int(sr), params
