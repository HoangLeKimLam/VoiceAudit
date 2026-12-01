# -*- coding: utf-8 -*-
"""Bo chuyen VietTTS (dangvansam/viet-tts 0.1.0, ho CosyVoice: LLM token giong + flow matching + HiFT; ma Apache-2.0, MO HINH CC BY-NC: phi thuong mai, noi bo),
vi, 22,05 kHz, nhai giong tu mot doan mau (KHONG can loi doan mau). P5 tu chon 26/11 (khac ho voi xtts / f5 / zipvoice / mms
va voi cong cu de danh vieneu / styletts2).
Env rieng .venv_viettts (py3.10, torch 2.0.1+cu117; openai-whisper can setuptools<70 khi build). Mo hinh tai ve VA_GEN/models/viet-tts.
Ung vien k doi toc do (SPEED); seed = job.seed + k. Doan mau cat 3-10 s phan co tieng (load_prompt_speech_from_file)."""
from __future__ import annotations

import os

import numpy as np

from v6.tts_multi.engines.base import MODELS, BaseEngine, as_list, concat_refs, pick, set_seed

SPEED = [1.0, 0.95, 1.05, 1.0]


class Engine(BaseEngine):
    kind = "tts"

    def load(self) -> None:
        from viettts.tts import TTS
        from viettts.utils.file_utils import load_prompt_speech_from_file
        d = self.opts.get("model_dir") or os.path.join(MODELS, "viet-tts")
        self.tts = TTS(model_dir=d, load_jit=False, load_onnx=False)
        self._prompt = load_prompt_speech_from_file
        self.sr = 22050

    def synth(self, job: dict, k: int, seed: int):
        refs = as_list(job.get("ref_wav"))
        if not refs:
            raise ValueError("VietTTS can ref_wav")
        ref = concat_refs(refs, sr=16000)
        prompt = self._prompt(ref, min_duration=3, max_duration=10)
        speed = float(job.get("params", {}).get("speed", pick(SPEED, k)))
        set_seed(seed)
        wav = self.tts.tts_to_wav(job["text"], prompt, speed=speed)
        params = {"speed": speed, "cloned": True, "model": "dangvansam/viet-tts", "n_refs": len(refs)}
        return np.asarray(wav, np.float32), self.sr, params
