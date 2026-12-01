# -*- coding: utf-8 -*-
"""P5 · dong hang cuong buc (CTC forced alignment) loi <-> am thanh -> moc thoi gian TUNG TU.
Mo hinh: nguyenvulebinh/wav2vec2-base-vietnamese-250h (cung mo hinh vaudit.asr, CC BY-NC 4.0 — dung noi bo).
Dung boi vivos_words.py (loi chuan VIVOS) va vox_cf.py (loi ChunkFormer cho vox).
  al = Aligner(); words, score, cer = al.align(y, sr, "loi tieng viet")
  words = [[tu, bat_dau_s, ket_thuc_s], ...]; score = trung binh log-xac suat khung tren duong dong hang
  (thap = loi khong khop am thanh); cer = loi ky tu cua giai ma tham lam so voi loi (kiem doc lap)."""
from __future__ import annotations

import unicodedata

import numpy as np
import torch
import torchaudio.functional as TAF

ASR_NAME = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
EN_NAME = "facebook/wav2vec2-base-960h"        # tieng Anh (cung mo hinh EN_ASR cua qa); bo tu vung CHU HOA


def lev(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class Aligner:
    def __init__(self, name: str = ASR_NAME, device: str = "cpu") -> None:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.proc = Wav2Vec2Processor.from_pretrained(name)
        self.model = Wav2Vec2ForCTC.from_pretrained(name).eval().to(device)
        self.dev = device
        self.vocab = self.proc.tokenizer.get_vocab()
        self.blank, self.delim = self.proc.tokenizer.pad_token_id, self.vocab["|"]
        self.id2 = {v: k for k, v in self.vocab.items()}
        self.upper = "A" in self.vocab and "a" not in self.vocab

    def align(self, y: np.ndarray, sr: int, text: str):
        """(words, score, cer) hoac None (loi rong / am thanh qua ngan so voi loi)."""
        vocab, blank, delim = self.vocab, self.blank, self.delim
        y = np.asarray(y, np.float32)
        if y.ndim > 1:
            y = y.mean(1)
        words = unicodedata.normalize("NFC", text).split()
        wtok = [[vocab[c] for c in (w.upper() if self.upper else w) if c in vocab and c != "|"] for w in words]
        keep = [(w, t) for w, t in zip(words, wtok) if t]
        if not keep:
            return None
        tgt = []
        for k, (_, t) in enumerate(keep):
            tgt += t + ([delim] if k < len(keep) - 1 else [])
        inp = self.proc(y, sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            lp = torch.log_softmax(self.model(**{k: v.to(self.dev) for k, v in inp.items()}).logits[0], -1).cpu()
        T = lp.shape[0]
        if T < len(tgt):
            return None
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
                hyp.append(" " if g == delim else self.id2[int(g)])
            pr = g
        ref_s, hyp_s = "".join(w for w, _ in keep).lower(), "".join(hyp).replace(" ", "").lower()
        return out, round(float(sc.mean()), 4), round(lev(ref_s, hyp_s) / max(1, len(ref_s)), 4)
