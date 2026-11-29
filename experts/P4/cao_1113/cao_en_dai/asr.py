# -*- coding: utf-8 -*-
"""cao_en_dai buoc 4 (GPU, CHI qua hang doi P4): moc tung tu + loi + nhan dien ngon ngu cho moi khuc wav/<file>.wav.
- Moc tu: CTC facebook/wav2vec2-base-960h (nhu hosts_long_en cu), cua so ~20 s cat tai khung 50 ms nang luong nho nhat trong +-2 s quanh moi
  moc 20 s (khong cat giua tu); tu = chuoi ky tu giua hai '|', start = khung dau, end = khung cuoi + 1 (20 ms / khung).
- Loi + LID: whisper-large-v3-turbo (sdpa, khong lay timestamp tu -> khong giu attention; ban 1 voi return_timestamps='word' OOM 8,7 GB).
  LID = trung binh P(en) tren 3 cua so 30 s (dau / giua / cuoi khuc).
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.asr
-> meta/asr.jsonl (noi tiep, bo qua tep da co).  selftest: chi kiem ham cat cua so / gom tu (CPU)."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

from experts.P4.cao_1113.cao_en_dai.kham_pha import BASE, OUT

D = os.path.join(BASE, "data", "scrape", "cao_en_dai")
SR = 16000


def cua_so(x: np.ndarray, buoc: float = 20.0, le: float = 2.0) -> list[int]:
    """Moc cat (mau) ~ moi `buoc` s, don ve khung 50 ms nang luong nho nhat trong +-le s (ham thuan)."""
    h = SR // 20
    n = len(x) // h
    e = (x[:n * h].reshape(n, h) ** 2).mean(1)
    cuts, t = [0], buoc
    while t < len(x) / SR - buoc / 2:
        a, b = int((t - le) * 20), min(n, int((t + le) * 20))
        cuts.append((a + int(np.argmin(e[a:b]))) * h + h // 2)
        t = cuts[-1] / SR + buoc
    return cuts + [len(x)]


def gom_tu(ids: list[int], blank: int, sep: int, id2c: dict, t0: float, dt: float = 0.02) -> list[list]:
    """Giai ma CTC tham lam -> [[tu, start, end]] (ham thuan)."""
    out, cur, s, e, prev = [], "", None, None, None
    for k, i in enumerate(ids):
        if i != prev and i not in (blank, sep):
            if s is None:
                s = k
            cur += id2c[i]
            e = k + 1
        elif i == sep and cur:
            out.append([cur.lower(), round(t0 + s * dt, 3), round(t0 + e * dt, 3)]); cur, s = "", None
        elif i not in (blank, sep) and i == prev:
            e = k + 1
        prev = i
    if cur:
        out.append([cur.lower(), round(t0 + s * dt, 3), round(t0 + e * dt, 3)])
    return out


def main() -> None:
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC, Wav2Vec2Processor, WhisperForConditionalGeneration, pipeline
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisper", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--ctc", default="facebook/wav2vec2-base-960h")
    ap.add_argument("--shard", default="0/1", help="i/n: chi lam khuc thu tu % n == i, ghi meta/asr_s<i>of<n>.jsonl (2 job GPU song song)")
    a = ap.parse_args()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    wp = AutoProcessor.from_pretrained(a.whisper)
    wm = WhisperForConditionalGeneration.from_pretrained(a.whisper, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
    asr = pipeline("automatic-speech-recognition", model=wm, tokenizer=wp.tokenizer, feature_extractor=wp.feature_extractor,
                   chunk_length_s=30, batch_size=2, device=dev, torch_dtype=torch.float16)
    cp = Wav2Vec2Processor.from_pretrained(a.ctc)
    cm = Wav2Vec2ForCTC.from_pretrained(a.ctc).to(dev).eval()
    voc = cp.tokenizer.get_vocab()
    id2c = {v: k for k, v in voc.items()}
    blank, sep = cp.tokenizer.pad_token_id, voc["|"]
    lang_ids = list(wm.generation_config.lang_to_id.values())
    en_k = lang_ids.index(wp.tokenizer.convert_tokens_to_ids("<|en|>"))
    si, sn = map(int, a.shard.split("/"))
    out = os.path.join(OUT, "asr.jsonl" if sn == 1 else f"asr_s{si}of{sn}.jsonl")
    done = {json.loads(l)["file"] for f in os.listdir(OUT) if f.startswith("asr") and f.endswith(".jsonl")
            for l in open(os.path.join(OUT, f), encoding="utf-8")}
    for j, k in enumerate([json.loads(l) for l in open(os.path.join(OUT, "khuc.jsonl"), encoding="utf-8")]):
        if k["file"] in done or j % sn != si:
            continue
        x, sr = sf.read(os.path.join(D, "wav", k["file"] + ".wav"), dtype="float32")
        assert sr == SR
        ps = []
        for c in (0, max(0, len(x) // 2 - 15 * sr), max(0, len(x) - 30 * sr)):
            f = wp.feature_extractor(x[c:c + 30 * sr], sampling_rate=sr, return_tensors="pt").input_features.to(dev, torch.float16)
            with torch.no_grad():
                lg = wm(f, decoder_input_ids=torch.tensor([[wm.generation_config.decoder_start_token_id]], device=dev)).logits[0, -1]
            ps.append(float(torch.softmax(lg[lang_ids].float(), 0)[en_k]))
        with torch.no_grad():
            text = asr(x.copy(), generate_kwargs={"language": "en", "task": "transcribe"})["text"].strip()
        words = []
        cuts = cua_so(x)
        for s, e in zip(cuts[:-1], cuts[1:]):
            iv = cp(x[s:e], sampling_rate=sr, return_tensors="pt").input_values.to(dev)
            with torch.no_grad():
                ids = cm(iv).logits[0].argmax(-1).tolist()
            dt = (e - s) / sr / max(1, len(ids))
            words += gom_tu(ids, blank, sep, id2c, s / sr, dt)
        open(out, "a", encoding="utf-8").write(json.dumps({"file": k["file"], "text": text, "words": words, "lid_p": round(float(np.mean(ps)), 4),
                                                           "lid_model": a.whisper, "asr": f"{a.ctc} (moc tu) + {a.whisper} (loi)"},
                                                          ensure_ascii=False) + "\n")
        print(k["file"], len(words), round(float(np.mean(ps)), 3), flush=True)


def selftest() -> None:
    x = np.random.default_rng(0).standard_normal(SR * 65).astype(np.float32)
    x[int(19.5 * SR):int(19.6 * SR)] = 0
    c = cua_so(x)
    assert c[0] == 0 and c[-1] == len(x) and abs(c[1] / SR - 19.55) < 0.06, c
    id2c = {1: "a", 2: "b"}
    w = gom_tu([0, 1, 1, 0, 2, 3, 0, 2, 2, 0], 0, 3, id2c, 10.0)
    assert w == [["ab", 10.02, 10.1], ["b", 10.14, 10.18]], w
    print("asr selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
