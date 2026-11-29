# -*- coding: utf-8 -*-
"""cao_da_dang (chep tu cao_vi_dai; CDD_LANG=en -> facebook/wav2vec2-base-960h, LID p(en)) buoc 6 (GPU, chay qua hang doi chung): moc tung tu + LID cho moi wav trong data/scrape/cao_vi_dai/wav/.
  - moc tu: nguyenvulebinh/wav2vec2-base-vietnamese-250h (CTC, giong buoc align vi cua bo cao 24/10), chunk 20 s stride 4 s,
    return_timestamps='word' -> words [[tu, start, end], ...]
  - LID: openai/whisper-small detect_language tren 3 cua so 30 s (25 / 50 / 75 % tep), lid_p = trung binh p(vi).
Ra meta/asr.jsonl (them; bo qua tep da co). Mo hinh offline tu VoiceAudit_dl/.cache/hf.
  python experts/P4/cao_1113/cao_vi_dai/asr.py [--cpu] [--limit N]"""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "..", "VoiceAudit_dl", ".cache", "hf")))
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, HERE)
from chung import LANG, OUT  # noqa: E402

W2V = "facebook/wav2vec2-base-960h" if LANG == "en" else "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
LID = "openai/whisper-small"


def main():
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
    dev = "cpu" if "--cpu" in sys.argv else "cuda:0"
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 10 ** 9
    out = os.path.join(OUT, "meta", "asr.jsonl")
    done = {json.loads(l)["file"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    todo = [p for p in sorted(glob.glob(os.path.join(OUT, "wav", "*.wav"))) if os.path.basename(p)[:-4] not in done][:lim]
    print(len(todo), "tep", flush=True)
    if not todo:
        return
    asr = pipeline("automatic-speech-recognition", model=W2V, device=dev, chunk_length_s=20, stride_length_s=4)
    wp = WhisperProcessor.from_pretrained(LID)
    wm = WhisperForConditionalGeneration.from_pretrained(LID).to(dev).eval()
    lang_ids = {t: wp.tokenizer.convert_tokens_to_ids(t) for t in ("<|vi|>", "<|en|>")}
    all_lang = [i for t, i in wp.tokenizer.get_vocab().items() if len(t) <= 9 and t.startswith("<|") and t.endswith("|>") and t[2:-2].isalpha()
                and t[2:-2].islower() and len(t[2:-2]) <= 3]
    for p in todo:
        x, sr = sf.read(p, dtype="float32")
        assert sr == 16000 and x.ndim == 1, p
        r = asr(x, return_timestamps="word", batch_size=8)
        words = [[c["text"].lower(), round(float(c["timestamp"][0]), 2), round(float(c["timestamp"][1]), 2)] for c in r["chunks"] if c["text"].strip()]
        ps = []
        for frac in (0.25, 0.5, 0.75):
            a = int(frac * len(x)) - 15 * sr
            feat = wp(x[max(0, a):max(0, a) + 30 * sr], sampling_rate=sr, return_tensors="pt").input_features.to(dev)
            with torch.no_grad():
                logits = wm(feat, decoder_input_ids=torch.tensor([[wm.config.decoder_start_token_id]], device=dev)).logits[0, -1]
            pr = torch.softmax(logits[all_lang], -1)
            ps.append({t: float(pr[all_lang.index(i)]) for t, i in lang_ids.items()})
        row = {"file": os.path.basename(p)[:-4], "dur": round(len(x) / sr, 2), "text": " ".join(w[0] for w in words), "words": words,
               "asr": W2V, "lid_model": LID, "lid_p": round(float(np.mean([q[f"<|{LANG}|>"] for q in ps])), 3), "lid_vi": round(float(np.mean([q["<|vi|>"] for q in ps])), 3),
               "lid_en": round(float(np.mean([q["<|en|>"] for q in ps])), 3)}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(row["file"], row["dur"], len(words), "tu", LANG, row["lid_p"], flush=True)
    if dev != "cpu":
        print("VRAM_DINH_MiB", round(torch.cuda.max_memory_reserved() / 2 ** 20), flush=True)


if __name__ == "__main__":
    main()
