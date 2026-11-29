# -*- coding: utf-8 -*-
"""cao_vi_hoithoai buoc GPU (chay QUA hang doi chung experts/P4/dem/hang): moi wav 16 kHz mono trong danh sach ->
  * moc tung tu: CTC tham lam nguyenvulebinh/wav2vec2-base-vietnamese-250h (cung mo hinh buoc align cua chuoi v6/scrape), cat khoi ~20 s
    tai khung nang luong thap nhat, moc tu = offset khung CTC (20 ms);
  * ai noi luc nao + noi chong: phan_nguoi.diarize (pyannote PyanNet tinh chinh CallHome + ECAPA, khong gated).
Ra data/scrape/cao_vi_hoithoai/xu_ly/<ten>.json {words [[tu, s, e]], turns [[nguoi, s, e]], chong_khung, tieng_khung, dur}.
Bo qua tep da co ket qua (chay lai an toan).
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/xu_ly.py <danh_sach.txt>   (moi dong: duong dan wav)"""
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phan_nguoi import diarize  # noqa: E402

R = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = f"{R}/data/scrape/cao_vi_hoithoai/xu_ly"
ASR = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
SR = 16000


def diem_cat(x: np.ndarray, blk: float = 20.0, win: float = 3.0) -> list[int]:
    """mau cat khoi ~blk s tai khung 20 ms nang luong thap nhat trong +-win s (ham thuan)."""
    n = SR // 50
    e = (x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1)
    cuts, t = [0], blk
    while t < len(x) / SR - blk / 2:
        a, b = int((t - win) * 50), int((t + win) * 50)
        k = a + int(np.argmin(e[a:b]))
        cuts.append(k * n)
        t = k / 50 + blk
    return cuts + [len(x)]


def moc_tu(x: np.ndarray, proc, model, dev) -> list:
    out = []
    r = model.config.inputs_to_logits_ratio / SR
    cuts = diem_cat(x)
    for a, b in zip(cuts[:-1], cuts[1:]):
        iv = proc(x[a:b], sampling_rate=SR, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            ids = model(iv).logits.argmax(-1)[0].cpu()
        o = proc.decode(ids, output_word_offsets=True)
        out += [[w["word"], round(a / SR + w["start_offset"] * r, 3), round(a / SR + (w["end_offset"] + 1) * r, 3)] for w in o.word_offsets]
    return out


def main():
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":   # tran cung VRAM (brief: <= 4000 MiB): vuot thi OOM o job nay, khong lan sang job khac
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("VRAM_MIB", "3200")) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 20))
    proc = Wav2Vec2Processor.from_pretrained(ASR)
    model = Wav2Vec2ForCTC.from_pretrained(ASR).eval().to(dev)
    os.makedirs(OUT, exist_ok=True)
    paths = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
    for i, p in enumerate(paths):
        o = f"{OUT}/{os.path.splitext(os.path.basename(p))[0]}.json"
        if os.path.exists(o):
            continue
        t0 = time.time()
        x, sr = sf.read(p, dtype="float32")
        assert sr == SR and x.ndim == 1, p
        try:
            words = moc_tu(x, proc, model, dev)
            turns, (ov, sp) = diarize(x, device=dev)
        except torch.OutOfMemoryError:
            print(f"[{i + 1}/{len(paths)}] {os.path.basename(p)} OOM o tran {os.environ.get('VRAM_MIB', '3200')} MiB -> bo qua", flush=True)
            torch.cuda.empty_cache()
            continue
        json.dump({"wav": os.path.relpath(p, R), "dur": round(len(x) / SR, 3), "words": words, "turns": turns, "chong_khung": ov,
                   "tieng_khung": sp, "asr": ASR, "seg": os.environ.get("SEG_MODEL", "callhome-jpn")}, open(o, "w", encoding="utf-8"), ensure_ascii=False)
        vr = (f" VRAM dinh alloc {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} / reserved {torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MiB"
              if dev == "cuda" else "")
        print(f"[{i + 1}/{len(paths)}] {os.path.basename(p)} {len(x) / SR:.0f}s {len(words)} tu {len({t[0] for t in turns})} nguoi "
              f"chong {ov / max(sp, 1):.3f} ({time.time() - t0:.0f}s){vr}", flush=True)
        if dev == "cuda":
            torch.cuda.empty_cache()


def selftest():
    x = np.random.default_rng(0).normal(0, 0.1, SR * 50).astype(np.float32)
    x[SR * 19:SR * 19 + 400] = 0
    c = diem_cat(x)
    assert c[0] == 0 and c[-1] == len(x) and abs(c[1] - SR * 19) <= 400, c
    print("xu_ly selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1] == "selftest" else main()
