# -*- coding: utf-8 -*-
"""P5 · kho host vox voi LOI MOI (mac dinh ChunkFormer; --main sherpa/gipformer15_68m --refs k-asr2/chunkformer,
k-asr3/phowhisper_large --out hosts_gp = gipformer1.5, GigaSpeech2 6.3 % / loc <= 0.2: 5.7 %) thay wav2vec2-base (loi cu cua hosts.jsonl, WER ~17.5 % tren
GigaSpeech2-vi; ChunkFormer 10.2 %). Giu tep khi ChunkFormer lech <= --max-dis voi CA PhoASR-whisper-small VA
Parakeet-CTC-0.6B (tren GigaSpeech2: giu ~76 % cau, WER phan giu 7.5 %). Moc tu = dong hang cuong buc (dong_hang.py).
  OMP_NUM_THREADS=4 nice -n 15 python experts/P5/du_lieu/vox_cf.py --pred <kaggle/out_asr> [--max-dis 0.2]
Ra: data/natural_v6/hosts_cf/hosts.jsonl (+ symlink hosts_cf/vox -> ../hosts/vox) — cung dinh dang hosts.jsonl,
  them text_old, text_src='chunkformer', asr_dis, align_score, align_cer. KHONG sua kho goc cua P0.
  Dung: v6.tts_multi.plan.make_plan(..., host_dirs=('hosts_cf',))."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BASE, "experts", "P5", "phan_tich"))
from dong_hang import Aligner  # noqa: E402
from so_asr import ed, norm  # noqa: E402

NAT = os.path.join(BASE, "data", "natural_v6")


def wer(h: str, r: str) -> float:
    r = norm(r)
    return ed(r, norm(h)) / max(1, len(r))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="thu muc out_asr (k-asr/, k-asr2/)")
    ap.add_argument("--max-dis", type=float, default=0.2)
    ap.add_argument("--out", default="hosts_cf")
    ap.add_argument("--main", default="k-asr2/chunkformer", help="<thu_muc_con>/<may> lam loi chinh")
    ap.add_argument("--refs", default="k-asr/phoasr_small,k-asr2/parakeet", help="cac may doi chieu (cach dau phay)")
    a = ap.parse_args()
    L = lambda k, n: {r["id"]: r["hyp"] for r in map(json.loads, open(f"{a.pred}/{k}/pred_{n}.jsonl", encoding="utf-8"))
                      if r["set"] == "vox"}
    cf = L(*a.main.split("/"))
    refs = [L(*r.split("/")) for r in a.refs.split(",")]
    src = a.main.split("/")[1]
    hosts = [json.loads(l) for l in open(os.path.join(NAT, "hosts", "hosts.jsonl"), encoding="utf-8") if l.strip()]
    vox = [h for h in hosts if h["source"] == "vox"]
    od = os.path.join(NAT, a.out)
    os.makedirs(od, exist_ok=True)
    if not os.path.exists(os.path.join(od, "vox")):
        os.symlink(os.path.join("..", "hosts", "vox"), os.path.join(od, "vox"))
    al = Aligner()
    t0, n_keep, why = time.time(), 0, {"lech": 0, "dong_hang": 0}
    with open(os.path.join(od, "hosts.jsonl"), "w", encoding="utf-8") as fo:
        for i, h in enumerate(vox):
            # loi cho TTS / dong hang: chu thuong, bo dau cau (gipformer viet HOA, PhoWhisper co dau cau)
            t = " ".join(re.sub(r"[^\w\s']|_", " ", unicodedata.normalize("NFC", cf.get(h["file"], ""))).lower().split())
            dis = max(wer(t, r.get(h["file"], "")) for r in refs) if t else 9.0
            if dis > a.max_dis:
                why["lech"] += 1
                continue
            y, sr = sf.read(os.path.join(NAT, "hosts", "vox", h["file"] + ".wav"), dtype="float32")
            r = al.align(y, sr, t)
            if r is None or not r[0]:
                why["dong_hang"] += 1
                continue
            words, score, cer = r
            fo.write(json.dumps({**h, "text": " ".join(w[0] for w in words), "words": words, "text_old": h["text"],
                                 "text_src": src, "text_refs": a.refs, "asr_dis": round(dis, 4), "align_score": score,
                                 "align_cer": cer}, ensure_ascii=False) + "\n")
            n_keep += 1
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(vox)} giu {n_keep} {time.time() - t0:.0f}s", flush=True)
    print(f"xong: giu {n_keep}/{len(vox)} · bo {why} · {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
