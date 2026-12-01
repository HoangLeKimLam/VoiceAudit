# -*- coding: utf-8 -*-
"""P5 · kho host tieng Anh voi LOI CHUAN (ref cua ami / edacc / voxp) thay loi ASR wav2vec2-base (WER 21-42 % so voi
chuan). Moc tu = dong hang cuong buc loi chuan (dong_hang.py, wav2vec2-base-960h); 'word_ok' = do dai tu hop ly;
'pause' = khoang lang that (tu_tin.pauses); bo tep dong hang qua lech (align_cer > --max-cer: loi chuan khong khop am thanh).
  OMP_NUM_THREADS=4 nice -n 15 python experts/P5/du_lieu/en_gold.py [--shard i/n] [--max-cer 0.35]
  python experts/P5/du_lieu/en_gold.py --merge n
  python experts/P5/du_lieu/en_gold.py --recompute-ok   (tinh lai word_ok / ok_frac khi doi tu_tin.W_DUR)
Ra: data/natural_v6/hosts_en_gold/hosts.jsonl (+ symlink ami/edacc/voxp -> ../hosts_en/<nguon>); them text_old,
  text_src='ref', align_score, align_cer, word_ok, ok_frac, pause. KHONG sua kho goc cua P0.
  Dung: python -m v6.tts_multi.plan --set ttsmulti_en --host-dirs hosts_en_gold"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from dong_hang import EN_NAME, Aligner  # noqa: E402
from tu_tin import W_DUR, pauses  # noqa: E402

NAT = os.path.join(BASE, "data", "natural_v6")
SRC, OUT = os.path.join(NAT, "hosts_en"), os.path.join(NAT, "hosts_en_gold")


def norm_ref(t: str) -> str:
    """Loi chuan -> chu thuong, giu nhay don trong tu (there's), bo the <..> / [..] va dau cau."""
    t = re.sub(r"<[^>]*>|\[[^\]]*\]|\([^)]*\)", " ", str(t)).lower()
    t = re.sub(r"[^a-z' ]", " ", t)
    return " ".join(w.strip("'") for w in t.split() if w.strip("'"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-cer", type=float, default=0.35)
    ap.add_argument("--merge", type=int, default=0)
    ap.add_argument("--recompute-ok", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.recompute_ok:
        p = os.path.join(OUT, "hosts.jsonl")
        H = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        for h in H:
            h["word_ok"] = [int(W_DUR[0] <= e - s <= W_DUR[1]) for _, s, e in h["words"]]
            h["ok_frac"] = round(sum(h["word_ok"]) / len(h["word_ok"]), 4)
        with open(p, "w", encoding="utf-8") as fo:
            for h in H:
                fo.write(json.dumps(h, ensure_ascii=False) + "\n")
        print("tinh lai", len(H), "tep · ok_frac >= 0.95:", sum(h["ok_frac"] >= 0.95 for h in H))
        return
    if a.merge:
        n = 0
        with open(os.path.join(OUT, "hosts.jsonl"), "w", encoding="utf-8") as fo:
            for i in range(a.merge):
                for l in open(os.path.join(OUT, f"part{i}.jsonl"), encoding="utf-8"):
                    fo.write(l)
                    n += 1
        print("gop", n, "tep")
        return
    i, n = map(int, a.shard.split("/"))
    for s in ("ami", "edacc", "voxp"):
        if not os.path.exists(os.path.join(OUT, s)):
            os.symlink(os.path.join("..", "hosts_en", s), os.path.join(OUT, s))
    H = [json.loads(l) for l in open(os.path.join(SRC, "hosts.jsonl"), encoding="utf-8") if l.strip()][i::n]
    al = Aligner(EN_NAME)
    t0, keep, why = time.time(), 0, {"rong": 0, "dong_hang": 0, "cer": 0}
    with open(os.path.join(OUT, f"part{i}.jsonl"), "w", encoding="utf-8") as fo:
        for q, h in enumerate(H):
            t = norm_ref(h.get("ref") or "")
            if not t:
                why["rong"] += 1
                continue
            y, sr = sf.read(os.path.join(SRC, h["source"], h["file"] + ".wav"), dtype="float32")
            y = y.mean(1) if y.ndim > 1 else y
            r = al.align(y, sr, t)
            if r is None or not r[0]:
                why["dong_hang"] += 1
                continue
            words, score, cer = r
            if cer > a.max_cer:
                why["cer"] += 1
                continue
            ok = [int(W_DUR[0] <= e - s <= W_DUR[1]) for _, s, e in words]
            fo.write(json.dumps({**h, "text": " ".join(w[0] for w in words), "words": words, "text_old": h["text"],
                                 "text_src": "ref", "align_score": score, "align_cer": cer, "word_ok": ok,
                                 "ok_frac": round(sum(ok) / len(ok), 4), "pause": pauses(y, sr, words)},
                                ensure_ascii=False) + "\n")
            keep += 1
            if (q + 1) % 200 == 0:
                print(f"[{i}/{n}] {q + 1}/{len(H)} giu {keep} {time.time() - t0:.0f}s", flush=True)
    print(f"[{i}/{n}] xong: giu {keep}/{len(H)} · bo {why} · {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
