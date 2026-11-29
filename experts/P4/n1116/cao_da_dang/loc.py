# -*- coding: utf-8 -*-
"""cao_vi_dai buoc 4: kiem ban goc sach (chi do bang so, khong nghe) cho moi tep raw da tai.
Dung LAI (chi doc, import) bo loc C1-C5, C7 cua chuoi cao P2 (VoiceAudit_dl/he_thong_p2/v6/scrape/filter.py + frames.py, lane/p2 @ d9b9065):
  ty le loi noi (webrtcvad) · bang thong · nhac nen / am sac trong khoang lang · so nguoi noi (MFCC, khong co resemblyzer) ·
  vet cat a lang so 0 / b buoc nen on / c nhay am luong / d click · cat dinh · do to. keep_spans = khoang lien mach da tru
  +-1 s quanh moi vet cat, nhac +-2 s, doan im > 120 s.
Ra: data/scrape/cao_vi_dai/meta/loc.jsonl (them dong; bo qua video da co) + frames/<vid>.npz (mat na loi noi / nhac, rms 100 ms).
  taskset -c 33-39 nice -n 10 .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/loc.py"""
import glob, json, os, sys, time

import numpy as np

import zlib

from chung import OUT, BASE, doc_loc

sys.path.insert(0, os.path.join(BASE, "..", "VoiceAudit_dl", "he_thong_p2"))
from v6.scrape import filter as P2F  # noqa: E402
from v6.scrape import frames as FR  # noqa: E402


def phan_tich(path: str, meta: dict) -> dict:
    acc = FR.FrameAccumulator(use_vad=True, keep_windows=True)
    for blk in P2F.decode_blocks(path):
        acc.feed(blk)
    F = acc.finish()
    speech, nf = FR.speech_mask(F)
    spk = P2F.count_speakers(acc.windows, use_model=False)          # khong co resemblyzer -> MFCC (nhu bo cao 24/10)
    res = P2F.decide(F, speech, nf, spk, meta, edge_s=1.0)
    os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "frames", meta["id"] + ".npz"), speech=speech.astype(np.uint8),
                        music=FR.music_mask(F, speech).astype(np.uint8), rms_db=F["rms_db"].astype(np.float16))
    return res


def main():
    sh = os.environ.get("CDD_SHARD")                                        # "i/n": chi xu ly video co crc32(id) % n == i
    si, sn = (int(x) for x in sh.split("/")) if sh else (0, 1)
    out = os.path.join(OUT, "meta", f"loc_s{si}.jsonl" if sh else "loc.jsonl")
    done = {r["id"] for r in doc_loc()}
    gate = {}
    for l in open(os.path.join(OUT, "meta", "giay_phep.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        gate[r["id"]] = r
    for p in sorted(glob.glob(os.path.join(OUT, "raw", "*", "*"))):
        vid = os.path.basename(p).split(".")[0]
        if vid in done or p.endswith(".part") or vid not in gate or zlib.crc32(vid.encode()) % sn != si:
            continue
        t0 = time.time()
        try:
            res = phan_tich(p, {"id": vid, "title": gate[vid].get("title"), "description": gate[vid].get("description")})
        except Exception as ex:  # noqa: BLE001
            res = {"ok": False, "reasons": [f"loi_phan_tich:{str(ex)[:120]}"]}
        res.update(id=vid, raw=os.path.relpath(p, OUT), analyse_s=round(time.time() - t0, 1))
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
        print(vid, res["ok"], res.get("reasons"), res.get("cut_mode"), res.get("keep_hours"), flush=True)


if __name__ == "__main__":
    main()
