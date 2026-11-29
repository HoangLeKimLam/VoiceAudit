# -*- coding: utf-8 -*-
"""cao_vi_hoithoai buoc kiem ban goc sach (CPU): dung NGUYEN bo loc C1-C8 cua chuoi cao he thong (v6/scrape/filter.py + frames.py, lane/p2,
ban chi doc o VoiceAudit_dl/he_thong_p2; khong sua, khong ghi vao do) tren tung wav: ty le loi, bang thong, nhac, vet cat (a lang so 0,
b buoc nen, c nhay am luong, d click), cat dinh, muc -> meta/loc.jsonl {id, ok, reasons, flags, cuts, keep_spans, ...}.
Bo C4 (dem nguoi bang resemblyzer: khong co; dem nguoi lam o xu_ly.py). Chay lai an toan (bo id da co).
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/loc.py"""
import glob
import json
import os
import sys

P2 = "/data/work/longvnm/local/VoiceAudit_dl/he_thong_p2"
sys.path.insert(0, P2)
from v6.scrape import filter as FL  # noqa: E402
from v6.scrape import frames as FR  # noqa: E402

S = "/data/work/longvnm/local/VoiceAudit_longvnm/data/scrape/cao_vi_hoithoai"


def main():
    out = f"{S}/meta/loc.jsonl"
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    info = {}
    if os.path.exists(f"{S}/meta/info.jsonl"):
        info = {d["id"]: d for d in map(json.loads, open(f"{S}/meta/info.jsonl", encoding="utf-8"))}
    for w in sorted(glob.glob(f"{S}/wav/*.wav")):
        rid = os.path.basename(w)[:-4]
        if rid in done:
            continue
        acc = FR.FrameAccumulator(use_vad=True, keep_windows=False)
        for blk in FL.decode_blocks(w):
            acc.feed(blk)
        F = acc.finish()
        speech, nf = FR.speech_mask(F)
        m = info.get(rid, {})
        res = FL.decide(F, speech, nf, {"n_spk_est": None, "dominant_share": None, "spk_method": None},
                        {"title": m.get("title"), "description": m.get("description")}, edge_s=1.0)
        res["music_runs"] = [[round(a * FR.FR_S, 2), round(b * FR.FR_S, 2)] for a, b in FR.runs(FR.music_mask(F, speech))]
        res["id"] = rid
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False, default=float) + "\n")
        print(rid, res["ok"], res["reasons"], f"cuts/h {res['cuts_per_hour']}", f"giu {res['keep_hours']} h", flush=True)


if __name__ == "__main__":
    main()
