# -*- coding: utf-8 -*-
"""cao_vi_hoithoai (GPU, qua hang doi): chinh nguong gom cum clustering.threshold cua phan_nguoi tren 8 tep DataHive (luot THAT tu stereo).
Lan 1 (nguong 0,70) tach 2 nguoi thanh 3-4 cum -> thu 0,70 / 0,80 / 0,90 / 1,00. Bao so cum, do dung nguoi cua tu (anh xa cum -> kenh),
noi chong uoc / that -> data/scrape/cao_vi_hoithoai/meta/chinh_nguong.json. Doc tep that tu xu_ly/*.that.json.
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/chinh_nguong.py"""
import glob
import json
import os
import sys

import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phan_nguoi as PN  # noqa: E402
from datahive_that import do_chong_np  # noqa: E402
from xay_host import gan_nguoi  # noqa: E402

S = "/data/work/longvnm/local/VoiceAudit_longvnm/data/scrape/cao_vi_hoithoai"


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(3200 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 20))
    p = PN.pipeline(dev)
    out = []
    for thr in (0.70, 0.80, 0.90, 1.00):
        p.instantiate({**PN.PARAMS, "clustering": {**PN.PARAMS["clustering"], "threshold": thr}})
        for f in sorted(glob.glob(f"{S}/xu_ly/dh_*.that.json")):
            rid = os.path.basename(f)[:-10]
            X = json.load(open(f"{S}/xu_ly/{rid}.json"))
            T = json.load(open(f))["turns"]
            x, _ = sf.read(f"{S}/wav/{rid}.wav", dtype="float32")
            U, _ = PN.diarize(x, device=dev)
            wt, wu = gan_nguoi(X["words"], T), gan_nguoi(X["words"], U)
            ks = {b for b in wu if b}
            mp = {k: max(("kenh0", "kenh1"), key=lambda c: sum(a == c and b == k for a, b in zip(wt, wu))) for k in ks}
            both = [(a, b) for a, b in zip(wt, wu) if a and b]
            o1, s1 = do_chong_np(T, X["dur"])
            o2, s2 = do_chong_np(U, X["dur"])
            out.append({"thr": thr, "id": rid, "cum": len({u[0] for u in U}), "tu_dung_nguoi": round(sum(mp[b] == a for a, b in both) / max(len(both), 1), 4),
                        "chong_that": round(o1 / s1, 4), "chong_uoc": round(o2 / max(s2, 1), 4)})
            print(out[-1], f"VRAM {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB" if dev == "cuda" else "", flush=True)
            torch.cuda.empty_cache() if dev == "cuda" else None
        r = [o for o in out if o["thr"] == thr]
        print(f"== thr {thr}: cum tb {sum(o['cum'] for o in r) / len(r):.2f}, tu dung nguoi tb {sum(o['tu_dung_nguoi'] for o in r) / len(r):.4f}, "
              f"|chong uoc - that| tb {sum(abs(o['chong_uoc'] - o['chong_that']) for o in r) / len(r):.4f}", flush=True)
    json.dump(out, open(f"{S}/meta/chinh_nguong.json", "w"), indent=1)


if __name__ == "__main__":
    main()
