# -*- coding: utf-8 -*-
"""k10_nguong (11/11) — tap HOC am kho vi cho FT (ft4_am.py): cua so 12 s tep that YouTube vi DA BIEN TAP tu YODAS2 vi000 shard 1 (CC BY 3.0),
BO HAN 150 video da boc cho bo cham p4_that_ngoai_yodas2 (tai tao dung phep boc cua e4_that_ngoai.dung_hoi_thoai) -> p4_that_ngoai_yodas2 van la
bo bao vu oan NGOAI MAU cho nhanh FT. Cung loc tu khoa / ti le chu co dau, <= 3 cua so / video, >= 50 % la loi, kiem lockbox Guard.
Ghi CHI vao experts/P4/cache/n1011_k10_nguong/hoc_yodas2/ (manifest.json + wav 16 kHz). CPU.
  python experts/P4/n1011/k10_nguong/dung_yodas.py [--n-video 300]"""
import argparse
import io
import json
import os
import random
import sys
import tarfile

import numpy as np
import soundfile as sf

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, BASE)
from experts.P4 import e4_that_ngoai as E  # noqa: E402

OUT = os.path.join(BASE, "experts", "P4", "cache", "n1011_k10_nguong", "hoc_yodas2")
DAU = "ăâđêôơưạảãáàặẳẵắằậẩẫấầẹẻẽéèệểễếềịỉĩíìọỏõóòộổỗốồợởỡớờụủũúùựửữứừỵỷỹýỳ"


def main() -> None:
    from scipy.signal import resample_poly
    from v6.data.lockbox import Guard
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-video", type=int, default=300)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    out = a.out
    raw = os.path.join(E.RAW, "yodas2")
    txt = {d["audio_id"]: " ".join(d["text"].values()).lower() for d in json.load(open(os.path.join(raw, "00000001.json"), encoding="utf-8"))}
    ok = {k for k, t in txt.items() if not any(w in t for w in E.CAM) and sum(ch in DAU for ch in t) > 0.03 * max(len(t), 1)}
    cham = {r["meta"]["person"].split(":", 1)[1] for r in json.load(open(os.path.join(BASE, "data_labels", "v6", "p4_that_ngoai_yodas2", "manifest.json"), encoding="utf-8"))}
    os.makedirs(out, exist_ok=True)
    g = Guard(set_name="k10_hoc_yodas2", allow_unknown_ids=True)
    rng, recs, nv = random.Random(10), [], 0
    with tarfile.open(os.path.join(raw, "00000001.tar.gz")) as t:
        ms = [m for m in t.getmembers() if m.name.endswith(".wav") and os.path.basename(m.name)[:-4] in ok]
    random.Random(9).shuffle(ms)                                      # = phep boc cua bo cham
    da_cham = {os.path.basename(m.name)[:-4] for m in ms[:150]} | cham
    pick = [os.path.basename(m.name)[:-4] for m in ms[150:] if os.path.basename(m.name)[:-4] not in da_cham][:a.n_video]
    bo, pick = len(ms) - 150 - len(pick), set(pick)
    with tarfile.open(os.path.join(raw, "00000001.tar.gz"), "r|gz") as t:  # doc tuan tu MOT lan (gz khong nhay ngau nhien duoc)
        for m in t:
            k = os.path.basename(m.name)[:-4]
            if not m.name.endswith(".wav") or k not in pick:
                continue
            x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32")
            x = x.mean(1) if x.ndim > 1 else x
            x = resample_poly(x, 16000, sr).astype(np.float32) if sr != 16000 else x
            n0 = len(recs)
            for s in E.cua_so(x, rng, 3):
                rid = f"k10y_{k}_{int(s * 100):06d}"
                meta = {"lang": "vi", "source": "ngoai_yodas2_hoc", "person": f"yodas2:{k}", "speaker": f"yodas2:{k}", "license": "CC-BY-3.0",
                        "url": "https://huggingface.co/datasets/espnet/yodas2 (vi000 shard 1)", "codec_goc": "pcm 24 kHz (YouTube, DA BIEN TAP)",
                        "level1": ["01_nguyen_ban"], "level2": [], "edits": [], "cua_so_s": round(s, 2), "vai_tro": "hoc_am_k10"}
                if g.why({"id": rid, "meta": meta}) is not None:
                    continue
                p = os.path.join(out, rid + ".wav")
                sf.write(p, x[int(s * 16000):int((s + 12.0) * 16000)], 16000, subtype="PCM_16")
                recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": rid, "wav": p, "meta": meta})
            nv += len(recs) > n0
    assert not ({r["meta"]["person"] for r in recs} & {f"yodas2:{c}" for c in da_cham}), "trung video bo cham"
    json.dump(recs, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(recs)} cua so tu {nv} video (bo {bo} video trung bo cham; {len(ok)}/{len(txt)} video qua loc) -> {out}/manifest.json")


if __name__ == "__main__":
    main()
