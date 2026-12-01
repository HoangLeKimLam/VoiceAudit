# -*- coding: utf-8 -*-
"""P5 · Bo TANG CUONG 'nhoe dau van tay' (30/11) — CHI dung noi bo de hoc / thi nghiem, KHONG nop.
Lay ~N tep hoc (nua co giong may cua cong cu HOC, nua khong co may: ghep giong that / that VIVOS / LibriSpeech), cho CA tep qua
codec than kinh EnCodec 24 kHz (facebook/encodec_24khz, bitrate ngau nhien 1,5 / 3 / 6 / 12 kbps), ve lai 16 kHz, GIU NGUYEN nhan
va moc thoi gian (EnCodec giu do dai). Muc dich: ca hai lop deu mang dau vet bo giai ma EnCodec -> mo hinh khong the dua vao
dau van tay rieng cua bo giai ma, phai hoc dau hieu chung; do bang thuoc giu lai tung ho (experts/P5/e6_l4/lofo_cham.py).
CANH BAO NHAN: 'giong that qua codec than kinh = that' CHUA duoc P0 chot (lanes/P5/DU_LIEU.md khong noi) -> bo nay mang
meta.tang_cuong = 'nhoe_encodec', meta.khong_nop = True. Tranh DAC (de danh Zonos lam cong cu chua thay sau nay).
  python experts/P5/du_lieu/nhoe_codec.py [--n 3000] [--seed 30]"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from v6.data import lockbox as LB  # noqa: E402

V6 = os.path.join(BASE, "data_labels", "v6")
OUT = os.path.join(V6, "p5_nhoe")
MAY = ("ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en")
KHONG = ("p5_ghep_that_doi", "p5_vivos_that", "p5_libri_that")
BW = [1.5, 3.0, 3.0, 6.0, 6.0, 12.0]


def pool(sets, may: bool, held: set) -> dict:
    out = {"vi": [], "en": []}
    for s in sets:
        for e in json.load(open(os.path.join(V6, s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            is_may = "03_chen_giong_may" in (m.get("level2") or [])
            if is_may != may or LB.heldout_role(m) or (set(LB.engines_of(m)) & held) or m.get("lockbox_v2"):
                continue
            out[m.get("lang", "vi")].append((s, e))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=30)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    held = LB.heldout_engines()
    chon = []
    for may, sets in ((True, MAY), (False, KHONG)):
        P = pool(sets, may, held)
        for lg in ("vi", "en"):
            k = min(len(P[lg]), a.n // 4)
            chon += rng.sample(P[lg], k)
            print(("may" if may else "khong may"), lg, f"{k}/{len(P[lg])}", flush=True)
    import torch
    from transformers import EncodecModel
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    m = EncodecModel.from_pretrained("facebook/encodec_24khz").eval()
    man_p = os.path.join(OUT, "manifest.json")
    man = {e["id"]: e for e in json.load(open(man_p, encoding="utf-8"))} if os.path.exists(man_p) else {}
    for k, (s, e) in enumerate(chon):
        nid = e["id"] + "__enc"
        if nid in man:
            continue
        y, sr = sf.read(os.path.normpath(os.path.join(V6, e["wav"].replace("../v6/", ""))), dtype="float32")
        y = y.mean(1) if y.ndim > 1 else y
        x = resample_poly(y, 3, 2).astype(np.float32) if sr == 16000 else resample_poly(y, 24000, sr).astype(np.float32)
        bw = rng.choice(BW)
        with torch.no_grad():
            enc = m.encode(torch.from_numpy(x)[None, None], bandwidth=bw)
            z = m.decode(enc.audio_codes, enc.audio_scales)[0][0, 0].numpy()[: len(x)]
        z = resample_poly(z, 2, 3).astype(np.float32)[: len(y)]
        if len(z) < len(y):
            z = np.pad(z, (0, len(y) - len(z)))
        pk = float(np.abs(z).max()) + 1e-9
        if pk > 0.99:
            z = z * (0.99 / pk)
        kind = e["kind"] + "__enc"
        os.makedirs(os.path.join(OUT, kind), exist_ok=True)
        sf.write(os.path.join(OUT, kind, nid + ".wav"), z, 16000, subtype="PCM_16")
        meta = dict(e["meta"])
        meta.update(tang_cuong="nhoe_encodec", nhoe={"codec": "facebook/encodec_24khz", "bw_kbps": bw, "src_set": s, "src_id": e["id"]},
                    khong_nop=True, src_set=s)
        man[nid] = {"id": nid, "kind": kind, "cfg": e.get("cfg", "goc"), "src": e.get("src", e["id"]),
                    "wav": f"../v6/p5_nhoe/{kind}/{nid}.wav", "meta": meta}
        if (k + 1) % 200 == 0:
            json.dump(list(man.values()), open(man_p, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"  {k + 1}/{len(chon)}", flush=True)
    json.dump(list(man.values()), open(man_p, "w", encoding="utf-8"), ensure_ascii=False)
    print("xong", len(man), "tep ->", OUT)


if __name__ == "__main__":
    main()
