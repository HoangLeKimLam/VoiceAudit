# -*- coding: utf-8 -*-
"""Ve PNG de Claude NHIN thay nghe (P0 cho phep 13/11): moi ban ghi 1 hinh, 3 hang (moi hang = song am + pho mel log, cua so 6 s):
tep sua: +-3 s quanh tung cho sua (vach do = start / end, vach vang = joint xoa); tep that: 3 cua so 6 s ngau nhien (seed 13).
Vao: nghe_tay.tsv (24 tep) + moi ban ghi kenh Luan Sach. Ra data_labels/v6/p4_cao_vi_dai/kiem_pho/<id>.png
  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/ve.py [danh_sach.tsv]"""
import json, os, random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SET = os.path.join(BASE, "data_labels", "v6", "p4_cao_vi_dai")
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
SR = 16000
LUAN_SACH = "yt:UCqaZQy8Eh5vhgMkj9KZRaew"


def mel(seg):
    import librosa
    m = librosa.feature.melspectrogram(y=seg, sr=SR, n_fft=1024, hop_length=160, n_mels=80, fmax=8000)
    return librosa.power_to_db(m, ref=np.max)


def ve(r, out):
    y, _ = sf.read(os.path.normpath(os.path.join(V4, r["wav"])), dtype="float32")
    if r["kind"] == "nguyen_ban":
        rng = random.Random(13)
        wins = [(t, t + 6, []) for t in sorted(rng.uniform(1, len(y) / SR - 7) for _ in range(3))]
    else:
        wins = []
        for e in r["meta"]["edits"]:
            marks = [(e["start"], "r"), (e["end"], "r")] + ([(e["joint"], "y")] if "joint" in e else [])
            wins.append((e["start"] - 3, e["end"] + 3, marks))
    fig, ax = plt.subplots(6, 1, figsize=(13, 12), gridspec_kw={"height_ratios": [1, 2] * 3})
    for k, (a, b, marks) in enumerate(wins):
        a = max(0.0, a)
        seg = y[int(a * SR):int(b * SR)]
        t = a + np.arange(len(seg)) / SR
        ax[2 * k].plot(t, seg, lw=0.4, color="k")
        ax[2 * k].set_xlim(a, b)
        ax[2 * k].set_title(f"{r['id']}  cua so {k + 1}: {a:.2f}-{b:.2f} s" + (f"  ({r['meta']['edits'][k]['op']}, {r['meta']['edits'][k].get('noi')})" if marks else ""), fontsize=9)
        ax[2 * k + 1].imshow(mel(seg), origin="lower", aspect="auto", extent=[a, b, 0, 80], cmap="magma")
        for x0, c in marks:
            for q in (ax[2 * k], ax[2 * k + 1]):
                q.axvline(x0, color=c, lw=1.0, ls="--")
    plt.tight_layout()
    fig.savefig(out, dpi=60)
    plt.close(fig)


def main():
    recs = {r["id"]: r for r in json.load(open(os.path.join(SET, "manifest.json"), encoding="utf-8"))}
    import sys
    if len(sys.argv) > 1:                                                   # danh sach rieng (vd nghe_tay_lo2b.tsv)
        ids = [l.split("\t")[0] for l in open(sys.argv[1], encoding="utf-8")][1:]
    else:
        ids = [l.split("\t")[0] for l in open(os.path.join(SET, "nghe_tay.tsv"), encoding="utf-8")][1:]
        ids += [i for i, r in recs.items() if r["meta"]["person"] == LUAN_SACH and i not in ids]
    os.makedirs(os.path.join(SET, "kiem_pho"), exist_ok=True)
    for i in ids:
        ve(recs[i], os.path.join(SET, "kiem_pho", i + ".png"))
    print(len(ids), "hinh ->", os.path.join(SET, "kiem_pho"))


if __name__ == "__main__":
    main()
