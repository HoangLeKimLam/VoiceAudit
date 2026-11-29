# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: ve PNG de Claude NHIN thay nghe (P0 cho phep 13/11): pho mel (log) + dang song, cua so +-3 s quanh cho sua
(do = mep cho sua / joint, xanh = ranh luot noi theo host da doi sang truc thoi gian tep sua, chu = nguoi + tu ASR moc host).
Tep that: 3 cua so 6 s ngau nhien (3 hang). Ra data/scrape/cao_vi_hoithoai/meta/pho/<id>.png
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/ve_pho.py <danh_sach_id.txt> <manifest.json> [manifest ...]"""
import json
import os
import sys

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

R = "/data/work/longvnm/local/VoiceAudit_longvnm"
S = f"{R}/data/scrape/cao_vi_hoithoai"
SR = 16000
OUT = f"{S}/meta/pho"


def doi_truc(t, e):
    """thoi diem host -> truc tep sua (sau cho sua dich theo do dai them / bot)."""
    if e["op"] == "xoa_loi":
        return t if t <= e["joint"] else (t - e["deleted_s"] if t >= e["joint"] + e["deleted_s"] else None)
    a, b = e["start"], e["start"] + e.get("replaced_s", 0.0)
    return t if t <= a else (t + (e["end"] - e["start"]) - (b - a) if t >= b else None)


def panel(ax_s, ax_w, y, t0, t1, marks, turns, words, title):
    seg = y[max(0, int(t0 * SR)):int(t1 * SR)]
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=seg, sr=SR, n_fft=512, hop_length=80, n_mels=80), ref=np.max)
    ax_s.imshow(M, origin="lower", aspect="auto", extent=[t0, t0 + len(seg) / SR, 0, 80], cmap="magma", vmin=-80)
    ax_w.plot(t0 + np.arange(len(seg)) / SR, seg, lw=0.4, color="k")
    ax_w.set_xlim(t0, t0 + len(seg) / SR)
    for ax in (ax_s, ax_w):
        for t, c in marks:
            ax.axvline(t, color=c, lw=1.2)
        for k, a, b in turns:
            for t in (a, b):
                if t0 <= t <= t1:
                    ax.axvline(t, color="cyan", lw=0.6, ls="--")
    for k, a, b in turns:
        m = (max(a, t0) + min(b, t1)) / 2
        if t0 <= m <= t1:
            ax_s.text(m, 74, k[-2:], color="cyan", fontsize=7, ha="center")
    for w, a, b in words:
        if t0 <= a <= t1:
            ax_w.text(a, ax_w.get_ylim()[1] * 0.8, w, fontsize=6, rotation=60)
    ax_s.set_title(title, fontsize=8)


def ve(r, h):
    w_host = f"{S}/{h['source']}/{h['file']}.wav"
    if r["meta"]["edits"]:
        e = r["meta"]["edits"][0]
        y, _ = sf.read(os.path.normpath(os.path.join(R, "data_labels/realistic_v4", r["wav"])), dtype="float32")
        c0 = e.get("joint", e["start"])
        c1 = e.get("joint", e["end"])
        t0, t1 = max(0, c0 - 3), min(len(y) / SR, c1 + 3)
        tt = []
        for k, a, b in h["turns"]:
            a2, b2 = doi_truc(a, e), doi_truc(b, e)
            if a2 is not None or b2 is not None:
                tt.append([k, a2 if a2 is not None else c0, b2 if b2 is not None else c0])
        ww = [[w, doi_truc(a, e), 0] for w, a, b in h["words"] if doi_truc(a, e) is not None]
        marks = [(e["joint"], "red")] if "joint" in e else [(e["start"], "red"), (e["end"], "red")]
        fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        info = (f"xoa luot {e['deleted_spk'][-2:]} {e['deleted_s']:.2f}s" if e["op"] == "xoa_loi"
                else f"{e['op']} cho {e['donor_spk'][-2:]} -> luot {e['target_spk'][-2:]}")
        panel(ax[0], ax[1], y, t0, t1, marks, tt, ww, f"{r['id']} | {info}")
    else:
        y, _ = sf.read(w_host, dtype="float32")
        rng = np.random.default_rng(abs(hash(r["id"])) % 2 ** 32)
        fig, ax = plt.subplots(6, 1, figsize=(12, 11))
        for i in range(3):
            t0 = float(rng.uniform(0, max(0.0, len(y) / SR - 6)))
            panel(ax[2 * i], ax[2 * i + 1], y, t0, t0 + 6, [], h["turns"], h["words"], f"{r['id']} | that, cua so {i + 1} @ {t0:.1f}s")
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{r['id']}.png"
    fig.savefig(p, dpi=80)
    plt.close(fig)
    return p


def main():
    ids = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
    recs = {r["id"]: r for mf in sys.argv[2:] for r in json.load(open(mf, encoding="utf-8"))}
    hosts = {h["file"]: h for h in map(json.loads, open(f"{S}/hosts.jsonl", encoding="utf-8"))}
    for i in ids:
        print(ve(recs[i], hosts[recs[i]["meta"]["host_file"]]), flush=True)


if __name__ == "__main__":
    main()
