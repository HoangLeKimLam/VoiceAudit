# -*- coding: utf-8 -*-
"""cao_en_dai: ve PNG pho + dang song de Claude KIEM BANG MAT thay nghe tay (P0 cho phep 13/11). CPU.
Tep sua: cua so +-3 s quanh cho sua tren tep SUA (hang 1-2: pho log 0-8 kHz + dang song, vach do = start / end, tim = joint)
         + cung cho tren ban GOC (hang 3-4: vach xanh = doan bi xoa / bi thay [a, b]); tieu de kem loi ASR E / ky vong (kiem_may.jsonl).
Tep that: 3 cua so 6 s ngau nhien (seed theo id).
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.ve_pho <manifest> <ds_id.txt> <thu_muc_png>"""
from __future__ import annotations

import json
import os
import sys
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from experts.P4 import common as C  # noqa: E402
from experts.P4.cao_1113.cao_en_dai.kiem_may import RES  # noqa: E402

SR = 16000


def ve(ax_s, ax_w, z: np.ndarray, t0: float, marks: list[tuple[float, str]]) -> None:
    ax_s.specgram(z + 1e-7, NFFT=512, Fs=SR, noverlap=352, cmap="magma", xextent=(t0, t0 + len(z) / SR), vmin=-130)
    ax_s.set_ylim(0, 8000); ax_s.set_ylabel("Hz")
    ax_w.plot(t0 + np.arange(len(z)) / SR, z, lw=0.4, color="k"); ax_w.set_xlim(t0, t0 + len(z) / SR)
    for t, c in marks:
        for a in (ax_s, ax_w):
            a.axvline(t, color=c, lw=1.0, ls="--")


def main() -> None:
    mf, ds, od = sys.argv[1:4]
    os.makedirs(od, exist_ok=True)
    recs = {r["id"]: r for r in json.load(open(mf, encoding="utf-8"))}
    goc = {r["meta"]["host_file"]: r for r in recs.values() if r["kind"] == "nguyen_ban"}
    km = {json.loads(l)["id"]: json.loads(l) for l in open(RES, encoding="utf-8")} if os.path.exists(RES) else {}
    w = lambda r: os.path.normpath(os.path.join(C.D.V4, r["wav"]))
    for rid in [l.split()[0] for l in open(ds, encoding="utf-8") if l.strip()]:
        r = recs[rid]
        x = sf.read(w(goc[r["meta"]["host_file"]]), dtype="float32")[0]
        if r["kind"] == "nguyen_ban":
            rng = np.random.default_rng(zlib.crc32(rid.encode()))
            fig, ax = plt.subplots(6, 1, figsize=(14, 12), gridspec_kw={"height_ratios": [3, 1] * 3})
            for k, s in enumerate(sorted(rng.uniform(0, len(x) / SR - 6, 3))):
                ve(ax[2 * k], ax[2 * k + 1], x[int(s * SR):int((s + 6) * SR)], s, [])
            o = km.get(rid, {})
            fig.suptitle(f"{rid} (THAT)  nhac {o.get('ti_le_cua_so_nhac')}  cum {o.get('so_cum_giong_10pc')}  sim<0.6 {o.get('ti_le_sim_duoi_0_6')}", fontsize=9)
        else:
            y = sf.read(w(r), dtype="float32")[0]
            e = r["meta"]["edits"][0]
            o = km.get(rid, {})
            if e["op"] == "xoa_loi":
                a = float(e["joint"]); b = a + float(e["deleted_s"]); s0, s1 = a - 3, a + 3
                mk = [(a, "m")]
            else:
                a, en = float(e["start"]), float(e["end"]); s0, s1 = a - 3, en + 3
                b = a + (en - a) - (len(y) - len(x)) / SR if e["op"] == "ghep_thay" else a
                mk = [(a, "r"), (en, "r")]
            s0 = max(0.0, s0)
            fig, ax = plt.subplots(4, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [3, 1, 3, 1]})
            ve(ax[0], ax[1], y[int(s0 * SR):int(s1 * SR)], s0, mk)
            ve(ax[2], ax[3], x[int(s0 * SR):int((b + 3) * SR)], s0, [(a, "c"), (b, "c")])   # cung ngu canh tren ban goc
            ax[0].set_title(f"SUA {e['op']} {e.get('vi_tri')}  E: {o.get('E', '')[:110]}", fontsize=8, loc="left")
            ax[2].set_title(f"GOC  ky vong: {o.get('ky_vong', '')[:110]}  | wer_kv {o.get('wer_ky_vong')} wer_cs {o.get('wer_chua_sua')} ncc {o.get('ncc_doan_cho')}", fontsize=8, loc="left")
            fig.suptitle(rid, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(od, rid + ".png"), dpi=70)
        plt.close(fig)
        print(rid, flush=True)


if __name__ == "__main__":
    main()
