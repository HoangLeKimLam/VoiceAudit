# -*- coding: utf-8 -*-
"""H3 buoc 1 (CONTEXT #241): bo nghe MU cho P0 — tep "that" natvi (b) (kind nguyen_ban, goc, khong VSS, khong lockbox) co diem ghep REF cao nhat
(TB 3 seed nen) + doi chung ngau nhien cung nguon. Moi tep MOT doan 7 s: tep duoi cat quanh dinh REF seed 0; doi chung cat quanh vi tri ngau nhien
(seed 1211). Xao tron, dat ma 01..30; KHONG ghi id / diem / loai trong ten tep hay README. Khoa ghi tep rieng.
Claude KHONG nghe / phan tich am thanh bo nay: chi cat theo moc.
  python experts/P4/n1112/h3_duoi/bo_nghe.py --n 15 --ra gui_P0_1211/bo_nghe_duoi_vi"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import zipfile

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
OOF = os.path.join(KHO, "experts", "P4", "oof")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
SR, DT, LEN = 16000, 0.02, 7.0


def main() -> None:
    import soundfile as sf
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=15); ap.add_argument("--ra", required=True)
    a = ap.parse_args()
    man = json.load(open(os.path.join(KHO, "data_labels", "v6", "natvi", "manifest.json"), encoding="utf-8"))
    ok = {e["id"]: e for e in man if e["kind"] == "nguyen_ban" and e["cfg"] == "goc" and not e["meta"].get("level2")
          and e["meta"].get("source") != "vss" and not e["meta"].get("lockbox") and not e["meta"].get("tam_loai") and not e["meta"].get("chinh_sach")}
    G = [pickle.load(open(os.path.join(OOF, f"q02_zwx_{s}.pkl"), "rb")) for s in SEEDS]
    ids = [i for i in ok if all(i in g for g in G)]
    mx = {i: float(np.mean([np.asarray(g[i], np.float32)[:, 0].max() for g in G])) for i in ids}
    duoi = sorted(ids, key=lambda i: -mx[i])[: a.n]
    rng = np.random.default_rng(1211)
    nguon = [ok[i]["meta"].get("source") for i in duoi]
    thap = [i for i in ids if mx[i] < np.median(list(mx.values())) and i not in duoi]
    dc = []
    for s in nguon:                                                     # doi chung: cung nguon voi tung tep duoi, diem thap
        c = [i for i in thap if ok[i]["meta"].get("source") == s and i not in dc]
        dc.append(c[rng.integers(len(c))] if c else thap[rng.integers(len(thap))])
    ds = [(i, "duoi") for i in duoi] + [(i, "doi_chung") for i in dc]
    thu_tu = rng.permutation(len(ds))
    out = os.path.join(KHO, a.ra); os.makedirs(out, exist_ok=True)
    khoa = ["# KHOÁ bộ nghe «vết cắt trong tệp thật» (natvi) — GỬI RIÊNG, mở sau khi nghe", "",
            f"{a.n} tệp «thật» điểm ghép bản nộp cao nhất (TB 3 seed nền) + {a.n} đối chứng cùng nguồn, điểm < trung vị. Đoạn {LEN:g} s: tệp đuôi cắt quanh đỉnh "
            "seed 0; đối chứng cắt quanh vị trí ngẫu nhiên (seed 1211). Chọn tệp theo điểm mô hình ⇒ chỉ phán quyết người nghe mới dùng được.", "",
            "| mã | loại | id | nguồn | người nói | điểm ghép TB 3 seed | đoạn (s) |", "|---|---|---|---|---|---|---|"]
    for k, idx in enumerate(thu_tu, 1):
        i, loai = ds[idx]; e = ok[i]
        y, sr = sf.read(os.path.normpath(os.path.join(KHO, "data_labels", "realistic_v4", e["wav"])), dtype="float32", always_2d=True)
        y = y.mean(1); assert sr == SR, sr
        dur = len(y) / SR
        if loai == "duoi":
            tc = float(np.argmax(np.asarray(G[0][i], np.float32)[:, 0])) * DT
        else:
            tc = float(rng.uniform(min(LEN / 2, dur / 2), max(dur - LEN / 2, dur / 2)))
        s0 = max(0.0, min(tc - LEN / 2, dur - LEN)); s1 = min(dur, s0 + LEN)
        sf.write(os.path.join(out, f"{k:02d}.wav"), y[int(s0 * SR):int(s1 * SR)], SR, subtype="PCM_16")
        khoa.append(f"| {k:02d} | {loai} | {i} | {e['meta'].get('source')} | {e['meta'].get('person')} | {mx[i]:.3f} | {s0:.1f}–{s1:.1f} |")
    n = len(ds)
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(
        f"# Bộ nghe: {n} đoạn ghi âm\n\nMỗi tệp `01.wav` … `{n:02d}.wav` là một đoạn khoảng {LEN:g} s (16 kHz mono).\n\n"
        "Với mỗi đoạn, nghe rồi ghi một trong ba: **có vết cắt / nối** (nhảy cảnh, nhảy nền, nhảy âm lượng, mất chữ, tiếng bị ghép) · **không** · **không chắc**.\n"
        "Nghe hết rồi mới mở bảng khoá (gửi riêng).\n\n| đoạn | có vết cắt / không / không chắc | ghi chú |\n|---|---|---|\n"
        + "".join(f"| {k:02d} | | |\n" for k in range(1, n + 1)))
    open(os.path.join(os.path.dirname(out), "KHOA_" + os.path.basename(out) + ".md"), "w", encoding="utf-8").write("\n".join(khoa) + "\n")
    with zipfile.ZipFile(out + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(out)):
            z.write(os.path.join(out, f), os.path.join(os.path.basename(out), f))
    print(f"-> {out} ({n} đoạn) + .zip; khoá -> KHOA_{os.path.basename(out)}.md")


if __name__ == "__main__":
    main()
