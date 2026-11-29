# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: kiem bang ma moi tep sua trong manifest (2.5.4): ngoai vung sua trung TUNG MAU voi wav host (truoc moi dau va sau moi cuoi,
tru doan fade), do dai khop (ghep: + doan chen - doan thay; xoa: - deleted_s), moi cat nam trong khe giua hai tu (khong cat vao tu).
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/kiem_sua.py <manifest.json>"""
import json
import os
import sys

import numpy as np
import soundfile as sf

R = "/data/work/longvnm/local/VoiceAudit_longvnm"
S = __import__("os").environ.get("CVH_S", f"{R}/data/scrape/cao_vi_hoithoai")   # CONTEXT #277: CVH_S = goc khac (vd cao_vi_hoithoai_dz)
SR = 16000


def main():
    recs = json.load(open(sys.argv[1], encoding="utf-8"))
    hosts = {h["file"]: h for h in map(json.loads, open(f"{S}/hosts.jsonl", encoding="utf-8"))}
    bad, n = [], 0
    for r in recs:
        if not r["meta"]["edits"]:
            continue
        n += 1
        e, h = r["meta"]["edits"][0], hosts[r["meta"]["host_file"]]
        x, _ = sf.read(f"{S}/{h['source']}/{h['file']}.wav", dtype="float32")
        y, _ = sf.read(os.path.normpath(os.path.join(R, "data_labels/realistic_v4", r["wav"])), dtype="float32")
        nf = int(SR * e["fade_ms"] / 1000) + 2
        if e["op"] == "xoa_loi":
            ia = int(round(e["joint"] * SR))
            ib = ia + (len(x) - len(y))
            cuts = [e["joint"], e["joint"] + e["deleted_s"]]
        else:
            ia = int(round(e["start"] * SR))
            ib = ia + int(round(e["replaced_s"] * SR))
            cuts = [e["start"], e["start"] + e["replaced_s"]]
            exp = len(x) - (ib - ia) + int(round((e["end"] - e["start"]) * SR))
            if abs(len(y) - exp) > 2:
                bad.append((r["id"], "do_dai"))
                continue
        tail = len(x) - ib
        ok = np.allclose(y[:ia - nf], x[:ia - nf], atol=1e-4) and np.allclose(y[len(y) - tail + nf:], x[ib + nf:], atol=1e-4)
        W = h["words"]
        trong_tu = any(w[1] + 0.01 < t < w[2] - 0.01 for t in cuts for w in W)
        if not ok:
            bad.append((r["id"], "mau_ngoai_vung_sua"))
        if trong_tu:
            bad.append((r["id"], "cat_vao_tu"))
    print(f"{n} tep sua, loi {len(bad)}: {bad[:10]}")


if __name__ == "__main__":
    main()
