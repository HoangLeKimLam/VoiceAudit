# -*- coding: utf-8 -*-
"""cao_en_dai: kiem thao tac co tac dung that (PHU_DU_LIEU §2.5.4), GHI vao manifest (meta.kiem_sua), khong loc ngam.
Moi ban sua so voi wav goc: (1) truoc_giong: mau tu 0,1 s toi start - 60 ms trung tung mau voi goc; (2) do_lech_dai_s: do dai ra - do dai goc
(xoa < 0, chen > 0); (3) muc_tai_moi_db: muc 20 ms tai moc noi (joint / start) so voi pct 90 cua tep goc (am = noi o cho lang).
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.kiem_sua data_labels/v6/p4_cao_en_dai/manifest.json"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import soundfile as sf

from experts.P4 import common as C

SR = 16000


def kiem(x: np.ndarray, y: np.ndarray, e: dict) -> dict:
    """(ham thuan) so do mot ban sua y voi goc x."""
    t = float(e.get("joint", e["start"]))
    n = max(0, int((float(e["start"]) - 0.06) * SR))
    lv = 10 * np.log10(np.percentile(x[: len(x) // 320 * 320].reshape(-1, 320).astype(np.float64).__pow__(2).mean(1), 90) + 1e-12)
    w = y[max(0, int(t * SR) - 160): int(t * SR) + 160].astype(np.float64)
    a = SR // 10   # ham fade cua mo_phong_tay lam mo ca 10-50 ms dau tep -> bo 0,1 s dau khi so
    return {"truoc_giong": bool(np.array_equal(x[a:n], y[a:n])), "do_lech_dai_s": round((len(y) - len(x)) / SR, 3),
            "muc_tai_moi_db": round(float(10 * np.log10((w ** 2).mean() + 1e-12) - lv), 1)}


def main() -> None:
    p = sys.argv[1]
    recs = json.load(open(p, encoding="utf-8"))
    goc = {r["meta"]["host_file"]: r for r in recs if r["kind"] == "nguyen_ban"}
    cache, bad = {}, 0
    for r in recs:
        if r["kind"] == "nguyen_ban":
            continue
        hf = r["meta"]["host_file"]
        if hf not in cache:
            cache.clear()
            cache[hf] = sf.read(os.path.normpath(os.path.join(C.D.V4, goc[hf]["wav"])), dtype="float32")[0]
        y = sf.read(os.path.normpath(os.path.join(C.D.V4, r["wav"])), dtype="float32")[0]
        k = kiem(cache[hf], y, r["meta"]["edits"][0])
        ok = k["truoc_giong"] and ((k["do_lech_dai_s"] < 0) if r["kind"] == "xoa_loi" else (k["do_lech_dai_s"] != 0) if r["kind"] == "ghep_thay" else (k["do_lech_dai_s"] > 0))
        r["meta"]["kiem_sua"] = {**k, "dat": bool(ok)}
        bad += not ok
    json.dump(recs, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    m = [r["meta"]["kiem_sua"]["muc_tai_moi_db"] for r in recs if "kiem_sua" in r["meta"]]
    print(f"{len(m)} ban sua, khong dat {bad}; muc tai moi noi so voi pct90: trung vi {np.median(m):.1f} dB, "
          f"< -20 dB (o cho lang) {np.mean(np.array(m) < -20):.0%}")


if __name__ == "__main__":
    x = np.random.default_rng(0).standard_normal(SR * 10).astype(np.float32) * 0.1
    y = np.concatenate([x[:SR * 5], x[SR * 6:]])
    k = kiem(x, y, {"start": 4.75, "end": 5.25, "joint": 5.0})
    assert k["truoc_giong"] and k["do_lech_dai_s"] == -1.0, k
    main()
