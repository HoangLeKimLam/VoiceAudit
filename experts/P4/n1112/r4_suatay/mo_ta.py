# -*- coding: utf-8 -*-
"""r4_suatay buoc 2 — thong ke MO TA moi noi 03 (khong chon gi tren p4_suatay_claude). Moi thao tac 03 cua tep goc:
  dlen   : ghep = do dai doan dan (end - start); xoa = (khong co do dai xoa chung) -> so tu xoa n_words / so tu cua chuoi 'deleted'
  nw     : so tu doan dan / doan xoa
  fade   : fade_ms (dev, mophong) | 10 / 0 (claude: tu ke_hoach muot)
  db_cut : RMS +-10 ms tai moi noi (dB so p95 khung 20 ms cua tep) -> cat trong lang hay trong loi
  dip    : min nang luong khung 5 ms trong +-15 ms tru trung vi khung 5 ms trong +-150 ms (ho do fade)
  step   : |dB [-150, -20] ms - dB [+20, +150] ms| (lech am luong hai ben moi)
  sjump  : khoang cach log-mel 60 ms truoc / sau moi noi, chia trung vi cung dai luong o moi vi tri 100 ms trong tep (z thoi)
  floor  : p10 khung 20 ms - p95 (san nhieu), dur, pos (vi tri tuong doi)
  python experts/P4/n1112/r4_suatay/mo_ta.py --n 300 --out <pkl>"""
import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402

SR = 16000
BO = {"claude": "p4_suatay_claude", "mophong": "p4_suatay_mophong", "natvi": "natvi", "naten": "naten"}


def edb(x):
    return 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12)


def fr(x, h):
    n = len(x) // h
    return 10 * np.log10((x[:n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)


def logmel(x):
    import librosa
    return np.log(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=512, hop_length=160, n_mels=40) + 1e-8).T   # 10 ms


def dac_trung(x, ts):
    f20 = fr(x, 320); R = np.percentile(f20, 95); f5 = fr(x, 80); M = logmel(x)
    d = lambda k: float(np.linalg.norm(M[max(0, k - 6):k].mean(0) - M[k:k + 6].mean(0))) if 6 <= k <= len(M) - 6 else np.nan  # noqa: E731
    ref = np.nanmedian([d(k) for k in range(6, len(M) - 6, 10)])
    out = []
    for t in ts:
        c = int(t * SR); k5 = c // 80
        loc = f5[max(0, k5 - 30):k5 + 30]; near = f5[max(0, k5 - 3):k5 + 3]
        out.append(dict(db_cut=edb(x[max(0, c - 160):c + 160]) - R, dip=float(near.min() - np.median(loc)) if len(near) and len(loc) else np.nan,
                        step=abs(edb(x[max(0, c - 2400):max(1, c - 320)]) - edb(x[c + 320:c + 2400])), sjump=d(int(t * 100)) / ref))
    return out, float(np.percentile(f20, 10) - R)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300); ap.add_argument("--out", required=True)
    a = ap.parse_args(); rng = np.random.default_rng(0); rows = []
    plan = {}
    from experts.P4 import claude_sua_tay as CS
    for p in json.load(open(f"{CS.GOI}/_claude/ke_hoach.json", encoding="utf-8")):
        plan[f"p4_suatay_claude_{p['goc']}_claude_{p['kieu']}"] = p
    for bo, man in BO.items():
        R = [r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", man, "manifest.json"), encoding="utf-8"))
             if not r["meta"].get("lockbox") and r.get("cfg", "goc") == "goc" and r["kind"].startswith(("ghep_thay", "ghep_chen", "xoa_loi"))
             and r["meta"].get("edits") and r["meta"].get("source") != "vss"]
        if bo in ("natvi", "naten"):
            by = collections.defaultdict(list)
            for r in R:
                by[r["kind"]].append(r)
            R = [v[j] for v in by.values() for j in rng.choice(len(v), min(a.n, len(v)), replace=False)]
        for r in R:
            e = [e for e in r["meta"]["edits"] if str(e.get("level2", "")).startswith("03")][0]
            x, sr = sf.read(os.path.normpath(os.path.join(C.D.V4, r["wav"])), dtype="float32")
            x = x.mean(1) if x.ndim > 1 else x
            xoa = e["op"].startswith("xoa")
            ts = [e.get("joint", (e["start"] + e["end"]) / 2)] if xoa else [e["start"], e["end"]]
            ft, floor = dac_trung(x, ts)
            if bo == "claude":
                p = plan.get(r["id"], {}); fade = 10.0 if p.get("muot") else 0.0; dw = "cung_ban_ghi" if p.get("nguon") == "cung_tep" else "ban_ghi_khac"
            else:
                fade = e.get("fade_ms"); dw = e.get("donor_where") or ("ban_ghi_khac" if e.get("donor_file") else None)
            txt = e.get("deleted") if xoa else e.get("inserted")
            nw = e.get("n_words") or (len(str(txt).split()) if txt else np.nan)
            kind = r["kind"]; muc = kind.split("_")[-1] if kind.count("_") == 2 else "thuong"
            rows.append(dict(bo=bo, id=r["id"], lang=r["meta"]["lang"], op=e["op"].split("_")[-1] if not xoa else "xoa", muc=muc, fade=fade, donor=dw,
                             dlen=np.nan if xoa else e["end"] - e["start"], dels=e.get("deleted_s", np.nan), nw=nw, dur=len(x) / SR,
                             pos=ts[0] / (len(x) / SR), floor=floor, **{k: max(f[k] for f in ft) if k != "dip" else min(f[k] for f in ft) for k in ft[0]}))
        print(bo, len(R), flush=True)
    pickle.dump(rows, open(a.out, "wb"))


if __name__ == "__main__":
    main()
