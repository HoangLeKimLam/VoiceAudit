# -*- coding: utf-8 -*-
"""24/11 (CONTEXT #408): tim DOAN LANG SO (chuoi mau int16 khong doi >= MIN ms) nam GIUA tep, cho moi tep natvi / naten cfg goc.
  python lang_so.py quet  -> cache/n1124_day_a1/lang_so.pkl {id: [(t0, t1, muc_truoc_dB, muc_sau_dB)]}  (muc = RMS 30 ms ke ben, dBFS)
  python lang_so.py selftest"""
import os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1124_day_a1"); MIN = 0.005


def doan_phang(x: np.ndarray, sr: int = 16000, mn: float = MIN, mep: float = 0.05) -> list:
    """x int16 -> [(t0, t1, dB truoc, dB sau)] cac chuoi mau KHONG DOI dai >= mn giay, khong cham `mep` giay dau / cuoi tep."""
    d = np.r_[True, np.diff(x.astype(np.int32)) != 0, True]; e = np.flatnonzero(d); out = []
    db = lambda v: 20 * np.log10(np.sqrt(np.mean((v.astype(np.float64) / 32768) ** 2)) + 1e-9) if len(v) else -180.0  # noqa: E731
    k = np.flatnonzero(np.diff(e) >= mn * sr)                              # vector hoa: chi duyet cac chuoi du dai
    for a, b in zip(e[k], e[k + 1]):
        if a > mep * sr and b < len(x) - mep * sr:
            w = int(0.03 * sr); out.append((a / sr, b / sr, round(db(x[max(a - w, 0):a]), 1), round(db(x[b:b + w]), 1)))
    return out


def selftest():
    x = (np.random.default_rng(0).normal(0, 3000, 16000)).astype(np.int16); x[8000:8200] = 0; x[:300] = 0
    r = doan_phang(x); assert len(r) == 1 and abs(r[0][0] - 0.5) < 1e-3 and abs(r[0][1] - 0.5125) < 1e-3 and r[0][2] > -30, r
    x[8000:8040] = 5; assert len(doan_phang(x)) == 1 and not doan_phang(x[:8100])
    print("selftest dat")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest(); sys.exit()
    import soundfile as sf
    from experts.P4 import common as C
    items = C.items_nat(); out = {}
    for i, v in items.items():
        if v["set"] in C.NAT and v["cfg"] == "goc" and v.get("wav") and v["meta"].get("lang") in ("vi", "en"):
            x, sr = sf.read(v["wav"], dtype="int16"); assert sr == 16000
            out[i] = doan_phang(x if x.ndim == 1 else x[:, 0])
    pickle.dump(out, open(os.path.join(CD, "lang_so.pkl"), "wb")); print(len(out), "tep;", sum(bool(v) for v in out.values()), "tep co doan phang >= 5 ms giua tep")
