# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: do NHAC NEN nhe duoi loi (bo loc C3 bo sot). Y tuong: trong cac khoang nghi giua tu (>= 0,25 s, khong loi theo
mốc tu ASR), nhac de lai VACH AM SAC (dinh hep noi > 8 dB tren trung vi tan so lan can) va cac vach DOI theo thoi gian (not nhac thay doi);
u dien / quat cung co vach nhung CO DINH. Do tren moi khuc host:
  ti_le_khe_am_sac = so khe co >= 3 dinh 150-4000 Hz / so khe;
  doi_vach = 1 - Jaccard trung binh giua tap dinh (lam tron 2 bin) cua cac khe lien tiep (cao = vach doi = giong nhac).
  diem_nhac = ti_le_khe_am_sac * doi_vach.
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/nhac_nen.py calib     (tren cac host da xem pho)
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/nhac_nen.py tat_ca    -> meta/nhac_nen.jsonl"""
import json
import sys

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

S = __import__("os").environ.get("CVH_S", "/data/work/longvnm/local/VoiceAudit_longvnm/data/scrape/cao_vi_hoithoai")   # CONTEXT #277: CVH_S = goc khac (vd cao_vi_hoithoai_dz)
SR = 16000
NFFT, HOP = 1024, 256


def khe(words, dur, min_s=0.25):
    out = [(w1[2] + 0.03, w2[1] - 0.03) for w1, w2 in zip(words, words[1:]) if w2[1] - w1[2] >= min_s + 0.06]
    return out


def dinh(seg):
    """tap bin dinh am sac trung binh tren doan (ham thuan)."""
    if len(seg) < NFFT:
        return set()
    fr = np.lib.stride_tricks.sliding_window_view(seg, NFFT)[::HOP] * np.hanning(NFFT)
    P = 10 * np.log10((np.abs(np.fft.rfft(fr, axis=1)) ** 2).mean(0) + 1e-12)
    base = median_filter(P, size=31, mode="nearest")
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    pk = [k for k in range(2, len(P) - 2) if 150 <= f[k] <= 4000 and P[k] - base[k] > 8 and P[k] >= P[k - 1] and P[k] >= P[k + 1]]
    if P.max() < -95:          # lang so 0
        return set()
    return {k // 2 for k in pk}


def do(h, blk_s=10.0, q=20):
    """khung yen = 20 % khung nang luong thap nhat (tru lang so 0); pho trung binh khung yen moi khoi 10 s -> tap dinh am sac."""
    x, _ = sf.read(f"{S}/{h['source']}/{h['file']}.wav", dtype="float32")
    fr = np.lib.stride_tricks.sliding_window_view(x, NFFT)[::HOP]
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    ok = e > -90
    if ok.sum() < 50:
        return {"file": h["file"], "diem_nhac": None}
    yen = ok & (e <= np.percentile(e[ok], q))
    spec = np.abs(np.fft.rfft(fr * np.hanning(NFFT), axis=1)) ** 2
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    nb = int(blk_s * SR / HOP)
    sets, npk = [], []
    for i in range(0, len(fr), nb):
        m = yen[i:i + nb]
        if m.sum() < 10:
            continue
        P = 10 * np.log10(spec[i:i + nb][m].mean(0) + 1e-12)
        base = median_filter(P, size=31, mode="nearest")
        pk = {k // 2 for k in range(2, len(P) - 2) if 150 <= f[k] <= 4000 and P[k] - base[k] > 6 and P[k] >= P[k - 1] and P[k] >= P[k + 1]}
        sets.append(pk)
        npk.append(len(pk))
    if len(sets) < 3:
        return {"file": h["file"], "diem_nhac": None}
    jac = [len(a & b) / len(a | b) for a, b in zip(sets, sets[1:]) if a | b]
    doi = 1 - float(np.mean(jac)) if jac else 0.0
    return {"file": h["file"], "n_khoi": len(sets), "dinh_tb": round(float(np.mean(npk)), 2), "doi_vach": round(doi, 3),
            "diem_nhac": round(float(np.mean(npk)) * doi, 3)}


if __name__ == "__main__":
    H = {h["file"]: h for h in map(json.loads, open(f"{S}/hosts.jsonl", encoding="utf-8"))}
    if sys.argv[1] == "calib":
        nhac = ["yt_P9MlpHqppvA_c00", "yt_3wYBz2gfLc4_c01", "yt_X6HM_AIctsU_c00", "yt_zlIdGTlBhQk_c00", "yt_3wYBz2gfLc4_c00"]
        sach = ["yt_C0oVx3hDog8_c01", "yt_Rwh4jZhaAN0_c03", "yt_1P3WZ5rXzVE_c00", "yt_vOy_b7UT1Ao_c01", "yt_jmzITY0ZHqw_c00",
                "yt_IKMi79aVWik_c00", "yt_8G_7RISCmi4_c00", "yt_r7p38GLIMXo_c01", "datahive_vi_000003_c03"]
        for nh, ds in (("NHAC", nhac), ("SACH", sach)):
            for f in ds:
                if f in H:
                    print(nh, do(H[f]))
    else:
        with open(f"{S}/meta/nhac_nen.jsonl", "w", encoding="utf-8") as fo:
            for h in H.values():
                fo.write(json.dumps(do(h)) + "\n")
