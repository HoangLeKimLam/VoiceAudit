# -*- coding: utf-8 -*-
"""P2 — TAI DIEM NO CO GI: voi moi tep goc co mot cum dong doan lap lai qua nhieu dieu kien (xem ai_no.py), do tren BAN GOC:
  - do giong nhau ve giong noi (vector Resemblyzer) giua cua so quanh diem no va phan con lai cua tep,
  - muc nang luong (dB) va trong tam pho cua cua so do,
roi xep hang so voi MOI cua so khac cua chinh tep do (phan vi trong tep). Phan vi thap ve do giong giong = tai do giong khac han phan con lai.

  PYTHONPATH=.cache/gpu_lib python lanes/P2/lanh_tinh/diem_no.py [--tag _p2_lanh_gpu] [--min-cum 5]"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import ai_no as A  # noqa: E402

SR = 16000
WIN_S, HOP_S = 1.6, 0.2          # cua so do vector giong; buoc truot
GUARD_S = 0.4                    # phan «con lai» cach cua so it nhat chung nay


def cua_so(n: int) -> list[tuple[int, int]]:
    w, h = int(WIN_S * SR), int(HOP_S * SR)
    return [(s, s + w) for s in range(0, max(1, n - w + 1), h)]


def phan_vi(vals: np.ndarray, i: int) -> float:
    """Phan vi (0-100) cua vals[i] trong vals: 0 = thap nhat."""
    return float((vals < vals[i]).mean() * 100)


def do_tep(y: np.ndarray, enc, t_no: float) -> dict:
    """Voi moi cua so: cosine(vector cua so, vector phan con lai), RMS dB, trong tam pho. Tra phan vi cua cua so gan diem no nhat."""
    from resemblyzer import preprocess_wav  # noqa: F401  (kiem co thu vien)
    wins = cua_so(len(y))
    g = int(GUARD_S * SR)
    sims, rms, cen = [], [], []
    for a, b in wins:
        rest = np.concatenate([y[:max(0, a - g)], y[min(len(y), b + g):]])
        ea, er = enc.embed_utterance(y[a:b]), enc.embed_utterance(rest)
        sims.append(float(np.dot(ea, er) / (np.linalg.norm(ea) * np.linalg.norm(er) + 1e-9)))
        seg = y[a:b]
        rms.append(10 * np.log10(float((seg ** 2).mean()) + 1e-12))
        S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        f = np.fft.rfftfreq(len(seg), 1 / SR)
        cen.append(float((S * f).sum() / (S.sum() + 1e-12)))
    sims, rms, cen = np.array(sims), np.array(rms), np.array(cen)
    mid = np.array([(a + b) / 2 / SR for a, b in wins])
    i = int(np.argmin(np.abs(mid - t_no)))
    return {"n_win": len(wins), "sim": sims[i], "sim_med": float(np.median(sims)), "pv_sim": phan_vi(sims, i), "pv_rms": phan_vi(rms, i), "pv_cen": phan_vi(cen, i),
            "rms_lech_db": float(rms[i] - np.median(rms)), "t_sim_min": float(mid[int(np.argmin(sims))])}


def selftest() -> None:
    assert len(cua_so(SR * 5)) == 18 and cua_so(100) == [(0, int(WIN_S * SR))]
    v = np.array([3.0, 1.0, 2.0, 5.0])
    assert phan_vi(v, 1) == 0.0 and phan_vi(v, 3) == 75.0
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay", choices=("chay", "selftest"))
    ap.add_argument("--tag", default="_p2_lanh_gpu")
    ap.add_argument("--min-cum", type=int, default=5, help="cum dong doan phai co it nhat chung nay dong (dieu kien) moi tinh la diem no on dinh")
    ap.add_argument("--xuat", default="", help="thu muc xuat bo nghe (doan cat quanh diem no + danh_sach.csv)")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    import soundfile as sf
    import torch
    from resemblyzer import VoiceEncoder

    from v6 import common as C
    rows, meta, out_root = A.tai(a.tag)
    goc_id = {m["base"]: rid for rid, m in meta.items() if m["cond"] == "goc"}
    wav = {}
    for s in A.SETS:
        import json
        wav.update({e["id"]: C.abs_wav(e["wav"]) for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8"))})
    pos = defaultdict(lambda: defaultdict(list))                  # base -> l2 -> [giay tren truc tep goc]
    for r in rows:
        m = meta[r["id"]]
        if r.get("k1") in A.C04 or r["got"] not in A.FA or m["cond"] in A.BO_TRUC:
            continue
        for d in A.dong_bao(out_root, r["id"]):
            if not d["ca_tep"] and d["a"] is not None:
                pos[m["base"]][d["l2"]].append((d["a"] + d["b"]) / 2 - A.KHONG_DOI_TRUC.get(m["cond"], 0.0))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = VoiceEncoder(device=dev, verbose=False)
    print(f"vector giong: Resemblyzer tren {dev} · cua so {WIN_S} s buoc {HOP_S} s")
    out = []
    for b, by in sorted(pos.items()):
        for l2, ts in by.items():
            cl = max(A.cum_vi_tri(ts), key=len)
            if len(cl) < a.min_cum:
                continue
            y, sr = sf.read(wav[goc_id[b]], dtype="float32")
            t = float(np.mean(cl))
            r = do_tep(y, enc, t)
            out.append((b, l2, len(cl), t, len(y) / sr, r))
            print(f"  {b} {l2:16s} cum {len(cl):2d} dong @ {t:5.1f}/{len(y) / sr:4.1f} s · giong giong {r['sim']:.2f} (trung vi tep {r['sim_med']:.2f}) phan vi {r['pv_sim']:3.0f} "
                  f"· nang luong lech {r['rms_lech_db']:+5.1f} dB (phan vi {r['pv_rms']:3.0f}) · trong tam pho phan vi {r['pv_cen']:3.0f} · cho giong khac nhat @ {r['t_sim_min']:.1f} s")
    if out:
        for l2 in sorted({o[1] for o in out}):
            g = [o[5] for o in out if o[1] == l2]
            print(f"\n{l2}: {len(g)} diem no on dinh · phan vi do giong giong: trung vi {np.median([x['pv_sim'] for x in g]):.0f} · so diem <= 10: {sum(x['pv_sim'] <= 10 for x in g)}"
                  f" · <= 25: {sum(x['pv_sim'] <= 25 for x in g)} · phan vi nang luong trung vi {np.median([x['pv_rms'] for x in g]):.0f}")
        print("\n(neu diem no la ngau nhien: phan vi trung vi ~50, khoang 10 % so diem <= 10)")
    if a.xuat and out:
        xuat_nghe(a.xuat, out, {b: meta[goc_id[b]] for b, *_ in out}, {b: wav[goc_id[b]] for b, *_ in out})
    return 0


def xuat_nghe(thu_muc: str, out: list, meta_goc: dict, wav_goc: dict, lề_s: float = 3.0) -> None:
    """Bo nghe: moi diem no mot doan cat ± lề_s giay quanh diem no + ca tep goc, kem danh_sach.csv (co lien ket nguon dung thoi diem)."""
    import csv
    import shutil

    import soundfile as sf
    os.makedirs(thu_muc, exist_ok=True)
    with open(os.path.join(thu_muc, "danh_sach.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tep_doan", "tep_goc", "ngon_ngu", "nhom_kenh", "loai_dong", "so_dieu_kien_bao", "diem_no_s", "do_dai_s", "diem_no_trong_doan_s", "nguon", "nghe_thay_gi (dien vao)"])
        for b, l2, n, t, dur, _ in out:
            y, sr = sf.read(wav_goc[b], dtype="float32")
            a0 = max(0.0, t - lề_s)
            ten = f"{b}__{l2}__{t:04.1f}s"
            sf.write(os.path.join(thu_muc, ten + "__doan.wav"), y[int(a0 * sr):int(min(dur, t + lề_s) * sr)], sr, subtype="PCM_16")
            shutil.copyfile(wav_goc[b], os.path.join(thu_muc, ten + "__ca_tep.wav"))
            s = meta_goc[b].get("scrape", {})
            url = s.get("url", "")
            if "youtube.com" in url and s.get("start") is not None:
                url += f"&t={int(s['start'] + t)}s"
            w.writerow([ten + "__doan.wav", ten + "__ca_tep.wav", meta_goc[b].get("lang"), meta_goc[b].get("person"), l2, n, f"{t:.1f}", f"{dur:.1f}", f"{t - a0:.1f}", url, ""])
    print(f"\nda xuat {len(out)} diem no -> {thu_muc} (danh_sach.csv)")


if __name__ == "__main__":
    sys.exit(main())
