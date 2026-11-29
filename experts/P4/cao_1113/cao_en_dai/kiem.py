# -*- coding: utf-8 -*-
"""cao_en_dai buoc 3: kiem ban goc sach bang SO DO (Claude khong nghe) + chon MOT khuc lien mach / bai.
Su kien bi cam trong khuc: (z) chuoi so 0 tuyet doi >= 10 ms; (n) nhay nen: pct 5 nang luong khung 20 ms cua 15 s truoc / sau moi moc (buoc 5 s) lech > 6 dB;
(m) nhay muc: pct 90 cung cua so lech > 8 dB; (k) click: khung co max|dx| > 0,1 va > K x rms(dx) cua khung, rai rac (khong lien ke khung tieng);
(c) cat dinh: > 0,5 % mau |x| >= 0,999 trong 1 s; (l) khoang lang/tat micro >= 4 s (khung < nen + 6 dB).
Khuc: bat dau >= --bo-dau s (bo gioi thieu / vo tay), do dai luan phien L_LIST (>= 5 phut la chinh), 0 su kien, ty le khung tieng >= 0,55.
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.kiem [--thu]   (--thu: chi in so do, khong ghi)
-> wav/<name>_l00.wav + meta/khuc.jsonl ; loai ghi data/scrape/cao_en_dai/loai.tsv"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

from experts.P4.cao_1113.cao_en_dai.kham_pha import BASE, OUT

D = os.path.join(BASE, "data", "scrape", "cao_en_dai")
SR, FR = 16000, 320
L_LIST = [345, 420, 540, 360, 480, 595, 120, 330, 450, 240, 390, 510]   # >= 330 s: con > 300 s sau khi xoa, co cho sua cach dau > 300 s
CLICK_K = 12.0


def su_kien(x: np.ndarray) -> tuple[dict, np.ndarray]:
    """-> (so do toan tep, mang su kien [(giay, ma)]) (ham thuan tren mau)."""
    n = len(x) // FR
    fr = x[:n * FR].reshape(n, FR)
    e = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
    ev = []
    # (z) so 0 tuyet doi >= 160 mau
    z = np.concatenate([[0], (x == 0).astype(np.int8), [0]])
    st, en = np.flatnonzero(np.diff(z) == 1), np.flatnonzero(np.diff(z) == -1)
    ev += [(s / SR, "z") for s, t in zip(st, en) if t - s >= 160]
    # (n, m) nen (pct 5) / muc (pct 90) cua 15 s truoc vs 15 s sau moi moc (buoc 5 s)
    W = 750
    for i in range(W, n - W + 1, 250):
        a, b = e[i - W:i], e[i:i + W]
        if abs(np.percentile(a, 5) - np.percentile(b, 5)) > 6:
            ev.append((i * FR / SR, "n"))
        if abs(np.percentile(a, 90) - np.percentile(b, 90)) > 8:
            ev.append((i * FR / SR, "m"))
    ok = e > -90          # bo khung so 0 tuyet doi (rot tieng) khoi uoc luong nen
    floor = float(np.percentile(e[ok] if ok.any() else e, 10))
    # (k) click: xung dot ngot trong khung so voi rms dao ham cua chinh khung
    dx = np.abs(np.diff(fr, axis=1))
    ratio = dx.max(1) / (np.sqrt(np.mean(dx ** 2, 1)) + 1e-9)
    ck = np.flatnonzero((dx.max(1) > 0.1) & (ratio > CLICK_K))
    ev += [(i * FR / SR, "k") for i in ck]
    # (c) cat dinh theo giay
    ns = len(x) // SR
    clip = (np.abs(x[:ns * SR]) >= 0.999).reshape(ns, SR).mean(1)
    ev += [(float(i), "c") for i in np.flatnonzero(clip > 0.005)]
    # (l) lang dai >= 4 s
    q = np.concatenate([[0], (e < floor + 6).astype(np.int8), [0]])
    st, en = np.flatnonzero(np.diff(q) == 1), np.flatnonzero(np.diff(q) == -1)
    ev += [(s * FR / SR, "l") for s, t in zip(st, en) if (t - s) * FR / SR >= 4.0]
    speech = (e > floor + 12).astype(np.float32)
    m = {"dur": round(len(x) / SR, 2), "floor_db": round(floor, 1), "lv90_db": round(float(np.percentile(e, 90)), 1),
         "clip_frac": round(float((np.abs(x) >= 0.999).mean()), 6), "n_click": int(len(ck))}
    return m, (np.array(sorted(ev), dtype=object) if ev else np.zeros((0, 2), dtype=object)), speech


def chon_khuc(dur: float, ev: np.ndarray, speech: np.ndarray, L: float, bo_dau: float) -> tuple[float, float] | None:
    """(start, ty le tieng) cua khuc [s, s+L] khong chua su kien nao (le 1 s), ty le tieng lon nhat; None neu khong co (ham thuan)."""
    t = np.array([float(a) for a, _ in ev]) if len(ev) else np.zeros(0)
    cs = np.concatenate([[0], np.cumsum(speech)])
    best = None
    for s in np.arange(bo_dau, dur - L - 5 + 1e-6, 5.0):
        if np.any((t > s - 1) & (t < s + L + 1)):
            continue
        a, b = int(s * SR / FR), int((s + L) * SR / FR)
        r = (cs[b] - cs[a]) / max(1, b - a)
        if r >= 0.55 and (best is None or r > best[1] + 0.01):
            best = (float(s), float(r))
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thu", action="store_true")
    a = ap.parse_args()
    tai = [json.loads(l) for l in open(os.path.join(OUT, "tai.jsonl"), encoding="utf-8")]
    out = os.path.join(OUT, "khuc.jsonl")
    done = {json.loads(l)["key"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    loai_p = os.path.join(D, "loai.tsv")
    done |= {l.split("\t")[0] for l in open(loai_p, encoding="utf-8")} if os.path.exists(loai_p) else set()
    k = len(done)
    for r in tai:
        if r["key"] in done:
            continue
        x, sr = sf.read(os.path.join(BASE, r["wav_full"]), dtype="float32")
        assert sr == SR and x.ndim == 1
        m, ev, speech = su_kien(x)
        bo_dau = 90.0 if r["key"].startswith("ccc") else 60.0
        from collections import Counter
        cnt = Counter(c for _, c in ev)
        pick, L0 = None, L_LIST[k % len(L_LIST)]
        for L in [L0] + [l for l in sorted(L_LIST, reverse=True) if l < L0]:   # khong du dai -> lui ve khuc ngan hon
            pick = chon_khuc(m["dur"], ev, speech, L, bo_dau)
            if pick:
                break
        if cnt.get("z", 0) > 20:   # rot tieng so lap lai -> ca tep khong tin duoc
            pick = None
        print(r["key"], m, dict(cnt), "->", (L, pick) if pick else None, flush=True)
        if a.thu:
            continue
        k += 1
        if not pick:
            open(loai_p, "a", encoding="utf-8").write(f"{r['key']}\t{'rot_tieng_so_0 > 20 lan' if cnt.get('z', 0) > 20 else 'khong_co_khuc_sach >= 60 s'} (su kien {dict(cnt)}; dur {m['dur']} s)\n")
            continue
        s, rate = pick
        name = r["name"] + "_l00"
        seg = x[int(s * SR):int((s + L) * SR)]
        os.makedirs(os.path.join(D, "wav"), exist_ok=True)
        sf.write(os.path.join(D, "wav", name + ".wav"), seg, SR, subtype="PCM_16")
        open(out, "a", encoding="utf-8").write(json.dumps({"key": r["key"], "file": name, "start": s, "end": s + L, "speech_rate": round(rate, 3), **m,
                                                           "dur_tep": m["dur"], "dur": float(L), "su_kien_tep": dict(cnt)}) + "\n")


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(SR * 400) * 0.05).astype(np.float32) * np.repeat(rng.uniform(0.2, 1, 400 * 50), FR)[:SR * 400].astype(np.float32)
    x[SR * 200:SR * 200 + 400] = 0
    m, ev, sp = su_kien(x)
    assert any(c == "z" and abs(t - 200) < 0.1 for t, c in ev), ev[:5]
    p = chon_khuc(400.0, ev, np.ones_like(sp), 120, 60)
    assert p and not (p[0] - 1 < 200 < p[0] + 121), p
    print("kiem selftest dat")


def cong_on() -> None:
    """Tap con APP_ZOOM (dieu phoi 13/11): tep YouTube BI LOAI o bo loc chat co dau hieu cong on ung dung (>= 5 chuoi so 0 tuyet doi)
    -> chon khuc bo qua su kien z (so 0) va n (nhay nen) - KHONG noi bo loc chat, chi tach tap con; van cam click / cat dinh /
    nhay muc / lang >= 4 s. Ghi khuc.jsonl voi cong_on = true; dung_hosts dat kenh = app_zoom, kiem_may ghi -> tam_loai = chua_nghe_cong_on."""
    tai = {json.loads(l)["key"]: json.loads(l) for l in open(os.path.join(OUT, "tai.jsonl"), encoding="utf-8")}
    out = os.path.join(OUT, "khuc.jsonl")
    done = {json.loads(l)["key"] for l in open(out, encoding="utf-8")}
    loai = [l.rstrip("\n").split("\t") for l in open(os.path.join(D, "loai.tsv"), encoding="utf-8")]
    k = 0
    for key, ly in [(x[0], x[1]) for x in loai if len(x) > 1]:
        if not key.startswith("yt:") or key in done or not ly.startswith(("khong_co_khuc_sach", "rot_tieng_so_0")) or key not in tai:
            continue
        r = tai[key]
        x, sr = sf.read(os.path.join(BASE, r["wav_full"]), dtype="float32")
        m, ev, speech = su_kien(x)
        if sum(1 for _, c in ev if c == "z") < 5:
            continue
        ev2 = np.array([e for e in ev if e[1] not in ("z", "n")], dtype=object) if len(ev) else ev
        pick, L0 = None, L_LIST[k % len(L_LIST)]
        for L in [L0] + [l for l in sorted(L_LIST, reverse=True) if l < L0]:
            pick = chon_khuc(m["dur"], ev2, speech, L, 60.0)
            if pick:
                break
        k += 1
        if not pick:
            continue
        s, rate = pick
        name = r["name"] + "_l00"
        sf.write(os.path.join(D, "wav", name + ".wav"), x[int(s * SR):int((s + L) * SR)], SR, subtype="PCM_16")
        from collections import Counter
        open(out, "a", encoding="utf-8").write(json.dumps({"key": key, "file": name, "start": s, "end": s + L, "speech_rate": round(rate, 3), **m,
                                                           "dur_tep": m["dur"], "dur": float(L), "su_kien_tep": dict(Counter(c for _, c in ev)),
                                                           "cong_on": True}) + "\n")
        print(key, L, s, flush=True)


if __name__ == "__main__":
    {"selftest": selftest, "cong_on": cong_on}.get(sys.argv[1] if sys.argv[1:] else "", main)()
