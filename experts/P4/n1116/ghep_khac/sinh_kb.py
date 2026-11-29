# -*- coding: utf-8 -*-
"""ghep_khac 17/11 — bo HOC p4_dd_khacbg_{vi,en}: ghep thay / chen voi doan ghep lay tu BAN GHI KHAC, cat GIUA LANG nhu nguoi sua
(dung lai ham cua experts/P4/e2_sua_thuoc.py: lang / _span / sua, kieu noi S1-S4; chi import, khong sua).
Nguon: khuc tep dai YouTube CC BY da qua cao_da_dang (data/scrape/cao_dd_<lang>/hosts.jsonl, co words ASR), bo kenh tap cham
(supplement/kenh_tap_cham_long.md), bo lockbox (Guard), bo nhac nen (p_music_tb >= 0,1).
Moi khuc nguon -> K doan ngan 8-16 s (cat theo ranh gioi tu), moi doan 1 thao tac (thay / chen xen ke) + 1 doan THAT (nguyen_ban, khong sua).
Doan ghep (donor): xen ke
  khac_ban_ghi_cung_nguoi : video KHAC cua cung kenh (neu kenh co >= 2 video; khong co -> khac_kenh)
  khac_kenh               : kenh / nguoi khac cung ngon ngu (khac thiet bi / phong / micro)
Khop (xen ke): khong | am_luong (RMS loi donor = RMS loi tep chu) | am_luong_eq_nen (+ EQ pho dai han +-12 dB + phu tieng nen cua tep chu).
Moi doan sua <= 5 s, >= 0,1 s (e2.sua), cat o khoang lang giua hai tu (ranh gioi tu). person = yt:<kenh> -> fold theo nguoi (D.person_fold).
  .venv/bin/python -X utf8 -B -m experts.P4.n1116.ghep_khac.sinh_kb --lang vi [--k 4] [--limit n]
  .venv/bin/python -X utf8 -B -m experts.P4.n1116.ghep_khac.sinh_kb selftest"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import soundfile as sf

from experts.P4 import common as C
from experts.P4 import e2_sua_thuoc as E2

SR = 16000
SCRAPE = os.path.join(C.BASE, "data", "scrape")
V6 = os.path.join(C.BASE, "data_labels", "v6")
KIEU = ("S1", "S2", "S3", "S4")
KHOP = ("khong", "am_luong", "am_luong_eq_nen")


def rms_loi(x: np.ndarray) -> float:
    e = E2.db10(x); thr = E2.nguong_lang(e)
    h = SR // 100; f = x[:len(x) // h * h].reshape(-1, h)[: len(e)]
    v = f[e >= thr]
    return float(np.sqrt((v.astype(np.float64) ** 2).mean())) if len(v) else float(np.sqrt((x ** 2).mean()) + 1e-6)


def nen(x: np.ndarray) -> np.ndarray:
    """mau tieng nen (cac khung 10 ms duoi nguong lang) noi lai."""
    e = E2.db10(x); thr = E2.nguong_lang(e); h = SR // 100
    f = x[:len(x) // h * h].reshape(-1, h)[: len(e)]
    return f[e < thr].reshape(-1)


def eq(d: np.ndarray, x: np.ndarray) -> np.ndarray:
    """FIR 257 nhip dua pho dai han cua d ve pho cua x (ti so Welch, lam tron, kep +-12 dB) (ham thuan)."""
    from scipy.signal import fftconvolve, firwin2, welch
    f, px = welch(x, SR, nperseg=1024); _, pd = welch(d, SR, nperseg=1024)
    g = 10 * np.log10((px + 1e-12) / (pd + 1e-12)); g = np.convolve(g, np.ones(9) / 9, mode="same"); g = np.clip(g - np.median(g), -12, 12)
    h = firwin2(257, f / (SR / 2), 10 ** (g / 20))
    return fftconvolve(d, h, mode="same").astype(np.float32)


def khop(d: np.ndarray, x: np.ndarray, kieu: str, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """bien doi donor d theo kieu khop voi tep chu x -> (d', gain dB)."""
    if kieu == "khong":
        return d, 0.0
    if kieu == "am_luong_eq_nen":
        d = eq(d, x)
    g = rms_loi(x) / max(rms_loi(d), 1e-6); d = d * g
    if kieu == "am_luong_eq_nen":
        n = nen(x)
        if len(n) > SR // 10:
            k = int(rng.integers(len(n))); n = np.resize(np.roll(n, -k), len(d)); d = d + n
    return np.clip(d, -1, 1).astype(np.float32), float(20 * np.log10(g))


def doan(h: dict, rng: random.Random, L: float) -> tuple[float, float, list] | None:
    """cat doan [a, b] ~L s trong khuc nguon tai ranh gioi tu; words doi moc ve doan (giay)."""
    W = [w for w in (h.get("words") or []) if w[2] > w[1]]
    if len(W) < 12 or h["dur"] < L + 2:
        return None
    for _ in range(20):
        k = rng.randrange(1, len(W) - 8)
        a = (W[k - 1][2] + W[k][1]) / 2
        ws = [w for w in W[k:] if w[2] <= a + L]
        if len(ws) < 8:
            continue
        b = min(ws[-1][2] + 0.15, h["dur"])
        return a, b, [[w[0], round(w[1] - a, 3), round(w[2] - a, 3)] for w in ws]
    return None


def doc(path: str, a: float, b: float) -> np.ndarray:
    x, sr = sf.read(path, start=int(a * SR), stop=int(b * SR), dtype="float32")
    assert sr == SR
    return x if x.ndim == 1 else x.mean(1)


def main() -> None:
    from v6.data.lockbox import Guard
    from experts.P4.sinh_tep_dai import kenh_cam
    ap = argparse.ArgumentParser(); ap.add_argument("--lang", default="vi"); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed", type=int, default=1117); a = ap.parse_args()
    ten, tt = f"p4_dd_khacbg_{a.lang}", f"p4kb{a.lang[0]}"
    src = os.path.join(SCRAPE, f"cao_dd_{a.lang}"); root = os.path.join(V6, ten)
    loai = kenh_cam(os.path.join(C.BASE, "supplement", "kenh_tap_cham_long.md")); g = Guard(set_name=ten, allow_unknown_ids=True)
    H = [json.loads(l) for l in open(os.path.join(src, "hosts.jsonl"), encoding="utf-8")]
    bo = {"kenh_cam": 0, "nhac": 0, "khoa": 0}; ok = []
    for h in H:
        m0 = {"id": f"{tt}_that_{h['file']}_0", "meta": {"lang": a.lang, "person": h["person"], "host_file": h["file"], "source": h["source"]}}
        if h["person"] in loai:
            bo["kenh_cam"] += 1
        elif h.get("p_music_tb") is None or h["p_music_tb"] >= 0.1:
            bo["nhac"] += 1
        elif g.why(m0) is not None or not os.path.exists(os.path.join(src, "wav", h["file"] + ".wav")):
            bo["khoa"] += 1
        else:
            ok.append(h)
    by_p = {}
    for h in ok:
        by_p.setdefault(h["person"], []).append(h)
    rng = random.Random(a.seed); nrng = np.random.default_rng(a.seed); recs = []; dem = {}
    wav = lambda h: os.path.join(src, "wav", h["file"] + ".wav")  # noqa: E731
    for n, h in enumerate(ok[: a.limit or None]):
        meta0 = {"lang": a.lang, "source": h["source"], "person": h["person"], "speaker": h.get("cluster"), "host_file": h["file"],
                 "channel_id": h["channel_id"], "recording": h["video_id"], "url": h.get("url"), "license": h.get("license"),
                 **({"giay_phep_ngoai_le": h["giay_phep_ngoai_le"]} if h.get("giay_phep_ngoai_le") else {}),
                 "retrieved_at": h.get("retrieved_at"), "tier": "doan_ngan", "kenh": h.get("kenh"), "thiet_bi": "khong_ro", "ung_dung": "khong_ro",
                 "so_nguoi_noi": h.get("so_nguoi_noi"), "hai_kenh": False, "nhom_nguoi": h["person"], "nhom_kenh": h.get("group") or h["person"],
                 "cho_noi": [], "goc_chac_chan": "01_co_kha_nang"}
        khac = [o for o in by_p[h["person"]] if o["video_id"] != h["video_id"]]
        for j in range(a.k + 1):
            dd = doan(h, rng, rng.uniform(8, 16))
            if dd is None:
                continue
            x = doc(wav(h), dd[0], dd[1]); tw = dd[2]; px = E2.lang(x, tw)
            base = {**meta0, "doan_trong_khuc": [round(dd[0], 3), round(dd[1], 3)]}
            if j == a.k:                                                   # doan THAT (khong sua)
                rid = f"{tt}_that_{h['file']}_{j}"; d_ = os.path.join(root, "nguyen_ban"); os.makedirs(d_, exist_ok=True)
                sf.write(os.path.join(d_, rid + ".wav"), x, SR, subtype="PCM_16")
                recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": rid, "wav": f"../v6/{ten}/nguyen_ban/{rid}.wav",
                             "meta": {**base, "level1": ["01_nguyen_ban"], "level2": [], "edits": [], "lang_words": tw}})
                continue
            op = ("thay", "chen")[(n + j) % 2]; kieu = KIEU[rng.randrange(4)]; kh = KHOP[(n * a.k + j) % 3]
            dw = "khac_ban_ghi_cung_nguoi" if (j % 2 == 0 and khac) else "khac_kenh"
            for _ in range(12):
                hd = rng.choice(khac) if dw == "khac_ban_ghi_cung_nguoi" else rng.choice(ok)
                if dw == "khac_kenh" and hd["person"] == h["person"]:
                    continue
                ddn = doan(hd, rng, rng.uniform(6, 12))
                if ddn is None:
                    continue
                d = doc(wav(hd), ddn[0], ddn[1]); pd = E2.lang(d, ddn[2])
                sp = E2._span(px, len(tw), rng, op); dsp = E2._span(pd, len(ddn[2]), rng, "thay")
                if not sp or not dsp:
                    continue
                d2, gdb = khop(d, x, kh, nrng)
                o = E2.sua(x, px, op, sp[0], sp[1], kieu, d2, pd, dsp[0], dsp[1])
                if o is None:
                    continue
                y, e = o; kind = "ghep_thay" if op == "thay" else "ghep_chen"
                e = {"level2": "03_ghep_giong_that", "kind": "segment", **e, "donor_file": hd["file"], "donor_where": dw, "donor_person": hd["person"],
                     "donor_doan": [round(ddn[0], 3), round(ddn[1], 3)], "donor_url": hd.get("url"), "donor_license": hd.get("license"),
                     "noi": kieu, "khop": kh, "gain_db": round(gdb, 2), "tool": "p4_ghep_khac.sinh_kb", "tool_version": "2026-11-17", "nguoi_sua": "may"}
                if a.lang == "vi" and op == "thay":
                    e["removed"] = " ".join(w[0] for w in tw[sp[0]:sp[1] + 1])
                rid = f"{tt}_{kind}_{h['file']}_{j}"; d_ = os.path.join(root, kind); os.makedirs(d_, exist_ok=True)
                sf.write(os.path.join(d_, rid + ".wav"), y, SR, subtype="PCM_16")
                recs.append({"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{ten}/{kind}/{rid}.wav",
                             "meta": {**base, "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "source_edit": "may", "edits": [e]}})
                dem[(kind, dw, kh)] = dem.get((kind, dw, kh), 0) + 1
                break
        if n % 25 == 0:
            print(f"  {n}/{len(ok)} khuc, {len(recs)} ban ghi", flush=True)
    os.makedirs(root, exist_ok=True)
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    nh = len({r["meta"]["person"] for r in recs}); dur = sum(sf.info(os.path.join(root, r["wav"].split(f"{ten}/")[1])).duration for r in recs) / 3600
    the = (f"# {ten} — ghep khac ban ghi, cat giua lang (CHI HOC)\n\nAgent `ghep_khac` 17/11, ma `experts/P4/n1116/ghep_khac/sinh_kb.py` (dung lai e2_sua_thuoc.lang / _span / sua).\n"
           f"{len(recs)} ban ghi ({sum(r['kind'] != 'nguyen_ban' for r in recs)} sua + {sum(r['kind'] == 'nguyen_ban' for r in recs)} that), {dur:.2f} h, {nh} kenh (person yt:<kenh>).\n"
           f"Nguon: khuc YouTube CC BY (kiem tung video) cua cao_da_dang `data/scrape/cao_dd_{a.lang}`; bo kenh tap cham {bo['kenh_cam']}, nhac nen {bo['nhac']}, lockbox / thieu wav {bo['khoa']}.\n"
           "Thao tac: ghep_thay / ghep_chen, doan 0,1-5 s, cat tai khoang lang giua hai tu (kieu S1-S4 cua e2). Doan ghep tu video KHAC cung kenh hoac kenh KHAC; "
           "khop khong / am luong / am luong + EQ + tieng nen. Ly do chon nguon: kenh hoi thoai / hop da qua loc cua cao_da_dang (khong truyen hinh, khong ton giao, khong tre em).\n"
           f"Dem (kind, donor_where, khop): {json.dumps({'|'.join(k): v for k, v in sorted(dem.items())}, ensure_ascii=False)}\n")
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(the)
    print(the + f"-> {root}/manifest.json")


def selftest() -> None:
    rng = np.random.default_rng(0); t = np.arange(SR * 4) / SR
    x = (0.3 * np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 1.5 * t) > 0) + 0.003 * rng.standard_normal(len(t))).astype(np.float32)
    d = (0.05 * np.sin(2 * np.pi * 300 * t) * (np.sin(2 * np.pi * 1.3 * t) > 0) + 0.001 * rng.standard_normal(len(t))).astype(np.float32)
    for k in KHOP:
        y, g = khop(d, x, k, rng)
        assert len(y) == len(d) and np.isfinite(y).all() and np.abs(y).max() <= 1
        if k != "khong":
            assert abs(rms_loi(y) / rms_loi(x) - 1) < 0.35, (k, rms_loi(y), rms_loi(x)); assert g > 10
    h = {"dur": 30.0, "words": [[f"w{i}", 0.5 * i, 0.5 * i + 0.3] for i in range(60)]}
    a, b, w = doan(h, random.Random(0), 10)
    assert 0 < b - a <= 10.5 and w[0][1] >= 0 and w[-1][2] <= b - a + 1e-6
    print("sinh_kb selftest DAT")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
