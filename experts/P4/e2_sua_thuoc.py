# -*- coding: utf-8 -*-
"""P4 - E2 «sua thuoc» cua lanes/P4/NGHIEN_CUU_0711.md §5 (chi CHAM verify_v1 / fuse1, khong chon phuong phap; ngoai le: seed A cua (a) cho E3).
(a) p4_catlang_A / p4_catlang_B — bac «CAT GIUA LANG» nhu nguoi sua: cat tai cho ngung giua hai tu (ASR + nang luong), 4 kieu noi:
      S1 cat cung o TAM khoang lang · S2 = S1 + bam diem qua 0 (Audacity) + fade 64 mau (Ardour) · S3 diem IM NHAT (10 ms) + qua 0 + fade 64 mau
      · S4 = S3 + crossfade cong suat bang nhau 10 ms. xoa / thay / chen (doan dan tu tep khac cung nguoi noi, cat cung kieu). Moi tep nguon:
      1 thao tac x 4 kieu + 1 BAN SINH DOI LANH TINH «rut_lang» (rut 40-60 % mot khoang lang >= 0,25 s, khong xoa am tiet, nhan 01).
      Nguon: nguyen_ban natvi / naten cfg goc, KHONG VSS, ngoai goi sua tay, 4-20 s; nguoi noi A / B / V roi nhau, giu fold theo nguoi.
(b) p4_vangtruoc — VANG TRUOC KHI SUA: nguyen_ban -> RIR (rir_bank, khac 3 RIR cua bo cham; RT60 ~0,3 / 0,6 / 0,9 s) -> cat o lang
      (S1 cung · S4 crossfade · F fade-ra 20 ms / fade-vao 20 ms) + ban that da vang (nhan 01). Donor vang cung RIR (cung phong).
(c) p4_tachkenh — TACH BUOC KENH tren cung nguon cua p4_dieukien_kenh: ns1_only (WebRTC NS 1) · ns2_agc_only (NS 2 + AGC) · aac32_only ·
      amrwb_dtx (AMR-WB 12,65 bat DTX). id p4tk_<cfg>_<src> (do_dieu_kien tach cond).
  python -m experts.P4.e2_sua_thuoc chon | asr | sinh | bao       (asr: vi = VietASR Zipformer, en = whisper-small; GPU neu CUDA_VISIBLE_DEVICES)
  python -m experts.P4.e2_sua_thuoc selftest"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

from experts.P4 import common as C

SR = 16000
CACHE = os.path.join(C.P4, "cache", "e2")
GOI = os.path.join(os.path.dirname(C.BASE), "VoiceAudit_dl", "goi_sua_tay")
FFD = os.path.join(os.path.dirname(C.BASE), "VoiceAudit_dl", "ffmpeg_static", "ffmpeg-7.0.2-amd64-static")
V6 = os.path.join(C.BASE, "data_labels", "v6")
NG = {"A": 120, "B": 120, "V": 90}
KIEU = ("S1", "S2", "S3", "S4")


# ---------------- tin hieu ----------------
def db10(x: np.ndarray) -> np.ndarray:
    """muc dB moi khung 10 ms."""
    h = SR // 100
    f = x[:len(x) // h * h].reshape(-1, h)
    return 10 * np.log10(np.mean(f.astype(np.float64) ** 2, 1) + 1e-12)


def nguong_lang(e: np.ndarray) -> float:
    """nguong «lang» tuong doi theo nen cua tep: p5 + 35 % dai dong (p95 - p5), toi thieu p5 + 6 dB (tieng Viet dai dong chi ~24 dB)."""
    p5, p95 = np.percentile(e, 5), np.percentile(e, 95)
    return float(p5 + max(6.0, 0.35 * (p95 - p5)))


def lang(x: np.ndarray, words: list, min_s: float = 0.08) -> dict:
    """{k: (a, b, im)} khoang lang TRUOC tu k (1..n-1): chuoi khung < nguong_lang dai nhat trong [dau tu k-1 + 0,05, dau tu k + 0,04];
    im = tam khung 10 ms im nhat trong chuoi (giay)."""
    e = db10(x); thr = nguong_lang(e)
    out = {}
    for k in range(1, len(words)):
        a0, b0 = int((words[k - 1][1] + 0.05) * 100), int((words[k][1] + 0.04) * 100)
        best, cur = None, None
        for j in range(max(a0, 0), min(b0, len(e))):
            if e[j] < thr:
                cur = (cur[0], j) if cur else (j, j)
                if best is None or cur[1] - cur[0] > best[1] - best[0]:
                    best = cur
            else:
                cur = None
        if best and (best[1] - best[0] + 1) / 100 >= min_s:
            seg = e[best[0]:best[1] + 1]
            out[k] = (best[0] / 100, (best[1] + 1) / 100, (best[0] + int(np.argmin(seg)) + 0.5) / 100)
    return out


def qua0(x: np.ndarray, i: int, r: int = 48) -> int:
    """diem qua 0 gan i nhat trong +-r mau (Audacity «snap to zero crossings»)."""
    a, b = max(1, i - r), min(len(x) - 1, i + r)
    s = np.signbit(x[a - 1:b]); z = np.nonzero(s[1:] != s[:-1])[0] + a
    return int(z[np.argmin(np.abs(z - i))]) if len(z) else i


def diem(x: np.ndarray, p: tuple, kieu: str) -> int:
    """mau cat trong khoang lang p = (a, b, im) theo kieu noi."""
    t = (p[0] + p[1]) / 2 if kieu in ("S1", "S2", "F") else p[2]
    i = int(round(t * SR))
    return qua0(x, i) if kieu in ("S2", "S3", "S4") else i


def fade(y: np.ndarray, n: int, vao: bool, ra: bool) -> np.ndarray:
    y = y.copy(); n = min(n, len(y) // 2)
    if n and vao:
        y[:n] *= np.linspace(0, 1, n, dtype=np.float32)
    if n and ra:
        y[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return y


def noi(parts: list, kieu: str) -> tuple[np.ndarray, list]:
    """noi cac doan theo kieu; tra (y, vi tri moi noi tinh bang mau tren y)."""
    if kieu == "S4":                                                     # crossfade cong suat bang nhau 10 ms (chong 160 mau)
        L = SR // 100
        y, js = parts[0].astype(np.float32), []
        for p in parts[1:]:
            p = p.astype(np.float32); m = min(L, len(y), len(p))
            t = np.linspace(0, 1, m, dtype=np.float32)
            mid = y[len(y) - m:] * np.cos(np.pi / 2 * t) + p[:m] * np.sin(np.pi / 2 * t)
            js.append(len(y) - m // 2)
            y = np.concatenate([y[:len(y) - m], mid, p[m:]])
        return y, js
    n = {"S1": 0, "S2": 64, "S3": 64, "F": SR // 50}[kieu]
    ps = [fade(p.astype(np.float32), n, k > 0, k < len(parts) - 1) for k, p in enumerate(parts)]
    js = list(np.cumsum([len(p) for p in ps[:-1]]))
    return np.concatenate(ps), [int(j) for j in js]


def sua(x: np.ndarray, px: dict, op: str, i: int, j: int, kieu: str, d: np.ndarray | None = None, pd: dict | None = None,
        k: int = 0, l: int = 0) -> tuple[np.ndarray, dict] | None:
    """mot thao tac o cho lang. xoa / thay: tu i..j (lang truoc i va sau j); chen: tai lang truoc tu i. Donor: tu k..l cua d (lang truoc k, sau l)."""
    if op in ("xoa", "thay") and not (i in px and j + 1 in px):
        return None
    if op == "chen" and i not in px:
        return None
    a = diem(x, px[i], kieu)
    b = a if op == "chen" else diem(x, px[j + 1], kieu)
    if op == "xoa":
        y, js = noi([x[:a], x[b:]], kieu)
        t = js[0] / SR
        if not 0.6 <= t <= len(y) / SR - 0.6:
            return None
        return y, {"op": "xoa_loi", "sub": "cat_bo", "start": t - 0.25, "end": t + 0.25, "joint": t, "deleted_s": (b - a) / SR}
    if not (k in pd and l + 1 in pd):
        return None
    da, db_ = diem(d, pd[k], kieu), diem(d, pd[l + 1], kieu)
    seg = d[da:db_]
    if not 0.1 <= len(seg) / SR <= 5.0:
        return None
    y, js = noi([x[:a], seg, x[b:]], kieu)
    if not (0.6 <= js[0] / SR and js[1] / SR <= len(y) / SR - 0.6):
        return None
    e = {"op": "ghep_thay", "sub": "thay_that"} if op == "thay" else {"op": "ghep_chen", "sub": "chen_that"}
    return y, {**e, "start": js[0] / SR, "end": js[1] / SR}


def rut(x: np.ndarray, px: dict, rng: random.Random) -> tuple[np.ndarray, float] | None:
    """ban sinh doi lanh tinh: rut 40-60 % giua mot khoang lang >= 0,25 s (con >= 80 ms), cat S3 (qua 0 + fade 64)."""
    c = [p for p in px.values() if p[1] - p[0] >= 0.25]
    if not c:
        return None
    a0, b0, _ = rng.choice(c)
    dl = (b0 - a0) * rng.uniform(0.4, 0.6)
    m = (a0 + b0) / 2
    a, b = qua0(x, int((m - dl / 2) * SR)), qua0(x, int((m + dl / 2) * SR))
    y, js = noi([x[:a], x[b:]], "S3")
    return y, js[0] / SR


# ---------------- du lieu ----------------
def nguon_items() -> dict:
    return {i: v for i, v in C.items_nat(keep=("edits", "level2", "lang", "source", "person", "speaker")).items()
            if v["set"] in C.NAT and v.get("cfg") == "goc" and v.get("wav")}


def kho_items() -> dict:
    """nguon_items() + tep that ngoai p4_hoc_am_ngoai (E6) — cung dang {wav, meta, kind}."""
    it = nguon_items()
    mf = os.path.join(V6, "p4_hoc_am_ngoai", "manifest.json")
    if os.path.exists(mf):
        for r in json.load(open(mf, encoding="utf-8")):
            it[r["id"]] = {"wav": os.path.normpath(os.path.join(C.D.V4, r["wav"])), "meta": r["meta"], "kind": r["kind"], "set": "ngoai", "cfg": "goc"}
    return it


def chon() -> None:
    items = nguon_items()
    bo_goi = {f[:-4] for d in os.listdir(GOI) if d.startswith("n") for s in ("goc", "nguon") for f in os.listdir(os.path.join(GOI, d, s))} if os.path.isdir(GOI) else set()
    by = {}
    for i, v in items.items():
        if v["kind"] != "nguyen_ban" or str(v["meta"].get("source")) == "vss" or i in bo_goi:
            continue
        if 4.0 <= sf.info(v["wav"]).duration <= 20.0:
            by.setdefault(v["meta"]["person"], []).append(i)
    ps = sorted(by)
    rng = random.Random(211)
    rng.shuffle(ps)
    out, k = {g: [] for g in NG}, 0
    for g, n in NG.items():                                          # nguoi noi roi nhau giua A / B / V; <= 3 tep goc / nguoi
        while len(out[g]) < n and k < len(ps):
            ids = sorted(by[ps[k]]); rng.shuffle(ids)
            for j, gi in enumerate(ids[:3]):
                if len(out[g]) >= n:
                    break
                di = ids[(j + 1) % len(ids)] if len(ids) > 1 else gi      # 1 tep -> doan dan lay trong chinh tep (cung ban ghi)
                out[g].append({"goc": gi, "donor": di, "person": ps[k], "lang": items[gi]["meta"]["lang"]})
            k += 1
    os.makedirs(CACHE, exist_ok=True)
    json.dump(out, open(os.path.join(CACHE, "nguon.json"), "w"), indent=0)
    print({g: len(v) for g, v in out.items()}, "nguoi noi dung", k, "/", len(ps))


def chon_hoc(n: int = 400) -> None:
    """nhom H (tap HOC cho FT-3r): nguon nguyen_ban natvi / naten khong VSS, 4-20 s, nguoi noi NGOAI nhom A / B / V va ngoai goi sua tay; <= 3 tep / nguoi."""
    items = nguon_items()
    ng = json.load(open(os.path.join(CACHE, "nguon.json")))
    cam = {r["person"] for g in ("A", "B", "V") for r in ng[g]}
    bo_goi = {f[:-4] for d in os.listdir(GOI) if d.startswith("n") for s_ in ("goc", "nguon") for f in os.listdir(os.path.join(GOI, d, s_))} if os.path.isdir(GOI) else set()
    by = {}
    for i, v in items.items():
        m = v["meta"]
        if v["kind"] != "nguyen_ban" or str(m.get("source")) == "vss" or i in bo_goi or m["person"] in cam:
            continue
        if 4.0 <= sf.info(v["wav"]).duration <= 20.0:
            by.setdefault(m["person"], []).append(i)
    ps = sorted(by); rng = random.Random(311); rng.shuffle(ps)
    ng["H"] = []
    for p_ in ps:
        ids = sorted(by[p_]); rng.shuffle(ids)
        for j, gi in enumerate(ids[:3]):
            if len(ng["H"]) >= n:
                break
            ng["H"].append({"goc": gi, "donor": ids[(j + 1) % len(ids)] if len(ids) > 1 else gi, "person": p_, "lang": items[gi]["meta"]["lang"]})
    ngoai = json.load(open(os.path.join(V6, "p4_hoc_am_ngoai", "manifest.json"), encoding="utf-8"))
    by2 = {}
    for r in ngoai:
        by2.setdefault(r["meta"]["person"], []).append(r)
    ps2 = sorted(by2); rng.shuffle(ps2)
    dem = {"vi": 0, "en": 0}; ng["H2"] = []
    for p_ in ps2:
        rs = by2[p_]; lg = rs[0]["meta"]["lang"]
        if dem[lg] >= {"vi": 600, "en": 300}[lg]:
            continue
        ng["H2"].append({"goc": rs[0]["id"], "donor": rs[1]["id"] if len(rs) > 1 else rs[0]["id"], "person": p_, "lang": lg}); dem[lg] += 1
    json.dump(ng, open(os.path.join(CACHE, "nguon.json"), "w"), indent=0)
    print("H:", len(ng["H"]), "tep tu", len({r["person"] for r in ng["H"]}), "nguoi (ngoai A/B/V:", len(cam), "nguoi); H2 (tep that ngoai):", dem)


def sinh_hoc() -> None:
    """p4_hoc_ft3 — tap HOC cho FT-3r: moi nguon H -> 3 ban sua (cat giua lang S1-S4 ngau nhien · vang truoc khi sua · sua roi NS 2 + AGC)
    + 2 ban sinh doi THAT (chi vang, chi NS 2 + AGC) de mo hinh khong hoc nham «vang / khu on = sua»."""
    from scipy.signal import fftconvolve
    from v6.data.lockbox import Guard
    from v6.phone import channels as CH
    items = kho_items()
    ng = json.load(open(os.path.join(CACHE, "nguon.json")))
    tu = json.load(open(os.path.join(CACHE, "tu.json")))
    bank = np.load(os.path.join(C.P4, "cache", "rir_bank.npz"), allow_pickle=True)
    ten = "p4_hoc_ft3"; rng = random.Random(77); recs = []; guard = Guard(set_name=ten, allow_unknown_ids=True)
    def vang(z, h):
        h = np.asarray(h, np.float32); k0 = int(np.argmax(np.abs(h)))
        w = fftconvolve(z, h[k0:])[:len(z)].astype(np.float32)
        return (w / (np.abs(w).max() + 1e-9) * max(np.abs(z).max(), 1e-3)).astype(np.float32)
    ns = lambda z: (lambda y: (y / max(1.0, float(np.abs(y).max()) / 0.999)).astype(np.float32))(CH.webrtc(z, 2, True))
    meta0 = lambda i: {k: items[i]["meta"].get(k) for k in ("lang", "source", "person", "speaker", "license", "url")} | {"host_file": i, "vai_tro": "hoc_ft3"}
    jobs = [(r, 0) for r in ng["H"]] + [(r, 1) for r in ng["H"]] + [(r, 0) for r in ng.get("H2", [])]
    for n, (r, lan) in enumerate(jobs):
        gi, di = r["goc"], r["donor"]
        if gi not in tu or di not in tu or gi not in items or di not in items or guard.why({"id": gi, "meta": items[gi]["meta"]}) is not None:
            continue
        x = sf.read(items[gi]["wav"], dtype="float32")[0]; d = sf.read(items[di]["wav"], dtype="float32")[0]
        px, pd = lang(x, tu[gi]), lang(d, tu[di])
        op = ("xoa", "thay", "chen")[n % 3]; kieu = KIEU[rng.randrange(4)]
        sp = _span(px, len(tu[gi]), rng, op)
        dsp = (_span(pd, len(tu[di]), rng, "thay", sp if di == gi else None) if sp else None) if op != "xoa" else (0, 0)
        if not sp or not dsp:
            continue
        kind = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}[op]
        h = bank["h"][rng.randrange(len(bank["h"]))]
        for bt, (xx, dd) in (("kho", (x, d)), ("vangtruoc", (vang(x, h), vang(d, h)))):
            o = sua(xx, px, op, sp[0], sp[1], kieu, dd, pd, dsp[0], dsp[1])
            if o is None:
                break
            y, e = o
            if op != "xoa":
                e["donor_file"] = di; e["donor_where"] = "cung_ban_ghi" if di == gi else "ban_ghi_khac"
            recs.append(_rec(ten, f"p4hf{lan}_{bt}_{kind}_{gi}", kind, y, meta0(gi), e, {"bien_the": f"{bt}_{kieu}"}))
            if bt == "kho":
                recs.append(_rec(ten, f"p4hf{lan}_ns2agc_{kind}_{gi}", kind, ns(y), meta0(gi), dict(e), {"bien_the": f"ns2agc_{kieu}"}))
        if lan == 0:
            recs.append(_rec(ten, f"p4hf_thatvang_{gi}", "nguyen_ban", vang(x, h), meta0(gi), None, {"bien_the": "that_vang"}))
            recs.append(_rec(ten, f"p4hf_thatns_{gi}", "nguyen_ban", ns(x), meta0(gi), None, {"bien_the": "that_ns2agc"}))
    _ghi(ten, recs, f"Tap HOC FT-3r (CHI HOC, khong cham): {len(recs)} ban ghi tu nhom H (nguoi noi ngoai bo cham A / B / V): cat giua lang S1-S4, vang truoc khi sua, sua roi NS 2 + AGC; kem ban that vang / that NS 2 + AGC.")
    print(ten, len(recs))


def sinh_hoc_vangsau() -> None:
    """(09/11) p4_hoc_vangsau — tap HOC FT-3r nham T4.5: cung nguon H / H2 + cung cach sua nhu p4_hoc_ft3 (span / kieu noi moi, seed 78), nhung
    VANG AP SAU KHI SUA (RIR rir_bank, RT60 ~0,3-0,9 s; khac RIR ShoeBox co dinh cua p4_dieukien) va vang + on MUSAN SNR 10-25 dB sau khi sua;
    kem ban sinh doi THAT vang + on (that_vang da co trong p4_hoc_ft3). CHI HOC, khong cham."""
    import glob
    from scipy.signal import fftconvolve
    from v6.data.lockbox import Guard
    from experts.P4.sinh_dieu_kien import doc_on, them_on
    items = kho_items()
    ng = json.load(open(os.path.join(CACHE, "nguon.json")))
    tu = json.load(open(os.path.join(CACHE, "tu.json")))
    bank = np.load(os.path.join(C.P4, "cache", "rir_bank.npz"), allow_pickle=True)
    nz_bank = sorted(glob.glob(os.path.join(C.BASE, "data", "musan_noise", "noise", "**", "*.wav"), recursive=True))
    ten = "p4_hoc_vangsau"; rng = random.Random(78); nrng = np.random.default_rng(78); recs = []; guard = Guard(set_name=ten, allow_unknown_ids=True)
    def vang(z, h):
        h = np.asarray(h, np.float32); k0 = int(np.argmax(np.abs(h)))
        w = fftconvolve(z, h[k0:])[:len(z)].astype(np.float32)
        return (w / (np.abs(w).max() + 1e-9) * max(np.abs(z).max(), 1e-3)).astype(np.float32)
    def on(z):
        y = them_on(z, doc_on(nz_bank, len(z), nrng)[0], float(nrng.uniform(10, 25)))
        return (y / max(1.0, float(np.abs(y).max()) / 0.999)).astype(np.float32)
    meta0 = lambda i: {k: items[i]["meta"].get(k) for k in ("lang", "source", "person", "speaker", "license", "url")} | {"host_file": i, "vai_tro": "hoc_ft3"}
    jobs = [(r, 0) for r in ng["H"]] + [(r, 1) for r in ng["H"]] + [(r, 0) for r in ng.get("H2", [])]
    for n, (r, lan) in enumerate(jobs):
        gi, di = r["goc"], r["donor"]
        if gi not in tu or di not in tu or gi not in items or di not in items or guard.why({"id": gi, "meta": items[gi]["meta"]}) is not None:
            continue
        x = sf.read(items[gi]["wav"], dtype="float32")[0]; d = sf.read(items[di]["wav"], dtype="float32")[0]
        px, pd = lang(x, tu[gi]), lang(d, tu[di])
        op = ("xoa", "thay", "chen")[n % 3]; kieu = KIEU[rng.randrange(4)]
        sp = _span(px, len(tu[gi]), rng, op)
        dsp = (_span(pd, len(tu[di]), rng, "thay", sp if di == gi else None) if sp else None) if op != "xoa" else (0, 0)
        if not sp or not dsp:
            continue
        kind = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}[op]
        o = sua(x, px, op, sp[0], sp[1], kieu, d, pd, dsp[0], dsp[1])
        if o is None:
            continue
        y, e = o
        if op != "xoa":
            e["donor_file"] = di; e["donor_where"] = "cung_ban_ghi" if di == gi else "ban_ghi_khac"
        h = bank["h"][rng.randrange(len(bank["h"]))]
        recs.append(_rec(ten, f"p4hv{lan}_vangsau_{kind}_{gi}", kind, vang(y, h), meta0(gi), e, {"bien_the": f"vangsau_{kieu}"}))
        h2 = bank["h"][rng.randrange(len(bank["h"]))]
        recs.append(_rec(ten, f"p4hv{lan}_vangsauon_{kind}_{gi}", kind, on(vang(y, h2)), meta0(gi), dict(e), {"bien_the": f"vangsau_on_{kieu}"}))
        if lan == 0:
            recs.append(_rec(ten, f"p4hv_thatvangon_{gi}", "nguyen_ban", on(vang(x, h2)), meta0(gi), None, {"bien_the": "that_vang_on"}))
    _ghi(ten, recs, f"Tap HOC FT-3r nham T4.5 (CHI HOC, khong cham): {len(recs)} ban ghi tu nhom H / H2 (nguoi noi ngoai bo cham): sua roi VANG (rir_bank) / VANG + ON MUSAN 10-25 dB; kem ban that vang + on.")
    print(ten, len(recs))


def asr() -> None:
    from experts.P4.claude_sua_tay import ZIP, tu_tu_token
    items = kho_items()
    ng = json.load(open(os.path.join(CACHE, "nguon.json")))
    p = os.path.join(CACHE, "tu.json")
    out = json.load(open(p)) if os.path.exists(p) else {}
    ids = {(r[k], r["lang"]) for g in ng.values() for r in g for k in ("goc", "donor")}
    vi = sorted(i for i, lg in ids if lg == "vi" and i not in out)
    en = sorted(i for i, lg in ids if lg == "en" and i not in out)
    if vi:
        import sherpa_onnx
        r = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f"{ZIP}/encoder-epoch-12-avg-8.onnx", decoder=f"{ZIP}/decoder-epoch-12-avg-8.onnx",
                                                          joiner=f"{ZIP}/joiner-epoch-12-avg-8.onnx", tokens=f"{ZIP}/tokens.txt", num_threads=8,
                                                          decoding_method="modified_beam_search")
        for i in vi:
            x = sf.read(items[i]["wav"], dtype="float32")[0]
            st = r.create_stream(); st.accept_waveform(SR, x); r.decode_stream(st)
            out[i] = tu_tu_token(list(st.result.tokens), list(st.result.timestamps), len(x) / SR)
        json.dump(out, open(p, "w"))
    if en:
        import torch
        from transformers import pipeline
        asr_p = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=0 if torch.cuda.is_available() else -1, chunk_length_s=30)
        for i in en:
            x = sf.read(items[i]["wav"], dtype="float32")[0]
            res = asr_p({"raw": x, "sampling_rate": SR}, return_timestamps="word", generate_kwargs={"language": "en", "task": "transcribe"})
            ws = [[c["text"].strip(), float(c["timestamp"][0])] for c in res["chunks"] if c["text"].strip()]
            out[i] = [[w, round(a, 3), round(ws[k + 1][1] if k + 1 < len(ws) else len(x) / SR, 3)] for k, (w, a) in enumerate(ws)]
        json.dump(out, open(p, "w"))
    print(len(out), "tep co moc tu ->", p)


def _ghi(ten: str, recs: list, mo_ta: str) -> None:
    root = os.path.join(V6, ten)
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(f"# {ten} — E2 sua thuoc (chi CHAM)\n\n{mo_ta}\nMa: `experts/P4/e2_sua_thuoc.py`.\n")


def _rec(ten, rid, kind, y, meta0, e, extra):
    d = os.path.join(V6, ten, kind); os.makedirs(d, exist_ok=True)
    sf.write(os.path.join(d, rid + ".wav"), y, SR, subtype="PCM_16")
    lv = (["03_ghep_chen"], ["03_ghep_giong_that"]) if e else (["01_nguyen_ban"], [])
    ed = [{"level2": "03_ghep_giong_that", "kind": "segment", **e, "tool": "p4_e2_sua_thuoc", "nguoi_sua": "MO_PHONG_may"}] if e else []
    return {"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{ten}/{kind}/{rid}.wav",
            "meta": {**meta0, "level1": lv[0], "level2": lv[1], "source_edit": "mo_phong" if e else None, "edits": ed, **extra}}


def _span(px: dict, n: int, rng: random.Random, op: str, tranh: tuple | None = None) -> tuple[int, int] | None:
    """chon tu i..j co lang hai dau (xoa / thay) hoac lang truoc i (chen); 60 % 1-3 tu, 40 % 4-8 tu.
    tranh = (i0, j0): doan dan lay trong chinh tep phai cach doan sua >= 3 tu."""
    L = rng.randint(1, 3) if rng.random() < 0.6 else rng.randint(4, 8)
    ok = lambda i: tranh is None or i + L - 1 < tranh[0] - 3 or i > tranh[1] + 3
    c = [i for i in range(1, n - 1) if i in px and ok(i) and (op == "chen" or (i + L - 1 <= n - 2 and i + L in px))]
    if not c:
        return None
    i = rng.choice(c)
    return i, (i if op == "chen" else i + L - 1)


def sinh() -> None:
    from v6.data.lockbox import Guard
    items = nguon_items()
    ng = json.load(open(os.path.join(CACHE, "nguon.json")))
    tu = json.load(open(os.path.join(CACHE, "tu.json")))
    meta0 = lambda i: {k: items[i]["meta"].get(k) for k in ("lang", "source", "person", "speaker")} | {"host_file": i, "bac": "catlang"}
    # (a) catlang A / B
    for g in ("A", "B"):
        ten = f"p4_catlang_{g}"; rng = random.Random(ord(g)); recs = []; guard = Guard(set_name=ten, allow_unknown_ids=True)
        for n, r in enumerate(ng[g]):
            gi, di = r["goc"], r["donor"]
            if guard.why({"id": gi, "meta": items[gi]["meta"]}) is not None:
                continue
            x = sf.read(items[gi]["wav"], dtype="float32")[0]; d = sf.read(items[di]["wav"], dtype="float32")[0]
            px, pd = lang(x, tu[gi]), lang(d, tu[di])
            op = ("xoa", "thay", "chen")[n % 3]
            sp = _span(px, len(tu[gi]), rng, op)
            dsp = (_span(pd, len(tu[di]), rng, "thay", sp if di == gi else None) if sp else None) if op != "xoa" else (0, 0)
            if not sp or not dsp:
                continue
            for kieu in KIEU:
                o = sua(x, px, op, sp[0], sp[1], kieu, d, pd, dsp[0], dsp[1])
                if o is None:
                    break
                y, e = o
                if op != "xoa":
                    e["donor_file"] = di; e["donor_where"] = "cung_ban_ghi" if di == gi else "ban_ghi_khac"
                kind = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}[op]
                recs.append(_rec(ten, f"p4cl{g.lower()}_{kieu}_{kind}_{gi}", kind, y, meta0(gi), e, {"bien_the": kieu, "thu_thuat": [f"catlang_{kieu}"]}))
            o = rut(x, px, rng)
            if o:
                recs.append(_rec(ten, f"p4cl{g.lower()}_rl_{gi}", "nguyen_ban", o[0], meta0(gi), None, {"bien_the": "rut_lang", "rut_tai": round(o[1], 3)}))
        _ghi(ten, recs, f"Seed {g} ({'chon / phat trien, dung cho E3' if g == 'A' else 'chi BAO'}): {len(recs)} ban ghi; bac «cat giua lang» S1-S4 + ban rut_lang lanh tinh.")
        print(ten, len(recs))
    # (b) vang truoc khi sua
    bank = np.load(os.path.join(C.P4, "cache", "rir_bank.npz"), allow_pickle=True)
    rts = bank["rt"]; ten = "p4_vangtruoc"; rng = random.Random(5); recs = []
    from scipy.signal import fftconvolve
    def vang(z, h):
        h = np.asarray(h, np.float32); k0 = int(np.argmax(np.abs(h)))
        w = fftconvolve(z, h[k0:])[:len(z)].astype(np.float32)
        return (w / (np.abs(w).max() + 1e-9) * max(np.abs(z).max(), 1e-3)).astype(np.float32)
    for n, r in enumerate(ng["V"]):
        gi, di = r["goc"], r["donor"]
        rt_t = (0.3, 0.6, 0.9)[n % 3]
        hi = int(np.argmin(np.abs(rts - rt_t)) if rng.random() < 0 else rng.choice(list(np.argsort(np.abs(rts - rt_t))[:20])))
        x = vang(sf.read(items[gi]["wav"], dtype="float32")[0], bank["h"][hi]); d = vang(sf.read(items[di]["wav"], dtype="float32")[0], bank["h"][hi])
        x0, d0 = sf.read(items[gi]["wav"], dtype="float32")[0], sf.read(items[di]["wav"], dtype="float32")[0]
        px, pd = lang(x0, tu[gi]), lang(d0, tu[di])                     # cho lang tim tren ban kho (nguoi sua nhin dang song co duoi vang -> giu vi tri)
        op = ("xoa", "thay", "chen")[n % 3]
        sp = _span(px, len(tu[gi]), rng, op)
        dsp = (_span(pd, len(tu[di]), rng, "thay", sp if di == gi else None) if sp else None) if op != "xoa" else (0, 0)
        ex = {"rt60": round(float(rts[hi]), 2), "rir": hi, "bac": "vang_truoc"}
        recs.append(_rec(ten, f"p4vt_that_{gi}", "nguyen_ban", x, meta0(gi) | ex, None, {"bien_the": "that_vang"}))
        if not sp or not dsp:
            continue
        for kieu in ("S1", "S4", "F"):
            o = sua(x, px, op, sp[0], sp[1], kieu, d, pd, dsp[0], dsp[1])
            if o is None:
                break
            y, e = o
            if op != "xoa":
                e["donor_file"] = di; e["donor_where"] = "cung_ban_ghi" if di == gi else "ban_ghi_khac"
            kind = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}[op]
            recs.append(_rec(ten, f"p4vt_{kieu}_{kind}_{gi}", kind, y, meta0(gi) | ex, e, {"bien_the": kieu, "thu_thuat": [f"vangtruoc_{kieu}"]}))
    _ghi(ten, recs, f"{len(recs)} ban ghi: nguyen_ban -> RIR (rir_bank, khac 3 RIR bo cham) -> cat o lang S1 / S4 / F; kem ban that da vang (01).")
    print(ten, len(recs))
    print("(a), (b) xong; (c) chay rieng: sinh --phan c")


def sinh_c() -> None:
    """(c) tach buoc kenh — khong can ASR, chay song song duoc voi (a), (b)."""
    items = nguon_items()
    from v6.phone import channels as CH
    os.environ["PATH"] = FFD + os.pathsep + os.environ["PATH"]
    def dtx(z):
        with tempfile.TemporaryDirectory() as t:
            a, b = os.path.join(t, "a.f32"), os.path.join(t, "b.amr")
            np.asarray(z, np.float32).tofile(a)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", a, "-c:a", "libvo_amrwbenc", "-b:a", "12.65k", "-dtx", "1", b], check=True)
            o = subprocess.run(["ffmpeg", "-v", "error", "-i", b, "-f", "f32le", "-ar", "16000", "-ac", "1", "-"], capture_output=True, check=True).stdout
        return CH.align(np.frombuffer(o, np.float32).copy(), z)
    TK = {"ns1_only": lambda z: CH.webrtc(z, 1, False), "ns2_agc_only": lambda z: CH.webrtc(z, 2, True),
          "aac32_only": lambda z: CH.codec(z, "aac", 32, 16000), "amrwb_dtx": dtx}
    dk = json.load(open(os.path.join(V6, "p4_dieukien_kenh", "manifest.json"), encoding="utf-8"))
    srcs = sorted({r["src"] for r in dk if r["src"] in items and (items[r["src"]]["kind"].startswith("xoa") or items[r["src"]]["kind"] == "nguyen_ban")})
    ten = "p4_tachkenh"; recs = []
    for s in srcs:
        z = sf.read(items[s]["wav"], dtype="float32")[0]
        for cfg, f in TK.items():
            y = f(z); y = (y / max(1.0, float(np.abs(y).max()) / 0.999)).astype(np.float32)
            kind = items[s]["kind"]; rid = f"p4tk_{cfg}_{s}"
            dd = os.path.join(V6, ten, kind); os.makedirs(dd, exist_ok=True)
            sf.write(os.path.join(dd, rid + ".wav"), y, SR, subtype="PCM_16")
            m = dict(items[s]["meta"]); m.pop("lockbox", None)
            recs.append({"id": rid, "kind": kind, "cfg": cfg, "src": s, "wav": f"../v6/{ten}/{kind}/{rid}.wav", "meta": {**m, "kenh_tach": cfg}})
    _ghi(ten, recs, f"{len(recs)} ban ghi = {len(srcs)} nguon cua p4_dieukien_kenh (xoa + that) x 4 buoc kenh tach rieng: {', '.join(TK)}.")
    print(ten, len(recs))


def bao() -> None:
    """bang % bat dung / vu oan theo bien the (fuse1, verify_v1) cho (a), (b); (c) qua do_dieu_kien (chuoi chay)."""
    import pickle
    from collections import defaultdict
    from experts.P4 import do_dieu_kien as DK
    from experts.P4.do_tep_dai import dem_tep
    from experts.P4.do_theo_nguon import wilson
    items = C.items_nat()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    L = ["# E2 — sửa thước: bậc «cắt giữa lặng» (a) và «vang trước khi sửa» (b)", "",
         "ngansach3, ngưỡng từ tệp thật natvi / naten fold khác, giải mã chính thức (`do_tep_dai.dem_tep`). Chỉ chấm verify_v1 / fuse1.", ""]
    for ten in ("p4_catlang_A", "p4_catlang_B", "p4_vangtruoc"):
        recs = json.load(open(os.path.join(V6, ten, "manifest.json"), encoding="utf-8"))
        L += [f"## {ten}", "", "| arm | biến thể | ngôn ngữ | ghép bắt / n | xoá bắt / n | vu oan (tệp 01) / n |", "|---|---|---|---|---|---|"]
        for arm, natp in (("fuse1", None), ("verify_v1", "fcombo_v_vbal")):
            nat = {i: v[:, :2] for i, v in C.fuse1().items()} if natp is None else pickle.load(open(os.path.join(C.OOF_DIR, natp + ".pkl"), "rb"))
            th = DK.nguong(nat, real)
            sc = pickle.load(open(os.path.join(C.OOF_DIR, f"{'fuse1' if arm == 'fuse1' else 'fcombo'}_{ten}.pkl"), "rb"))
            g = defaultdict(list)
            for r in recs:
                g[(r["meta"].get("bien_the"), r["meta"]["lang"])].append(r)
                if ten == "p4_vangtruoc" and r["meta"].get("bien_the") != "that_vang":
                    g[(f"{r['meta']['bien_the']} RT60≈{(0.3, 0.6, 0.9)[int(np.argmin(np.abs(np.array([0.3, 0.6, 0.9]) - r['meta']['rt60'])))]}", "chung")].append(r)
            for (bt, lg), rs in sorted(g.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
                o = dem_tep(rs, sc, th)
                cell = lambda k: (f"{o[k][0]} / {o[k][1]} = {o[k][0] / o[k][1]:.0%}" if o[k][1] else "—")
                L.append(f"| {arm} | {bt} | {lg} | {cell('ghep')} | {cell('xoa')} | {cell('vu_oan')} |")
        L.append("")
    L += ["So sánh: bộ sinh nhóm natvi / naten (verify_v1) xoá 31 % / 42 %, ghép ~57–87 %; vang SAU khi sửa: `experts/P4/dem/DIEU_KIEN_verify_v1.md`; "
          "tách bước kênh: `experts/P4/dem/DIEU_KIEN_{fuse1,verify_v1}_tachkenh.md`."]
    p = os.path.join(C.DEM, "E2_SUA_THUOC.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = np.zeros(SR * 4, np.float32)
    for a, b in ((0.2, 1.0), (1.3, 2.0), (2.4, 3.6)):                  # 3 «tu» co lang 1,0-1,3 va 2,0-2,4
        x[int(a * SR):int(b * SR)] = 0.3 * rng.standard_normal(int((b - a) * SR))
    x += 1e-4 * rng.standard_normal(len(x)).astype(np.float32)
    words = [["a", 0.2, 1.3], ["b", 1.3, 2.4], ["c", 2.4, 4.0]]
    px = lang(x, words)
    assert 1 in px and 2 in px and 1.0 <= px[1][0] < px[1][1] <= 1.34, px
    for kieu in KIEU:
        y, e = sua(x, px, "xoa", 1, 1, kieu)
        assert abs(len(y) / SR - (4.0 - e["deleted_s"])) < 0.02, (kieu, len(y), e)
        ia = int(round(e["joint"] * SR))
        assert np.allclose(y[:ia - 200], x[:ia - 200]), kieu           # truoc moi trung tung mau
    o = rut(x, px, random.Random(0))
    assert o is not None and len(o[0]) < len(x)
    print("e2_sua_thuoc selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["chon", "chon_hoc", "asr", "sinh", "sinh_hoc", "sinh_hoc_vangsau", "bao", "selftest"])
    ap.add_argument("--phan", default="ab", choices=["ab", "c"], help="sinh: ab = catlang + vang truoc (can ASR); c = tach kenh")
    a = ap.parse_args()
    {"chon": chon, "chon_hoc": chon_hoc, "asr": asr, "sinh": (sinh_c if a.phan == "c" else sinh), "sinh_hoc": sinh_hoc, "sinh_hoc_vangsau": sinh_hoc_vangsau, "bao": bao, "selftest": selftest}[a.buoc]()
