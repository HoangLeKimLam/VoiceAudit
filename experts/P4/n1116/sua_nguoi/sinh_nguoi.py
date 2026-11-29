# -*- coding: utf-8 -*-
"""sua_nguoi (P4 17/11): bo HOC p4_dd_nguoi_{vi,en} mo phong «kieu NGUOI sua» (Audacity / DAW / app video / podcast) — chi tiet va
nguon web trong lanes/P4/moi_1116/BAO_sua_nguoi.md. KHONG dung tap sua tay (chi cham) de dat tham so.
Nguon (hop le, fold = crc32(person) % 5 do he thong tinh):
  nat : ban goc data/natural_v6/hosts{,_en} (vi bo VSS), tu ASR co san trong hosts.jsonl;
  dd  : tep THAT (nguyen_ban) cua p4_dd_tepdai_* -> trich 12-25 s quanh giua tep (nguoi dung cat clip ngan de sua).
Moi nguon -> 1 tep sua (op xoay vong xoa / thay / chen), kieu nguoi sua rut theo KIEU (ti le ghi o the bo), roi buoc XUAT ca tep.
  .venv/bin/python -X utf8 -B experts/P4/n1116/sua_nguoi/sinh_nguoi.py --lang vi [--n-nat 1800] [--lim 0]
  .venv/bin/python -X utf8 -B experts/P4/n1116/sua_nguoi/sinh_nguoi.py selftest"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np
import soundfile as sf

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

SR = 16000
FFMPEG = "/data/work/longvnm/local/VoiceAudit_dl/ffmpeg_static/ffmpeg-7.0.2-amd64-static"
KIND = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}
SUB = {"xoa": "cat_bo", "thay": "thay_that", "chen": "chen_that"}
# kieu nguoi sua: (ti le, cong cu) — tham so cu the trong ap_kieu()
KIEU = {"audacity_cung": (0.28, "Audacity (Delete / Paste, khong fade)"),
        "audacity_fade": (0.18, "Audacity (Fade Out / Fade In tuyen tinh hai mep)"),
        "daw_xfade": (0.16, "REAPER / Cubase / Audition multitrack (crossfade cong suat khong doi)"),
        "app_video": (0.16, "CapCut / Premiere (cat theo luoi khung hinh)"),
        "podcast": (0.10, "bien tap podcast (lap khoang lang bang tieng nen phong)"),
        "cat_ca_lang": (0.12, "Audacity (chon roi xoa ca khoang lang / dan kem khoang lang)")}
# buoc xuat ca tep (doc lap voi kieu): (ti le, codec, kbps, enc_sr)
XUAT = (("wav16", 0.45), ("mp3", 0.20), ("aac", 0.25), ("aac_dt", 0.10))


# ------------------------------------------------------------------ ham thuan
def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(x, np.float64))) + 1e-12))


def nang_luong_min(x, lo: float, hi: float) -> float:
    """Diem nang luong thap nhat (cua so 10 ms, buoc 2,5 ms) trong [lo, hi] giay — nguoi nhin dang song cat o cho «phang» nhat."""
    h, st = int(0.010 * SR), int(0.0025 * SR)
    a, b = max(0, int(lo * SR)), min(len(x) - h, int(hi * SR))
    if b <= a:
        return (lo + hi) / 2
    e = [float(np.mean(np.square(x[i:i + h]))) for i in range(a, b, st)]
    return (a + int(np.argmin(e)) * st + h // 2) / SR


def qua_0(x, t: float, r: float = 0.005) -> float:
    """Diem qua 0 di len gan t nhat trong +-r giay (Audacity «At Zero Crossings», phim Z); khong co -> giu t."""
    i0, a, b = int(t * SR), max(1, int((t - r) * SR)), min(len(x) - 1, int((t + r) * SR))
    s = np.where((x[a - 1:b - 1] < 0) & (x[a:b] >= 0))[0] + a
    return float(s[np.argmin(np.abs(s - i0))] / SR) if len(s) else t


def bien(x, words, k: int, st: dict, rng) -> float:
    """Moc cat TRUOC tu k (k >= 1): nhin dang song quanh khe tu k-1 / tu k, + sai so tay, + Z / luoi khung theo kieu."""
    e0, s1 = words[k - 1][2], words[k][1]
    lo, hi = (e0 - 0.03, s1 + 0.03) if s1 > e0 else ((e0 + s1) / 2 - 0.04, (e0 + s1) / 2 + 0.04)
    t = nang_luong_min(x, lo, hi) + float(np.clip(rng.normal(0, st.get("tay_ms", 8) / 1000), -0.03, 0.03))
    if st.get("fps"):
        t = round(t * st["fps"]) / st["fps"]
    elif rng.random() < st.get("p_z", 0.0):
        t = qua_0(x, t)
    return float(np.clip(t, 0.02, len(x) / SR - 0.02))


def mep(x, n: int, vao: bool):
    """fade tuyen tinh n mau o dau (vao) / cuoi (ra) doan."""
    y = np.asarray(x, np.float32).copy(); n = min(n, len(y) // 2)
    if n > 1:
        r = np.linspace(0, 1, n, dtype=np.float32)
        if vao:
            y[:n] *= r
        else:
            y[-n:] *= r[::-1]
    return y


def noi(parts: list, mode: str, ms: float) -> tuple[np.ndarray, list]:
    """Noi cac doan: 'cung' (noi thang) | 'dip' (fade ra / fade vao rieng tung mep, kieu Audacity Fade Out/In) |
    'cp' (chong lan ms, cong suat khong doi sin/cos, kieu crossfade DAW / Premiere Constant Power).
    -> (y, moc noi tinh bang mau tren y)."""
    n = int(ms * SR / 1000)
    ps = [np.asarray(p, np.float32) for p in parts]
    if mode == "dip":
        ps = [mep(mep(p, n, True) if j > 0 else p, n, False) if j < len(ps) - 1 else mep(p, n, True) for j, p in enumerate(ps)]
    out, js = ps[0], []
    for p in ps[1:]:
        m = min(n, len(out) // 2, len(p) // 2) if mode == "cp" else 0
        if m > 1:
            th = np.linspace(0, np.pi / 2, m, dtype=np.float32)
            mix = out[-m:] * np.cos(th) + p[:m] * np.sin(th)
            js.append(len(out) - m // 2); out = np.concatenate([out[:-m], mix, p[m:]])
        else:
            js.append(len(out)); out = np.concatenate([out, p])
    return out, js


def tieng_nen(x, n: int) -> np.ndarray:
    """Tieng nen phong: doan 0,3 s nang luong thap nhat cua tep, lap cho du n mau (podcast: lap khe bang room tone)."""
    h = int(0.3 * SR)
    if len(x) <= h:
        return np.zeros(n, np.float32)
    st = np.arange(0, len(x) - h, SR // 20)
    i = st[int(np.argmin([rms(x[s:s + h]) for s in st]))]
    return np.resize(np.asarray(x[i:i + h], np.float32), n)


# ------------------------------------------------------------------ kieu nguoi sua
def rut_kieu(rng) -> str:
    k = list(KIEU)
    return k[int(rng.choice(len(k), p=np.array([KIEU[c][0] for c in k]) / sum(KIEU[c][0] for c in k)))]


def tham_so(kieu: str, rng) -> dict:
    """tham so cu the cua mot lan sua theo kieu (ghi vao meta)."""
    if kieu == "audacity_cung":
        return {"noi": "cung", "ms": 0.0, "p_z": 0.4, "tay_ms": 10, "gain": "khong"}
    if kieu == "audacity_fade":
        return {"noi": "dip", "ms": float(rng.uniform(5, 30)), "p_z": 0.3, "tay_ms": 8, "gain": "tai"}
    if kieu == "daw_xfade":
        return {"noi": "cp", "ms": 10.0 if rng.random() < 0.5 else float(rng.uniform(3, 15)), "tay_ms": 6, "gain": "lufs_tep"}
    if kieu == "app_video":
        fps = float(rng.choice([25.0, 30.0]))
        cp = rng.random() < 0.3
        return {"noi": "cp" if cp else "cung", "ms": float(rng.choice([1, 2]) * 1000 / fps) if cp else 0.0, "fps": fps, "tay_ms": 12,
                "gain": "auto_match" if rng.random() < 0.5 else "khong"}
    if kieu == "podcast":
        return {"noi": "cp", "ms": float(rng.uniform(3, 10)), "tay_ms": 5, "gain": "lufs_tep", "lang_s": float(rng.uniform(0.12, 0.35))}
    if kieu == "cat_ca_lang":
        return {"noi": "cung" if rng.random() < 0.5 else "dip", "ms": float(rng.uniform(5, 20)), "tay_ms": 10, "gain": "khong",
                "tho": True, "le_s": float(rng.uniform(0.05, 0.25))}
    raise ValueError(kieu)


def he_so(st: dict, seg, host, donor_file, rng) -> float:
    """he so am luong cho doan dan: khong (tho) | tai (khop theo tai, du +-3 dB) | lufs_tep (Match Loudness ca tep, Audition)
    | auto_match (Premiere: doan ngan -> muc hoi thoai ca tep host)."""
    g = st["gain"]
    if g == "khong":
        return 1.0
    if g == "lufs_tep":
        return rms(host) / rms(donor_file)
    k = rms(host) / max(rms(seg), 1e-6)
    return k * 10 ** (rng.uniform(-3, 3) / 20) if g == "tai" else k


def chon_cum(words, n: int, dur: float, rng, le: float = 0.5):
    """cum tu [k..m] dai n, k >= 1, m <= len-2, nam trong [le, dur - le]."""
    for _ in range(40):
        n2 = max(1, min(n, len(words) - 2))
        if len(words) - 1 - n2 < 1:
            return None
        k = int(rng.integers(1, len(words) - n2)); m = k + n2 - 1
        if words[k][1] >= le and words[m][2] <= dur - le and words[m + 1][1] - words[k - 1][2] <= 5.0:
            return k, m
        n = max(1, n - 1)
    return None


def so_tu(rng, op: str) -> int:
    if op == "chen":
        return int(rng.choice([1, 1, 2, 3, int(rng.integers(4, 7))]))
    return int(rng.choice([1, 2, 3, int(rng.integers(4, 7)), int(rng.integers(7, 13))], p=[0.30, 0.25, 0.15, 0.18, 0.12]))


def cat_doan(xd, wd, k: int, m: int, st: dict, rng):
    """doan cho (tu k..m cua tep cho) cat theo cung kieu nhin; kieu tho: lem them khoang lang hai ben."""
    a = bien(xd, wd, k, st, rng) if k >= 1 else max(0.0, wd[0][1] - 0.03)
    b = bien(xd, wd, m + 1, st, rng) if m + 1 < len(wd) else min(len(xd) / SR, wd[m][2] + 0.03)
    if st.get("tho"):
        a, b = max(0.0, a - st["le_s"] * rng.random()), min(len(xd) / SR, b + st["le_s"] * rng.random())
    return xd[int(a * SR):int(b * SR)]


def sua(x, words, op: str, st: dict, rng, donor=None):
    """Mot thao tac tren x (float32 16 kHz). donor = (xd, wd, ten, noi_cho, xd_tep) cho thay / chen.
    -> (y, edit dict) hoac None. Moc tinh tren tep RA."""
    dur = len(x) / SR
    if op == "chen":
        k = int(rng.integers(2, len(words) - 1)) if len(words) > 3 else None
        if k is None or not (0.5 <= words[k][1] <= dur - 0.5):
            return None
        a = b = bien(x, words, k, st, rng); rm = ""
    else:
        km = chon_cum(words, so_tu(rng, op), dur, rng)
        if km is None:
            return None
        k, m = km
        if st.get("tho") and op == "xoa":                     # chon ca khoang lang: noi sat tu truoc voi tu sau
            a = words[k - 1][2] + float(rng.uniform(0, 0.03)); b = words[m + 1][1] - float(rng.uniform(0, 0.03))
        else:
            a, b = bien(x, words, k, st, rng), bien(x, words, m + 1, st, rng)
        if b - a < 0.08:
            return None
        rm = " ".join(w[0] for w in words[k:m + 1])
    t_goc = round(a, 4)                                            # moc cat tren tep GOC (cho hang doi chung «cung cho, chua sua»)
    ia, ib = int(round(a * SR)), int(round(b * SR))
    trai, phai = x[:ia], x[ib:]
    if op == "xoa":
        mid = []
        if st.get("lang_s"):                                   # podcast: dat lai khe = room tone
            mid = [tieng_nen(x, int(st["lang_s"] * SR))]
        y, js = noi([trai] + mid + [phai], st["noi"], st["ms"])
        t = (js[0] + js[-1]) / 2 / SR if mid else js[0] / SR
        return y, {"op": "xoa_loi", "joint": round(t, 4), "start": round(max(0.0, t - 0.25), 4), "end": round(min(len(y) / SR, t + 0.25), 4),
                   "deleted": rm, "deleted_s": round(b - a, 3), "t_goc": t_goc}
    xd, wd, ten, noi_cho, xdt = donor
    n = so_tu(rng, op)
    for _ in range(20):
        kk = int(rng.integers(0, max(1, len(wd) - n))); mm = min(len(wd) - 1, kk + n - 1)
        seg = cat_doan(xd, wd, kk, mm, st, rng)
        if 0.1 <= len(seg) / SR <= 5.0:
            break
    else:
        return None
    g = he_so(st, seg, x, xdt, rng); seg = np.clip(seg * g, -1, 1).astype(np.float32)
    y, js = noi([trai, seg, phai], st["noi"], st["ms"])
    s, e = js[0] / SR, js[1] / SR
    if not 0.1 <= e - s <= 5.0:
        return None
    return y, {"op": KIND[op], "start": round(s, 4), "end": round(e, 4), "removed": rm, "inserted": " ".join(w[0] for w in wd[kk:mm + 1]),
               "donor_file": ten, "donor_where": noi_cho, "gain_db": round(20 * np.log10(max(g, 1e-6)), 2), "t_goc": t_goc}


def xuat(y, rng) -> tuple[np.ndarray, dict]:
    """Buoc XUAT ca tep sau khi sua: chuan hoa am luong (p 0,4; muc loi -26..-18 dBFS, dinh <= -1 dBFS) roi WAV 16 bit / MP3 / AAC (m4a) /
    AAC «xuat tu dien thoai». Codec qua v6.phone.channels.codec (bu tre ma hoa -> moc khong doi)."""
    from v6.phone import channels as CH
    y = np.asarray(y, np.float32); info = {}
    if rng.random() < 0.4:
        tg = float(rng.uniform(-26, -18)); y = y * (10 ** (tg / 20) / rms(y)); pk = float(np.abs(y).max())
        if pk > 0.891:
            y = y * (0.891 / pk)
        info["chuan_hoa_dbfs"] = round(tg, 1)
    c = [k for k, _ in XUAT][int(rng.choice(len(XUAT), p=[p for _, p in XUAT]))]
    if c == "mp3":
        kb = int(rng.choice([64, 96, 128, 192])); y = CH.codec(y, "mp3", kb, 44100); info["xuat"] = f"mp3_{kb}k_44k1"
    elif c == "aac":
        kb, es = int(rng.choice([64, 96, 128, 160])), int(rng.choice([44100, 48000])); y = CH.codec(y, "aac", kb, es); info["xuat"] = f"aac_{kb}k_{es // 1000}k"
    elif c == "aac_dt":
        y = CH.codec(y, "aac", 128, 48000); info["xuat"] = "aac_dien_thoai_128k_48k"
    else:
        info["xuat"] = "wav16"
    pk = float(np.abs(y).max())
    return (y * (0.999 / pk) if pk > 0.999 else y).astype(np.float32), info


# ------------------------------------------------------------------ nguon
def nguon_nat(lang: str) -> list:
    d = os.path.join(KHO, "data", "natural_v6", "hosts" if lang == "vi" else "hosts_en")
    out = []
    for l in open(os.path.join(d, "hosts.jsonl"), encoding="utf-8"):
        h = json.loads(l)
        if h["source"] == "vss":
            continue
        w = os.path.join(d, h["source"], h["file"] + ".wav")
        if os.path.exists(w) and len(h.get("words") or []) >= 6:
            out.append({"loai": "nat", "file": h["file"], "wav": w, "words": [list(t) for t in h["words"]], "person": h["person"], "speaker": h["person"],
                        "source": h["source"], "recording": h.get("cluster") or h["file"], "lang": lang, "off": 0.0, "dur": None})
    return out


def nguon_dd(lang: str, rng) -> list:
    """tep that nguyen_ban cua p4_dd_tepdai_* -> clip 12-25 s (bat dau / ket thuc o ranh gioi tu) quanh giua tep."""
    bo = {"vi": [("p4_dd_tepdai_vi", "cao_dd_vi")], "en": [("p4_dd_tepdai_en", "cao_dd_en"), ("p4_dd_tepdai_en_earn", "cao_dd_en_earn")]}[lang]
    out = []
    for b, ng in bo:
        hs = {}
        for l in open(os.path.join(KHO, "data", "scrape", ng, "hosts.jsonl"), encoding="utf-8"):
            h = json.loads(l); hs[h["file"]] = h
        for r in json.load(open(os.path.join(KHO, "data_labels", "v6", b, "manifest.json"), encoding="utf-8")):
            if r["kind"] != "nguyen_ban" or r["meta"]["host_file"] not in hs:
                continue
            h = hs[r["meta"]["host_file"]]; W = h["words"] if isinstance(h["words"], list) else json.loads(h["words"].replace("'", '"'))
            dur = float(h["dur"]); L = float(rng.uniform(12, 25)); c0 = float(rng.uniform(0.3, 0.7)) * max(dur - L, 0)
            ws = [w for w in W if c0 + 0.3 <= w[1] and w[2] <= c0 + L - 0.3]
            if len(ws) < 8:
                continue
            a, b2 = ws[0][1] - 0.25, ws[-1][2] + 0.25
            m = r["meta"]
            out.append({"loai": "dd", "file": h["file"], "wav": os.path.normpath(os.path.join(C.D.V4, r["wav"])), "person": m["person"], "speaker": m.get("speaker") or m["person"],
                        "source": m["source"], "recording": m.get("recording") or h["file"], "lang": lang, "off": round(a, 3), "dur": round(b2 - a, 3),
                        "words": [[w[0], round(w[1] - a, 3), round(w[2] - a, 3)] for w in ws], "the": {k: m.get(k) for k in ("url", "license", "channel_id", "giay_phep_ngoai_le") if m.get(k)}})
    return out


def doc(h) -> np.ndarray:
    if h["loai"] == "nat":
        x, sr = sf.read(h["wav"], dtype="float32", always_2d=True)
    else:
        info = sf.info(h["wav"]); x, sr = sf.read(h["wav"], start=int(h["off"] * info.samplerate), stop=int((h["off"] + h["dur"]) * info.samplerate), dtype="float32", always_2d=True)
    assert sr == SR, (h["wav"], sr)
    return x.mean(1)


def main() -> None:
    from v6.data.lockbox import Guard
    ap = argparse.ArgumentParser(); ap.add_argument("--lang", default="vi"); ap.add_argument("--n-nat", dest="n_nat", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--lim", type=int, default=0); ap.add_argument("--ten", default="")
    a = ap.parse_args()
    os.environ["PATH"] = FFMPEG + os.pathsep + os.environ["PATH"]
    ten = a.ten or f"p4_dd_nguoi_{a.lang}"; tt = {"vi": "p4ngv", "en": "p4nge"}[a.lang]
    rng = np.random.default_rng([a.seed, {"vi": 1, "en": 2}[a.lang]])
    kenh_cam = {l.strip()[3:-1] for l in open(os.path.join(KHO, "supplement", "kenh_tap_cham_long.md"), encoding="utf-8") if l.strip().startswith("- `") and l.strip().endswith("`")}
    nat = nguon_nat(a.lang); rng.shuffle(nat); nat = nat[:a.n_nat]
    src = nat + nguon_dd(a.lang, rng)
    src = [h for h in src if h["person"] not in kenh_cam][: a.lim or None]
    by_p = collections.defaultdict(list)
    for h in src:
        by_p[h["person"]].append(h)
    g = Guard(set_name=ten, allow_unknown_ids=True)
    root = os.path.join(KHO, "data_labels", "v6", ten); recs, dem = [], collections.Counter()
    for n, h in enumerate(src):
        op = ("xoa", "thay", "chen")[n % 3]
        kieu = rut_kieu(rng); st = tham_so(kieu, rng)
        try:
            x = doc(h)
        except Exception as e:                                       # noqa: BLE001
            dem[f"loi_doc:{type(e).__name__}"] += 1; continue
        donor = None
        if op != "xoa":
            khac = [d for d in by_p[h["person"]] if d["file"] != h["file"]]
            khac_bg = [d for d in khac if d["recording"] != h["recording"]]
            if rng.random() < 0.5 and (khac_bg or khac):
                d = (khac_bg or khac)[int(rng.integers(len(khac_bg or khac)))]
                xdt = doc(d); donor = (xdt, d["words"], d["file"], "khac_ban_ghi_cung_nguoi" if d["recording"] != h["recording"] else "cung_ban_ghi", xdt)
            else:                                                    # doan cho tu chinh tep, cach cho sua (chon ngau nhien trong tep; cung ban ghi)
                donor = (x, h["words"], h["file"], "cung_tep", x)
        out = None
        for _ in range(6):
            out = sua(x, h["words"], op, st, rng, donor)
            if out is not None:
                break
        if out is None:
            dem["khong_sua_duoc"] += 1; continue
        y, e = out
        y, xi = xuat(y, rng)
        kind = KIND[op]; rid = f"{tt}_{kind}_{n:05d}"
        e.update(level2="03_ghep_giong_that", kind="segment", sub=SUB[op], tool=KIEU[kieu][1], kieu_nguoi_sua=kieu, nguoi_sua="may_mo_phong_nguoi",
                 noi=st["noi"], fade_ms=round(st["ms"], 1), **{k: v for k, v in st.items() if k in ("fps", "p_z", "gain", "lang_s", "tho")}, **xi)
        if op == "xoa":
            e.pop("removed", None)
        meta = {"lang": a.lang, "source": h["source"], "person": h["person"], "speaker": h["speaker"], "host_file": h["file"], "recording": h["recording"],
                "nguon_loai": h["loai"], "clip_off_s": h["off"], "wav_goc": os.path.relpath(h["wav"], KHO), **h.get("the", {}), "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"],
                "source_edit": "mo_phong_nguoi", "edits": [e]}
        r = {"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{ten}/{kind}/{rid}.wav", "meta": meta}
        if g.why(r) is not None:
            dem["lockbox"] += 1; continue
        os.makedirs(os.path.join(root, kind), exist_ok=True)
        p = os.path.join(root, kind, rid + ".wav"); sf.write(p + ".tmp.wav", y, SR, subtype="PCM_16"); os.replace(p + ".tmp.wav", p)
        recs.append(r); dem[f"{op}:{kieu}"] += 1; dem[xi["xuat"].split("_")[0]] += 1
        if n % 300 == 0:
            print(f"  {n}/{len(src)}", flush=True)
    os.makedirs(root, exist_ok=True)
    mp = os.path.join(root, "manifest.json"); json.dump(recs, open(mp + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(mp + ".tmp", mp)
    print(f"{ten}: {len(recs)} tep sua tu {len(src)} nguon (nat {sum(h['loai'] == 'nat' for h in src)}, dd {sum(h['loai'] == 'dd' for h in src)}) -> {mp}")
    print(json.dumps(dict(sorted(dem.items())), ensure_ascii=False))


def selftest() -> None:
    os.environ["PATH"] = FFMPEG + os.pathsep + os.environ["PATH"]
    rng = np.random.default_rng(0)
    t = np.arange(SR * 6) / SR
    x = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    words = []
    for k in range(10):                                     # 10 «tu» 0,4 s cach nhau 0,15 s im lang
        s = 0.3 + k * 0.55; words.append([f"w{k}", round(s, 3), round(s + 0.4, 3)])
    env = np.zeros_like(x)
    for _, s, e in words:
        env[int(s * SR):int(e * SR)] = 1
    x = x * env + 0.001 * rng.standard_normal(len(x)).astype(np.float32)
    # bien roi vao khe im lang
    b = bien(x, words, 3, {"tay_ms": 0}, rng); assert words[2][2] - 0.005 <= b <= words[3][1] + 0.005, b
    # noi: do dai + moc
    y, js = noi([x[:SR], x[2 * SR:]], "cung", 0); assert len(y) == 5 * SR and js == [SR]
    y, js = noi([x[:SR], x[2 * SR:]], "cp", 10); assert len(y) == 5 * SR - 160 and js == [SR - 80]
    y, js = noi([x[:SR], x[SR:2 * SR], x[2 * SR:]], "dip", 20); assert len(y) == len(x) and y[SR] == 0 and js == [SR, 2 * SR]
    for kieu in KIEU:
        for op in ("xoa", "thay", "chen"):
            st = tham_so(kieu, rng)
            out = None
            for _ in range(10):
                out = sua(x, words, op, st, rng, (x, words, "f", "cung_tep", x))
                if out:
                    break
            assert out is not None, (kieu, op)
            y, e = out
            if op == "xoa":
                assert 0 < e["joint"] < len(y) / SR and e["deleted_s"] >= 0.08 and len(y) < len(x), (kieu, e)
            else:
                assert 0.1 <= e["end"] - e["start"] <= 5.0, (kieu, e)
    y2, info = xuat(x, np.random.default_rng(3))
    assert len(y2) == len(x) and np.isfinite(y2).all(), info
    from v6.phone import channels as CH
    z = CH.codec(x, "aac", 96, 48000); assert abs(CH.lag_of(z, x)) <= 2
    assert abs(qua_0(x, 0.5) - 0.5) <= 0.005
    print("sinh_nguoi selftest dat", info)


def the_bo(ten: str) -> None:
    """the bo README.md tu manifest (dem theo thao tac / kieu / xuat / nguon cho / loai nguon, so nguoi, fold, gio)."""
    root = os.path.join(KHO, "data_labels", "v6", ten); R = json.load(open(os.path.join(root, "manifest.json"), encoding="utf-8"))
    E = [(r, r["meta"]["edits"][0]) for r in R]; cnt = lambda f: dict(collections.Counter(f(r, e) for r, e in E).most_common())  # noqa: E731
    gio = sum(sf.info(os.path.normpath(os.path.join(C.D.V4, r["wav"]))).duration for r in R) / 3600
    txt = [f"# {ten} — bo HOC mo phong «kieu NGUOI sua» (agent sua_nguoi, 17/11)", "",
           "- **Khong phai sua tay that** (`source_edit = mo_phong_nguoi`, `nguoi_sua = may_mo_phong_nguoi`). Dung de HOC. Ma: `experts/P4/n1116/sua_nguoi/sinh_nguoi.py`.",
           "- Nguon: ban goc `data/natural_v6/hosts*` (vi bo VSS; tu ASR co san) + clip 12-25 s cat tu tep THAT `p4_dd_tepdai_*` (CC BY / CC BY-SA, url / license tung ban ghi). "
           "Fold = crc32(person) % 5. Khong dung tap sua tay / tap cham nao de dat tham so; tham so lay tu tai lieu cong cu (BAO_sua_nguoi.md §1).",
           f"- {len(R)} tep, {gio:.2f} h, {len({r['meta']['person'] for r in R})} nguoi; fold {cnt(lambda r, e: C.D.person_fold(r['meta']))}",
           f"- thao tac: {cnt(lambda r, e: r['kind'])}", f"- kieu nguoi sua (ti le rut {', '.join(f'{k} {v[0]:.2f}' for k, v in KIEU.items())}): {cnt(lambda r, e: e['kieu_nguoi_sua'])}",
           f"- xuat ca tep: {cnt(lambda r, e: e['xuat'].split('_')[0])}; chuan hoa am luong: {sum('chuan_hoa_dbfs' in e for _, e in E)}",
           f"- nguon cho (thay / chen): {cnt(lambda r, e: e.get('donor_where', '-'))}", f"- loai nguon: {cnt(lambda r, e: r['meta']['nguon_loai'])}",
           "- Kiem: `python -m v6.data.kiem_bo <manifest> --moi` + `python -m v6.data.lockbox check <manifest>` -> `kiem_bo.txt`."]
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write("\n".join(txt) + "\n"); print("\n".join(txt))


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else the_bo(sys.argv[2]) if sys.argv[1:2] == ["the"] else main()
