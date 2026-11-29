# -*- coding: utf-8 -*-
"""P4 15/11 — agent sua_tay_mp: «MÔ PHỎNG SỬA TAY — Claude, không phải người ngoài nhóm» (thay T4.7 / A1 khi không có người).
Bộ CHỈ BÁO (không học, không chọn biến thể): data_labels/v6/p4_suatay_mp, meta.giu_kin = true, source_edit = "mo_phong_tay",
meta.nguoi_sua = "claude_persona_<k>". Nhãn đến từ chính mã sửa (mốc nối tính trên tệp ra, không gõ tay).

8 «người sửa» (persona) với thói quen khác nhau: chỗ cắt (mốc ASR thô / đáy năng lượng / bắt điểm qua 0 / lẹm vào âm tiết / ngón tay
trên màn hình), nối (cắt cứng / fade / fade một phía / crossfade tuyến tính / crossfade đẳng công suất có tay nắm), khớp mức (không /
khớp RMS / chỉnh bằng tai), lấp room tone khi xoá, tần số dự án (16 / 22,05 / 44,1 / 48 kHz), chuẩn hoá cả tệp (đỉnh / mức RMS),
khử ồn cả tệp (dòng 02 riêng), xuất qua codec (WAV 16/24 bit, MP3, AAC, Opus). Chỗ sửa chọn theo NGHĨA từ mốc từ ASR của bản cào
(từ phủ định / mức độ / số, cụm, cả câu giữa hai khoảng lặng), không ngẫu nhiên. Tệp ngắn (4–16 s), vừa (16–64 s) = khúc liền
của bản ghi dài; tệp dài = cả bản ghi 1–10 phút (≥ 5 phút có chỗ sửa sau phút thứ 5).
  python experts/P4/thay_nguoi/sua_tay_mp/sinh.py selftest
  python experts/P4/thay_nguoi/sua_tay_mp/sinh.py sinh [--lim N]
  python experts/P4/thay_nguoi/sua_tay_mp/sinh.py dem      (đếm theo ô -> dem.md)"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import tempfile
import zlib

import numpy as np
import soundfile as sf
from scipy.signal import istft, resample_poly, stft
from scipy.ndimage import uniform_filter1d

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SET, TT, SR = "p4_suatay_mp", "p4smp", 16000
ROOT = os.path.join(BASE, "data_labels", "v6", SET)
R4 = os.path.join(BASE, "data_labels", "realistic_v4")
NGUON = {"en": ("p4_cao_en_dai", "cao_en_dai"), "vi": ("p4_cao_vi_dai", "cao_vi_dai")}
NHAN = "mô phỏng sửa tay — Claude, không phải người ngoài nhóm"

P = {  # persona: thói quen của một «người sửa»
    1: dict(ten="Audacity, người mới — cắt cứng, lẹm vào âm tiết", app="Audacity 3.x (mô phỏng)", snap="lem", join="cung", n_ms=(0, 0),
            level="khong", sr=16000, post=[], xuat="wav16", muc="vung"),
    2: dict(ten="Audacity, cẩn thận — đáy năng lượng + điểm qua 0, fade, Normalize −1 dB", app="Audacity 3.x (mô phỏng)", snap="lang_zc",
            join="fade", n_ms=(5, 15), level="tai", sr=44100, post=["dinh-1"], xuat="wav16", muc=None),
    3: dict(ten="Audition, kỹ — crossfade đẳng công suất, khớp mức, room tone, Match Loudness, MP3 192k", app="Adobe Audition (mô phỏng)",
            snap="lang", join="xcos", n_ms=(20, 50), level="rms", tone=True, sr=48000, post=["rms-23"], xuat="mp3_192k", muc="ky"),
    4: dict(ten="Reaper — auto-crossfade 10 ms tuyến tính, điểm qua 0, WAV 24 bit 48 kHz", app="REAPER (mô phỏng)", snap="lang_zc",
            join="xlin", n_ms=(10, 10), level="khong", sr=48000, post=[], xuat="wav24", muc=None),
    5: dict(ten="Ứng dụng điện thoại — chạm màn hình lệch mốc, cắt cứng, AAC 64k 44,1 kHz", app="ứng dụng sửa âm điện thoại (mô phỏng)",
            snap="ngon_tay", join="cung", n_ms=(0, 0), level="khong", sr=44100, post=[], xuat="aac_64k", muc="vung"),
    6: dict(ten="Audacity — sửa, fade, rồi Noise Reduction cả tệp + Normalize", app="Audacity 3.x (mô phỏng)", snap="lang", join="fade",
            n_ms=(10, 30), level="tai", sr=16000, post=["nr_audacity", "dinh-1"], xuat="wav16", muc="ky"),
    7: dict(ten="Audition — crossfade dài, khớp mức, room tone, khử ồn thích ứng (1/2 tệp), Opus 32k như tin nhắn thoại",
            app="Adobe Audition + ứng dụng nhắn tin (mô phỏng)", snap="lang", join="xcos", n_ms=(30, 60), level="rms", tone=True, sr=48000,
            post=["nr_afftdn?"], xuat="opus_32k", muc="ky"),
    8: dict(ten="Ocenaudio, người mới — mốc ASR thô, fade một phía, chỉnh mức bằng tai lệch, MP3 64k 22,05 kHz", app="Ocenaudio (mô phỏng)",
            snap="asr", join="fade_trai", n_ms=(15, 30), level="tai_lech", sr=22050, post=["dinh-0.1"], xuat="mp3_64k", muc="vung"),
}
VI = dict(phu={"không", "chưa", "chẳng", "đừng", "chả"}, muc={"có", "đã", "sẽ", "đang", "vẫn", "cũng", "rất", "lắm", "quá", "nhiều", "ít"},
          so={"một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười", "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ"})
EN = dict(phu={"not", "never", "no", "don't", "didn't", "can't", "won't", "isn't", "doesn't"},
          muc={"really", "very", "always", "also", "just", "only", "actually", "definitely", "probably", "maybe"},
          so={"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twenty", "hundred", "thousand", "million", "first", "second"})
NHOM = {"ngan": (4.0, 16.0), "vua": (16.0, 64.0), "dai": (60.0, 600.0)}
SO_O = {"ngan": 10, "vua": 10, "dai": 12}                     # mỗi (thao tác × ngôn ngữ): 32 tệp


# ---------------- nguyên tố (hàm thuần) ----------------
def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def day_nl(x, sr, lo, hi):
    """Đáy năng lượng khung 10 ms trong [lo, hi] giây (người nhìn dạng sóng đặt con trỏ ở chỗ lặng nhất)."""
    h = int(0.01 * sr); ia, ib = max(0, int(lo * sr)), min(len(x) - h, int(hi * sr))
    if ib <= ia:
        return (lo + hi) / 2
    e = [float(np.mean(x[i:i + h] ** 2)) for i in range(ia, ib, h // 2)]
    return (ia + int(np.argmin(e)) * (h // 2) + h // 2) / sr


def qua0(x, sr, t, w=0.005):
    """Điểm qua 0 gần t nhất trong ±w (phím Z của Audacity)."""
    i0, i1 = max(1, int((t - w) * sr)), min(len(x) - 1, int((t + w) * sr))
    z = np.flatnonzero(np.signbit(x[i0 - 1:i1 - 1]) != np.signbit(x[i0:i1])) + i0
    return float(z[np.argmin(np.abs(z - t * sr))] / sr) if len(z) else t


def moc(x, sr, words, k, snap, rng):
    """Mốc cắt ở ranh giới TRƯỚC từ k (words = [[w, s, e]]), theo thói quen persona."""
    s_k = words[k][1]; e_p = words[k - 1][2] if k > 0 else max(0.0, s_k - 0.3)
    lo, hi = max(e_p - 0.03, s_k - 0.25), s_k + 0.03
    if snap == "asr":
        return s_k - 0.01                                             # mốc ASR thô (wav2vec2 hay trễ → cắt dính phụ âm đầu)
    if snap == "lem":
        return s_k + rng.uniform(0.02, 0.06) if rng.random() < 0.5 else e_p - rng.uniform(0.02, 0.06)
    t = day_nl(x, sr, lo, max(hi, lo + 0.02))
    if snap == "lang_zc":
        return qua0(x, sr, t)
    if snap == "ngon_tay":
        return round((t + float(np.clip(rng.normal(0, 0.035), -0.08, 0.08))) / 0.01) * 0.01
    return t


def ghep(parts, joins, sr):
    """parts: [(src, a, b, gain)] (mẫu); joins: [(kieu, n)] giữa hai part liền nhau. Crossfade dùng TAY NẮM n/2 hai phía để mối nối
    nằm đúng điểm cắt. -> (y, seams giây trên tệp ra)."""
    y, seams = None, []
    for i, (src, a, b, g) in enumerate(parts):
        jl = joins[i - 1] if i else None; jr = joins[i] if i < len(joins) else None
        hl = jl[1] // 2 if jl and jl[0] in ("xlin", "xcos") else 0
        hr = jr[1] // 2 if jr and jr[0] in ("xlin", "xcos") else 0
        seg = (src[max(0, a - hl):b + hr] * g).astype(np.float32)
        if jr and jr[0] in ("fade", "fade_trai") and jr[1]:
            seg[-jr[1]:] *= np.linspace(1, 0, jr[1], dtype=np.float32)
        if jl and jl[0] == "fade" and jl[1]:
            seg[:jl[1]] *= np.linspace(0, 1, jl[1], dtype=np.float32)
        if y is None:
            y = seg; continue
        if hl:
            n = 2 * hl; t = np.linspace(0, 1, n, dtype=np.float32)
            fo, fi = (np.cos(t * np.pi / 2), np.sin(t * np.pi / 2)) if jl[0] == "xcos" else (1 - t, t)
            seams.append((len(y) - n + hl) / sr)
            y = np.concatenate([y[:-n], y[-n:] * fo + seg[:n] * fi, seg[n:]])
        else:
            seams.append(len(y) / sr); y = np.concatenate([y, seg])
    return y, seams


def nr_audacity(y, sr, nr_db=12.0, sens=6.0):
    """Khử ồn kiểu Audacity Noise Reduction: hồ sơ ồn = 10 % khung yên nhất, cổng phổ (ngưỡng = TB + sens dB), giảm nr_db, làm mượt
    tần số (3 bin) và thời gian (≈ 0,1 s)."""
    n = 2048
    _, _, Z = stft(y, sr, nperseg=n, noverlap=3 * n // 4)
    db = 20 * np.log10(np.abs(Z) + 1e-9)
    e = db.mean(0); thr = db[:, e <= np.percentile(e, 10)].mean(1) + sens
    g = np.where(db < thr[:, None], 10 ** (-nr_db / 20), 1.0)
    g = uniform_filter1d(uniform_filter1d(g, 3, axis=0), max(1, int(0.1 * sr / (n // 4))), axis=1)
    _, z = istft(Z * g, sr, nperseg=n, noverlap=3 * n // 4)
    return np.asarray(z[:len(y)], np.float32)


def san_db(x, sr):
    """Sàn ồn TƯƠNG ĐỐI: p10 − p95 mức khung 20 ms (dB), không phụ thuộc chuẩn hoá mức cả tệp."""
    f = int(0.02 * sr); d = 20 * np.log10(np.array([rms(x[i:i + f]) for i in range(0, len(x) - f, f)]) + 1e-9)
    return float(np.percentile(d, 10) - np.percentile(d, 95))


def ff(args):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-threads", "1"] + args, check=True)


def xuat(y, sr, kieu, nr_ff, out):
    """Xuất như phần mềm (codec / tần số dự án), rồi đổi về wav 16 kHz mono 16 bit như mọi bộ của kho."""
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "a.wav"); sf.write(a, np.clip(y, -1, 1), sr, subtype="PCM_24" if kieu == "wav24" else "PCM_16")
        if nr_ff:
            b = os.path.join(d, "n.wav"); ff(["-i", a, "-af", f"afftdn=nr={nr_ff}:nf=-50:tn=1", "-c:a", "pcm_s24le", b]); a = b
        if kieu.startswith("wav"):
            src = a
        else:
            c, br = kieu.split("_"); src = os.path.join(d, "c." + {"mp3": "mp3", "aac": "m4a", "opus": "ogg"}[c])
            ff(["-i", a, "-c:a", {"mp3": "libmp3lame", "aac": "aac", "opus": "libopus"}[c], "-b:a", br] + (["-ar", "48000"] if c == "opus" else []) + [src])
        ff(["-i", src, "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", out])


def tre(a, b, w=4000):
    """Độ trễ (mẫu) của b so với a theo tương quan chéo trên 30 s đầu."""
    n = min(len(a), len(b), 30 * SR); a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    F = np.fft.irfft(np.fft.rfft(b, 2 * n) * np.conj(np.fft.rfft(a, 2 * n)))
    c = np.concatenate([F[-w:], F[:w + 1]]); return int(np.argmax(c)) - w


# ---------------- chọn chỗ sửa theo nghĩa ----------------
def cum(words, gap=0.25):
    """Cụm câu = dãy từ giữa hai khoảng lặng ≥ gap (chỉ số [i, j])."""
    out, i = [], 0
    for k in range(1, len(words) + 1):
        if k == len(words) or words[k][1] - words[k - 1][2] >= gap:
            out.append((i, k - 1)); i = k
    return out


def loai(w, L):
    return next((c for c in ("phu", "muc", "so") if w in L[c]), None)


def chon_dich(words, op, don_vi, lo, hi, L, rng):
    """Vùng từ [i, j] (op xoa/thay) hoặc chỗ chèn trước từ i (j = i - 1) trong cửa sổ [lo, hi] giây. -> (i, j, y_do) | None."""
    ok = [k for k in range(1, len(words) - 1) if lo <= words[k][1] and words[k][2] <= hi]
    if not ok:
        return None
    if don_vi == "tu":
        if op == "chen":
            k = int(rng.choice(ok)); return k, k - 1, "chen_tu_doi_nghia"
        c = [k for k in ok if loai(words[k][0], L)]
        if c:
            k = int(rng.choice(c)); return k, k, {"phu": "phu_dinh", "muc": "muc_do_thi", "so": "con_so"}[loai(words[k][0], L)]
        c = [k for k in ok if words[k][2] - words[k][1] >= 0.12]
        if not c:
            return None
        k = int(rng.choice(c)); return k, k, "tu_noi_dung"
    cs = [(i, j) for i, j in cum(words) if i >= 1 and j <= len(words) - 2 and i in ok and j in ok]
    if don_vi == "cau":
        cs = [(i, j) for i, j in cs if 0.5 <= words[j][2] - words[i][1] <= 4.5]
        if not cs:
            return None
        i, j = cs[int(rng.integers(len(cs)))]
        return (j + 1, j, "chen_cau") if op == "chen" else (i, j, "ca_cau")
    n = int(rng.integers(2, 5))                                       # vài từ: 2–4 từ liền trong một cụm
    c = [(k, k + n - 1) for i, j in cs for k in range(i, j - n + 2) if words[k + n - 1][2] - words[k][1] <= 3.0]
    if not c:
        return None
    i, j = c[int(rng.integers(len(c)))]
    return (i, i - 1, "chen_cum") if op == "chen" else (i, j, "cum_tu")


def chon_cho(words, don_vi, L, rng, xa, dmin=0.1, dmax=4.5):
    """Đoạn dán [k, l] từ nguồn cho: 1 từ cùng loại nghĩa (phủ định / mức độ / số) nếu có, cụm 2–4 từ, hoặc một câu. xa(s, e) -> True
    nếu đoạn hợp lệ về vị trí (≥ 2 s cách chỗ sửa / ngoài khúc)."""
    ok = [k for k in range(1, len(words) - 1) if xa(words[k][1], words[k][2])]
    if don_vi == "tu":
        c = [k for k in ok if loai(words[k][0], L) in ("phu", "muc", "so")] or [k for k in ok if words[k][2] - words[k][1] >= 0.15]
        c = [k for k in c if dmin <= words[k][2] - words[k][1] + 0.06 <= dmax]
        return (int(rng.choice(c)),) * 2 if c else None
    cs = [(i, j) for i, j in cum(words) if i in ok and j in ok and i >= 1 and j <= len(words) - 2]
    if don_vi == "cau":
        cs = [(i, j) for i, j in cs if 0.5 <= words[j][2] - words[i][1] <= dmax]
        return cs[int(rng.integers(len(cs)))] if cs else None
    n = int(rng.integers(2, 5))
    c = [(k, k + n - 1) for i, j in cs for k in range(i, j - n + 2) if 0.3 <= words[k + n - 1][2] - words[k][1] <= min(dmax, 3.0)]
    return c[int(rng.integers(len(c)))] if c else None


# ---------------- dựng một ca ----------------
def nap_host(lang):
    s, h = NGUON[lang]
    H = {json.loads(l)["file"]: json.loads(l) for l in open(os.path.join(BASE, "data", "scrape", h, "hosts.jsonl"), encoding="utf-8")}
    out = []
    for r in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
        m = r["meta"]
        if r["kind"] == "nguyen_ban" and not (m.get("tam_loai") or m.get("lockbox") or m.get("chinh_sach") or m.get("ngoai_pham_vi")) \
                and m.get("host_file") in H and len(H[m["host_file"]].get("words") or []) > 20:
            out.append(dict(rec=r, host=H[m["host_file"]], wav=os.path.normpath(os.path.join(R4, r["wav"]))))
    return out


def vi_tri_dai(dur, rng):
    w = [("dau", 0.04, 0.20), ("giua", 0.40, 0.60)]
    w.append(("cuoi", max(305.0, 0.7 * dur) / dur, 0.97) if dur >= 320 else ("cuoi", 0.75, 0.97))
    return [(t, a * dur, b * dur) for t, a, b in w]


def mot_ca(h, op, nhom, k, rng, ho_cung):
    """Một tệp sửa. -> (y16 cuối, meta-edits, info) | None."""
    p = P[k]; L = VI if h["rec"]["meta"]["lang"] == "vi" else EN
    X, _ = sf.read(h["wav"], dtype="float32")
    W = [[str(w).lower(), float(a), float(b)] for w, a, b in h["host"]["words"]]
    dur = len(X) / SR
    if nhom == "dai":                                                  # cả bản ghi
        c0, c1 = 0.0, dur
        if not NHOM["dai"][0] <= dur <= NHOM["dai"][1]:
            return None
    else:                                                              # khúc liền, cắt ở khoảng lặng như người trích đoạn
        lo, hi = NHOM[nhom]; gaps = [W[i][2] + 0.05 for i in range(len(W) - 1) if W[i + 1][1] - W[i][2] >= 0.2]
        for _ in range(40):
            c0 = float(rng.choice(gaps)); cand = [g for g in gaps if lo + 1.0 <= g - c0 <= hi - 1.5]
            if cand:
                c1 = float(rng.choice(cand)); break
        else:
            return None
    words = [[w, a - c0, b - c0] for w, a, b in W if a >= c0 + 0.05 and b <= c1 - 0.05]
    x = X[int(c0 * SR):int(c1 * SR)]
    if len(words) < 8:
        return None
    D = c1 - c0
    vt = vi_tri_dai(D, rng) if nhom == "dai" else [("giua", max(0.6, 0.15 * D), min(D - 0.6, 0.85 * D))]
    don_vi = rng.choice(["tu", "cum", "cau"], p=[0.35, 0.4, 0.25])
    if op == "xoa" and nhom == "ngan" and don_vi == "cau":
        don_vi = "cum"
    up = p["sr"] // np.gcd(p["sr"], SR), SR // np.gcd(p["sr"], SR)
    xs = resample_poly(x, *up).astype(np.float32) if p["sr"] != SR else x
    eds, plan = [], []
    for tag, lo, hi in vt:
        d = chon_dich(words, op, don_vi, lo, hi, L, rng)
        if d is None:
            continue
        i, j, ydo = d
        a = moc(x, SR, words, i, p["snap"], rng)
        b = a if op == "chen" else moc(x, SR, words, j + 1, p["snap"], rng)
        if op != "chen" and b - a < max(0.1, 0.5 * (words[j][2] - words[i][1])):   # không xoá / thay dưới 1 âm tiết
            continue
        plan.append(dict(tag=tag, i=i, j=j, a=a, b=b, ydo=ydo))
    if not plan:
        return None
    parts, joins, info = [], [], []
    nj = lambda: int(round(rng.uniform(*p["n_ms"]) / 1000 * p["sr"])) // 2 * 2  # noqa: E731
    cur = 0
    for e in plan:
        a, b = int(round(e["a"] * p["sr"])), int(round(e["b"] * p["sr"]))
        parts.append((xs, cur, a, 1.0)); cur = b
        if op == "xoa":
            if p.get("tone"):                                           # lấp room tone: đoạn yên nhất của chính tệp
                f = int(0.3 * SR); en = [rms(X[q:q + f]) for q in range(0, len(X) - f, f // 2)]; q = int(np.argmin(en)) * (f // 2)
                tl = float(rng.uniform(0.10, 0.25)); src = resample_poly(X[q:q + f], *up).astype(np.float32) if p["sr"] != SR else X[q:q + f]
                parts.append((src, len(src) // 2 - int(tl * p["sr"] / 2), len(src) // 2 + int(tl * p["sr"] / 2), 1.0))
                joins += [(p["join"], nj()), (p["join"], nj())]; e.update(tone_s=round(tl, 3), tone_tu_s=round(q / SR, 2))
            else:
                joins.append((p["join"], nj()))
            e.update(cu=" ".join(w[0] for w in words[e["i"]:e["j"] + 1]), moi="")
            continue
        # nguồn cho: cùng bản ghi (ngoài khúc / cách ≥ 2 s) hoặc bản ghi khác của cùng người
        if ho_cung and rng.random() < 0.3:
            oh = ho_cung[int(rng.integers(len(ho_cung)))]; Dx, _ = sf.read(oh["wav"], dtype="float32")
            DW = [[str(w).lower(), float(s), float(t)] for w, s, t in oh["host"]["words"]]; dn, dwhere = oh["rec"]["meta"]["host_file"], "khac_ban_ghi_cung_nguoi"
            xa = lambda s, t: True  # noqa: E731
        else:
            Dx, DW, dn = X, W, h["rec"]["meta"]["host_file"]; dwhere = "cung_ban_ghi_ngoai_khuc" if nhom != "dai" else "cung_ban_ghi"
            ga, gb = c0 + e["a"], c0 + e["b"]
            xa = (lambda s, t: (t < c0 - 0.5 or s > c1 + 0.5)) if nhom != "dai" else (lambda s, t: t < ga - 2 or s > gb + 2)  # noqa: E731
        dd = chon_cho(DW, "tu" if e["ydo"] in ("chen_tu_doi_nghia", "phu_dinh", "muc_do_thi", "con_so", "tu_noi_dung") else don_vi, L, rng, xa)
        if dd is None:
            return None
        kk, ll = dd
        na, nb = moc(Dx, SR, DW, kk, p["snap"], rng), moc(Dx, SR, DW, ll + 1, p["snap"], rng) if ll + 1 < len(DW) else DW[ll][2] + 0.03
        if not 0.1 <= nb - na <= 5.0:
            return None
        g = 1.0
        if p["level"] != "khong":
            ref = X[max(0, int((c0 + e["a"] - 1) * SR)):int((c0 + e["a"] + 1) * SR)]; seg = Dx[int(na * SR):int(nb * SR)]
            g = rms(ref) / rms(seg)
            g *= 10 ** ({"rms": 0.0, "tai": rng.normal(0, 1.5), "tai_lech": rng.uniform(-3, 3)}[p["level"]] / 20)
            g = float(np.clip(g, 0.25, 4.0))
        Ds = resample_poly(Dx, *up).astype(np.float32) if p["sr"] != SR else Dx
        parts.append((Ds, int(round(na * p["sr"])), int(round(nb * p["sr"])), g)); joins += [(p["join"], nj()), (p["join"], nj())]
        e.update(cu=" ".join(w[0] for w in words[e["i"]:e["j"] + 1]) if op == "thay" else "", moi=" ".join(w[0] for w in DW[kk:ll + 1]),
                 donor_file=dn, donor_where=dwhere, _Dx=Dx, donor_s=[round(na, 5), round(nb, 5)], gain_db=round(20 * np.log10(g), 2))
    parts.append((xs, cur, len(xs), 1.0))
    y, seams = ghep(parts, joins, p["sr"])
    if not NHOM[nhom][0] - (1.0 if nhom == "ngan" else 0) <= len(y) / p["sr"] <= NHOM[nhom][1]:
        return None
    # mốc trên tệp ra (giây)
    si = 0
    for e in plan:
        if op == "xoa":
            if p.get("tone"):
                s1, s2 = seams[si], seams[si + 1]; si += 2; jt = (s1 + s2) / 2
                e.update(start=min(s1, jt - 0.25), end=max(s2, jt + 0.25), joint=jt, moi_noi=[s1, s2])
            else:
                jt = seams[si]; si += 1; e.update(start=jt - 0.25, end=jt + 0.25, joint=jt, moi_noi=[jt])
        else:
            e.update(start=seams[si], end=seams[si + 1], moi_noi=[seams[si], seams[si + 1]]); si += 2
    # xử lý cả tệp
    nr, ghi = None, []
    for s in p["post"]:
        if s == "nr_audacity":
            f0 = san_db(y, p["sr"]); y = nr_audacity(y, p["sr"]); nr = dict(tool="mo_phong_audacity_noise_reduction", nr_db=12, sens_db=6, san_truoc=f0)
        elif s == "nr_afftdn?" and rng.random() < 0.5:
            nr = dict(tool="ffmpeg afftdn (mo_phong Audition Adaptive Noise Reduction)", nr_db=int(rng.integers(12, 19)), san_truoc=san_db(y, p["sr"]))
        elif s.startswith("dinh"):
            y = y * (10 ** (float(s[4:]) / 20) / (np.abs(y).max() + 1e-9)); ghi.append(f"normalize_dinh_{s[4:]}dBFS")
        elif s.startswith("rms"):
            f = int(0.02 * p["sr"]); fr = np.array([rms(y[q:q + f]) for q in range(0, len(y) - f, f)]); act = fr[fr > np.percentile(fr, 50)]
            gg = 10 ** (float(s[3:]) / 20) / float(np.sqrt(np.mean(act ** 2))); gg = min(gg, 0.98 / (np.abs(y).max() + 1e-9))
            y = y * gg; ghi.append(f"match_loudness_xap_xi_rms_{s[3:]}dBFS")
    return y.astype(np.float32), plan, dict(x=x, c0=c0, c1=c1, nr=nr, ghi=ghi, don_vi=str(don_vi), parts=parts, seams=seams)


def kiem(y16, x, plan, op, donors, psr):
    """Kiểm bằng mã: phần ngoài chỗ sửa của tệp ra khớp bản gốc (tương quan theo từng đoạn giữ nguyên, lề 60 ms), đoạn dán khớp nguồn."""
    edges = [0.0]
    for e in plan:
        edges += [e["moi_noi"][0], e["moi_noi"][-1]]
    edges.append(len(y16) / SR)
    src_a = [0.0] + [round(e["b"] * psr) / psr for e in plan]                             # vị trí trên bản gốc của đầu mỗi đoạn giữ nguyên
    cs, md = [], 0.0
    for q in range(len(plan) + 1):
        o0, o1 = edges[2 * q] + 0.06, edges[2 * q + 1] - 0.06
        if o1 - o0 < 0.2:
            continue
        i0 = int(round(o0 * SR)); j0 = i0 + int(round((src_a[q] - edges[2 * q]) * SR))
        A = y16[i0:int(round(o1 * SR))]; B = x[j0:j0 + len(A)]
        n = min(len(A), len(B)); A, B = A[:n], B[:n]
        cs.append(float(np.dot(A, B) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-9))); md = max(md, float(np.abs(A / (rms(A) / rms(B)) - B).max()))
    dc = []                                                             # đoạn dán: so với nguồn cho tại donor_s (lề 30 ms)
    for e in plan:
        if op != "xoa":
            o0, o1 = e["moi_noi"][0] + 0.03, e["moi_noi"][1] - 0.03; i0 = int(round(o0 * SR))
            j0 = i0 + int(round((round(e["donor_s"][0] * psr) / psr - e["moi_noi"][0]) * SR))
            A = y16[i0:int(round(o1 * SR))]; B = donors[e["donor_file"]][j0:j0 + len(A)]
            n = min(len(A), len(B)); dc.append(float(np.dot(A[:n], B[:n]) / (np.linalg.norm(A[:n]) * np.linalg.norm(B[:n]) + 1e-9)))
    ok = min(cs) >= 0.9 and (not dc or min(dc) >= 0.8)
    return dict(tuong_quan_ngoai_min=round(min(cs), 4), lech_max=round(md, 4), tuong_quan_doan_dan_min=round(min(dc), 4) if dc else None, dat=bool(ok))


def sinh(lim=0):
    os.makedirs(ROOT, exist_ok=True)
    rng = np.random.default_rng(1115)
    recs, log = [], []
    KIND = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}
    for lang in ("vi", "en"):
        hosts = nap_host(lang)
        by_p = collections.defaultdict(list)
        for h in hosts:
            by_p[h["rec"]["meta"]["person"]].append(h)
        for oi, op in enumerate(("thay", "chen", "xoa")):
            for gi, nhom in enumerate(("ngan", "vua", "dai")):
                need = SO_O[nhom]
                pool = [h for h in hosts if nhom != "dai" or NHOM["dai"][0] <= h["host"]["dur"] <= NHOM["dai"][1]]
                if nhom == "dai":                                       # nửa tệp dài ≥ 5 phút
                    big = [h for h in pool if h["host"]["dur"] >= 320]; sm = [h for h in pool if h["host"]["dur"] < 320]
                    rng.shuffle(big); rng.shuffle(sm); pool = [v for t in zip(big, sm) for v in t] + big[len(sm):] + sm[len(big):]
                else:
                    pool = list(pool); rng.shuffle(pool)
                dung, n_ok = set(), 0
                for idx, h in enumerate(pool):
                    if n_ok >= need or (lim and len(recs) >= lim):
                        break
                    pe = h["rec"]["meta"]["person"]
                    if pe in dung and len(dung) < len(by_p):
                        continue
                    k = (n_ok + 3 * gi + oi + (0 if lang == "vi" else 5)) % 8 + 1
                    ho_cung = [o for o in by_p[pe] if o is not h]
                    out = None
                    for _ in range(6):
                        out = mot_ca(h, op, nhom, k, rng, ho_cung)
                        if out:
                            break
                    if not out:
                        log.append(f"bo {lang} {op} {nhom} {h['rec']['meta']['host_file']}"); continue
                    y, plan, inf = out
                    rid = f"{TT}_{KIND[op]}_{lang}_{nhom}_{len(recs):04d}"
                    d = os.path.join(ROOT, KIND[op]); os.makedirs(d, exist_ok=True)
                    w = os.path.join(d, rid + ".wav")
                    nr = inf["nr"]
                    xuat(y, P[k]["sr"], P[k]["xuat"], nr["nr_db"] if nr and nr["tool"].startswith("ffmpeg") else None, w)
                    y16, _ = sf.read(w, dtype="float32")
                    pre16 = resample_poly(y, SR // np.gcd(P[k]["sr"], SR), P[k]["sr"] // np.gcd(P[k]["sr"], SR)) if P[k]["sr"] != SR else y
                    lag = tre(pre16, y16)
                    for e in plan:                                     # bù trễ codec (đo) vào mốc
                        for f in ("start", "end", "joint"):
                            if f in e:
                                e[f] = e[f] + lag / SR
                        e["moi_noi"] = [t + lag / SR for t in e["moi_noi"]]
                    ks = kiem(y16, inf["x"], plan, op, {e["donor_file"]: e.pop("_Dx") for e in plan if "_Dx" in e}, P[k]["sr"]); ks["tre_codec_mau"] = lag
                    if nr:
                        nr["san_truoc"] = san_db(inf["x"], SR); nr["san_sau"] = san_db(y16, SR); nr["giam_san_db"] = round(nr["san_truoc"] - nr["san_sau"], 1)
                    m0 = h["rec"]["meta"]; D16 = len(y16) / SR
                    eds = []
                    for e in plan:
                        ed = {"level2": "03_ghep_giong_that", "kind": "segment", "op": KIND[op], "sub": {"xoa": "cat_bo", "thay": "thay_that", "chen": "chen_that"}[op],
                              "start": round(e["start"], 4), "end": round(e["end"], 4), "tool": f"mo_phong_tay:{P[k]['app']}", "tool_ver": "sua_tay_mp_1115",
                              "nguoi_sua": f"claude_persona_{k}", "vi_tri": e["tag"], "cach_dau_s": round(e["start"], 2), "y_do": e["ydo"],
                              "loi_cu": e["cu"], "loi_moi": e["moi"], "moi_noi": [round(t, 4) for t in e["moi_noi"]],
                              "tham_so": {"snap": P[k]["snap"], "noi": P[k]["join"], "noi_ms": list(P[k]["n_ms"]), "khop_muc": P[k]["level"], "sr_du_an": P[k]["sr"]}}
                        if op == "xoa":
                            ed.update(joint=round(e["joint"], 4), deleted_s=round(e["b"] - e["a"], 3), donor_file=None)
                            if "tone_s" in e:
                                ed.update(room_tone_s=e["tone_s"])
                        else:
                            ed.update(donor_file=e["donor_file"], donor_where=e["donor_where"], donor_s=e["donor_s"], gain_db=e["gain_db"])
                        eds.append(ed)
                    l2 = ["03_ghep_giong_that"]
                    if nr:
                        eds.append({"level2": "02_nen_toan_cuc", "kind": "global", "op": "khu_on_ca_tep", "tool": nr["tool"], "nr_db": nr["nr_db"],
                                    "nguoi_sua": f"claude_persona_{k}", "giam_san_db": nr["giam_san_db"], "strength_ok": bool(nr["giam_san_db"] >= 3.0)})
                        l2.append("02_nen_toan_cuc")
                    keep = {f: m0.get(f) for f in ("lang", "source", "person", "speaker", "channel_id", "host_file", "recording", "url", "page", "license",
                                                    "license_url", "giay_phep_ngoai_le", "so_nguoi_noi", "event")}
                    tt = [P[k]["snap"], P[k]["join"]] + (["khop_muc"] if P[k]["level"] != "khong" else []) + (["room_tone"] if P[k].get("tone") and op == "xoa" else []) \
                        + inf["ghi"] + (["khu_on_ca_tep_sau_khi_sua"] if nr else []) + [f"xuat_{P[k]['xuat']}_{P[k]['sr']}Hz"]
                    meta = keep | {"level1": ["03_ghep_chen"] + (["02_ai_hau_ky"] if nr else []), "level2": l2, "edits": eds,
                                   "source_edit": "mo_phong_tay", "nguoi_sua": f"claude_persona_{k}", "persona": P[k]["ten"], "giu_kin": True,
                                   "chi_bao": True, "ghi_chu_nguon_sua": NHAN, "muc_che_giau": P[k]["muc"], "thu_thuat": tt,
                                   "ung_dung": P[k]["app"], "thiet_bi": None, "kenh": f"{m0.get('kenh')}+{P[k]['xuat']}", "hai_kenh": False, "cho_noi": [],
                                   "nhom_do_dai": nhom, "dur_s": round(D16, 2), "khuc_goc_s": [round(inf["c0"], 3), round(inf["c1"], 3)],
                                   "don_vi_sua": inf["don_vi"], "nguon_goc": "cao_ve_01_co_kha_nang", "kiem_sua": ks, "tier": "suatay_mophong"}
                    recs.append({"id": rid, "kind": KIND[op], "cfg": "goc", "src": rid, "wav": f"../v6/{SET}/{KIND[op]}/{rid}.wav", "meta": meta})
                    dung.add(pe); n_ok += 1
                    print(rid, k, f"{D16:.1f}s", [e["ydo"] for e in plan], ks, flush=True)
                    json.dump(recs, open(os.path.join(ROOT, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
                if n_ok < need:
                    log.append(f"THIEU {lang} {op} {nhom}: {n_ok}/{need}")
    json.dump(recs, open(os.path.join(ROOT, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(ROOT, "sinh.log"), "w", encoding="utf-8").write("\n".join(log) + "\n")
    print(len(recs), "ban ghi;", "\n".join(log))


def dem():
    R = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))
    c = collections.defaultdict(lambda: [0, set(), set()])
    for r in R:
        m = r["meta"]; op = r["kind"]
        for key in [(m["lang"], op, "tat_ca"), (m["lang"], op, m["nhom_do_dai"])] + ([(m["lang"], op, "ge5phut")] if m["dur_s"] >= 300 else []) \
                + ([(m["lang"], op, "sua_sau_5phut")] if any(e.get("start", 0) > 300 for e in m["edits"] if e["kind"] == "segment") else []) \
                + ([(m["lang"], op, "co_02_khu_on")] if "02_nen_toan_cuc" in m["level2"] else []):
            c[key][0] += 1; c[key][1].add(m["person"]); c[key][2].add(m["nguoi_sua"])
    L = ["| ngôn ngữ | thao tác | ô | tệp | người nói | persona | ĐẠT (≥10 tệp, ≥5 người) |", "|---|---|---|---|---|---|---|"]
    for (lang, op, o), (n, ps, ks) in sorted(c.items()):
        L.append(f"| {lang} | {op} | {o} | {n} | {len(ps)} | {len(ks)} | {'ĐẠT' if n >= 10 and len(ps) >= 5 else 'chưa'} |")
    pc = collections.Counter((r["meta"]["nguoi_sua"], r["meta"]["lang"], r["kind"]) for r in R)
    L += ["", "| persona | vi thay | vi chèn | vi xoá | en thay | en chèn | en xoá |", "|---|---|---|---|---|---|---|"]
    for k in P:
        L.append(f"| claude_persona_{k} | " + " | ".join(str(pc[(f'claude_persona_{k}', l, o)]) for l in ("vi", "en") for o in ("ghep_thay", "ghep_chen", "xoa_loi")) + " |")
    ks = [r["meta"]["kiem_sua"] for r in R]
    L += ["", f"kiểm sửa bằng mã: {sum(k['dat'] for k in ks)}/{len(ks)} đạt; trễ codec ≠ 0: {sum(k['tre_codec_mau'] != 0 for k in ks)}; "
          f"tương quan ngoài chỗ sửa min {min(k['tuong_quan_ngoai_min'] for k in ks):.4f}, trung vị {np.median([k['tuong_quan_ngoai_min'] for k in ks]):.4f}"]
    s = "\n".join(L); open(os.path.join(ROOT, "dem.md"), "w", encoding="utf-8").write(s + "\n"); print(s)


def selftest():
    rng = np.random.default_rng(0)
    x = np.arange(2000, dtype=np.float32) / 2000
    y, s = ghep([(x, 0, 1000, 1.0), (x, 1500, 2000, 1.0)], [("cung", 0)], 1000)
    assert len(y) == 1500 and s == [1.0] and y[1000] == x[1500]
    y, s = ghep([(x, 0, 1000, 1.0), (x, 1500, 2000, 1.0)], [("xlin", 100)], 1000)   # tay nắm 50 mẫu mỗi phía, mối nối đúng điểm cắt
    assert len(y) == 1500 and abs(s[0] - 1.0) < 1e-9 and np.allclose(y[:950], x[:950]) and np.allclose(y[1050:], x[1550:])
    y, s = ghep([(x, 0, 1000, 1.0), (x, 0, 300, 2.0), (x, 1000, 2000, 1.0)], [("fade", 10), ("fade", 10)], 1000)
    assert len(y) == 2300 and s == [1.0, 1.3] and y[999] == 0 and y[1000] == 0 and abs(y[1100] - 2 * x[100]) < 1e-6
    one = np.ones(1000, np.float32)
    y, _ = ghep([(one, 0, 500, 1.0), (one, 500, 1000, 1.0)], [("xcos", 200)], 1000)
    assert np.all(y >= 0.99) and np.all(y <= 1.42)                    # đẳng công suất: phồng tối đa √2 với tín hiệu tương quan
    z = np.ones(SR, np.float32); z[int(0.40 * SR):int(0.45 * SR)] = 0
    assert 0.40 <= moc(z, SR, [["a", 0.0, 0.38], ["b", 0.5, 0.9]], 1, "lang", rng) <= 0.45
    assert cum([["a", 0, .2], ["b", .25, .4], ["c", .8, 1.0]]) == [(0, 1), (2, 2)]
    w = [["tôi", 0, .2], ["không", .25, .5], ["đi", .55, .8], ["học", .85, 1.0], ["nữa", 1.05, 1.3]]
    assert chon_dich(w, "xoa", "tu", 0.1, 1.2, VI, rng)[2] == "phu_dinh"
    n = (np.random.default_rng(1).normal(0, 0.01, SR * 3)).astype(np.float32); n[SR:2 * SR] += 0.3 * np.sin(2 * np.pi * 200 * np.arange(SR) / SR)
    assert san_db(n, SR) - san_db(nr_audacity(n, SR), SR) >= 6                    # khử ồn hạ sàn ≥ 6 dB
    with tempfile.TemporaryDirectory() as d:
        s0 = (0.3 * np.sin(2 * np.pi * 300 * np.arange(SR * 3) / 44100) * (np.arange(SR * 3) % 7000 < 3000)).astype(np.float32)
        for kd in ("mp3_64k", "aac_64k", "opus_32k", "wav24"):
            o = os.path.join(d, kd + ".wav"); xuat(s0, 44100, kd, None, o); y16, _ = sf.read(o, dtype="float32")
            assert abs(tre(resample_poly(s0, 160, 441), y16)) <= 2, (kd, tre(resample_poly(s0, 160, 441), y16))
    print("sua_tay_mp selftest dat")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "sinh":
        sinh(int(sys.argv[sys.argv.index("--lim") + 1]) if "--lim" in sys.argv else 0)
    else:
        {"selftest": selftest, "dem": dem}[cmd]()
