# -*- coding: utf-8 -*-
"""Bộ chọn hàng 12 «Mất tín hiệu» theo âm học: `data_labels/v6/p1_chon_matTH_v1` (tiền tố id `p1cm1_`). NHAT_KY_P1 mục 2.69.

48 gốc (24 vi + 24 en, mỗi kênh một đoạn 8–30 s) từ `p1_tunhien_v2`; mỗi gốc chèn số 0 vào GIỮA LỜI (cùng một vị trí cho cả gốc),
rồi mã hoá theo codec của `v6/coverage/k1_axes.py`. Ca dương: wav 0,12 / 1,0 s; opus24k 0,12 / 0,3 / 1,0 s; opus24k voip 0,3 s; mp3 64k 0,3 s; aac 32k 0,3 s.
Ca âm: opus24k 0,05 / 0,09 s; aac 0,09 s; wav 0,09 s; bản gốc không chèn: wav, opus24k, mp3, aac.
Fold giữ nguyên của nguồn (crc32(base) % 5, base = yt:<kênh>). Fold 0–2 chọn, fold 3–4 test (chưa mở).

Vị trí chèn (tất định theo hash, KHÔNG nhìn kết quả K1): t0 trên lưới 10 ms + độ lệch cố định mỗi gốc (< 10 ms), t0 trong 30–70 % độ dài,
cách đầu / cuối ≥ 0,3 s; mặt nạ lời nói của K1 (`k1.speech_mask(k1.frame_db(y))`, VAD năng lượng): ≥ 80 % khung có lời trong 0,3 s trước t0,
trong 0,3 s sau t0 + L (mọi L), trong 0,3 s đầu đoạn bị xoá; ≥ 50 % khung có lời trong 1,0 s đoạn bị xoá. Hết ứng viên → bỏ gốc, lấy gốc kế (ghi lại).

Đo độc lập phía đầu ra (luật 6): năng lượng giải mã trong [t0, t1] của tệp chèn so với bản gốc CÙNG codec phải giảm ≥ 30 dB → `oracle`.

  D:/venv_k1gpu/Scripts/python.exe D:/VoiceAudit/experts/P1/coverage/dung_bo_chon_matth_3011.py selftest | build | kiem
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zlib

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
FFMPEG = "C:/Users/phand/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-9.0.2-full_build/bin"
os.environ["PATH"] = FFMPEG + os.pathsep + os.environ.get("PATH", "")
from vaudit import k1  # noqa: E402  (decode, frame_db, speech_mask: cùng giải mã và VAD năng lượng với K1)

BO, PRE, SEED, SR = "p1_chon_matTH_v1", "p1cm1", "301130", 16000
SRC = os.path.join(ROOT, "data_labels", "v6", "p1_tunhien_v2")
OUT = os.path.join(ROOT, "data_labels", "v6", BO)
N_PER_LANG, DUR_MIN, DUR_MAX, FRAC = 24, 8.0, 30.0, (0.3, 0.7)
GIAM_DB = 30.0
WIN = int(0.03 * SR)
NGOAI = "bộ chọn K1 hàng 12 (mất tín hiệu): số 0 chèn nhân tạo, không dùng học / chấm hệ thống khác"
MUST = "có đoạn mất tín hiệu"
# mã ca: (tên ca, độ dài chèn s hoặc None, đuôi, tham số ffmpeg, dương?)  — tham số chép từ v6/coverage/k1_axes(_edge).py
OPUS = ["-c:a", "libopus", "-b:a", "24k"]
CASES = [
    ("chonmatth.wav_0.12s", 0.12, ".wav", [], True, "w012"),
    ("chonmatth.wav_1.0s", 1.0, ".wav", [], True, "w100"),
    ("chonmatth.opus24k_0.12s", 0.12, ".opus", OPUS, True, "o012"),
    ("chonmatth.opus24k_0.3s", 0.3, ".opus", OPUS, True, "o030"),
    ("chonmatth.opus24k_1.0s", 1.0, ".opus", OPUS, True, "o100"),
    ("chonmatth.opus24k_voip_0.3s", 0.3, ".opus", OPUS + ["-application", "voip"], True, "v030"),
    ("chonmatth.mp3_0.3s", 0.3, ".mp3", ["-b:a", "64k"], True, "m030"),
    ("chonmatth.aac32k_0.3s", 0.3, ".m4a", ["-c:a", "aac", "-b:a", "32k"], True, "a030"),
    ("chonmatth.opus24k_0.05s", 0.05, ".opus", OPUS, False, "o005"),
    ("chonmatth.opus24k_0.09s", 0.09, ".opus", OPUS, False, "o009"),
    ("chonmatth.aac32k_0.09s", 0.09, ".m4a", ["-c:a", "aac", "-b:a", "32k"], False, "a009"),
    ("chonmatth.wav_0.09s", 0.09, ".wav", [], False, "w009"),
    ("chonmatth.goc_wav", None, ".wav", [], False, "gw"),
    ("chonmatth.goc_opus24k", None, ".opus", OPUS, False, "go"),
    ("chonmatth.goc_mp3", None, ".mp3", ["-b:a", "64k"], False, "gm"),
    ("chonmatth.goc_aac32k", None, ".m4a", ["-c:a", "aac", "-b:a", "32k"], False, "ga"),
]
LENS = sorted({c[1] for c in CASES if c[1]})
TOL = {".wav": 0.02}                                   # tol 0,02 s với wav, 0,04 s với tệp nén (2.67)


def h(*xs) -> int:
    return int(hashlib.sha256("|".join((SEED, *map(str, xs))).encode()).hexdigest(), 16)


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def rel(p: str) -> str:
    return os.path.relpath(p, ROOT).replace(os.sep, "/")


# ----------------------------------------------------------------------------- hàm thuần
def _share(sp: np.ndarray, a: int, b: int) -> float:
    """Tỉ lệ khung 30 ms có lời trong mẫu [a, b)."""
    i, j = max(0, a // WIN), min(len(sp), -(-b // WIN))
    return float(sp[i:j].mean()) if j > i else 0.0


def vi_tri_ok(sp: np.ndarray, n: int, a: int) -> bool:
    """a = mẫu bắt đầu đoạn xoá; sp = mặt nạ lời nói K1 (khung 30 ms); n = số mẫu của tệp."""
    s3, s1 = int(0.3 * SR), int(1.0 * SR)
    if not (FRAC[0] * n <= a <= FRAC[1] * n) or a < s3 or a + int(max(LENS) * SR) + s3 > n:
        return False
    if _share(sp, a - s3, a) < 0.8 or _share(sp, a, a + s3) < 0.8 or _share(sp, a, a + s1) < 0.5:
        return False
    return all(_share(sp, a + int(L * SR), a + int(L * SR) + s3) >= 0.8 for L in LENS)


def chon_vi_tri(sp: np.ndarray, n: int, khoa: str) -> int | None:
    """Mẫu bắt đầu đoạn xoá: lưới 10 ms + độ lệch cố định (< 10 ms) theo hash của gốc; chọn trong các ứng viên đạt theo hash."""
    off = h("off", khoa) % 160
    cand = [a for a in range(off, n, 160) if vi_tri_ok(sp, n, a)]
    return cand[h("pos", khoa) % len(cand)] if cand else None


def giam_db(orig: np.ndarray, pos: np.ndarray, a: int, b: int) -> float:
    """Năng lượng trung bình trong [a, b) của bản gốc cùng codec so với bản chèn, dB (dương = giảm)."""
    m = min(len(orig), len(pos))
    a, b = min(a, m), min(b, m)
    po, pp = float(np.mean(orig[a:b].astype(np.float64) ** 2)), float(np.mean(pos[a:b].astype(np.float64) ** 2))
    return 10 * np.log10((po + 1e-12) / (pp + 1e-12))


# ----------------------------------------------------------------------------- chọn gốc
def goc_ung_vien() -> dict:
    """{lang: [clip,...]} mỗi kênh một đoạn 8–30 s (đoạn có hash nhỏ nhất), kênh xếp theo hash."""
    cases = json.load(open(os.path.join(SRC, "cases.json"), encoding="utf-8"))
    man = {os.path.basename(m["wav"]): m for m in json.load(open(os.path.join(SRC, "manifest.json"), encoding="utf-8"))}
    by = collections.defaultdict(dict)
    for c in cases:
        path = os.path.join(SRC, c["file"])
        d = sf.info(path).duration
        if DUR_MIN <= d <= DUR_MAX:
            lang = c["file"][:2]
            cur = by[lang].get(c["base"])
            if cur is None or h("clip", c["file"]) < h("clip", cur["file"]):
                by[lang][c["base"]] = {"file": c["file"], "base": c["base"], "lang": lang, "path": path, "dur": d,
                                       "fold": zlib.crc32(c["base"].encode()) % 5, "meta": man[os.path.basename(c["file"])]["meta"],
                                       "src_id": man[os.path.basename(c["file"])]["id"]}
    return {lang: sorted(v.values(), key=lambda x: h("kenh", x["base"])) for lang, v in by.items()}


def chon_goc() -> tuple:
    chon, bo, ung = [], [], goc_ung_vien()
    for lang in ("vi", "en"):
        got = 0
        for c in ung[lang]:
            if got == N_PER_LANG:
                break
            y = sf.read(c["path"], dtype="float32")[0]
            sp = k1.speech_mask(k1.frame_db(y))[0]
            a = chon_vi_tri(sp, len(y), c["file"])
            if a is None:
                bo.append({"file": c["file"], "base": c["base"], "ly_do": "không có vị trí chèn đạt luật (giữa lời)"})
                continue
            chon.append({**c, "idx": got, "a": a, "y": y})
            got += 1
        assert got == N_PER_LANG, f"{lang}: chỉ chọn được {got} gốc"
    return chon, bo


# ----------------------------------------------------------------------------- dựng
def ff(src: str, dst: str, args: list) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-ar", "16000", "-ac", "1", *args, dst], check=True, timeout=600)


def tao(z: np.ndarray, dst: str, ext: str, args: list, tmp: str) -> None:
    if ext == ".wav":
        sf.write(dst, z, SR, subtype="PCM_16")
    else:
        t = os.path.join(tmp, "z.wav")
        sf.write(t, z, SR, subtype="PCM_16")
        ff(t, dst, args)


def build() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    chon, bo = chon_goc()
    os.makedirs(os.path.join(OUT, "tep"))
    man, cases, prov = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for c in chon:
            y, a = c["y"], c["a"]
            ref = {}                                   # (đuôi, tham số) -> bản gốc giải mã cùng codec (voip cũng có bản gốc riêng)
            for ca, L, ext, args, pos, code in CASES:
                z = y.copy()
                if L:
                    z[a:a + int(round(L * SR))] = 0.0
                rid = f"{PRE}_{c['lang']}_{c['idx']:02d}_{code}"
                dst = os.path.join(OUT, "tep", rid + ext)
                tao(z, dst, ext, args, tmp)
                dec = k1.decode(dst, 1)[:, 0]
                key = (ext, tuple(args))
                if key not in ref:
                    if L is None:
                        ref[key] = dec
                    else:
                        tao(y, os.path.join(tmp, "g" + ext), ext, args, tmp)
                        ref[key] = k1.decode(os.path.join(tmp, "g" + ext), 1)[:, 0]
                row = {"file": f"tep/{rid}{ext}", "ca": ca, "mong_doi": "canh_bao" if pos else "accept", "ly_do": None, "ca_bien": False,
                       "base": c["base"], "lang": c["lang"], "fold": c["fold"], "src": c["src_id"], "idx": c["idx"]}
                if L:
                    t0, t1 = a / SR, (a + int(round(L * SR))) / SR
                    row.update(drop=[round(t0, 5), round(t1, 5)], tol=TOL.get(ext, 0.04), dai_chen_s=L)
                    if pos:
                        row["must"] = [MUST]
                    g = giam_db(ref[key], dec, a, a + int(round(L * SR)))
                    row["oracle"] = {"giam_db": round(float(g), 1), "dat": bool(g >= GIAM_DB), "nguong_db": GIAM_DB}
                cases.append(row)
                m = c["meta"]
                man.append({"id": rid, "kind": "p1_chon_matth", "cfg": ca, "src": c["src_id"], "wav": f"../v6/{BO}/tep/{rid}{ext}",
                            "meta": {"lang": c["lang"], "source": m["source"], "person": m["person"], "speaker": m["speaker"],
                                     "channel_id": m["channel_id"], "recording": m["recording"], "url": m["url"], "license": m["license"],
                                     "level1": ["01_nguyen_ban"], "level2": [], "edits": [], "nhan_chac": "01_co_kha_nang",
                                     "ngoai_pham_vi": NGOAI, "k1_ca": {"ca": ca, "mong_doi": row["mong_doi"], "ly_do": None, "ca_bien": False}}})
                prov.append({"id": rid, "file": rel(dst), "sha256": sha(dst), "ca": ca, "mong_doi": row["mong_doi"],
                             "nguon": {"path": rel(c["path"]), "sha256": sha(c["path"]), "giay_phep": m["license"], "person": m["person"]},
                             "tham_so": {"t0_s": row.get("drop", [None])[0], "dai_chen_s": L, "codec": ext, "ffmpeg": args},
                             "oracle": row.get("oracle")})
    for ten, obj in (("manifest.json", man), ("cases.json", cases), ("goc.json", [{k: v for k, v in c.items() if k not in ("y", "meta")} for c in chon]),
                     ("goc_bo_qua.json", bo)):
        json.dump(obj, open(os.path.join(OUT, ten), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(OUT, "provenance.jsonl"), "w", encoding="utf-8").writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in prov)
    print(f"Đã dựng {len(man)} tệp → {rel(OUT)}; gốc bỏ qua {len(bo)}")
    kiem()


# ----------------------------------------------------------------------------- kiểm
def kiem() -> None:
    cases = json.load(open(os.path.join(OUT, "cases.json"), encoding="utf-8"))
    prov = {p["file"]: p for p in map(json.loads, open(os.path.join(OUT, "provenance.jsonl"), encoding="utf-8"))}
    errs, bad = [], []
    for c in cases:
        p = os.path.join(OUT, c["file"])
        if not os.path.exists(p):
            errs.append((c["file"], "thiếu tệp"))
        elif sha(p) != prov[rel(p)]["sha256"]:
            errs.append((c["file"], "sai sha256"))
        o = c.get("oracle")
        if o and not o["dat"]:
            bad.append((c["file"], c["ca"], o["giam_db"]))
        if c["fold"] != zlib.crc32(c["base"].encode()) % 5:
            errs.append((c["file"], "sai fold"))
    n = collections.Counter(c["ca"] for c in cases)
    nb = len({c["base"] for c in cases})
    print(f"Kiểm {BO}: {len(cases)} tệp, {nb} kênh, lỗi {len(errs)}, oracle < {GIAM_DB:.0f} dB: {len(bad)} / {sum(1 for c in cases if c.get('oracle'))}")
    for k, v in sorted(n.items()):
        print(f"  {k}: {v}")
    for b in bad:
        print("  OR-FAIL", b)
    if errs:
        print(errs[:10])
        raise SystemExit(1)


def selftest() -> None:
    n = 20 * SR
    sp = np.ones(n // WIN, bool)
    assert vi_tri_ok(sp, n, int(8 * SR)) and not vi_tri_ok(sp, n, int(2 * SR)) and not vi_tri_ok(sp, n, int(19.5 * SR))
    sp2 = sp.copy()
    sp2[int(8 * SR) // WIN - 3:int(8 * SR) // WIN + 1] = False       # khoảng lặng ngay trước t0 → loại
    assert not vi_tri_ok(sp2, n, int(8 * SR))
    a = chon_vi_tri(sp, n, "x")
    assert a is not None and a == chon_vi_tri(sp, n, "x") and vi_tri_ok(sp, n, a) and a != chon_vi_tri(sp, n, "y")
    assert chon_vi_tri(np.zeros_like(sp), n, "x") is None
    y = np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1
    z = y.copy()
    z[1000:5000] = 0
    assert giam_db(y, z, 1000, 5000) > 90 and abs(giam_db(y, y, 1000, 5000)) < 1e-6
    ids = [c[5] for c in CASES]
    assert len(set(ids)) == 16 and sum(c[4] for c in CASES) == 8 and sum(1 for c in CASES if c[1] is None) == 4
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"selftest": selftest, "build": build, "kiem": kiem}[sys.argv[1]]()
