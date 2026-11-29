# -*- coding: utf-8 -*-
"""P2 — BO LANH TINH GHEP CAP theo co che (p2xlanhvi / p2xlanhen): moi tep that goc (ban cao nguyen_ban cua scrapevi / scrapeen)
duoc nhan ra TUNG co che lanh tinh rieng le -> so tung cap (co / khong co che) tren cung tep goc. Moi ban ghi la nhan 01.

  Hang 1 nen khi ghi (10 cau hinh) · hang 2 nen lai nhieu lan · hang 3 tinh chinh thiet bi · hang 4 doi tan so lay mau ·
  hang 5 cat dau-cuoi / am luong / toc do ± 5 % · khac: DTX, rot goi, tam dung ghi, cong on.
  CHUA CO hang 6 (khu on don so cua ung dung, WebRTC NS 0-2): chua co thu vien chay duoc tren may nay.

Chay (tu goc kho):  python lanes/P2/lanh_tinh/dung_bo.py [--n 30] [--seed 8] [--lang vi en]
                    python lanes/P2/lanh_tinh/dung_bo.py selftest
Ra: data_labels/v6/p2xlanh<lang>/manifest.json + nguyen_ban/*.wav + README.md (the bo). Kiem: python -m v6.data.kiem_bo <manifest> --moi"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from v6 import common as C  # noqa: E402
from v6.scrape import util as U  # noqa: E402

SR = 16000
FRAME = 320                      # 20 ms
MIN_DUR_S = 7.0                  # tep goc du dai de sau khi cat / tam dung van > 3 s
TRIM_S = 0.5                     # cat dau-cuoi
PAUSE_S = 1.5                    # do dai doan mat khi tam dung ghi
PCM = ["-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le"]
KEEP_META = ("host_file", "speaker", "person", "source", "lang", "recording", "group", "scrape", "fold", "orig_text", "expected_text")


def codec(enc: str, br: str, ext: str, sr: int = SR, extra: tuple = ()) -> dict:
    return {"loai": "codec", "enc": enc, "br": br, "ext": ext, "sr": sr, "extra": list(extra)}


def af(flt: str) -> dict:
    return {"loai": "af", "af": flt}


def npy(ten: str, **kw) -> dict:
    return {"loai": "np", "ham": ten, "kw": kw}


OPUS24 = codec("libopus", "24k", "ogg", extra=("-application", "voip"))
# ten -> (hang, mo ta, cac buoc, duoi 24 kbps)
CONDS: dict[str, tuple] = {
    "goc": ("goc", "ban goc, khong bien doi", [], False),
    "mp3_32": ("1_nen_khi_ghi", "MP3 32 kbps", [codec("libmp3lame", "32k", "mp3")], False),
    "mp3_64": ("1_nen_khi_ghi", "MP3 64 kbps", [codec("libmp3lame", "64k", "mp3")], False),
    "aac_32": ("1_nen_khi_ghi", "AAC-LC 32 kbps", [codec("aac", "32k", "m4a")], False),
    "aac_64": ("1_nen_khi_ghi", "AAC-LC 64 kbps", [codec("aac", "64k", "m4a")], False),
    "opus_12": ("1_nen_khi_ghi", "Opus 12 kbps (voip)", [codec("libopus", "12k", "ogg", extra=("-application", "voip"))], True),
    "opus_24": ("1_nen_khi_ghi", "Opus 24 kbps (voip)", [OPUS24], False),
    "opus_48": ("1_nen_khi_ghi", "Opus 48 kbps", [codec("libopus", "48k", "ogg")], False),
    "amrwb_23": ("1_nen_khi_ghi", "AMR-WB 23,85 kbps", [codec("libvo_amrwbenc", "23850", "3gp")], True),
    "amrnb_12": ("1_nen_khi_ghi", "AMR-NB 12,2 kbps, 8 kHz", [codec("libopencore_amrnb", "12200", "3gp", sr=8000)], True),
    "g711_8k": ("1_nen_khi_ghi", "G.711 mu-law 8 kHz (64 kbps)", [codec("pcm_mulaw", "64k", "wav", sr=8000)], False),
    "lap_aac64_opus24": ("2_nen_lai", "ghi AAC 64 kbps roi nen tang nen lai Opus 24 kbps", [codec("aac", "64k", "m4a"), OPUS24], False),
    "lap_mp3_64_x3": ("2_nen_lai", "MP3 64 kbps ba lan", [codec("libmp3lame", "64k", "mp3")] * 3, False),
    "lap_opus24_x2": ("2_nen_lai", "Opus 24 kbps hai lan", [OPUS24] * 2, False),
    "agc": ("3_thiet_bi", "tu chinh muc (dynaudnorm)", [af("dynaudnorm=f=150:g=11:m=10")], False),
    "hpf_100": ("3_thiet_bi", "loc thong cao 100 Hz", [af("highpass=f=100")], False),
    "hpf_300": ("3_thiet_bi", "loc thong cao 300 Hz", [af("highpass=f=300")], False),
    "loudnorm": ("3_thiet_bi", "chuan hoa do lon -16 LUFS", [af("loudnorm=I=-16:TP=-1.5:LRA=11")], False),
    "eq": ("3_thiet_bi", "EQ kieu dien thoai (+4 dB quanh 3 kHz)", [af("highpass=f=80,equalizer=f=3000:t=q:w=1:g=4")], False),
    "rs_8k": ("4_tan_so", "ha 8 kHz roi len lai 16 kHz", [af("aresample=8000,aresample=16000")], False),
    "rs_44k": ("4_tan_so", "len 44,1 kHz roi ve 16 kHz", [af("aresample=44100,aresample=16000")], False),
    "cat_dau_cuoi": ("5_cat_muc_toc_do", "cat 0,5 s dau va cuoi", [npy("cat_dau_cuoi")], False),
    "vol_m6": ("5_cat_muc_toc_do", "am luong tong -6 dB", [af("volume=-6dB")], False),
    "vol_p6": ("5_cat_muc_toc_do", "am luong tong +6 dB (co gioi han dinh)", [af("volume=6dB,alimiter=limit=0.97:level=disabled:latency=1")], False),
    "toc_p5": ("5_cat_muc_toc_do", "toc do +5 % (giu cao do)", [af("atempo=1.05")], False),
    "toc_m5": ("5_cat_muc_toc_do", "toc do -5 % (giu cao do)", [af("atempo=0.95")], False),
    "opus24_dtx": ("khac", "Opus 24 kbps bat DTX", [codec("libopus", "24k", "ogg", extra=("-application", "voip", "-dtx", "1"))], False),
    "rot_goi_2": ("khac", "rot goi 2 % (khung 20 ms, che bang lap khung truoc)", [npy("rot_goi", p=0.02)], False),
    "rot_goi_5": ("khac", "rot goi 5 %", [npy("rot_goi", p=0.05)], False),
    "tam_dung": ("khac", "tam dung ghi: mat 1,5 s tai diem lang nhat giua tep", [npy("tam_dung")], False),
    "cong_on": ("khac", "cong on (agate)", [af("agate=threshold=0.02:ratio=8:attack=5:release=100")], False),
}


# ------------------------------------------------------------------ bien doi bang numpy (ham thuan)
def cat_dau_cuoi(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = int(TRIM_S * SR)
    return x[k:len(x) - k].copy()


def rot_goi(x: np.ndarray, rng: np.random.Generator, p: float) -> np.ndarray:
    """Mat khung 20 ms doc lap voi xac suat p; che bang khung truoc giam 0,7 moi lan lien tiep, noi mem 2,5 ms hai dau."""
    y = x.copy()
    n = len(x) // FRAME
    lost = rng.random(n) < p
    lost[0] = False
    fade = np.linspace(0.0, 1.0, 40, dtype=np.float32)
    gain = 1.0
    for i in range(1, n):
        if not lost[i]:
            gain = 1.0
            continue
        gain *= 0.7
        a, b = i * FRAME, (i + 1) * FRAME
        y[a:b] = y[a - FRAME:a] * gain
        y[a:a + 40] = y[a - 40:a][::-1] * (1 - fade) * gain + y[a:a + 40] * fade
        if b + 40 <= len(y):
            y[b:b + 40] = y[b - 40:b][::-1] * (1 - fade) + x[b:b + 40] * fade
    return y


def tam_dung(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bo PAUSE_S giay bat dau tu cua so 200 ms lang nhat trong khoang 30-60 % tep; noi cung nhu ung dung ghi am."""
    n = len(x) // FRAME
    rms = np.sqrt((x[:n * FRAME].reshape(n, FRAME) ** 2).mean(1) + 1e-12)
    win = np.convolve(rms, np.ones(10) / 10, mode="valid")
    lo, hi = int(0.3 * len(win)), int(0.6 * len(win))
    a = (lo + int(np.argmin(win[lo:hi])) + 5) * FRAME
    return np.concatenate([x[:a], x[a + int(PAUSE_S * SR):]])


NP_FN = {"cat_dau_cuoi": cat_dau_cuoi, "rot_goi": rot_goi, "tam_dung": tam_dung}


# ------------------------------------------------------------------ chay mot buoc
def ffmpeg(args: list[str]) -> None:
    r = subprocess.run([U.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg loi: {' '.join(args)}\n{r.stderr[-500:]}")


def chay_buoc(step: dict, src: str, dst: str, tmp: str, seed: int) -> None:
    if step["loai"] == "af":
        ffmpeg(["-i", src, "-af", step["af"], *PCM, dst])
    elif step["loai"] == "codec":
        mid = os.path.join(tmp, f"mid_{os.path.basename(dst)}.{step['ext']}")
        ffmpeg(["-i", src, "-ar", str(step["sr"]), "-ac", "1", "-c:a", step["enc"], "-b:a", step["br"], *step["extra"], mid])
        ffmpeg(["-i", mid, *PCM, dst])
    else:
        x, sr = sf.read(src, dtype="float32")
        if sr != SR or x.ndim != 1:
            raise ValueError(f"{src}: can 16 kHz mono")
        y = NP_FN[step["ham"]](x, np.random.default_rng(seed), **step["kw"])
        sf.write(dst, np.clip(y, -1.0, 1.0), SR, subtype="PCM_16")


def tao_tep(src: str, dst: str, steps: list[dict], seed: int) -> None:
    if not steps:
        shutil.copyfile(src, dst)
        return
    with tempfile.TemporaryDirectory() as tmp:
        cur = src
        for k, st in enumerate(steps):
            nxt = dst if k == len(steps) - 1 else os.path.join(tmp, f"b{k}.wav")
            chay_buoc(st, cur, nxt, tmp, seed + k)
            cur = nxt


# ------------------------------------------------------------------ chon tep goc
def chon_goc(entries: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n tep, lay vong tron qua cac nhom (meta.person) da xao tron -> nhom it tep van co mat."""
    pools = defaultdict(list)
    for e in entries:
        pools[e["meta"]["person"]].append(e)
    pools = {k: rng.sample(v, len(v)) for k, v in sorted(pools.items())}
    out: list[dict] = []
    while len(out) < n and any(pools.values()):
        for k in list(pools):
            if pools[k] and len(out) < n:
                out.append(pools[k].pop())
    return out


def ung_vien(lang: str) -> list[dict]:
    """Tep that goc cua scrape<lang>: co wav, >= MIN_DUR_S, khong tap khoa, khong danh dau khu on ung dung / tam loai."""
    short = "scrape" + lang
    man = json.load(open(os.path.join(BASE, "data_labels", "v6", short, "manifest.json"), encoding="utf-8"))
    out = []
    for e in man:
        m = e["meta"]
        if e["kind"] != "nguyen_ban" or e["cfg"] != "goc" or m.get("level2") or m.get("app_ns") or m.get("tam_loai") or m.get("ngoai_pham_vi"):
            continue
        p = C.abs_wav(e["wav"])
        if not os.path.exists(p) or C.is_lockbox(e, "v6" + short) or sf.info(p).duration < MIN_DUR_S:
            continue
        out.append(e)
    return out


def ban_ghi(base: dict, cond: str, idx: int, lang: str, wav: str) -> dict:
    hang, mo_ta, steps, duoi24 = CONDS[cond]
    rid = f"p2x_lanh{lang}_{cond}_{idx:03d}"
    meta = {k: base["meta"][k] for k in KEEP_META if k in base["meta"]}
    meta.update({"level1": ["01_nguyen_ban"], "level2": [], "edits": [], "kenh": "goc", "base": base["id"], "cond": cond,
                 "axis": {"truc": "lanh_tinh", "gia_tri": cond},
                 "kenh_meta": {"hang": hang, "mo_ta": mo_ta, "buoc": steps, "duoi_24kbps": duoi24, "cong_cu": "ffmpeg / numpy (gia lap)"}})
    return {"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": base["id"], "wav": C.rel_v4(wav), "meta": meta}


THE_BO = """# {ten} — bo lanh tinh ghep cap theo co che (P2)

- Ngay dung: {ngay} · ma: `lanes/P2/lanh_tinh/dung_bo.py --n {n} --seed {seed}`
- Nguon: {n_goc} tep that goc (nguyen_ban) cua `scrape{lang}` — ban cao kenh khong chuyen, giay phep mo (xem `meta.scrape`); chi la «01 co kha nang».
- Moi tep goc x {n_cond} dieu kien = {n_rec} ban ghi, tat ca nhan 01 (bien doi lanh tinh khong ghi la thao tac; mo ta o `meta.kenh_meta`).
- Ghep cap: `meta.base` = id tep goc, `meta.cond` = dieu kien (`goc` = khong bien doi).
- Nhom (meta.person) giu nguyen cua tep goc -> fold va tap khoa tinh theo kenh nhu `scrape{lang}`. Bo nay la TAP KIEM THU, khong dung de hoc.
- Bien doi la GIA LAP bang ffmpeg / numpy, khong phai ung dung that. Chua co khu on don so cua ung dung (WebRTC NS 0-2).
- Dieu kien duoi 24 kbps (`kenh_meta.duoi_24kbps`): bao rieng, khong tinh chi tieu.
- So nhom: {n_nhom}. Dieu kien: {conds}
"""


def dung(lang: str, n: int, seed: int) -> str:
    ten = "p2xlanh" + lang
    out_dir = os.path.join(BASE, "data_labels", "v6", ten)
    os.makedirs(os.path.join(out_dir, "nguyen_ban"), exist_ok=True)
    goc = chon_goc(ung_vien(lang), n, random.Random(f"{seed}-{lang}"))
    jobs, recs = [], []
    for idx, b in enumerate(goc):
        for ci, cond in enumerate(CONDS):
            wav = os.path.join(out_dir, "nguyen_ban", f"p2x_lanh{lang}_{cond}_{idx:03d}.wav")
            recs.append(ban_ghi(b, cond, idx, lang, wav))
            jobs.append((C.abs_wav(b["wav"]), wav, CONDS[cond][2], seed * 100003 + idx * 101 + ci))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: tao_tep(*j), jobs))
    mf = os.path.join(out_dir, "manifest.json")
    json.dump(recs, open(mf, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    import datetime
    open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8").write(THE_BO.format(
        ten=ten, ngay=datetime.date.today().isoformat(), n=n, seed=seed, lang=lang, n_goc=len(goc), n_cond=len(CONDS), n_rec=len(recs),
        n_nhom=len({b["meta"]["person"] for b in goc}), conds=", ".join(CONDS)))
    print(f"{ten}: {len(goc)} tep goc x {len(CONDS)} dieu kien = {len(recs)} ban ghi · {len({b['meta']['person'] for b in goc})} nhom -> {mf}")
    return mf


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(SR * 10) * 0.1).astype(np.float32)
    x[SR * 4:SR * 5] *= 0.01                                   # doan lang o giay 4-5
    assert len(cat_dau_cuoi(x, rng)) == len(x) - SR
    y = rot_goi(x, np.random.default_rng(1), p=0.05)
    assert len(y) == len(x) and 0.01 < (np.abs(y - x).reshape(-1, FRAME).max(1) > 1e-6).mean() < 0.2
    assert np.array_equal(rot_goi(x, np.random.default_rng(1), p=0.0), x)
    z = tam_dung(x, rng)
    assert len(z) == len(x) - int(PAUSE_S * SR)
    cut = next(i for i in range(len(z)) if z[i] != x[i])
    assert SR * 3.9 < cut < SR * 5.1, cut                      # cat trong doan lang
    es = [{"id": f"{g}{i}", "meta": {"person": g}} for g, k in (("a", 10), ("b", 2), ("c", 1)) for i in range(k)]
    got = chon_goc(es, 6, random.Random(0))
    assert len(got) == 6 and {e["meta"]["person"] for e in got} == {"a", "b", "c"}
    assert chon_goc(es, 6, random.Random(0)) == got
    r = ban_ghi({"id": "g0", "wav": "x.wav", "meta": {"person": "yt:k", "speaker": "yt:k", "source": "yt", "lang": "vi", "fold": 1, "app_ns": 1}}, "mp3_32", 3, "vi",
                os.path.join(C.V4, "..", "v6", "p2xlanhvi", "nguyen_ban", "a.wav"))
    assert r["id"] == "p2x_lanhvi_mp3_32_003" and r["meta"]["level2"] == [] and "app_ns" not in r["meta"] and r["meta"]["base"] == "g0"
    assert sum(v[0] == "1_nen_khi_ghi" for v in CONDS.values()) >= 8
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="dung", choices=("dung", "selftest"))
    ap.add_argument("--n", type=int, default=30, help="so tep goc moi ngon ngu")
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--lang", nargs="+", default=["vi", "en"], choices=("vi", "en"))
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    for lg in a.lang:
        dung(lg, a.n, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
