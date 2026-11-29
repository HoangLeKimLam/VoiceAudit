# -*- coding: utf-8 -*-
"""P4 - sinh bo DIEU KIEN SAU KHI SUA  data_labels/v6/p4_dieukien/ (manifest H1 + wav 16 kHz mono 16 bit + README.md).

Nguon: tep natvi / naten cfg=goc CO WAV: ghep_thay / ghep_chen / xoa_loi (thuong, _ky, _vung) + tep that nguyen_ban CUNG NGUON
(--n moi kieu moi ngon ngu, --n-that tep that moi ngon ngu). Moi tep nguon -> 9 dieu kien ap SAU khi sua:
  vang RT60 YEU CAU 0,3 / 0,6 / 1,0 s (pyroomacoustics ShoeBox 6x5x3 m; RT60 DO LAI tren RIR ghi meta.cond.rt60_do; khong co pyroomacoustics -> RIR exponential-decay)
  on MUSAN SNR 10 / 25 dB (data/musan_noise/noise/**/*.wav; chua co -> on hong 1/f)
  nen Opus 24k / AMR-WB 12.65k / MP3 32k qua ffmpeg roi giai ve wav 16k (CAN CHINH lech mau bang tuong quan cheo -> moc edits giu nguyen)
  chong: vang 0,6 + on 25 + Opus 24k
Manifest: copy meta nguon, edits GIU NGUYEN, meta.cond={"truc","gia_tri",...}, meta.host_file=id goc, id 'p4dk_<cond>_<id goc>', kind goc, cfg 'goc'.
Nguon chi lay tep co khung XLS-R (de hang 'goc' cham duoc) va qua lockbox Guard; tep ffmpeg loi -> bo qua cond do, ghi README.
  python -m experts.P4.sinh_dieu_kien --n 2 --smoke          -> data_labels/v6/p4_dieukien_smoke/ (<= 5 tep nguon, id p4dks_)
  python -m experts.P4.sinh_dieu_kien --n 40 --jobs 16       -> data_labels/v6/p4_dieukien/   (chay qua run_serial.sh)
  python -m experts.P4.sinh_dieu_kien selftest"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np
import soundfile as sf
from scipy.signal import correlate, fftconvolve

from experts.P4 import common as C

SR = 16000
KINDS = ("ghep_thay", "ghep_thay_ky", "ghep_thay_vung", "ghep_chen", "ghep_chen_ky", "ghep_chen_vung", "xoa_loi", "xoa_loi_ky", "xoa_loi_vung")
COND = {"vang03": ("vang", 0.3), "vang06": ("vang", 0.6), "vang10": ("vang", 1.0), "on10": ("on", 10), "on25": ("on", 25),
        "opus24": ("nen", "opus_24k"), "amrwb": ("nen", "amrwb_12.65k"), "mp3_32": ("nen", "mp3_32k"), "chong": ("chong", "vang0.6+on25+opus24")}
FF = {"opus_24k": ("libopus", ["-b:a", "24k", "-application", "voip"], ".opus"),
      "amrwb_12.65k": ("libvo_amrwbenc", ["-b:a", "12.65k"], ".amr"),
      "mp3_32k": ("libmp3lame", ["-b:a", "32k"], ".mp3")}
MUSAN = os.path.join(C.BASE, "data", "musan_noise", "noise")
ROOM, SRC, MIC = [6.0, 5.0, 3.0], [2.0, 3.0, 1.5], [4.5, 2.0, 1.2]


# ---------------- ham thuan ----------------
def rir(rt60: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """RIR 16 kHz, duong truc tiep (tap dau tien >= 0,2 max — KHONG phai argmax, vi phan xa som co the lon hon) tai mau 0, nang luong 1.
    pyroomacoustics ShoeBox; ImportError -> on exponential-decay."""
    try:
        import pyroomacoustics as pra
        e, order = pra.inverse_sabine(rt60, ROOM)
        room = pra.ShoeBox(ROOM, fs=SR, materials=pra.Material(e), max_order=order)
        room.add_source(SRC).add_microphone(MIC)
        room.compute_rir()
        h = np.asarray(room.rir[0][0], np.float32)
    except ImportError:
        rng = rng or np.random.default_rng(0)
        t = np.arange(int(SR * rt60 * 1.5)) / SR
        h = rng.normal(size=len(t)).astype(np.float32) * np.exp(-6.908 * t / rt60) * 0.3
        h[0] = 1.0
    h = h[int(np.argmax(np.abs(h) >= 0.2 * np.abs(h).max())):]
    return h / np.sqrt((h ** 2).sum())


def rt60_do(h: np.ndarray) -> float | None:
    """RT60 do lai tren RIR (pyroomacoustics measure_rt60, T20 x3); khong co pra -> None."""
    try:
        import pyroomacoustics as pra
        return round(float(pra.experimental.measure_rt60(h, fs=SR)), 3)
    except ImportError:
        return None


def vang(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Nhan chap, cat ve do dai x, giu RMS goc."""
    y = fftconvolve(x, h)[:len(x)]
    return y * np.sqrt((x ** 2).mean() / ((y ** 2).mean() + 1e-12))


def on_hong(n: int, rng: np.random.Generator) -> np.ndarray:
    X = np.fft.rfft(rng.normal(size=n))
    f = np.arange(len(X), dtype=np.float64); f[0] = 1.0
    return np.fft.irfft(X / np.sqrt(f), n).astype(np.float32)


def them_on(x: np.ndarray, nz: np.ndarray, snr_db: float) -> np.ndarray:
    """Tron on vao x o SNR (RMS ca tep)."""
    g = np.sqrt((x ** 2).mean() / ((nz ** 2).mean() + 1e-12) / 10 ** (snr_db / 10))
    return x + g * nz[:len(x)]


def can_chinh(y: np.ndarray, x: np.ndarray, max_lag: int = SR // 4) -> tuple[np.ndarray, int]:
    """Dong hang y (sau codec) theo x bang tuong quan cheo (5 s dau, |lech| <= max_lag) -> (y cung do dai x, lech mau; >0 = y tre)."""
    n = min(len(x), len(y), 5 * SR)
    r = correlate(y[:n], x[:n], mode="full")
    lags = np.arange(-(n - 1), n)
    m = np.abs(lags) <= max_lag
    lag = int(lags[m][np.argmax(r[m])])
    y = y[lag:] if lag > 0 else np.concatenate([np.zeros(-lag, y.dtype), y])
    y = y[:len(x)]
    return np.pad(y, (0, len(x) - len(y))), lag


def ban_ghi(e: dict, cond: str, bo: str, prefix: str, extra: dict) -> dict:
    """Ban ghi manifest moi tu ban ghi nguon e (ham thuan)."""
    r = json.loads(json.dumps(e))
    truc, gt = COND[cond]
    r["id"] = f"{prefix}_{cond}_{e['id']}"
    r["src"], r["cfg"] = e["id"], "goc"
    r["wav"] = f"../v6/{bo}/{e['kind']}/{r['id']}.wav"
    r["meta"]["host_file"] = e["id"]
    r["meta"]["cond"] = {"truc": truc, "gia_tri": gt, "host_file_goc": e["meta"].get("host_file"), **extra}
    return r


# ---------------- ffmpeg ----------------
@functools.lru_cache(maxsize=None)
def encoders() -> set:
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return set()
    return {ln.split()[1] for ln in out.splitlines() if ln.startswith(" A")}


def nen(x: np.ndarray, codec: str, tmp: str) -> tuple[np.ndarray, int]:
    enc, args, ext = FF[codec]
    a, b, c = (os.path.join(tmp, f"n{ext2}") for ext2 in (".wav", ext, "_out.wav"))
    sf.write(a, x, SR, subtype="PCM_16")
    q = ["ffmpeg", "-y", "-loglevel", "error"]
    subprocess.run(q + ["-i", a, "-c:a", enc, *args, b], check=True)
    subprocess.run(q + ["-i", b, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", c], check=True)
    y, _ = sf.read(c, dtype="float32")
    return can_chinh(y, x)


# ---------------- mot tep nguon ----------------
def doc_on(bank: list, n: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    if not bank:
        return on_hong(n, rng), "hong"
    p = bank[rng.integers(len(bank))]
    nz, sr = sf.read(p, dtype="float32")
    if nz.ndim > 1:
        nz = nz.mean(1)
    if sr != SR:
        import librosa
        nz = librosa.resample(nz, orig_sr=sr, target_sr=SR)
    if len(nz) < n:
        nz = np.tile(nz, n // len(nz) + 1)
    o = rng.integers(len(nz) - n + 1)
    return nz[o:o + n], os.path.basename(p)


def xu_ly(e: dict, outdir: str, bo: str, prefix: str, conds: list, rirs: dict, bank: list) -> tuple[list, list]:
    """Ap moi dieu kien len mot tep nguon, ghi wav -> (ban ghi manifest, loi [(id, cond, loi)]); rirs = {rt60: (h, rt60_do)}.
    Mot cond loi (ffmpeg...) chi bo cond do, khong dung ca run."""
    x, sr = sf.read(e["_wav"], dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == SR, (e["id"], sr)
    rng = np.random.default_rng(zlib.crc32(e["id"].encode()))
    out, err = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for cond in conds:
            truc, gt = COND[cond]
            extra = {}
            try:
                if truc == "vang":
                    h, extra["rt60_do"] = rirs[gt]
                    y = vang(x, h)
                elif truc == "on":
                    nz, extra["on"] = doc_on(bank, len(x), rng)
                    y = them_on(x, nz, gt)
                elif truc == "nen":
                    y, extra["lech_mau"] = nen(x, gt, tmp)
                else:
                    nz, extra["on"] = doc_on(bank, len(x), rng)
                    extra["rt60_do"] = rirs[0.6][1]
                    y, extra["lech_mau"] = nen(them_on(vang(x, rirs[0.6][0]), nz, 25), "opus_24k", tmp)
                pk = float(np.abs(y).max())
                if pk > 0.99:
                    y, extra["ha_dB"] = y * 0.99 / pk, round(20 * np.log10(pk / 0.99), 2)
                r = ban_ghi(e, cond, bo, prefix, extra)
                p = os.path.join(outdir, e["kind"], r["id"] + ".wav")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                sf.write(p, y.astype(np.float32), SR, subtype="PCM_16")
                out.append(r)
            except Exception as ex:                                  # noqa: BLE001 - ghi loi, chay tiep
                err.append((e["id"], cond, f"{type(ex).__name__}: {ex}"[:200]))
    return out, err


# ---------------- chon nguon ----------------
def chon_nguon(n: int, n_that: int, seed: int = 0) -> list:
    """n tep moi kieu KINDS moi ngon ngu + n_that tep nguyen_ban cung nguon moi ngon ngu
    (cfg goc, co wav, co khung XLS-R trong C.D.FR de hang 'goc' cham duoc, dung_de_hoc, qua lockbox Guard)."""
    from v6.data.kiem_bo import dung_de_hoc
    from v6.data.lockbox import Guard
    rd, sel = random.Random(seed), []
    for s in ("natvi", "naten"):
        recs, g = [], Guard(set_name=s, allow_unknown_ids=True)
        for e in json.load(open(os.path.join(C.BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            w = os.path.normpath(os.path.join(C.D.V4, e["wav"]))
            if e["cfg"] == "goc" and dung_de_hoc(e) and g.why(e) is None and os.path.exists(w) \
                    and os.path.exists(os.path.join(C.D.FR, e["id"] + ".npy")):
                e["_wav"] = w
                recs.append(e)
        chosen = []
        for k in KINDS:
            c = sorted((e for e in recs if e["kind"] == k), key=lambda e: e["id"])
            chosen += rd.sample(c, min(n, len(c)))
        srcs = {e["meta"].get("source") for e in chosen}
        that = [e for e in sorted((e for e in recs if e["kind"] == "nguyen_ban"), key=lambda e: e["id"]) if e["meta"].get("source") in srcs]
        rd.shuffle(that)
        that.sort(key=lambda e: e["meta"].get("source"))      # xen ke nguon: lay vong tron
        by = {}
        for e in that:
            by.setdefault(e["meta"]["source"], []).append(e)
        rr = [e for grp in zip(*by.values()) for e in grp] if by else []
        rr += [e for g in by.values() for e in g if e not in rr]
        sel += chosen + rr[:n_that]
    return sel


def readme(bo: str, recs: list, conds: list, bank: list, skipped: list, kiem: str, t0: float, rirs: dict | None = None, errs: list = ()) -> str:
    import collections
    ck = collections.Counter((r["kind"], r["meta"]["cond"]["truc"]) for r in recs)
    kinds = sorted({k for k, _ in ck})
    L = [f"# Bo `{bo}` — dieu kien ap SAU KHI SUA (P4, longvnm, {time.strftime('%d/%m/%Y')})", "",
         "Nguon: natvi / naten cfg=goc (giay phep theo bo goc, chi dung noi bo). Moi tep nguon -> cac dieu kien duoi; edits GIU NGUYEN moc "
         "(vang / on khong doi thoi gian; codec duoc can chinh lech mau bang tuong quan cheo, `meta.cond.lech_mau`).", "",
         f"Sinh boi `python -m experts.P4.sinh_dieu_kien {' '.join(sys.argv[1:])}`; {len(recs)} ban ghi tu "
         f"{len({r['src'] for r in recs})} tep nguon, {len({r['meta']['person'] for r in recs})} nguoi noi, {time.time() - t0:.0f} s.", "",
         "| cond | truc | gia tri | cach lam |", "|---|---|---|---|"]
    rt = {k: v[1] for k, v in (rirs or {}).items()}
    how = {"vang": f"pyroomacoustics {_pra_ver()} ShoeBox {ROOM} m, nguon {SRC}, mic {MIC}, inverse_sabine; RIR cat tai duong truc tiep; "
                   f"RT60 DO LAI (meta.cond.rt60_do) {rt}; giu RMS goc",
           "on": "MUSAN noise (" + (f"{len(bank)} tep" if bank else "CHUA CO -> on hong 1/f") + "), SNR theo RMS ca tep",
           "nen": "ffmpeg " + _ff_ver() + " ma hoa roi giai ve pcm_s16le 16 kHz mono; can chinh lech mau",
           "chong": "vang 0,6 s -> on SNR 25 dB -> Opus 24k"}
    L += [f"| {c} | {COND[c][0]} | {COND[c][1]} | {how[COND[c][0]]} |" for c in conds]
    if skipped:
        L += ["", "BO QUA (ffmpeg khong co encoder): " + ", ".join(skipped)]
    if errs:
        L += ["", f"BO QUA ({len(errs)} tep x cond loi khi xu ly):"] + [f"- {i} {c}: {m}" for i, c, m in errs]
    L += ["", "| kind | " + " | ".join(t for t in ("vang", "on", "nen", "chong")) + " |", "|---|---|---|---|---|"]
    L += [f"| {k} | " + " | ".join(str(ck.get((k, t), 0)) for t in ("vang", "on", "nen", "chong")) + " |" for k in kinds]
    L += ["", "Kiem: `python -m v6.data.kiem_bo data_labels/v6/" + bo + "/manifest.json --moi`", "```", kiem, "```",
          "", "Dung: CHI CHAM (T4.5 dieu kien, `experts/P4/do_dieu_kien.py`), khong hoc; fold theo nguoi noi = fold tep nguon."]
    return "\n".join(L) + "\n"


def _pra_ver() -> str:
    try:
        import pyroomacoustics as pra
        return pra.__version__
    except ImportError:
        return "KHONG CO -> RIR exponential-decay"


def _ff_ver() -> str:
    try:
        return subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split()[2]
    except (FileNotFoundError, IndexError):
        return "?"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="tep moi kieu moi ngon ngu")
    ap.add_argument("--n-that", type=int, default=None, help="tep that moi ngon ngu (mac dinh 3 x n)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="<= 5 tep nguon vao p4_dieukien_smoke (id p4dks_)")
    a = ap.parse_args()
    t0 = time.time()
    bo, prefix = ("p4_dieukien_smoke", "p4dks") if a.smoke else ("p4_dieukien", "p4dk")
    outdir = os.path.join(C.BASE, "data_labels", "v6", bo)
    sel = chon_nguon(a.n, a.n_that if a.n_that is not None else 3 * a.n, a.seed)
    if a.smoke:
        sel = sel[::max(1, len(sel) // 5)][:5]
    enc = encoders()
    skipped = [c for c in COND if COND[c][0] == "nen" and FF[COND[c][1]][0] not in enc] + (["chong"] if "libopus" not in enc else [])
    conds = [c for c in COND if c not in skipped]
    bank = sorted(glob.glob(os.path.join(MUSAN, "**", "*.wav"), recursive=True))     # noise/{free-sound,sound-bible}/*.wav
    rirs = {rt: (h, rt60_do(h)) for rt in (0.3, 0.6, 1.0) for h in [rir(rt)]}
    print(f"{len(sel)} tep nguon, {len(conds)} dieu kien {conds}, bo qua {skipped}, MUSAN {len(bank)} tep, "
          f"RT60 do lai {dict((k, v[1]) for k, v in rirs.items())}, -> {outdir}", flush=True)
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(xu_ly)(e, outdir, bo, prefix, conds, rirs, bank) for e in sel)
    recs, errs = [r for rs, _ in res for r in rs], [x for _, es in res for x in es]
    os.makedirs(outdir, exist_ok=True)
    mp = os.path.join(outdir, "manifest.json")
    json.dump(recs, open(mp, "w", encoding="utf-8"), ensure_ascii=False)
    from v6.data.kiem_bo import kiem_bo, report
    kiem = report(mp, kiem_bo(mp, moi=True))
    open(os.path.join(outdir, "README.md"), "w", encoding="utf-8").write(readme(bo, recs, conds, bank, skipped, kiem, t0, rirs, errs))
    lech = [abs(r["meta"]["cond"].get("lech_mau", 0)) for r in recs if "lech_mau" in r["meta"]["cond"]]
    print(f"{len(recs)} ban ghi -> {mp}; lech mau codec truoc can chinh: max {max(lech) if lech else 0} mau; loi bo qua: {len(errs)}")
    print(kiem)


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=SR * 2).astype(np.float32)
    y, lag = can_chinh(np.concatenate([np.zeros(123, np.float32), x]), x)
    assert lag == 123 and len(y) == len(x) and np.allclose(y, x), lag
    y, lag = can_chinh(x[50:], x)
    assert lag == -50 and np.allclose(y[50:], x[50:]) and np.all(y[:50] == 0), lag
    nz = on_hong(len(x), rng)
    z = them_on(x, nz, 10.0)
    snr = 10 * np.log10((x ** 2).mean() / ((z - x) ** 2).mean())
    assert abs(snr - 10) < 0.01, snr
    h = rir(0.3, rng)
    assert abs(h[0]) >= 0.2 * np.abs(h).max() and abs((h ** 2).sum() - 1) < 1e-4
    hp = np.zeros(1000, np.float32); hp[[166, 301]] = 0.28, 0.40
    assert np.argmax(np.abs(hp) >= 0.2 * np.abs(hp).max()) == 166                    # cat tai duong truc tiep, khong phai phan xa
    rt = rt60_do(h)
    assert rt is None or 0.1 < rt < 1.0, rt
    v = vang(x, h)
    assert len(v) == len(x) and abs((v ** 2).mean() / (x ** 2).mean() - 1) < 1e-3
    e = {"id": "v6nat_xoa_loi_0000", "kind": "xoa_loi", "cfg": "goc", "src": "v6nat_xoa_loi_0000", "wav": "../v6/natvi/xoa_loi/v6nat_xoa_loi_0000.wav",
         "meta": {"host_file": "vox_x", "edits": [{"joint": 1.5}]}}
    r = ban_ghi(e, "opus24", "p4_dieukien", "p4dk", {"lech_mau": 0})
    assert r["id"] == "p4dk_opus24_v6nat_xoa_loi_0000" and r["wav"] == "../v6/p4_dieukien/xoa_loi/p4dk_opus24_v6nat_xoa_loi_0000.wav"
    assert r["meta"]["host_file"] == "v6nat_xoa_loi_0000" and r["meta"]["cond"] == {"truc": "nen", "gia_tri": "opus_24k", "host_file_goc": "vox_x", "lech_mau": 0}
    assert r["meta"]["edits"] == e["meta"]["edits"] and r["src"] == e["id"] and e["meta"].get("cond") is None
    rr = ban_ghi(e, "vang06", "p4_dieukien", "p4dk", {"rt60_do": 0.81})
    assert rr["meta"]["cond"]["gia_tri"] == 0.6 and rr["meta"]["cond"]["rt60_do"] == 0.81
    print("sinh_dieu_kien selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
