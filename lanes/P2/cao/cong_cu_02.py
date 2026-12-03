# -*- coding: utf-8 -*-
"""P2 — DUNG LAI cac ho cong cu 02 (khu on / doi cao do) bang CHINH thu vien ma nhom dung, vi goi P2 khong co v6/tools/backends.py.

Ten ho, thu vien va khoang tham so doc tu meta.edits cua scrapevi / scrapeen (do backends cua nhom ghi lai):
  doi giong  V1 librosa pitch_shift · V2 ffmpeg rubberband · V3 WORLD (pyworld) · V4 PSOLA (parselmouth) · V5 pedalboard PitchShift
             · V6 python-stretch (Signalsmith); so ban cung thuoc {-4, -3, -2, 2, 3, 4}
  khu on     N1 noisereduce khong dung · N2 noisereduce dung · N3 ffmpeg afftdn · N5 pyrnnoise
             KHONG co: N4 (ffmpeg arnndn — thieu tep mo hinh) va N7 (WebRTC NS — khong co thu vien tren may nay)
KHAC ban cua nhom: cong QC / do manh la cua P2 (khong biet cong goc), cach bu do tre la cua P2. Vi vay moi thao tac ghi `p2_dung_lai: True`,
va do tuong duong phai KIEM bang bo doi chung (dung_ban_sua.py doi_chung), khong duoc mac dinh.

  python lanes/P2/cao/cong_cu_02.py selftest          (ham thuan)
  python lanes/P2/cao/cong_cu_02.py thu <tep wav>     (chay thu moi ho tren mot tep, in so do)"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from typing import Any, Mapping

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

SR = 16000
HO_GIONG = ("V1", "V2", "V3", "V4", "V5", "V6")
HO_NEN = ("N1", "N2", "N3", "N5")
BUOC = (-4, -3, -2, 2, 3, 4)
TEN = {"V1": "librosa pitch_shift", "V2": "ffmpeg rubberband", "V3": "WORLD (pyworld)", "V4": "PSOLA (parselmouth)", "V5": "pedalboard PitchShift",
       "V6": "python-stretch (Signalsmith)", "N1": "noisereduce khong dung", "N2": "noisereduce dung", "N3": "ffmpeg afftdn",
       "N5": "pyrnnoise (xiph rnnoise)"}
DINH_TOI_DA = 0.99
LECH_F0_TOI_DA = 0.75          # ban cung: do duoc lech qua muc nay so voi yeu cau -> coi nhu cong cu khong lam dung viec
GIAM_SAN_TOI_THIEU = 3.0       # dB: khu on phai ha san nhieu it nhat chung nay (gia tri nho nhat nhom ghi lai la 3,1 dB)
KHUNG = int(0.02 * SR)
SO_LAN_THU = 3
HAN_FFMPEG_S = 120


class LoiCongCu(RuntimeError):
    """Cong cu ngoai (ffmpeg, thu vien) chay loi."""


# ------------------------------------------------------------------ so do (ham thuan)
def nang_luong_khung(x: np.ndarray) -> np.ndarray:
    """dB RMS tung khung 20 ms."""
    n = len(x) // KHUNG
    if n == 0:
        return np.zeros(0)
    f = np.asarray(x[:n * KHUNG], float).reshape(n, KHUNG)
    return 10 * np.log10(np.mean(f * f, axis=1) + 1e-12)


def muc_san_va_loi(x: np.ndarray) -> tuple[float, float]:
    """(san nhieu, muc loi noi) = trung binh 10 % khung yeu nhat / manh nhat, dB."""
    e = np.sort(nang_luong_khung(x))
    if len(e) < 10:
        return float("nan"), float("nan")
    k = max(1, len(e) // 10)
    return float(e[:k].mean()), float(e[-k:].mean())


def do_tre(goc: np.ndarray, ra: np.ndarray, toi_da_ms: float = 60.0) -> tuple[int, float]:
    """(so mau `ra` cham hon `goc`, tuong quan o do tre do) bang tuong quan cheo trong ± toi_da_ms."""
    n = min(len(goc), len(ra))
    a, b = np.asarray(goc[:n], float), np.asarray(ra[:n], float)
    m = int(toi_da_ms / 1000 * SR)
    best, best_r = 0, -2.0
    for lag in range(-m, m + 1):
        x, y = (a[:n - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[:n + lag])
        den = float(np.sqrt(np.dot(x, x) * np.dot(y, y))) + 1e-12
        r = float(np.dot(x, y)) / den
        if r > best_r:
            best, best_r = lag, r
    return best, best_r


def bu_tre(ra: np.ndarray, lag: int, n: int) -> np.ndarray:
    """Dich `ra` som len `lag` mau roi cat / dem cho du n mau."""
    z = ra[lag:] if lag >= 0 else np.concatenate([np.zeros(-lag), ra])
    return z[:n] if len(z) >= n else np.pad(z, (0, n - len(z)))


def khop_do_dai(z: np.ndarray, n: int) -> np.ndarray:
    z = np.asarray(z, float).reshape(-1)
    return z[:n] if len(z) >= n else np.pad(z, (0, n - len(z)))


def ha_dinh(z: np.ndarray) -> tuple[np.ndarray, float]:
    """Ha am luong neu dinh vuot DINH_TOI_DA; tra (tin hieu, dB da ha)."""
    peak = float(np.abs(z).max()) if len(z) else 0.0
    if peak <= DINH_TOI_DA:
        return z, 0.0
    return z * (DINH_TOI_DA / peak), round(float(20 * np.log10(DINH_TOI_DA / peak)), 2)


def lech_f0(goc: np.ndarray, ra: np.ndarray) -> float | None:
    """Do lech cao do (ban cung) giua hai tin hieu CUNG do dai: trung vi cua ti so f0 TUNG KHUNG ma ca hai deu huu thanh (pyworld dio).
    So tung khung (khong so trung vi cua hai tep) de khong bi lech khi tap khung huu thanh cua hai tep khac nhau (nhieu nguoi noi, loi quang tam).
    None neu khong du khung chung."""
    import pyworld as pw
    f = []
    for x in (goc, ra):
        x = np.ascontiguousarray(x, dtype=np.float64)
        f0, t = pw.dio(x, SR, f0_floor=60.0, f0_ceil=600.0)
        f.append(pw.stonemask(x, f0, t, SR))
    n = min(len(f[0]), len(f[1]))
    a, b = f[0][:n], f[1][:n]
    chung = (a > 0) & (b > 0)
    if int(chung.sum()) < 10:
        return None
    return round(float(np.median(12 * np.log2(b[chung] / a[chung]))), 3)


# ------------------------------------------------------------------ cong cu
def chay_ffmpeg(y: np.ndarray, bo_loc: str) -> np.ndarray:
    import soundfile as sf
    from v6.scrape import util as U
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "a.wav"), os.path.join(d, "b.wav")
        sf.write(src, np.asarray(y, np.float32), SR, subtype="FLOAT")
        r = subprocess.run([U.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-af", bo_loc, "-ar", str(SR), "-ac", "1",
                            "-c:a", "pcm_f32le", dst], capture_output=True, text=True, timeout=HAN_FFMPEG_S)
        if r.returncode != 0 or not os.path.exists(dst):
            raise LoiCongCu(f"ffmpeg {bo_loc}: {r.stderr[-300:]}")
        return sf.read(dst, dtype="float32")[0].astype(float)


def chon(ts: Mapping[str, Any] | None, khoa: str, mac_dinh: Any) -> Any:
    return mac_dinh if ts is None or ts.get(khoa) is None else ts[khoa]


def _giong(y: np.ndarray, fam: str, n: int, rng: np.random.Generator, ts: Mapping[str, Any] | None) -> tuple[np.ndarray, dict]:
    ti_le = 2.0 ** (n / 12)
    if fam == "V1":
        import librosa
        return librosa.effects.pitch_shift(np.asarray(y, np.float32), sr=SR, n_steps=float(n)), {}
    if fam == "V2":
        p = {"pitchq": chon(ts, "pitchq", str(rng.choice(["quality", "speed", "consistency"]))),
             "transients": chon(ts, "transients", str(rng.choice(["crisp", "mixed", "smooth"]))),
             "formant": chon(ts, "formant", str(rng.choice(["shifted", "preserved"])))}
        return chay_ffmpeg(y, f"rubberband=pitch={ti_le:.6f}:pitchq={p['pitchq']}:transients={p['transients']}:formant={p['formant']}"), p
    if fam == "V3":
        import pyworld as pw
        est = chon(ts, "f0_est", str(rng.choice(["dio", "harvest"])))
        x = np.ascontiguousarray(y, dtype=np.float64)
        if est == "dio":
            f0, t = pw.dio(x, SR)
            f0 = pw.stonemask(x, f0, t, SR)
        else:
            f0, t = pw.harvest(x, SR)
        return pw.synthesize(f0 * ti_le, pw.cheaptrick(x, f0, t, SR), pw.d4c(x, f0, t, SR), SR), {"f0_est": est}
    if fam == "V4":
        import parselmouth
        from parselmouth.praat import call
        san, tran = (60, 600) if rng.random() < 0.6 else (75, 500)
        san, tran = int(chon(ts, "pitch_floor", san)), int(chon(ts, "pitch_ceiling", tran))
        snd = parselmouth.Sound(np.ascontiguousarray(y, dtype=np.float64), sampling_frequency=SR)
        man = call(snd, "To Manipulation", 0.01, san, tran)
        pt = call(man, "Extract pitch tier")
        call(pt, "Multiply frequencies", snd.xmin, snd.xmax, ti_le)
        call([pt, man], "Replace pitch tier")
        return call(man, "Get resynthesis (overlap-add)").values[0], {"pitch_floor": san, "pitch_ceiling": tran}
    if fam == "V5":
        import pedalboard
        return pedalboard.PitchShift(semitones=float(n))(np.asarray(y, np.float32), SR), {}
    if fam == "V6":
        import python_stretch as ps
        re = bool(chon(ts, "cheaper", bool(rng.random() < 0.5)))
        st = ps.Signalsmith.Stretch()
        if re:
            st.configure(1, int(SR * 0.1), int(SR * 0.04))
        else:
            st.preset(1, SR)
        st.setTransposeSemitones(float(n))
        return np.asarray(st.process(np.asarray(y, np.float32)[None, :]))[0], {"cheaper": re}
    raise ValueError(fam)


def _nen(y: np.ndarray, fam: str, rng: np.random.Generator, ts: Mapping[str, Any] | None) -> tuple[np.ndarray, dict]:
    if fam in ("N1", "N2"):
        import noisereduce as nr
        p = {"prop_decrease": round(float(chon(ts, "prop_decrease", rng.uniform(0.75, 1.0))), 2)}
        if fam == "N2":
            p["n_std_thresh_stationary"] = round(float(chon(ts, "n_std_thresh_stationary", rng.uniform(1.0, 2.0))), 2)
            return nr.reduce_noise(y=np.asarray(y, np.float32), sr=SR, stationary=True, **p), p
        return nr.reduce_noise(y=np.asarray(y, np.float32), sr=SR, stationary=False, **p), p
    if fam == "N3":
        p = {"nr": round(float(chon(ts, "nr", rng.uniform(18.0, 40.0))), 1), "nf": round(float(chon(ts, "nf", rng.uniform(-32.0, -20.0))), 1),
             "tn": int(chon(ts, "tn", int(rng.random() < 0.45)))}
        return chay_ffmpeg(y, f"afftdn=nr={p['nr']}:nf={p['nf']}:tn={p['tn']}"), p
    if fam == "N5":
        from pyrnnoise import RNNoise
        p = {"mix": round(float(chon(ts, "mix", rng.uniform(0.85, 1.0))), 2), "model": "xiph_default"}
        x = np.clip(np.asarray(y, float) * 32768.0, -32768, 32767).astype(np.int16)[None, :]
        ra = [np.asarray(f) for _, f in RNNoise(sample_rate=SR).denoise_chunk(x, partial=True)]   # partial: lay ca khung cuoi chua du
        if not ra:
            raise LoiCongCu("pyrnnoise khong tra khung nao")
        if any(f.dtype != np.int16 for f in ra):
            raise LoiCongCu(f"pyrnnoise tra kieu {ra[0].dtype}, cho int16")
        z = np.concatenate([f.reshape(-1) for f in ra]).astype(float) / 32768.0
        z = khop_do_dai(z, len(y))
        lag, _ = do_tre(y, z)
        z = bu_tre(z, lag, len(y))
        return p["mix"] * z + (1 - p["mix"]) * np.asarray(y, float), p
    raise ValueError(fam)


def doi_giong(y: np.ndarray, fam: str, n: int, rng: np.random.Generator, ts: Mapping[str, Any] | None = None) -> tuple[np.ndarray | None, dict | None]:
    """Doi cao do n ban cung bang ho `fam`. Tra (None, None) neu khong dat cong QC cua P2."""
    y = np.asarray(y, float)
    try:
        z, p = _giong(y, fam, n, rng, ts)
        z = khop_do_dai(z, len(y))
        z, ha = ha_dinh(z)
        lech = lech_f0(y, z)
    except Exception as ex:  # noqa: BLE001  (thu vien ngoai: bao ro roi de vong thu lai / bo host)
        raise LoiCongCu(f"{fam}: {type(ex).__name__} {str(ex)[:120]}") from ex
    # khong do duoc do lech (doan qua ngan / it khung huu thanh) = KHONG dat: khong cho qua mot thao tac chua kiem duoc
    ok = bool(np.isfinite(z).all()) and lech is not None and abs(lech - n) <= LECH_F0_TOI_DA
    if not ok:
        return None, None
    return z, {**p, "tool": TEN[fam], "tool_family": fam, "family": fam, "n_steps": int(n), "gain_fix_db": ha, "f0_shift_st": lech,
               "qc_ok": True, "strength_ok": True, "p2_dung_lai": True}


def khu_on(y: np.ndarray, fam: str, rng: np.random.Generator, ts: Mapping[str, Any] | None = None) -> tuple[np.ndarray | None, dict | None]:
    """Khu on bang ho `fam`. Tra (None, None) neu san nhieu khong ha du (cong cu gan nhu khong tac dong) hoac ra so hong."""
    y = np.asarray(y, float)
    try:
        z, p = _nen(y, fam, rng, ts)
        z = khop_do_dai(z, len(y))
        lag, r = do_tre(y, z)
        z = bu_tre(z, lag, len(y))
        z, ha = ha_dinh(z)
        (s0, l0), (s1, l1) = muc_san_va_loi(y), muc_san_va_loi(z)
    except LoiCongCu:
        raise
    except Exception as ex:  # noqa: BLE001
        raise LoiCongCu(f"{fam}: {type(ex).__name__} {str(ex)[:120]}") from ex
    giam = s0 - s1
    # doan qua ngan (duoi 10 khung) khong do duoc san nhieu = KHONG dat
    if not (bool(np.isfinite(z).all()) and np.isfinite(giam) and giam >= GIAM_SAN_TOI_THIEU):
        return None, None
    return z, {**p, "tool": TEN[fam], "tool_family": fam, "family": fam, "latency_ms": round(lag * 1000 / SR, 1), "align_r": round(r, 3), "gain_fix_db": ha,
               "nf_drop_db": round(giam, 2), "speech_drop_db": round(l0 - l1, 2), "qc_ok": True, "strength_ok": True, "p2_dung_lai": True}


def xu_ly(op: str, y: np.ndarray, fam: str, rng: np.random.Generator) -> tuple[np.ndarray | None, dict | None]:
    """Cung chu ky voi build_natural._process (de va luc chay): thu toi SO_LAN_THU lan, tra (None, None) neu khong lan nao dat."""
    for _ in range(SO_LAN_THU):
        try:
            z, p = doi_giong(y, fam, int(rng.choice(BUOC)), rng) if op == "giong" else khu_on(y, fam, rng)
        except LoiCongCu:
            continue
        if z is not None:
            return z, p
    return None, None


# ------------------------------------------------------------------ kiem
def selftest() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(SR) / SR
    x = 0.3 * np.sin(2 * np.pi * 200 * t)
    nhieu = rng.standard_normal(SR)                                  # tin hieu khong tuan hoan: do tre xac dinh duy nhat
    lag, r = do_tre(nhieu, np.concatenate([np.zeros(40), nhieu])[:SR])
    assert lag == 40 and r > 0.99, (lag, r)
    assert do_tre(np.concatenate([np.zeros(25), nhieu])[:SR], nhieu)[0] == -25
    assert np.allclose(bu_tre(np.concatenate([np.zeros(40), x]), 40, SR), x) and len(bu_tre(x, -5, SR)) == SR
    assert len(khop_do_dai(x, SR + 7)) == SR + 7 and len(khop_do_dai(x, 100)) == 100
    z, ha = ha_dinh(x * 5)
    assert abs(np.abs(z).max() - DINH_TOI_DA) < 1e-9 and ha < 0 and ha_dinh(x)[1] == 0.0
    on = x + 0.01 * rng.standard_normal(SR)
    im = np.concatenate([0.001 * rng.standard_normal(SR // 2), on[:SR // 2]])
    s, l_ = muc_san_va_loi(im)
    assert s < -55 and l_ > -15 and np.isnan(muc_san_va_loi(x[:100])[0])
    assert chon(None, "a", 1) == 1 and chon({"a": None}, "a", 1) == 1 and chon({"a": 2}, "a", 1) == 2
    assert set(TEN) == set(HO_GIONG) | set(HO_NEN)
    print("selftest dat")


def thu(path: str) -> None:
    import soundfile as sf
    y = sf.read(path, dtype="float32")[0].astype(float)
    y = y if y.ndim == 1 else y[:, 0]
    print(f"{path}: {len(y) / SR:.1f} s · san / loi {muc_san_va_loi(y)}")
    rng = np.random.default_rng(0)
    for fam in HO_GIONG:
        for n in (-3, 3):
            try:
                z, p = doi_giong(y, fam, n, rng)
                print(f"  {fam} {n:+d}: {'dat' if z is not None else 'KHONG dat'} {p}")
            except LoiCongCu as ex:
                print(f"  {fam} {n:+d}: LOI {ex}")
    for fam in HO_NEN:
        try:
            z, p = khu_on(y, fam, rng)
            print(f"  {fam}: {'dat' if z is not None else 'KHONG dat (san khong ha du)'} {p}")
        except LoiCongCu as ex:
            print(f"  {fam}: LOI {ex}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif len(sys.argv) == 3 and sys.argv[1] == "thu":
        thu(sys.argv[2])
    else:
        raise SystemExit(__doc__)
