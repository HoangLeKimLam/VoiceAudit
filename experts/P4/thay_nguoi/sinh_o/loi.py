# -*- coding: utf-8 -*-
"""sinh_o 15/11 — LOI dung chung (ban CHEP, khong import ma cu):
  ranh_gioi        chep tu experts/P4/mo_phong_tay.py (bien khoang lang webrtcvad 30 ms, bo 0,3 s dau / cuoi)
  rir / vang       chep tu experts/P4/sinh_dieu_kien.py (them: 2 micro trong CUNG phong -> rir2)
  dtx              chep tu experts/P4/e2_sua_thuoc.py sinh_c (AMR-WB 12,65k -dtx 1, ffmpeg tinh, bu tre)
  BAN DO MANH      moi tep sua = noi cac manh [k, c, a, n, g, fi, fo] (tep nguon, kenh, mau dau, so mau, he so, fade vao / ra ms).
                   Ban do ghi vao meta.ban_do -> kiem_o.py dung lai tep tu NGUON va so tung mau (nhan = cach tao tep, §2.2 loai 1).
Moc ghi theo mo_phong_tay: xoa -> start / end = joint -+ 0,25 s; ghep -> [dau, cuoi] cua manh donor trong tep ra."""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

SR = 16000
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
FFMPEG = os.path.join(os.path.dirname(BASE), "VoiceAudit_dl", "ffmpeg_static", "ffmpeg-7.0.2-amd64-static", "ffmpeg")
TOOL, VER = "sinh_o_noi_fade", "sinh_o_1115"        # thuat toan = mo_phong_audacity (cat o bien lang VAD, fade 10-50 ms, +-2 dB)


def ranh_gioi(x: np.ndarray, sr: int = SR) -> list[float]:
    import webrtcvad
    v = webrtcvad.Vad(2); n = int(sr * 0.03)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    sp = np.array([v.is_speech(pcm[k:k + n].tobytes(), sr) for k in range(0, len(pcm) - n + 1, n)])
    if len(sp) < 2:
        return []
    ch = np.flatnonzero(np.diff(sp.astype(int)) != 0) + 1
    return [k * 0.03 for k in ch if 0.3 < k * 0.03 < len(x) / sr - 0.3]


def fade_io(y: np.ndarray, fi: float, fo: float) -> np.ndarray:
    y = y.astype(np.float32).copy()
    for ms, dau in ((fi, True), (fo, False)):
        n = min(len(y) // 2, int(SR * ms / 1000))
        if n:
            r = np.linspace(0, 1, n, dtype=np.float32)
            if dau:
                y[:n] *= r
            else:
                y[-n:] *= r[::-1]
    return y


def doc(path: str, _c={}) -> np.ndarray:
    """(N, C) float32, cache 1 tep lon (AMI) + cac tep nho."""
    p = path if os.path.isabs(path) else os.path.join(BASE, path)
    if p not in _c:
        if len(_c) > 64:
            _c.clear()
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        assert sr == SR, (p, sr)
        _c[p] = x
    return _c[p]


def lam(pieces: list) -> np.ndarray:
    """Noi cac manh -> tin hieu 1 kenh."""
    out = [fade_io(doc(k)[a:a + n, c] * g, fi, fo) for k, c, a, n, g, fi, fo in pieces]
    return np.clip(np.concatenate(out), -1, 1).astype(np.float32)


def ke_hoach(k: str, c: int, s0: int, s1: int, ops: list, fm: float) -> tuple[list, list]:
    """ops (xep theo a, mau tuyet doi trong tep k): {op: xoa|thay|chen, a, b, [dk, dc, da, dn, g]} -> (manh, edits theo giay trong tep ra).
    Tep ra = k[s0:s1] da sua (moc tinh tu s0)."""
    P, E, pos, t, fi = [], [], s0, 0, 0.0
    for o in sorted(ops, key=lambda o: o["a"]):
        assert pos <= o["a"] <= o["b"] <= s1, (pos, o, s1)
        P.append([k, c, pos, o["a"] - pos, 1.0, fi, fm]); t += o["a"] - pos
        if o["op"] == "xoa":
            j = t / SR
            E.append({"op": "xoa_loi", "sub": "cat_bo", "start": round(j - 0.25, 4), "end": round(j + 0.25, 4), "joint": round(j, 4),
                      "deleted_s": round((o["b"] - o["a"]) / SR, 3)})
        else:
            P.append([o["dk"], o.get("dc", c), o["da"], o["dn"], o["g"], fm, fm])
            E.append({"op": "ghep_thay" if o["op"] == "thay" else "ghep_chen", "sub": "thay_that" if o["op"] == "thay" else "chen_that",
                      "start": round(t / SR, 4), "end": round((t + o["dn"]) / SR, 4), "removed_s": round((o["b"] - o["a"]) / SR, 3),
                      "donor_start": round(o["da"] / SR, 3), "donor_end": round((o["da"] + o["dn"]) / SR, 3), "gain_db": round(20 * np.log10(o["g"]), 2)})
            t += o["dn"]
        pos, fi = o["b"], fm
    P.append([k, c, pos, s1 - pos, 1.0, fi, 0.0])
    for e in E:
        e.update(level2="03_ghep_giong_that", kind="segment", fade_ms=round(fm, 1), tool=TOOL, tool_version=VER,
                 tool_goc="mo_phong_audacity (experts/P4/mo_phong_tay.py, chep)",
                 params={"cat": "bien_lang_webrtcvad2_30ms", "fade_ms": round(fm, 1), "gain_db_khoang": [-2, 2]})
    return P, E


def chon_doan(bds: list, lo: float, hi: float, rng, cam=(), le=0.3, n_thu=80):
    """(a, b) giay, hai bien khoang lang, lo <= b - a <= hi, cach moi doan trong `cam` >= le. None neu khong co."""
    if len(bds) < 2:
        return None
    for _ in range(n_thu):
        a, b = sorted(rng.choice(bds, 2, replace=False))
        if lo <= b - a <= hi and all(b + le <= u or a >= v + le for u, v in cam):
            return float(a), float(b)
    return None


def rir2(rt60: float, rng, d_b: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """2 RIR cung mot phong (pyroomacoustics), micro A cach nguoi noi ~0,5 m, micro B cach ~d_b m -> tre tu nhien theo hinh hoc."""
    import pyroomacoustics as pra
    room_dim = [float(rng.uniform(4, 7)), float(rng.uniform(3.5, 6)), 3.0]
    src = [room_dim[0] / 2, room_dim[1] / 2, 1.3]
    th = rng.uniform(0, 2 * np.pi)
    ma = [src[0] + 0.5 * np.cos(th), src[1] + 0.5 * np.sin(th), 0.9]
    mb = [src[0] + d_b * np.cos(th + 2.2), src[1] + d_b * np.sin(th + 2.2), 1.0]
    mb = [float(np.clip(mb[0], 0.3, room_dim[0] - 0.3)), float(np.clip(mb[1], 0.3, room_dim[1] - 0.3)), 1.0]
    e, order = pra.inverse_sabine(rt60, room_dim)
    room = pra.ShoeBox(room_dim, fs=SR, materials=pra.Material(e), max_order=min(order, 20))
    room.add_source(src)
    room.add_microphone_array(np.array([ma, mb]).T)
    room.compute_rir()
    h = [np.asarray(room.rir[i][0], np.float32) for i in (0, 1)]
    t0 = int(np.argmax(np.abs(h[0]) >= 0.2 * np.abs(h[0]).max()))          # bo tre chung, giu tre tuong doi A -> B
    h = [x[t0:] / np.sqrt((x[t0:] ** 2).sum()) for x in h]
    da = float(np.linalg.norm(np.subtract(mb, src)) - np.linalg.norm(np.subtract(ma, src)))
    return h[0], h[1], {"phong_m": [round(v, 2) for v in room_dim], "rt60": round(rt60, 2), "mic_a_cach_m": 0.5,
                        "mic_b_cach_m": round(float(np.linalg.norm(np.subtract(mb, src))), 2), "tre_b_ms": round(da / 343 * 1000, 2)}


def vang(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    from scipy.signal import fftconvolve
    return fftconvolve(x, h)[:len(x)].astype(np.float32)


def thiet_bi(x: np.ndarray, kieu: str) -> np.ndarray:
    """A: dien thoai dat ban (HPF 100 Hz). B: may thu xa, re tien (bang 200-5000 Hz, nghieng -2 dB/oct)."""
    from scipy.signal import butter, sosfilt
    if kieu == "A":
        return sosfilt(butter(2, 100, btype="high", fs=SR, output="sos"), x).astype(np.float32)
    y = sosfilt(butter(4, [200, 5000], btype="band", fs=SR, output="sos"), x)
    Y = np.fft.rfft(y); f = np.maximum(np.fft.rfftfreq(len(y), 1 / SR), 50)
    return np.fft.irfft(Y * (f / 1000) ** (-2 / 6.02), len(y)).astype(np.float32)


def dtx(z: np.ndarray) -> np.ndarray:
    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a.f32"), os.path.join(t, "b.amr")
        np.asarray(z, np.float32).tofile(a)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-threads", "1", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", a,
                        "-c:a", "libvo_amrwbenc", "-b:a", "12.65k", "-dtx", "1", b], check=True)
        o = subprocess.run([FFMPEG, "-v", "error", "-threads", "1", "-i", b, "-f", "f32le", "-ar", "16000", "-ac", "1", "-"],
                           capture_output=True, check=True).stdout
    y = np.frombuffer(o, np.float32).copy()
    from scipy.signal import fftconvolve                                        # bu tre (nhu v6.phone.channels.align, +-150 ms, 4 s dau)
    n = min(len(y), len(z), 4 * SR); L = int(0.15 * SR)
    cc = fftconvolve(y[:n] - y[:n].mean(), (z[:n] - z[:n].mean())[::-1], mode="full")[n - 1 - L:n + L]
    lag = int(np.argmax(cc)) - L
    y = y[lag:] if lag > 0 else np.pad(y, (-lag, 0))
    return np.pad(y, (0, max(0, len(z) - len(y))))[:len(z)].astype(np.float32)


def muc_noi_dbfs(x: np.ndarray) -> float:
    """Muc tieng noi = RMS cac khung 30 ms webrtcvad goi la tieng noi (dBFS)."""
    import webrtcvad
    v = webrtcvad.Vad(2); n = int(SR * 0.03)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    fr = [x[k:k + n] for k in range(0, len(x) - n + 1, n) if v.is_speech(pcm[k:k + n].tobytes(), SR)]
    z = np.concatenate(fr) if fr else x
    return float(10 * np.log10((z.astype(np.float64) ** 2).mean() + 1e-12))


def selftest() -> None:
    import tempfile as T
    d = T.mkdtemp()
    p = os.path.join(d, "x.wav")
    x = (np.random.default_rng(0).standard_normal(SR * 6) * 0.1).astype(np.float32)
    sf.write(p, x, SR, subtype="PCM_16")
    xq = doc(p)[:, 0]
    ops = [{"op": "xoa", "a": SR, "b": 2 * SR}, {"op": "thay", "a": 3 * SR, "b": int(3.5 * SR), "dk": p, "da": 0, "dn": SR // 2, "g": 1.0}]
    P, E = ke_hoach(p, 0, 0, len(xq), ops, 20.0)
    y = lam(P)
    assert len(y) == len(xq) - SR and E[0]["joint"] == 1.0 and E[1]["start"] == 2.0 and E[1]["end"] == 2.5, E
    assert np.array_equal(y[:SR - 400], xq[:SR - 400])
    assert abs(len(dtx(xq)) - len(xq)) == 0
    print("loi selftest dat")


if __name__ == "__main__":
    selftest()
