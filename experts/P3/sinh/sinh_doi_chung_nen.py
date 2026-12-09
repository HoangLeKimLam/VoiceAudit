# -*- coding: utf-8 -*-
"""Sinh bo `p3nen` — CAP DOI CHUNG KHU ON tren CUNG ban ghi (lanes/PHU_DU_LIEU_5_LANE.md muc 6, lanes/P3/BAO_CAO_2211.md muc 4 buoc 1).

Nguon: tep THAT goc natvi / naten co .wav (nguyen_ban, nguyen_ban_vsasv), giu nguyen person / speaker / source -> cung fold voi ban goc.
Moi ban goc S:
  B  = S (+ vang RT60 0,3-1,0 s, xac suat 30 %) + on 10-25 dB (on mau 1/f^b hoac nen khoang lang cua tep that khac CUNG fold) — "dieu kien
       ghi" (PHU_DU_LIEU muc 1.5) -> nhan 01 (kind nguyen_ban_dk).
  Ca tep (kind nen_toan_cuc): WebRTC NS muc 0 / 1 / 2 (01, edits_khong_tinh + ns_level) va muc 3 (02); 2 cong cu chuyen nghiep x cuong do
       (tron alpha * khu_on + (1 - alpha) * B, alpha 0,5 / 0,75 / 1).
  Mot doan (kind nen_cuc_bo): 1-2 doan 0,4-8 s (tong <= 50 %), co doan sat mep 0,3-0,55 s, chuyen tiep cung (5 ms) / vua (20-40 ms, bien o
       khoang lang) / mem (60-120 ms): WebRTC muc 1-2 (01), muc 3 (02), 1 cong cu chuyen nghiep (02).
  Khu vang (kind khu_vang, 02_nen_toan_cuc, op khu_vang): WPE tren B co vang.
Cong cu: da thay — afftdn (ffmpeg), noisereduce dung / khong dung, RNNoise (pyrnnoise), WebRTC NS (aec_audio_processing, chay .venv py3.13);
         GIU KIN (meta.giu_kin = true, khong dung khi hoc) — anlmdn (ffmpeg non-local means), afwtdn (ffmpeg wavelet).
Nhan den tu CHINH buoc sinh (dong edits ghi cong cu, tham so, moc, so do QC: nf_drop_db = san nhieu B - san nhieu ra (phan vi 10 nang luong
khung 20 ms), speech_drop_db (phan vi 90), strength_ok = nf_drop_db >= 3) — khong go nhan tay, khong loc ngam.

Ra: data_labels/v6/p3nen/manifest.json + <kind>/<id>.wav (wav trong manifest tuong doi data_labels/realistic_v4: ../v6/p3nen/...).
CLI: python experts/P3/sinh/sinh_doi_chung_nen.py [--n-src 200] [--jobs 16] [--seed 0] [--out data_labels/v6/p3nen] [--thu 3]
     python experts/P3/sinh/sinh_doi_chung_nen.py selftest"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

SR = 16000
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
SEEN = ("afftdn", "nr_dung", "nr_khong_dung", "rnnoise")
HELD = ("anlmdn", "afwtdn")
TOOL_INFO = {   # ten -> (tool, tool_family, tool_group)
    "afftdn": ("ffmpeg afftdn", "N3", "afftdn"), "nr_dung": ("noisereduce dung", "N2", "noisereduce"),
    "nr_khong_dung": ("noisereduce khong dung", "N1", "noisereduce"), "rnnoise": ("pyrnnoise (xiph rnnoise)", "N5", "rnnoise"),
    "anlmdn": ("ffmpeg anlmdn", "N8", "anlmdn"), "afwtdn": ("ffmpeg afwtdn", "N9", "afwtdn"), "wpe": ("nara_wpe WPE", "R1", "wpe"),
}
PREFIX = "v6p3nen"
TRUNG_LAP = {"v6nat_nguyen_ban_0393"}          # ban sao trung byte cua v6nat_nguyen_ban_0318 (lanes/DE_XUAT/0611_P3_tep-trung-nguong-vi.md)


# ---------------- ham thuan ----------------
def frame_db(x: np.ndarray, hop: int = 320) -> np.ndarray:
    """Nang luong khung 20 ms (dB) (ham thuan)."""
    n = len(x) // hop
    f = x[:n * hop].reshape(n, hop).astype(np.float64)
    return 10 * np.log10((f ** 2).mean(1) + 1e-12)


def colored_noise(n: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    """On 1/f^beta (0 trang, 1 hong, 2 nau), chuan hoa do lech chuan 1 (ham thuan)."""
    X = np.fft.rfft(rng.normal(0, 1, n))
    f = np.fft.rfftfreq(n, 1 / SR)
    X[1:] /= f[1:] ** (beta / 2)
    X[0] = 0
    y = np.fft.irfft(X, n)
    return (y / (y.std() + 1e-12)).astype(np.float32)


def pause_noise(donor: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray | None:
    """Nen khoang lang cua tep khac: noi cac khung 20 ms nang luong thap nhat (20 %), lap toi do dai n, noi mem 5 ms (ham thuan)."""
    hop = 320
    e = frame_db(donor, hop)
    if len(e) < 20:
        return None
    idx = np.where(e <= np.quantile(e, 0.2))[0]
    segs = [donor[i * hop:(i + 1) * hop] for i in idx]
    if not segs:
        return None
    base = np.concatenate(segs).astype(np.float32)
    reps = int(np.ceil(n / len(base))) + 1
    y = np.tile(base, reps)
    off = int(rng.integers(0, len(base)))
    y = y[off:off + n]
    return (y / (y.std() + 1e-9)).astype(np.float32)


def add_noise(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Tron on theo SNR tren khung CO tieng noi (50 % khung nang luong cao nhat) (ham thuan)."""
    e = frame_db(x)
    act = e >= np.quantile(e, 0.5)
    p_s = np.mean(10 ** (e[act] / 10)) if act.any() else np.mean(x ** 2)
    g = np.sqrt(p_s / (10 ** (snr_db / 10)) / (np.mean(noise ** 2) + 1e-12))
    return (x + g * noise[:len(x)]).astype(np.float32)


def align(y: np.ndarray, ref: np.ndarray, max_lag: int = 800) -> np.ndarray:
    """Dich y cho khop ref (tuong quan cheo trong +-50 ms), cat / dem ve do dai ref (ham thuan)."""
    n = min(len(y), len(ref), SR * 4)
    a, b = ref[:n].astype(np.float64), y[:n].astype(np.float64)
    def corr(L):
        return np.dot(a[max(0, L):n + min(0, L)], b[max(0, -L):n - max(0, L)]) if abs(L) < n else -np.inf
    lag = max(range(-max_lag, max_lag + 1, 4), key=corr)                          # tho, buoc 4 mau
    lag = max(range(lag - 4, lag + 5), key=corr)                                  # min, buoc 1 mau
    out = np.zeros_like(ref, dtype=np.float32)
    if lag >= 0:
        m = min(len(ref) - lag, len(y))
        out[lag:lag + m] = y[:m]
    else:
        m = min(len(ref), len(y) + lag)
        out[:m] = y[-lag:-lag + m]
    return out


def choose_segments(dur: float, rng: np.random.Generator, e_db: np.ndarray | None = None, snap: bool = False) -> list:
    """1-2 doan 0,4-8 s, tong <= 50 % tep, cach nhau >= 0,3 s; 20 % co mot doan sat mep (bat dau 0,3-0,55 s hoac ket thuc cach cuoi 0,3-0,55 s);
    snap = dua bien ve cuc tieu nang luong trong +-150 ms (cat o khoang lang) (ham thuan). Tra [(a, b)] giay."""
    k = 2 if (rng.random() < 0.3 and dur >= 6) else 1
    budget = 0.5 * dur
    segs = []
    for _ in range(20):
        if len(segs) == k:
            break
        L = float(rng.uniform(0.4, min(8.0, max(0.41, budget / k))))
        if rng.random() < 0.2 and not segs:
            if rng.random() < 0.5:
                a = float(rng.uniform(0.3, 0.55))
            else:
                a = dur - float(rng.uniform(0.3, 0.55)) - L
        else:
            a = float(rng.uniform(0.3, max(0.31, dur - L - 0.3)))
        b = a + L
        if a < 0.05 or b > dur - 0.05:
            continue
        if snap and e_db is not None:
            def sn(t):
                i0, i1 = max(0, int((t - 0.15) / 0.02)), min(len(e_db), int((t + 0.15) / 0.02) + 1)
                return (i0 + int(np.argmin(e_db[i0:i1]))) * 0.02 + 0.01 if i1 > i0 else t
            a, b = sn(a), sn(b)
            if b - a < 0.4 or b - a > 8:
                continue
        if any(not (b + 0.3 <= s or a >= e + 0.3) for s, e in segs):
            continue
        if sum(e - s for s, e in segs) + (b - a) > budget:
            continue
        segs.append((round(a, 3), round(b, 3)))
    return sorted(segs)


def splice(base: np.ndarray, proc: np.ndarray, segs: list, fade_ms: float) -> np.ndarray:
    """base ngoai doan, proc trong doan, chuyen tiep cosin nang fade_ms o hai bien (ham thuan)."""
    w = np.zeros(len(base), np.float32)
    f = max(1, int(fade_ms / 1000 * SR))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, f))
    for a, b in segs:
        i, j = int(a * SR), int(b * SR)
        w[i:j] = 1.0
        lo = max(0, i - f // 2)
        w[lo:lo + f] = np.maximum(w[lo:lo + f], ramp[:len(w[lo:lo + f])])
        hi = max(0, j - f // 2)
        seg = w[hi:hi + f]
        w[hi:hi + f] = np.minimum(seg, ramp[::-1][:len(seg)]) if len(seg) else seg
        w[i + f // 2:max(i + f // 2, j - f // 2)] = 1.0
    return (w * proc[:len(base)] + (1 - w) * base).astype(np.float32)


def qc(base: np.ndarray, out: np.ndarray, segs: list | None = None) -> dict:
    """So do tac dung that: tut san nhieu / tut tieng noi (dB) tren toan tep hoac trong cac doan (ham thuan)."""
    eb, eo = frame_db(base), frame_db(out)
    m = np.ones(len(eb), bool)
    if segs:
        m[:] = False
        for a, b in segs:
            m[int(a / 0.02):int(b / 0.02)] = True
    if m.sum() < 5:
        m[:] = True
    nf = float(np.quantile(eb[m], 0.1) - np.quantile(eo[m], 0.1))
    sp = float(np.quantile(eb[m], 0.9) - np.quantile(eo[m], 0.9))
    return {"nf_drop_db": round(nf, 2), "speech_drop_db": round(sp, 2), "strength_ok": bool(nf >= 3.0)}


def record(rid: str, kind: str, src_meta: dict, goc_id: str, nen_id: str, edits: list, ekt: list, dk: dict, extra: dict, bo: str = "p3nen") -> dict:
    """Ban ghi manifest H1 (ham thuan)."""
    l2 = sorted({e["level2"] for e in edits})
    meta = {k: src_meta[k] for k in ("lang", "source", "person", "speaker", "host_file", "cluster", "recording", "group") if src_meta.get(k)}
    meta.update({"level1": ["02_ai_hau_ky"] if l2 else ["01_nguyen_ban"], "level2": l2, "edits": edits, "kenh": "goc",
                 "goc_id": goc_id, "nen_id": nen_id, "dieu_kien": dk, "so_nguoi_noi": 1, "tao_boi": "P3 sinh_doi_chung_nen v1",
                 "giu_kin": any(e.get("giu_kin") for e in edits)})
    if ekt:
        meta["edits_khong_tinh"] = ekt
    meta.update(extra)
    return {"id": rid, "kind": kind, "cfg": "goc", "src": goc_id, "wav": f"../v6/{bo}/{kind}/{rid}.wav", "meta": meta}


# ---------------- cong cu (doc / ghi dia, ffmpeg) ----------------
def ffmpeg_bin() -> str:
    p = shutil.which("ffmpeg")
    if p:
        return p
    c = glob.glob(os.path.join(os.path.expanduser("~"), "AppData", "Local", "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "*", "bin", "ffmpeg.exe"))
    if not c:
        raise RuntimeError("khong thay ffmpeg")
    return c[0]


def read_wav(p: str) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(p, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == SR, (p, sr)
    return x


def write_wav(p: str, x: np.ndarray) -> None:
    import soundfile as sf
    os.makedirs(os.path.dirname(p), exist_ok=True)
    sf.write(p, np.clip(x, -1, 1), SR, subtype="PCM_16")


def ffmpeg_af(x: np.ndarray, af: str, tries: int = 2) -> np.ndarray:
    """Chay bo loc ffmpeg; thu lai khi tien trinh sap (anlmdn cua ffmpeg 9.0 doi khi sap ngau nhien)."""
    with tempfile.TemporaryDirectory() as d:
        i, o = os.path.join(d, "i.wav"), os.path.join(d, "o.wav")
        write_wav(i, x)
        for k in range(tries):
            r = subprocess.run([ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", "-i", i, "-af", af, "-ar", str(SR), "-ac", "1", o])
            if r.returncode == 0:
                return align(read_wav(o), x)
        raise RuntimeError(f"ffmpeg {af} that bai {tries} lan (ma {r.returncode})")


def noise_rms(x: np.ndarray) -> float:
    """Bien do RMS nen (20 % khung 20 ms nang luong thap nhat) (ham thuan)."""
    e = frame_db(x)
    return float(10 ** (np.mean(np.sort(e)[:max(1, len(e) // 5)]) / 20))


def apply_tool(name: str, x: np.ndarray, rng: np.random.Generator) -> tuple:
    """(tin hieu da khu on, tham so) cho cong cu `name` tren tin hieu float (ghi tham so that da dung). Tham so afftdn / afwtdn dat theo
    muc nen do duoc cua tep (nhu nguoi dung chinh tay theo tai lieu ffmpeg); hieu chinh tren ban thu 22/11 (BAO_CAO_2211)."""
    nd = 20 * np.log10(noise_rms(x) + 1e-9)
    if name == "afftdn":
        prm = {"nr": round(float(rng.uniform(30, 60)), 1), "nf": round(float(np.clip(nd + rng.uniform(5, 15), -80, -20)), 1), "tn": 1,
               "nt": str(rng.choice(["w", "w", "v"]))}
        return ffmpeg_af(x, f"afftdn=nr={prm['nr']}:nf={prm['nf']}:tn=1:nt={prm['nt']}"), prm
    if name == "anlmdn":
        s0 = float(np.exp(rng.uniform(np.log(30), np.log(3000))))
        for k, f in enumerate((1.0, 1.17, 0.83, 1.4)):          # anlmdn ffmpeg 9.0 sap theo cap (tep, s) co dinh -> nhich s
            prm = {"s": round(s0 * f, 5), "p": "mac_dinh", "r": "mac_dinh", "lan_thu": k + 1}
            try:
                return ffmpeg_af(x, f"anlmdn=s={prm['s']}", tries=1), prm
            except RuntimeError:
                continue
        raise RuntimeError("anlmdn sap o moi cuong do thu")
    if name == "afwtdn":
        prm = {"sigma": round(float(np.clip(10 ** (nd / 20) * rng.uniform(2, 6), 0.003, 0.2)), 5), "levels": 10,
               "percent": round(float(rng.uniform(85, 100)), 1), "adaptive": 0}
        return ffmpeg_af(x, f"afwtdn=sigma={prm['sigma']}:levels=10:percent={prm['percent']}:adaptive=0"), prm
    if name in ("nr_dung", "nr_khong_dung"):
        import noisereduce as nr
        prm = {"prop_decrease": round(float(rng.uniform(0.7, 1.0)), 2), "stationary": name == "nr_dung"}
        return nr.reduce_noise(y=x, sr=SR, stationary=prm["stationary"], prop_decrease=prm["prop_decrease"]).astype(np.float32), prm
    if name == "rnnoise":
        from pyrnnoise import RNNoise
        d = RNNoise(sample_rate=SR)
        fr = [np.asarray(o[1]).reshape(-1) for o in d.denoise_chunk((np.clip(x, -1, 1) * 32767).astype(np.int16)[None, :], partial=True)]
        return align(np.concatenate(fr).astype(np.float32) / 32767, x), {"model": "xiph rnnoise (pyrnnoise 0.4.5)"}
    if name == "wpe":
        from nara_wpe.utils import istft, stft
        from nara_wpe.wpe import wpe
        prm = {"taps": 10, "delay": 3, "iterations": 3}
        Y = stft(x[None, :], size=512, shift=128).transpose(2, 0, 1)
        Z = wpe(Y, taps=prm["taps"], delay=prm["delay"], iterations=prm["iterations"], statistics_mode="full").transpose(1, 2, 0)
        return align(istft(Z, size=512, shift=128)[0][:len(x)].astype(np.float32), x), prm
    raise ValueError(name)


def reverb(x: np.ndarray, rt60: float, rng: np.random.Generator) -> np.ndarray:
    import pyroomacoustics as pra
    dim = np.array([rng.uniform(3, 8), rng.uniform(3, 6), rng.uniform(2.5, 3.5)])
    e_abs, max_order = pra.inverse_sabine(rt60, dim)
    room = pra.ShoeBox(dim, fs=SR, materials=pra.Material(e_abs), max_order=min(max_order, 25))
    src = dim * rng.uniform(0.2, 0.8, 3)
    mic = dim * rng.uniform(0.2, 0.8, 3)
    room.add_source(src)
    room.add_microphone(mic)
    room.compute_rir()
    h = np.asarray(room.rir[0][0], np.float32)
    y = np.convolve(x, h)[int(np.argmax(np.abs(h))):][:len(x)]
    return (y * (np.std(x) / (np.std(y) + 1e-9))).astype(np.float32)


# ---------------- ke hoach + sinh ----------------
def pick_sources(n_per_lang: int, seed: int) -> list:
    """Ban goc: tep that goc natvi / naten co .wav, toi da 4 tep / nguoi (VSS toi da 20) — xoay vong theo nguoi de nhieu nguoi noi."""
    from v6.boundary import detect as D
    items = D.load_items()
    man = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            man[e["id"]] = e
    rng = np.random.default_rng(seed)
    out = []
    for st, lg in (("v6natvi", "vi"), ("v6naten", "en")):
        by = {}
        for i, it in items.items():
            if it["set"] == st and it["cfg"] == "goc" and it["real"] and it["kind"].startswith("nguyen_ban") and i in man and i not in TRUNG_LAP:
                p = os.path.normpath(os.path.join(V4, man[i]["wav"]))
                if os.path.exists(p):
                    by.setdefault(it["meta"].get("person"), []).append((i, p, it["meta"], it["fold"]))
        for v in by.values():
            rng.shuffle(v)
        pers = sorted(by)
        rng.shuffle(pers)
        chosen, rnd = [], 0
        while len(chosen) < n_per_lang and rnd < 20:
            for pp in pers:
                cap = 20 if str(pp).startswith("vss") else 4
                if rnd < min(cap, len(by[pp])) and len(chosen) < n_per_lang:
                    chosen.append(by[pp][rnd])
            rnd += 1
        out += [(i, p, {**m, "lang": lg}, f) for i, p, m, f in chosen]
    return out


def make_base(task: tuple) -> dict:
    """Pha 1: B = S (+ vang) + on. Ghi B; tra thong tin dieu kien."""
    i, p, meta, fold, donor_p, out_dir, seed = task
    rng = np.random.default_rng(seed)
    x = read_wav(p)
    dk = {}
    if rng.random() < 0.3:
        rt = round(float(rng.uniform(0.3, 1.0)), 2)
        x = reverb(x, rt, rng)
        dk["rt60_s"] = rt
    if rng.random() < 0.85:
        snr = float(rng.choice([10, 12.5, 15, 20, 25]))
        noise = None
        if rng.random() < 0.5 and donor_p:
            noise = pause_noise(read_wav(donor_p), len(x), rng)
            dk["on"] = "nen_khoang_lang_tep_khac_cung_fold"
        if noise is None:
            beta = float(rng.choice([0.0, 1.0, 2.0]))
            noise = colored_noise(len(x), beta, rng)
            dk["on"] = f"on_mau_beta_{beta:g}"
        x = add_noise(x, noise, snr)
        dk["snr_db"] = snr
    else:
        dk["on"] = "khong_them"
    pk = float(np.abs(x).max())
    if pk > 0.95:
        x = x * (0.95 / pk)
    rid = f"{PREFIX}_dk_{i}"
    write_wav(os.path.join(out_dir, "nguyen_ban_dk", rid + ".wav"), x)
    return {"src": i, "base_id": rid, "dk": dk, "meta": meta, "fold": fold}


def make_variants(task: tuple) -> list:
    """Pha 3: tu B va ket qua WebRTC (da co tren dia) tao cac bien the + ban ghi manifest."""
    b, out_dir, work, seed = task
    rng = np.random.default_rng(seed)
    i, rid0, dk, meta = b["src"], b["base_id"], b["dk"], b["meta"]
    B = read_wav(os.path.join(out_dir, "nguyen_ban_dk", rid0 + ".wav"))
    dur = len(B) / SR
    bo = os.path.basename(os.path.normpath(out_dir))

    def R(*a, **k):
        return record(*a, bo=bo, **k)
    bo_qua = []

    def tool(t, x):
        try:
            return apply_tool(t, x, rng)
        except Exception as ex:                                              # noqa: BLE001
            bo_qua.append(f"{t}: {ex}")
            return None, None
    recs = [R(rid0, "nguyen_ban_dk", meta, i, rid0, [], [], dk, {})]
    W = {k: read_wav(os.path.join(work, f"{rid0}_w{k}.wav")) for k in range(4)}
    ok = lambda e, x: dict(e, **qc(B, x, [(e["start"], e["end"])] if e.get("kind") == "segment" else None))   # noqa: E731
    # --- ca tep: WebRTC 0-3
    for k in range(4):
        rid = f"{PREFIX}_tw{k}_{i}"
        e = {"level2": "02_nen_toan_cuc", "kind": "global", "tool": "WebRTC NS", "tool_family": "N7", "tool_group": "webrtc", "ns_level": k,
             "op": "khu_on", "thu_vien": "aec_audio_processing 1.0.1"}
        e = ok(e, W[k])
        write_wav(os.path.join(out_dir, "nen_toan_cuc", rid + ".wav"), W[k])
        if k <= 2:
            e["ly_do"] = "quyet dinh 18 (20/10): WebRTC NS muc <= 2 = khu on don so co san cua ung dung -> 01"
            recs.append(R(rid, "nen_toan_cuc", meta, i, rid0, [], [e], dk, {}))
        else:
            recs.append(R(rid, "nen_toan_cuc", meta, i, rid0, [e], [], dk, {}))
    # --- ca tep: 2 cong cu chuyen nghiep x cuong do
    tools = [str(rng.choice(HELD))] if rng.random() < 0.25 else []
    tools += list(rng.choice(SEEN, 2 - len(tools), replace=False))
    for t in tools:
        y, prm = tool(t, B)
        if y is None:
            continue
        alpha = float(rng.choice([0.5, 0.75, 1.0], p=[0.2, 0.3, 0.5]))
        y = (alpha * y + (1 - alpha) * B).astype(np.float32)
        rid = f"{PREFIX}_t{t}_{i}"
        tl, fam, grp = TOOL_INFO[t]
        e = ok({"level2": "02_nen_toan_cuc", "kind": "global", "tool": tl, "tool_family": fam, "tool_group": grp, "op": "khu_on",
                "cuong_do": alpha, **prm, "giu_kin": t in HELD}, y)
        write_wav(os.path.join(out_dir, "nen_toan_cuc", rid + ".wav"), y)
        recs.append(R(rid, "nen_toan_cuc", meta, i, rid0, [e], [], dk, {}))
    # --- mot doan: WebRTC 1-2 (01), WebRTC 3 (02), 1 cong cu (02)
    e_db = frame_db(B)
    t_loc = str(rng.choice(HELD)) if rng.random() < 0.2 else str(rng.choice(SEEN))
    for tag, src_kind in (("cw12", "webrtc_le2"), ("cw3", "webrtc3"), ("c" + t_loc, t_loc)):
        style = str(rng.choice(["cung", "vua", "mem"], p=[0.3, 0.4, 0.3]))
        fade = 5.0 if style == "cung" else float(rng.uniform(20, 40)) if style == "vua" else float(rng.uniform(60, 120))
        segs = choose_segments(dur, rng, e_db, snap=style != "cung")
        if not segs:
            continue
        if src_kind == "webrtc_le2":
            lv = int(rng.integers(1, 3))
            P, info = W[lv], {"tool": "WebRTC NS", "tool_family": "N7", "tool_group": "webrtc", "ns_level": lv, "thu_vien": "aec_audio_processing 1.0.1"}
        elif src_kind == "webrtc3":
            P, info = W[3], {"tool": "WebRTC NS", "tool_family": "N7", "tool_group": "webrtc", "ns_level": 3, "thu_vien": "aec_audio_processing 1.0.1"}
        else:
            P, prm = tool(t_loc, B)
            if P is None:
                continue
            tl, fam, grp = TOOL_INFO[t_loc]
            info = {"tool": tl, "tool_family": fam, "tool_group": grp, **prm, "giu_kin": t_loc in HELD}
        y = splice(B, P, segs, fade)
        rid = f"{PREFIX}_{tag}_{i}"
        es = [ok({"level2": "02_nen_cuc_bo", "kind": "segment", "start": a, "end": bb, "op": "khu_on", "fade_ms": round(fade, 1), **info}, y)
              for a, bb in segs]
        extra = {"muc_che_giau": {"cung": "vung", "vua": None, "mem": "ky"}[style], "thu_thuat": [f"chuyen_tiep_{int(fade)}ms"]
                 + ([] if style == "cung" else ["bien_o_khoang_lang"])}
        extra = {k: v for k, v in extra.items() if v is not None}
        write_wav(os.path.join(out_dir, "nen_cuc_bo", rid + ".wav"), y)
        if src_kind == "webrtc_le2":
            for e in es:
                e["ly_do"] = "quyet dinh 18 (20/10): WebRTC NS muc <= 2 -> 01"
            recs.append(R(rid, "nen_cuc_bo", meta, i, rid0, [], es, dk, extra))
        else:
            recs.append(R(rid, "nen_cuc_bo", meta, i, rid0, es, [], dk, extra))
    # --- khu vang (WPE) khi B co vang
    y = None
    if "rt60_s" in dk:
        y, prm = tool("wpe", B)
    if y is not None:
        rid = f"{PREFIX}_kv_{i}"
        e = ok({"level2": "02_nen_toan_cuc", "kind": "global", "tool": TOOL_INFO["wpe"][0], "tool_family": "R1", "tool_group": "wpe",
                "op": "khu_vang", **prm}, y)
        write_wav(os.path.join(out_dir, "khu_vang", rid + ".wav"), y)
        recs.append(R(rid, "khu_vang", meta, i, rid0, [e], [], dk, {}))
    if bo_qua:
        recs[0]["meta"]["bien_the_bo_qua"] = bo_qua                         # ghi lai, khong loc ngam
    return recs


def _safe(fn, t):
    try:
        return fn(t)
    except Exception as ex:                                                  # noqa: BLE001
        return {"_loi": f"{t[0] if not isinstance(t[0], dict) else t[0]['src']}: {ex!r}"}


def _p1(t):
    return _safe(make_base, t)


def _p3(t):
    return _safe(make_variants, t)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-src", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(BASE, "data_labels", "v6", "p3nen"))
    ap.add_argument("--thu", type=int, default=0, help="chay thu: chi N ban goc moi ngon ngu, ra thu muc <out>_thu")
    a = ap.parse_args()
    from multiprocessing import Pool
    t0 = time.time()
    out = a.out + ("_thu" if a.thu else "")
    work = os.path.join(BASE, ".tmp_v6", "tmp", "p3nen_work" + ("_thu" if a.thu else ""))
    os.makedirs(work, exist_ok=True)
    src = pick_sources(a.thu or a.n_src, a.seed)
    if a.thu:
        src = [s for lg in ("vi", "en") for s in [x for x in src if x[2]["lang"] == lg][:a.thu]]
    byf = {}
    for i, p, m, f in src:
        byf.setdefault((m["lang"], f), []).append((i, p, m.get("person")))
    tasks = []
    for n, (i, p, m, f) in enumerate(src):
        pool = [x for x in byf[(m["lang"], f)] if x[2] != m.get("person")]
        donor = pool[n % len(pool)][1] if pool else None
        tasks.append((i, p, m, f, donor, out, zlib.crc32(f"{a.seed}:{i}".encode())))
    print(f"{len(tasks)} ban goc ({sum(t[2]['lang'] == 'vi' for t in tasks)} vi) · {time.time() - t0:.0f}s", flush=True)
    with Pool(a.jobs) as pool:
        bases = list(pool.imap_unordered(_p1, tasks, chunksize=4))
    errs = [b["_loi"] for b in bases if "_loi" in b]
    bases = [b for b in bases if "_loi" not in b]
    print(f"pha 1 xong: {len(bases)} B, {len(errs)} loi {errs[:3]} · {time.time() - t0:.0f}s", flush=True)
    jobs = [{"in": os.path.join(out, "nguyen_ban_dk", b["base_id"] + ".wav"), "out": os.path.join(work, f"{b['base_id']}_w{k}.wav"), "level": k}
            for b in bases for k in range(4)]
    jp = os.path.join(work, "webrtc_jobs.json")
    json.dump(jobs, open(jp, "w", encoding="utf-8"))
    venv_py = os.path.join(BASE, ".venv", "Scripts", "python.exe")
    shards = [jobs[k::a.jobs] for k in range(a.jobs)]
    procs = []
    for k, sh in enumerate(shards):
        if sh:
            sp = os.path.join(work, f"webrtc_jobs_{k}.json")
            json.dump(sh, open(sp, "w", encoding="utf-8"))
            procs.append(subprocess.Popen([venv_py, os.path.join(HERE, "webrtc_ns_batch.py"), sp], stdout=subprocess.DEVNULL))
    for pr in procs:
        pr.wait()
    print(f"pha 2 (WebRTC, .venv py3.13) xong · {time.time() - t0:.0f}s", flush=True)
    with Pool(a.jobs) as pool:
        res = list(pool.imap_unordered(_p3, [(b, out, work, zlib.crc32(f"v{a.seed}:{b['src']}".encode())) for b in bases], chunksize=2))
    recs = [r for rs in res if isinstance(rs, list) for r in rs]
    errs3 = [rs["_loi"] for rs in res if isinstance(rs, dict)]
    recs.sort(key=lambda r: r["id"])
    json.dump(recs, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"pha 3 xong: {len(recs)} ban ghi, {len(errs3)} loi {errs3[:3]} · {time.time() - t0:.0f}s -> {out}", flush=True)


def selftest() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(SR * 6) / SR
    x = (0.3 * np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 1.2 * t) > 0)).astype(np.float32)
    nz = colored_noise(len(x), 1.0, rng)
    assert abs(nz.std() - 1) < 1e-3
    y = add_noise(x, nz, 15.0)
    e = frame_db(x)
    act = e >= np.quantile(e, 0.5)
    snr = 10 * np.log10(np.mean(10 ** (e[act] / 10)) / np.mean((y - x) ** 2))
    assert abs(snr - 15) < 0.5, snr
    sh = np.r_[np.zeros(37, np.float32), y][:len(y)]
    assert np.allclose(align(sh, y)[100:-100], y[100:-100], atol=1e-6)
    for _ in range(50):
        segs = choose_segments(10.0, rng)
        assert segs and all(0.4 <= b - a <= 8 for a, b in segs) and sum(b - a for a, b in segs) <= 5.0 + 1e-6
    z = splice(np.zeros(SR * 2, np.float32), np.ones(SR * 2, np.float32), [(0.5, 1.5)], 20)
    assert z[int(1.0 * SR)] == 1 and z[int(0.2 * SR)] == 0 and z[int(1.8 * SR)] == 0
    q = qc(y, x)
    assert q["nf_drop_db"] > 20 and q["strength_ok"]
    r = record("v6p3nen_x", "nen_toan_cuc", {"lang": "vi", "source": "vox", "person": "vox:1", "speaker": "vox:1"}, "g", "b",
               [{"level2": "02_nen_toan_cuc", "kind": "global", "giu_kin": True}], [], {}, {})
    assert r["meta"]["level1"] == ["02_ai_hau_ky"] and r["meta"]["giu_kin"] and r["wav"].startswith("../v6/p3nen/")
    print("sinh_doi_chung_nen selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main()
