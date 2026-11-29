# -*- coding: utf-8 -*-
"""P4 - MO PHONG «sua tay» va «ghep khac thiet bi» (thay the TAM cho T4.7 / ghi 2 thiet bi — KHONG phai nguoi that, bao rieng, khong hoc).
Nguon: tep that nguyen_ban natvi / naten co wav (khong VSS). Cat tai ranh gioi tu = bien khoang lang theo VAD (webrtcvad) nhu nguoi dung
Audacity nhin dang song; fade 10-50 ms ngau nhien; lech am luong +-2 dB; donor = tep khac CUNG nguoi noi (ghep cung nguoi, khac ban ghi).
  --kieu tay      : 50 thay + 50 chen + 50 xoa, mix vi/en   -> data_labels/v6/p4_suatay_mophong  (source_edit = "mo_phong_tay")
  --kieu thietbi  : donor qua «thiet bi 2» (EQ bang hep 300-3400 + nghieng -3 dB/oct + RIR phong khac + Opus 16k) roi ghep thay/chen
                     -> data_labels/v6/p4_khacthietbi_mophong (meta.khac_thiet_bi = true)
Sau do: kiem_bo --moi, lockbox check; cham bang lora_score (OOF theo fold) voi do_dieu_kien-style nguong -> experts/P4/dem/MOPHONG_<kieu>.md
  python -m experts.P4.mo_phong_tay --kieu tay [--n 50] [--seed 0] ; python -m experts.P4.mo_phong_tay cham --kieu tay --score-mod experts.P4.lora_score
  python -m experts.P4.mo_phong_tay selftest"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

from experts.P4 import common as C

SR = 16000


def ranh_gioi(x: np.ndarray, sr: int = SR) -> list[float]:
    """Moc (giay) tai bien khoang lang theo VAD 30 ms (nguoi sua nhin dang song cat o day); dau/cuoi 0,3 s loai."""
    import webrtcvad
    v = webrtcvad.Vad(2); n = int(sr * 0.03)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    sp = np.array([v.is_speech(pcm[k:k + n].tobytes(), sr) for k in range(0, len(pcm) - n + 1, n)])
    ch = np.flatnonzero(np.diff(sp.astype(int)) != 0) + 1
    out = [k * 0.03 for k in ch if 0.3 < k * 0.03 < len(x) / sr - 0.3]
    return out


def fade(y: np.ndarray, ms: float, sr: int = SR) -> np.ndarray:
    n = min(len(y) // 2, int(sr * ms / 1000))
    if n:
        r = np.linspace(0, 1, n, dtype=np.float32); y = y.copy(); y[:n] *= r; y[-n:] *= r[::-1]
    return y


def xoa(x: np.ndarray, bds: list[float], rng, sr: int = SR):
    """Cat bo [a, b] (1 tieng .. 1 cau, 0,15-2,5 s) giua hai bien, noi lai co fade. -> (y, edit)."""
    for _ in range(50):
        a, b = sorted(rng.choice(bds, 2, replace=False))
        if 0.15 <= b - a <= 2.5:
            break
    else:
        return None
    ia, ib = int(a * sr), int(b * sr)
    fm = float(rng.uniform(10, 50))
    y = np.concatenate([fade(x[:ia], fm), fade(x[ib:], fm)])
    return y, {"level2": "03_ghep_giong_that", "kind": "segment", "op": "xoa_loi", "sub": "cat_bo", "start": round(a - 0.25, 4), "end": round(a + 0.25, 4),
               "joint": round(a, 4), "deleted_s": round(b - a, 3), "fade_ms": round(fm, 1)}


def ghep(x: np.ndarray, bds: list[float], donor: np.ndarray, dbds: list[float], rng, thay: bool, sr: int = SR):
    """Dan doan donor [c, d] (0,2-4 s, giua hai bien cua donor) vao x tai bien a (chen) hoac thay cho [a, b] (thay); lech am luong +-2 dB."""
    for _ in range(50):
        c, d = sorted(rng.choice(dbds, 2, replace=False))
        if 0.2 <= d - c <= 4.0:
            break
    else:
        return None
    seg = donor[int(c * sr):int(d * sr)] * 10 ** (rng.uniform(-2, 2) / 20)
    fm = float(rng.uniform(10, 50))
    if thay:
        for _ in range(50):
            a, b = sorted(rng.choice(bds, 2, replace=False))
            if 0.15 <= b - a <= 3.0:
                break
        else:
            return None
    else:
        a = b = float(rng.choice(bds))
    ia, ib = int(a * sr), int(b * sr)
    y = np.concatenate([fade(x[:ia], fm), fade(seg, fm), fade(x[ib:], fm)])
    return y, {"level2": "03_ghep_giong_that", "kind": "segment", "op": "ghep_thay" if thay else "ghep_chen", "sub": "thay_that" if thay else "chen_that",
               "start": round(a, 4), "end": round(a + len(seg) / sr, 4), "fade_ms": round(fm, 1), "gain_db": round(float(20 * np.log10(np.abs(seg).max() + 1e-9)), 2)}


def noi_khop(left: np.ndarray, right: np.ndarray, rng, sr: int = SR, leeway_ms: float = 20.0):
    """Noi kieu `sox splice -h` (25/10): excess 5-20 ms ngau nhien, tim diem bat dau cua `right` trong [0, 2*leeway] cho tuong quan
    chuan hoa lon nhat voi duoi `left`, roi crossfade nua-cosine CHONG LAN (khong co cho trung ve 0). -> (y, moc giay, excess ms) (ham thuan)."""
    ex = float(rng.uniform(5, 20)); n = max(2, int(sr * ex / 1000)); L = int(sr * leeway_ms / 1000)
    tail = left[-n:]
    best, bs = -2.0, 0
    for s in range(0, min(2 * L, len(right) - n), 4):
        seg = right[s:s + n]
        c = float(np.dot(tail, seg) / (np.linalg.norm(tail) * np.linalg.norm(seg) + 1e-9))
        if c > best:
            best, bs = c, s
    r = right[bs:]
    w = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n, dtype=np.float32)))
    y = np.concatenate([left[:-n], left[-n:] * (1 - w) + r[:n] * w, r[n:]]).astype(np.float32)
    return y, (len(left) - n / 2) / sr, ex


def xoa_khop(x: np.ndarray, bds: list[float], rng, sr: int = SR):
    """Xoa [a, b] giua hai bien khoang lang, noi bang noi_khop (diem nho quanh b tim trong +-20 ms). -> (y, edit)."""
    for _ in range(50):
        a, b = sorted(rng.choice(bds, 2, replace=False))
        if 0.15 <= b - a <= 2.5:
            break
    else:
        return None
    L = int(sr * 0.02)
    y, j, ex = noi_khop(x[:int(a * sr)], x[max(0, int(b * sr) - L):], rng, sr)
    return y, {"level2": "03_ghep_giong_that", "kind": "segment", "op": "xoa_loi", "sub": "cat_bo", "start": round(j - 0.25, 4), "end": round(j + 0.25, 4),
               "joint": round(j, 4), "deleted_s": round(b - a, 3), "fade_ms": round(ex, 1), "noi": "khop_dang_song"}


def ghep_khop(x: np.ndarray, bds: list[float], donor: np.ndarray, dbds: list[float], rng, thay: bool, sr: int = SR):
    """Ghep doan donor vao x bang noi_khop o CA HAI moi; am luong doan donor khop RMS cua x +-1 s quanh diem dan. -> (y, edit)."""
    for _ in range(50):
        c, d = sorted(rng.choice(dbds, 2, replace=False))
        if 0.2 <= d - c <= 4.0:
            break
    else:
        return None
    if thay:
        for _ in range(50):
            a, b = sorted(rng.choice(bds, 2, replace=False))
            if 0.15 <= b - a <= 3.0:
                break
        else:
            return None
    else:
        a = b = float(rng.choice(bds))
    ia, ib = int(a * sr), int(b * sr)
    seg = donor[int(c * sr):int(d * sr)].copy()
    ref = x[max(0, ia - sr):ia + sr]
    seg *= np.sqrt(np.mean(ref ** 2) + 1e-12) / np.sqrt(np.mean(seg ** 2) + 1e-12)
    L = int(sr * 0.02)
    y1, j1, ex1 = noi_khop(x[:ia], np.concatenate([np.zeros(0, np.float32), seg]), rng, sr)
    y, j2, ex2 = noi_khop(y1, x[max(0, ib - L):], rng, sr)
    return y, {"level2": "03_ghep_giong_that", "kind": "segment", "op": "ghep_thay" if thay else "ghep_chen", "sub": "thay_that" if thay else "chen_that",
               "start": round(j1, 4), "end": round(j2, 4), "fade_ms": round((ex1 + ex2) / 2, 1), "noi": "khop_dang_song"}


def thiet_bi_2(x: np.ndarray, rng, sr: int = SR) -> np.ndarray:
    """Mo phong ban ghi tren thiet bi khac: bang hep 300-3400 Hz, nghieng -3 dB/oct, RIR phong khac (RT60 0,3), Opus 16k qua ffmpeg."""
    from scipy.signal import butter, sosfiltfilt
    from experts.P4.sinh_dieu_kien import rir, vang
    y = sosfiltfilt(butter(4, [300, 3400], btype="band", fs=sr, output="sos"), x).astype(np.float32)
    Y = np.fft.rfft(y); f = np.maximum(np.fft.rfftfreq(len(y), 1 / sr), 50)
    y = np.fft.irfft(Y * (f / 1000) ** (-0.5), len(y)).astype(np.float32)             # -3 dB / oct
    y = vang(y, rir(0.3))
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.wav"), os.path.join(d, "b.opus")
        sf.write(a, y, sr, subtype="PCM_16")
        try:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", a, "-c:a", "libopus", "-b:a", "16k", b], check=True)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", b, "-ar", str(sr), "-ac", "1", a], check=True)
            y2, _ = sf.read(a, dtype="float32")
            y = y2[:len(y)] if len(y2) >= len(y) else np.pad(y2, (0, len(y) - len(y2)))
        except Exception:
            pass
    return y * np.sqrt((x ** 2).mean() / ((y ** 2).mean() + 1e-12))


def sinh(a) -> None:
    rng = np.random.default_rng(a.seed)
    items = C.items_nat()
    real = [i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"] and it["wav"] and it["kind"] == "nguyen_ban"
            and str(it["meta"].get("source")) != "vss"]
    by_person = {}
    for i in real:
        by_person.setdefault(str(items[i]["meta"].get("person")), []).append(i)
    pool = [i for i in real if len(by_person[str(items[i]["meta"].get("person"))]) >= 2]
    rng.shuffle(pool)
    SET = a.ten or {"tay": "p4_suatay_mophong", "thietbi": "p4_khacthietbi_mophong", "sox": "p4_xoakhop_mophong", "khacnguoi": "p4_khacnguoi_mophong"}[a.kieu]
    TT = a.tien_to or {"tay": "p4mt", "thietbi": "p4tb", "sox": "p4xk", "khacnguoi": "p4kn"}[a.kieu]
    root = os.path.join(C.BASE, "data_labels", "v6", SET)
    ops = ["xoa", "thay", "chen"] if a.kieu in ("tay", "sox") else ["thay", "chen"]
    if a.kieu == "khacnguoi":                                         # donor KHAC nguoi: cung ngon ngu, cung nguon kho, cung fold (khong ro giong fold khac)
        by_grp = {}
        for i in real:
            m0 = items[i]["meta"]; by_grp.setdefault((str(m0.get("lang"))[:2], str(m0.get("source")), items[i]["fold"]), []).append(i)
        pool = [i for i in real if len({str(items[j]["meta"].get("person")) for j in by_grp[(str(items[i]["meta"].get("lang"))[:2], str(items[i]["meta"].get("source")), items[i]["fold"])]}) >= 2]
        rng.shuffle(pool)
    KIND = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}
    recs, k, dem = [], 0, {o: 0 for o in ops}
    for i in [j for _ in range(a.lap) for j in pool]:                 # --lap > 1: moi tep that lam goc nhieu lan (rng khac moi lan)
        if all(dem[o] >= a.n for o in ops):
            break
        op = ops[k % len(ops)]; k += 1
        if dem[op] >= a.n:
            continue
        x, sr = sf.read(items[i]["wav"], dtype="float32")
        bds = ranh_gioi(x)
        if len(bds) < 2:
            continue
        p = str(items[i]["meta"].get("person"))
        if a.kieu == "khacnguoi":
            m0 = items[i]["meta"]
            dj = rng.choice([j for j in by_grp[(str(m0.get("lang"))[:2], str(m0.get("source")), items[i]["fold"])] if str(items[j]["meta"].get("person")) != p])
        else:
            dj = rng.choice([j for j in by_person[p] if j != i])
        donor, _ = sf.read(items[dj]["wav"], dtype="float32")
        if a.kieu == "thietbi":
            donor = thiet_bi_2(donor, rng)
        dbds = ranh_gioi(donor)
        if a.kieu in ("sox", "khacnguoi"):
            out = xoa_khop(x, bds, rng) if op == "xoa" else (ghep_khop(x, bds, donor, dbds, rng, op == "thay") if len(dbds) >= 2 else None)
        else:
            out = xoa(x, bds, rng) if op == "xoa" else (ghep(x, bds, donor, dbds, rng, op == "thay") if len(dbds) >= 2 else None)
        if out is None:
            continue
        y, e = out
        kind = KIND[op]
        dem[op] += 1
        rid = f"{TT}_{kind}_{len(recs):05d}"
        e.update(donor_file=None if op == "xoa" else dj, tool="mo_phong_sox_splice" if a.kieu in ("sox", "khacnguoi") else "mo_phong_audacity", nguoi_sua="MO_PHONG_may")
        if a.kieu == "khacnguoi":
            e.update(donor_person=str(items[dj]["meta"].get("person")), donor_where="khac_nguoi")
        os.makedirs(os.path.join(root, kind), exist_ok=True)
        sf.write(os.path.join(root, kind, rid + ".wav"), y, sr, subtype="PCM_16")
        m0 = items[i]["meta"]
        recs.append({"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{SET}/{kind}/{rid}.wav",
                     "meta": {"lang": m0.get("lang"), "source": m0.get("source"), "person": m0.get("person"), "speaker": m0.get("speaker"), "host_file": i,
                              "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "source_edit": a.source_edit, "khac_thiet_bi": a.kieu == "thietbi", "edits": [e]}})
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(
        f"# {SET} — MO PHONG, khong phai nguoi that\n\n{len(recs)} ca tu tep that nguyen_ban natvi/naten (khong VSS), seed {a.seed}. Cat tai bien khoang lang VAD, "
        f"fade 10-50 ms, lech am luong +-2 dB, donor cung nguoi noi khac ban ghi{' qua thiet bi 2 mo phong (bang hep + nghieng + RIR 0,3 s + Opus 16k)' if a.kieu == 'thietbi' else ''}. "
        "`source_edit = mo_phong_tay`: CHI cham, bao rieng, KHONG thay the T4.7 (150 ca nguoi ngoai nhom).\n")
    print(f"{len(recs)} ca -> {root}/manifest.json; kieu:", {o: sum(r['kind'].startswith(o) for r in recs) for o in ("xoa", "ghep_thay", "ghep_chen")})


def cham(a) -> None:
    from experts.P4 import do_dieu_kien as DK
    SET = f"p4_{'suatay' if a.kieu == 'tay' else 'khacthietbi'}_mophong"
    recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", SET, "manifest.json"), encoding="utf-8"))
    items = C.items_nat()
    oof = __import__("pickle").load(open(a.oof, "rb"))
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"] and i in oof}
    th = DK.nguong(oof, real)
    score = DK.load_score_mod(a.score_mod)
    ket = []
    for r in recs:
        fold = C.D.person_fold(r["meta"])
        P = score(os.path.normpath(os.path.join(C.D.V4, r["wav"])), fold)
        bat, bao = DK.cham_tep(P, th[(r["meta"]["lang"], fold)], r["meta"])
        ket.append({"cond": SET, "lang": r["meta"]["lang"], "op": DK.op_of(r["kind"]), "bat": bat, "bao": bao})
    md = DK.bang(ket, f"{SET} ({a.score_mod})")
    p = os.path.join(C.DEM, f"MOPHONG_{a.kieu}.md")
    open(p, "w", encoding="utf-8").write(md + "\n"); print(md); print("->", p)


def selftest() -> None:
    rng = np.random.default_rng(0)
    sr = SR
    x = np.zeros(sr * 4, np.float32)
    for s in (0.5, 1.5, 2.5):                                        # 3 "tu" 0,6 s cach nhau khoang lang 0,4 s
        t = np.arange(int(0.6 * sr)) / sr
        x[int(s * sr):int(s * sr) + len(t)] = 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.3 * np.sin(2 * np.pi * 7 * t))
    b = ranh_gioi(x)
    assert len(b) >= 4, b
    y, e = xoa(x, b, rng)
    assert len(y) < len(x) and e["sub"] == "cat_bo" and abs(e["joint"] - e["start"] - 0.25) < 1e-6
    y2, e2 = ghep(x, b, x, b, rng, thay=False)
    assert len(y2) > len(x) and e2["op"] == "ghep_chen" and 0.2 <= e2["end"] - e2["start"] <= 4.0
    assert fade(np.ones(1000, np.float32), 10)[0] == 0
    y3, e3 = xoa_khop(x, b, rng)
    assert len(y3) < len(x) and e3["noi"] == "khop_dang_song" and np.abs(y3).max() <= 0.4
    y4, e4 = ghep_khop(x, b, x, b, rng, thay=True)
    assert e4["start"] < e4["end"] and e4["sub"] == "thay_that"
    yk, jk, _ = noi_khop(np.ones(800, np.float32), np.ones(800, np.float32), rng)
    assert np.allclose(yk, 1.0, atol=1e-5)                            # noi hai tin hieu bang nhau -> khong co cho trung
    print("mo_phong_tay selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("step", nargs="?", default="sinh", choices=["sinh", "cham"])
        ap.add_argument("--kieu", choices=["tay", "thietbi", "sox", "khacnguoi"], default="tay")
        ap.add_argument("--n", type=int, default=50)
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--ten", default="", help="ten bo (mac dinh p4_suatay_mophong / p4_khacthietbi_mophong)")
        ap.add_argument("--tien-to", dest="tien_to", default="", help="tien to id (mac dinh p4mt / p4tb)")
        ap.add_argument("--lap", type=int, default=1, help="so luot qua danh sach tep goc")
        ap.add_argument("--source-edit", dest="source_edit", default="mo_phong_tay", help="meta.source_edit (tap HOC: mo_phong_hoc)")
        ap.add_argument("--oof", default=os.path.join(C.OOF_DIR, "lora_r16s.pkl"))
        ap.add_argument("--score-mod", default="experts.P4.lora_score")
        a = ap.parse_args()
        sinh(a) if a.step == "sinh" else cham(a)
