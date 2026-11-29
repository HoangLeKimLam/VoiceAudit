# -*- coding: utf-8 -*-
"""P4 25/10 (CONTEXT §19) — bo sinh cho 19.1 (H0) va 19.4 (detector chi bien v2).
  loc  : BO CHAM p4_dieukien_loc = 952 nguon cua p4_dieukien x {hpf100, hpf200, bp300_3400} (Butterworth bac 8, loc pha 0 sosfiltfilt -> moc khong lech).
         Kiem H0 «mo hinh bat vet noi»: vet noi o < 80 Hz (Negroni 2024) bi HPF xoa.          id p4dl_<cfg>_<src>
  hoc  : TAP HOC p4_hoc_bien = moi tep natvi / naten goc co wav (ngoai tap khoa) x 2 ban: rv (RIR ngau nhien tu ngan hang ~500 phong,
         KHAC 3 RIR cua bo cham) + mot trong {kn (kenh v6.phone.channels ngau nhien, BO 7 cfg co trong bo cham), lp (HPF 50-250 Hz + LPF 3,4-7,5 kHz)}.
         id p4hb_<aug>_<src>; meta chep tu goc (moc khong doi: RIR cat tai duong truc tiep, kenh co channels.align, loc pha 0).
  csm  : TAP HOC p4_hoc_bien_csm = noi HAI tep THAT cung ngon ngu, CUNG fold (khong ro giong fold khac) tai khoang lang (webrtcvad),
         crossfade 0-30 ms (Cross-Segment Mixing kieu SAL 2026 / strategy II cua DKU ADD23) -> 1 moc ghep; p 0,5 them mot aug rv / kn / lp.
  python -m experts.P4.sinh_hoc_bien loc [--jobs 24]
  python -m experts.P4.sinh_hoc_bien hoc [--jobs 24]     (can PATH ffmpeg tinh co libvo_amrwbenc)
  python -m experts.P4.sinh_hoc_bien csm --n 4000 [--jobs 24]
  python -m experts.P4.sinh_hoc_bien selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib

import numpy as np
import soundfile as sf

from experts.P4 import common as C

SR = 16000
LOC = {"hpf100": ("highpass", 100.0), "hpf200": ("highpass", 200.0), "bp300_3400": ("bandpass", (300.0, 3400.0))}
EVAL_CFG = {"app_zalo_tin_nhan", "app_whatsapp_telegram", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi", "amrwb_12", "opus_24", "mp3_32", "goc"}
BANK = os.path.join(C.P4, "cache", "rir_bank.npz")


# ---------------- ham thuan ----------------
def loc(x: np.ndarray, kind: str, fc, order: int = 8) -> np.ndarray:
    """Butterworth, pha 0 (sosfiltfilt) -> khong tre, moc giu nguyen (ham thuan)."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(order, fc, btype=kind, fs=SR, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def vang_rir(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """chap RIR (da cat tai duong truc tiep) -> giu do dai, giu muc RMS (ham thuan)."""
    from scipy.signal import fftconvolve
    y = fftconvolve(x, h)[: len(x)].astype(np.float32)
    return y * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-9))


def noi(a: np.ndarray, b: np.ndarray, fade_ms: float) -> tuple[np.ndarray, float]:
    """noi a + b, crossfade nua-cosine fade_ms; tra (y, moc giay) (ham thuan)."""
    n = int(SR * fade_ms / 1000)
    if n < 2:
        return np.concatenate([a, b]).astype(np.float32), len(a) / SR
    w = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n, dtype=np.float32)))
    mid = a[-n:] * (1 - w) + b[:n] * w
    y = np.concatenate([a[:-n], mid, b[n:]]).astype(np.float32)
    return y, (len(a) - n / 2) / SR


def diem_lang(x: np.ndarray, min_ms: int = 150) -> list[float]:
    """diem giua cac khoang khong-loi >= min_ms (webrtcvad muc 2, khung 30 ms) (ham thuan tren tin hieu)."""
    import webrtcvad
    v = webrtcvad.Vad(2)
    fl = int(SR * 0.03)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    sp = [v.is_speech(pcm[k:k + fl].tobytes(), SR) for k in range(0, len(pcm) - fl, fl)]
    out, k = [], 0
    while k < len(sp):
        if not sp[k]:
            j = k
            while j < len(sp) and not sp[j]:
                j += 1
            if (j - k) * 30 >= min_ms:
                out.append((k + j) / 2 * 0.03)
            k = j
        else:
            k += 1
    return out


# ---------------- RIR ngau nhien ----------------
def mot_rir(seed: int):
    import pyroomacoustics as pra
    rng = np.random.default_rng(seed)
    for _ in range(20):
        dims = [rng.uniform(3, 10), rng.uniform(3, 8), rng.uniform(2.4, 4.0)]
        rt = rng.uniform(0.2, 1.0)
        try:
            e, order = pra.inverse_sabine(rt, dims)
        except ValueError:
            continue
        room = pra.ShoeBox(dims, fs=SR, materials=pra.Material(e), max_order=min(order, 18))
        p = lambda: [rng.uniform(0.5, d - 0.5) for d in dims[:2]] + [rng.uniform(1.0, min(2.0, dims[2] - 0.3))]   # noqa: E731
        room.add_source(p()).add_microphone(p())
        room.compute_rir()
        h = np.asarray(room.rir[0][0], np.float32)
        h = h[int(np.argmax(np.abs(h) >= 0.2 * np.abs(h).max())):][: int(SR * 1.2)]
        return h / np.sqrt((h ** 2).sum()), rt, dims
    return None


def ngan_hang(n: int = 500, jobs: int = 24) -> list:
    if os.path.exists(BANK):
        z = np.load(BANK, allow_pickle=True)
        return list(z["h"])
    from joblib import Parallel, delayed
    out = [r for r in Parallel(n_jobs=jobs)(delayed(mot_rir)(1000 + k) for k in range(n)) if r is not None]
    os.makedirs(os.path.dirname(BANK), exist_ok=True)
    np.savez(BANK, h=np.array([r[0] for r in out], dtype=object), rt=np.array([r[1] for r in out]), dims=np.array([r[2] for r in out]))
    print(f"ngan hang RIR: {len(out)} phong, RT60 yeu cau {min(r[1] for r in out):.2f}-{max(r[1] for r in out):.2f} s -> {BANK}", flush=True)
    return [r[0] for r in out]


# ---------------- tap nguon ----------------
def nguon_goc() -> dict:
    from v6.data.lockbox import Guard
    g = Guard(set_name="p4_hoc_bien", allow_unknown_ids=True)
    out = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(C.BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            w = os.path.normpath(os.path.join(C.D.V4, e.get("wav") or ""))
            if e["cfg"] == "goc" and e.get("wav") and os.path.exists(w) and not e["meta"].get("lockbox") and g.why(e) is None:
                out[e["id"]] = e
    return out


def rec(e: dict, rid: str, bo: str, cond: dict, meta: dict | None = None) -> dict:
    m = dict(meta if meta is not None else {k: v for k, v in e["meta"].items() if k not in ("k1", "cond")})
    m.update(host_file=m.get("host_file") or e["id"], cond=cond)
    return {"id": rid, "kind": e["kind"], "cfg": "goc", "src": e["id"], "wav": f"../v6/{bo}/{e['kind']}/{rid}.wav", "meta": m}


def doc(e: dict) -> np.ndarray:
    x, sr = sf.read(os.path.normpath(os.path.join(C.D.V4, e["wav"])), dtype="float32")
    assert sr == SR
    return x.mean(1) if x.ndim > 1 else x


def aug_mot(x: np.ndarray, kind: str, rng: np.random.Generator, bank: list) -> tuple[np.ndarray, dict]:
    if kind == "rv":
        k = int(rng.integers(len(bank)))
        return vang_rir(x, bank[k]), {"truc": "vang_ngau_nhien", "rir": k}
    if kind == "lp":
        hp, lp = float(rng.uniform(50, 250)), float(rng.uniform(3400, 7500))
        return loc(loc(x, "highpass", hp, int(rng.choice([4, 6, 8]))), "lowpass", lp), {"truc": "loc_dai", "hp": round(hp), "lp": round(lp)}
    from v6.phone import channels
    cfgs = [c for c in channels.CONFIGS if c not in EVAL_CFG]
    cfg = str(rng.choice(cfgs))
    y, _ = channels.apply(x, cfg, int(rng.integers(2 ** 31)))
    return y.astype(np.float32), {"truc": "kenh", "gia_tri": cfg}


def lam_loc(e: dict, root: str) -> list:
    x, out = doc(e), []
    for cfg, (kind, fc) in LOC.items():
        rid = f"p4dl_{cfg}_{e['id']}"
        sf.write(os.path.join(root, e["kind"], rid + ".wav"), loc(x, kind, fc), SR, subtype="PCM_16")
        out.append(rec(e, rid, "p4_dieukien_loc", {"truc": "loc", "gia_tri": cfg, "bac": 8, "pha": 0}))
    return out


def lam_hoc(e: dict, root: str, bank: list) -> list:
    rng = np.random.default_rng(zlib.crc32(e["id"].encode()))
    x, out = doc(e), []
    for kind in ("rv", str(rng.choice(["kn", "lp"]))):
        try:
            y, cond = aug_mot(x, kind, rng, bank)
        except Exception as ex:                                            # kenh loi -> bo ban do
            out.append({"loi": f"{e['id']} {kind}: {type(ex).__name__}"})
            continue
        rid = f"p4hb_{kind}_{e['id']}"
        sf.write(os.path.join(root, e["kind"], rid + ".wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
        out.append(rec(e, rid, "p4_hoc_bien", cond))
    return out


def lam_csm(k: int, a: dict, b: dict, root: str, bank: list) -> list:
    rng = np.random.default_rng(k)
    xa, xb = doc(a), doc(b)
    pa = [t for t in diem_lang(xa) if t >= 2.0]
    pb = [t for t in diem_lang(xb) if t <= len(xb) / SR - 2.0]
    if not pa or not pb:
        return []
    ta, tb = float(rng.choice(pa)), float(rng.choice(pb))
    sa, sb = xa[: int(ta * SR)], xb[int(tb * SR):]
    if (len(sa) + len(sb)) / SR > 16:
        sb = sb[: int((16 - len(sa) / SR) * SR)]
    if len(sb) < 2 * SR:
        return []
    sb = sb * (np.sqrt(np.mean(sa ** 2)) / (np.sqrt(np.mean(sb ** 2)) + 1e-9)) * float(10 ** (rng.uniform(-2, 2) / 20))
    fade = float(rng.choice([0.0, 5.0, 10.0, 20.0, 30.0]))
    y, j = noi(sa, sb, fade)
    cond = {"truc": "csm", "a": a["id"], "b": b["id"], "fade_ms": fade}
    if rng.random() < 0.5:
        try:
            y, c2 = aug_mot(y, str(rng.choice(["rv", "kn", "lp"])), rng, bank)
            cond["aug"] = c2
        except Exception:
            pass
    rid = f"p4hb_csm_{k:05d}"
    sf.write(os.path.join(root, "noi_csm", rid + ".wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
    m = {k2: v for k2, v in a["meta"].items() if k2 not in ("k1", "cond", "edits", "level1", "level2")}
    m.update(level1=["03_ghep_chen"], level2=["03_ghep_giong_that"], source_edit="may",
             edits=[{"level2": "03_ghep_giong_that", "sub": "noi_csm", "op": "noi", "kind": "segment", "start": round(j, 4), "end": round(j, 4),
                     "joint": round(j, 4), "fade_ms": fade, "donor_file": b["id"], "donor_where": "khac_ban_ghi"}])
    r = rec(a, rid, "p4_hoc_bien_csm", cond, m)
    r.update(kind="noi_csm", wav=f"../v6/p4_hoc_bien_csm/noi_csm/{rid}.wav")
    return [r]


def ghi(bo: str, recs: list, loi: list, mota: str) -> None:
    root = os.path.join(C.BASE, "data_labels", "v6", bo)
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(f"# {bo} (P4 25/10, CONTEXT §19)\n\n{mota}\n\n{len(recs)} ban ghi; loi bo qua: {len(loi)} {loi[:5]}\n")
    print(f"{bo}: {len(recs)} ban ghi, loi {len(loi)} -> {root}/manifest.json", flush=True)


def main() -> None:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("che_do", choices=["loc", "hoc", "csm"])
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args()
    goc = nguon_goc()
    if a.che_do == "loc":
        srcs = sorted({r["src"] for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", "p4_dieukien", "manifest.json"), encoding="utf-8"))} & set(goc))
        root = os.path.join(C.BASE, "data_labels", "v6", "p4_dieukien_loc")
        for k in {goc[s]["kind"] for s in srcs}:
            os.makedirs(os.path.join(root, k), exist_ok=True)
        res = Parallel(n_jobs=a.jobs, batch_size=8, verbose=2)(delayed(lam_loc)(goc[s], root) for s in srcs)
        ghi("p4_dieukien_loc", [r for rr in res for r in rr], [], f"BO CHAM: {len(srcs)} nguon cua p4_dieukien x {list(LOC)} (Butterworth bac 8, sosfiltfilt pha 0). Kiem H0 «mo hinh bat vet noi».")
        return
    bank = ngan_hang(jobs=a.jobs)
    if a.che_do == "hoc":
        root = os.path.join(C.BASE, "data_labels", "v6", "p4_hoc_bien")
        for k in {e["kind"] for e in goc.values()}:
            os.makedirs(os.path.join(root, k), exist_ok=True)
        res = Parallel(n_jobs=a.jobs, batch_size=8, verbose=2)(delayed(lam_hoc)(e, root, bank) for e in goc.values())
        ghi("p4_hoc_bien", [r for rr in res for r in rr if "id" in r], [r["loi"] for rr in res for r in rr if "loi" in r],
            f"TAP HOC (khong cham): {len(goc)} tep goc natvi / naten x 2 ban (rv: RIR ngau nhien {len(bank)} phong RT60 0,2-1,0 s, khac 3 RIR bo cham; "
            f"kn: kenh v6.phone.channels ngau nhien BO {sorted(EVAL_CFG)}; lp: HPF 50-250 Hz + LPF 3,4-7,5 kHz).")
        return
    root = os.path.join(C.BASE, "data_labels", "v6", "p4_hoc_bien_csm")
    os.makedirs(os.path.join(root, "noi_csm"), exist_ok=True)
    that = [e for e in goc.values() if e["kind"] == "nguyen_ban"]
    by = {}
    for e in that:
        by.setdefault((e["meta"]["lang"][:2], C.D.person_fold(e["meta"])), []).append(e)
    rng = np.random.default_rng(7)
    pairs = []
    for k in range(a.n):
        e = that[int(rng.integers(len(that)))]
        pool = [x for x in by[(e["meta"]["lang"][:2], C.D.person_fold(e["meta"]))] if x["id"] != e["id"]]
        pairs.append((k, e, pool[int(rng.integers(len(pool)))]))
    res = Parallel(n_jobs=a.jobs, batch_size=8, verbose=2)(delayed(lam_csm)(k, x, y, root, bank) for k, x, y in pairs)
    ghi("p4_hoc_bien_csm", [r for rr in res for r in rr], [], f"TAP HOC (khong cham): noi 2 tep that cung ngon ngu cung fold tai khoang lang, crossfade 0-30 ms, p 0,5 them rv / kn / lp; {a.n} cap thu.")


def selftest() -> None:
    t = np.arange(SR * 2) / SR
    x = (0.3 * np.sin(2 * np.pi * 40 * t) + 0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    y = loc(x, "highpass", 100.0)
    lo = lambda s: np.abs(np.fft.rfft(s))[40 * 2]                       # noqa: E731  bin 40 Hz (do phan giai 0,5 Hz)
    assert lo(y) < 0.01 * lo(x) and abs(len(y) - len(x)) == 0
    assert np.argmax(np.correlate(y[SR // 2:SR // 2 + 400], x[SR // 2:SR // 2 + 400], "full")) in range(390, 410)   # khong tre
    a, b = np.ones(1000, np.float32), np.zeros(1000, np.float32)
    z, j = noi(a, b, 10.0)
    assert len(z) == 2000 - 160 and abs(j - (1000 - 80) / SR) < 1e-6 and z[0] == 1 and z[-1] == 0
    z0, j0 = noi(a, b, 0.0)
    assert len(z0) == 2000 and abs(j0 - 1000 / SR) < 1e-9
    sp = np.concatenate([np.random.default_rng(0).normal(0, 0.3, SR).astype(np.float32), np.zeros(SR // 2, np.float32), np.random.default_rng(1).normal(0, 0.3, SR).astype(np.float32)])
    pl = diem_lang(sp)
    assert any(1.0 < p < 1.5 for p in pl), pl
    h = np.zeros(800, np.float32); h[0] = 1; h[400] = 0.5
    v = vang_rir(x, h / np.sqrt((h ** 2).sum()))
    assert len(v) == len(x) and abs(np.sqrt(np.mean(v ** 2)) - np.sqrt(np.mean(x ** 2))) < 1e-3
    print("sinh_hoc_bien selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
