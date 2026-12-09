# -*- coding: utf-8 -*-
"""Sinh bo `p3giong` — DOI GIONG bang dich cao do tren tep THAT (lanes/PHU_DU_LIEU_5_LANE.md muc 6 "Doi giong", BAO_CAO_2211 muc 4 buoc 2).

Nguon: tep that goc natvi / naten co .wav (giu person / speaker / source -> cung fold); chon bang sinh_doi_chung_nen.pick_sources (seed khac).
Moi ban goc S: 2 bien the ca tep + 2 bien the mot doan + 1 doi chung doi toc do.
  Muc dich: 1 / 1,5 nua cung (DUOI nguong -> 01, edits_khong_tinh) va 2 / 2,5 / 3 / 4 nua cung (02), dau +/-.
  Cong cu DA THAY: ffmpeg rubberband (formant giu / doi), pedalboard PitchShift, PSOLA (praat-parselmouth), Signalsmith (python-stretch),
                   WORLD (pyworld, chay .venv py3.13 — world_batch.py).
  GIU KIN (meta.giu_kin = true, khong dung khi hoc): ffmpeg asetrate + atempo (lay mau lai + sua nhip), phase vocoder tu viet (scipy).
  Mot doan: 1-2 doan 0,4-8 s, chuyen tiep cung / vua (bien o khoang lang) / mem (sinh_doi_chung_nen.choose_segments, splice).
  Doi toc do (kind doi_toc_do, ffmpeg asetrate — doi ca nhip lan cao do): 5-12 % -> 01 (P2: «toc do lech 5-12 % van la 01»);
       13-20 % (~2,1-3,2 nua cung) -> tam_loai (tai lieu chua chot nhan: «co the bi bao la doi giong ca tep»), khong dung de hoc.
  Dieu kien SAU khi sua (PHU_DU_LIEU muc 1.5): 35 % them on 15-25 dB, 15 % them vang 0,3-0,8 s.
QC (khong loc ngam): f0_do_st = trung vi 12 log2(f0_ra / f0_vao) tren khung huu thanh (YIN, feats.yin) trong vung sua; shift_ok = |do - dat| <= 0,5.
Ra: data_labels/v6/p3giong/manifest.json + <kind>/<id>.wav.
CLI: python experts/P3/sinh/sinh_doi_giong.py [--n-src 200] [--jobs 12] [--seed 1] [--thu N]   ·   selftest"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "p3_v2"))
import numpy as np  # noqa: E402

import sinh_doi_chung_nen as G  # noqa: E402

SR = 16000
PREFIX = "v6p3giong"
SEEN = ("rubberband", "pedalboard", "psola", "signalsmith", "world")
HELD = ("asetrate", "pv")
TOOL = {"rubberband": "ffmpeg rubberband", "pedalboard": "pedalboard PitchShift", "psola": "PSOLA (parselmouth)",
        "signalsmith": "python-stretch (Signalsmith)", "world": "WORLD (pyworld)", "asetrate": "ffmpeg asetrate+atempo",
        "pv": "phase vocoder tu viet (scipy)"}
LOW, HIGH = (1.0, 1.5), (2.0, 2.5, 3.0, 4.0)


# ---------------- ham thuan ----------------
def pv_shift(x: np.ndarray, st: float, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    """Dich cao do bang phase vocoder (keo dan thoi gian r roi lay mau lai ve do dai cu) (ham thuan)."""
    from scipy.signal import istft, resample, stft
    r = 2 ** (st / 12)
    _, _, Z = stft(x, nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=True)
    steps = np.arange(0, Z.shape[1] - 1, 1 / r)
    omega = 2 * np.pi * hop * np.arange(Z.shape[0]) / n_fft
    phase = np.angle(Z[:, 0])
    out = np.zeros((Z.shape[0], len(steps)), complex)
    for k, s in enumerate(steps):
        i = int(s)
        frac = s - i
        mag = (1 - frac) * np.abs(Z[:, i]) + frac * np.abs(Z[:, i + 1])
        out[:, k] = mag * np.exp(1j * phase)
        dphi = np.angle(Z[:, i + 1]) - np.angle(Z[:, i]) - omega
        dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
        phase += omega + dphi
    _, y = istft(out, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
    return resample(y, len(x)).astype(np.float32)


def f0_shift_measured(a: np.ndarray, b: np.ndarray, segs: list | None = None) -> float | None:
    """Trung vi do lech cao do (nua cung) b so voi a tren khung huu thanh ca hai (ham thuan)."""
    from feats import n_frames, yin
    T = n_frames(min(len(a), len(b)))
    fa, _ = yin(a.astype(np.float64), T)
    fb, _ = yin(b.astype(np.float64), T)
    m = (fa > 0) & (fb > 0)
    if segs:
        w = np.zeros(T, bool)
        for s, e in segs:
            w[int(s / 0.02):int(e / 0.02)] = True
        m &= w
    if m.sum() < 5:
        return None
    return float(np.median(12 * np.log2(fb[m] / fa[m])))


def plan(rng: np.random.Generator) -> list:
    """Danh sach bien the cho mot ban goc: [(pham vi, cong cu, muc dich)] + doi toc do (ham thuan)."""
    sg = lambda: float(rng.choice([-1, 1]))                                   # noqa: E731
    out = [("ca_tep", str(rng.choice(SEEN)), sg() * float(rng.choice(HIGH)))]
    u = rng.random()
    out.append(("ca_tep", str(rng.choice(SEEN)), sg() * float(rng.choice(LOW))) if u < 0.3 else
               ("ca_tep", str(rng.choice(HELD)), sg() * float(rng.choice(HIGH))) if u < 0.5 else
               ("ca_tep", str(rng.choice(SEEN)), sg() * float(rng.choice(HIGH))))
    out.append(("doan", str(rng.choice(SEEN)), sg() * float(rng.choice(HIGH))))
    u = rng.random()
    out.append(("doan", str(rng.choice(SEEN)), sg() * float(rng.choice(LOW))) if u < 0.3 else
               ("doan", str(rng.choice(HELD)), sg() * float(rng.choice(HIGH))) if u < 0.5 else
               ("doan", str(rng.choice(SEEN)), sg() * float(rng.choice(HIGH))))
    pct = float(rng.uniform(5, 12)) if rng.random() < 0.6 else float(rng.uniform(13, 20))
    out.append(("toc_do", "asetrate_tocdo", sg() * pct))
    return out


# ---------------- cong cu ----------------
def apply_shift(tool: str, x: np.ndarray, st: float, rng: np.random.Generator, world_path: str | None = None) -> tuple:
    r = 2 ** (st / 12)
    if tool == "rubberband":
        fm = str(rng.choice(["preserved", "shifted"]))
        return G.ffmpeg_af(x, f"rubberband=pitch={r:.6f}:formant={fm}"), {"formant": fm}
    if tool == "pedalboard":
        from pedalboard import Pedalboard, PitchShift
        return G.align(Pedalboard([PitchShift(semitones=st)])(x[None, :].astype(np.float32), SR)[0], x), {}
    if tool == "psola":
        import parselmouth
        from parselmouth.praat import call
        snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=SR)
        man = call(snd, "To Manipulation", 0.01, 60, 500)
        pt = call(man, "Extract pitch tier")
        call(pt, "Multiply frequencies", snd.xmin, snd.xmax, r)
        call([pt, man], "Replace pitch tier")
        y = call(man, "Get resynthesis (overlap-add)").values[0]
        return G.align(y.astype(np.float32), x), {"pitch_floor": 60, "pitch_ceiling": 500}
    if tool == "signalsmith":
        from python_stretch.Signalsmith import Stretch
        s = Stretch()
        cheap = bool(rng.random() < 0.5)
        s.preset(1, SR, cheap)
        s.setTransposeSemitones(st)
        return G.align(s.process(x[None, :].astype(np.float32))[0], x), {"cheaper": cheap}
    if tool == "world":
        return G.read_wav(world_path), {}
    if tool == "asetrate":
        return G.ffmpeg_af(x, f"asetrate={SR * r:.3f},aresample={SR},atempo={1 / r:.6f}"), {}
    if tool == "pv":
        return G.align(pv_shift(x, st), x), {"n_fft": 1024, "hop": 256}
    raise ValueError(tool)


def condition(y: np.ndarray, rng: np.random.Generator) -> tuple:
    dk = {}
    if rng.random() < 0.15:
        rt = round(float(rng.uniform(0.3, 0.8)), 2)
        y = G.reverb(y, rt, rng)
        dk["rt60_s"] = rt
    if rng.random() < 0.35:
        snr = float(rng.choice([15, 20, 25]))
        y = G.add_noise(y, G.colored_noise(len(y), float(rng.choice([0.0, 1.0, 2.0])), rng), snr)
        dk["snr_db"] = snr
    pk = float(np.abs(y).max())
    return (y * (0.95 / pk) if pk > 0.95 else y).astype(np.float32), dk


def make(task: tuple) -> list:
    i, p, meta, seed, items, out, work = task
    rng = np.random.default_rng(seed)
    x = G.read_wav(p)
    dur = len(x) / SR
    recs, bo_qua = [], []
    e_db = G.frame_db(x)
    for n, (sc, tool, val) in enumerate(items):
        try:
            if sc == "toc_do":
                k = 1 + val / 100
                y = G.ffmpeg_af(x, f"asetrate={SR * k:.3f},aresample={SR}")
                y = y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
                y, dk = condition(y, rng)
                rid = f"{PREFIX}_td{n}_{i}"
                e = {"level2": "02_giong_toan_cuc", "kind": "global", "op": "doi_toc_do", "tool": "ffmpeg asetrate", "toc_do_pct": round(val, 2),
                     "f0_shift_st": round(12 * np.log2(k), 3)}
                extra = {"tao_boi": "P3 sinh_doi_giong v1"}
                if abs(val) <= 12:
                    e["ly_do"] = "doi toc do 5-12 % van la 01 (PHU_DU_LIEU muc 5)"
                else:
                    extra.update({"tam_loai": True, "ly_do_tam_loai": "doi toc do > 12 % (~2 nua cung): tai lieu chua chot 01 / 02"})
                G.write_wav(os.path.join(out, "doi_toc_do", rid + ".wav"), y)
                recs.append(G.record(rid, "doi_toc_do", meta, i, i, [], [e], dk, extra, bo="p3giong"))
                continue
            wp = os.path.join(work, f"{i}_world_{val:+.1f}.wav") if tool == "world" else None
            P, prm = apply_shift(tool, x, val, rng, wp)
            kind = "giong_toan_cuc" if sc == "ca_tep" else "giong_cuc_bo"
            if sc == "ca_tep":
                y, segs = P, None
            else:
                style = str(rng.choice(["cung", "vua", "mem"], p=[0.3, 0.4, 0.3]))
                fade = 5.0 if style == "cung" else float(rng.uniform(20, 40)) if style == "vua" else float(rng.uniform(60, 120))
                segs = G.choose_segments(dur, rng, e_db, snap=style != "cung")
                if not segs:
                    continue
                y = G.splice(x, P, segs, fade)
            meas = f0_shift_measured(x, y, segs)
            y, dk = condition(y, rng)
            held = tool in HELD
            base = {"op": "doi_giong", "tool": TOOL[tool], "tool_group": tool, "f0_shift_st": val, **prm, "giu_kin": held,
                    "f0_do_st": None if meas is None else round(meas, 2), "shift_ok": None if meas is None else bool(abs(meas - val) <= 0.5)}
            if sc == "ca_tep":
                es = [{"level2": "02_giong_toan_cuc", "kind": "global", **base}]
                extra = {}
            else:
                es = [{"level2": "02_giong_cuc_bo", "kind": "segment", "start": a, "end": b, "fade_ms": round(fade, 1), **base} for a, b in segs]
                extra = {"muc_che_giau": {"cung": "vung", "vua": None, "mem": "ky"}[style],
                         "thu_thuat": [f"chuyen_tiep_{int(fade)}ms"] + ([] if style == "cung" else ["bien_o_khoang_lang"])}
                extra = {k: v for k, v in extra.items() if v is not None}
            extra["tao_boi"] = "P3 sinh_doi_giong v1"
            rid = f"{PREFIX}_{'t' if sc == 'ca_tep' else 'c'}{n}{tool}_{i}"
            G.write_wav(os.path.join(out, kind, rid + ".wav"), y)
            if abs(val) < 2:
                for e in es:
                    e["ly_do"] = "dich cao do < 2 nua cung khong phai thao tac (lanes/P3/DU_LIEU.md muc 2) -> 01"
                recs.append(G.record(rid, kind, meta, i, i, [], es, dk, extra, bo="p3giong"))
            else:
                recs.append(G.record(rid, kind, meta, i, i, es, [], dk, extra, bo="p3giong"))
        except Exception as ex:                                                  # noqa: BLE001
            bo_qua.append(f"{sc}/{tool}/{val}: {ex!r}"[:300])
    if bo_qua and recs:
        recs[0]["meta"]["bien_the_bo_qua_cung_goc"] = bo_qua
    return recs


def _make(t):
    try:
        return make(t)
    except Exception as ex:                                                      # noqa: BLE001
        return {"_loi": f"{t[0]}: {ex!r}"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-src", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--thu", type=int, default=0)
    a = ap.parse_args()
    from multiprocessing import Pool
    t0 = time.time()
    out = os.path.join(BASE, "data_labels", "v6", "p3giong" + ("_thu" if a.thu else ""))
    work = os.path.join(BASE, ".tmp_v6", "tmp", "p3giong_work" + ("_thu" if a.thu else ""))
    os.makedirs(work, exist_ok=True)
    src = G.pick_sources(a.thu or a.n_src, a.seed)
    if a.thu:
        src = [s for lg in ("vi", "en") for s in [x for x in src if x[2]["lang"] == lg][:a.thu]]
    tasks, wjobs = [], []
    for i, p, m, f in src:
        seed = zlib.crc32(f"g{a.seed}:{i}".encode())
        items = plan(np.random.default_rng(seed))
        wjobs += [{"in": p, "out": os.path.join(work, f"{i}_world_{v:+.1f}.wav"), "st": v} for sc, t, v in items if t == "world"]
        tasks.append((i, p, m, seed + 1, items, out, work))
    print(f"{len(tasks)} ban goc · {len(wjobs)} job WORLD · {time.time() - t0:.0f}s", flush=True)
    venv_py = os.path.join(BASE, ".venv", "Scripts", "python.exe")
    procs = []
    for k in range(min(a.jobs, max(1, len(wjobs)))):
        sh = wjobs[k::a.jobs]
        if sh:
            sp = os.path.join(work, f"world_jobs_{k}.json")
            json.dump(sh, open(sp, "w", encoding="utf-8"))
            procs.append(subprocess.Popen([venv_py, os.path.join(HERE, "world_batch.py"), sp], stdout=subprocess.DEVNULL))
    for pr in procs:
        pr.wait()
    print(f"WORLD xong · {time.time() - t0:.0f}s", flush=True)
    with Pool(a.jobs) as pool:
        res = list(pool.imap_unordered(_make, tasks, chunksize=2))
    recs = sorted([r for rs in res if isinstance(rs, list) for r in rs], key=lambda r: r["id"])
    errs = [rs["_loi"] for rs in res if isinstance(rs, dict)]
    json.dump(recs, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"xong: {len(recs)} ban ghi, {len(errs)} loi {errs[:3]} · {time.time() - t0:.0f}s -> {out}", flush=True)


def selftest() -> None:
    sr = SR
    t = np.arange(sr * 2) / sr
    x = (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    y = pv_shift(x, 3.0)
    f = np.fft.rfft(y[8000:24000])
    assert abs(np.argmax(np.abs(f)) * sr / 16000 - 150 * 2 ** 0.25) < 4
    m = f0_shift_measured(x, y)
    assert m is not None and abs(m - 3.0) < 0.3, m
    p = plan(np.random.default_rng(0))
    assert len(p) == 5 and p[-1][0] == "toc_do" and all(abs(v) >= 1 for _, _, v in p)
    print("sinh_doi_giong selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main()
