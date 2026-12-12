# -*- coding: utf-8 -*-
"""P5 · Bo 'GIONG MAY KIEU NATVI' p5_nvk (03/12) — dung lai tu clip TTS THO co san (_work/cand), CHI CPU.
Ly do (phan_tich/so_natvi_p5.py): doan may natvi (P0, viXTTS) khac du lieu P5: dai hon (trung vi 2,3 s vs 1 s), TTS kem hon (CER 0,25 vs
0,06), KHONG khop do lon / san on / EQ (trong doan co im lang so 'sach' thap hon nen ~10 dB) -> giau XTTS thi natvi chi bat 10 % trong khi
du lieu P5 cung ho van 75-83 %. Thu: chen clip TTS tho kieu natvi vao chinh cac tep P5 (cung nguoi -> cung fold):
  moi ban ghi may_thay* / may_chen* cua ttsmulti / p5tts2 / p5tts3 (vi + en) -> thay [start, end] bang 1-3 clip tho (cung job, cung
  cong cu) noi bang im lang so 0,1-0,3 s, KHONG cat im lang dau / cuoi clip, khop do lon voi nen +U(-3, 1) dB, dan cheo 5 ms, khong EQ /
  khong on. Nhan: 03_chen_giong_may [start, start + do dai moi]; engine / role giu nguyen (giau ho van loai dung).
CHI tang cuong noi bo (meta.tang_cuong = 'kieu_natvi', khong_nop = True).
  .venv/bin/python experts/P5/du_lieu/natvi_kieu.py [--seed 303]"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

TTS = "03_chen_giong_may"
BO = ("ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en")
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
OUT = "p5_nvk"


def rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12))


def ghep_kieu_natvi(y: np.ndarray, a: int, b: int, clip: np.ndarray, gain_db: float, fade: int = 80) -> tuple[np.ndarray, int]:
    """Thay y[a:b] bang clip (khong khop gi ngoai do lon), dan cheo `fade` mau hai mep (ham thuan). Tra (tep moi, do dai clip)."""
    nen = np.r_[y[max(0, a - 32000):a], y[b:b + 32000]]
    clip = clip * 10 ** ((rms_db(nen) + gain_db - rms_db(clip)) / 20) if len(nen) else clip
    L, R = y[:a].copy(), y[b:].copy()
    c = clip.astype(np.float32).copy()
    f = min(fade, len(c) // 4, len(L), len(R)) if len(L) and len(R) else 0
    if f > 0:
        w = np.linspace(0, 1, f, dtype=np.float32)
        L[-f:] *= 1 - w; c[:f] *= w; c[-f:] *= 1 - w; R[:f] *= w
    return np.clip(np.r_[L, c, R], -0.999, 0.999).astype(np.float32), len(c)


def doc16(p: str) -> np.ndarray:
    z, sr = sf.read(p, dtype="float32")
    z = z.mean(1) if z.ndim > 1 else z
    if sr != 16000:
        from math import gcd
        g = gcd(sr, 16000); z = resample_poly(z, 16000 // g, sr // g).astype(np.float32)
    return z


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=303)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    D = os.path.join(BASE, "data_labels", "v6", OUT); os.makedirs(D, exist_ok=True)
    sys.path.insert(0, BASE)
    from v6.data import lockbox as LB
    held = LB.heldout_engines()
    M, bo_qua = [], 0
    for s in BO:
        guard = LB.Guard(set_name=s, allow_unknown_ids=True)
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            if not e["kind"].startswith(("may_thay", "may_chen")):
                continue
            if guard.why(e) or LB.heldout_role(e["meta"]) or set(LB.engines_of(e["meta"])) & held:   # 03/12: KHONG dung tap khoa / cong cu de danh
                bo_qua += 1; continue
            m = e["meta"]; x = [z for z in m["edits"] if z.get("level2") == TTS][0]
            p0 = ((x.get("qa") or {}).get("parts") or {}).get("0") or {}
            job, eng = p0.get("job_id"), x.get("engine")
            cands = sorted(glob.glob(os.path.join(BASE, "data_labels", "v6", s, "_work", "cand", str(eng), f"{job}_c*.wav")))
            if not job or not cands or x.get("start") is None:
                bo_qua += 1; continue
            y = doc16(os.path.normpath(os.path.join(V4, e["wav"])))
            st, en = int(x["start"] * 16000), int(x["end"] * 16000)
            n = rng.choice((1, 2, 2, 3))
            parts = []
            for k in range(n):
                parts.append(doc16(cands[k % len(cands)]))
                if k < n - 1:
                    parts.append(np.zeros(int(16000 * rng.uniform(0.1, 0.3)), np.float32))
            clip = np.concatenate(parts)
            T = int(16000 * rng.uniform(1.2, 3.2))            # 03/12: do dai nhu natvi (trung vi 2,3 s, IQR 1,4-2,9 s); clip tho dai 5-6 s
            if len(clip) > T:
                o = rng.randrange(0, len(clip) - T + 1) if rng.random() < 0.5 else 0
                clip = clip[o:o + T]
            z, L = ghep_kieu_natvi(y, st, en, clip, rng.uniform(-3, 1))
            i = "p5nvk_" + e["id"]
            kind = "may_nvk"
            rel = f"../v6/{OUT}/{kind}/{i}.wav"
            dst = os.path.normpath(os.path.join(V4, rel)); os.makedirs(os.path.dirname(dst), exist_ok=True)
            sf.write(dst, z, 16000)
            m2 = copy.deepcopy(m)
            ed = {k: v for k, v in x.items() if k in ("level2", "sub", "op", "engine", "role", "tts")}
            ed.update({"kind": "segment", "start": round(st / 16000, 4), "end": round((st + L) / 16000, 4), "tier": "kieu_natvi", "n_clip": n,
                       "fade_ms": 5.0})
            m2.update({"edits": [ed], "level2": [TTS], "tang_cuong": "kieu_natvi", "khong_nop": True, "nguon_ban_ghi": e["id"]})
            m2.pop("muc_che_giau", None)
            M.append({"id": i, "kind": kind, "cfg": "goc", "src": e["id"], "wav": rel, "meta": m2})
    json.dump(M, open(os.path.join(D, "manifest.json"), "w"), ensure_ascii=False)
    print(OUT, len(M), "tep · bo qua (khong co clip tho)", bo_qua)


if __name__ == "__main__":
    main()
