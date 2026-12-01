# -*- coding: utf-8 -*-
"""P5 · XU LY SAU KHI SINH (P0 thu 26/11 muc 6.5) + MAU AM DOI CHUNG cho moi xu ly — chan duong tat 'da qua xu ly = may'.
Hai nhom, ghi vao data_labels/v6/p5_xu_ly/:
 1. KENH (kind <kind goc>__<cfg>): mot bien the kenh ngau nhien cho moi tep (seed theo id) qua v6.phone.channels.apply:
    app_zalo_tin_nhan / app_whatsapp_telegram / app_goi_ghi_lai / mp3_32 / aac_32 / opus_16 / opus_24
    (VoLTE can AMR-WB, ffmpeg may chu khong co). Nhan GIU NGUYEN nhan tep goc (qua ung dung = 01, DU_LIEU 2.1).
    Nguon: MOI tep ttsmulti_vi / ttsmulti_en (ke ca heldout: chi cham) + p5_ghep_that_doi + mau p5_vivos_that / p5_libri_that.
 2. THAT MAC AO CA TEP (kind that_mac_ao_<muc>): loi THAT qua dung cac buoc mac ao cua may_ca_file (splice.build_whole):
    ky = khop LTAS + loc bang thong + vang theo RT60 + room tone ca tep + am luong +-1 dB (moi truong lay tu ban ghi KHAC
    cua cung nguoi); trung_binh = khoang lang thay bang room tone ban ghi khac; vung = khoang lang ve 0 so.
    Nhan 01 (dieu kien ghi mo phong, khong doi loi) + meta.mo_phong_dieu_kien, meta.chi_P5_hoc = True.
  OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python experts/P5/du_lieu/xu_ly_sau.py [--n-that 500] [--n-mac 150]"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
from v6 import common as C  # noqa: E402
from v6.phone import channels as CH  # noqa: E402
from v6.tts_multi import qa as Q  # noqa: E402
from v6.tts_multi import splice as S  # noqa: E402

V6 = os.path.join(BASE, "data_labels", "v6")
OUT = os.path.join(V6, "p5_xu_ly")
POOL = ["app_zalo_tin_nhan", "app_whatsapp_telegram", "app_goi_ghi_lai", "mp3_32", "aac_32", "opus_16", "opus_24"]
SR = S.SR


def load(s: str) -> list[dict]:
    return json.load(open(os.path.join(V6, s, "manifest.json"), encoding="utf-8"))


def wav_of(e: dict) -> str:
    return os.path.normpath(os.path.join(C.V4, e["wav"]))


def write(kind: str, rid: str, w: np.ndarray) -> str:
    d = os.path.join(OUT, kind)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, rid + ".wav")
    pk = float(np.abs(w).max()) if len(w) else 0.0
    S.write_pcm16(p, w / pk * 0.97 if pk > 0.97 else w)
    return C.rel_v4(p)


def gaps_of(y: np.ndarray) -> list[tuple[int, int]]:
    b = Q.energy_bursts(np.asarray(y, np.float32))
    g = [(0.0, b[0][0])] + [(x[1], z[0]) for x, z in zip(b, b[1:])] + [(b[-1][1], len(y) / SR)] if b else []
    return [(int(a * SR), int(c * SR)) for a, c in g if c - a >= 0.12]


def mac_ao(y: np.ndarray, r: np.ndarray, tier: str, rng: random.Random) -> tuple[np.ndarray, list, dict]:
    """Loi that y mac ao theo muc, moi truong tu ban ghi khac r cua cung nguoi (doi chung cua splice.build_whole)."""
    y = np.asarray(y, float)
    tricks, info = [], {}
    if tier == "ky":
        env = S.host_env(r)
        y, info["eq_db_mean"] = S.ltas_match(y, r)
        if env["bw"] < S.BW_FULL:
            y = S.lowpass(y, env["bw"])
            tricks.append(f"loc_bang_thong_{env['bw'] / 1000:.1f}k")
        y = S.reverb(y, env["rt60"], rng.randrange(2 ** 31), env["wet"])
        y = y * S.voiced_rms(r) / (S.voiced_rms(y) + 1e-9)
        bed, src = S.room_tone(r, None, len(y), rng)
        off = float(np.clip(rng.gauss(0, 0.5), -1, 1))
        y = (y + bed) * 10 ** (off / 20)
        tricks += ["khop_ltas", "vang_theo_rt60", "khop_am_luong", "room_tone_ca_tep", "am_luong_1dB"]
        info.update(rt60=round(env["rt60"], 3), bw_hz=round(env["bw"]), noise_src=src, loud_off_db=round(off, 2))
    else:
        y = y.copy()
        for a, b in gaps_of(y):
            y[a:b] = S.room_tone(r, None, b - a, rng)[0] if tier == "trung_binh" else 0.0
        tricks.append("room_tone_khoang_lang" if tier == "trung_binh" else "lang_so_0")
    return y, tricks, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-that", type=int, default=500, help="so tep that moi bo (VIVOS / Libri) qua kenh")
    ap.add_argument("--n-mac", type=int, default=150, help="so tep that moi bo x moi muc mac ao")
    a = ap.parse_args()
    rng0 = random.Random(0)
    man = []
    # ---- 1. kenh ----
    src = load("ttsmulti_vi") + load("ttsmulti_en") + load("p5_ghep_that_doi")
    for s in ("p5_vivos_that", "p5_libri_that"):
        M = load(s)
        src += rng0.sample(M, min(a.n_that, len(M)))
    for k, e in enumerate(src):
        cfg = random.Random(f"p5xl|{e['id']}").choice(POOL)
        y = Q.load16(wav_of(e)).astype(np.float32)
        z, cm = CH.apply(y, cfg, seed=k)
        assert len(z) == len(y), (e["id"], cfg)
        rid = f"p5xl_{e['id']}__{cfg}"
        kind = f"{e['kind']}__{cfg}"
        m = copy.deepcopy(e["meta"])
        m.update(kenh=cfg, kenh_mo_ta=cm.get("mo_ta"), src_id=e["id"], wp="P5_xu_ly_sau")
        man.append({"id": rid, "kind": kind, "cfg": cfg, "src": e["id"], "wav": write(kind, rid, z), "meta": m})
        if (k + 1) % 300 == 0:
            print(f"  kenh {k + 1}/{len(src)}", flush=True)
    # ---- 2. that mac ao ca tep ----
    for s in ("p5_vivos_that", "p5_libri_that"):
        M = load(s)
        by = defaultdict(list)
        for e in M:
            by[e["meta"]["person"]].append(e)
        pick = rng0.sample([e for e in M if len(by[e["meta"]["person"]]) >= 2], min(3 * a.n_mac, len(M)))
        for j, e in enumerate(pick):
            tier = ("ky", "trung_binh", "vung")[j % 3]
            rng = random.Random(f"p5xm|{e['id']}|{tier}")
            other = rng.choice([x for x in by[e["meta"]["person"]] if x["id"] != e["id"]])
            y = Q.load16(wav_of(e)).astype(float)
            r = Q.load16(wav_of(other)).astype(float)
            z, tricks, info = mac_ao(y, r, tier, rng)
            rid = f"p5xm_{e['id']}_{tier}"
            kind = f"that_mac_ao_{tier}"
            m = copy.deepcopy(e["meta"])
            m.update(muc_che_giau=tier, thu_thuat=tricks, mo_phong_dieu_kien={"moi_truong_tu": other["id"], **info},
                     chi_P5_hoc=True, src_id=e["id"], wp="P5_doi_chung_ca_tep")
            man.append({"id": rid, "kind": kind, "cfg": "goc", "src": e["id"], "wav": write(kind, rid, z), "meta": m})
        print(f"  mac ao {s}: {len(pick)}", flush=True)
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fo:
        json.dump(man, fo, ensure_ascii=False, indent=0)
    c = defaultdict(int)
    for x in man:
        c[x["kind"].split("__")[-1] if "__" in x["kind"] else x["kind"]] += 1
    print(f"{len(man)} tep -> {OUT}", dict(c))


if __name__ == "__main__":
    main()
