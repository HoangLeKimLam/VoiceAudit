# -*- coding: utf-8 -*-
"""Sinh bo `p3haikenh` — TEP HAI KENH co thao tac 02 cua P3 (lanes/PHU_DU_LIEU_5_LANE.md muc 1.6) tu cac bo P3 da sinh (p3nen, p3giong, p3vc).

Ba kieu, ghi meta.hai_kenh va edits[].ben:
  giong_het : hai kenh = cung mot tep da sua (he thong gop lam mot)                         -> ben = "ca_hai"
  hai_micro, sua MOT kenh : trai = tep da sua; phai = BAN GOC (truoc khi sua) qua "micro thu hai" (tre 5-50 ms, lech muc 1-6 dB,
                            on nen rieng 25-35 dB)                                         -> ben = "trai"
  hai_micro, sua CA HAI   : trai = tep da sua; phai = CUNG tep da sua qua "micro thu hai"       -> ben = "ca_hai"
Doi chung 01: ban goc (tep that natvi / naten) o ca ba kieu.
Nhan / moc / cong cu giu nguyen tu ban ghi nguon (them `ben`); person / fold theo nguon. Tep nguon cong cu giu kin -> giu meta.giu_kin.
Ra: data_labels/v6/p3haikenh/manifest.json + <kind>/<id>.wav (stereo 16 kHz 16 bit).
CLI: python experts/P3/sinh/sinh_hai_kenh.py [--n 30] [--seed 3]   ·   selftest"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import sinh_doi_chung_nen as G  # noqa: E402

SR = 16000
PREFIX = "v6p3haikenh"
V4 = os.path.join(BASE, "data_labels", "realistic_v4")


def second_mic(x: np.ndarray, rng: np.random.Generator) -> tuple:
    """"Micro thu hai" cung canh: tre 5-50 ms, lech muc 1-6 dB, on nen rieng 25-35 dB (ham thuan)."""
    d = int(rng.uniform(0.005, 0.05) * SR)
    g = 10 ** (-rng.uniform(1, 6) / 20)
    y = np.r_[np.zeros(d, np.float32), x[:len(x) - d]] * g
    snr = float(rng.uniform(25, 35))
    y = G.add_noise(y.astype(np.float32), G.colored_noise(len(y), float(rng.choice([0.0, 1.0])), rng), snr)
    return y.astype(np.float32), {"tre_ms": round(d / SR * 1000, 1), "lech_muc_db": round(-20 * np.log10(g), 1), "snr_kenh_phai_db": round(snr, 1)}


def write_stereo(p: str, left: np.ndarray, right: np.ndarray) -> None:
    import soundfile as sf
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = min(len(left), len(right))
    sf.write(p, np.clip(np.stack([left[:n], right[:n]], 1), -1, 1), SR, subtype="PCM_16")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30, help="so tep nguon moi (bo, ngon ngu)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(BASE, "data_labels", "v6", "p3haikenh"))
    a = ap.parse_args()
    from v6.data.kiem_bo import dung_de_hoc
    rng = np.random.default_rng(a.seed)
    goc = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            goc[e["id"]] = e
    recs = []
    kinds = ["giong_het", "hai_micro_mot", "hai_micro_hai"]
    pool = []
    for bo in ("p3nen", "p3giong", "p3vc"):
        pool += [(bo, r) for r in json.load(open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
                 if dung_de_hoc(r) and r["meta"].get("level2") and r["meta"]["goc_id"] in goc]
    for lg in ("vi", "en"):
        for op in ("02_nen_toan_cuc", "02_nen_cuc_bo", "02_giong_toan_cuc", "02_giong_cuc_bo"):    # phan tang: moi (thao tac, kieu) n / 3 tep
            ml = [(b, r) for b, r in pool if r["meta"]["lang"] == lg and r["meta"]["level2"] == [op]]
            if not ml:
                continue
            pick = [ml[k] for k in rng.choice(len(ml), min(a.n, len(ml)), replace=False)]
            for n, (bo, r) in enumerate(pick):
                kk = kinds[n % 3]
                x = G.read_wav(os.path.normpath(os.path.join(V4, r["wav"])))
                o = G.read_wav(os.path.normpath(os.path.join(V4, goc[r["meta"]["goc_id"]]["wav"])))[:len(x)]
                info = {}
                if kk == "giong_het":
                    L, R, ben = x, x, "ca_hai"
                elif kk == "hai_micro_mot":
                    R, info = second_mic(np.pad(o, (0, len(x) - len(o))), rng)
                    L, ben = x, "trai"
                else:
                    R, info = second_mic(x, rng)
                    L, ben = x, "ca_hai"
                rid = f"{PREFIX}_{kk}_{r['id'].replace('v6p3', '')}"
                q = copy.deepcopy(r)
                q.update({"id": rid, "src": r["id"], "wav": f"../v6/p3haikenh/{r['kind']}/{rid}.wav"})
                for e in q["meta"].get("edits", []) + q["meta"].get("edits_khong_tinh", []):
                    e["ben"] = ben
                q["meta"].update({"hai_kenh": "giong_het" if kk == "giong_het" else "hai_micro", "kenh_phai": info, "nguon_bo": bo,
                                  "tao_boi": "P3 sinh_hai_kenh v1"})
                write_stereo(os.path.join(a.out, r["kind"], rid + ".wav"), L, R)
                recs.append(q)
    # doi chung 01: ban goc that
    for lg, st in (("vi", "natvi"), ("en", "naten")):
        real = [e for e in goc.values() if e["cfg"] == "goc" and not e["meta"].get("level2") and e["kind"].startswith("nguyen_ban")
                and e["meta"].get("lang", lg) == lg and e["id"].startswith("v6nat" if lg == "vi" else "v6naten") and dung_de_hoc(e)
                and os.path.exists(os.path.normpath(os.path.join(V4, e["wav"]))) and e["id"] not in G.TRUNG_LAP]
        for n, k in enumerate(rng.choice(len(real), min(a.n, len(real)), replace=False)):
            e = real[k]
            kk = ("giong_het", "hai_micro")[n % 2]
            x = G.read_wav(os.path.normpath(os.path.join(V4, e["wav"])))
            R, info = (x, {}) if kk == "giong_het" else second_mic(x, rng)
            rid = f"{PREFIX}_goc_{kk}_{e['id']}"
            meta = {k: e["meta"][k] for k in ("source", "person", "speaker", "host_file", "cluster", "recording", "group") if e["meta"].get(k)}
            meta.update({"lang": lg, "level1": ["01_nguyen_ban"], "level2": [], "edits": [], "kenh": "goc", "goc_id": e["id"], "hai_kenh": kk,
                         "kenh_phai": info, "so_nguoi_noi": 1, "tao_boi": "P3 sinh_hai_kenh v1"})
            write_stereo(os.path.join(a.out, "nguyen_ban", rid + ".wav"), x, R)
            recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": e["id"], "wav": f"../v6/p3haikenh/nguyen_ban/{rid}.wav", "meta": meta})
    recs.sort(key=lambda q: q["id"])
    json.dump(recs, open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"xong: {len(recs)} ban ghi -> {a.out}")


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, SR).astype(np.float32)
    y, info = second_mic(x, rng)
    assert len(y) == len(x) and 5 <= info["tre_ms"] <= 50 and 1 <= info["lech_muc_db"] <= 6
    print("sinh_hai_kenh selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main()
