# -*- coding: utf-8 -*-
"""cao_da_dang 16/11 - «SUA ROI MOI qua dieu kien»: lay MOI ban ghi (sua + that) cua mot bo tep dai p4_dd_* (da sua, edits co moc tren tep ra)
roi ap MOT dieu kien sau khi sua, chon ngau nhien theo crc32(id):
  kn   (0,4): kenh ung dung / nen bat ky cua v6.phone.channels.CONFIGS (tru 'goc'; ma goc P0, ffmpeg tinh co libvo_amrwbenc);
  rv   (0,3): vang THAT - RIR do trong phong that (rir_that.npz: OpenSLR 28 real RIR Apache 2.0 + VOiCES room-response CC BY 4.0);
  rvkn (0,3): vang that roi qua kenh (chong dieu kien).
Moc khong doi: RIR cat tai duong truc tiep (khong tre), channels.align bu tre codec. Nhan khong doi (kenh dung khu on WebRTC muc <= 2 = 01,
quyet dinh 18). id <tien_to>_<cond>_<id goc>; meta chep tu goc + cond.
  PATH=<ffmpeg_tinh>:$PATH .venv/bin/python -X utf8 -B -m experts.P4.n1116.cao_da_dang.sinh_dk_dd --vao p4_dd_tepdai_vi --ten p4_dd_dk_vi --tien-to p4ddkv [--jobs 3]
  ... selftest"""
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
BANK = os.path.join(C.P4, "cache", "n1116_cao_da_dang", "rir_that.npz")
P = (("kn", 0.4), ("rv", 0.3), ("rvkn", 0.3))


def chon(rid: str, cfgs: list, n_rir: int) -> tuple[str, str | None, int | None, int]:
    """(dieu kien, cfg kenh, chi so RIR, seed) tat dinh theo id (ham thuan)."""
    rng = np.random.default_rng(zlib.crc32(rid.encode()))
    k = str(rng.choice([p[0] for p in P], p=[p[1] for p in P]))
    cfg = str(rng.choice(cfgs)) if "kn" in k else None
    ri = int(rng.integers(n_rir)) if "rv" in k else None
    return k, cfg, ri, int(rng.integers(2 ** 31))


def vang(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """chap RIR (cat tai duong truc tiep) -> giu do dai + muc RMS (giong sinh_hoc_bien.vang_rir) (ham thuan)."""
    from scipy.signal import fftconvolve
    y = fftconvolve(x, h)[: len(x)].astype(np.float32)
    return y * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-9))


def mot(e: dict, ten: str, tt: str, bank: dict, cfgs: list) -> dict:
    from v6.phone import channels
    k, cfg, ri, seed = chon(e["id"], cfgs, len(bank["h"]))
    x, sr = sf.read(os.path.normpath(os.path.join(C.D.V4, e["wav"])), dtype="float32")
    assert sr == SR and x.ndim == 1
    cond = {"truc": {"kn": "kenh_ung_dung", "rv": "vang_that", "rvkn": "vang_that+kenh_ung_dung"}[k], "sau_khi_sua": True}
    y = x
    if ri is not None:
        y = vang(y, bank["h"][ri])
        cond.update(rir=str(bank["ten"][ri]), rir_nguon=str(bank["nguon"][ri]), rir_phong=f"{bank['nguon'][ri]}:{bank['phong'][ri]}",
                    rir_giay_phep=str(bank["giay_phep"][ri]), rt60=None if np.isnan(bank["rt60"][ri]) else float(bank["rt60"][ri]))
    if cfg is not None:
        try:
            y, m = channels.apply(y, cfg, seed)
        except Exception as ex:  # noqa: BLE001  bo ma loi -> bo ban nay, ghi ly do
            return {"loi": f"{e['id']} {cfg}: {type(ex).__name__} {str(ex)[:80]}"}
        cond.update(kenh=cfg, mo_ta=m["mo_ta"], nguon_thong_so=m["nguon_thong_so"], ma="v6.phone.channels (P0 24/10)")
    rid = f"{tt}_{k}_{e['id']}"
    d = os.path.join(C.BASE, "data_labels", "v6", ten, e["kind"])
    os.makedirs(d, exist_ok=True)
    pk = float(np.abs(y).max())
    sf.write(os.path.join(d, rid + ".wav"), (y / pk * 0.99 if pk > 0.99 else y).astype(np.float32), SR, subtype="PCM_16")
    m = {kk: v for kk, v in e["meta"].items() if kk not in ("k1", "cond")}
    m.update(host_file=e["meta"].get("host_file"), cond=cond, src_bo=e["wav"].split("/")[2] if e["wav"].startswith("../v6/") else "scrape")
    return {"id": rid, "kind": e["kind"], "cfg": "goc", "src": e["id"], "wav": f"../v6/{ten}/{e['kind']}/{rid}.wav", "meta": m}


def main() -> None:
    from joblib import Parallel, delayed
    from v6.phone import channels
    ap = argparse.ArgumentParser()
    ap.add_argument("--vao", required=True)
    ap.add_argument("--ten", required=True)
    ap.add_argument("--tien-to", dest="tien_to", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    recs = [r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", a.vao, "manifest.json"), encoding="utf-8"))
            if not r["meta"].get("tam_loai")]
    z = np.load(BANK, allow_pickle=True)
    bank = {k: z[k] for k in z.files}
    cfgs = [c for c in channels.CONFIGS if c != "goc"]
    mp = os.path.join(C.BASE, "data_labels", "v6", a.ten, "manifest.json")
    old = {r["src"]: r for r in json.load(open(mp, encoding="utf-8"))} if os.path.exists(mp) else {}
    todo = [r for r in recs if r["id"] not in old]
    res = Parallel(n_jobs=a.jobs, batch_size=1, verbose=2)(delayed(mot)(r, a.ten, a.tien_to, bank, cfgs) for r in todo)
    out = list(old.values()) + [r for r in res if "id" in r]
    loi = [r["loi"] for r in res if "loi" in r]
    json.dump(out, open(mp, "w", encoding="utf-8"), ensure_ascii=False)
    import collections
    print(f"{len(out)} ban ghi ({len(todo)} moi) -> {mp}; dieu kien {dict(collections.Counter(r['meta']['cond']['truc'] for r in out))}; loi {len(loi)} {loi[:3]}")


def selftest() -> None:
    cfgs = ["mp3_32", "amrwb_12", "app_zalo_tin_nhan"]
    ks = [chon(f"id{i}", cfgs, 50) for i in range(2000)]
    assert ks[7] == chon("id7", cfgs, 50)
    fr = {k: sum(c[0] == k for c in ks) / len(ks) for k, _ in P}
    assert all(abs(fr[k] - p) < 0.05 for k, p in P), fr
    assert all((c[1] is not None) == ("kn" in c[0]) and (c[2] is not None) == ("rv" in c[0]) for c in ks)
    x = np.random.default_rng(0).standard_normal(SR).astype(np.float32)
    h = np.zeros(800, np.float32); h[0] = 1.0; h[400] = 0.3
    y = vang(x, h)
    assert len(y) == len(x) and np.corrcoef(y[:400], x[:400])[0, 1] > 0.99      # khong tre: dau tep trung goc
    print("sinh_dk_dd selftest dat", fr)


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
