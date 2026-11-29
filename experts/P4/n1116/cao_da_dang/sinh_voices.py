# -*- coding: utf-8 -*-
"""cao_da_dang 16/11 - bo p4_dd_voices: sua (xoa / ghep thay / ghep chen) tren ban ghi PHONG THAT cua VOiCES devkit (CC BY 4.0, Lab41/SRI):
loi doc LibriSpeech phat qua loa, ghi bang 12 micro o 4 phong that (distant-16k/speech, chi nhieu 'none' va 'tele'). Phong / micro / vang / on
nen deu THAT; chinh sua ap len ban ghi da ghi (khong phat lai sau khi sua -> trong pham vi, ghi meta.goc_phat_lai_qua_loa = True de minh bach).
Moi tep chon -> 1 tep sua (thao tac xoay vong) + 1 tep that (tro thang wav goc). Moc cat = bien khoang lang VAD (mo_phong_tay.ranh_gioi).
Ghep: 1/2 doan cho tu CHINH ban ghi, 1/2 tu ban ghi KHAC cua cung nguoi noi o phong / micro khac (donor_where = khac_ban_ghi_khac_phong).
Noi kieu fade (mo_phong_tay.ghep / xoa) va khop dang song (ghep_khop / xoa_khop) xen ke.
person = libri:<speaker> (khong trung bo nao trong kho: kho chua co LibriSpeech). nhom_kenh = voices:<phong>.
  .venv/bin/python -X utf8 -B -m experts.P4.n1116.cao_da_dang.sinh_voices [--moi-nguoi 12] [--seed 0]"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np
import soundfile as sf

from experts.P4 import common as C
from experts.P4.mo_phong_tay import ghep, ghep_khop, ranh_gioi, xoa, xoa_khop

ROOT = os.path.join(C.BASE, "data", "voices_devkit", "VOiCES_devkit", "distant-16k", "speech")
PAT = re.compile(r"Lab41-SRI-VOiCES-(rm\d)-(\w+)-sp(\d+)-ch(\d+)-sg(\d+)-(mc\d+)-(\w+)-(\w+)-dg(\d+)")
OPS = (("xoa_loi", None), ("ghep_thay", True), ("ghep_chen", False))


def phan_tich(p: str) -> dict | None:
    m = PAT.search(os.path.basename(p))
    if not m:
        return None
    k = ("phong", "nhieu", "spk", "chuong", "doan", "mic", "loai_mic", "vi_tri", "goc")
    return {**dict(zip(k, m.groups())), "wav": p, "ten": os.path.basename(p)[:-4]}


def sua(x: np.ndarray, op: str, thay, khop: bool, donor: np.ndarray, rng):
    """1 cho sua -> (y, edit) hoac None (ham thuan tren mang + rng)."""
    bds = ranh_gioi(x)
    if len(bds) < 4:
        return None
    if op == "xoa_loi":
        return (xoa_khop if khop else xoa)(x, bds, rng)
    dbd = ranh_gioi(donor) if donor is not x else bds
    if len(dbd) < 2:
        return None
    return (ghep_khop if khop else ghep)(x, bds, donor, dbd, rng, thay)


def main() -> None:
    from v6.data.lockbox import Guard
    ap = argparse.ArgumentParser()
    ap.add_argument("--moi-nguoi", dest="moi_nguoi", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ten", default="p4_dd_voices")
    ap.add_argument("--tien-to", dest="tien_to", default="p4ddvo")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    fs = [d for d in (phan_tich(p) for p in sorted(glob.glob(os.path.join(ROOT, "*", "rm*", "*", "sp*", "*.wav")))) if d]
    by = collections.defaultdict(list)
    for d in fs:
        by[d["spk"]].append(d)
    g = Guard(set_name=a.ten, allow_unknown_ids=True)
    root = os.path.join(C.BASE, "data_labels", "v6", a.ten)
    recs, hong = [], 0
    for spk in sorted(by):
        ds = by[spk]
        idx = rng.permutation(len(ds))[: a.moi_nguoi]
        for j, i in enumerate(idx):
            d = ds[i]
            x, sr = sf.read(d["wav"], dtype="float32")
            if sr != 16000 or x.ndim != 1 or len(x) < 3 * sr:
                hong += 1
                continue
            kind, thay = OPS[j % 3]
            khop = (j // 3) % 2 == 1
            dn, donor = d, x
            if thay is not None and rng.random() < 0.5:
                khac = [o for o in ds if o["phong"] != d["phong"] or o["mic"] != d["mic"]]
                if khac:
                    dn = khac[int(rng.integers(len(khac)))]
                    donor = sf.read(dn["wav"], dtype="float32")[0]
            out = None
            for _ in range(5):
                out = sua(x, kind, thay, khop, donor, rng)
                if out is not None:
                    break
            if out is None:
                hong += 1
                continue
            y, e = out
            rid = f"{a.tien_to}_{kind}_{d['ten']}"
            rid_that = f"{a.tien_to}_that_{d['ten']}"
            meta = {"lang": "en", "source": "voices", "person": f"libri:{int(spk)}", "speaker": f"libri:{int(spk)}", "recording": d["ten"],
                    "host_file": d["ten"], "license": "CC-BY-4.0", "url": "s3://lab41openaudiocorpus/VOiCES_devkit.tar.gz",
                    "phong": d["phong"], "mic": d["mic"], "loai_mic": d["loai_mic"], "vi_tri_mic": d["vi_tri"], "goc_loa_do": int(d["goc"]),
                    "nhieu_nen": d["nhieu"], "goc_phat_lai_qua_loa": True, "thiet_bi": f"micro {d['loai_mic']} ({d['mic']}) trong phong {d['phong']}",
                    "ung_dung": "khong", "nhom_nguoi": f"libri:{int(spk)}", "nhom_kenh": f"voices:{d['phong']}", "tier": "phong_that",
                    "goc_chac_chan": "01_chac_chan_ban_ghi_kho"}
            if g.why({"id": rid_that, "meta": meta}) is not None:
                continue
            if kind != "xoa_loi":
                e.update(donor_file=dn["ten"], donor_where="cung_ban_ghi" if dn is d else "khac_ban_ghi_khac_phong")
            e.update(tool="p4_cao_da_dang.sinh_voices", tool_version="2026-11-16", nguoi_sua="may", noi="khop_dang_song" if khop else "fade")
            os.makedirs(os.path.join(root, kind), exist_ok=True)
            sf.write(os.path.join(root, kind, rid + ".wav"), np.clip(y, -1, 1), sr, subtype="PCM_16")
            recs.append({"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{a.ten}/{kind}/{rid}.wav",
                         "meta": {**meta, "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "source_edit": "may", "edits": [e]}})
            recs.append({"id": rid_that, "kind": "nguyen_ban", "cfg": "goc", "src": rid_that, "wav": os.path.relpath(d["wav"], C.D.V4),
                         "meta": {**meta, "level1": ["01_nguyen_ban"], "level2": [], "edits": []}})
    os.makedirs(root, exist_ok=True)
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(len(recs), "ban ghi,", len(by), "nguoi noi,", len({r["meta"]["phong"] for r in recs}), "phong; hong", hong)


def selftest() -> None:
    d = phan_tich("/x/Lab41-SRI-VOiCES-rm1-none-sp0083-ch003054-sg0005-mc01-stu-clo-dg090.wav")
    assert d["phong"] == "rm1" and d["spk"] == "0083" and d["mic"] == "mc01" and d["goc"] == "090", d
    rng = np.random.default_rng(0)
    sr = 16000
    x = np.concatenate([np.concatenate([rng.standard_normal(int(0.6 * sr)) * 0.3, np.zeros(int(0.3 * sr))]) for _ in range(8)]).astype(np.float32)
    for kind, thay in OPS:
        out = sua(x, kind, thay, False, x, rng)
        assert out is not None, kind
        y, e = out
        assert e["op"] == kind and 0 <= e["start"] < e["end"] <= len(y) / sr + 0.3, e
    print("sinh_voices selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
