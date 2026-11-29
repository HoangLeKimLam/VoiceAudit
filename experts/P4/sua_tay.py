# -*- coding: utf-8 -*-
"""P4 - chuyen ket qua SUA TAY (Audacity: wav da sua + nhan .txt) sang manifest H1 bo data_labels/v6/p4_suatay (huong dan: lanes/P4/HUONG_DAN_SUA_TAY.md).
Ten tep: <goc>_<ma_nguoi>_<kieu>.wav ; nhan Audacity "start\\tend\\tchu": xoa|<loi xoa> (diem) · thay|<cu>|<moi>|<nguon> · chen|<moi>|<nguon> (vung).
  python -m experts.P4.sua_tay <thu_muc_da_sua> --goc-manifest data_labels/v6/natvi/manifest.json [--nguoi n07] [--cong-cu Audacity]
  python -m experts.P4.sua_tay selftest"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SET = os.path.join(BASE, "data_labels", "v6", "p4_suatay")
OPS = {"xoa": ("xoa_loi", "cat_bo"), "thay": ("ghep_thay", "thay_that"), "chen": ("ghep_chen", "chen_that")}


def parse_label(line: str) -> dict:
    """mot dong nhan Audacity -> dong edits H2 (ham thuan)."""
    a, b, txt = line.rstrip("\n").split("\t", 2)
    a, b = float(a), float(b)
    f = txt.split("|")
    k = f[0].strip().lower()
    if k not in OPS:
        raise ValueError(f"nhan '{txt}': kieu phai la xoa / thay / chen")
    op, sub = OPS[k]
    e = {"level2": "03_ghep_giong_that", "kind": "segment", "op": op, "sub": sub, "nguoi_sua": None, "tool": None}
    if k == "xoa":
        j = (a + b) / 2
        e.update(start=round(max(0.0, j - 0.25), 4), end=round(j + 0.25, 4), joint=round(j, 4), deleted=f[1] if len(f) > 1 else "")
    else:
        if not (0.1 <= b - a <= 5.0 + 1e-6):
            raise ValueError(f"nhan '{txt}': doan dan {b - a:.2f} s ngoai 0,1-5 s")
        e.update(start=round(a, 4), end=round(b, 4))
        if k == "thay":
            e.update(removed=f[1] if len(f) > 1 else "", inserted=f[2] if len(f) > 2 else "", donor_file=f[3] if len(f) > 3 else "cung_tep")
        else:
            e.update(inserted=f[1] if len(f) > 1 else "", donor_file=f[2] if len(f) > 2 else "cung_tep")
    return e


def record(wav_name: str, labels: list, goc: dict, nguoi: str, tool: str, bo: str = "p4_suatay", nguon_sua: str = "tay") -> dict:
    stem = os.path.splitext(wav_name)[0]
    src, ma, kieu = stem.rsplit("_", 2)
    if src not in goc:
        raise KeyError(f"{wav_name}: khong thay tep goc '{src}' trong manifest goc")
    m0 = goc[src]["meta"]
    edits = [parse_label(l) for l in labels if l.strip()]
    for e in edits:
        e.update(nguoi_sua=f"ngoai_nhom_{ma or nguoi}" if nguon_sua == "tay" else (nguoi or ma), tool=tool)
        if e["donor_file"] == "cung_tep" if "donor_file" in e else False:
            e["donor_file"] = src
    kind = OPS[kieu][0] if kieu in OPS else edits[0]["op"]
    rid = f"p4x_tay_{src}_{ma}_{kieu}" if bo == "p4_suatay" else f"{bo}_{src}_{ma}_{kieu}"
    return {"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{bo}/{kind}/{rid}.wav",
            "meta": {"lang": m0.get("lang"), "source": m0.get("source"), "person": m0.get("person"), "speaker": m0.get("speaker"),
                     "host_file": src, "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "source_edit": nguon_sua, "edits": edits}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("thu_muc")
    ap.add_argument("--goc-manifest", nargs="+", required=True)
    ap.add_argument("--nguoi", default="")
    ap.add_argument("--cong-cu", default="Audacity")
    ap.add_argument("--bo", default="p4_suatay", help="ten bo (mac dinh p4_suatay = nguoi ngoai nhom)")
    ap.add_argument("--nguon-sua", dest="nguon_sua", default="tay", help="meta.source_edit (tay = nguoi ngoai nhom)")
    a = ap.parse_args()
    SET = os.path.join(BASE, "data_labels", "v6", a.bo)
    goc = {e["id"]: e for p in a.goc_manifest for e in json.load(open(p, encoding="utf-8"))}
    mp = os.path.join(SET, "manifest.json")
    old = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else []
    have = {r["id"] for r in old}
    new = []
    for w in sorted(f for f in os.listdir(a.thu_muc) if f.lower().endswith(".wav")):
        lab = os.path.join(a.thu_muc, os.path.splitext(w)[0] + ".txt")
        if not os.path.exists(lab):
            print("BO (khong co nhan):", w)
            continue
        r = record(w, open(lab, encoding="utf-8").readlines(), goc, a.nguoi, a.cong_cu, a.bo, a.nguon_sua)
        if r["id"] in have:
            continue
        dst = os.path.join(SET, r["kind"], r["id"] + ".wav")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(a.thu_muc, w), dst)
        new.append(r)
    os.makedirs(SET, exist_ok=True)
    json.dump(old + new, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"+{len(new)} ca -> {mp} (tong {len(old) + len(new)}). Tiep: python -m v6.data.kiem_bo {mp} --moi")


def selftest() -> None:
    e = parse_label("2.30\t2.30\txoa|ngày mai\n")
    assert e["op"] == "xoa_loi" and e["sub"] == "cat_bo" and e["joint"] == 2.3 and e["deleted"] == "ngày mai"
    e = parse_label("1.0\t1.8\tthay|cũ|mới|vox_0001")
    assert e["sub"] == "thay_that" and e["donor_file"] == "vox_0001" and e["end"] == 1.8
    try:
        parse_label("1.0\t7.0\tchen|dài quá")
        raise AssertionError
    except ValueError:
        pass
    goc = {"g1": {"meta": {"lang": "vi", "source": "vox", "person": "vox:a", "speaker": "vox:a"}}}
    r = record("g1_n07_chen.wav", ["1.0\t1.5\tchen|thêm|cung_tep\n"], goc, "", "Audacity")
    assert r["id"] == "p4x_tay_g1_n07_chen" and r["meta"]["source_edit"] == "tay" and r["meta"]["edits"][0]["donor_file"] == "g1"
    assert r["meta"]["person"] == "vox:a" and r["meta"]["edits"][0]["nguoi_sua"] == "ngoai_nhom_n07"
    print("sua_tay selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
