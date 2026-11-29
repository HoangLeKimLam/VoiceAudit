# -*- coding: utf-8 -*-
"""BAN CHEP cua experts/P4/sinh_tep_dai.py (13/11, cao_en_dai) noi cho tep 1-10 phut + dieu khien VI TRI cho sua.
Khac ban goc: (1) nguon data/scrape/<nguon>/hosts.jsonl + wav/<file>.wav (khuc lien mach 120-595 s); (2) moi tep nguon x moi thao tac
(xoa / thay / chen) -> 2 ban sua: v0 o vi tri 'cuoi' (tep >= 330 s: cach dau > 300 s), v1 luan phien 'dau' / 'giua';
v0 noi kieu fade 10-50 ms + lech +-2 dB (mo_phong_tay.ghep / xoa, muc vua), v1 noi khop dang song (ghep_khop / xoa_khop, muc ky);
(3) moc ranh gioi tu (diem giua khe hai tu ASR) don ve khung 10 ms nang luong nho nhat trong +-80 ms; (4) them 1 ban ghi tep that / nguon.
Doan cho (ghep) lay tu CHINH tep do, cach cho dan >= 2 s (cung ban ghi, cung nguoi -> khong ro ri fold).
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.sinh_tep_dai_dai --nguon cao_en_dai --ten p4_cao_en_dai
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.sinh_tep_dai_dai selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

from experts.P4 import common as C
from experts.P4.mo_phong_tay import ghep, ghep_khop, xoa, xoa_khop
from experts.P4.sinh_tep_dai import kenh_cam, ranh_gioi_tu

SCRAPE = os.path.join(C.BASE, "data", "scrape")
SR = 16000
KIND = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}


def vung(pos: str, dur: float) -> tuple[float, float]:
    """[a, b] giay cua vi tri dau / giua / cuoi; tep >= 330 s: 'cuoi' bat dau sau 300,5 s (ham thuan)."""
    if pos == "dau":
        return 1.0, 0.2 * dur
    if pos == "giua":
        return 0.4 * dur, 0.6 * dur
    return (max(0.8 * dur, 300.5) if dur >= 330 else 0.8 * dur), dur - 1.0


def don_bien(x: np.ndarray, bds: list[float], win: float = 0.08) -> list[float]:
    """Don moi moc ve tam khung 10 ms nang luong nho nhat trong +-win (ham thuan)."""
    h = SR // 100
    e = np.convolve(x.astype(np.float64) ** 2, np.ones(h) / h, mode="same")
    out = []
    for t in bds:
        a, b = max(0, int((t - win) * SR)), min(len(x), int((t + win) * SR))
        out.append(round((a + int(np.argmin(e[a:b:16])) * 16) / SR, 4) if b > a else t)
    return out


def sua(x: np.ndarray, bds: list[float], op: str, pos: str, ky: bool, rng):
    """Mot thao tac trong vung `pos` -> (y, edit) hoac None."""
    dur = len(x) / SR
    a, b = vung(pos, dur)
    vb = [t for t in bds if a <= t <= b]
    if len(vb) < 4:
        return None
    if op == "xoa":   # ban goc chon cap moc ngau nhien tren ca vung -> tep dai hiem khi ra cap <= 2,5 s: khoanh quanh mot moc neo
        a0 = float(rng.choice(vb))
        w = [t for t in vb if a0 <= t <= a0 + 2.6]
        return (xoa_khop if ky else xoa)(x, w, rng) if len(w) >= 2 else None
    mid = float(rng.choice(vb))
    far = [t for t in bds if abs(t - mid) >= 2.0]
    if len(far) < 2:
        return None
    c0 = float(rng.choice(far))
    far = [t for t in far if c0 <= t <= c0 + 4.2]   # doan cho 0,2-4 s quanh mot moc neo (cung ly do)
    if len(far) < 2:
        return None
    tgt = [mid, mid + 0.001] if op == "chen" else ([t for t in vb if abs(t - mid) < 3.0] or [mid])
    if op == "thay" and len(tgt) < 2:
        return None
    return (ghep_khop if ky else ghep)(x, tgt, x, far, rng, op == "thay")


def main() -> None:
    from v6.data.lockbox import Guard
    ap = argparse.ArgumentParser()
    ap.add_argument("--nguon", default="cao_en_dai")
    ap.add_argument("--ten", default="p4_cao_en_dai")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tien-to", dest="tien_to", default="p4ced")
    ap.add_argument("--loai", default=os.path.join(C.BASE, "supplement", "kenh_tap_cham_long.md"))
    ap.add_argument("--bo-qua", dest="bo_qua", default="", help="manifest da co: bo qua host_file da nam trong do (sinh bo moi chi cho host moi)")
    a = ap.parse_args()
    loai = kenh_cam(a.loai)
    bo_qua = {r["meta"]["host_file"] for r in json.load(open(a.bo_qua, encoding="utf-8"))} if a.bo_qua else set()
    rng = np.random.default_rng(a.seed)
    hosts = [json.loads(l) for l in open(os.path.join(SCRAPE, a.nguon, "hosts.jsonl"), encoding="utf-8")]
    g = Guard(set_name=a.ten, allow_unknown_ids=True)
    root = os.path.join(C.BASE, "data_labels", "v6", a.ten)
    recs, bo_khoa, bo_kenh, thieu = [], 0, 0, []
    hosts = [h for h in hosts if h["file"] not in bo_qua]
    for fi, h in enumerate(hosts):
        w = os.path.join(SCRAPE, a.nguon, "wav", h["file"] + ".wav")
        meta0 = {"lang": "en", "source": h["source"], "person": h["person"], "speaker": h["person"], "channel_id": h["channel_id"],
                 "host_file": h["file"], "recording": h["video_id"], "url": h["url"], "page": h.get("page"), "license": h["license"],
                 "license_url": h.get("license_url"), "scraped": h["retrieved_at"], "tier": "tep_dai", "so_nguoi_noi": 1, "hai_kenh": False,
                 "cho_noi": [], "thiet_bi": None, "ung_dung": None, "kenh": h.get("kenh"), "nguon_goc": "cao_ve_01_co_kha_nang",
                 "src_start": h["start"], "src_end": h["end"], "event": h.get("event"),
                 **({"giay_phep_ngoai_le": h["giay_phep_ngoai_le"]} if h.get("giay_phep_ngoai_le") else {}),
                 **{f: h[f] for f in ("ung_dung", "thiet_bi", "thiet_bi_ung_dung_suy_doan", "kieu_noi_dung", "giong_muc_tieu", "dot") if h.get(f) is not None}}
        if h["person"] in loai:
            bo_kenh += 1
            continue
        if g.why({"id": f"{a.tien_to}_that_{h['file']}", "meta": meta0}) is not None or not os.path.exists(w):
            bo_khoa += 1
            continue
        x, sr = sf.read(w, dtype="float32")
        assert sr == SR
        bds = don_bien(x, ranh_gioi_tu(h.get("words") or [], len(x) / sr))
        n0 = len(recs)
        for j, op in enumerate(("xoa", "thay", "chen")):
            for v, pos in enumerate(("cuoi", ("dau", "giua")[(fi + j) % 2])):
                ky = v == 1
                out = None
                for _ in range(5):
                    out = sua(x, bds, op, pos, ky, rng)
                    if out is not None:
                        break
                if out is None:
                    thieu.append((h["file"], op, pos))
                    continue
                y, e = out
                kind = KIND[op]
                rid = f"{a.tien_to}_{kind}_{pos}_{h['file']}"
                joint = e.get("joint", e["start"])
                e.update(donor_file=None if op == "xoa" else h["file"], donor_where=None if op == "xoa" else "cung_ban_ghi",
                         tool="p4_sinh_tep_dai_dai", tool_ver="cao_en_dai_1113", nguoi_sua="may", ben="ca_hai",
                         vi_tri=pos, cach_dau_s=round(float(joint), 2), vi_tri_ti_le=round(float(joint) / (len(x) / SR), 3))
                os.makedirs(os.path.join(root, kind), exist_ok=True)
                sf.write(os.path.join(root, kind, rid + ".wav"), y, sr, subtype="PCM_16")
                recs.append({"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{a.ten}/{kind}/{rid}.wav",
                             "meta": {**meta0, "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "source_edit": "may",
                                      "muc_che_giau": "ky" if ky else None, "thu_thuat": ["noi_khop_dang_song"] if ky else ["fade", "lech_am_luong_2db"],
                                      "dur_s": round(len(y) / SR, 2), "edits": [e]}})
        if len(recs) > n0:
            recs.append({"id": f"{a.tien_to}_that_{h['file']}", "kind": "nguyen_ban", "cfg": "goc", "src": f"{a.tien_to}_that_{h['file']}",
                         "wav": os.path.relpath(w, C.D.V4), "meta": {**meta0, "level1": ["01_nguyen_ban"], "level2": [], "edits": [],
                                                                    "dur_s": round(len(x) / SR, 2)}})
    os.makedirs(root, exist_ok=True)
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    ns = sum(r["kind"] != "nguyen_ban" for r in recs)
    print(f"{len(recs)} ban ghi ({ns} sua + {len(recs) - ns} that), bo kenh tap cham {bo_kenh}, bo khoa/thieu wav {bo_khoa}, khong sinh duoc {len(thieu)} -> {root}/manifest.json")
    if thieu:
        print("khong sinh duoc:", thieu[:10])


def selftest() -> None:
    assert vung("cuoi", 400) == (320.0, 399.0) and vung("cuoi", 120) == (96.0, 119.0) and vung("cuoi", 340)[0] == 300.5
    x = np.ones(SR * 2, np.float32); x[int(1.05 * SR):int(1.06 * SR)] = 0
    assert abs(don_bien(x, [1.0])[0] - 1.05) < 0.011, don_bien(x, [1.0])
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(SR * 400) * 0.1).astype(np.float32)
    bds = list(np.arange(1.3, 399, 0.7))
    for op in ("xoa", "thay", "chen"):
        y, e = sua(x, bds, op, "cuoi", op == "thay", rng)
        assert e["start"] > 300 - 0.3, e
    print("sinh_tep_dai_dai selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
