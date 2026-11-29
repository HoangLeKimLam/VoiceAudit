# -*- coding: utf-8 -*-
"""cao_da_dang 16/11: ban CHEP cua experts/P4/cao_1113/cao_vi_dai/sinh_tep_dai_cao.py (13/11). Khac ban do:
  - nguon data/scrape/<--nguon>/hosts.jsonl (cao_dd_vi, cao_dd_en, ...), tool p4_cao_da_dang;
  - ghep: ~1/2 tep (tep nguon co ban ghi KHAC cung nguoi) lay doan cho tu ban ghi khac cua CUNG nguoi (donor_where = khac_ban_ghi_cung_nguoi),
    con lai cung ban ghi; them meta nhom_nguoi / nhom_kenh de chia fold theo nguoi.
--- mo ta ban 13/11 ---
Ban CHEP cua experts/P4/sinh_tep_dai.py (13/11, cao_vi_dai) noi cho tep DAI 1-10 phut cao moi (data/scrape/cao_vi_dai/hosts.jsonl).
Khac ban goc:
  - moi tep nguon -> 3 tep sua (xoa_loi / ghep_thay / ghep_chen), MOI tep 3 cho sua: DAU (2-20 % do dai), GIUA (40-60 %), CUOI
    (tep >= 320 s: tu max(305 s, 70 %) toi het -2 s => cach dau > 5 phut; tep ngan hon: 75-98 %). Cac cho cach nhau >= 16 s
    (<= 1 dong / khuc 16 s, P4 §7 'toi da 2 dong moi khuc 16 s').
  - sua lan luot theo thoi gian tang dan, moc cua cho sau dich theo do dai da them / bot -> start / end / joint la moc TREN TEP RA.
  - cat tai ranh gioi tu ASR (wav2vec2 CTC), doan cho lay tu CHINH tep goc (cung ban ghi), cach diem dan >= 2 s.
  - kieu noi luan phien theo tep nguon: 'fade' (mo_phong_tay.ghep / xoa, fade 10-50 ms) va 'khop' (ghep_khop / xoa_khop, kieu sox splice).
  - them truong §1.7: so_nguoi_noi (uoc MFCC), hai_kenh=False, cho_noi=[], kenh, thiet_bi / ung_dung = 'khong_ro', channel_id, recording.
  - fade() goc lam mo ca mep dau / cuoi TEP (10-50 ms) -> tra mau goc 60 ms o hai mep, tep sua chi khac tep that o cho sua.
  - them 1 ban ghi tep that / tep nguon (01 'co kha nang') tro thang toi wav goc.
  .venv/bin/python -X utf8 -B -m experts.P4.n1116.cao_da_dang.sinh_dd --ten p4_cao_vi_dai
  .venv/bin/python -X utf8 -B -m experts.P4.n1116.cao_da_dang.sinh_dd selftest"""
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
OPS = ("xoa", "thay", "chen")
KIND = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}
NGUONG_NHAC = 0.1   # p(Music) AST trung binh; hieu chinh 13/11: nguon nhin pho co nhac 0,20-0,56, nguon sach <= 0,04


def cua_so(dur: float) -> list[tuple[str, float, float]]:
    """[(vi_tri, lo, hi)] giay tren tep GOC cho 3 cho sua (ham thuan)."""
    cuoi = (max(305.0, 0.70 * dur), dur - 2.0) if dur >= 320 else (0.75 * dur, 0.98 * dur)
    return [("dau", 0.02 * dur, 0.20 * dur), ("giua", 0.40 * dur, 0.60 * dur), ("cuoi", *cuoi)]


def sua_mot_tep(x: np.ndarray, sr: int, bds: list[float], op: str, khop: bool, rng, donor=None):
    """Ap 3 cho sua (dau / giua / cuoi) cung thao tac op. -> (y, [edit]) hoac None (ham thuan tren mang + rng)."""
    dur = len(x) / sr
    y, eds, shift, last_end = x, [], 0.0, -1e9
    for vt, lo, hi in cua_so(dur):
        lo = max(lo, last_end + 16.0)                                        # cach cho truoc >= 16 s (tren tep goc)
        win = [t for t in bds if lo <= t <= hi]
        if len(win) < 4:
            return None
        mid = float(rng.choice(win))
        cur = [t + shift for t in win if abs(t - mid) < 3.0]                # bien quanh mid, moc tren tep dang sua
        if len(cur) < 2:
            return None
        if op == "xoa":
            out = (xoa_khop if khop else xoa)(y, cur, rng, sr)
        else:
            xd, bdd = donor if donor is not None else (x, bds)
            far = [t for t in bdd if abs(t - mid) >= 2.0] if donor is None else list(bdd)
            if len(far) < 2:
                return None
            dm = float(rng.choice(far))
            far = [t for t in far if abs(t - dm) <= 4.0]                     # bien donor quanh mot tam (ghep chon cap 0,2-4 s trong 50 lan)
            if len(far) < 2:
                return None
            pts = [mid + shift, mid + shift + 0.001] if op == "chen" else cur
            out = (ghep_khop if khop else ghep)(y, pts, xd, far, rng, op == "thay", sr)
        if out is None:
            return None
        y2, e = out
        n = int(0.06 * sr)                                                  # fade() cua mo_phong_tay lam mo ca 2 MEP TEP -> tra lai mau goc o mep
        y2[:n], y2[-n:] = x[:n], x[-n:]
        e["vi_tri"] = vt
        eds.append(e)
        a_goc = (e.get("joint", e["start"]) if op == "xoa" else e["start"]) - shift
        last_end = a_goc + (e.get("deleted_s", 0) if op == "xoa" else e["end"] - e["start"])
        shift += (len(y2) - len(y)) / sr
        y = y2
    return y, eds


def main() -> None:
    from v6.data.lockbox import Guard
    ap = argparse.ArgumentParser()
    ap.add_argument("--nguon", default="cao_dd_vi")
    ap.add_argument("--ten", default="p4_dd_tepdai_vi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tien-to", dest="tien_to", default="p4ddv")
    ap.add_argument("--min-dur", dest="min_dur", type=float, default=60.0)
    ap.add_argument("--loai", default=os.path.join(C.BASE, "supplement", "kenh_tap_cham_long.md"))
    a = ap.parse_args()
    loai = kenh_cam(a.loai)
    rng = np.random.default_rng(a.seed)
    hosts = [json.loads(l) for l in open(os.path.join(SCRAPE, a.nguon, "hosts.jsonl"), encoding="utf-8")]
    g = Guard(set_name=a.ten, allow_unknown_ids=True)
    root = os.path.join(C.BASE, "data_labels", "v6", a.ten)
    old = {}
    mp = os.path.join(root, "manifest.json")
    if os.path.exists(mp):                                                  # them lo moi, giu nguyen ban ghi cu (khong sinh lai)
        old = {r["id"]: r for r in json.load(open(mp, encoding="utf-8"))}
    recs, bo_khoa, bo_kenh, bo_ngan, bo_nhac, hong = list(old.values()), 0, 0, 0, 0, []
    by_p = {}
    for h in hosts:
        by_p.setdefault(h["person"], []).append(h)
    for i, h in enumerate(hosts):
        rid_that = f"{a.tien_to}_that_{h['file']}"
        if rid_that in old:
            continue
        w = os.path.join(SCRAPE, a.nguon, "wav", h["file"] + ".wav")
        meta0 = {"lang": h.get("lang", "vi"), "source": h["source"], "person": h["person"], "speaker": h.get("cluster"), "host_file": h["file"],
                 "channel_id": h["channel_id"], "recording": h["video_id"], "url": h.get("url"), "license": h.get("license"),
                 **({"giay_phep_ngoai_le": h["giay_phep_ngoai_le"]} if h.get("giay_phep_ngoai_le") else {}),
                 "retrieved_at": h.get("retrieved_at"), "tier": "tep_dai", "kenh": h.get("kenh"), "thiet_bi": "khong_ro", "ung_dung": "khong_ro",
                 "so_nguoi_noi": h.get("so_nguoi_noi"), "hai_kenh": False, "nhom_nguoi": h["person"], "nhom_kenh": h.get("group") or h["person"], "cho_noi": [], "goc_chac_chan": "01_co_kha_nang"}
        if h["person"] in loai:
            bo_kenh += 1
            continue
        if h.get("p_music_tb") is None or h["p_music_tb"] >= NGUONG_NHAC:      # chua do nhac / co nhac nen -> khong sinh (lo moi)
            bo_nhac += 1
            continue
        if g.why({"id": rid_that, "meta": meta0}) is not None or not os.path.exists(w):
            bo_khoa += 1
            continue
        x, sr = sf.read(w, dtype="float32")
        if len(x) / sr < a.min_dur:
            bo_ngan += 1
            continue
        bds = ranh_gioi_tu(h.get("words") or [], len(x) / sr)
        khop = i % 2 == 1
        khac = [o for o in by_p[h["person"]] if o["recording_key"] != h["recording_key"]] if "recording_key" in h else \
            [o for o in by_p[h["person"]] if o["video_id"] != h["video_id"]]
        hd = khac[int(rng.integers(len(khac)))] if khac and rng.random() < 0.5 else None    # cho tu ban ghi KHAC cua cung nguoi
        donor = None
        if hd is not None:
            xd, srd = sf.read(os.path.join(SCRAPE, a.nguon, "wav", hd["file"] + ".wav"), dtype="float32")
            donor = (xd, ranh_gioi_tu(hd.get("words") or [], len(xd) / srd))
        nsua = 0
        for op in OPS:
            out = None
            for _ in range(5):
                out = sua_mot_tep(x, sr, bds, op, khop, rng, None if op == "xoa" else donor)
                if out is not None:
                    break
            if out is None:
                hong.append(f"{h['file']}:{op}")
                continue
            y, eds = out
            kind = KIND[op]
            rid = f"{a.tien_to}_{kind}_{h['file']}"
            for e in eds:
                dn = hd if (donor is not None and op != "xoa") else h
                e.update(donor_file=None if op == "xoa" else dn["file"],
                         donor_where=None if op == "xoa" else ("khac_ban_ghi_cung_nguoi" if dn is not h else "cung_ban_ghi"),
                         tool="p4_cao_da_dang", tool_version="2026-11-16", noi="khop_dang_song" if khop else "fade", nguoi_sua="may")
            os.makedirs(os.path.join(root, kind), exist_ok=True)
            sf.write(os.path.join(root, kind, rid + ".wav"), y, sr, subtype="PCM_16")
            recs.append({"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{a.ten}/{kind}/{rid}.wav",
                         "meta": {**meta0, "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "source_edit": "may", "edits": eds}})
            nsua += 1
        if nsua:
            recs.append({"id": rid_that, "kind": "nguyen_ban", "cfg": "goc", "src": rid_that, "wav": os.path.relpath(w, C.D.V4),
                         "meta": {**meta0, "level1": ["01_nguyen_ban"], "level2": [], "edits": []}})
    os.makedirs(root, exist_ok=True)
    json.dump(recs, open(mp, "w", encoding="utf-8"), ensure_ascii=False)
    ns = sum(r["kind"] != "nguyen_ban" for r in recs)
    print(f"{len(recs)} ban ghi ({ns} sua + {len(recs) - ns} that; moi {len(recs) - len(old)}), bo kenh tap cham {bo_kenh}, bo khoa / thieu wav {bo_khoa}, "
          f"bo < {a.min_dur:.0f} s {bo_ngan}, bo nhac nen / chua do nhac {bo_nhac}, khong sinh duoc {len(hong)} {hong[:5]} -> {mp}")


def selftest() -> None:
    sr = 16000
    rng = np.random.default_rng(0)
    dur = 400.0
    x = (rng.standard_normal(int(dur * sr)) * 0.05).astype(np.float32)
    bds = list(np.arange(1.5, dur - 1.5, 0.37))
    for op in OPS:
        for khop in (False, True):
            y, eds = sua_mot_tep(x, sr, bds, op, khop, rng)
            assert [e["vi_tri"] for e in eds] == ["dau", "giua", "cuoi"], eds
            assert eds[2]["start"] > 300 and eds[0]["start"] < 0.25 * dur, eds
            assert all(eds[k + 1]["start"] - eds[k]["end"] >= 15 for k in range(2)), eds
            assert all(0 <= e["start"] < e["end"] <= len(y) / sr for e in eds)
            assert np.array_equal(y[-sr:], x[-sr:])                         # duoi tep sau cho cuoi khong doi
            if not khop and op != "thay":                                    # moc tren tep RA khop tep goc truoc moi cho sua
                shift = 0.0
                for e in eds:
                    t = e.get("joint", e["start"])
                    i, j = int(round(t * sr)), int(round((t - shift) * sr))
                    assert np.allclose(y[i - 2000:i - 1000], x[j - 2000:j - 1000], atol=1e-4), (op, e)
                    shift += -e["deleted_s"] if op == "xoa" else e["end"] - e["start"]
    assert cua_so(200.0)[2][2] < 200 and cua_so(330.0)[2][1] == 305.0
    print("sinh_tep_dai_cao selftest dat (cao_da_dang)")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
