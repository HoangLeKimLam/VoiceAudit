# -*- coding: utf-8 -*-
"""Chi muc du lieu hop nhat cho P3 v4 — nap sach moi bo du lieu (natvi, naten, benign + p3nen, p3giong, p3vc, p3ai_nen, p3dai),
tuan thu tuyet doi fold theo NGUOI NOI (D.person_fold), loai nhan cu mau thuan (benign/ns3), tach rieng cong cu giu kin (giu_kin).

Cung cap:
  load_all_records(include_extra=True, include_app=True) -> dict[id -> Record]
  frame_targets_3ch(meta, T) -> (yd, yv_dsp, yv_vc, ign, hard_den, hard_voi)
  global_targets_3ch(meta)   -> (ynen, ygiong_dsp, ygiong_vc, has_loc02, hard_den, hard_voi)"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
for p in (BASE, V2_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

DATA_V4 = os.path.join(BASE, "data_labels", "realistic_v4")
CACHE = os.path.join(BASE, ".tmp_v6", "cache")
EXTRA_SETS = ("p3nen", "p3giong", "p3vc", "p3ai_nen", "p3dai")
EXTRA_SETS_0112 = ("p3nen", "p3giong", "p3vc", "p3ai_nen", "p3dai", "p3nen_tn")
TN_HARD_KINDS = {"quat_tat", "quat_bat", "quat_tat_dan", "dong_cua", "doi_thiet_bi", "webrtc_bat_nhip"}
RULE_0112 = os.environ.get("P3_RULE_0112", "0") == "1"
DT = 0.02
IGN = 0.04


def apply_rule_0112(meta: dict) -> dict:
    """Ap luat P0 01/12 trong bo nho (khong sua manifest goc): moi khu on MOT DOAN (ke ca WebRTC NS <= 2) -> 02_nen_cuc_bo."""
    ekt = meta.get("edits_khong_tinh") or []
    moved = [e for e in ekt if e.get("kind") == "segment" and e.get("level2") == "02_nen_cuc_bo"]
    if not moved:
        return meta
    m = dict(meta)
    m["edits"] = list(meta.get("edits") or []) + [{k: v for k, v in e.items() if k != "ly_do"} for e in moved]
    keep = [e for e in ekt if not (e.get("kind") == "segment" and e.get("level2") == "02_nen_cuc_bo")]
    if keep:
        m["edits_khong_tinh"] = keep
    else:
        m.pop("edits_khong_tinh", None)
    l2 = list(meta.get("level2") or [])
    if "02_nen_cuc_bo" not in l2:
        l2.append("02_nen_cuc_bo")
    m["level2"] = l2
    l1 = [x for x in (meta.get("level1") or []) if x != "01_nguyen_ban"]
    if "02_ai_hau_ky" not in l1:
        l1.append("02_ai_hau_ky")
    m["level1"] = l1
    return m


def wav_path_of(rel_wav: str) -> str:
    return os.path.normpath(os.path.join(DATA_V4, rel_wav))


def is_vc_edit(e: dict) -> bool:
    return bool(e.get("op") == "doi_giong_ai" or e.get("vc_engine") or e.get("vc") or str(e.get("tool_group", "")) in ("freevc24", "openvoice_v1", "openvoice_v2"))


def frame_targets_3ch(meta: dict, T: int, kind: str = "") -> tuple:
    """Tra (y_den, y_voi_dsp, y_voi_vc, ign, hard_den, hard_voi) dang mang bool (T,) (ham thuan).
    - y_den: khung bi khu on chuyen nghiep/manh (02_nen_*)
    - y_voi_dsp: khung bi dich cao do >= 2 nc (02_giong_* khong phai VC)
    - y_voi_vc: khung bi chuyen giong AI (02_giong_* op doi_giong_ai / VC)
    - hard_den: khung WebRTC NS <= 2 (edits_khong_tinh) — am cung cho den
    - hard_voi: khung dich < 2 nc / doi toc do 5-12% / hoi thoai nhieu nguoi 01 — am cung cho voi"""
    t = (np.arange(T) + 0.5) * DT
    yd, yvd, yvc, ign, hd, hv = (np.zeros(T, bool) for _ in range(6))
    eds = meta.get("edits") or []
    for e in eds:
        l2 = str(e.get("level2", ""))
        if not l2.startswith("02"):
            continue
        if "_nen_" in l2:
            tgt = yd
        elif is_vc_edit(e) or kind == "doi_giong_ai":
            tgt = yvc
        else:
            tgt = yvd
        if e.get("kind") == "global" or "toan_cuc" in l2:
            tgt[:] = True
        else:
            a, b = float(e["start"]), float(e["end"])
            tgt |= (t >= a) & (t <= b)
            ign |= (np.abs(t - a) <= IGN) | (np.abs(t - b) <= IGN)
    for e in (meta.get("edits_khong_tinh") or []):
        tl = str(e.get("tool", "")).lower()
        is_pitch = (e.get("f0_shift_st") is not None) or (e.get("toc_do_pct") is not None) or ("asetrate" in tl) or ("pitch" in tl)
        tgt = hv if is_pitch else hd
        if e.get("kind") == "segment" and e.get("start") is not None and e.get("end") is not None:
            tgt |= (t >= float(e["start"])) & (t <= float(e["end"]))
        else:
            tgt[:] = True
    if not eds and (int(meta.get("so_nguoi_noi") or 1) >= 2 or kind == "nguyen_ban_nhieu_nguoi"):
        hv[:] = True
    if not eds and (kind in TN_HARD_KINDS or meta.get("nen_tu_nhien")):
        hd[:] = True
        if kind == "doi_thiet_bi" or meta.get("nen_tu_nhien") == "doi_thiet_bi":
            hv[:] = True
    return yd, yvd, yvc, ign, hd, hv


def global_targets_3ch(meta: dict, kind: str = "") -> tuple:
    """Tra (y_nen, y_giong_dsp, y_giong_vc, has_loc02, hard_den, hard_voi) (ham thuan)."""
    eds = meta.get("edits") or []
    ynen = any(e.get("level2") == "02_nen_toan_cuc" for e in eds)
    yg_vc = any(e.get("level2") == "02_giong_toan_cuc" and (is_vc_edit(e) or kind == "doi_giong_ai") for e in eds)
    yg_dsp = any(e.get("level2") == "02_giong_toan_cuc" and not (is_vc_edit(e) or kind == "doi_giong_ai") for e in eds)
    has_loc = any(str(e.get("level2", "")).startswith("02") and e.get("kind") == "segment" for e in eds)
    ekt = meta.get("edits_khong_tinh") or []
    hard_den = (not eds) and any(e.get("ns_level") is not None or "webrtc" in str(e.get("tool", "")).lower() for e in ekt)
    hard_voi = (not eds) and (
        any(e.get("f0_shift_st") is not None or e.get("toc_do_pct") is not None for e in ekt)
        or int(meta.get("so_nguoi_noi") or 1) >= 2
        or kind == "nguyen_ban_nhieu_nguoi"
    )
    return int(ynen), int(yg_dsp), int(yg_vc), bool(has_loc), bool(hard_den), bool(hard_voi)


def load_all_records(include_extra: tuple[str, ...] | None = None, include_app: bool = True, max_dur_train: float = 90.0) -> dict[str, dict]:
    """Nap moi ban ghi co .wav tren dia:
    {id: {id, set, kind, cfg, lang, fold, real, held, wav, meta, is_long, train_ok}}.
    Tep dai > max_dur_train (nhu p3dai 1-10 phut) giu trong danh sach de cham/kiem thu, train_ok=False cho mo hinh khung ngan (tranh OOM)."""
    if include_extra is None:
        include_extra = EXTRA_SETS_0112 if RULE_0112 else EXTRA_SETS
    from train_frames import nhan_cu_mau_thuan
    from v6.boundary import detect as D
    from v6.data.kiem_bo import dung_de_hoc

    items = D.load_items()
    out: dict[str, dict] = {}
    # 1. Core sets: natvi, naten, benign
    for s in ("natvi", "naten", "benign"):
        mp = os.path.join(BASE, "data_labels", "v6", s, "manifest.json")
        if not os.path.exists(mp):
            continue
        for r in json.load(open(mp, encoding="utf-8")):
            i = r["id"]
            it = items.get(i)
            if it is None or nhan_cu_mau_thuan(it):
                continue
            if not include_app and it["cfg"] != "goc":
                continue
            wp = wav_path_of(r["wav"])
            if not os.path.exists(wp):
                continue
            lg = "en" if it["set"] == "v6naten" else ("vi" if it["set"] == "v6natvi" else str(it["meta"].get("lang") or "vi")[:2])
            out[i] = {
                "id": i, "set": it["set"], "kind": it["kind"], "cfg": it["cfg"],
                "lang": lg, "fold": int(it["fold"]), "real": bool(it["real"]),
                "held": False, "wav": wp, "meta": it["meta"], "is_long": False, "train_ok": True,
            }
    # 2. Extra P3 sets
    for s in include_extra:
        mp = os.path.join(BASE, "data_labels", "v6", s, "manifest.json")
        if not os.path.exists(mp):
            continue
        for r in json.load(open(mp, encoding="utf-8")):
            if not dung_de_hoc(r):
                continue
            wp = wav_path_of(r["wav"])
            if not os.path.exists(wp):
                continue
            m = apply_rule_0112(r["meta"]) if RULE_0112 else r["meta"]
            dur = float(m.get("do_dai_s") or 0.0)
            is_long = dur > max_dur_train or m.get("nhom_do_dai") == "1-10ph"
            held = bool(m.get("giu_kin"))
            out[r["id"]] = {
                "id": r["id"], "set": s, "kind": r["kind"], "cfg": r["cfg"],
                "lang": str(m.get("lang") or "vi")[:2], "fold": int(D.person_fold(m)),
                "real": not bool(m.get("level2")), "held": held, "wav": wp, "meta": m,
                "is_long": is_long, "train_ok": (not held) and (not is_long),
            }
    return out


def selftest() -> None:
    yd, yvd, yvc, ign, hd, hv = frame_targets_3ch(
        {"edits": [{"level2": "02_giong_cuc_bo", "kind": "segment", "start": 1.0, "end": 2.0, "op": "doi_giong_ai"}],
         "edits_khong_tinh": [{"kind": "segment", "start": 3.0, "end": 4.0, "f0_shift_st": 1.0}]}, 250)
    assert yvc.sum() == 50 and not yvd.any() and not yd.any() and hv.sum() == 50
    yn, ygd, ygv, loc, hdn, hvn = global_targets_3ch({"edits": [], "so_nguoi_noi": 3}, "nguyen_ban_nhieu_nguoi")
    assert (yn, ygd, ygv, loc, hdn, hvn) == (0, 0, 0, False, False, True)
    print("data_index selftest dat")


if __name__ == "__main__":
    selftest()
