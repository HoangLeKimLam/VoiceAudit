# -*- coding: utf-8 -*-
"""Ra phu du lieu cua P3 theo lanes/PHU_DU_LIEU_5_LANE.md (muc 1, 3, 6): dem tep / nguoi noi / doan theo tung O (thao tac x ngon ngu x gia tri truc),
so voi muc toi thieu (muc 1.1: >= 10 tep va >= 5 nguoi moi o; muc 3: >= 100 tep moi thao tac, >= 100 doan cho moc / IoU, >= 200 tep mau so Req 5).
Chi DOC manifest + kich thuoc khung (khong sinh / tai / xoa du lieu). Ban ghi co co tam_loai / chinh_sach / ngoai_pham_vi khong tinh (kiem_bo.dung_de_hoc).

CLI: python experts/P3/p3_v2/phu_du_lieu.py [--out .tmp_v6/results/phu_du_lieu_p3.md]
     python experts/P3/p3_v2/phu_du_lieu.py selftest"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

V4 = os.path.join(BASE, "data_labels", "realistic_v4")
MIN_FILES, MIN_PERS = 10, 5
OPS = ("02_nen_toan_cuc", "02_nen_cuc_bo", "02_giong_toan_cuc", "02_giong_cuc_bo")
APP = ("app_zalo_tin_nhan", "app_whatsapp_telegram", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi", "app_messenger_tin_nhan", "app_zoom_ghi_hinh")


def dur_group(sec: float) -> str:
    """Nhom do dai tep (muc 1.3) (ham thuan)."""
    if sec < 3:
        return "<3 s"
    if sec <= 16:
        return "3-16 s"
    if sec <= 64:
        return "16-64 s"
    return "5-10 ph" if sec >= 300 else "1-5 ph"


def edit_len_group(e: dict) -> str:
    """Do dai cho sua (muc 1.2): 1-3 tieng / dai hon, dem theo so tu trong `words` (ham thuan)."""
    w = str(e.get("words") or "").split()
    if not w:
        return "?"
    return "1-3 tieng" if len(w) <= 3 else ">3 tieng"


def cell_ok(n_files: int, n_pers: int) -> bool:
    return n_files >= MIN_FILES and n_pers >= MIN_PERS


def bitrate_kbps(cfg: str) -> float | None:
    """Toc do bit cua cau hinh nen ('mp3_32' -> 32, 'amrwb_12' -> 12,65) hoac None (ham thuan)."""
    p = cfg.split("_")
    if len(p) == 2 and p[1].isdigit() and p[0] in ("mp3", "aac", "opus", "amrwb"):
        return 12.65 if cfg == "amrwb_12" else 23.85 if cfg == "amrwb_23" else float(p[1])
    return None


def load_all() -> list:
    from v6.data.kiem_bo import dung_de_hoc
    out = []
    for mp in sorted(glob.glob(os.path.join(BASE, "data_labels", "v6", "*", "manifest.json"))):
        st = os.path.basename(os.path.dirname(mp))
        for r in json.load(open(mp, encoding="utf-8")):
            r["_set"] = st
            r["_ok"] = dung_de_hoc(r)
            out.append(r)
    return out


def duration(r: dict) -> float | None:
    """Do dai (s) tu meta.do_dai_s hoac so khung XLS-R (cache P0 / P3 v3 / P3 v4)."""
    if r.get("meta", {}).get("do_dai_s") is not None:
        return float(r["meta"]["do_dai_s"])
    for d in (
        os.path.join(V4, "xlsr_frames"),
        os.path.join(BASE, ".tmp_v6", "cache", "p3v3_xlsr", "frames"),
        os.path.join(BASE, ".tmp_v6", "cache", "p3v4_l6"),
    ):
        p = os.path.join(d, r["id"] + ".npy")
        if os.path.exists(p):
            return np.load(p, mmap_mode="r").shape[0] * 0.02
    return None


def lang_of(r: dict) -> str:
    return str(r["meta"].get("lang") or ("en" if r["_set"].endswith("en") else "vi"))[:2]


def audit(recs: list) -> dict:
    """Bang dem theo o (ham thuan tren danh sach ban ghi da nap)."""
    fam2tool = {}
    for r in recs:
        for e in r["meta"].get("edits", []):
            if e.get("tool") and e.get("tool_family"):
                fam2tool.setdefault(e["tool_family"], e["tool"])
    cells = defaultdict(lambda: [0, set()])                      # (lang, op, truc, gia tri) -> [n, persons]
    segs = Counter()
    flags = Counter()
    real = defaultdict(lambda: [0, set()])
    req5 = Counter()
    for r in recs:
        m = r["meta"]
        lg = lang_of(r)
        if not r["_ok"]:
            for f in ("tam_loai", "chinh_sach", "ngoai_pham_vi"):
                if m.get(f) and r["kind"].startswith(("nen", "giong", "doi")):
                    flags[(lg, f, r["kind"])] += 1
            continue
        pers = m.get("person") or m.get("speaker") or r["id"]
        cfg = r.get("cfg", "goc")
        d = r.get("_dur")
        if not m.get("level2"):
            if cfg == "goc":
                real[(lg, "tat ca")][0] += 1
                real[(lg, "tat ca")][1].add(pers)
                k = "vss" if str(m.get("source")) == "vss" else "khong vss"
                real[(lg, k)][0] += 1
                real[(lg, k)][1].add(pers)
            ets = [e for e in m.get("edits_khong_tinh", []) if e.get("kind") == "global"]
            if cfg == "goc" and (ets or (r["kind"] == "nen_toan_cuc")):
                req5[(lg, "01 WebRTC <= 2 ca tep")] += 1
            continue
        e02 = [e for e in m.get("edits", []) if str(e.get("level2", "")).startswith("02")]
        if cfg == "goc" and e02 and all(e["level2"] == "02_nen_toan_cuc" for e in m.get("edits", [])):
            req5[(lg, "02 chi khu on ca tep")] += 1
        for e in e02:
            op = e["level2"]
            vals = [("kenh", cfg if cfg in ("goc",) + APP else ("nen>=24" if (bitrate_kbps(cfg) or 99) >= 24 else "nen<24"))]
            if cfg != "goc":
                vals = vals[:1]
            else:
                tool = e.get("tool") or fam2tool.get(e.get("family") or e.get("tool_family"), e.get("family") or e.get("op") or "?")
                vals += [("cong cu", str(tool)), ("giu kin", "co" if m.get("giu_kin") else "khong"),
                         ("do dai tep", dur_group(d) if d else "?"), ("so nguoi noi", str(m.get("so_nguoi_noi") or 1)),
                         ("hai kenh", str(m.get("hai_kenh") or "khong")), ("che giau", str(m.get("muc_che_giau") or "vua"))]
                if "giong" in op:
                    if e.get("op") == "doi_giong_ai" or r["kind"] == "doi_giong_ai":
                        vals.append(("doi giong", "chuyen giong AI"))
                    elif e.get("f0_shift_st") is not None:
                        a = abs(float(e["f0_shift_st"]))
                        vals.append(("doi giong", "<1,5 nc" if a < 1.5 else "1,5-2,5 nc" if a < 2.5 else "2,5-3,5 nc" if a < 3.5 else ">=3,5 nc"))
                    else:
                        vals.append(("doi giong", f"dich cao do (ho {e.get('family')})"))
                if e.get("kind") == "segment":
                    segs[(lg, op)] += 1
                    L = float(e["end"]) - float(e["start"])
                    vals += [("do dai doan", "<0,4 s" if L < 0.4 else "0,4-8 s" if L <= 8 else ">8 s"), ("do dai cho sua", edit_len_group(e))]
                    if d:
                        edge = float(e["start"]) < 0.55 or float(e["end"]) > d - 0.55
                        vals.append(("vi tri", "sat mep" if edge else "giua"))
                    vals.append(("so doan / tep", str(sum(1 for x in e02 if x.get("kind") == "segment"))))
                if "nen" in op and e.get("nf_drop_db") is not None:
                    x = float(e["nf_drop_db"])
                    vals.append(("muc tut san", "<6 dB" if x < 6 else "6-12 dB" if x < 12 else ">=12 dB"))
            for ax, v in vals + [("tong", "-")]:
                c = cells[(lg, op, ax, v)]
                c[0] += 1
                c[1].add(pers)
    return {"cells": cells, "segs": segs, "flags": flags, "real": real, "req5": req5}


def report(a: dict) -> list:
    L = ["## Phủ dữ liệu P3 (theo `lanes/PHU_DU_LIEU_5_LANE.md`)", "",
         f"Mỗi ô: số tệp (thao tác) / số người nói; ✗ = dưới mức tối thiểu ({MIN_FILES} tệp, {MIN_PERS} người). Chỉ bản ghi dùng được (`dung_de_hoc`).", ""]
    for op in OPS:
        L += [f"### {op}", "", "| trục | giá trị | vi | en |", "|---|---|---|---|"]
        keys = sorted({(k[2], k[3]) for k in a["cells"] if k[1] == op}, key=lambda x: (x[0] != "tong", x))
        for ax, v in keys:
            row = []
            for lg in ("vi", "en"):
                c = a["cells"].get((lg, op, ax, v))
                row.append(f"{c[0]} / {len(c[1])}{'' if cell_ok(c[0], len(c[1])) else ' ✗'}" if c else "0 ✗")
            L.append(f"| {ax} | {v} | {row[0]} | {row[1]} |")
        if "cuc_bo" in op:
            L.append(f"| (đoạn, mẫu số Req 10/11 ≥ 100) | | {a['segs'].get(('vi', op), 0)} | {a['segs'].get(('en', op), 0)} |")
        L.append("")
    L += ["### Mẫu số Req 5 (≥ 200 mỗi ngôn ngữ) và tệp thật đối chứng", "", "| nhóm | vi | en |", "|---|---|---|"]
    for k in sorted({k[1] for k in a["req5"]}):
        L.append(f"| Req 5: {k} | {a['req5'].get(('vi', k), 0)} | {a['req5'].get(('en', k), 0)} |")
    for k in ("tat ca", "khong vss", "vss"):
        r = [a["real"].get((lg, k)) for lg in ("vi", "en")]
        L.append(f"| tệp thật gốc ({k}) — tệp / người | " + " | ".join(f"{x[0]} / {len(x[1])}" if x else "0" for x in r) + " |")
    L += ["", "### Bản ghi bị gắn cờ (không dùng)", "", "| ngôn ngữ | cờ | kiểu | n |", "|---|---|---|---|"]
    for (lg, f, k), n in sorted(a["flags"].items()):
        L.append(f"| {lg} | {f} | {k} | {n} |")
    return L


def selftest() -> None:
    assert dur_group(5) == "3-16 s" and dur_group(40) == "16-64 s" and dur_group(100) == "1-5 ph" and dur_group(400) == "5-10 ph"
    assert edit_len_group({"words": "a b c"}) == "1-3 tieng" and edit_len_group({"words": "a b c d"}) == ">3 tieng" and edit_len_group({}) == "?"
    assert bitrate_kbps("mp3_32") == 32 and bitrate_kbps("amrwb_12") == 12.65 and bitrate_kbps("app_zalo_tin_nhan") is None
    recs = [{"id": "x", "kind": "nen_cuc_bo", "cfg": "goc", "_set": "natvi", "_ok": True, "_dur": 6.0,
             "meta": {"lang": "vi", "person": "p1", "level2": ["02_nen_cuc_bo"],
                      "edits": [{"level2": "02_nen_cuc_bo", "kind": "segment", "start": 1.0, "end": 2.0, "family": "N2", "words": "mot hai"}]}}]
    a = audit(recs)
    assert a["cells"][("vi", "02_nen_cuc_bo", "tong", "-")][0] == 1 and a["segs"][("vi", "02_nen_cuc_bo")] == 1
    print("phu_du_lieu selftest dat")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(BASE, ".tmp_v6", "results", "phu_du_lieu_p3.md"))
    a = ap.parse_args()
    recs = load_all()
    for r in recs:
        if r.get("cfg", "goc") == "goc" and (r["meta"].get("level2") or r["kind"].startswith(("nen", "giong", "doi"))):
            r["_dur"] = duration(r)
    L = report(audit(recs))
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("->", a.out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main()
