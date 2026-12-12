# -*- coding: utf-8 -*-
"""Gom JSON cua b3.py (cache/n1205_b3du/*.log trong VA_i8du) -> dem/N1205_B3_DU.md (bang tho theo nen / giai ma / thuoc)."""
import glob, json
M = "/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1205_b3du"
L = ["# N1205 — số 3 dòng (`bao_3_dong` vi, `bao_3_dong_en`) trên điểm INT8 ĐỦ TỆP, giải mã A2X + A1 (GOC) / A1R", "",
     "Ứng viên W6B2M3_DU (MEPD bỏ, 1 seed LoRA xoá, bg giữ), f03 0,5 %/kênh. «cuoi» = phân vị higher + tách dòng xoá (thước cuối, như bảng 7a / 7b); «mac» = mặc định của công cụ P0. Mã `experts/P4/n1205/b3_du/`.", ""]
R = []
for p in sorted(glob.glob(f"{M}/*.log")):
    for l in open(p, encoding="utf-8"):
        if l.startswith("JSON "):
            R.append(json.loads(l[5:]))
for th in ("cuoi", "mac"):
    for nh in ("A1R", "GOC"):
        rs = [r for r in R if r["th"] == th and r["nh"] == nh]
        if not rs:
            continue
        L += [f"## thước {th}, giải mã A2X + {nh}", ""]
        for r in sorted(rs, key=lambda r: r["s"]):
            L += [f"### nền {r['s']}", ""]
            for lg in ("vi", "en"):
                rows = r["rows"].get(lg, [])
                L += rows[:2] + [x for x in rows[2:]] + [""]
open("/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/dem/N1205_B3_DU.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
