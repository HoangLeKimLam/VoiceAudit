# -*- coding: utf-8 -*-
"""P4 - TONG HOP bien the H1 (24/10): mot bang tu bao_3_dong_p4_<ban>_ns3.md + DIEU_KIEN_<tag>.md (+ _kenh), chi doc.
  python -X utf8 experts/P4/tong_hop_bien_the.py --ban fcombo:verify_v1 gcombo kcombo kcombo_m1 kcombo_z kcombo_zm1
    (ban[:tag] — tag la ten tep DIEU_KIEN khi khac ten ban)   -> experts/P4/dem/TONG_HOP_BIEN_THE.md"""
import argparse, os, re
from experts.P4 import common as C

ap = argparse.ArgumentParser(); ap.add_argument("--ban", nargs="+", default=["fcombo:verify_v1", "gcombo", "kcombo"]); a = ap.parse_args()


def doc_bang(p):
    """{cot dau: [o]} tu bang markdown dau tien trong tep (hang bat dau bang '|')."""
    if not os.path.exists(p):
        return {}
    rows = [l.strip().strip("|").split("|") for l in open(p, encoding="utf-8") if l.startswith("|") and not l.startswith("|---")]
    return {r[0].strip(): [c.strip() for c in r[1:]] for r in rows[1:]} if rows else {}


def pct(cell):   # '45/120=38% ×0.90!' -> '38% ×0.90'
    m = re.match(r"\d+/\d+=(\d+%)(?: ×([\d.]+))?", cell)
    return f"{m.group(1)} ×{m.group(2)}" if m and m.group(2) else (m.group(1) if m else cell)


L = ["# Tong hop bien the H1 — ngansach3 (3 dong tu bao_3_dong; T4.5 tu DIEU_KIEN_*; × = so muc goc cua CHINH bien the)", "",
     "| ban | (a) vu oan | (a) 7a / 7b | (b) vu oan | (b) 7a / 7b | (c) vu oan | goc vi xoa / en xoa | zalo vi xoa / en xoa | goi vi xoa / en xoa | volte vi xoa / en xoa | whatsapp vi xoa | amrwb vi xoa | vang03 vi thay | on10 vi xoa |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for spec in a.ban:
    ban, tag = (spec.split(":") + [None])[:2]; tag = tag or ban
    b3 = doc_bang(os.path.join(C.DEM, f"bao_3_dong_p4_{ban}_ns3.md"))
    k = doc_bang(os.path.join(C.DEM, f"DIEU_KIEN_{tag}_kenh.md")); d = doc_bang(os.path.join(C.DEM, f"DIEU_KIEN_{tag}.md"))
    row = lambda T, key, i: pct(T[key][i]) if key in T else "-"
    g = lambda T, key: f"{row(T, key, 2)} / {row(T, key, 6)}"       # cot: vi thay, vi chen, vi xoa, vi vu oan, en thay, en chen, en xoa, en vu oan
    b = lambda key, i: (b3[key][i] if key in b3 else "-")
    L.append(f"| {ban} | {b('(a) toàn bộ', 0)} | {b('(a) toàn bộ', 7)} / {b('(a) toàn bộ', 8)} | {b('(b) không VSS', 0)} | {b('(b) không VSS', 7)} / {b('(b) không VSS', 8)} | "
             f"{b('(c) riêng VSS (tệp VSS thật + sửa) với ngưỡng của (b)', 0)} | {g(k if 'goc' in k else d, 'goc')} | {g(k, 'app_zalo_tin_nhan')} | {g(k, 'app_goi_ghi_lai')} | "
             f"{g(k, 'app_volte_ghi_cuoc_goi')} | {row(k, 'app_whatsapp_telegram', 2)} | {row(k, 'amrwb_12', 2)} | {row(d, 'vang03', 0)} | {row(d, 'on10', 2)} |")
p = os.path.join(C.DEM, "TONG_HOP_BIEN_THE.md")
open(p, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L)); print("->", p)
