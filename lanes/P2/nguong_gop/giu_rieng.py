# -*- coding: utf-8 -*-
"""TAP DO CHUNG «ghi am ngoai doi chua thay» (P0 tra loi cau 3, 01/12): nhom kenh GIU RIENG - khong lane nao hoc, khong chon nguong / mo hinh.

Luat (dat truoc khi xem ket qua, giong nhau cho moi ngon ngu): zlib.crc32('giu_rieng:<nhom>') % 3 == 0, <nhom> = meta.person (= nhom kenh).
  vi : chi 37 nhom kenh MOI (p2x_caovi; luat chon 30/11) - 8 nhom scrapevi cu khong giu rieng (da dung hoc tu truoc).
  en : moi nhom kenh cua scrapeen (bo da loc tap khoa ban 2) - them 01/12 theo cau 3.
Ra: lanes/P2/nguong_gop/giu_rieng.json (danh sach cho P0) + GIU_RIENG.md.
CLI: python lanes/P2/nguong_gop/giu_rieng.py [selftest]"""
from __future__ import annotations

import csv
import json
import os
import sys
import zlib
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LAB = os.path.join(BASE, "data_labels", "v6")
OUT = os.path.dirname(os.path.abspath(__file__))
BO_GIU = {"p2x_caovi": "vi", "scrapeen": "en"}         # bo -> ngon ngu ap luat
BO_SUA = {"p2x_caovisua": "p2x_caovi"}                  # ban sua thuoc nhom kenh cua bo goc


def la_giu_rieng(nhom: str) -> bool:
    """Ham thuan: nhom kenh co thuoc tap do chung khong (khong xet bo / ngon ngu)."""
    return zlib.crc32(f"giu_rieng:{nhom}".encode("utf-8")) % 3 == 0


def giu_rieng_cua(bo: str, nhom: str) -> bool:
    """Ban ghi cua bo <bo> voi nhom kenh <nhom> co bi giu rieng khong (scrapevi cu: khong)."""
    goc = BO_SUA.get(bo, bo)
    return goc in BO_GIU and la_giu_rieng(str(nhom))


def ten_kenh() -> dict[str, str]:
    p = os.path.join(BASE, "data", "scrape", "channels_whitelist.tsv")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        return {r["channel_id"]: r["channel_name"] for r in csv.DictReader(fh, delimiter="\t")}


def lap_danh_sach() -> list[dict]:
    ten = ten_kenh()
    out = []
    for bo, lang in BO_GIU.items():
        with open(os.path.join(LAB, bo, "manifest.json"), encoding="utf-8") as fh:
            items = json.load(fh)
        g: dict[str, dict] = defaultdict(lambda: {"n_tep": 0, "kenh": set(), "fold": set()})
        for it in items:
            m = it["meta"]
            g[m["person"]]["n_tep"] += 1
            g[m["person"]]["kenh"].add((m.get("scrape") or {}).get("channel_id") or "")
            g[m["person"]]["fold"].add(m.get("fold"))
        for nhom in sorted(g):
            if not la_giu_rieng(nhom):
                continue
            kenh = sorted(k for k in g[nhom]["kenh"] if k)
            out.append({"lang": lang, "bo": bo, "nhom": nhom, "channel_id": kenh, "ten_kenh": [ten.get(k, "") for k in kenh],
                        "n_tep": g[nhom]["n_tep"], "fold": sorted(f for f in g[nhom]["fold"] if f is not None)})
    return out


def bao_cao(ds: list[dict]) -> list[str]:
    L = ["# Tập đo chung «ghi âm ngoài đời chưa thấy» — nhóm kênh giữ riêng\n",
         "Luật (chọn trước khi xem kết quả): `zlib.crc32('giu_rieng:<nhóm kênh>') % 3 == 0`, nhóm kênh = `meta.person`. "
         "Tiếng Việt: chỉ 37 nhóm kênh mới (`p2x_caovi`, cùng bản sửa `p2x_caovisua`). Tiếng Anh: mọi nhóm của `scrapeen` (bộ đã lọc tập khoá bản 2).\n",
         "Dùng: không lane nào học, không chọn ngưỡng hay mô hình; mỗi bản đã chốt chạy một lần (P0, câu 3 ngày 01/12). "
         "Mã kiểm: `lanes/P2/nguong_gop/giu_rieng.py` (`giu_rieng_cua(bo, nhom)`).\n"]
    for lang in ("vi", "en"):
        d = [x for x in ds if x["lang"] == lang]
        L += [f"\n## {lang}: {len(d)} nhóm kênh, {sum(x['n_tep'] for x in d)} tệp\n", "| Nhóm kênh | channel_id | Tên kênh | Số tệp |", "|---|---|---|---|"]
        L += [f"| `{x['nhom']}` | {', '.join(x['channel_id']) or '—'} | {', '.join(t for t in x['ten_kenh'] if t) or '—'} | {x['n_tep']} |" for x in d]
    return L


def selftest() -> None:
    assert la_giu_rieng("x") == (zlib.crc32(b"giu_rieng:x") % 3 == 0)
    assert not giu_rieng_cua("scrapevi", "bat_ky")
    nhom = next(f"n{i}" for i in range(100) if la_giu_rieng(f"n{i}"))
    assert giu_rieng_cua("p2x_caovisua", nhom) and giu_rieng_cua("scrapeen", nhom) and not giu_rieng_cua("natvi", nhom)
    print("giu_rieng selftest dat")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
        return 0
    ds = lap_danh_sach()
    with open(os.path.join(OUT, "giu_rieng.json"), "w", encoding="utf-8") as fh:
        json.dump(ds, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "GIU_RIENG.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(bao_cao(ds)) + "\n")
    for lang in ("vi", "en"):
        d = [x for x in ds if x["lang"] == lang]
        print(lang, len(d), "nhom", sum(x["n_tep"] for x in d), "tep")
    return 0


if __name__ == "__main__":
    sys.exit(main())
