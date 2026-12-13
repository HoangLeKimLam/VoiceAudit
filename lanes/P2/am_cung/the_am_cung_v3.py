# -*- coding: utf-8 -*-
"""The bo (card.json + README.md) cho bo am cung v3 — dung lai the_am_cung_v2 (thong ke, khung README), doi ten / nguon va so voi v2."""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
import sys  # noqa: E402

sys.path.insert(0, HERE)
import the_am_cung_v2 as TH2  # noqa: E402

TEN_BO = "p2xamcung3"
TAI_TAO = "bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/am_cung/dung_am_cung_v3.py"


def so_voi_v2(recs: list[dict]) -> dict:
    """Ban ghi v2 con / mat o v3 (theo id goc)."""
    p = os.path.join(BASE, "experts", "P2", "am_cung_v2", "manifest.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        v2 = {r["src"] for r in json.load(fh)}
    v3 = {r["src"] for r in recs}
    moi_theo_bo = dict(Counter(r["meta"]["am_cung"]["bo_goc"] for r in recs if r["src"] not in v2))
    return {"v2": len(v2), "v2_con_trong_v3": len(v2 & v3), "v2_khong_con": sorted(v2 - v3), "moi_o_v3": len(v3 - v2), "moi_theo_bo": moi_theo_bo}


def lap_card(recs: list[dict], n_that: dict, thieu: list[str]) -> dict:
    c = TH2.lap_card(recs, n_that, thieu)
    c.update({"ten": "am_cung_v3", "bo_du_lieu": f"data_labels/v6/{TEN_BO}/manifest.json",
              "vector": f"data_labels/v6/{TEN_BO}/vector_gop.npz (ids, src, X (N, 6144) = XLS-R gop tang 8 / 12 / 16, co_vector)",
              "nguon": "tệp thật (nhãn 01) của scrapevi / scrapeen / p2x_caovi / p2x_caoen — kênh không chuyên, giấy phép mở; «01 có khả năng»",
              "bo_ra": c["bo_ra"].replace("; tệp K1 04", "") + "; p2x_caoen: nhóm có crc32('giu_rieng:<nhom>') % 3 == 0 (cùng luật, chờ P0 chốt "
                       "đưa bộ vào giu_rieng.BO_GIU); tệp K1 04",
              "cau_hinh_cham": c["cau_hinh_cham"] + "; p2x_caoen giải mã lại bằng cùng ngưỡng lưu trong .tmp_v6/cache/p2_nguong_gop.pkl "
                               "(kiểm: giải mã lại tệp cũ khớp pkl 100 %)",
              "luat_dung": c["luat_dung"].replace("scrape* / p2x_caovi", "scrape* / p2x_caovi / p2x_caoen"),
              "so_voi_v1": {}, "so_voi_v2": so_voi_v2(recs), "tai_tao": TAI_TAO})
    return c


def lap_readme(card: dict) -> str:
    s = TH2.lap_readme(card).replace("# Bộ âm cứng v2 (P2)", "# Bộ âm cứng v3 (P2)").replace("dung_am_cung_v2.py", "dung_am_cung_v3.py")
    v2 = card["so_voi_v2"]
    if v2:
        dong = (f"- So với v2: {v2['v2_con_trong_v3']} / {v2['v2']} tệp v2 còn trong v3; {len(v2['v2_khong_con'])} tệp không còn; "
                f"{v2['moi_o_v3']} tệp mới, theo bộ gốc {v2['moi_theo_bo']}.")
        s = s.replace("\n\n## Giới hạn", f"\n{dong}\n\n## Giới hạn")
    return s


def ghi(recs: list[dict], n_that: dict, thieu: list[str], ex_dir: str, data_dir: str) -> None:
    """Lap het chuoi truoc roi moi ghi (khong de lai tep do dang)."""
    card = lap_card(recs, n_that, thieu)
    noi_dung = {"manifest.json": json.dumps(recs, ensure_ascii=False, indent=1), "card.json": json.dumps(card, ensure_ascii=False, indent=1),
                "README.md": lap_readme(card)}
    os.makedirs(ex_dir, exist_ok=True)
    for ten, s in noi_dung.items():
        with open(os.path.join(ex_dir, ten), "w", encoding="utf-8") as fh:
            fh.write(s)
    shutil.copyfile(os.path.join(ex_dir, "README.md"), os.path.join(data_dir, "README.md"))
    print(noi_dung["README.md"])
