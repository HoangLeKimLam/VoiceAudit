# -*- coding: utf-8 -*-
"""The bo (card.json + README.md) cho bo am cung v2 — tach khoi dung_am_cung_v2.py cho gon. Ham ghi() duoc goi sau khi dung xong."""
from __future__ import annotations

import datetime
import json
import os
import shutil
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
TEN_BO = "p2xamcung2"


def thong_ke(recs: list[dict]) -> dict:
    ac = [r["meta"]["am_cung"] for r in recs]
    return {
        "theo_loai": {f"{lg}_{lo}": n for (lg, lo), n in Counter((r["meta"]["lang"], a["loai"]) for r, a in zip(recs, ac)).most_common()},
        "theo_bo_goc": dict(Counter(a["bo_goc"] for a in ac)),
        "theo_chuyen_gia_dong_no": dict(Counter(d["chuyen_gia"] for a in ac for d in a["dong"]).most_common()),
        "theo_chuyen_gia_sat_nguong": dict(Counter(s["chuyen_gia"] for a in ac for s in a["sat_nguong"]).most_common()),
        "theo_lane": dict(Counter(ln for a in ac for ln in a["lane"]).most_common()),
        "theo_fold": {f"{lg}_f{f}": n for (lg, f), n in sorted(Counter((r["meta"]["lang"], a["fold"]) for r, a in zip(recs, ac)).items())},
        "nhan_tn_hc": dict(Counter(a["nhan_he_thong"]["tn_hc"] for a in ac)),
        "nhan_sp": dict(Counter(a["nhan_he_thong"]["sp"] for a in ac)),
        "nhan_max_hc": dict(Counter(a["nhan_he_thong"]["max_hc"] for a in ac)),
        "n_nhom_kenh": {lg: len({a["nhom"] for r, a in zip(recs, ac) if r["meta"]["lang"] == lg}) for lg in ("vi", "en")},
    }


def so_voi_v1(recs: list[dict]) -> dict:
    """Ban ghi v1 con / mat o v2 (theo id goc)."""
    p = os.path.join(BASE, "experts", "P2", "am_cung_v1", "manifest.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        v1 = {r["src"] for r in json.load(fh)}
    v2 = {r["src"] for r in recs}
    return {"v1": len(v1), "v1_con_trong_v2": len(v1 & v2), "v1_khong_con": sorted(v1 - v2), "moi_o_v2": len(v2 - v1)}


def lap_card(recs: list[dict], n_that: dict, thieu: list[str]) -> dict:
    return {"ten": "am_cung_v2", "lane": "P2", "ngay": datetime.date.today().isoformat(), "bo_du_lieu": f"data_labels/v6/{TEN_BO}/manifest.json",
            "vector": f"data_labels/v6/{TEN_BO}/vector_gop.npz (ids, src, X (N, 6144) = XLS-R gop tang 8 / 12 / 16, co_vector)",
            "nguon": "tệp thật (nhãn 01) của scrapevi / scrapeen / p2x_caovi — kênh không chuyên, giấy phép mở; «01 có khả năng»",
            "bo_ra": "10 nhóm kênh vi + 12 nhóm kênh en giữ riêng (tập đo chung, lanes/P2/nguong_gop/GIU_RIENG.md); tệp K1 04",
            "cau_hinh_cham": "GPU fp32; nhãn và điểm giải mã lại từ scores.npz bằng lanes/P2/nguong_gop (khớp nhãn e2e 3 380 / 3 381 tệp)",
            "dinh_nghia": {"no": "bị gán 02 / 03 ở điểm F theo ngưỡng tự nhiên tính lại sau câu 7 (tn_hc) hoặc theo ngưỡng sản phẩm hiện có (sp)",
                           "sat_nguong": "không nổ, nhưng điểm một kênh (quy về độ dài tham chiếu như lencal) ≥ ngưỡng tự nhiên ở ngân sách gấp đôi F "
                                         "(f03 0,02 · freg 0,06 · fh 0,01)"},
            "n_ban_ghi": len(recs), "n_tep_that_xet": n_that, "thieu_vector": thieu, **thong_ke(recs), "so_voi_v1": so_voi_v1(recs),
            "fold": "crc32(meta.person) % 5, meta.person = nhóm kênh (= fold mà sản phẩm định tuyến)",
            "luat_dung": "mô hình fold k chỉ học bản ghi am_cung.fold != k; số trên scrape* / p2x_caovi sau đó phải chấm bằng định tuyến fold; "
                         "không học, không chọn ngưỡng trên nhóm giữ riêng",
            "tai_tao": "bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/am_cung/dung_am_cung_v2.py"}


def lap_readme(card: dict) -> str:
    v1 = card["so_voi_v1"]
    L = ["# Bộ âm cứng v2 (P2)", "",
         f"Tệp thật (nhãn 01) của ghi âm ngoài đời mà hệ thống báo nhầm hoặc chấm sát ngưỡng, kèm dòng báo, kênh sát ngưỡng, fold và vector. "
         f"Ngày {card['ngay']}. Mã: `lanes/P2/am_cung/dung_am_cung_v2.py`.", "",
         "## Dùng thế nào", "",
         f"- Dữ liệu: `{card['bo_du_lieu']}` (H1) + `nguyen_ban/*.wav` (cả tệp, 16 kHz mono). Mọi bản ghi nhãn 01, `edits = []`.",
         f"- Vector: `{card['vector']}`.",
         "- `meta.am_cung.loai`: `no` (hệ thống báo nhầm) hoặc `sat_nguong`.",
         "- `meta.am_cung.dong[]` (chỉ loại `no`): `chuyen_gia`, `lane`, `level2`, `pham_vi` (`doan` có `start` / `end` giây; `ca_tep`), `diem`.",
         "- `meta.am_cung.sat_nguong[]`: `chuyen_gia`, `lane`, `diem`, `nguong_F`, `nguong_sat`; kênh đoạn có thêm `kenh_am`, `t_dinh_s` (khung điểm cao nhất).",
         "- `meta.am_cung.nhan_he_thong`: nhãn theo `sp` (ngưỡng sản phẩm hiện có), `tn_hc` (ngưỡng tự nhiên sau câu 7), `max_hc`, `gop_hc` (ngưỡng có tính tệp thật ngoài đời).",
         f"- **Luật:** {card['luat_dung']}.", "",
         "## Định nghĩa", "",
         f"- **no:** {card['dinh_nghia']['no']}.",
         f"- **sat_nguong:** {card['dinh_nghia']['sat_nguong']}.",
         f"- Bỏ ra: {card['bo_ra']}.",
         f"- Cấu hình chấm: {card['cau_hinh_cham']}. Số nộp int8 trên CPU chưa chạy.", "",
         "## Thống kê", "",
         f"- {card['n_ban_ghi']} bản ghi trên {card['n_tep_that_xet']} tệp thật được xét · nhóm kênh {card['n_nhom_kenh']}",
         f"- Theo (ngôn ngữ, loại): {card['theo_loai']}",
         f"- Theo bộ gốc: {card['theo_bo_goc']}",
         f"- Chuyên gia của dòng nổ: {card['theo_chuyen_gia_dong_no']}",
         f"- Chuyên gia sát ngưỡng: {card['theo_chuyen_gia_sat_nguong']}",
         f"- Theo lane (số tệp): {card['theo_lane']}",
         f"- Theo fold: {card['theo_fold']}",
         f"- Nhãn hệ thống: sp {card['nhan_sp']} · tn_hc {card['nhan_tn_hc']} · max_hc {card['nhan_max_hc']}",
         f"- Thiếu vector: {len(card['thieu_vector'])} bản ghi (`co_vector = False`)."]
    if v1:
        L += [f"- So với v1: {v1['v1_con_trong_v2']} / {v1['v1']} tệp v1 còn trong v2; {len(v1['v1_khong_con'])} tệp không còn "
              f"(nhóm giữ riêng hoặc không còn nổ sau câu 7); {v1['moi_o_v2']} tệp mới."]
    L += ["", "## Giới hạn", "",
          "- Nhãn 01 của bản cào không chắc chắn: một số tệp có thể đã qua hậu kỳ thật. Chưa nghe kiểm từng tệp.",
          "- Điểm GPU fp32; cấu hình phát hành int8 trên CPU đổi nhãn khoảng 7 % tệp ngoài đời (`lanes/P2/nguong_gop/SO_INT8_FP32.md`).",
          "- Tệp `kieu_goc` khác `nguyen_ban` là bản qua khử ồn đơn sơ cả tệp của ứng dụng (WebRTC NS mức ≤ 2, giả lập): nhãn 01."]
    return "\n".join(L) + "\n"


def ghi(recs: list[dict], n_that: dict, thieu: list[str], ex_dir: str, data_dir: str) -> None:
    """Lap het chuoi truoc (loi tuan tu hoa -> khong de lai tep do dang), roi moi ghi. ex_dir la tai lieu sinh tu dong, ghi lai duoc."""
    card = lap_card(recs, n_that, thieu)
    noi_dung = {"manifest.json": json.dumps(recs, ensure_ascii=False, indent=1), "card.json": json.dumps(card, ensure_ascii=False, indent=1),
                "README.md": lap_readme(card)}
    os.makedirs(ex_dir, exist_ok=True)
    for ten, s in noi_dung.items():
        with open(os.path.join(ex_dir, ten), "w", encoding="utf-8") as fh:
            fh.write(s)
    shutil.copyfile(os.path.join(ex_dir, "README.md"), os.path.join(data_dir, "README.md"))
    print(noi_dung["README.md"])
