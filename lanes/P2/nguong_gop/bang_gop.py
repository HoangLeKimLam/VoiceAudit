# -*- coding: utf-8 -*-
"""Lap bao cao KET_QUA_NGUONG_GOP.md tu ket qua cua mo_phong.py (tach rieng de mo_phong.py gon)."""
from __future__ import annotations

import numpy as np

import mo_phong as MP
import nguong as NG

TEN_CD = {"sp": "sản phẩm (ngưỡng v9F, nhãn cũ) — nhãn e2e thật", "tn_hc": "ngưỡng tự nhiên (nhãn mới), đầu cả tệp theo xác suất hiệu chỉnh",
          "tn_diem": "ngưỡng tự nhiên, đầu cả tệp theo luật điểm", "gop_hc": "**gộp 4 kênh đoạn**, đầu cả tệp theo xác suất hiệu chỉnh",
          "gop_diem": "**gộp cả 6 kênh** (luật điểm)", "max_hc": "*max* 4 kênh đoạn, đầu cả tệp theo xác suất hiệu chỉnh",
          "max_diem": "*max* cả 6 kênh (luật điểm)"}
TEN_KIEU = {"tn": "tự nhiên", "gop": "**gộp**", "max": "*max*"}
TEN_NS = {"F": "điểm F (f03 0,01 · freg 0,03 · fh 0,005)", "ns3": "ngân sách 3 (f03 0,005 · freg 0,005 · fh 0,0025)"}
TEN_KENH = {"ghep": "ghép", "xoa": "xoá", "den": "khử ồn đoạn", "voi": "đổi giọng đoạn", "nen": "khử ồn cả tệp", "giong": "đổi giọng cả tệp"}
HDR = "| Cách đặt ngưỡng | Req 1 | Req 2 (bản sửa → 02/03) | Req 3 | **Req 4** (tệp thật → 02/03) | Req 9 (04) |\n|---|---|---|---|---|---|"


def bang_nguong(KQ: dict) -> list[str]:
    L = ["\n## 1. Ngưỡng (trung bình 5 fold; min–max)\n",
         f"Quần thể đặt ngưỡng: tệp thật tự nhiên {dict(KQ['n_tu_nhien'])}; tệp thật ngoài đời gộp thêm {dict(KQ['n_quan_the'].get('b0', {}))} "
         "(không gồm nhóm giữ riêng, không gồm K1 04; điểm kênh đoạn quy về độ dài tham chiếu bằng nghịch đảo lencal).\n"]
    for ns in MP.NGAN_SACH:
        L += [f"\n**{TEN_NS[ns]}**\n", "| Kênh | vi tự nhiên | vi gộp | vi max | en tự nhiên | en gộp | en max |", "|---|---|---|---|---|---|---|"]
        for k in NG.KHOA:
            cot = []
            for lg in ("vi", "en"):
                for T in (KQ[ns]["T"][kieu] for kieu in MP.KIEU):
                    v = [T[(lg, f)][k] for f in range(5) if (lg, f) in T]
                    cot.append(f"{np.mean(v):.3f} ({min(v):.3f}–{max(v):.3f})")
            L.append(f"| {TEN_KENH[k]} | " + " | ".join(cot) + " |")
    return L


def bang_tu_nhien(KQ: dict) -> list[str]:
    L = ["\n## 2. OOF tập tự nhiên (natvi / naten, nhãn đã sửa theo câu 7) — cùng thước với `ghep_thu` (luật điểm, không vùng xám)\n",
         "| Bộ | Ngân sách | Ngưỡng | Req 1 | Req 2 | Req 3 | **Req 4** | Req 9 | vu oan do khử ồn đoạn | vu oan do đổi giọng cả tệp |", "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda m, k: f"{m.get(k, float('nan')):.3f}"                                       # noqa: E731
    for s in sorted(KQ["F"]["oof"]["tn"]):
        for ns in MP.NGAN_SACH:
            for cach in MP.KIEU:
                o = KQ[ns]["oof"][cach][s]
                m = o["m"]
                L.append(f"| {s} | {ns} | {TEN_KIEU[cach]} | {f(m, '1')} | {f(m, '2')} | {f(m, '3')} | **{f(m, '4')}** | {f(m, '9')} | "
                         f"{100 * o['fa'].get('02_nen_cuc_bo', 0):.1f} % | {100 * o['fa'].get('02_giong_toan_cuc/toan', 0):.1f} % |")
    return L


def bang_ngoai_doi(teps: list, KQ: dict, tap: dict, tieu_de: str) -> list[str]:
    L = [f"\n## {tieu_de}\n", "Khoảng 95 % (trong ngoặc) lấy mẫu lại theo nhóm kênh. Tệp K1 04 không tính vào mẫu số (như `e2e_test.contract_metrics`).\n"]
    for ten, chon in tap.items():
        if not chon:
            continue
        sp = MP.chi_tieu(chon, {t.id: (KQ["sp"][t.id], []) for t in chon})
        L += [f"\n### {ten}: {len(chon)} tệp ({sum(t.exp == '01' for t in chon)} thật, {sum(t.exp in MP.ED for t in chon)} bản sửa)\n", HDR,
              MP.dong_chi_tieu(TEN_CD["sp"], sp)]
        for ns in MP.NGAN_SACH:
            L.append(f"| *{TEN_NS[ns]}* | | | | | |")
            for cd in MP.CHE_DO:
                L.append(MP.dong_chi_tieu(TEN_CD[cd], MP.chi_tieu(chon, KQ[ns]["nhan"][cd])))
    return L


def bang_kenh_va_loai(teps: list, KQ: dict, tap: dict) -> list[str]:
    L = ["\n## 4. Vu oan tệp thật ngoài đời theo kênh, và mức bắt theo loại bản sửa (điểm F)\n",
         "Kênh: số tệp thật bị gán 02/03 có dòng của kênh đó (một tệp có thể có nhiều kênh).\n"]
    for ten, chon in tap.items():
        cs = {cd: MP.chi_tieu(chon, KQ["F"]["nhan"][cd]) for cd in MP.CHE_DO}
        kenh = sorted({k for c in cs.values() for k in c["fa"]})
        L += [f"\n**{ten}** — vu oan theo kênh\n", "| Kênh (cấp 2) | " + " | ".join(MP.CHE_DO) + " |", "|---|" + "---|" * len(MP.CHE_DO)]
        L += [f"| {k} | " + " | ".join(str(cs[cd]["fa"].get(k, 0)) for cd in MP.CHE_DO) + " |" for k in kenh]
        loai = sorted({k for c in cs.values() for k in c["kind"]})
        if loai:
            L += [f"\n**{ten}** — mức bắt theo loại bản sửa\n", "| Loại | " + " | ".join(MP.CHE_DO) + " |", "|---|" + "---|" * len(MP.CHE_DO)]
            L += [f"| {k} | " + " | ".join(MP.ti_le(*cs[cd]["kind"][k]) for cd in MP.CHE_DO) + " |" for k in loai]
    return L


def lap_bao_cao(teps: list, KQ: dict, L0: list[str], tap_chinh: dict, tap_giu: dict | None) -> list[str]:
    L = ["# P2 · Ngưỡng gộp tệp thật ngoài đời cho 6 kênh (P0 câu 2 và câu 7, 01/12)\n",
         "Tạo bởi `lanes/P2/nguong_gop/mo_phong.py`. Điểm: lượt e2e GPU fp32 (`_p2_scrape_all_gpu`, `_p2_caovi2_gpu`, `_p2_caovisua2_gpu`) giải mã lại "
         "bằng đúng hàm sản phẩm (`detect.decode_file`, `fusion.decode_regions`, `rowmerge.merge`, `fusion.cap_rows`) + luật hồ sơ (`ticket.to_ticket_rows_full`), "
         "lencal áp lên ngưỡng như sản phẩm. Tập tự nhiên: OOF `fuse1` / `h2` qua `fuse9.Ctx9` (như `ghep_thu`). "
         "Ngưỡng gộp của fold k = phân vị 1 − ngân sách của tệp thật tự nhiên **và** tệp thật ngoài đời cùng ngôn ngữ ở các fold ≠ k (nhóm kênh: `crc32(person) % 5`, "
         "đúng fold mà sản phẩm định tuyến); điểm kênh đoạn của tệp ngoài đời quy về độ dài tham chiếu bằng nghịch đảo lencal với sigma của **fold đích**. "
         f"Ngưỡng *max* = lớn hơn giữa ngưỡng tự nhiên và ngưỡng chỉ trên tệp ngoài đời (cần ≥ {MP.N_MIN_NGOAI} tệp, không thì giữ ngưỡng tự nhiên): "
         "giữ ngân sách trên **cả hai** quần thể. Nhóm kênh giữ riêng không vào quần thể và không có trong các bảng chính.\n",
         f"Bỏ qua: {KQ['bo_qua'] or 'không'}.\n"]
    L += L0 + bang_nguong(KQ) + bang_tu_nhien(KQ)
    L += bang_ngoai_doi(teps, KQ, tap_chinh, "3. Ghi âm ngoài đời (không gồm nhóm giữ riêng) — tệp thật và bản sửa của chúng")
    L += bang_kenh_va_loai(teps, KQ, tap_chinh)
    if tap_giu:
        L += bang_ngoai_doi(teps, KQ, tap_giu, "5. TẬP ĐO CHUNG — nhóm kênh giữ riêng (chạy một lần)")
    return L
