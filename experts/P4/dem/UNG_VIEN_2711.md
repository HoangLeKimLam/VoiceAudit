# Ứng viên P4 từ 27/11/2026: FBGME3_W6B2M3 + A1R

Long nhận 27/11 (CONTEXT #431): «Nhận A1R». Thay FBGME3_W6B2M3 (22/11, `UNG_VIEN_2211.md` — mọi cột, mô hình, cách dựng giữ nguyên). Ngân sách giữ **0,5 % mỗi kênh cho cả vi và en** (Long 27/11: «giữ 0.5»; không dùng bản en 0,45 %).

## 1. Thay đổi duy nhất

Bộ chọn mép dòng ghép (A1, `experts/P4/giai_ma_hoc.py`) trong giải mã A2X **học lại trên chính bound của ứng viên** (`gt_p4_w6b2m3_<s>_ns005` @ 0,5 %), thay mô hình học 10/11 trên `gt_p4_vft4v_ns004` (cột ghép cũ, 0,4 %).

- Không thêm / bỏ dòng ⇒ tệp bị báo, vu oan, 7b, 10x, Req 4 y nguyên; chỉ đổi mép dòng ghép.
- Bộ thực tế (`bao_kv`: `decode_file` + `edit_detected`) không dùng A1 ⇒ mọi ô ở đó y nguyên.
- Cổng GMH (`lanes/P4/moi_1116/BAO_GMH.md`) trượt mục «10g vi ≥ +0,02» nhưng mọi chỉ số khác không giảm; Long nhận như một cải thiện thuần.

## 2. Số (thước cuối P0, TB 3 nền; vi = natvi (b) không VSS, en = naten)

| | vi: W6B2M3 → + A1R | en: W6B2M3 → + A1R |
|---|---|---|
| 7a F1 ghép | 0,8170 → **0,8182** | 0,8597 → **0,8624** |
| 7b F1 xoá | 0,4695 → 0,4693 | 0,6783 → 0,6783 |
| Req 11 **hệ thống** (`req_check`, mọi loại sửa) | 0,7951 ❌ → **0,8145 ✅** | 0,8488 → **0,8590** |
| Req 11 phần P4 (ghép) | 0,8099 → **0,8332** | 0,8521 → **0,8675** |
| Req 10 hệ thống (`req_check`) | 0,4681 → 0,4707 | 0,6630 → 0,6662 |
| Req 10 phần P4 (ghép + xoá gộp) | 0,5787 → 0,5823 | 0,7564 → 0,7613 |
| (chẩn đoán) 10 mốc ghép / 10 mốc xoá | 0,713 → 0,719 / 0,342 | 0,831 → 0,839 / 0,618 |
| Req 4 (hệ thống) | 5,56 % | 3,03 % |

Cách đọc chỉ tiêu (CONTEXT #428): Req 10 / 11 của P0 là số GỘP mọi loại sửa; «phần P4» đo cùng hàm P0 chỉ trên thao tác ghép / xoá. Bảng độ chắc theo đúng `req_check`: `experts/P4/dem/N1127_CHI_TIEU_P0.md`.

## 3. Hiện vật thêm

| Hiện vật | Đường dẫn | Ghi chú |
|---|---|---|
| Mô hình A1R theo nền (OOF theo fold + `full`) | `experts/P4/cache/giai_ma_hoc_w6b2m3_{vft4v,vft4vs1,vft4vs2}_ns005.pkl` | HGB hồi quy IoU, cấu hình khoá 09/11; `models["khong_ft"]["oof"][k]` cho OOF, `["full"]` cho bản nộp |
| Mã dựng | `experts/P4/n1126/gmh/gmh.py hoc --s <s>` (= `giai_ma_hoc.hoc(bound, 0.005)`) | CPU ≈ 2 phút / nền |
| Cách áp | đặt `kenh_cap_dai.ZA1_PKL` = tệp A1R của nền trước `wx.giai_ma("A2X")` (xem `experts/P4/n1126/kiem/on_dinh.py ghi_rec`) | `thuoc_cuoi/tc.py` gốc vẫn dùng ZA1 cũ — muốn số A1R thì chạy `on_dinh.py rec --bien A1R_<s>` |

## 4. Rủi ro còn treo

- 7a vi phụ thuộc quyết định VSS của P0 (tính cả VSS: 0,797, đồng xu).
- 7b en: nền thấp nhất 0,660; M5 (5 seed LoRA cột xoá) đang chạy để ổn định (`lanes/P4/moi_1116/BAO_M5.md`).
- Req 4 en 3,03 % (thừa 1 tệp, đồng xu); giữ ngân sách 0,5 % để không làm 2 ô điều kiện en (xoá qua app gọi, Zalo) tụt dưới ×0,60.
