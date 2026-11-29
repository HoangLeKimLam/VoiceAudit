# G6TT — bộ thực tế cho cột ghép G6NT (ổn định 7a vi) (27/11/2026)

Long 27/11: «đo 7a đi, khoan chạy cuda 0, để 7b trước» → «cập nhật đi, sau đó làm».

## Vì sao

`dem/N1127_DO_7A.md` (CONTEXT #433): với ứng viên + A1R, 7a vi đạt chắc khi bỏ VSS (0,818, P 0,97) nhưng thành đồng xu nếu P0 tính cả VSS (0,799, P 0,48). Thay `bg` bằng LoRA G6N trong cột ghép (G6NT) + A1R: 7a vi 0,830 / 0,824 (P 1,00 cả hai kịch bản), Req 11 hệ thống vi ≥ 0,81, 7b không đổi; đổi lại Req 4 vi (bỏ VSS) 5,56 → 5,91 %. G6 / G6N từng trượt vì báo nhầm ⇒ phải qua bộ thực tế trước khi nhận.

## Natvi (đã đo, ghi lại làm điều kiện nhận)

- 7a vi P(đạt) ≥ 0,95 ở cả hai kịch bản VSS: **đạt** (1,00 / 1,00).
- Req 11 hệ thống vi ≥ 0,80: **đạt** (0,815 / 0,810).
- 7b vi / en không đổi: **đạt**.
- Req 4 vi (bỏ VSS) tăng ≤ 0,5 điểm %: **đạt** (+0,35).

## Cổng bộ thực tế (viết 27/11 TRƯỚC khi có số; `experts/P4/n1127/g6tt/cong.py`)

So `tt_rows_w6b2m3` (FBGE_FTBE), nền vft4v, 18 bộ:
5. Vu oan tệp thật vi ngoài miền (`p4_that_ngoai_*` vi + `p4_tepdai_dev_vi`): tổng tăng ≤ 2 tệp, không bộ nào tăng > 1 tệp.
6. Gộp vu oan vi / en tăng ≤ 1 điểm %.
7. Gộp bắt ghép (thay + chèn) vi không giảm.
8. Không ô bắt nào tụt > 2 điểm % và > 1 tệp.
9. Không ô điều kiện kênh (ghép vi) rơi từ ≥ ×0,6 xuống < ×0,6.

## Cách dựng

- `experts/P4/n1127/g6tt/g6tt.py`: bản sao logic `v18.tt_bang`, chỉ thay thành viên gộp muộn cột ghép `bg` → G6N (vi: `kh.cot0_moi`; en: `S.gop` tại đỉnh với `GE.hs_en`). **Kiểm 27/11:** dựng lại cột ghép vi natvi khớp `oof/fbg3_g6nt_vft4v` trên 5 200 tệp (max |Δ| 4,9e-4, 0 tệp lệch > 1e-3).
- Chuỗi job: `9g6_10_day` (GPU 2 900, chấm dày `_g6n` trên 18 bộ; xích SAU chuỗi M5 theo lời Long) → `9g6_20_tt` (CPU) → `dem/N1127_G6TT.md`.

## Kết quả

(chưa có)
