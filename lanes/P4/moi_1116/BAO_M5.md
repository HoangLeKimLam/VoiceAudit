# M5 — ổn định 7b en bằng TB 5 seed LoRA cột xoá (27/11/2026)

Long 27/11: «… tiếp tục đến việc ổn định các req đi»; GPU chỉ cuda0.

## Vì sao

- 7b en của ứng viên đạt (0,678) nhưng một nền chỉ 0,660; sàn nhiễu thước cột xoá en ±0,05–0,09 mỗi lần học lại (`voiceaudit-p4-ruler-noise-floor`).
- Bước làm 7b en ổn định trước đây chính là gộp TB logit 3 seed LoRA (B3, P(Δ>0) 0,94). M5 = cùng công thức, thêm seed 3, 4 (cùng bảng `tam_b2`, cùng cấu hình), để giảm phần phương sai do seed.
- Không đổi dữ liệu, không đổi kiến trúc ⇒ không thêm rủi ro báo nhầm theo cơ chế mới.

## Cổng (viết 27/11 TRƯỚC khi có số; `experts/P4/n1126/kiem/cong_m5.py`)

Natvi (thước cuối 3 nền, so M3 ứng viên):
1. 7b en: nền thấp nhất ≥ M3 và TB ≥ M3 − 0,005.
2. Bootstrap tệp: P(7b en ≥ 0,65) ≥ M3 và phân vị 5 % ≥ M3.
3. 7a vi / en, 7b vi, 10g vi / en, 11g vi / en ≥ −0,005.
4. Vu oan vi / en ≤ +1.

Bộ thực tế (nền vft4v, so `tt_rows_w6b2m3`):
5. Gộp vu oan vi / en tăng ≤ 1 điểm %.
6. Gộp xoá vi / en không giảm quá 1 điểm %.
7. Không ô bắt nào tụt > 2 điểm % và > 1 tệp.

## Chuỗi job (`9m5_*`, chỉ cuda0)

`9m5_3{3,4}{0..4}` học seed 3, 4 → `9m5_40_nat` → `9m5_5{3,4}` chấm dày 18 bộ → `9m5_60_tt` → `dem/N1127_M5_TC.md`.

## Kết quả

(chưa có)
