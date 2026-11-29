# B3V — cột xoá chấm dày từ mô hình B4V, chỉ tiếng Việt (26/11/2026)

Đề xuất B3 trong `HUONG_FABLE_2611.md`; Long 26/11: «chạy toàn bộ lần lượt, xếp lên cuda0».

## Vì sao

- DAY_TB (+0,055) và DM3L (+0,042) nâng 7b vi trên natvi nhưng trượt bộ thực tế vì báo nhầm tệp thật vi ngoài miền (vlsp2, fosd) và ô kênh vi xoá.
- B4V (LoRA W6B2 + 4 908 mẫu sạch vi ngoài miền) trượt khi dùng làm cột neo ứng viên, nhưng giảm báo nhầm vi 29 → 27 và làm tụt en. Chưa ai đo cột chấm dày dựng từ B4V.

## Công thức (định trước)

- Chấm dày `_w6b4v` (seed 0, mô hình fold của tệp) trên mọi tệp natvi / naten (`n1122/day_tb/dn.py --tatca`).
- Cột dày = `dm.py cot --ra db4v --tags _w6b4v` (Q75 theo ngôn ngữ / fold, như DM3).
- **db4vv**: vi = cột dày; en = cột xoá ứng viên `h6w6b2m3_<s>` y nguyên. **db4vlv**: như db4vv nhưng vi nhân đầu LOAI (`ap.ap_dung`, như DM3L).
- Bộ thực tế: cùng phép, en dùng `ft8_tt.ftbe` của ứng viên (`experts/P4/n1126/b3v/b3v.py`).
- Một seed (sàng lọc). Qua cả natvi + thực tế thì mới học seed 1, 2 của B4V.

## Cổng (viết 26/11 TRƯỚC khi có số; `b3v.py cong`)

Natvi, so ứng viên W6B2M3, thước cuối 3 nền:
1. 7b vi TB ≥ +0,02 và dương ở ≥ 2/3 nền.
2. 7a vi, 10g vi, 11g vi ≥ −0,005; 7b en ≥ −0,005.
3. Vu oan vi (vg + v03, tổng 3 nền) ≤ +1.

Bộ thực tế (nền vft4v, 18 bộ, so `tt_rows_w6b2m3`) — chỉ cho nhánh qua natvi:
5. Vu oan tệp thật vi ngoài miền (`p4_that_ngoai_*` vi + `p4_tepdai_dev_vi`): tổng không tăng, không bộ nào tăng > 1 tệp.
6. Gộp vu oan vi tăng ≤ 1 điểm %.
7. Gộp xoá vi không giảm.
8. Không ô bắt nào tụt > 2 điểm % và > 1 tệp.

Lưu ý: `p4_hoc_am_ngoai` đã vào học B4V ⇒ không dùng bộ S4 để đo B3V.

## Chuỗi job

`9k6_20_b3_dn` (GPU) → `9k6_21_b3_nat` (CPU, cổng 1–3) → `9k6_22_b3_ttday` (GPU, chỉ khi có nhánh qua) → `9k6_23_b3_tt` (CPU, cổng 5–8) → `dem/N1126_B3V_TC.md`.

## Kết quả

(chưa có)
