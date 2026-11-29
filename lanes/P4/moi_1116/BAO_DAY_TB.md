# DAY_TB — cột xoá = trung bình điểm DÀY của LoRA đoạn dài (bỏ neo ứng viên H6)

Viết 22/11 ~09:27, **TRƯỚC khi có số thước cuối**. Long 22/11: «research nhiều hướng vào, cấm spawn agents».

## Vì sao (đo 22/11, chỉ CPU, điểm dày đã có sẵn)

Cột xoá hiện tại (ứng viên FBGME3_W6B2M3) chỉ chấm lại đỉnh sẵn có của H6: 140 / 502 mối xoá vi (và 70 / 541 en) mỗi nền «không ứng viên», không thành viên nào chạm tới.
Phép đo thô (đỉnh trong ±0,5 s ≥ ngưỡng 0,5 % mức tệp, tệp thật fold khác, vi bỏ VSS; 3 094 tệp đã có điểm dày; không qua giải mã, không tính dòng xoá sai trên tệp ghép):

| điểm dày đứng MỘT MÌNH | vi bắt | en bắt |
|---|---|---|
| cột ứng viên (nền vft4v, qua giải mã) | 175 / 502 = 0,349 | 330 / 541 = 0,610 |
| LoRA 3 s (FTBE, seed 0) | 0,229 | 0,320 |
| W6 | 0,331 | 0,536 |
| W6B2 (seed 0) | 0,373 | 0,571 |
| TB logit W6 + W6B2 + W8 | **0,424** (23 / 141 mối «không ứng viên») | **0,630** |

Khác de_cu_ft (#343, đóng): lần đó dùng LoRA 3 s một seed và luật HOẶC với cột cũ (ngưỡng tăng). Ở đây (1) LoRA đoạn 6–12 s, điểm dày một mình đã ngang cột; (2) trung bình nhiều lần học làm mỏng đuôi tệp thật (bài học B3); (3) THAY cột, không HOẶC.
**Số đã thấy trước khi đặt cổng:** đúng bảng trên (nền vft4v, phép đo thô). Chưa thấy số thước cuối nào của các bản dưới.

## Bản (khai trước, không quét)

Điểm dày OOF (mô hình fold của tệp) của 6 lần học LoRA w2v-BERT: `_w6b2`, `_w6b2_s1`, `_w6b2_s2` (bảng B2), `_w6`, `_w8`, `_w12` (bảng tam_hn); job `9c_01..06` chấm nốt tệp gốc còn thiếu (đủ 9 010 tệp).

- **DM6 (chính):** L = TB logit 6 mô hình.
- **DM3 (phụ, RTF như ứng viên):** L = TB logit `_w6b2`, `_w6b2_s1`, `_w6b2_s2`.

Dựng cột (như nhau cho hai bản; không dùng nhãn): với mỗi (ngôn ngữ, fold f), Q75 = phân vị 0,75 của max L trên tệp THẬT gốc cùng ngôn ngữ thuộc fold ≠ f (vi bỏ VSS). Đỉnh = cực đại cục bộ của L cách nhau ≥ 0,3 s có L ≥ Q75; cột = σ(L − Q75) tại khung đỉnh, 0,7 × ở hai khung kề, 0 ở chỗ khác (thưa như cột hiện tại: ~75 % tệp thật có cột = 0). Cột xoá giống nhau ở cả 3 nền; cột 0 giữ `fbgme3_<s>`.
`ghep_thu --col ghep=oof/fbgme3_<s>.pkl:0 --col xoa=oof/dm{6,3}.pkl:1`, thước `tc.py --thuoc cuoi`.

## Cổng (so ứng viên `gt_p4_w6b2m3_{s}_ns005`)

Natvi (thước cuối, TB 3 nền):
1. 7b vi ≥ +0,02 **hoặc** 7b en ≥ +0,02; ngôn ngữ còn lại ≥ −0,01.
2. 7a, 10g, 11g (vi và en) ≥ −0,005.
3. Vu oan vi, en (vg + v03, tổng 3 nền) ≤ +1.
4. Ổn định: bootstrap gộp 3 nền (lấy lại tệp thật) cột xoá của ngôn ngữ đạt mục 1: P(Δ > 0) ≥ 0,90.

Bộ thực tế (nền vft4v, τ vi bỏ VSS, so `tt_rows_w6b2m3`; cột xoá bộ thực tế dựng cùng công thức từ `day_ft_<tag>_<bộ>.pkl`, Q75 = đúng hằng số (ngôn ngữ, fold người) của natvi — sửa 22/11 09:35 trước khi có bất kỳ số bộ thực tế nào, để khớp cách harness tính ngưỡng theo fold):
5. catlang_B en vu oan ≤ 3 / 23; ICSI en vu oan ≤ 5 / 100.
6. Gộp: xoá của ngôn ngữ đạt mục 1 tăng (kiểm dấu theo ô p ≤ 0,05); vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % và ≤ 3 %.
7. Không ô bắt nào tụt > 2 điểm % và > 1 tệp.

Luật chọn: cả hai qua ⇒ bản có (7b vi + 7b en) cao hơn; chênh < 0,005 ⇒ DM3 (rẻ hơn). Trượt ⇒ ghi lại, không chỉnh cổng. Bộ thực tế chỉ chạy cho bản qua natvi (hoặc để chẩn đoán, ghi rõ).

## Ghi chú luật
- Không học gì mới; 6 mô hình đều đã học đúng fold theo người. `_w6b2*` là 3 seed Long đã cho phép (B3).
- RTF: DM6 = 6 lượt LoRA dày (≈ 0,02 / lượt trên GPU); DM3 = 3 lượt. Lane không có trần RTF (P0 13/11) nhưng phải báo.

## Kết quả DM3 — natvi (22/11 10:03, `experts/P4/dem/N1122_DM3_TC.md`)

| DM3 − ứng viên (TB 3 nền) | vi | en |
|---|---|---|
| 7b | **+0,0548** (0,4695 → 0,5243; theo nền +0,045 / +0,059 / +0,060) | **−0,0165** (−0,013 / −0,039 / +0,003) |
| 10x | **+0,1023** (0,342 → 0,444) | +0,0542 |
| 7a / 10g / 11g | +0,0006 / +0,0011 / +0,0018 | −0,0025 / +0,0030 / +0,0018 |
| vg / v03 (tổng 3 nền) | 9 → 9 / 20 → 18 | 15 → 16 / 25 → 24 |
| bootstrap gộp tỉ lệ bắt xoá | P(Δ > 0) **0,999**, Δ +0,126 ± 0,058 | P 0,690, Δ +0,031 ± 0,064 |

Cổng: mục 1 **trượt** (7b en −0,0165 < −0,01); mục 2, 3, 4 qua. ⇒ **DM3 TRƯỢT.** DM6 chạy tiếp như khai.

## Bản mới DM3V — khai 22/11 10:10, **SAU khi xem số DM3** (chọn sau, ghi rõ)

- Cột xoá: tệp **vi** = cột DM3; tệp **en** = cột ứng viên `h6w6b2m3_<s>` (không đổi). Ngưỡng và giải mã theo từng ngôn ngữ nên số natvi của DM3V = vi của DM3 + en của ứng viên (kiểm lại bằng chạy thật).
- Vì là lựa chọn sau khi xem, phần xác nhận **chưa xem** là **bộ thực tế** (chưa chạy cho bất kỳ bản DM nào): mục 5–7 của cổng trên, áp nguyên văn, với «ngôn ngữ đạt mục 1» = vi. Thêm: tệp dài vi vu oan không tăng > 1 tệp; xoá tệp dài vi không giảm.
- Natvi của DM3V phải đúng: 7b vi ≥ +0,02, mọi chỉ số en đổi |Δ| < 0,001, vu oan ≤ +1.
- Qua ⇒ đề nghị Long nhận. RTF: thêm 3 lượt LoRA dày cho tệp vi (cột ứng viên vi vẫn tính H6 — bỏ được nếu nhận).

## Kết quả DM3V — bộ thực tế (22/11 10:08, `experts/P4/dem/N1122_DM3V_THUC_TE.md`): **TRƯỢT**

Cổng: 5 ✅ (catlang_B 2/23, ICSI 5/100 giữ nguyên) · 6a ❌ (xoá vi gộp 122 → 159 / 553 nhưng ô tăng / giảm 5 / 6, p 0,73) · 6b ❌ (vu oan vi 43 → 49 / 1 590 = 3,1 % > 3 %) · 7 ❌ (3 ô tụt) · 8 ❌ (tệp dài vi vu oan 6 → 8 / 52).

Ô đổi (vi): tệp dài dev xoá **8 → 22 / 50**, tách kênh xoá **49 → 75 / 184**, whatsapp xoá 9 → 14 / 40, sửa tay mô phỏng 0 → 3 / 7 · đổi lại: amrwb xoá 11 → 7, zalo 5 → 2, catlang_B 6 → 4 / 20; **vu oan tệp thật ngoài vi: vlsp2 2 → 6 / 150, fosd 0 → 3 / 150**, vlsp / datahive / yodas2 / tệp dài +1–2.

**Đọc:** lãi bắt xoá là thật và nằm đúng chỗ cột cũ yếu nhất (tệp dài ×0,37 → ×0,8 theo mức natvi, tách kênh), nhưng đuôi điểm dày trên tệp thật NGOÀI miền natvi (vlsp2, fosd — giọng / thu khác) dày hơn cột cũ: ngưỡng đặt bằng tệp thật natvi không giữ được ngân sách ở đó. Cột cũ được neo ứng viên H6 nên tự lọc phần lớn các đỉnh này. ⇒ Điểm dày một mình không đủ; nếu mở lại phải có âm khó / ngưỡng từ tệp thật ngoài miền vi (đúng fold, không dùng tập chỉ chấm) — ghi làm hướng, không làm tiếp theo cổng này. **DM3V đóng.** DM6 vẫn chạy như khai (natvi cả hai ngôn ngữ).

## Kết quả DM6 — natvi (22/11, `experts/P4/dem/N1122_DM6_TC.md`): **TRƯỢT**

7b vi **+0,0624** (0,4695 → 0,5319), 10x vi +0,112, bootstrap vi P 0,987; 7b en **−0,022** (0,6783 → 0,6563) ⇒ trượt mục 1 như DM3. Cùng cơ chế: 6 lần học không mỏng thêm đuôi tệp thật en. Họ DAY_TB đóng (lý do bộ thực tế: xem DM3V).
