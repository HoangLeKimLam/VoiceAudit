# Nháp thư P4 → P0 (09/12) — CHƯA GỬI, chờ Long duyệt

Số trên thước P0 (`v6/natural/req_check`, A2X + A1R, TB 3 nền vft4v / vft4vs1 / vft4vs2). Nền P4 Long đã nhận: vi = MULCQG + LEN7V-R1, en = MULCQG + LEN2, ngân sách kênh 03 0,5 % (CONTEXT #537, #549, #562, #566).

## 1. Cách tính dòng xoá ở mép đoạn ghép (quyết định 7b vi)

Một thao tác ghép (thay / chèn, nguồn cùng bản ghi) làm lời gốc bị bỏ đúng tại mép đoạn ghép. Hệ thống đặt dòng «xoá» ở đó thì `req_check` tính là xoá sai (fp_xoa), vì nhãn P0 phân `xoa_loi` và hai kiểu ghép bằng `sub` dù cùng level2 `03_ghep_giong_that`.

7b vi (TB 3 nền [KTC 90 %], P(≥ 0,65), bootstrap tệp 500 lần):

| cách tính | MULCQG (nền vi cũ) | MULCQG + LEN7V-R1 (nền vi hiện hành, Long nhận 10/12) |
|---|---|---|
| V0 — hiện hành | 0,534 | 0,569 |
| V2 — không tính dòng xoá ≤ 0,5 s mép ghép thật là sai | 0,596 | 0,644 [0,615; 0,672], P 0,37 |
| V5 — chấm 7b theo level2 (mối xoá có dòng ghép phủ = bắt) | 0,652 [0,621; 0,680], P 0,54 | **0,699 [0,670; 0,726], P 1,00** |

7b en (MULCQG + LEN2): V0 0,709 · V2 0,827 · V5 0,872.

Thử thêm trong lane 10/12 (CONTEXT #574–#578): nâng ngân sách kênh 03 tới 2 %, dồn ngân sách sang cột xoá (tới 1,5 %), luật giải mã bỏ / đổi loại dòng xoá sát mép ghép — 7b vi (V0) tối đa 0,579 ⇒ trần do độ chính xác dòng xoá ở mép ghép, đúng chỗ V0 tính sai.

**Hỏi P0:** có chấp nhận V2 hoặc V5 cho 7b không? Ở thước hiện hành (V0), P4 không còn đường trong lane tới 7b vi 0,65 (đã thử và đóng: CONTEXT #402, #446, #525–#560).

## 2. Hợp đồng H3: lưới codec cần float32

LEN2 (en) / LEN7V (vi) đo lưới MDCT của codec gốc (AAC / MP3) trên âm thanh giải mã. Cần sản phẩm giữ mẫu float32 (hoặc PCM 16 bit gốc) trước bước dò, không lấy mẫu lại / nén lại. Xin P0 xác nhận hợp đồng đầu vào.

## 3. Tệp «thật» có gián đoạn lưới vật lý — xin P0 nghe

- en natural: `v6naten_nguyen_ban_0056`, `v6naten_nguyen_ban_0268` (K1) — bước nhảy lưới thật (λ* 187 / 161 kể cả khi cho trôi pha).
- Bộ thực tế en, LEN2 báo thêm 32 tệp thật: catlang_B 14 / 23, tachkenh 11 / 400, zalo 5 / 56, app_goi_ghi_lai 1, vangtruoc 1 — danh sách `experts/P4/n1209/len2/out/len2_tt.json` (trường `len2` = true, `nen` = false).
- Bộ thực tế vi (Long nhận LEN7V 10/12): LEN7V báo thêm 44 tệp thật (tepdai_dev_vi 9, fosd2 8, yodas2 7, fosd 6, cvvi 4, vlsp2 3, …) — `experts/P4/n1209/len2/out/len7v_tt.json`.

## 4. catlang_B — chính sách «rút lặng»

Rút lặng là cắt SAU giải mã ⇒ có gián đoạn vật lý thật. MULCQG +4 tệp thật vi, LEN2 +14 / 23 tệp thật en ở catlang_B. Xin P0 cho biết catlang_B có được tính là tệp «thật» cho Req 4 / 6b không.

## 5. Req 10 / Req 11 hệ thống chấm theo lane

Req 10 / 11 hệ thống gộp mọi loại sửa (cả của lane khác). P4 báo «phần P4» (ghép + xoá). Xin P0 xác nhận P4 được chấm theo phần của mình.

## 6. Req 4 không chắc — một nửa là nhãn 02 của lane khác

Bootstrap 500 lần theo tệp (CONTEXT #563 / #565): Req 4 vi 2,68 % P(≤ 3 %) 0,69, en 2,78 % P 0,64. Tệp thật bị báo mỗi nền: vi 12–16, en 16–18; trong đó **02 của lane khác cố định vi 6, en 7 tệp**:
- vi: `v6nat_nguyen_ban_0183` (02_giong_cuc_bo), `0185`, `0205` (02_giong_toan_cuc), `0318`, `0393` (02_nen_toan_cuc), `0556` (02_nen_cuc_bo).
- en: `v6naten_nguyen_ban_0023` (02_giong_cuc_bo), `0385`, `0438` (02_giong_toan_cuc), `0405` (02_nen_cuc_bo), `v6naten_nen_toan_cuc_0208`, `0350` (02_nen_toan_cuc), `0345` (02_nen_cuc_bo).

P4 đã thử mọi cách trong lane (CONTEXT #564–#573): hạ ngân sách chung tới 0,2 % (vi vẫn P 0,948; en P 0,95 nhưng 7b en 0,606, Req 10 P4 en 0,738); ngân sách riêng từng cột (sàn vi 10–11 tệp / nền vì ngưỡng theo fold khác luôn báo tệp thật lớn nhất của mỗi kênh); cột ghép en 0,2 % (naten Req 4 en P 0,85 nhưng bộ thực tế mất 5–7 mối thay / chèn en); bỏ bão hoà fp16 cột xoá en (chỉ bớt 1 tệp khi cột xoá ≤ 0,2 %, Req 10 P4 en trượt). **Hỏi P0:** Req 4 có được chia ngân sách theo lane không, hoặc các lane 02 có thể xem lại 13 tệp trên?

## 7. Req 10 phần P4 vi — báo thẳng: ngoài tầm lane

Nền hiện hành: 10g vi 0,742, 10x vi 0,519 ⇒ Req 10 P4 vi 0,661. Nâng ngân sách tới 2 % chỉ được 0,713 (Req 4 vi 5,1 %). Muốn 0,78 mà 10x giữ nguyên thì 10g phải ≈ 0,95. 1 749 / 2 543 tệp sửa vi không có lưới codec để dò; tín hiệu nội dung lời (LM, văn bản hoàn hảo) cho mối xoá chỉ AUC 0,65–0,70. P4 không có hướng nào tới 0,78; xin P0 ghi nhận hoặc xem lại chỉ tiêu cho vi.

## 8. Nhóm điều kiện kênh (≥ 60 % mức gốc) và bộ sửa tay (≥ 60 %) — chưa đạt

Bộ thực tế chấm trên đúng nền hiện hành (CONTEXT #580, `experts/P4/n1210/chac/out/BANG_ttcur.md`; nền vft4v, MULCQG + A2X + A1R + LEN).

Nhóm điều kiện (tỉ lệ bắt ô kênh / ô gốc; bỏ AMR-WB 12,65 k vì < 24 kbps; P4 CHƯA kiểm bitrate từng kênh app — xin P0 cho biết kênh nào ≥ 24 kbps):

| | app_goi_ghi_lai | app_volte | app_whatsapp | app_zalo |
|---|---|---|---|---|
| vi thay | ×0,67 | ×0,69 | ×0,83 | **×0,54** |
| vi chèn | ×0,68 | ×0,65 | ×0,89 | ×0,65 |
| vi xoá (gốc 18 / 40) | **×0,28** | **×0,22** | **×0,33** | **×0,17** |
| en thay | ×0,88 | ×0,82 | ×0,94 | ×0,71 |
| en chèn | ×0,73 | ×0,73 | ×0,91 | ×0,68 |
| en xoá (gốc 29 / 48) | **×0,28** | **×0,34** | **×0,48** | **×0,28** |

Mối xoá qua kênh app gần như mất hết dấu vết: codec thoại / tách kênh xoá vết nối ngắn và không còn lưới codec gốc để dò. Lớp lưới (LEN) nâng ô gốc nhưng không chạm ô app nên tỉ lệ còn tụt thêm.

Bộ sửa tay: `p4_suatay_claude` vi thay 67 %, chèn 50 %, xoá 53 %; en thay 74 %, chèn 83 %, xoá 65 %. `p4_suatay_mophong` vi 29–38 %, en 52–57 %.

**Hỏi P0:** (a) chỉ tiêu nhóm điều kiện cho mối XOÁ qua kênh thoại / app có giữ ×0,6 không, hay báo riêng như kênh < 24 kbps; (b) bộ sửa tay nào là bộ chính thức để chấm ≥ 60 %.

## Trạng thái chỉ tiêu P4 (thước P0, TB 3 nền)

| req | chỉ tiêu | vi (MULCQG, cũ) | vi (MULCQG + LEN7V-R1, hiện hành) | en (MULCQG + LEN2) |
|---|---|---|---|---|
| 7a | ≥ 0,80 | 0,823 | 0,830 | 0,881 |
| 7b | ≥ 0,65 | **0,534** | **0,569** | 0,709 |
| Req 10 phần P4 | ≥ 0,78 | **0,630** | **0,661** | 0,815 |
| Req 11 phần P4 | ≥ 0,80 | 0,826 | 0,827 | 0,869 |
| Req 4 | ≤ 3 % | 2,48 % | 2,68 % (vft4vs2 3,14 %; P(≤ 3 %) 0,69) | 2,78 % (P 0,64) |
