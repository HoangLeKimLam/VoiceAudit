# Nháp thư P4 → P0 (12/12) — CHƯA GỬI, chờ Long duyệt

Bản này thay nháp 09/12 (`NHAP_THU_P0_0912.md`). Mọi số đo trên thước P0 (`v6/natural/req_check`, A2X + A1R), lấy trung bình 3 nền vft4v / vft4vs1 / vft4vs2, bootstrap theo tệp 500 lần. Nguồn của từng con số: CONTEXT P4 #537–#606.

## 0. Tóm tắt

- **Đạt:** 7a, Req 11 ở cả hai ngôn ngữ; 7b và Req 10 ở en.
- **Chưa đạt, và P4 không còn hướng nào trong lane:** 7b vi, Req 10 vi, mối xoá qua kênh app, bộ sửa tay vi.
- **Đạt ở trung bình nhưng không chắc:** Req 4.
- Từ 10/12 đến 12/12, P4 đã thử thêm 17 hướng, gồm hai vòng phân tích độc lập bên ngoài (15 phương pháp). Mỗi hướng có cổng đặt trước khi có số. Chỉ W45 được nhận (+0,014 Req 10 vi).
- P4 cần P0 trả lời các câu hỏi ở §5. Những gì còn có thể dịch chuyển được các chỉ tiêu trên đều nằm ở cách chấm hoặc phạm vi chấm, không nằm trong lane.

## 1. Trạng thái chỉ tiêu (gói `p4_ghep_xoa_v1` 1.2.0 + W45)

Nền: vi = MULCQG + LEN7V-R1 + W45, en = MULCQG + LEN2, ngân sách kênh 03 là 0,5 %.

| req | chỉ tiêu | vi | en |
|---|---|---|---|
| 7a | ≥ 0,80 | 0,836 ✅ | 0,881 ✅ |
| 7b | ≥ 0,65 | **0,569 ❌** | 0,709 ✅ |
| Req 10 phần P4 | ≥ 0,78 | **0,675 ❌** | 0,815 ✅ |
| Req 11 phần P4 | ≥ 0,80 | 0,836 ✅ | 0,869 ✅ |
| Req 4 | ≤ 3 % | 2,68 % ⚠ (vft4vs2 3,14 %; P(≤ 3 %) 0,69) | 2,78 % ⚠ (P 0,64) |
| Nhóm điều kiện kênh | ≥ ×0,6 | **xoá ×0,17–0,33 ❌**; thay Zalo ×0,54 ❌ | **xoá ×0,28–0,48 ❌** |
| Bộ sửa tay | ≥ 60 % | **`suatay_claude` chèn 50 %, xoá 53 %; `suatay_mophong` 29–38 % ❌** | `suatay_claude` 65–83 % ✅; `suatay_mophong` 52–57 % ❌ |
| RTF CPU 4 nhân / RAM | (P0 không đặt trần cho lane) | ≈ 6,4 (tệp 302 s) / 6,55 GB | ≈ 1,9 / 5,97 GB |

So với thư trước:
- 7a vi 0,830 → 0,836, Req 10 vi 0,661 → 0,675, Req 11 vi 0,827 → 0,836.
- Số tệp thật bị báo không đổi.
- Đổi lại, RTF vi tăng khoảng gấp đôi, vì W45 có thêm đầu ghép dày G6 quét cả tệp.

## 2. Gói đã đổi gì (bản 1.2.0 + W45)

- **Lưới codec trong `score.py`:** MULCQG + LEN (vi LEN7V-R1, en LEN2). Lưới chạy trước khi nạp mô hình. Hàm `luoi.len_dong(...)` để P0 gọi sau bước giải mã.
- **Cắt RAM:** không nạp a2z seed 1–2; bỏ XLS-R fp32 khỏi cache.
- **W45:** cột ghép vi bỏ thành phần G; thêm hậu xử lý MK1 (`luoi.mk1`), dời mép dòng ghép theo đầu G6.
- **Kiểm:** selftest đạt; en trùng bit bản trước; MK1 tái lập đúng 148 / 2 300 dòng dời mép.
- **Phải báo thẳng:** cột ghép vi của `score.py` chưa từng trùng với điểm natvi OOF P4 đã nộp.
  - Đường sản phẩm dùng hằng số `hs_tr3.json` (sv 4,89) và thành viên sản phẩm.
  - Điểm OOF dùng thành viên của bảng ứng viên và `he_so` (sv 5,41).
  - Lệch trung bình 0,035, có tệp tới 0,42.
  - Con số «≤ 0,002» báo ngày 30/11 là do mẫu 18 tệp tình cờ khớp.
  - P4 xin P0 chọn: (a) P4 sửa `score.py` cho trùng OOF; hoặc (b) P0 chấm lại bằng chính `score.py`.

## 3. Đã thử từ 10/12 đến 12/12 (tất cả có cổng đặt trước số)

| hướng | kết quả |
|---|---|
| Nâng hoặc chia lại ngân sách giữa hai cột (tới 2 %) | 7b vi tối đa 0,579; đóng |
| NMS có điều kiện, chỉ áp cho vi (W3V) | 7b vi 0,584 nhưng bộ thực tế mất 2 mối xoá ở ô gốc; trượt |
| **W45** (cột 0 vi bỏ G + MK1) | **qua; đã đưa vào gói** |
| Phân tích ngoài vòng 1: 9 phương pháp (router liên kênh, A1R 500 ms, nén đuôi LEN, DSP vi mô 16 kHz, thác RTF, tách rút lặng, bất biến VoIP, dư cao tần) | trượt cả 9 |
| Phân tích ngoài vòng 2: 6 phương pháp (xếp hạng lại đuôi, A1R xếp hạng theo nhóm, đặc trưng cross-fade, đầu đuôi trên embedding đóng băng, phân định copy-move, nới đề cử) | trượt cả 6 |
| Xếp hạng lại đỉnh xoá (M1) chấm theo cổng chung | natvi 7b vi 0,569 → **0,601**, tệp thật +0,3. Bộ thực tế: tệp thật vi 105 → 81 nhưng 4 ô bắt mối xoá tụt (catlang_B 18 → 13, xoakhop 17 → 12, sửa tay 10 → 7); trượt |
| Tăng cường RIR + AGC cho mối thay vi (RA) | bước 0 qua (giữ vết thay vi qua RIR + AGC 0,75 → 0,86); đang chấm cổng nhận, sẽ báo bổ sung |

## 4. Vì sao các chỉ tiêu còn lại không đạt trong lane

### 4.1. 7b vi: trần nằm ở cách tính dòng xoá sát mép ghép
- Một thao tác ghép (thay / chèn, nguồn cùng bản ghi) làm lời gốc bị bỏ đúng tại mép đoạn ghép. Dòng «xoá» đặt ở đó bị `req_check` tính là xoá sai.
- P4 đo được khoảng 153 dòng xoá sai / nền, trong đó 66 % nằm cách mép một đoạn ghép thật ≤ 250 ms.
- Nếu chấm 7b theo cách khác:

| cách tính | 7b vi |
|---|---|
| V0 (hiện hành) | 0,569 |
| V2: không tính dòng xoá ≤ 0,5 s sát mép ghép thật | 0,644 [0,615; 0,672], P(≥ 0,65) 0,37 |
| V5: chấm theo level2 (mối xoá có dòng ghép phủ = bắt) | **0,699 [0,670; 0,726], P 1,00** |

  en: V0 0,709, V2 0,827, V5 0,872.
- Mọi cách dập dòng xoá quanh mép ghép (bỏ mù, có điều kiện, bộ phân định học được) đều mất xoá đúng gần bằng số xoá sai bỏ được. Trần đo được: bỏ 46 dòng sai thì mất 16–27 dòng đúng.

### 4.2. Req 10 vi (0,675 so với 0,78)
- Mỗi nền có 1 387 thao tác. Phần mất: 330 thao tác bỏ sót hẳn, khoảng 80 đúng chỗ nhưng sai loại, khoảng 60 lệch mép quá 500 ms.
- **Mối xoá vi bị sót: khoảng 277 / 537.**
  - **⅔ đã có điểm cao** (hạng 0,98 so với đề cử trên tệp thật), nhưng vẫn thua điểm max của khoảng 3 tệp thật mạnh nhất, vì ngưỡng 0,5 % đặt theo max-theo-tệp.
  - **⅓ còn lại không có đỉnh nào** trong ±0,5 s. Ở 85 % trong số đó, đường điểm phẳng hẳn.
- Hạ đuôi tệp thật (M1) cho lãi trên natvi, nhưng đẩy ngưỡng lên và làm mất mối xoá ở các bộ thực tế có vết cắt mềm.
- **Đính chính thư 09/12:** con số «1 749 / 2 543 tệp sửa vi không có lưới codec» không có nguồn. Đếm theo điểm lưới (max zg < 8) chỉ có **404 tệp natvi có thao tác P4**, gồm 421 thao tác, trong đó 151 là mối xoá.
- Kết luận giữ nguyên: P4 không có hướng nào trong lane để tới 0,78. Xin P0 ghi nhận, hoặc xem lại chỉ tiêu này cho vi.

### 4.3. Req 4: hơn một nửa nguyên nhân nằm ngoài P4
- Tệp thật bị báo mỗi nền: vi 13 / 12 / 16, en 18 / 16 / 18. Trong đó:
  - **6 tệp vi và 6–7 tệp en là kênh 02 của lane khác**, cố định ở mọi nền (danh sách tệp ở thư 09/12 §6).
  - **Nền vft4vs2 báo thêm 3 tệp vi**: `v6nat_nguyen_ban_0064`, `0229`, `0565`, `v6nat_vsasv_0048` (4 tệp, ròng +3). Nguyên nhân: **đầu nền FT-4v của P0 ở seed vft4vs2** cho các tệp này logit cao hơn vft4v 1,0–2,6 tại cùng đỉnh. 3 / 4 tệp nằm ở fold 4.
  - LEN chỉ góp 1 tệp vi / nền.
- Nếu P4 ổn định tuyệt đối, sàn của Req 4 vẫn khoảng 2,2 %, và P(≤ 3 %) không vượt quá khoảng 0,89.

### 4.4. Mối xoá qua kênh app (×0,17–0,48 so với ×0,6)
- 31–37 % số mối xoá vi P4 bắt được là nhờ lưới codec gốc (MULCQG / LEN). Codec thoại xoá sạch lưới này.
- Đo trên mô phỏng (tệp OOF, hệ thống P0 sạch, nên là cận trên):
  - qua Opus 14 kbps + PLC: mối thay giữ 1,02, mối xoá en giữ 1,00, **mối xoá vi chỉ còn 0,45**;
  - qua RIR + AGC: mối thay vi còn 0,75, mối xoá en còn 0,74.
- Kênh app thật còn có khử ồn, AEC và thu lại qua loa. P4 ước trần của mối xoá vi qua kênh app khoảng ×0,26–0,40.

### 4.5. Bộ sửa tay
- Mối xoá bị sót tập trung ở vết cắt có cross-fade > 5 ms (52 % nhóm sót, so với 28 % nhóm bắt được), đúng kiểu cắt của sửa tay.
- Đặc trưng cross-fade riêng không tách được khỏi đỉnh của tệp thật (AUC 0,49).

## 5. Câu hỏi cho P0

1. **7b:** P0 có nhận cách tính V2 hoặc V5 (§4.1) không?
2. **Req 10 / Req 11:** P4 được chấm theo phần của mình (ghép + xoá) đúng không? Với vi, P0 có xem lại mức 0,78 không?
3. **Req 4:** có chia ngân sách theo lane được không? Các lane 02 có thể xem lại 6–7 tệp kia không? P0 có xem nền FT-4v seed vft4vs2 (§4.3) không?
4. **Nhóm điều kiện kênh:**
   - (a) Mối xoá qua kênh thoại / app có giữ chỉ tiêu ×0,6 không, hay được báo riêng như kênh < 24 kbps?
   - (b) Kênh app nào có bitrate ≥ 24 kbps?
5. **Bộ sửa tay:** bộ nào là bộ chính thức để chấm ngưỡng ≥ 60 %, `p4_suatay_claude` hay `p4_suatay_mophong`?
6. **`score.py` cột ghép vi (§2):** P0 chọn (a) hay (b)?
7. **Giữ nguyên từ thư 09/12:**
   - hợp đồng H3: lưới codec cần đầu vào float32 hoặc PCM gốc, không lấy mẫu lại;
   - xin P0 nghe các tệp «thật» có gián đoạn lưới vật lý;
   - catlang_B (rút lặng) có tính là tệp «thật» cho Req 4 / 6b không?
