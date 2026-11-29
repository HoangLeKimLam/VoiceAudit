# P4 — Tổng hợp đợt nghiên cứu 10 hướng (09/11/2026): nâng điểm các chỉ tiêu chưa đạt

> Tài liệu **đề xuất**; chưa chạy thí nghiệm nào từ đây. Mọi số trích từ `nghien_cuu_0911/h*.md` là **số thăm dò** của agent (CPU 2 luồng, OOF có sẵn, không chạy `ghep_thu`), không phải số chính thức. Brief: [`nghien_cuu_0911/BRIEF.md`](nghien_cuu_0911/BRIEF.md). Mốc: t5 @ kênh 03 0,4 % — vi (b) 7a / 7b 0,662 / 0,401, en 0,825 / 0,408; Req 11 0,796 / 0,803. Theo yêu cầu người dùng, tài liệu chỉ tìm cách **nâng điểm**; việc hạ chỉ tiêu do người dùng quyết.

## 0. Kết luận ngắn

1. **Hai cảnh báo đổi cách hiểu «bản tốt nhất» (h10):**
   - **t5 chưa nộp được.** Mỗi thành viên FT-3r thêm tốn RTF ≈ 0,04–0,05 ở 4 nhân (int8; đo 0,072 ở 2 luồng). t5 cần khoảng 4 chồng thêm, tổng RTF ≈ 0,17–0,29, trong khi ngân sách là 0,06. Bản nộp được chỉ gánh nổi **một** chồng thêm.
   - **Thước 0,4 % không phân giải được chênh < 0,05 F1.** Ngưỡng do 2–3 tệp thật quyết định; SD hiệu cặp TPR giữa hai mô hình là 3–7 điểm. Mức «+0,022 7a vi» của vfdt5 / t5 cho P(> 0) = 0,49 trên proxy, tức **chưa phân biệt được với nhiễu**. Từ nay chọn mô hình bằng dải đuôi FPR 0,2–2 % (SD hiệu cặp 2–3 điểm) và ≥ 3 seed; 0,4 % chỉ dùng để báo.
2. **Req 11 có đường đạt rõ (h05):** giải mã học (mỗi dòng ghép ~24 phương án biên → HGB dự đoán IoU → chọn).
   - OOF vi **0,857** / en **0,870**; không dùng FT (tức bản nộp được) vẫn 0,831 / 0,846.
   - SE 0,006–0,008; bền khi đổi siêu tham số và khi học chéo ngôn ngữ; nhãn xáo trộn thì sập (không rò rỉ).
   - Không thêm / bỏ dòng, nên 7a và vu oan không đổi. 0 GPU.
3. **7a vi và Req 10:**
   - **Kênh cặp đỉnh (h04):** 7a vi +0,023, Req 10 ghép +0,03, Req 11 +0,012; dòng (b) 5/5 fold dương. Nhưng dòng (a) chỉ 3/5 fold và VSS thêm +2 tệp vu oan.
   - **Encoder có tiếng Việt quanh ứng viên (h03 A):** +0,01…+0,04.
   - **Học nền / nhạc trộn trước khi sửa (h03 B):** +0,01…+0,03.
   - Kỳ vọng gộp 7a vi ≈ 0,68–0,72 (qua M1). **Chưa có đường tới 0,80:** khoảng 15 / 24 điểm recall thiếu là do ngưỡng vi bị khoảng 10 tệp thật YouTube (celeb / vox / vsasv) giữ ở 0,86, so với 0,66 ở en.
4. **7b: không hướng nào đưa tới 0,65.**
   - Lỗ nằm ở tầng chấm lại (h01): 69 % (vi) / 86 % (en) mốc trượt đã được đề cử; chấm lại hoàn hảo thì F1 = 0,73 / 0,81.
   - Nhưng HGB xoá không có kiểm chứng vật lý nào (h02): đặc trưng wav góp ≤ 0,003 AUC. Đã đóng 7 mục tiêu học, 8 tín hiệu mới và mọi biến thể đề cử.
   - Còn lại hai bước nhỏ: phân xử ghép ↔ xoá chỉ cho en, +0,02…+0,035 (h02); sửa nhãn đỉnh lệch 0,1–0,75 s, +0,005…+0,015 (h01).
5. **T4.5 / T4.6 / T4.7:**
   - **T4.5 kênh / ồn:** thông tin bị mất nằm ở điểm XLS-R, không ở đặc trưng tay (h07). Hướng FT-3c (nhất quán sạch ↔ kênh) có P ≈ 20 % đạt.
   - **T4.5 vang:** tiếng vọng 10–50 ms giết detector (h06). Hướng FT-4v (chưng cất thầy khô → trò vang) cho vang03 ×0,25–0,45; P(cả 3 mức ≥ 0,6) < 5 %.
   - **T4.6 tệp dài:** lỗ là mô hình yếu ở bậc khó và lệch miền YouTube, không phải ngưỡng hay độ dài (h08). Luật «đơn HOẶC cặp» cho tệp > 30 s: vi 17 → 24 %, en 71 → 84 %. **Số amilong cũ (0,44–0,54) bị ngưỡng fold 4 en thổi phồng** (ngưỡng ghép 0,39 so với 0,59–0,82 ở fold khác); ở ngưỡng bình thường chỉ ≈ 0,21–0,26 / 0,00.
   - **T4.7 sửa tay:** mối nằm trong lặng chỉ còn dấu công cụ cắt (h09). Bộ dò lỗ chữ V trong lặng: catlang xoá vi 0 → 8 %, en 11 → 18 %; T4.7 +5…+15 điểm (suy đoán).

## 1. Phản biện các hướng mạnh nhất

| hướng | điểm mạnh của bằng chứng | điểm yếu / phải kiểm | phán quyết |
|---|---|---|---|
| h05 giải mã học IoU | Δ +0,06 ≫ SE; bền khi đổi siêu tham số và học chéo ngôn ngữ; nhãn xáo trộn thì sập | Agent đã nhìn ~12 biến thể (trừ 0,005–0,01). Đề cử gồm cả vùng cột 4 của FT; bản không FT thì thấp hơn 0,025 | **Rất hứa hẹn** — khoá cấu hình trước, đo chính thức một lần |
| h04 kênh cặp đỉnh | 5/5 fold dương trên dòng (b); cơ chế rõ (ngân sách tách cho cặp có cột 4 ở giữa) | Δ 7a +0,023 < ngưỡng phân giải 0,05 của thước 0,4 %; thêm dòng nên vu oan đếm nhỏ (SE lớn); dòng (a) 2/5 fold âm | **Đáng thử** — cổng: dải đuôi + theo fold, vu oan (b) không tăng |
| h02 phân xử loại (en) | Không thêm / bỏ dòng; AUC phân xử 0,94 | Δ +0,02…+0,035 nằm sát nhiễu; có thể vỡ cặp dòng ghép | **Đáng thử, hẹp** |
| h10 nén ensemble | RTF đo thật; xấp xỉ «FT-2 + soup» cho AUC ngang vfdt5 | Lợi so với t5 ≈ 0; chỉ là điều kiện để nộp | **Bắt buộc nếu nộp** — bước 0 không tốn GPU |
| h09 lỗ chữ V | AUC 0,95 khi biết vị trí; cơ chế vật lý rõ | Chia ngân sách làm 7b −0,01…−0,02; chỉ bắt fade tuyến tính | **Đáng thử, hẹp** (bậc khó / T4.7) |
| h07 FT-3c · h06 FT-4v · h03 B | Chẩn đoán chắc (đắp p6 gốc thì AUC quay về; tiếng vọng sớm là thủ phạm) | Xác suất thành thấp (20 % / < 5 %); tốn GPU; chỉ không tăng RTF khi **thay** FT-2 (ảnh hưởng mọi lane) | **Gộp thành một lượt FT-4** (xem §2 pha B) |

**Sửa thước, ngoài chuyện điểm:**
- (i) Chọn mô hình bằng dải đuôi FPR 0,2–2 % và ≥ 3 seed.
- (ii) **Ngưỡng ghép en fold 4 = 0,39 bất thường** (các fold khác 0,59–0,61; `DIEU_KIEN_verify_v1_kenh.md`). Nó thổi phồng amilong và mọi bộ có nhiều người nói fold 4. Cần tìm nguyên nhân (tệp thật en fold 4 ít hoặc dễ?) trước khi báo T4.6 en.
- (iii) Req 10: dùng mẫu số `req_check` (bỏ tệp K1-04), vi 0,515 / en 0,700 so với số trong `contrib1011` (h04).

## 2. Kế hoạch thí nghiệm (đề xuất; người dùng duyệt)

**Pha A — 0 GPU, khoảng 2 ngày, làm ngay:**
- **A1** giải mã học IoU (h05). Cấu hình khoá trước; cổng theo h05 §10: IoU ≥ 0,817 cả hai ngôn ngữ, Δ − 2SE > 0, học chéo ngôn ngữ giữ ≥ 70 %, 7a / Req 4 / vu oan không đổi.
- **A2** kênh cặp đỉnh (h04), gộp luật «đơn HOẶC cặp» cho tệp > 30 s (h08). Cổng: dải đuôi + 5 fold + vu oan (b) không tăng.
- **A3** phân xử ghép ↔ xoá chỉ cho en (h02).
- **A4** sửa nhãn đỉnh lệch (h01 I1).
- **A5** bước 0 của bản nộp được (h10): `--ft-dt ft2,ft3b`, kênh xoá kiểu t5 với một chồng. Đo RTF thật bằng `do_rtf.py` (300 s, 4 luồng).
- **A6** tìm nguyên nhân ngưỡng en fold 4.
- Đo gộp A1–A5 bằng `ghep_thu` @ 0,4 %, `bao_3_dong` + `bao_3_dong_en`, kèm dải đuôi.

**Pha B — GPU, một lượt FT-4 gộp (thay FT-2 trong p6; RTF + 0; Long có quyền duyệt):**
- Công thức B cộng: (a) loss nhất quán / chưng cất sạch → {kênh, ồn, vang bậc đầy đủ}, nhánh khô làm thầy (h07 + h06); (b) dữ liệu nền / nhạc trộn trước khi sửa (h03 B) và tệp vi dài bậc khó (h08); (c) sửa nhãn cột 4 (`POS_R`) cộng đầu hồi quy mép (h05).
- Pilot fold 0 ≈ 3 GPU-giờ → 5 fold ≈ 15–20 GPU-giờ. Cổng: T4.5 kênh / ồn ≥ ×0,6 ở ≥ 1 ô mới, 7a / 7b không giảm trên dải đuôi.

**Pha C — mở rộng:**
- C1 bộ dò lỗ chữ V trong lặng (h09).
- C2 encoder có tiếng Việt quanh ứng viên (h03 A; giấy phép mở — Whisper MIT, PhoWhisper phải kiểm; bản CC BY-NC chỉ đo). Đo RTF.
- C3 nén ensemble bằng chưng cất (h10, 6–9 GPU-giờ) nếu A5 cho thấy một chồng chưa đủ.

## 3. Dự báo so chỉ tiêu (sau pha A + B, nếu đúng kỳ vọng)

| chỉ tiêu | chính thức | hiện tại | dự báo | căn cứ |
|---|---|---|---|---|
| Req 11 IoU vi / en | ≥ 0,80 | 0,796 / 0,803 | **0,83–0,86 / 0,85–0,87** | h05 (mạnh) |
| 7a vi / en | ≥ 0,80 | 0,662 / 0,825 | 0,68–0,72 / 0,83 | h04, h03 (vừa) |
| 7b vi / en | ≥ 0,65 | 0,401 / 0,408 | 0,40–0,42 / 0,43–0,45 | h02, h01 (yếu) |
| Req 10 ghép vi / en | ≥ 0,78 | 0,515 / 0,700 | 0,55 / 0,73 | h04: Req 10 ≈ tỉ lệ bắt |
| T4.5 kênh / ồn | ≥ ×0,6 | ×0,26–0,59 | ồn 10 dB có thể qua; Zalo vi khó | h07 (P ≈ 20 %) |
| T4.5 vang | ≥ ×0,6 | ×0–0,14 | vang03 ×0,25–0,45 | h06 (P < 5 % cả ba) |
| T4.6 tệp dài vi | ≥ 0,60 | 0,13–0,17 / 0 | 0,24–0,35 | h08 |
| T4.7 sửa tay | ≥ 0,60 | 0,16 / 0,43 | +5…+15 điểm nếu fade tuyến tính | h09 (suy đoán) |

Các hướng **đã đóng** trong đợt này (không đề xuất lại):
- Hợp đề cử thành viên; đề cử theo ASR / khoảng lặng.
- 7 mục tiêu học tầng verify; 8 tín hiệu vật lý mới cho xoá.
- F0 / thanh điệu cho ghép vi; verify tách theo ngôn ngữ.
- Nới dòng xoá (G1); tách / nối cặp bằng cột 4.
- WPE; hiệu chuẩn theo điều kiện; chuẩn hoá NS ở tầng verify; bỏ p6 tuyệt đối khỏi HGB; vết AGC / musical noise.
- Chuẩn hoá z theo tệp; xếp hạng trong tệp; ngưỡng theo n_eff.
- Nền phòng làm dấu mối cắt trong lặng.
- Thầy khác nền (XLS-R 1B / WavLM-L); nhãn mềm; đa nhiệm; pseudo-label.

Chi tiết từng hướng: `nghien_cuu_0911/h01…h10`.

## 4. Kết quả các pha (cập nhật 10/11)

| hướng | kết quả | trạng thái | CONTEXT |
|---|---|---|---|
| A1 giải mã học IoU | Req 11 t5·ft 0,863 / 0,869; fcombo khong_ft 0,817 / 0,842; vfd4·ft 0,867 / 0,875 | **NHẬN** | #89, #98 |
| A2 kênh cặp đỉnh | qua chỉ khi gắn với t5 (7a vi 0,655 → 0,678); trượt khi gắn với fcombo / t2n vì vu oan vi tăng | có điều kiện | #85 |
| A3 xử lý loại | +0,013, dưới cổng | đóng | — |
| A4 nhãn lệch | vu oan +2 | đóng | — |
| A5 t2n (nộp được) | vi 0,675 / 0,409, vu oan 1,4 %; en 0,810 / 0,372 | thay bằng vft4v | #89 |
| C1 lọc chữ | không qua | đóng | — |
| B · FT-4 (nhất quán, 6 tầng) | vang03 ghép ×3, xoá mất; vi 7a 0,594 | không thay | #92 |
| vfd4 (verify_v1 + FT-4 làm đặc trưng) | chênh ≤ 0,03, 2 chồng | đóng | #99 |
| **B · FT-4v (h06 I1)** | vi 7a **0,698**, en **0,853**; FT riêng ghép vi 46 → 62 %; RTF +0 | **bản nộp được tốt nhất**, chờ seed | #104 |
| B · FT-4w (đối chứng không thầy) | vi 7a 0,656, en 7b 0,385, vang en tốt nhất | thành viên ứng viên | #104 |
| h03 A · cổng encoder mở | whisper-small L4 W06 +0,052 AUC vi (khoảng 2,4 SE); PhoWhisper không qua; p7 cũ (+0,07–0,09) không lặp lại khi âm được khớp | qua sát; đang đo RTF bản cắt ở L4 | #105 |

Còn mở: 7b (xoá) chưa hướng nào nhích quá +0,04; vang06 trở lên và chồng điều kiện khoảng 0 (h06: có thể là giới hạn vật lý của khung 20 ms).
