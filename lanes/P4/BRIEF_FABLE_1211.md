# P4: các chỉ tiêu P0 còn chưa đạt, và những gì đã thử (12/11/2026, 21:30)

Tài liệu này để một mô hình khác (Fable) suy nghĩ hướng mới, nên viết đủ để đọc riêng, không cần mở kho. Mọi số đều đã đo, không phải ước lượng, trừ chỗ ghi «ước».

## 1. Bài toán và hệ thống
- **Đề bài.** Hệ thống pháp chứng âm thanh tiếng Việt và tiếng Anh. Lane P4 phát hiện hai loại sửa bằng lời người thật:
  - **ghép**: thay hoặc chèn một đoạn lời thật lấy từ chỗ khác;
  - **xoá**: cắt bỏ một đoạn lời, chỉ còn lại một mối nối.

  Đầu ra của P4 là điểm mỗi 20 ms cho hai cột, `ghep` và `xoa`. Phần chung của P0 biến đỉnh điểm vượt ngưỡng thành các dòng thao tác.
- **Nền (đã học sẵn).** Thân XLS-R (wav2vec2-large, 16 tầng, int8 trên CPU) cộng nhánh **FT-4v**. FT-4v là LoRA rank 16 trên tầng 0–11, có đầu TCN, cho ra điểm khung.
- **Thành viên gộp muộn.** Hai mô hình khác nền đã tinh chỉnh, chấm lại cửa sổ ±0,6–1 s quanh các đỉnh ứng viên:
  - whisper-small 6 tầng («A1»);
  - Zipformer tiếng Việt.

  Logit trộn λ = 0,5, chỉ áp cho tệp vi. Tệp en dùng whisper A1. Cột xoá có thêm thành viên Zipformer riêng (X0). Hai bước giải mã học được (A1, A2X) ghép đôi các đỉnh.
- **Ngưỡng.** Ngân sách vu oan 0,5 % mỗi kênh: ngưỡng = phân vị 99,5 % điểm trên tệp thật, theo ngôn ngữ và theo fold. Lúc ghép cuối, P0 dùng phân vị «higher», chặt hơn; trên baseline, 7b en tụt khoảng 0,07.
- **Thước đo.**
  - OOF 5 fold theo người nói. natvi (vi) và naten (en) là dev.
  - Số tiếng Việt báo 3 dòng: (a) toàn bộ, (b) không VSS, (c) riêng VSS. Số dưới đây là dòng (b), trung bình 3 seed nền.
  - Chấm chính thức ở **int8**.
- **Ràng buộc.**
  - CPU 4 nhân, không GPU. Phần của P4 phải có RTF ≤ 0,06.
  - P0 đã chốt **FT-4v là nhánh riêng của P4** (không thay FT-2 dùng chung). Riêng nhánh này đã tốn RTF 0,054; đang hỏi P0 có tính vào trần của P4 không.
  - Dữ liệu học: kho nghiên cứu (kể cả NC, chỉ dùng nội bộ) và dữ liệu cào CC BY / BY-SA / CC0.
  - Không chạm tập khoá. Không chọn tham số trên tập chấm.
  - Giải mã và ngưỡng toàn hệ thống thuộc P0; P4 chỉ đề xuất.

## 2. Chỉ tiêu P0 còn chưa đạt (8 mục)

| # | chỉ tiêu (ngưỡng P0) | hiện tại | khoảng cách | trạng thái |
|---|---|---|---|---|
| 1 | **7a F1 ghép vi ≥ 0,80** | 0,798 fp32 (0,803 / 0,799 / 0,793); **int8 0,788**; dòng (a) 0,764 | −0,01…−0,04 | sát; luật báo «đạt» cần TB ≥ 0,80 và ≥ 2/3 seed |
| 2 | **7b F1 xoá ≥ 0,65** | vi 0,375 · en 0,524 | −0,27 / −0,13 | xa; oracle nói không có đường |
| 3 | **Req 10 ghép vi**: ≥ 78 % thao tác có cả hai mép lệch ≤ 0,5 s | 0,676 (en 0,799 đạt, int8 0,792) | −0,10 | xa |
| 4 | **Req 10 xoá**: mối nối cách vùng khoanh ≤ 500 ms, ≥ 78 % | vi 0,249 · en 0,394 | −0,53 / −0,39 | rất xa |
| 5 | **Nhóm điều kiện ≥ 60 % mức gốc** | vang: 8/8 ô ghép < 0,6 (vang03 ×0,17, vang06 ×0,04); kênh gọi / app ghép vi 5/14 ô (Zalo ×0,46); xoá phần lớn ô < 0,6 | | xa với vang |
| 6 | **Tập sửa tay ≥ 60 %** (báo riêng; do người thật sửa bằng Audacity…) | vi 37 % [KTC 27–49] trên 73 ca · en 53 % [42–64] trên 80 ca | −0,23 vi | xa; bộ còn nhỏ (cần ≥ 150 ca) |
| 7 | **RTF phần P4 ≤ 0,06** (4 nhân thật) | 0,074 dưới cách chạy P0 đã chốt (nền 0,054 + thành viên 0,021) | −0,014 | phụ thuộc P0 có tính nhánh FT-4v vào P4 không |
| 8 | **Req 4 hệ thống**: vu oan ≤ 3 % tệp thật | vi 5,9 % (phần chỉ do P4 1,5 %; tắt hẳn P4 vẫn còn 4,4 % do lane P3) · en 3,3 % (P4 1,3 %) | | vi không phải việc riêng của P4 |

Đã đạt: 7a en 0,865; Req 10 ghép en 0,799 (biên mỏng); Req 11 IoU ghép en ≥ 0,85, vi ≈ 0,80 (sát).

## 3. Những gì đã biết (đừng đề xuất lại dưới tên khác)
**Đòn bẩy từng có lãi thật:**
- Thành viên **khác nền, có tinh chỉnh, gộp muộn**: whisper +0,045 7a vi, Zipformer cộng thêm.
- Đặc trưng đóng băng đưa vào HGB / LightGBM luôn cho lãi 0.

**Đã thử và đóng (12/11):**
- **Bagging seed thành viên.** 3 seed cho 7a vi 0,804 với 2/3 seed ≥ 0,80, nhưng RTF lên 0,073. Để giảm chi phí thì đã thử:
  - chưng cất về 1 seed: thầy thuộc bài, nhãn mềm ≈ nhãn cứng;
  - cổng theo p nền;
  - cascade: chỉ chạy thêm seed khi điểm sát ngưỡng → 7a vi +0,0025, chưa đủ;
  - chạy song song seed;
  - int8 cho thành viên → 7a vi tụt.
- **Thành viên thứ ba WavLM-base-plus.** Độc lập (corr 0,14) nhưng yếu (AUC 0,84), làm AUC vùng đuôi giảm.
- **Đầu nhận biên kiểu BAM** cho whisper: +0,002.
- **Phổ đa thang, CNN học từ đầu:** bước 0 trượt.
- **Tăng cường điều kiện cho thành viên.** Khi thay thành viên: điều kiện +0,05 nhưng 7a vi −0,012. Khi trung bình bản sạch với bản tăng cường (ZB): 7a vi 0,802 nhưng điều kiện chỉ +0,014 và Req 10 xoá vi −0,007.
- **FT-4v 6 tầng** (để rẻ như FT-2): 7a vi 0,560 so với 0,698.
- **Kênh xoá:**
  - thành viên xoá X1 trộn λ lồng theo fold: 7b vi +0,03 nhưng không ổn định giữa các seed, vu oan +4, dòng xoá nuốt dòng ghép;
  - mô hình ngôn ngữ «thiếu nội dung» (xlm-roberta, kể cả với văn bản hoàn hảo): AUC 0,65–0,70.
- **Vu oan / Req 4:**
  - siết ngưỡng;
  - cổng «ngắt tự nhiên» (lặng, nhảy mức);
  - âm cứng hội thoại / gọi video: tệp bị báo nhầm không có dấu vỡ gói.
- **Sửa tay:** học lại whisper trên 1 184 tệp tự sinh «giống sửa tay» → +1,6 điểm, chưa đủ.

**Oracle và phân rã đã đo:**
- 7b không tới 0,65 kể cả khi nới ngân sách vu oan lên 10 lần.
  - Giả định Gauss trong chứng minh cũ thực ra lạc quan ×1,7–3: AUC ứng viên +0,052 chỉ cho 7b +0,034.
  - Nhãn xoá đúng vị trí (sai ≤ 25 ms). 91 % mốc xoá vi nằm sát lời, không phải cắt trong khoảng lặng.
- Req 10 xoá: mọi cách chỉ chấm lại các đỉnh sẵn có bị chặn ở 0,71–0,78, kể cả verify hoàn hảo. Chỉ một nguồn đề cử ứng viên dày mới mở được trần (0,98), nhưng tốn RTF khoảng +0,03.
- Req 10 ghép vi: Req 10 ≈ 0,92 × recall, nên 0,78 tương đương 7a vi ≈ 0,86–0,87. Phân rã 885 thao tác:

  | nhóm | tỉ lệ |
  |---|---|
  | đạt | 68,5 % |
  | dưới ngưỡng 0,5–1× (thứ hạng tín hiệu, không phải ngưỡng) | 14,2 % |
  | dưới ngưỡng < 0,5× | 7,5 % |
  | lệch mép | 6 % |
  | nhầm loại ghép ↔ xoá | 2,9 % |

  Lỗ tập trung ở mức «kỹ», fade ≥ 30 ms và ghép cùng giọng. Theo mô phỏng, cần thêm một thành viên độc lập với AUC riêng khoảng 0,91.
- Điều kiện:
  - Với ngưỡng riêng theo điều kiện (in-sample), vang03 / Zalo / gọi ghi lại vi lên ×0,66–0,78, tức qua mốc.
  - vang06 (×0,32) và chồng điều kiện (×0,19) ngoài tầm. Ở vang06, chỉ 46–48 % thao tác còn đỉnh ứng viên.
  - Định tuyến vang (ước bao sóng / RT60 mù) đã trượt.
- Sửa tay khác dữ liệu máy sinh: cắt ở thung năng lượng giữa hai từ trong lời liền (−13…−26 dB), hố tại mối nối sâu hơn, đoạn chèn lấy từ bản ghi khác (65–78 %, dev 0–17 %). 63 % ca vi bị trượt có điểm FT-4v thấp hơn ngưỡng hơn 3 logit tại mốc.

## 4. Câu hỏi cho Fable
1. Với ràng buộc RTF (còn ≈ 0,006 nếu P0 tính nhánh FT-4v vào P4, ≈ 0,012 nếu không) và int8, còn đường nào khác hẳn những gì ở mục 3 để:
   - đưa 7a vi ổn định qua 0,80 ở int8;
   - đưa Req 10 ghép vi về gần 0,78?
2. Nhóm điều kiện: «ngưỡng theo điều kiện» có trần tốt. Có cách nào ước điều kiện mù đủ tin cậy, hoặc chuẩn hoá điểm theo điều kiện, mà không cần định tuyến kiểu đã trượt?
3. Kênh xoá (7b, Req 10 xoá): có công thức bài toán nào khác (không «chấm lại đỉnh») vừa trong RTF không, hay nên trình P0 đây là giới hạn?
4. Sửa tay: đòn bẩy rẻ nhất để thu hẹp khoảng cách giữa dữ liệu máy sinh và sửa tay, khi không được học trên bộ sửa tay?
5. Với từng chỉ tiêu, nên **làm tiếp** hay **trình P0 là giới hạn, kèm số**?
