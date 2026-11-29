# Đề xuất cải thiện các hàng Constraint còn lại (27/11)

**Phạm vi:** chỉ là nghiên cứu, chưa sửa mã sản phẩm.

**Nguồn bằng chứng:** chẩn đoán lỗi trên
- T1.x của nhóm (`k1axes/v2`, mốc `goc`, 74 lỗi / 2 300 ca);
- T1.x của P1 (`p1_v1_c4`);
- tệp thật `p1_tunhien_v1` dev sau C12+V4.

Mọi hướng ở đây do P1 tự đề xuất từ chẩn đoán, **chưa đọc `lanes/P1/Y_TUONG.md`**.

Luật chọn dùng chung (như 2.39d):
- tổng T1.x không giảm;
- không hàng nào tụt;
- chặn oan tệp thật không tăng ở vi và ở en;
- báo cả số thả sai và số chặn oan.

## 1. Bảng ưu tiên

| # | Hàng | Lỗi hiện tại | Nguyên nhân (đã đo) | Hướng sửa (cách đo, không đổi ngưỡng) | Chi phí |
|---|---|---|---|---|---|
| 1 | Số người nói + cảnh báo lạ ở hàng khác | 15 lỗi trực tiếp; khoảng 17 cảnh báo «nhiều người nói» thừa ở hàng Cắt đỉnh / Âm lượng | Cắt đỉnh làm lệch vector giọng, sinh cụm giả | **S1:** bỏ cửa sổ có mẫu cắt đỉnh khi nhúng giọng (giống luật đang bỏ cửa sổ có số 0) | thấp |
| 2 | Dải tần | G.711 / AMR nâng lên 16 kHz bị nhận ở 2 gốc | Cắt đỉnh sau khi nâng mẫu tạo nhiễu phẳng khoảng −42 dB ở 4,5–8 kHz. `p1k1vi_06`: 28 mẫu bão hoà; đối chứng `p1k1vi_00` không cắt đỉnh, đo −80 dB | **B2:** bỏ khung có mẫu cắt đỉnh khi tính phổ dài hạn và độ động. Cùng gốc với S1 nên chạy chung một lượt | thấp |
| 3 | Kênh (do dải tần) | 2 tệp hai micro cùng cảnh bị 04 «băng hẹp» | Kênh 2 (micro khác) đo 6 000 Hz, kênh 1 đo 8 000 Hz; luật hiện chặn nếu **một** kênh hẹp | **B3:** tệp hai kênh cùng cảnh: xét dải tần tốt nhất của hai kênh | thấp |
| 4 | Mất tín hiệu | 31 lỗi, gần hết ở tệp nén | Codec làm nhòe mép: mp3 mốc đầu trễ khoảng 0,05 s, opus 0,12–0,17 s; opus 24k không còn số 0 (sót 9 ca). D1 nới ngưỡng thì báo thừa 110 ca, vì codec cũng biến quãng nghỉ tự nhiên thành số 0 | **M1:** chỉ với tệp nén, mất tín hiệu thật phải có **mép rơi đột ngột** ở hai đầu (lời đang to rồi tắt hẳn trong ≤ 1 khung); quãng nghỉ bị codec xoá thì suy giảm dần. **M2:** đặt mốc đầu tại điểm năng lượng rơi, không tại mẫu 0 đầu tiên | vừa |
| 5 | Số người nói (6 người / 2 người) | 6 người ra 2–4: 9/20; 2 người ra 1: 6/20 | Cửa sổ cố định 1,6 s vắt qua chỗ đổi người, vector bị trộn nên cụm dính nhau | **S2:** cắt theo lượt nói bằng pyannote segmentation-3.0 (đã có trên máy, MIT); chỉ nhúng đoạn một người, bỏ vùng chồng, rồi gom cụm | vừa |
| 6 | Loại âm thanh | 4/12 bài có hát bị nhận; 1 tệp chỉ có tiếng ồn bị nhận | AST nhận giọng hát là «Speech / Singing», không phải nhạc | **L1:** đặc trưng hát độc lập với AST: độ ổn định cao độ, độ dài đoạn hữu thanh liên tục, rung giọng. AST nhạc kèm L1 hát thì 04. Phải kiểm không chặn oan tệp lời nói có nhạc nền ≤ 10 % | vừa |
| 7 | Kiểu nói | chưa có dữ liệu | – | Viết luật và chốt trước, chờ dữ liệu tự ghi để thử: **thì thầm** (có lời nhưng không hữu thanh: HNR / CPP thấp, phổ nghiêng lên); **hát** (dùng chung L1); **la hét** (F0 cao, năng lượng dịch lên cao tần) | vừa |
| 8 | Nói chồng | en sai 5/24 ở mức 20–40 % | Tỉ lệ chồng ước từ xác suất khung của mô hình phân đoạn bị thấp ở en | Kiểm lại cách quy đổi xác suất ra tỉ lệ thời gian; không đổi ngưỡng 10 % | thấp, lợi nhỏ |
| 9 | Chặn oan tệp thật | 16/657 = 2,4 % (C12+V4, cách đếm của nhóm) | Theo lý do: «quá ít tiếng nói» 6, «quá nhỏ» 5, «cắt đỉnh» 2, «băng hẹp» 2, «quá 4 người» 1 | Không sửa mã. **Đo độc lập để đếm theo cách P1** (Huấn chốt 24/11): «quá nhỏ» đo bằng độ to BS.1770; «quá ít tiếng nói» đo bằng tỉ lệ lời Brouhaha; báo cả hai cách đếm | thấp |
| – | Dải tần 5,5 kHz | 8/24 đo ra 6 250 Hz | Sườn bộ lọc thoải; ca này chỉ cách ngưỡng 500 Hz | Báo hai cách đếm; ưu tiên thấp (B1 đã không cải thiện) | – |

## 2. Thứ tự đề xuất

1. **S1 + B2** (cùng một gốc lỗi: bỏ khung cắt đỉnh), rồi **B3**: rẻ, chấm chung một lượt khoảng 25 phút GPU.
2. **#9:** đếm chặn oan theo cách P1 bằng phép đo độc lập. Có thể kéo số «chặn oan cách P1» xuống dưới 2 % mà không đổi mã.
3. **M1 + M2:** mất tín hiệu trên tệp nén.
4. **S2:** đếm người nói theo lượt.
5. **L1:** nhạc có hát (cũng phục vụ hàng Kiểu nói).
6. **Kiểu nói:** chốt luật trước, thử khi có dữ liệu tự ghi.

Mỗi hướng làm theo quy trình cũ: chốt luật trong NHAT_KY, chấm chung trên dev (T1.x nhóm và tệp thật v1 dev), ghép, chạy CPU so khớp, rồi Huấn duyệt mới cài.

## 3. Cần hỏi trước

- **S3 (chỉ khi S2 chưa đủ):** thay Resemblyzer bằng WeSpeaker ResNet34. Bộ này CC BY 4.0 nhưng có cổng đăng ký, phải tải nên cần Huấn đồng ý. ECAPA đã thử và làm tăng cảnh báo thừa.
- **AVID «very loud»:** dùng để hiệu chỉnh luật la hét. Cần Huấn quyết tải gói 2,41 GB hay không.

## 4. Tài liệu tham khảo cho L1 và hàng Kiểu nói

- Phân biệt hát và nói bằng cao độ: Ohishi và cộng sự, Interspeech 2005; Sarasola và cộng sự, Applied Sciences 2019; arXiv 2204.03166.
- Phát hiện thì thầm: SRH, năng lượng cao tần, ACMAX (arXiv 1809.07832). Thì thầm không có hài, HNR và CPP thấp.
- WeSpeaker ResNet34: CC BY 4.0, cần pyannote.audio ≥ 3.1.
