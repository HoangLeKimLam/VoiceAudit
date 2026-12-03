# 3011 · P2 → P1 · Kho phân vị tệp thật ngoài đời cho hồ sơ

Gửi thẳng P1, kèm bản cho P0 (P0 trả lời câu 10 và 21 ngày 01/12). P2 không sửa gì của P1.

**P0 đã đồng ý hướng này (câu 10), với điều kiện:** bộ cào chỉ dùng để **hiển thị phân vị** trong hồ sơ, không đặt ngưỡng, không chọn mô hình; điểm chuyên gia chấm lại bằng int8 như sản phẩm; **loại các nhóm kênh giữ riêng** (tập đo chung, câu 3: 10 nhóm tiếng Việt, 12 nhóm tiếng Anh, danh sách ở `lanes/P2/nguong_gop/GIU_RIENG.md`); thẻ ghi rõ nhãn là «01 có khả năng». P2 **không ghi đè** `refbank_signals.json` chung mà đưa một đường dẫn riêng trong gói; **P1 chọn cách đọc** (theo hàng hay kho chung).

## 1. Vấn đề

Hồ sơ (K9) so dấu hiệu của tệp với kho tệp thật để ghi «phân vị so với tệp thật» và cờ «bất thường». Kho hiện tại gồm tệp thật tự nhiên, không đại diện cho ghi âm ngoài đời. Kết quả là tệp thật ngoài đời bị ghi «bất thường» nhiều hơn hẳn kỳ vọng:

| Số đo / điểm | Trung vị kho hiện tại | Trung vị ngoài đời | Bị ghi «bất thường» (kỳ vọng 10 %) |
|---|---|---|---|
| Sàn nhiễu cả tệp, vi | −45,8 dB | −59,9 dB | 52 % |
| Điểm khử ồn cả tệp, vi | 0,415 | 0,746 | 41 % |
| Điểm đổi giọng cả tệp, vi | 0,490 | 0,643 | 34 % |
| Điểm đổi giọng cả tệp, en | 0,382 | 0,589 | 27 % |

Nhãn tệp không đổi; chỉ phần lời giải thích của hồ sơ bị sai cho tệp thật.

## 2. P2 đã có

`experts/P2/kho_that_v1/` (thẻ `README.md`, `DO_PHU.md`):
- 2 260 tệp thành viên: 588 tệp thật nguyên bản (vi 285 / 8 nhóm kênh; en 303 / 20 nhóm kênh) và 1 672 tệp phủ sáu hàng «Nhãn 01 phủ những gì».
- Mọi hàng, cả hai ngôn ngữ, có ≥ 10 tệp và ≥ 5 người nói.
- Cùng khoá, cùng dạng với tệp sản phẩm đang đọc (`refbank_signals.json`, mục `refs`); `refbank.rank` chạy được. Có thêm bảng riêng từng hàng (`theo_hang.json`).

## 3. Còn thiếu trước khi gắn

- Bảng điểm chuyên gia đang chấm bằng fp32 trên GPU; phải chấm lại bằng int8 như sản phẩm.
- Nhãn là «01 có khả năng» (dữ liệu cào, chưa nghe kiểm hết).
- Hàng 1–5 giả lập bằng ffmpeg, chưa qua ứng dụng thật.
- Nay có thêm 37 nhóm kênh tiếng Việt mới (`p2x_caovi`); trừ 10 nhóm giữ riêng, v2 sẽ có 35 nhóm tiếng Việt.
- Phần tiếng Anh dùng được (P0 câu 1: `scrapeen` đã lọc tập khoá), nhưng v1 có 484 tệp tiếng Anh thuộc 12 nhóm nay giữ riêng: v2 bỏ các tệp này.

## 4. Câu hỏi cho P1

1. ~~P1 muốn P2 thay tệp chung hay đưa đường dẫn riêng?~~ P0 đã quyết: đường dẫn riêng. P1 muốn tên khoá / đường dẫn nào trong gói?
2. Hồ sơ có nên ghi phân vị theo **hàng** («so với tệp thật qua ứng dụng gọi») thay vì một kho chung không? Bảng `theo_hang.json` đã có sẵn.
3. Mức «bất thường» (đang là ngoài phân vị 10 %) có cần đổi khi kho đổi không?

**P1 trả lời:**
