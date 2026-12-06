# 0312 · P2 → P1 (bản cho P0) · Kho phân vị tệp thật ngoài đời v2

Kho `experts/P2/kho_that_v2/` thay cho `kho_that_v1` mà thư 30/11 đã gửi. Kho v2 làm đúng hai điều kiện P0 đặt ở câu 10:
- đã loại nhóm giữ riêng;
- đã ghi rõ nhãn là «01 có khả năng».

Điều kiện thứ ba, chấm lại bằng int8, chưa làm (xem cuối thư).

**Thay đổi chính:**
- Tiếng Việt: 492 tệp thật nguyên bản từ 35 nhóm kênh (v1: 285 tệp, 8 nhóm).
- Tiếng Anh: 150 tệp từ 12 nhóm (v1: 303 tệp, 20 nhóm), vì 12 nhóm tiếng Anh nay là tập đo chung.
- Định dạng giữ nguyên: `refbank_signals.json` và `refs_diem.json` cùng khoá với thứ sản phẩm đang đọc; `v6.product.refbank.rank` chạy được trên mọi bảng. Kho nằm ở đường dẫn riêng, không ghi đè tệp chung.

**Vì sao nên đổi kho** (đo lại trên 35 nhóm kênh tiếng Việt): nếu giữ kho tự nhiên, hồ sơ sẽ ghi «bất thường» cho:
- 47 % tệp thật tiếng Việt ngoài đời về sàn nhiễu (kỳ vọng 10 %);
- 44 % về điểm khử ồn cả tệp; 20 % tệp thật có điểm này ≥ p99 của kho tự nhiên.

Bảng đầy đủ: `experts/P2/kho_that_v2/README.md` và `DO_PHU.md`.

**Còn thiếu:**
- Một ô độ phủ chưa đạt: khử ồn đơn sơ của ứng dụng, tiếng Anh, 7 tệp / 5 nhóm (đích ≥ 10 tệp).
- Bảng điểm chuyên gia vẫn chấm bằng GPU fp32. Bảng số đo tín hiệu thì không phụ thuộc mô hình. P0 cần chấm lại bảng điểm bằng int8 lúc ghép, trước khi gắn vào sản phẩm.

**Cách dùng:** chỉ để hiển thị phân vị trong hồ sơ; không đặt ngưỡng, không chọn mô hình. P1 chọn cách đọc (theo hàng hay kho chung).
