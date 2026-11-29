# Đề xuất: đổi cách giải mã đỉnh → dòng cho kênh ghép / xoá (Req 10 / 11)

- **Lane / người đề xuất:** P4 (Long), 23/10/2026.
- **Muốn đổi gì:** `v6/boundary/detect.py::decode_file` (mã của P0, dùng chung) — cách biến điểm khung thành dòng 03: hiện (a) dòng ghép = **cặp đỉnh** ghép cách ≤ 5 s, lẻ thì ±0,25 s; (b) dòng xoá = **±0,25 s** quanh đỉnh; (c) ≤ 2 dòng / 14 s.

## Vì sao (OOF, ngân sách 0,5 %/kênh; `experts/P4/dem/DINH_VI_fcombo_v_vbal.md`, bootstrap người nói 1 000 lần)

| chỉ tiêu | fuse1 | P4 `verify_v1` | chỉ tiêu |
|---|---|---|---|
| Req 10 mốc ≤ 500 ms — ghép vi / en | 0,352 / 0,531 | 0,429 / 0,629 | ≥ 0,78 |
| Req 10 — xoá vi / en | 0,117 / 0,214 | 0,170 / 0,247 | ≥ 0,78 |
| Req 11 IoU — ghép vi / en | 0,513 / 0,595 | 0,596 / 0,652 | ≥ 0,80 |

Điểm khung tốt hơn (7a/7b tăng, CI dương) chỉ kéo định vị lên 5–10 điểm; khoảng cách còn lại nằm ở giải mã:
1. **Ghép cặp đỉnh mù**: hai mép của một đoạn ghép không luôn cùng vượt ngưỡng (đoạn dài > 3 tiếng: mốc đúng chỉ 21 % vi / 41 % en) → dòng ±0,25 s quanh một mép → IoU thấp, mép kia lệch > 500 ms. Khi có 2 chỗ sửa gần nhau, cặp đỉnh ghép nhầm mép của hai đoạn khác nhau.
2. **Dòng xoá cố định ±0,25 s**: Req 10 cho xoá tính «mối nối cách vùng ≤ 500 ms» — đỉnh lệch > 0,25 s là trượt; đỉnh xoá của mô hình thường rộng 3–6 khung và dịch về phía khoảng lặng.
3. **Trần 2 dòng / 14 s** cắt bớt tệp `da_hai_cho` (vi 49 % bắt).

## Đề xuất (ba mức, P0 chọn; không đổi hợp đồng H3/H4, chỉ đổi mã giải mã)

| | Làm gì | Cần gì từ P4 | Rủi ro |
|---|---|---|---|
| **G1 — nới dòng xoá theo độ rộng đỉnh** | start/end = khoảng mà điểm ≥ ½ đỉnh (tối thiểu ±0,25 s, tối đa ±0,5 s) | không | vùng rộng hơn → vu oan không đổi (cùng số đỉnh), Req 10 xoá tăng |
| **G2 — nối hai mép ghép bằng cột «trong đoạn»** | P4 nộp thêm cột `doan_ghep` (cột 4 H3, hiện `fspl = 0`): xác suất khung nằm trong đoạn ghép (đầu phụ segment-positional của H2 đã học). Dòng ghép = vùng `doan_ghep` vượt ngưỡng **chứa ≥ 1 đỉnh ghép**; không có vùng → như cũ | cột `doan_ghep` OOF (P4 làm) | cần ngân sách riêng cho `fspl` (đề nghị 0 % vu oan thêm: vùng chỉ dùng để *định hình*, không tạo dòng mới) |
| **G3 — bỏ trần cứng 2 dòng / 14 s cho dòng có biên vượt ngưỡng lớn** | giữ dòng thứ 3 nếu `nm` ≥ 2× ngưỡng | không | Constraint ≤ 2 dòng / 16 s của bản nộp — cần P0 xác nhận có được nới |

Đo: chạy `req_check` trên OOF với giải mã mới, so Req 10/11 và **Req 4 không đổi** (G1, G2 không thêm dòng); P4 cung cấp `experts/P4/do_dinh_vi.py` để đo tách kênh.

- **Ảnh hưởng tới lane khác:** giải mã dùng chung → P3 (`den`/`voi`) không bị chạm nếu chỉ đổi nhánh 03; P5 `giong_may` chung cột ghép nên hưởng/chịu cùng.
- **Cách quay lại:** cờ `--decode v1|v2` trong `decode_file`, mặc định v1.
- **P0 duyệt:** 09/11/2026 · **ĐỒNG Ý G1 + G2 / v3** cho nhánh 03 của P4 (giải mã `experts/P4/giai_ma_v3.py`, cấu hình tốt nhất quét 08/11; không thêm / bỏ dòng → vu oan không đổi); **KHÔNG nới G3** (giữ ràng buộc ≤ 2 dòng / 16 s của bản nộp). Mã chung `v6/boundary/detect.py` của P0 không sửa — P4 giải mã cột của mình bằng v3 khi nộp. Long (P4) duyệt thay P0 — P0 đã uỷ quyền toàn quyền cho Long (Long báo Claude 09/11/2026).

## Cập nhật 08/11 — giải mã v3 (`experts/P4/giai_ma_v3.py`, `experts/P4/dem/GIAI_MA_V3_QUET*.md`)

Mở rộng G2: dự phòng ghép cặp với đỉnh ghép phụ (≥ 0,5 × ngưỡng, cách 0,3–5 s), bám mép vùng về đỉnh cột ghép ±0,2 s, ghép cặp gần cho đoạn dán ngắn, dịch dòng về phía có «đoạn ghép». Không tạo / bỏ dòng → tệp bị báo và vu oan không đổi. Quét 28 cấu hình trên OOF verify_v1: Req 11 IoU ghép tốt nhất **vi 0,794 / en 0,798** (G2 τ 0,15: 0,790 / 0,791), 7a đổi ≤ 0,02.
Chẩn đoán: 58 % (vi) / 40 % (en) dòng ghép khớp là chỗ sửa < 1 s; độ rộng dòng ≈ độ dài thật (tỉ lệ 0,98), mép **không lệch hệ thống** (trung vị ≈ 0 ms, tứ phân vị ±20 ms) → trần IoU ≈ 0,80 nằm ở độ chính xác định vị của bộ phát hiện (khung 20 ms), không ở giải mã. Đề nghị P0 dùng G2 (τ 0,15) hoặc v3 `--tau 0.15 --cap 0.5 --bam 0.2`; muốn vượt 0,80 chắc chắn cần bộ phát hiện định vị tốt hơn (cùng đòn bẩy với 7b).
