# Đề xuất P3 — 22/11/2026: chấm `fuse1` / `h2` của hệ thống cho các bộ dữ liệu mới của P3

- **Lane / người đề xuất:** P3
- **Muốn đổi gì:** nhờ P0 chạy mô hình hệ thống (`fuse1` khung (T, 6) và đầu cả tệp `h2` (3,)), **OOF theo fold người nói** như với natvi / naten, trên 4 bộ mới của P3: `data_labels/v6/p3nen` (4.113), `p3giong` (2.000), `p3vc` (584), `p3haikenh` (300; kênh trái). Không cần đổi mã hệ thống hay nhãn.
- **Vì sao:**
  1. Gói `experts/P3/p3_v3` xếp chồng LightGBM khung lên `fuse1`, đầu `giong` en dùng `h2`. Mã tạo `fuse1` / `h2` không có trong bộ gửi (chỉ có OOF đã chấm của natvi / naten), nên trên bộ mới P3 **chỉ đo được thành phần riêng của P3** (TCN khung + đầu trên vector gộp XLS-R), không đo được gói đầy đủ như sản phẩm sẽ chạy.
  2. `PHU_DU_LIEU_5_LANE.md` đòi báo «công cụ chưa thấy tụt ≤ 10 điểm» và vu oan trên đối chứng 01 (WebRTC ≤ 2, dịch < 2 nửa cung, đổi tốc độ 5–12 %). Các ô này chỉ có trong bộ mới.
  3. `ghep_thu` hiện chỉ chấm natvi / naten; muốn đưa bộ mới vào thước đo chung thì cũng cần điểm nền của hệ thống trên chúng.
- **Số đo hiện có (thành phần P3, ngưỡng hệ thống):** `experts/P3/p3_v3/ngoai_p3v3.md`. Ví dụ: khử ồn đoạn giữ kín vi 0,68 / en 0,89; đổi giọng DSP đoạn giữ kín en 0,54 (tụt 26 điểm so với công cụ đã thấy); chuyển giọng AI một đoạn tiếng Việt chỉ 0,04–0,09; vu oan đối chứng dịch < 2 nửa cung en 0,44–0,55.
- **Đặc trưng XLS-R:** P3 đã dựng lại khung / vector gộp cho bộ mới (`experts/P3/p3_v3/xlsr_tai_tao.py`, cùng mô hình và commit ghim; khung R² 0,97 so với PCA-64 của P0) ở `.tmp_v6/cache/p3v3_xlsr/` — **không** ghi vào cache chung. Nếu P0 chạy bằng mã trích gốc thì nên dùng bản của P0.
- **Ghép thử:** không áp dụng (xin điểm nền, không đổi kênh).
- **Ảnh hưởng tới lane khác:** không. P2 / P4 / P5 có thể dùng `p3haikenh` / `p3vc` làm âm cứng chéo (P5: chuyển giọng AI = 02 của P3, không phải giọng máy 03).
- **Ước lượng máy:** ~7.000 tệp ngắn (≤ 20 s), cùng cỡ một lần chấm natvi; GPU.
- **Cách quay lại nếu không ổn:** chỉ thêm tệp điểm OOF mới, không ghi đè cache hiện có.
- **P0 duyệt:**
