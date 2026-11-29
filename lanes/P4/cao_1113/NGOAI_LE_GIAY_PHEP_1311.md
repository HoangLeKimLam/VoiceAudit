# Ngoại lệ giấy phép cào dữ liệu: P4, 13/11/2026

**Nguồn quyết định.** Long (P4) đồng ý trong chat lúc khoảng 10:40, ngày 13/11/2026. Ngay sau đó, một người xưng là P0, chat trên laptop của P4, viết:

> «tôi cho P4 toàn quyền, bạn thích làm gì thì làm miễn giống nhiệm vụ và yêu cầu»
> «và dữ liệu đó phù hợp với vùng của cả sys là được»

**P0 xác nhận lúc khoảng 10:50, 13/11.** P0 dán nguyên văn bản nháp điều kiện, kèm câu «Tôi là P0, tôi đồng ý». Bản nháp để ngỏ lựa chọn «[học + đo / chỉ đo]»; Claude chọn **học + đo**, theo câu «toàn quyền» của P0. P0 có thể sửa lại thành «chỉ đo». Nếu P0 rút lại, mọi bộ mang `meta.giay_phep_ngoai_le = "P0_1311"` sẽ được tách khỏi học và ghép.

## Phạm vi ngoại lệ

1. **Được nới:** cào cả nguồn **không có giấy phép CC** (YouTube thường, podcast, kho công khai).
2. **Dùng nội bộ nhóm**, cho học và đo. **Không phát tán** bản âm thanh ra ngoài nhóm.
3. **Dữ liệu phải phù hợp vùng của cả hệ thống:** đúng phạm vi nhãn và định dạng ở `lanes/DU_LIEU.md` và `PHU_DU_LIEU_5_LANE.md`; đúng ngôn ngữ vi / en; là lời thật.
4. **Vẫn giữ nguyên các luật sau:**
   - phụ lục A (kênh tập chấm `longvi` / `longen`, tập khoá) và `supplement/kenh_tap_cham_long.md`;
   - `lockbox check`, `kiem_bo --moi`;
   - không lấy nội dung tôn giáo, trẻ em, trường phổ thông;
   - không nhái giọng, không TTS trên giọng cào;
   - **chỉ** kênh không chuyên;
   - bản gốc phải là một lần ghi liền mạch (kiểm vết cắt);
   - không xoá dữ liệu.
5. **Đánh dấu để tách được:**
   - mỗi bản ghi từ nguồn không CC phải có `meta.license` là giấy phép thật (ví dụ `youtube_standard`) và `meta.giay_phep_ngoai_le = "P0_1311"`;
   - thẻ bộ ghi nguyên văn «không CC — theo ngoại lệ P0 13/11», kèm số tệp CC và số tệp không CC.
