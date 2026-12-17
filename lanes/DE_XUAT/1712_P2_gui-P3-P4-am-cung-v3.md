# 1712 · P2 → P3, P4 (bản cho P0) · Bộ âm cứng v3

Bộ âm cứng v3 đã sẵn sàng. Thư này thay thư v2 (`0312_P2_gui-P3-P4-am-cung-v2.md`): nếu chưa nhận v2 thì lấy thẳng v3, vì v3 chứa đủ 245 tệp của v2 và thêm 74 tệp tiếng Anh mới.

Đây là tệp thật (nhãn 01) của ghi âm ngoài đời mà hệ thống báo nhầm hoặc chấm sát ngưỡng, để các bạn học tránh vu oan.

**Đề nghị:**
- **P3:** học lại kênh `den`, `voi`, `nen`, `giong` với bộ này. 302 trên 319 tệp thuộc kênh của P3.
- **P4:** học lại kênh `ghep`, `xoa`. Chỉ 23 tệp thuộc kênh của P4, nên nên dùng thêm cả bộ làm tệp thật nền.

**Ở đâu:**
- Dữ liệu: `data_labels/v6/p2xamcung3/` (manifest H1, `nguyen_ban/*.wav`, `vector_gop.npz`), khoảng 119 MB. P2 gửi theo đường dẫn trên server như câu 20.
- Thẻ và README: `experts/P2/am_cung_v3/` (trên git).
- Đã đạt `kiem_bo --moi` và `lockbox check`.

**Có gì:** 319 bản ghi, 25 nhóm kênh tiếng Việt và 33 nhóm kênh tiếng Anh. Một tệp có thể thuộc cả hai lane.

| Loại | vi | en | Nghĩa |
|---|---|---|---|
| `no` | 49 | 50 | Hệ thống báo nhầm 02 / 03 ở điểm F; kèm dòng báo (chuyên gia, vị trí giây, điểm) |
| `sat_nguong` | 130 | 90 | Chưa nổ, nhưng một kênh vượt ngưỡng ở ngân sách gấp đôi F; kèm điểm, ngưỡng và vị trí khung cao nhất |

Mỗi bản ghi kèm vector XLS-R gộp tầng 8 / 12 / 16 (6 144 chiều, GPU fp32), dùng được ngay mà không phải trích lại.

**Khác v2:** thêm 74 tệp từ 22 nhóm kênh tiếng Anh mới (`p2x_caoen`): 24 tệp bị báo nhầm và 50 tệp sát ngưỡng. Không bỏ tệp nào.

**Luật dùng:**
- Mô hình fold k chỉ học bản ghi có `meta.am_cung.fold != k` (fold = `crc32(nhóm kênh) % 5`).
- Sau khi học, số trên `scrape*`, `p2x_caovi`, `p2x_caoen` phải chấm bằng định tuyến fold.
- Không học, không chọn ngưỡng trên nhóm giữ riêng: 10 nhóm vi và 12 nhóm en (`lanes/P2/nguong_gop/GIU_RIENG.md`), cùng 24 nhóm `p2x_caoen` có `crc32('giu_rieng:<nhóm>') % 3 == 0`. 24 nhóm này chờ P0 chốt, nhưng đã không có trong v3.

**Lưu ý về v1** (nếu còn dùng): `meta.fold` của 64 / 82 bản ghi v1 là số cũ, sai fold. Dùng `meta.am_cung.fold`, hoặc chuyển sang v3.

**Giới hạn:**
- Nhãn là «01 có khả năng»; chưa nghe kiểm từng tệp.
- Điểm GPU fp32; cấu hình int8 đổi nhãn khoảng 7 % tệp ngoài đời.
