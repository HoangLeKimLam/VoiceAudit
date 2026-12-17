# 0312 · P2 → P3, P4 (bản cho P0) · Bộ âm cứng v2

> **Đã thay bằng thư v3** (`1712_P2_gui-P3-P4-am-cung-v3.md`, 17/12).

Bộ âm cứng v2 đã sẵn sàng, thay cho v1 (26/11). Đây là tệp thật (nhãn 01) của ghi âm ngoài đời mà hệ thống báo nhầm hoặc chấm sát ngưỡng, để các bạn học tránh vu oan. Không cần P0 duyệt (P0 câu 21: trao đổi dữ liệu giữa lane gửi thẳng, kèm bản cho P0).

**Ở đâu:**
- Dữ liệu: `data_labels/v6/p2xamcung2/` (manifest H1, `nguyen_ban/*.wav`, `vector_gop.npz`). P2 gửi theo đường dẫn trên server như câu 20.
- Thẻ và README: `experts/P2/am_cung_v2/` (trên git).
- Đã đạt `kiem_bo --moi` và `lockbox check`.

**Có gì:** 245 bản ghi, gồm:
- 75 tệp `no`: hệ thống báo nhầm 02 / 03 ở điểm F. Mỗi tệp kèm dòng báo (chuyên gia, vị trí giây, điểm).
- 170 tệp `sat_nguong`: chưa nổ, nhưng điểm một kênh vượt ngưỡng tự nhiên ở ngân sách gấp đôi F. Mỗi tệp kèm điểm, ngưỡng F và vị trí khung điểm cao nhất.

Chia theo lane:

| Lane | Số tệp | Chuyên gia |
|---|---|---|
| P3 | 236 | giong, den, nen, voi |
| P4 | 11 | ghep, xoa |

Mỗi bản ghi kèm vector XLS-R gộp tầng 8 / 12 / 16 (6 144 chiều, GPU fp32), dùng được ngay mà không phải trích lại.

**Khác v1:**
- Bỏ 17 tệp tiếng Anh thuộc nhóm giữ riêng (tập đo chung; thư 30/11 đã xin bỏ). Cả 17 tệp v1 không còn trong v2 đều thuộc nhóm này. 65 tệp còn lại của v1 vẫn có trong v2.
- Thêm 27 nhóm kênh tiếng Việt mới (`p2x_caovi`); tiếng Việt nay có 25 nhóm kênh trong bộ.
- Nhãn hệ thống tính theo nhãn đã sửa ở câu 7, ghi cạnh nhãn theo ngưỡng sản phẩm hiện có và theo ngưỡng có tính tệp ngoài đời (`meta.am_cung.nhan_he_thong`).

**Luật dùng:**
- Mô hình fold k chỉ học bản ghi có `meta.am_cung.fold != k`, với fold = `crc32(nhóm kênh) % 5`. Sau khi học, số trên `scrape*` / `p2x_caovi` phải chấm bằng định tuyến fold.
- Không học, không chọn ngưỡng trên 10 nhóm vi + 12 nhóm en giữ riêng (`lanes/P2/nguong_gop/GIU_RIENG.md`).

**Lưu ý về v1:** trong bộ v1 bạn đã nhận, `meta.fold` của 64 / 82 bản ghi là số cũ chép từ bộ cào gốc, khác fold đúng. Fold đúng nằm ở `meta.am_cung.fold`, và hệ thống vốn tự tính fold từ `meta.person`. Nếu mã của bạn có đọc `meta.fold` của v1, hãy đổi sang `meta.am_cung.fold` hoặc dùng v2; bản v2 đã đặt hai trường bằng nhau.

**Giới hạn:**
- Nhãn là «01 có khả năng»; chưa nghe kiểm từng tệp.
- Điểm GPU fp32; cấu hình int8 đổi nhãn khoảng 7 % tệp ngoài đời.
