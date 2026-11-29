# Đề xuất: xếp VSS (và nguồn đã qua hậu kỳ) thành nhóm «tệp thật đã biên tập» riêng khi đặt ngưỡng và tính Req 4 — 08/11/2026

- **Lane / người đề xuất:** P4 (Long).
- **Muốn đổi gì:** ngưỡng ngân sách của kênh `ghep` / `xoa` đặt trên tệp thật **không VSS** (đúng dòng (b) của `bao_3_dong.py`); tệp thật VSS báo riêng là «tệp thật đã biên tập» (dòng (c)), không trộn vào Req 4 chính và không dùng để đặt ngưỡng. Không đổi `meta.person`, fold hay manifest. Đây là phương án C trong thư P0 23/10 — đề xuất làm **không chờ** bài nghe mù, vì có bằng chứng độc lập dưới đây.
- **Vì sao — bằng chứng mới, độc lập với bài nghe** (`experts/P4/dem/E4_THAT_NGOAI.md`, `E6_AM_NGOAI.md`; verify_v1, ngansach3 natvi / naten, dòng (a)):

| nguồn tệp thật ngoài (không học) | kiểu | vu oan 03 |
|---|---|---|
| Common Voice vi + FPT FOSD + VLSP2020 (450) | lời đọc | **0 / 450** |
| DataHive (117 cửa sổ, 8 cuộc gọi app) | hội thoại vi **thô** | **0 / 117** |
| YODAS2 vi (135 cửa sổ, 27 video YouTube CC BY) | nói chuyện vi **đã biên tập** | **5 / 135 = 3,7 %** (dòng b 6,7 %) |
| *VSS (natvi)* | *talk show đã biên tập* | *30 / 354 = 8,5 % (dòng c)* |

Mô hình gần như không báo nhầm lời người thật tiếng Việt chưa qua hậu kỳ; nó báo trên nội dung **đã biên tập** (VSS, YouTube vlog). Lời giải thích phù hợp nhất: trong các tệp đó có **vết cắt / nối thật** của hậu kỳ — tức chúng không phải «tệp không chỉnh sửa» theo định nghĩa nhãn 01. Bài nghe mù (bộ đã dựng, `VoiceAudit_dl/gui_nghe_vss/`) vẫn nên làm để xác nhận bằng tai.

- **Ghép thử / tác dụng** (`bao_3_dong`, verify_v1, ngansach3): dòng (b) không VSS: vu oan kênh 03 **6 / 570 = 1,1 %** (ngân sách hai kênh 1 %, sát), Req 4 vi 5,4 %, 7a 0,644, **7b 0,373** (dòng a 0,272). Dòng (c) báo riêng.
- **Ảnh hưởng tới lane khác:** P3 / P5 dùng cùng tập tệp thật để đặt ngưỡng → nên áp cùng quy tắc; Req 4 hệ thống tiếng Việt giảm tương ứng. P2 (kho tệp thật, cổng 01): VSS không nên vào kho «tệp thật» cho hồ sơ.
- **Cách quay lại nếu không ổn:** chỉ là cách chọn tập tệp thật khi đặt ngưỡng; đặt lại như cũ là xong. Nếu bài nghe mù ra «không nghe ra vết cắt» (theo tiêu chí trong `2210_P4_vss-mot-fold.md`) thì xem lại.
- **P0 duyệt:** 09/11/2026 · **ĐỒNG Ý** · Long (P4) duyệt thay P0 — P0 đã uỷ quyền toàn quyền cho Long (Long báo Claude 09/11/2026). Áp dụng từ 09/11: thước chính của P4 = dòng (b) (ngưỡng trên tệp thật không VSS); VSS báo riêng dòng (c) «tệp thật đã biên tập». Bài nghe mù vẫn làm khi có người nghe — nếu ra «không nghe ra vết cắt» thì xem lại.
