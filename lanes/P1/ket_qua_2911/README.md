# Bảng kết quả P1, 26/11 – 29/11/2026

Đây là bản chép các bảng tóm tắt `.md` mà các lần chạy thử sinh ra. Bản gốc nằm ở `.tmp_v6/results/` và `data_labels/v6/<bộ>/_kiem/`; cả hai thư mục bị `.gitignore` chặn, nên chép ra đây cho người khác đọc được.

- Không có log, âm thanh hay JSON thô.
- Không có đáp án bộ test (`p1_dieukien_v5/_kiem_dap_an.md`).
- Tệp tên `<bộ>__<tên>.md` chép từ `data_labels/v6/<bộ>/_kiem/<tên>.md`.

## Đọc gì trước

| Câu hỏi | Tệp |
|---|---|
| K1 F0 đã cài (`C12+S1b+B2+B3`) so với K1 cũ, trên thước chung | `SO_goc__C12+S1b+B2+B3.md`, `k1_axes_p1chung_C12+S1b+B2+B3.md`, `k1_axes_p1chung_goc.md` |
| Cùng việc so đó, trên T1.x của P1 | `k1_axes_p1set_goc.md`, `k1_axes_p1set_C12+V4+S1b+B2+B3.md` |
| e2e sản phẩm với K1 F0 (bài kiểm bắt buộc) | `e2e_v9F_p1_2911_k1F0.md`, so với mốc `e2e_v9F_p1_2611.md` |
| B4 (dải tần) trước bộ chọn mới: chưa qua luật chọn | `SO_k1moi_2811__B4.md` (thước chung), `SO_p1set_k1moi_2811__B4.md` (bộ thiết kế) |
| B4 trên bộ chọn mới `p1_b4chon_v1` (qua luật chọn), rồi cài | `SO_p1b4_k1moi_2911__B4.md`, `k1_axes_p1b4_*.md`, `p1_b4chon_v1__README.md` |
| K1 F0+B4 đã cài, trên thước chung và T1.x | `k1_axes_p1chung_k1moi_b4.md`, `k1_axes_p1set_k1moi_b4.md` |
| e2e sản phẩm với K1 F0+B4 | `e2e_v9F_p1_2911_k1B4.md`, so với `e2e_v9F_p1_2811_k1F0.md` (cùng chế độ Y) |
| Bộ nói chồng mới, mốc K1 F0 | `p1_noichong_v2__README.md`, `p1_noichong_v2__KET_QUA_NOI_CHONG.md` |
| Bộ Antigravity dựng (hàng 16, 19) | `p1_loai_v1__README.md`, `p1_nguoi_v1__README.md`. Nhãn còn vấn đề, xem nhật ký mục 2.50 |
| Các ứng viên K1 khác (S1, S1b, V4, V4b, M12, ECAPA, D1, N2, B1) | `CHAM_CHUNG_*.md`, `CHAM_P1SET_*.md`, `SO_*.md`, `k1_axes_p1chung_*.md` |
| Test v5 hàng ồn / nền / vang (mở một lần) | `p1_dieukien_v5__MO_TEST_V5.md`, `p1_dieukien_v5__MO_TEST_V5_VANG.md` |
| K1 trên ghi âm thật | `p1_tunhien_v1__KET_QUA_K1_2611.md`, `p1_tunhien_v2__KET_QUA_K1_2611.md` |

## Lưu ý

- **Sản phẩm v6 không tất định giữa các tiến trình** (`lanes/P1/BAO_LOI_SAN_PHAM_KHONG_TAT_DINH_2911.md`). Mỗi tiến trình rơi vào một trong hai chế độ, X hoặc Y; chế độ Y gặp khoảng 1/5 số lần. So e2e chỉ hợp lệ giữa hai lần chạy cùng chế độ.
  - Chế độ X: `_2611`, `_2611_k1goc`, `_2811_F`, `_2811_F2`, `_2911_k1F0`.
  - Chế độ Y: `_2811_k1F0`, `_2911_k1B4`.
  - Giả thuyết cũ «lệch do chạy song song GPU» đã bị bác: lần chạy B4 chạy một mình vẫn lệch.
- Bối cảnh, luật chọn và kết luận nằm ở `lanes/P1/BANG_24_CONSTRAINT_2811.md` và `lanes/P1/BAO_CAO_2811.md`.
