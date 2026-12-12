# Đuôi tệp thật vi (b) của bản nộp H6I8_DAYDU (seed 0): vì sao bị chấm cao (15/11)

Long gỡ ràng buộc «Claude không phân tích âm thanh bộ nghe» ngày 15/11 («kệ P0, P0 cho tôi toàn quyền»).
Phân tích dưới đây **chỉ dùng để hiểu và sửa mô hình**. Không dùng để tự gán lại nhãn: chọn tệp theo điểm mô hình rồi loại ra là vòng tròn.

## 1. Điểm theo tầng tại khung cao nhất

Mã: `experts/P4/n1115/duoi/tang.py`. 581 tệp thật. [hạng] là hạng trong số tệp thật.

| tệp | nguồn | fuse1 gốc | fuse1' (FT-4v) | verify | cuối | nhóm |
|---|---|---|---|---|---|---|
| nguyen_ban_0114 | vox id00037 | 0,995 [1] | 0,997 [1] | 0,853 | 0,995 | A |
| nguyen_ban_0229 | celeb id00903 | 0,981 [6] | 0,980 | 0,757 | 0,990 | A |
| nen_cuc_bo_ky_0097 | vox id00037 | 0,325 [41] | 0,835 | 0,795 | 0,978 | B |
| vsasv_0179 | vsasv id00008 | 0,993 [2] | 0,992 | 0,898 | 0,975 | A |
| nguyen_ban_0353 | celeb id00945 | 0,992 [3] | 0,994 | 0,948 | 0,974 | A |
| vsasv_0006 | vsasv id00000 | 0,107 [101] | 0,965 | 0,441 | 0,953 | B |
| nguyen_ban_0339 | celeb id00962 | 0,978 [7] | 0,992 | 0,812 | 0,952 | A |
| nguyen_ban_0141 | celeb id00961 | 0,667 | 0,908 | 0,419 | 0,941 | B |
| vsasv_0113 | vsasv id00003 | 0,991 [4] | 0,791 | 0,853 | 0,937 | A |
| vsasv_0019 | vsasv id00001 | 0,060 [137] | 0,094 | 0,286 | 0,859 | B |

Mốc ghép thật (vi b, n = 1 876): trung vị điểm cuối 0,993. 56 % mốc có điểm ≥ điểm tệp thật hạng 3 (0,978).

- **Nhóm A:** mọi tầng đều cao, kể cả fuse1 gốc của P0.
- **Nhóm B:** verify thấp (0,29–0,60) nhưng tầng gộp muộn (whisper / Zipformer, cổng G1 p ≥ 0,1) thổi điểm lên 0,86–0,98.

## 2. Phổ quanh đỉnh (nhóm A; Claude xem ảnh)

| tệp | quan sát |
|---|---|
| **0353** | Đang nói (−40 dB) rơi thẳng xuống gần **số 0 tuyệt đối (−80 dB) khoảng 0,2 s**, nền ồn biến mất hẳn rồi quay lại → dấu cắt hoặc cổng ồn của video gốc |
| **0339** | Đoạn có năng lượng **bị cụt dọc** (−20 → −50 dB tức thì) giữa âm, nền sau khác nền trước; có thêm tiếng click 0,8 s sau → dấu cắt rõ |
| **0114** | Âm xát hoặc tiếng thở dày bị dừng đột ngột rồi vào âm tiết mới ngay; 1,3 s sau nền đổi hẳn → có thể là cắt dựng |
| **vsasv_0179** | Một **cú nổ dải rộng có cắt đỉnh** khoảng 0,15 s (ho / chạm micro), rồi tụt −40 dB → sự kiện tự nhiên, **báo nhầm thật** |
| **0229** | Có vạch âm sắc ngang chạy suốt (nhạc hoặc tiếng ù nền), âm tiết mới bắt đầu ngay sau một nguyên âm → khó phân định |
| **vsasv_0113** | Chuỗi hài đều trước đỉnh (bíp / nhạc?) rồi âm tiết bật mạnh → khó phân định |

## 3. Kết luận (dè dặt; chỉ một người xem ảnh, không nghe)

- **Ít nhất 2–3 trong 6 tệp nhóm A mang dấu biên tập của video nguồn** (VoxCeleb / CelebV / VSASV lấy từ YouTube).
  - Ở các tệp này mô hình có lẽ **đúng**, còn nhãn «thật» của natvi thì sai.
  - Trần 7a vi bị ghim bởi **nhiễu nhãn của tập đo**. Đây là việc của P0: tập natvi và thước đo thuộc P0. Mô hình không sửa được.
- **vsasv_0179 là báo nhầm thật** do sự kiện ồn đột ngột. Mô hình có thể học tránh được loại này (mẫu âm: ho, chạm micro, vỗ tay).
- **Nhóm B là lỗi của P4.** Tầng gộp muộn thổi điểm khi verify thấp. Thử ngay: cổng G1 cao hơn (job `55_cong_g`, p ≥ 0,3 / 0,5).
