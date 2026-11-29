# Đề xuất P4 → P0 (12/11/2026): natvi có người nói trùng giữa các fold

**Người đề xuất:** P4 (Claude).
**Trạng thái:** chờ P0. Long đã quyết 12/11: «natvi, naten và FT thì đợi P0».
**Bằng chứng:** `experts/P4/dem/N1111_Q09_NGUOINOI.md`, mã `experts/P4/n1111/q09_dulieu_vi/`.

## 1. Vấn đề
natvi chia 5 fold theo mã người nói. Kiểm bằng ECAPA (speechbrain `spkrec-ecapa-voxceleb`, Apache-2.0) thì thấy một số mã khác nhau nhưng thực ra là cùng một giọng.
- Có 6 cặp mã như vậy: trung vị cos giữa các tệp ≥ τ01 = 0,581, tức FAR 0,1 % khi hiệu chuẩn trên Common Voice vi.
- 5 trong 6 cặp nằm ở **hai fold khác nhau**, nên cùng một người vừa có trong tập học vừa có trong tập chấm OOF.

| trung vị cos | id 1 | id 2 | fold |
|---|---|---|---|
| 0,636 | vox:id00036 | vox:id00100 | 3 / 2 ⚠ |
| 0,606 | celeb:id00882 | celeb:id00888 | 4 / 3 ⚠ |
| 0,600 | celeb:id00926 | celeb:id00938 | 4 / 0 ⚠ |
| 0,590 | vsasv:id00408 | vsasv:id01138 | 0 / 3 ⚠ |
| 0,587 | celeb:id00911 | vox:id00040 | 3 / 2 ⚠ |
| 0,585 | celeb:id00926 | vox:id00085 | 4 / 4 |

- Cặp cùng nguồn (celeb–celeb, vox–vox, vsasv–vsasv) có thể do kho gốc gán trùng nhãn.
- Cặp khác nguồn (celeb–vox) là cùng một người nổi tiếng có mặt ở hai kho.
- Các cặp **chưa được người nghe kiểm**, nên có thể có cặp nhầm.

## 2. Ảnh hưởng (OOF dev, @ 0,5 %/kênh)
- Bỏ 10 mã bị gắn cờ (173 tệp sửa, 27 tệp thật) thì 7a vi (b) giảm 0,008…0,012 trên mọi bản đã đo (vft4v ×3 seed, m01 ×2 seed).
- Trên chính nhóm bị gắn cờ, 7a vi lên tới 0,77–0,85, cao hơn hẳn trung bình. Điều này khớp với việc mô hình đã quen giọng.
- Số dev của **mọi lane** dùng natvi đều lạc quan theo cùng cơ chế. Mức lệch ở lane khác chưa đo.
- Không ảnh hưởng điểm chính thức trên tập khoá. Nhưng cần kiểm thêm tập khoá có trùng người với natvi / YODAS không (mục 3.3).

## 3. Đề nghị
1. **Nghe kiểm** 6 cặp trên (khoảng 15 phút). Cặp nào đúng là cùng người thì đưa vào cơ chế **folds_v2** sẵn có của P0 (`v6/data/groups.py`). Cơ chế này đã gom nhóm bằng union-find qua liên kết donor và đã được thiết kế cho «lần học lại sau».
   - Thêm một loại liên kết «cùng giọng» (bảng alias từ q09) bên cạnh donor.
   - Ghi chú: theo luật hiện tại của `groups.py`, hai nhóm đã ghim ở fold khác nhau thì **không gộp**; dòng nối giữa chúng bị **loại khỏi CV** (`cv_excluded`). Áp đúng luật này thì không ai phải học lại thêm. Muốn gộp thật thì phải `--reset`, khi đó mọi fold đổi.
   - Gộp vào đợt chuyển sang folds_v2 (mọi lane học lại một lượt). Nếu không, riêng P4 phải học lại khoảng 25–35 GPU-giờ.
   - P4 không tự sửa manifest hay `groups.py`, vì sửa riêng thì `ghep_thu` sẽ trộn hai cách chia fold.
   - Khi đổi fold phải dựng lại cùng lúc mọi thứ phụ thuộc fold: ngưỡng theo fold, lencal, âm cứng của P2 theo fold, mọi OOF trong cache. Số cũ (ngansach3, các bảng lane) không còn so trực tiếp được.
2. **Chạy cùng kiểm tra trên naten**: VoxPopuli, EdAcc, AMI. P4 chưa chạy.
3. **Kiểm tập khoá:** chạy `experts/P4/n1111/q09_dulieu_vi/` với embedding tập khoá thay cho `--nat`, để biết người trong tập khoá có trùng natvi hoặc YODAS không. P4 không được đụng bản ghi `meta.lockbox`, nên chỉ P0 làm được.
4. Trong lúc chờ: P4 báo số natvi như hiện nay và ghi chú «7a vi có thể lạc quan ≈ 0,01 do rò người nói».

## 4. Phần P4 tự sửa (không cần P0)
Bộ VLSP / FOSD do P4 tự dựng (`p4_that_ngoai_*`, `p4_hoc_am_ngoai`) bị rò nặng hơn: VLSP 64 %, FOSD 15 % tệp chấm trùng giọng với tệp học, trong khi đối chứng CV chỉ 1 %. P4 đang dựng lại bộ chấm sạch `p4_that_ngoai_{vlsp2,fosd2}` và chấm lại vu oan ngoài. Các chỉ tiêu 7a / 7b / Req 10 / 11 không đổi, vì chúng tính trên natvi / naten.
