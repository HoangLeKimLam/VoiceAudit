# Hướng dẫn sửa tay ghi âm (cho người ngoài nhóm) — bộ `p4_suatay`

Cảm ơn bạn giúp. Bạn sẽ **sửa lời** trong vài đoạn ghi âm ngắn bằng Audacity (miễn phí) như cách một người bình thường muốn đổi nội dung một bản ghi. Mất khoảng 3–5 phút mỗi tệp. Không cần sửa khéo — sửa sao cho **bạn thấy nghe được** là đủ.

## 1. Bạn nhận được
- Thư mục `goc/` — các tệp wav gốc (16 kHz). **Không sửa tệp trong `goc/`**; luôn «Save As» ra tệp mới.
- Thư mục `nguon/` — vài tệp khác của **cùng người nói** để lấy lời chèn / thay (ghép khác bản ghi). Tệp nào đi với tệp gốc nào: cột `nguon` của `phan_cong.csv`.

## 2. Ba kiểu sửa (mỗi tệp chỉ một kiểu, ghi trong `phan_cong.csv`)

| Kiểu | Làm gì | Độ dài |
|---|---|---|
| **xoa** | cắt bỏ một tiếng / từ / cụm / câu rồi nối hai phần còn lại (Edit → Delete) | phần xoá ≥ 1 tiếng, ≤ 1 câu |
| **thay** | xoá một từ / cụm rồi dán vào đó một từ / cụm **khác** lấy từ chính tệp đó hoặc từ `nguon/` | đoạn dán 0,1–5 s |
| **chen** | dán thêm một từ / cụm (từ chính tệp hoặc `nguon/`) vào giữa câu | đoạn dán 0,1–5 s |

Sau khi sửa câu vẫn phải **nghe có nghĩa, đúng ngữ pháp**. Cắt ở **ranh giới từ**. Được làm mượt (fade, chỉnh âm lượng) nếu bạn muốn — ghi lại có làm hay không. **Không** thêm nhạc, không thêm tiếng ồn che, không nén đi nén lại nhiều lần.

## 3. Ghi mốc — quan trọng nhất
Ngay sau khi sửa, trên tệp **đã sửa**, đặt nhãn Audacity (Ctrl+B) đúng chỗ sửa rồi `File → Export → Export Labels…` ra `<ten_tep>.txt` cạnh tệp wav:
- **xoa:** một nhãn **điểm** tại chỗ nối, chữ nhãn = `xoa|<lời đã xoá>` (ví dụ `xoa|ngày mai`).
- **thay / chen:** một nhãn **vùng** phủ đúng đoạn đã dán, chữ nhãn = `thay|<lời cũ>|<lời mới>|<tên tệp nguồn>` hoặc `chen|<lời mới>|<tên tệp nguồn>` (nguồn = `cung_tep` nếu lấy từ chính tệp).

## 4. Xuất tệp
`File → Export → Export as WAV`, **16 bit, 16 000 Hz, mono**, tên `<ten_tep_goc>_<ma_ban>_<kieu>.wav` (ví dụ `goc0123_n07_xoa.wav`) vào thư mục `da_sua/`. Kèm `.txt` nhãn cùng tên.

## 5. Gửi lại
Nén `da_sua/` gửi người phụ trách. Ghi vào `phan_cong.csv` cột `lam_muot` (co / khong) và `ghi_chu` nếu có.

---
*Cho nhóm (P4):* chuyển kết quả sang manifest bằng `python -m experts.P4.sua_tay <thu_muc_da_sua> --goc-manifest data_labels/v6/natvi/manifest.json --nguoi n07 --cong-cu Audacity` → `data_labels/v6/p4_suatay/manifest.json`, rồi `python -m v6.data.kiem_bo data_labels/v6/p4_suatay/manifest.json --moi` và `python -m v6.data.lockbox check …`. **Tập sửa tay chỉ để chấm, không học** (P4/CLAUDE §6). Chọn tệp gốc: tệp thật đã có trong natvi / naten (`nguyen_ban`), đủ cả vi / en, nhiều người nói; mỗi người sửa ≤ 20 tệp; cần ≥ 150 ca (≥ 50 mỗi kiểu).
