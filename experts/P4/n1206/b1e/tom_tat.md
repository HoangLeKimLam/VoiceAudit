## 0. Tóm tắt (viết tay, 06/12 ~21:15; bảng bên dưới tự sinh)

**Câu hỏi:** các tệp THẬT đang đặt ngưỡng 0,5 % (tệp hạng 3) có mang vết cắt vật lý có sẵn từ nguồn không — đo bằng tiêu chí khách quan đặt trước (`lanes/P4/moi_0612/BAO_B1E.md`), không dùng điểm mô hình để chọn tệp.

**Trả lời ngắn:**
- **en — CÓ, 2 tệp, bằng chứng mạnh.** `v6naten_nguyen_ban_0268` (voxp, fold 2) và `v6naten_nguyen_ban_0056` (voxp, fold 4): bước nhảy pha lưới codec z 65,8 @ 1,02 s và 79,2 @ 2,75 s, trong khi p99 của 392 tệp thật voxp là 1,02 (tệp kế tiếp ≤ 4,1). Đây là dấu hiệu kinh điển của cắt SAU giải mã. Vị trí: 0268 trong lặng, 0056 ở mép lời. Hai tệp này có trong nhóm đặt ngưỡng en: kênh xoá (0268 hạng ≤ 3 ở 6 / 15 ô của nền DU; ở A3K en cả hai ở hạng ≤ 3, 12 + 8 ô) và kênh ghép.
- **vi — KHÔNG có bằng chứng khách quan nào trong nhóm đặt ngưỡng.** 25 tệp vi trong nhóm (ghép 13, xoá 12; nền DU và MULCQG_DU giống nhau) không tệp nào thoả K1 hay K2. Không tệp vi nào thoả K1: z lưới max của mọi tệp vi đều ≤ 10,05, và cặp (nguồn, giả thuyết) duy nhất có tệp vượt 10 (vsasv, MP3 48k/576) có p99 6,01 ≥ 5 nên không đủ chắc. Ba tệp đặt ngưỡng xoá vi (0126, vsasv_0045, 0412; hạng ≤ 3 ở 12 / 15 ô) không có nhảy lưới (z ≤ 4,4) và không có gián đoạn dạng sóng đạt K2; riêng 0126 có một cú «nhảy mẫu» rất mạnh (r 73,8 @ 6,055 s) nhưng tiêu chí K2c bị cổng đặc hiệu gạt ở nguồn vox (bắn 6 / 76 = 7,9 % > 5 %).
- Các tệp phổ «thấy rõ vết» ngày 24/11 (0412, 0064, 0247) không đạt ngưỡng dạng sóng: rơi lớn nhất trong 2 ms là 22 / 15 / 13 dB (cần ≥ 25), và mức sau chỗ rơi vẫn cao hơn sàn nhiễu của tệp +12 / −6 / +15 dB (bảng chẩn đoán cuối tệp; KHÔNG đặt trước, không dùng để chọn).
- **K2 kém nhạy — vắng K2 không chứng minh là không có vết cắt.** Trên vết cắt tự tạo nối thẳng, K2 (còn hiệu lực) chỉ bắt vi 4 % (trong lời 2 %), en 10 %; trên mối xoá thật của P0: vi 0 %, en 5 %. Sự kiện K2 trên tệp thật chủ yếu là «bật tức thời ở mép lời» — có thể là âm bật tự nhiên. ⇒ K2 là bằng chứng YẾU; chỉ K1 là bằng chứng mạnh.
- Tỉ lệ tệp thật có bằng chứng (K1 ∪ K2): vi 20 / 521 = 3,8 %, en 19 / 639 = 3,0 % (ngân sách 0,5 %). Bằng chứng mạnh (K1): vi 0 %, en 2 / 639 = 0,31 % (voxp 2 / 392 = 0,51 %).

**Định giá GIẢ ĐỊNH (không phải kết quả, chờ P0 phán), thước cuối A2X + A1R, TB 3 nền.** Kiểm mã: kịch bản «gốc» khớp `cuoi_A1R_<s>.json` có sẵn, lệch 0,0 ở cả 4 bound × 3 nền.

| bản | kịch bản | 7b vi | 7b en | 10x en | 7a en | Req 10 phần P4 en | vu oan en vg / v03 (3 nền) |
|---|---|---|---|---|---|---|---|
| W6B2M3_DU | gốc | 0,4739 | 0,6773 | 0,6124 | 0,8714 | 0,7559 | 15 / 27 |
| W6B2M3_DU | loại K1 (2 tệp en) | 0,4739 | **0,6889** | **0,6433** | 0,8679 | **0,7652** | 18 / 28 |
| W6B2M3_DU | loại K1 ∪ K2 (39 tệp) | 0,4742 | 0,6902 | 0,6451 | 0,8691 | 0,7648 | 16 / 26 |
| MULCQG_DU | gốc → loại K1 ∪ K2 | 0,5340 → 0,5342 | 0,6773 → 0,6902 | 0,6124 → 0,6451 | 0,8715 → 0,8692 | 0,7572 → 0,7654 | 15 / 27 → 16 / 26 |
| A3K vi (mulcqk) | gốc → loại K1 ∪ K2 | 0,5384 → 0,5386 | 0,6773 → 0,6902 | 0,6124 → 0,6451 | 0,8712 → 0,8689 | 0,7568 → 0,7652 | 15 / 27 → 16 / 26 |
| A3K en (mulcqke) | gốc → loại K1 | (= DU) | 0,6389 → 0,6916 | 0,5551 → 0,6691 | 0,8699 → 0,8669 | 0,7357 → **0,7736** | 15 / 26 → 18 / 28 |

- vi: loại tệp theo tiêu chí khách quan gần như không đổi gì (7b vi +0,0003), vì không tệp nào trong nhóm đặt ngưỡng vi bị loại. **Nhánh B (P0 soát) không phải đòn bẩy đo được cho 7b vi** theo bằng chứng hiện có.
- en: nếu P0 xác nhận 2 tệp voxp, Req 10 phần P4 en lên 0,765 (DU) — vẫn thiếu 0,015 so 0,78. Với A3K en, 0,774 nhưng số này LẠC QUAN: K1 dùng chính tín hiệu lưới mà A3K cộng vào cột xoá (tệp bị loại là đúng những tệp lưới đẩy điểm lên). Giá phải trả: 7a en −0,003, vu oan vg en +3 (tổng 3 nền) vì ngưỡng kênh ghép cũng hạ.
- **Độ nhạy K12X (KHÔNG đặt trước, KHÔNG được chọn; bỏ cổng đặc hiệu K2 ⇒ loại 78 tệp, trong đó có `0126`):** DU 7b vi 0,4739 → 0,4884 (theo nền +0,017 / +0,018 / +0,009), 10x vi 0,3453 → 0,3699, Req 10 phần P4 vi 0,5914 → 0,5999, 7a vi −0,0007, v03 vi 19 → 22; MULCQG_DU 7b vi 0,5340 → 0,5452. en ≈ K1 (7b en 0,6899). **Độ nhạy X0126 (chỉ loại `0126`, tệp chọn theo hạng mô hình ⇒ KHÔNG phải tiêu chí):** DU 7b vi 0,4882, 10x vi 0,3699, Req 10 phần P4 vi 0,5999, Req 4 vi 2,42 % → 2,62 %, v03 vi 19 → 22; MULCQG_DU 7b vi 0,5450 ⇒ **toàn bộ phần lãi vi của K12X là do một tệp `0126`** (vox, fold 0, cú nhảy mẫu r 73,8 @ 6,055 s, hạng ≤ 3 kênh xoá vi ở 12 / 15 ô). Đây là tệp đáng đưa P0 nghe nhất ở phía vi; một mình nó dời 7b vi +0,014 (+0,011 trên MULCQG), còn xa 0,65.
- Trung thực: A1R không học lại sau khi loại tệp; với bản có lưới (MULCQG, A3K) số giả định lạc quan; P0 phải kiểm độc lập (nghe / xem sóng), P4 không tự loại tệp.
