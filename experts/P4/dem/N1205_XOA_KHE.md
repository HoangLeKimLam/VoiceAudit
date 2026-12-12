# N1205 — Xoá tiếng Việt: đặc trưng học sâu hai bên khoảng giữa từ + bộ phân biệt nhỏ (thư P0 05/12 §4)

**Đặt trước lúc 05/12 16:50, trước khi chạy bất kỳ số nào.** Mã: `experts/P4/n1205/xoa_khe/xk.py`. Job: `96_xk_*`.

## 1. Thiết kế

**Ứng viên.**
- Mỗi ứng viên là một khoảng giữa hai từ, lấy từ căn chỉnh CTC (`n1204/khe_asr/khe.py khe`, k ≥ 2 khung 20 ms). Đây là cách P0 gợi ý trong thư 04/12.
- Trên natvi vi, các khoảng này phủ 96,6 % mối xoá (nới ±100 ms), mật độ 3,47 khoảng mỗi giây lời trên tệp thật (`DINH_GIA_KHE.md`).
- Nhãn:
  - **dương**: có mối xoá thật trong [đầu − 0,1 s, cuối + 0,1 s] của khoảng;
  - **mép ghép**: có mối ghép thật trong cùng khoảng nới đó; vẫn tính là âm nhưng đếm riêng, vì 82–87 % dòng xoá sai nằm ở mép đoạn ghép;
  - **âm**: mọi khoảng còn lại, trên cả tệp thật lẫn tệp sửa.

**Đặc trưng.**
- Chỉ dùng thứ sản phẩm đã tính, nên RTF thêm gần như bằng 0. `score.py dau_khung` của sản phẩm tính h12 (đầu ra 12 tầng XLS-R int8, 1 024 chiều) và z = PCA 64 của h12 cho mọi khung.
- Bước 0 dùng **z** (đã có sẵn trong `xlsr_frames`).
- Bước 1 dùng **h12** đầy đủ 1 024 chiều, chiếu PCA 128. PCA học không nhãn trên các khung natvi. Cos và chuẩn của hiệu vẫn tính trên đủ 1 024 chiều.
- Kiểm thử trên 1 tệp: z tính lại theo công thức sản phẩm, tức (h12 fp32 GPU − trung vị) @ `pca64`, khớp `xlsr_frames` với corr 1,0000, trung vị |Δ| 0,002. Job trích sẽ kiểm lại trên 40 tệp.
- Mỗi khoảng [a, b] được mô tả bằng các trung bình sau:
  - L = 0,5 s trước a; R = 0,5 s sau b; G = chính khoảng đó;
  - EL / ER = 3 khung sát hai mép.
- Cùng các đại lượng so sánh: |L − R|, |EL − ER|, cos(L, R), cos(EL, ER), cos ở cửa sổ 1 s, độ dài khoảng.

**Cột hiện có** (chỉ dùng trong bản xếp chồng):
- max cột xoá ứng viên `h6w6b2m3` trong ±0,25 s và ±0,5 s, cùng giá trị tại tâm;
- max cột ghép `fbgme3` cột 0 trong ±0,25 s, để nhận ra mép ghép.

**Bộ phân biệt.**
- MLP nhỏ: chuẩn hoá theo tập học (NaN → 0), 1 lớp ẩn 64 (GELU, dropout 0,1), BCE trọng số dương 10, Adam 1e-3, weight decay 1e-4, 15 vòng, lô 512, seed 0.
- Âm thường rút 25 % (trọng số ×4 để giữ tỉ lệ); giữ mọi dương và mọi mép ghép.
- Học theo 5 fold người nói (`items[i]["fold"]` = person_fold). Điểm OOF lấy trên fold để riêng.
- Tập học: natvi vi tệp gốc, không VSS. Không học trên tập chỉ để chấm hay tập sửa tay.
- **Sửa 17:25, trước khi có bất kỳ số thật nào:**
  - Bản đặt lúc 16:50 dùng HistGradientBoosting 300 vòng. Máy 156 đang tải nặng (load 62 / 40 nhân), nên HGB tốn 30–70 s mỗi lần học dù chỉ trên 1–10 k hàng; vì vậy đổi sang MLP.
  - Chiều PCA của h12 ở bước 1 hạ từ 256 xuống 128.
  - Các cổng giữ nguyên.
- Lần chạy thử mã (`--lim`, 1 vòng học, 25 mối) chỉ để kiểm đường chạy. Số của nó không dùng cho quyết định nào; báo cáo lần thử để ngoài kho.

Bốn nhánh được so trên cùng tập ứng viên:

| nhánh | đầu vào |
|---|---|
| COL | max cột xoá ±0,25 s, không học |
| COLH | MLP chỉ trên các cột hiện có. Đây là đối chứng: lãi nhờ hiệu chuẩn lại cột, không nhờ đặc trưng sâu |
| SAU | MLP chỉ trên đặc trưng sâu |
| CHONG | MLP trên đặc trưng sâu cộng các cột hiện có |

**Ghép vào cột xoá (bước 2, chỉ chạy nếu cổng trung gian đạt).**
- Tại tâm mỗi khoảng: logit(cột xoá) += λ · max(0, logit(p_CHONG) − logit(ngưỡng p0)). Chỉ dùng OOF.
- λ và p0 chọn bằng cách đặt ngưỡng theo fold khác, như `cuc_bo.py`. Không quét λ trên chính thước cuối.
- Sau đó chấm bằng thước cuối, giải mã A2X + A1R, nền ứng viên.

**RTF thêm** gồm hai phần:
1. Phần gộp đặc trưng và MLP, đo trực tiếp trong bước 0 (giây xử lý / giây âm thanh).
2. Phần căn chỉnh CTC (wav2vec2-base-vietnamese), đo trên CPU 4 luồng với tệp 300 s, cả fp32 lẫn int8 động. Nếu hệ thống của P0 đã có ASR cho từ thì phần này dùng chung được.

## 2. Mục tiêu trung gian (cổng I)

Đo OOF trên natvi vi (tệp gốc, không VSS), một nền vft4v, với cột `h6w6b2m3_vft4v`.

**Thước «ngân sách tệp».**
- Ngưỡng của fold k = phân vị *higher* 1 − 0,005 của điểm max mỗi tệp thật vi thuộc các fold khác. Tức chỉ 0,5 % tệp thật có khoảng vượt ngưỡng, giống ngân sách mỗi kênh của thước cuối.
- Một mối xoá được tính là «bắt» nếu một trong các khoảng của nó vượt ngưỡng fold của tệp đó.

| cổng | điều kiện | ý nghĩa |
|---|---|---|
| I1 (có tín hiệu) | AUC OOF của **SAU**: mối xoá vs âm ≥ 0,80 **và** mối «không ứng viên» (cột xoá ±0,5 s < 0,02) vs âm ≥ 0,75 | Hướng «hai bên mối» bằng đặc trưng thô chỉ được 0,42–0,52 |
| I2 (có ích) | Ở ngân sách tệp 0,5 %, **CHONG** bắt nhiều hơn **COLH** ≥ 40 mối xoá vi | Phần lãi phải đến từ đặc trưng sâu, không từ học lại cột |
| I3 (bộ xác nhận mới) | AUC của **SAU** (học trên natvi, mô hình fold 0–4 lấy trung bình) trên bộ mới ≥ 0,75 và không thấp hơn AUC OOF natvi quá 0,05 | Kiểm tính tổng quát sang người nói / nguồn mới |

- Kiểm tỉ lệ: COL ở ngân sách 0,5 % phải bắt khoảng 30–38 % mối. Thước cuối cho 10x vi nền 0,347; lệch xa hơn mức này thì thước proxy hỏng.
- I1 trượt ⇒ đóng hướng, không làm bước 2.
- I1 đạt mà I2 trượt ⇒ dừng, ghi «có tín hiệu nhưng trùng với cột». Theo bài học hoà vốn F1 (KC 24/11) thì bộ lọc / cộng điểm có AUC < 0,95 trên đỉnh không đủ lãi.
- I3 chỉ được tính khi I1 đạt. Job `b1` vẫn in số S3 trong mọi trường hợp, nhưng khi I1 trượt thì số đó chỉ để tham khảo.

**Bộ xác nhận mới: `data_labels/v6/p4_xacnhan_ngoai` (S3).**
- Dựng ngày 26/11 với nhãn «CHỈ CHẤM, CẤM HỌC»: 1 669 tệp sửa từ tệp thật của người nói ngoài natvi / naten / mọi bộ chấm.
- Phần vi gồm 382 tệp xoá (công cụ `s3_tay` 192 / `s3_khop` 190), nguồn vlsp / fosd / cvvi.
- Chưa từng được chấm cho quyết định nào: CONTEXT #431 «BỎ S3»; job duy nhất đã chạy là chấm dày cột ghép bg `9k7_20`, không dẫn tới quyết định.
- Bước này chỉ cần z / h12 + CTC trên S3, tức là không dùng chuỗi sản phẩm có kiểm sha1 của P0. Vì vậy không phải tắt kiểm sha1.
- Âm trên S3 = các khoảng giữa từ trong chính các tệp S3 vi mà không nằm gần mối sửa nào.
- Lưu ý: tệp gốc của S3 (`p4_hoc_am_ngoai`) từng là âm học của B4V. B4V đã đóng, không nằm trong ứng viên, và không dùng ở đây.

## 3. Cổng nhận cuối (chỉ khi I1 + I2 đạt), thước cuối, A2X + A1R, vi (b) không VSS

- 7b vi tăng và 10x vi tăng (cả hai, trung bình nền).
- Tệp thật (b) bị báo không tăng.
- 7a vi tụt ≤ 0,005; 10g vi tụt ≤ 0,005.
- Bộ thực tế mục 5–7 BAO_DAY_TB, như DM3L, không đổi gì.
- RTF thêm được báo kèm.

## 4. Job và kết quả

Bốn job đã xếp lúc 17:30 vào `experts/P4/dem/hang/cho/`. Chưa có số thật.

| job | loại | ETA (phút) | ra |
|---|---|---|---|
| `96_xk_00_b0` | CPU | 15 | `dem/N1205_XOA_KHE_B0.md`, `cache/n1205_xoa_khe/b0.pkl` (I1 / I2 trên z) |
| `96_xk_05_rtf` | CPU 4 luồng | 10 | `dem/N1205_XOA_KHE_RTF.md` (RTF CTC trên 300 s; đo lúc máy tải nặng nên số bi quan) |
| `96_xk_10_trich` | GPU, khai 2 600 MiB, chiếm ~1 GB ngay khi nạp | 25 | `cache/n1205_xoa_khe/h12.pkl` (~1,6 GB: h12 gộp tại khoảng natvi + S3, CTC / z S3, kiểm z 40 tệp) |
| `96_xk_20_b1` | CPU; chờ `00` + `10` | 20 | `dem/N1205_XOA_KHE_B1.md` (I1 / I2 trên h12, I3 trên S3) |

Số từ các lần chạy thử, chỉ dùng để kiểm đường chạy:
- RTF gộp đặc trưng z: 0,0007–0,0011 (numpy một luồng, máy đang tải nặng).
- MLP dự đoán: 1,4 µs mỗi khoảng × 3,4 khoảng/s ≈ 5e-6.
- Như vậy phần thêm ngoài CTC là < 0,002.
- z tính theo công thức sản phẩm khớp `xlsr_frames` (corr 1,0000).
