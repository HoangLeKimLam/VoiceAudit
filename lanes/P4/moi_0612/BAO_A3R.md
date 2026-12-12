# BAO A3R — vết lưới codec nguồn còn lại sau khi mã hoá lại (mối xoá «kỹ»)

Ghi 06/12 20:15, TRƯỚC khi chạy bất kỳ phép đo nào. Mã: `experts/P4/n1206/a3r/a3r.py`.

## 0. Bậc «kỹ» làm gì (đọc `meta.thu_thuat` của 200 / 200 `xoa_loi_ky` natvi `goc`, manifest `data_labels/v6/natvi/manifest.json`)

- Mọi tệp: `cat_o_khoang_lang_dai` + `diem_qua_0` + `lam_muot_{20,30,50}ms` (83 / 72 / 45) + `room_tone_ca_tep`, rồi đúng MỘT bước «tẩy»:
  `tay_chuan_hoa` 53, `tay_aac_64` 53, `tay_aac_128` 48, `tay_mp3_96` 46. Mỗi tệp 1 mối.
- Vậy chỉ ~3/4 tệp kỹ bị mã hoá lại; 1/4 chỉ chuẩn hoá. Cái chắc chắn xoá các hệ số 0 (thống kê |X| < 1e-4) là **room tone cả tệp** (có ở 100 % tệp kỹ), khớp `nghien_cuu_0711/h05_luoi_nen.md` §52.
- Đo trên tín hiệu tệp (không nhìn mối; 12 tệp / ô): sàn 0,3–1 kHz của tệp kỹ −66,5…−74,7 dB (welch), tệp thật celeb −80,9, vox −69,7; đỉnh tệp `tay_chuan_hoa` 0,70–0,72 (≈ −3 dBFS).
- Không có mã bộ sinh (P0). Thứ tự lấy theo thứ tự trong `thu_thuat`: cắt → room tone → tẩy.

## 1. Mô phỏng (chỉ tệp thật natvi gốc không VSS, 521 tệp = `luoi_moi.ds()` real)

Mỗi tệp thật: bản sạch (để đặt ngưỡng) + 2 kiểu tẩy ngẫu nhiên khác nhau, mỗi kiểu một cặp:
- «cat»: xoá từ một chỗ lặng (khung 20 ms ≤ p25 RMS, gần vị trí ngẫu nhiên 15–60 % độ dài) tới chỗ lặng khác cách 0,24–1,5 s, cắt ở điểm qua 0, crossfade tuyến tính 20 / 30 / 50 ms; cộng room tone cả tệp (nhiễu màu −5 dB/oct, PSD 0,3–1 kHz ~ U(−74, −67) dB); tẩy.
- «doi» (đối chứng): cùng tệp, KHÔNG cắt, cùng room tone, cùng kiểu tẩy.
- Tẩy: `chuan_hoa` = đưa đỉnh về −3 dBFS; `aac_128` / `aac_64` = ffmpeg aac 16 kHz; `mp3_96` = libmp3lame 16 kHz; cuối cùng lượng tử int16.
- Giả thuyết codec theo nguồn như `DINH_GIA_LUOI.md` (celeb / vsasv MP3 48k/576, vox AAC 44,1k/1024, cửa sổ sin, dải 3–7,5 kHz), phép thử pha `luoi.z_cat` (m 25, cạnh 2) giữ nguyên.

## 2. Bốn thống kê ứng viên (đặt trước), cùng đi qua `z_cat`

Với X = MDCT ở mọi độ lệch o, khung t, bin k (dải 3–7,5 kHz):
- `q0`: tỉ lệ |X| < 1e-4 (bộ dò hiện tại, đối chứng);
- `r10` / `r30`: tỉ lệ |X[o,t,k]| < 0,1 / 0,3 × trung vị theo o của |X[·,t,k]| (ngưỡng TƯƠNG ĐỐI theo khung và bin);
- `lg`: −trung bình_k log10(|X| + 1e-9).

## 3. Luật chọn (đặt trước)

- Fold người nói: **fold kiểm = 0**; chọn trên fold 1–4.
- Trên fold 1–4: ngưỡng = phân vị 0,5 % «higher» của z max bản sạch; điểm chọn = (tỉ lệ «cat» có z ≥ ngưỡng trong ±0,5 s quanh mốc) − (tỉ lệ «doi» có z max cả tệp ≥ ngưỡng). Lấy thống kê có điểm cao nhất. Hoà thì lấy cái đứng trước trong danh sách.
- Thống kê đã chọn được ghi vào mục 4 TRƯỚC khi mở `ky_s*.pkl` (z của tệp kỹ thật được trích cùng job cho đỡ một vòng, nằm ở tệp pickle riêng, không mở trước khi chốt).

## 4. Cổng (giao việc, không đổi)

- **R1** (fold 0, dữ liệu tự tạo): AUC «cat» so với «doi» ở mức tệp (z max cả tệp) ≥ 0,80. Trượt ⇒ dừng, không nhìn mối thật.
- **R2** (natvi thật): ngưỡng 0,5 % «higher» trên z max của 521 tệp thật (gộp fold, như `DINH_GIA_LUOI.md`), bắt ≥ 15 / 97 mối `xoa_loi_ky` vi đang sót (±0,5 s; bound `gt_p4_ghep_xoa_v1_0412nm`). Báo theo nguồn và theo kiểu tẩy. Trượt ⇒ đóng.
- Bước 4 (chỉ khi qua cả hai): như giao việc (G1–G3).

Số đã thấy trước khi đặt cổng: chỉ smoke 1 tệp (q0 GPU khớp CPU, sai lệch 0,009); không có số z nào.

## 5. Thống kê chốt và R1 (06/12 20:47, `a3r.py chon`, `cache/n1206_a3r/chon.log`; 2 605 bản: 521 sạch + 1 042 cặp cat / doi)

| tk | phần | ngưỡng 0,5 % (bản sạch) | bắt mốc ±0,5 s | doi bị báo (cả tệp) | AUC cat / doi cả tệp | AUC theo tẩy (chuan_hoa / aac_128 / aac_64 / mp3_96) |
|---|---|---|---|---|---|---|
| q0 | học 1–4 | 7,14 | 0,000 | 0,000 | 0,496 | 0,491 / 0,495 / 0,484 / 0,508 |
| r10 | học 1–4 | 6,17 | 0,000 | 0,001 | 0,489 | 0,475 / 0,491 / 0,499 / 0,494 |
| r30 | học 1–4 | 6,30 | 0,000 | 0,000 | 0,485 | 0,481 / 0,448 / 0,491 / 0,519 |
| lg | học 1–4 | 5,56 | 0,000 | 0,000 | 0,477 | 0,438 / 0,491 / 0,498 / 0,482 |
| q0 | **kiểm 0** | 8,12 | 0,000 | 0,000 | **0,495** | 0,500 / 0,492 / 0,472 / 0,480 |
| r10 | kiểm 0 | 4,85 | 0,000 | 0,026 | 0,501 | 0,493 / 0,423 / 0,565 / 0,501 |
| r30 | kiểm 0 | 5,65 | 0,000 | 0,000 | 0,497 | 0,444 / 0,517 / 0,514 / 0,504 |
| lg | kiểm 0 | 4,35 | 0,000 | 0,000 | 0,491 | 0,502 / 0,484 / 0,502 / 0,465 |

- Điểm chọn (bắt − doi bị báo, fold 1–4): q0 0, r10 −0,001, r30 0, lg 0 ⇒ hoà, theo luật lấy cái đứng trước: **q0**.
- **R1: AUC fold 0 = 0,495 < 0,80 ⇒ TRƯỢT.** Mọi thống kê ứng viên trên fold 0 nằm trong 0,491–0,501 (ngẫu nhiên), nên chọn cái nào cũng trượt.
- Theo luật: DỪNG, không mở `ky_s*.pkl`, không chạy R2, không chạy bước 4.
- Sau khi trượt mới xếp một phép đo độ nhạy (KHÔNG đặt trước, KHÔNG được chọn), job `9f_a3r_02_diag`: bước nào của chuỗi kỹ xoá lưới.

## 6. Độ nhạy sau khi trượt (KHÔNG đặt trước, KHÔNG được chọn) — `9f_a3r_02_diag`, `cache/n1206_a3r/diag.log`

45 tệp thật (30 celeb, 15 vox), mỗi tệp 1 vết cắt tự tạo, 10 điều kiện. Số: tỉ lệ vết cắt có z cục bộ ±0,5 s ≥ 5 (q0 / lg).

| điều kiện | celeb q0 | celeb lg | vox q0 | vox lg |
|---|---|---|---|---|
| chỉ cắt | 0,67 | 0,67 | 0,13 | 0,20 |
| cắt + chuẩn hoá (không room tone) | 0,67 | 0,67 | 0,13 | 0,20 |
| cắt + aac_128 (không room tone) | 0,57 | 0,43 | 0,00 | 0,00 |
| cắt + aac_64 (không room tone) | 0,47 | 0,30 | 0,07 | 0,07 |
| cắt + mp3_96 (không room tone) | 0,47 | 0,47 | 0,07 | 0,07 |
| cắt + room tone thấp hơn mức kỹ 20 dB | 0,00 | 0,13 | 0,00 | 0,07 |
| cắt + room tone thấp hơn 10 dB | 0,00 | 0,00 | 0,00 | 0,00 |
| cắt + room tone mức kỹ | 0,00 | 0,00 | 0,00 | 0,00 |
| cắt + room tone + aac_128 / + chuẩn hoá | 0,00 | 0,00 | 0,00 | 0,00 |

- Nén lại một lần (aac 64 / 128, mp3 96 ở 16 kHz) KHÔNG xoá lưới nguồn: celeb vẫn bắt 0,47–0,57 so với 0,67 khi chỉ cắt.
- Thứ xoá lưới là **room tone cả tệp**: ở mức kỹ, và cả khi yếu hơn 20 dB, vết cắt không còn thấy. r10 / r30 / lg cũng không cứu được.
