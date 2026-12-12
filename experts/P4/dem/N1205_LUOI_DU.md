# N1205 — Lưới codec cục bộ MULCQG: chẩn đoán catlang_B, dựng lại trên nền DU, RTF, chuẩn bị cổng thực tế (05/12 tối)

Viết cho Long. Mã: `experts/P4/n1205/luoi_codec/` (file mới: `chan_doan_tt.py`, `luoi_du.py`, `luoi_nhanh.py`, `luoi_tt_du.py`, `cong_6b.py`, job `9c_lc_20_tt_du.job`). Job: `experts/P4/dem/hang/*/9c_lc_*`.

## Tóm tắt (05/12 20:20)

| việc | kết quả |
|---|---|
| 1. catlang_B | Cả 18 tệp thật vi của bộ là biến thể **rút lặng** (cắt + nối SAU giải mã). Chỗ nối làm lưới khung MP3 nhảy pha y như một mối xoá thật (z 6,9–31,8, cách `rut_tai` ≤ 0,2 s). Cứ chỗ nào mô hình xoá đã có ứng viên gần đó là bị đẩy thành dòng: 6 / 18 tệp, 3 trong số đó ở fold 1–4. Đây là lỗi cấu trúc, Z0 không chặn được. Không rút luật nào từ tập này. |
| 2. MULCQG trên nền DU, natvi, 3 seed | **Qua cả 3 cổng chất lượng đặt trước.** C1 tệp thật báo 14 / 14 / 17 = nền ✅. C2 mối xoá vi +54 / +58 / +63 ✅. C3 A2X + A1R: 7a vi −0,0009, 10g vi −0,0019 ✅. 7b vi +0,060, 10x vi +0,109. 7a vi mọi seed ≥ 0,80. Ghi chú: thước cuối thấy +1 tệp thật ở 1 seed (v03 vi 19 → 20). |
| 3. RTF CPU 1 luồng | **Không đạt, và không thể đạt với thống kê này.** Bản nhanh khớp quyết định 79 / 79 ứng viên trên 50 tệp (0 lật). Nó nhanh hơn mã cũ ×2,05 (fp64) / ×1,56 (mã GPU chạy CPU), nhưng RTF vẫn 2,5 (tệp ngắn) – 6,4 (tệp 302 s) khi máy tải 85. ma_tran (MDCT ở mọi độ lệch mẫu) chiếm 96–99 %. Sàn tính chính xác (28,8 triệu hệ số / giây âm) đã ≥ 0,01. |
| 4. Cổng bộ thực tế DU | Đã xếp `9c_lc_20_tt_du` (nền `w6b2m3du`, ghép `h`). Driver kiểm trên CU khớp 24 / 24 ô với lần MULCQG CU. Job chờ hàng nền DU của agent bộ thực tế (còn ~33 job 9b_tt, ETA 75 phút / job). Dự báo: lại trượt 6b(ii) ở catlang_B. Cảnh báo: `9b_tt_90_bao` sẽ chết ở bước `dm_tt.py cong --nen` (bản trong cây không có `--nen`). |

## 1. Vì sao lưới bắn trên tệp thật catlang_B (chỉ đọc, KHÔNG rút luật từ đây)

Mã: `luoi_codec/chan_doan_tt.py --bo p4_catlang_B` (cùng harness với `luoi_tt.chay`, nền CU, so `w6b2m3lt0` vs `mulcqg`).

**Tệp thật vi của catlang_B không phải bản ghi nguyên vẹn.** Cả 18 tệp đều là biến thể `rut_lang` (meta `bien_the`): lấy một tệp thật natvi, rút ngắn một khoảng lặng tại `rut_tai` giây, rồi nối lại. Theo luật nhãn, rút lặng không đổi nội dung nên tệp vẫn là `01_nguyen_ban`.

Nhưng về vật lý, rút lặng là một lần CẮT rồi NỐI sau khi đã giải mã. Lưới khung MP3 bị nhảy pha đúng ở chỗ nối, giống hệt một mối xoá thật.

MULCQG làm 6 / 18 tệp bị báo thêm (nền: 0 / 18). Có 3 tệp fold 0 và 3 tệp fold 3. Cổng thực tế chỉ đếm dòng fold 1–4, nên mới thấy 0 / 13 → 3 / 13; thật ra là 0 / 18 → 6 / 18.

| tệp (p4clb_rl_v6nat_nguyen_ban_…) | fold | dài (s) | chỗ rút lặng `rut_tai` (s) | dòng xoá mới (s) | z lưới MP3 48k/576 tại ứng viên (3 giả thuyết khác) | Z0 | cột xoá nền → sau cộng | ngưỡng xoá |
|---|---|---|---|---|---|---|---|---|
| 0031 | 0 | 16,3 | 10,07 | 9,84–10,34 | 31,7 (≤ 2,9) | 4,25 | 0,278 → 1,000 | 0,910 |
| 0321 | 0 | 3,8 | 1,31 | 1,10–1,60 | 6,9 (≤ 3,3) | 4,25 | 0,626 → 0,961 | 0,910 |
| 0374 | 0 | 7,1 | 6,23 | 5,94–6,44 | 11,2 (≤ 3,3) | 4,25 | 0,419 → 0,999 | 0,910 |
| 0324 | 3 | 7,5 | 4,52 | 4,78–5,28 | 31,8 (≤ 2,9) | 4,25 | 0,522 → 1,000 | 0,975 |
| 0360 | 3 | 13,9 | 5,89 | 3,46–3,96 và 5,68–6,18 | 18,9 tại 3,70 s; 22,2 tại 5,92 s (≤ 2,8) | 4,25 | 0,190 → 1,0; 0,086 → 1,0 | 0,975 |
| 0510 | 3 | 19,5 | 15,43 | 14,42–14,92 và 15,16–15,66 | 19,2; 21,3 (AAC 44,1k/1024: 5,8–6,5) | 4,25 | 0,090 → 1,0; 0,970 → 1,0 | 0,975 |

Không có lần nào bị bỏ vì luật «bỏ ghép»: cột ghép tại các chỗ này đều thấp.

**Cơ chế:**

1. **Nhảy pha có thật, đúng chỗ rút lặng.** Ở 10 / 13 tệp celeb (MP3), z của giả thuyết MP3 48k/576 đạt 6,9–31,8 và đỉnh nằm cách `rut_tai` ≤ 0,2 s. Tệp natvi gốc tương ứng có z max ≤ 5,2, nhiều tệp bằng 0. Vậy bước nhảy là do thao tác rút lặng sinh ra. 5 tệp vox (AAC) không có bước nhảy (z ≤ 3,3). Ba chỗ cắt nằm sát đầu tệp (0,11 / 0,25 / 0,45 s) thì không đo được, vì z_cat cần 25 khung ở mỗi bên.
2. **Chỉ thành dòng khi mô hình xoá đã có ứng viên gần chỗ cắt.** Có 6 tệp mà cột xoá nền có đỉnh ứng viên trong ±0,5 s quanh chỗ cắt. Xác suất nền ở đó là 0,09–0,97, nhưng điểm cộng max(0, z − Z0) lên tới +2,7…+27,5 logit, nên cột bão hoà ≈ 1. Các tệp không thành dòng:
   - 0281, 0553, 0573: không có ứng viên gần chỗ cắt;
   - 0103: nền 0,009, sau cộng 0,947, vẫn dưới ngưỡng 0,975.
3. **z không khu trú.** z_cat là thống kê điểm đổi so toàn bộ khung trái với toàn bộ khung phải. Vì vậy z vẫn 18–29 ở cách chỗ cắt 1–2 s, và một chỗ cắt có thể «thắp» cả ứng viên thứ hai cách 0,8–2,2 s (0360, 0510 mỗi tệp 2 dòng).
4. **Z0 không chặn được, theo cấu tạo.** Z0 hiệu chỉnh trên tệp thật natvi. Các tệp này không có lần cắt nào sau giải mã. Thước chưa bao giờ thấy loại «cắt vô hại».

**Kết luận chẩn đoán:** lưới phát hiện «có một lần cắt sau giải mã». Nó không phân biệt được cắt lời với cắt lặng, vì về vật lý hai việc này là một. Vậy:

- vu oan trên catlang_B là lỗi CẤU TRÚC, không phải nhiễu;
- tệp thật ngoài đời bị rút lặng / cắt khoảng trống sau khi giải mã (app ghi âm, cắt tự động) sẽ bị báo theo cùng cơ chế, nếu mô hình xoá có ứng viên gần đó;
- một phần lãi xoá vi trên catlang_B (6 → 17 / 20) cũng đến từ chính vật lý này.

Không rút luật hay ngưỡng nào từ 18 tệp này (đây là tập định giá).

## 2a. Cổng natvi — ĐẶT TRƯỚC (ghi lúc 05/12 18:42:06 — tệp này tạo trước khi job 9c_lc_10 phát lúc 18:42:30, tức trước khi có bất kỳ số DU nào)

Giữ đúng cổng MULCQG đã qua trên nền CU. Nguyên văn từ CONTEXT:

- #456: «Cổng như §5: Req 4 vi không tăng, ≥ +40 mối, và thêm: 7a vi / 10g vi không tụt quá −0,005.»
- §5 (b) `NGHIEN_CUU_0512.md`: «1. Req 4 vi không tăng (≤ 15/521); 2. bắt thêm ≥ 40 mối vi đang sót; 3. RTF phần thêm ≤ 0,01.»
- #461 (cách áp lần trước): «tệp thật báo 15/13/15 = nền ✅; mối xoá vi +47/+57/+61 (≥ +40) ✅; 7a, 10g tụt ≤ 0,005 ✅».

Áp cho MULCQG DU, so nền W6B2M3_DU (cùng cây VA_i8du, cùng nhãn, cùng mã):

| cổng | đo thế nào | đạt khi |
|---|---|---|
| C1 Req 4 vi | `cuc_bo.dem`: số tệp thật bị báo trên tập định giá lưới (natvi gốc không VSS), từng seed | MULCQG ≤ nền ở cả 3 seed |
| C2 mối xoá vi | `cuc_bo.dem`: số mối xoá vi bắt được, từng seed | MULCQG − nền ≥ +40 ở cả 3 seed |
| C3 7a vi / 10g vi | thước cuối, TB 3 seed; giải mã A2X + A1R (chính, theo thư P0 05/12) VÀ A2X không A1R (như #461) | Δ ≥ −0,005 cho cả 7a vi và 10g vi, ở cả hai cách giải mã |
| (báo, không phải cổng) | 7a vi từng seed so sàn P0 ≥ 0,80; 7b / 10x / 11g / Req 4 vi; en | — |
| C4 RTF | mục 3 | phần thêm ≤ 0,01 |

Luật MULCQG giữ nguyên, không chỉnh: λ 1; Z0 theo fold = phân vị 0,99 z cục bộ tại ứng viên tệp thật fold khác; cửa sổ ±0,5 s; 4 giả thuyết codec đặt trước (MP3 48k / 44,1k bước 576, AAC 44,1k / 48k bước 1024), lấy max; bỏ nếu cột ghép nền ±0,5 s ≥ ngưỡng kênh ghép b0. Chỉ những thứ phụ thuộc nền được tính lại trên DU: bảng ứng viên H6, giá trị Z0 theo fold (cùng luật), ngưỡng b0, cột xoá / ghép nền.

## 2b. Kết quả natvi trên nền DU (job 9c_lc_10 / 11 / 12, bảng tự sinh đủ: `dem/N1205_LUOI_DU_NAT.md`)

**Luật đã chạy đúng như cũ.** Z0 theo fold tính lại trên bảng ứng viên DU ra đúng như CU: 4,25 / 4,25 / 4,29 / 4,25 / 3,94.

| seed | ứng viên | được cộng (DU / CU) | bỏ vì ghép (DU / CU) |
|---|---|---|---|
| vft4v | 2 769 | 460 / 457 | 412 / 391 |
| vft4vs1 | 2 769 | 497 / 500 | 368 / 366 |
| vft4vs2 | 2 769 | 494 / 496 | 378 / 370 |

Số ứng viên CU là 2 775 ở cả 3 seed. A1R được học lại trên bound MULCQG DU, như nền DU đã làm (90_i8_61).

**Đếm trên tập định giá lưới** (natvi gốc không VSS, `cuc_bo.dem`, cùng cách đếm như #461):

| seed | mối xoá vi bắt: nền DU → MULCQG DU | thêm | tệp thật bị báo | tệp thật có dòng xoá |
|---|---|---|---|---|
| vft4v | 160 → 214 / 502 | +54 | 14 → 14 | 3 → 3 |
| vft4vs1 | 165 → 223 / 502 | +58 | 14 → 14 | 4 → 4 |
| vft4vs2 | 159 → 222 / 502 | +63 | 17 → 17 | 5 → 5 |

**Thước cuối, vi (b) không VSS, TB 3 seed:**

| giải mã | chỉ số vi | nền W6B2M3_DU | MULCQG DU | Δ | Δ theo seed |
|---|---|---|---|---|---|
| A2X + A1R | 7a | 0,8238 | 0,8228 | −0,0009 | +0,001 / −0,001 / −0,002 |
| A2X + A1R | 7b | 0,4739 | **0,5340** | **+0,0601** | +0,049 / +0,057 / +0,073 |
| A2X + A1R | 10g | 0,7311 | 0,7292 | −0,0019 | +0,001 / +0,001 / −0,008 |
| A2X + A1R | 10x | 0,3453 | **0,4542** | **+0,1089** | +0,096 / +0,106 / +0,125 |
| A2X + A1R | 11g | 0,8255 | 0,8258 | +0,0002 | |
| A2X + A1R | Req 4 | 0,0242 | 0,0248 | +0,0007 | 0 / 0 / +0,002 |
| A2X (như #461) | 7a | 0,8224 | 0,8212 | −0,0012 | +0,000 / −0,002 / −0,001 |
| A2X (như #461) | 7b | 0,4742 | 0,5342 | +0,0601 | |
| A2X (như #461) | 10g | 0,7299 | 0,7281 | −0,0019 | +0,000 / −0,003 / −0,002 |
| A2X (như #461) | 10x | 0,3453 | 0,4542 | +0,1089 | |

7a vi theo seed, A2X + A1R: nền 0,826 / 0,821 / 0,825 → MULCQG 0,827 / 0,820 / 0,822. Cả 3 seed ≥ 0,80 (sàn P0).

en: lưới không áp cho en. Dưới A2X, en giữ nguyên. Dưới A1R, en nhích +0,0002 (7a) / +0,0020 (10g), vì A1R học chung vi + en trên bound mới.

So với MULCQG trên CU (#461): lãi gần như y hệt.

| | 7b vi | 10x vi | 7a vi | 10g vi | mối xoá thêm |
|---|---|---|---|---|---|
| CU | +0,062 | +0,116 | −0,0018 | −0,0030 | +47 / +57 / +61 |
| DU | +0,060 | +0,109 | −0,0012 | −0,0019 | +54 / +58 / +63 |

**Cổng natvi đặt trước (mục 2a):**

| cổng | kết quả | |
|---|---|---|
| C1 Req 4 vi — tệp thật bị báo không tăng (`dem`), cả 3 seed | 14 / 14 / 17 → 14 / 14 / 17 | ✅ |
| C2 ≥ +40 mối xoá vi, cả 3 seed | +54 / +58 / +63 | ✅ |
| C3 7a vi / 10g vi TB 3 seed Δ ≥ −0,005, A2X + A1R và A2X | A1R: −0,0009 / −0,0019; A2X: −0,0012 / −0,0019 | ✅ |
| C4 RTF ≤ 0,01 | CPU 1 luồng: bản nhanh 2,5–6,4 (mã cũ ×1,6–2,1 chậm hơn); GPU 0,056 (#461); sàn tính chính xác > 0,01 (mục 3) | ❌ |

⇒ **MULCQG DU: QUA cả 3 cổng natvi về chất lượng (C1–C3).**

Một điểm cần nói thẳng: theo thước cuối (`tc.py`), Req 4 vi nhích 0,0242 → 0,0248 và v03 vi 19 → 20 (tổng 3 seed), tức +1 tệp thật ở seed vft4vs2. Cổng C1 đo bằng `cuc_bo.dem` như #461 nên vẫn ĐẠT, nhưng con số này nên được ghi lại.

## 3. RTF lưới trên CPU 1 luồng (job 9c_lc_30 / 31 / 32, mã `luoi_codec/luoi_nhanh.py`)

**Kết luận: không đạt ≤ 0,01, và với thống kê hiện tại thì không thể đạt.** Bản nhanh (cùng định nghĩa q, cùng z_cat) nhanh hơn mã cũ ×1,6–2,1, nhưng vẫn ở RTF ≈ 2,5 khi máy đang tải. Chi phí gần như toàn bộ nằm ở bước dựng ma trận q (MDCT ở MỌI độ lệch mẫu).

Lưu ý đo: mọi số đo lúc gpu156 tải trung bình 53–86 trên 40 nhân (6 job của runner + người khác). Số tuyệt đối vì thế bị thổi lên; tỉ lệ trước / sau đo cùng job, cùng lúc nên so được.

**Bản nhanh làm gì.** Khung MDCT bắt đầu ở độ lệch o, dài 2N, là hai khối N liền nhau. Nên với mỗi o, `x[o : o + N(n+1)].reshape(n+1, N)` cho cả tệp một lần, gập TDAC thẳng trên khối (không chép 2N mẫu cho từng khung), rồi nhân ma trận cos CHỈ ở dải 3–7,5 kHz (float32 BLAS, 1 luồng). Cùng công thức với `luoi_gpu.ma_tran_gpu`, chỉ khác cách xếp phép tính.

**Trước / sau, cùng 30 s đầu tệp vi 302 s, cùng job, RTF từng giả thuyết** (`cache/n1205_luoi_nhanh/truoc_30.md`):

| giả thuyết | `luoi.ma_tran` fp64 (mã định giá gốc) | `luoi_gpu.ma_tran_gpu` chạy CPU (mã sản phẩm hiện tại) | `ma_tran_nhanh` (mới) |
|---|---|---|---|
| MP3 48k / 576 | 1,168 | 0,506 | 0,409 |
| MP3 44,1k / 576 | 0,784 | 0,566 | 0,384 |
| AAC 44,1k / 1024 | 1,528 | 1,437 | 0,841 |
| AAC 48k / 1024 | 1,691 | 1,407 | 0,884 |
| **tổng 4 giả thuyết (chỉ ma_tran)** | **5,17** | **3,92** | **2,52** (×2,05 / ×1,56) |

Hai bước còn lại trên đoạn này: resample `len_tan` ≈ 0,009, `z_cat` ≈ 0,14 (cả 4 giả thuyết).

**RTF cả tệp, bản nhanh, 4 giả thuyết:**

| tập | số tệp, âm | RTF tổng | ma_tran | z_cat | len_tan |
|---|---|---|---|---|---|
| natvi (rải đều 3 nguồn celeb / vox / vsasv) | 45 tệp, 390 s (2,8–20,8 s) | 2,57 | 2,54 | 0,013 | 0,010 |
| 5 tệp vi dài nhất `p4_tepdai_dev_vi` | 5 tệp, 594 s (115–122 s) | 2,70 | 2,60 | 0,092 | 0,010 |
| tệp vi 302 s (`yt_Ndzg_k4nRVQ_l00`, tệp đo RTF 04/12) | 1 tệp, 302 s | **6,41** | 6,31 | 0,089 | 0,011 |

Tệp 302 s chậm hơn 2,5× mỗi giây âm. Hai giả thuyết 48k chậm 3–4× so với tệp ngắn (1,83 và 2,98), còn 44,1k / 576 thì không (0,47). Vì vậy tôi nghĩ phần lớn là tranh chấp tài nguyên lúc đo (tải 85) cộng với mảng lớn không vừa cache. Tôi CHƯA đo lại trên máy rảnh, nên đây là giả thuyết, chưa phải số đo.

Một điểm đáng chú ý: `z_cat` (cũng chạy CPU trong đường GPU hiện tại) tăng từ 0,013 trên tệp ngắn lên 0,09 trên tệp 115–302 s. Chỉ riêng nó đã vượt 0,01 trên tệp dài. Số RTF GPU 0,056 của #461 đo trên tệp ngắn nên chưa phản ánh điều này.

**Kiểm khớp z** (bản nhanh so z đang dùng = cache `n1205_luoimu` / `n1205_luoimu_tt`, tính bằng `luoi_gpu` fp32 trên GPU). 50 tệp = 45 natvi + 5 tệp dài nhất:

| | natvi 45 tệp | tệp dài 5 tệp |
|---|---|---|
| max\|Δz\| (4 giả thuyết) | 2,63 | 2,45 |
| tệp lệch số khung z ≥ 3 | 11 / 45 (vd 39 / 50, 3 / 5 khung) | 4 / 5 |
| tệp lệch số khung z ≥ 4,25 (≈ Z0) | **0 / 45** | 3 / 5, lệch ≤ 0,8 % số khung (8 471 / 8 402; 5 107 / 5 088; 2 285 / 2 291) |
| ứng viên H6 (mức quyết định MULCQG dùng) | 64 | 15 |
| được cộng: z cache / bản nhanh | 7 / 7 | 9 / 9 |
| **lật quyết định cộng / không cộng** | **0** | **0** |
| max\|Δ lượng cộng\| (logit) | 0,01 | 0,03 |

z không trùng từng bit. Lý do: q đếm hệ số có \|X\| < 1e-4, nên hệ số sát ngưỡng lật theo thứ tự cộng fp32. Sau đó chuẩn hoá trung vị / MAD theo khung khuếch đại chỗ q gần như phẳng (vùng z thấp, không có lưới).

Nhiễu này cùng cỡ với nhiễu sẵn có giữa chính hai bản đang dùng: GPU so CPU fp64 max\|Δz\| 1,14 trên 12 tệp (#452). Trên 30 s ở trên, bản nhanh so `ma_tran_gpu` chạy CPU lệch tới 2,56 (AAC 48k).

Ở mức MULCQG thật sự dùng (z cục bộ ±0,5 s tại ứng viên trừ Z0), bản nhanh cho cùng quyết định trên 79 / 79 ứng viên.

**Cái gì chiếm chi phí, và vì sao ≤ 0,01 là không thể với thống kê này:**

- ma_tran chiếm 96–99 % thời gian. z_cat chiếm 0,5 % trên tệp ngắn, 1,4–3,4 % trên tệp dài. Resample không đáng kể.
- q cần MỌI độ lệch mẫu o = 0..N−1, vì lưới codec khớp tới từng mẫu và chuẩn hoá trung vị / MAD lấy trên các độ lệch. Mỗi giây âm phải có (tần số lấy mẫu × số bin trong dải) hệ số:
  - 48 000 × 108 + 44 100 × 117 + 44 100 × 209 + 48 000 × 192 ≈ **28,8 triệu hệ số / giây âm**.
  - Kiểu nhân ma trận cần thêm N phép nhân-cộng mỗi hệ số, tức ≈ 24,8 tỉ MAC / giây âm.
  - Một nhân AVX2 fp32 đỉnh ≈ 48 tỉ MAC / s ⇒ RTF sàn của kiểu này ≈ 0,5.
- Đường FFT (DCT-IV cả N bin rồi cắt dải, `cach dct`, cùng định nghĩa, CHƯA kiểm khớp z): đo 1,88 so 2,62 của nhân ma trận trên tệp 15 s, cùng lúc. Sàn lý thuyết ≈ 3,6 tỉ phép / giây âm ⇒ cỡ 0,1–0,2.
- Biến đổi trượt bước 1 mẫu (cập nhật đệ quy từng bin; chưa viết): ≈ 0,2–0,7 tỉ phép / giây âm ⇒ ước 0,02–0,07. Kèm rủi ro trôi số với ngưỡng 1e-4, nên phải dùng fp64 hoặc neo lại định kỳ.
- Chỉ ĐỌC và so ngưỡng 28,8 triệu hệ số mỗi giây âm một lần đã ở cỡ 0,01 trên 1 luồng.

⇒ Mục tiêu ≤ 0,01 thấp hơn sàn của mọi cách tính CHÍNH XÁC thống kê này. Không phải chuyện tối ưu mã.

**Đường ra (mỗi đường đều đổi bộ dò ⇒ cần cổng mới đặt trước, tôi KHÔNG làm):**

- (a) giữ GPU: 0,056 cho 4 giả thuyết trên tệp ngắn (#461), cộng z_cat CPU đắt dần trên tệp dài. Cần P0 / Long chốt xem trần RTF tính cho đường GPU hay CPU.
- (b) bớt giả thuyết: mỗi giả thuyết bỏ đi chỉ giảm ~1/4 chi phí (bảng trên), mà vẫn ≫ 0,01; và là bộ dò khác.
- (c) chỉ tính quanh ứng viên H6: z_cat hiện là thống kê CẢ TỆP (so mọi khung trái với mọi khung phải, mục 1 ý 3), nên cục bộ hoá là bộ dò khác.
- (d) lấy mẫu thưa độ lệch: lưới khớp tới từng mẫu, và chuẩn hoá theo độ lệch đổi.

## 4. Cổng bộ thực tế trên DU — đã xếp job, CHƯA có số (chờ điểm DU của bộ thực tế)

**Trạng thái 20:20:** agent bộ thực tế DU đang chấm. `9b_tt_01_hs`, `02_kiem`, `03_cu` đã xong; `10`–`14` (tệp thật) đang chạy hoặc chờ; `20`–`24` (tệp sửa), `80`, `90` đang chờ. Còn khoảng 33 job, ETA 75 phút mỗi job, nên hàng nền `tt_rows_w6b2m3du` / `bat_w6b2m3du` cần thêm vài giờ. `9c_lc_20` tự chạy ngay sau khi có.

Driver của agent đó là `experts/P4/n1205/tt_du/du.py tt`:

- mặc định `--ten w6b2m3du`, `--ghep h`;
- ghi `VA_i8du/experts/P4/cache/n1205_tt_du/tt_rows_<ten>.json`, rồi `bat_<ten>.json` (danh sách từng tệp thật bị báo).

**Đã chuẩn bị (mã mới, chỉ trong `luoi_codec/`):**

1. `luoi_tt_du.py` — driver MULCQG DU. Gọi đúng `du.py tt` (chỉ import, không sửa) và thêm đúng 2 thay đổi của `luoi_tt.chay --luoi`:
   - OOF natvi cột xoá dùng để tính ngưỡng harness = `h6w6b2m3mulcqg_vft4v` (DU, job 9c_lc_10);
   - cộng lưới tại đỉnh H6 của điểm DU (`P["h6"]["D"]`), Z0 theo bảng ứng viên DU, bỏ ghép theo ngưỡng ghép của harness.
2. Kiểm driver (job `9c_lc_21_tt_kiem_cu`): chạy chế độ `--cu` trên kho gốc. Hàng ra phải TRÙNG `tt_rows_mulcqg` của 91_lc_92 ở cả 18 bộ. **Kết quả (19:16, rc 0): khớp 24 / 24 ô FBGE_FTBE** (18 bộ; bộ điều kiện kênh tách theo điều kiện), lệch 0. So với nền `w6b2m3lt0` thì lệch đúng 8 ô mà lưới chạm vào (tepdai_dev_vi, vlsp, yodas2, suatay_claude, suatay_mophong, catlang_B, xoakhop_mophong, tachkenh) — tức driver mới tái lập đúng lần chạy MULCQG CU. Log: `experts/P4/cache/n1205_luoi_du_kiem/kiem_cu.log`.
3. `cong_6b.py` — cổng 6b MỚI (#480):
   - (i) vu oan mỗi ngôn ngữ tăng ≤ 1 điểm %;
   - (ii) không bộ nào có ≥ 3 tệp thật bị báo THÊM. Có `bat_*.json` thì đếm đúng từng tệp thêm (không phải hiệu số đếm), theo cùng luật đếm của tt_rows: fold 1–4, bộ điều kiện kênh đủ fold.
   - Tự kiểm trên số CU: MULCQG CU trượt (ii) đúng như #480 (catlang_B vi 0 / 13 → 3 / 13).
4. Job `experts/P4/dem/hang/cho/9c_lc_20_tt_du.job` — **ĐÃ XẾP** (19:03), tự chạy khi nền DU có. Job làm 3 việc:
   - chép mã vào cây, liên kết cache lưới;
   - chạy `luoi_tt_du.py --ten mulcqg_du --ghep h`;
   - chấm mục 5 / 6a / 7 bằng `dm_tt.py cong --nen w6b2m3du` (bản có `--nen` của kho gốc, chép riêng vào `luoi_codec/` trong cây, không ghi đè bản trong cây), rồi 6b mới bằng `cong_6b.py` (đếm từng tệp từ `bat_*.json`).

   Báo cáo ra `dem/N1205_LUOI_TT_DU.md`.

**Đã điền** (lúc đầu để mẫu, sau khi đọc job `9b_tt_90_bao` của agent bộ thực tế DU thì tên đã rõ, nên điền và xếp luôn):

| chỗ | đã điền | nguồn |
|---|---|---|
| tên nền DU | `w6b2m3du` | `9b_tt_90_bao.job`: `du.py tt --ten w6b2m3du` |
| `--ghep` | `h` (đầu ghép FT-4v gốc) | 9b_tt_90 không truyền `--ghep` → mặc định `h` của du.py |

`# DEP` chờ ba thứ: `VA_i8du/experts/P4/cache/n1205_tt_du/bat_w6b2m3du.json` (du.py ghi sau tt_rows, nên tt_rows chắc chắn đã có), `9c_lc_12` xong, và `9c_lc_21` (kiểm driver trên CU) xong với rc 0 — kiểm driver lệch thì job này không bao giờ chạy.

**Cảnh báo cho job của agent kia:** `9b_tt_90_bao` gọi `experts/P4/n1122/day_tb/dm_tt.py cong --nen w6b2m3lt0` TRONG cây VA_i8du. Bản trong cây chép từ 22/11, KHÔNG có `--nen` (kho gốc mới thêm 05/12 16:11) và đọc cứng `tt_rows_w6b2m3.json`. Bước đó sẽ chết vì argparse → 9b_tt_90 vào `loi/`, bảng không được nối vào `N1205_TT_DU.md`. tt_rows / bat DU vẫn được ghi trước bước đó nên job 9c_lc_20 vẫn chạy được. Tôi không sửa job của agent kia.

**Dự báo (không phải số đo):** cơ chế ở mục 1 là vật lý âm thanh. z lưới không đổi giữa CU và DU, nên catlang_B nhiều khả năng lại +3 tệp thật ở fold 1–4 trên DU. Nếu đúng vậy thì MULCQG DU sẽ trượt 6b(ii) của cổng mới.
