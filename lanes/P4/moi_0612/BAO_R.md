# BAO R — luồng R (Req 15: RTF và RAM), cổng đặt trước (11/12 09:55, TRƯỚC mọi phép đo của luồng)

Mã: `experts/P4/n1211/r/`. Job: `9h_r_NN_…`. Báo cáo: `experts/P4/dem/N1211_R.md`. Số thô: `experts/P4/cache/n1211_r/`.

## Số đã thấy trước khi đặt cổng
- #487 (`dem/N1205_RTF_RAM.md`, máy không yên, load 50–56): lane P4 tệp vi 302 s 1,62 / en 119 s 0,95 / ngắn vi 1,51 / en 0,85; RAM đỉnh 7,92 / 8,04 / 7,66 GB.
  Lưới MULCQG torch-CPU 4 luồng (60 s đầu tệp vi): 1,337 cho 4 giả thuyết; GPU 0,056.
- #484: `luoi_nhanh` CPU 1 luồng 2,5–6,4. #501 (A1F): `luoi_cd` cộng dồn fp64 1 luồng, tệp 302 s: cả tệp 0,779 CPU
  (cộng dồn 0,318, dựng X + so 0,428, z_cat 0,023); theo giả thuyết 0,146 / 0,146 / 0,247 / 0,245. Ước mã biên dịch 0,04–0,08.
- #488 (I8C): S(q) = 0,209; theo kênh 0,76 S(q) (RTF 0,181); giữ fp32 fc2 0,81 (0,272), fc1 0,88, attn 0,89, 2 tầng cuối 0,97. Không biến thể nào qua.
- Chưa chạy dòng mã nào của luồng này.

## R1 — đo (không có cổng, không chọn)
- Thành phần score.py: `experts/P4/n1205/rtf/do_rtf.py` NGUYÊN BẢN (`tep --lg vi`, `tep --lg en`, `ngan --n 10`, 3 lần), chỉ đổi thư mục ra (`RTF_OD`)
  và nhân ghim 20–23 (runner chỉ cho 20–24). Chờ máy yên tối đa 60 s (máy không bao giờ yên lúc này; ghi tải).
- Lưới (mã mới `luoi_rtf.py`, KHÔNG đổi thống kê): tệp vi 302 s, tệp en 119 s (cùng tệp #487), 10 + 10 tệp ngắn (cùng `ds_ngan`), cả tệp.
  Thành phần: MULCQG = 4 giả thuyết sin (48k/576, 44,1k/576, 44,1k/1024, 48k/1024) + `luoi.z_cat`; LEN7V vi thêm = KBD 44,1k/1024 (sk = max sin, KBD)
  + chuẩn hoá + chọn giả thuyết zg lớn nhất + 1 Viterbi (D 12); LEN2 en thêm = KBD 16k/512 @128 + chuẩn hoá + 1 Viterbi. lam_sao (tìm θ) KHÔNG tính (chỉ dùng lúc học).
  Cách cài đo: (a) torch-CPU 4 luồng của mã GPU (`ma_tran_gpu(dev="cpu")`, fp32 — cùng mã sinh cache), (b) `luoi_cd` fp64 1 luồng (A1F).
  Báo RTF tường + RTF CPU (process_time, cộng mọi luồng) + RAM thêm, kèm tải người khác trên nhân đo.

## R2 — SmoothQuant cho đầu FT-4v (sàng lọc không nhãn, khung #488)
- Khung = `experts/P4/n1205/i8c/trung.py`: 90 tệp (60 vi + 30 en, fold 0, `cache/n1112_h1/ds.pkl`), 3 seed fold 0 (ft4v, ft4vs1, ft4vs2),
  so xác suất khung softmax với fp32 trên cùng hs[0]; S(v) = TB p99,9 |Δp| cột ghép (cột 1) qua 3 seed × 2 ngôn ngữ; S(q) đo lại trong cùng job.
- Biến thể (đặt trước, không quét α):
  - `sq`: SmoothQuant α = 0,5 cho MỌI Linear của 12 tầng: s_j = max|X_j|^0,5 / max|W_:,j|^0,5 (j = kênh vào), W' = W · diag(s), x' = x / s
    (nhân tường minh trước Linear), rồi int8 động theo tensor như `q` (quantize_dynamic, qint8).
  - `sq_l0l11`: như `sq` nhưng tầng 0 và tầng 11 giữ fp32.
  - Tham chiếu chạy lại: `q` (theo tensor), `c` (theo kênh).
- Hiệu chuẩn max|X_j|: CHỈ tệp tập học của mô hình fold 0 = 40 tệp natvi / naten fold 1–4 (gốc, không VSS, không lockbox, 20 vi + 20 en, chọn ngẫu nhiên hạt 20261211),
  riêng cho từng seed; không dùng tệp nào của 90 tệp đo.
- **Cổng (= #488):** QUA nếu S(v) ≤ 0,5 · S(q) VÀ RTF đầu ≤ 0,30 (CPU 1 luồng, process_time / giây âm / seed).
  Qua ⇒ chọn biến thể qua có S nhỏ nhất ⇒ chuỗi đủ như I8G (#468 / #481) trong cây gương mới `/data/work/longvnm/local/VA_r`, cổng #468 + cổng chung §2 HUONG_NGOAI.
  Trượt ⇒ ĐÓNG, không chuỗi.

## R3 — MDCT trượt cho lưới MULCQG trên CPU (chỉ tốc độ, không đổi kết quả)
- Cách: DFT chữ nhật trượt theo khung (G_m(s+1) = e^{−jπm/N}(G_m(s) + x[s+2N] − x[s])), cửa sổ sin ⇒ X(s, k) = Im(a_k G_{k+1}(s) − b_k G_k(s)),
  a_k, b_k hằng số; neo G trực tiếp đầu mỗi khúc; fp64; mã biên dịch numba (đã có trong .venv, librosa dùng sẵn; KHÔNG dùng bộ đệm đĩa của numba).
  z_cat: giữ `luoi.z_cat` hoặc bản numba phải cho z TRÙNG từng phần tử với `luoi.z_cat` trên tệp kiểm (không trùng ⇒ dùng bản gốc).
- **Cổng (đặt trước):** (i) quyết định cộng / không cộng (zloc max 4 giả thuyết ±0,5 s − Z0 theo fold, đúng bộ 79 ứng viên của A1F / 9c_lc_30 / 31)
  trùng 100 % với `luoi_cd` (fp64, bản chính xác đã kiểm 0 lệch so mã định giá gốc) VÀ với cache GPU như A1F; báo số ô q lệch và max|Δz|;
  (ii) RTF lưới MULCQG (đổi tần số + q + z_cat, 4 giả thuyết, cả tệp) trên tệp vi 302 s ≤ 0,03, đo bằng thời gian CPU tiến trình
  (process_time, CỘNG mọi luồng) / thời lượng âm — chặt như A1F, không phụ thuộc tải; ghi kèm tường 1 luồng và 4 luồng.
- Phần LEN (KBD) không nằm trong cổng R3: báo RTF riêng (đo, không cổng).

## R4 — chưng cất w2v-BERT 600M: chỉ định giá (không chạy học, không cổng)

## Ghi thêm (11/12 12:00, trước khi có số sàng lọc R2)
- Thử khói `sq.py` trên 2 tệp đo (1 vi + 1 en), hiệu chuẩn 2 tệp: chạy hết, in «qua: []»; RTF đầu q 0,200 / sq 0,204 / sq_l0l11 0,245 / fp32 0,493.
  Không dùng để chọn; bảng khói để riêng `cache/n1211_r/sq_khoi_2tep.*`. Cổng R2 giữ nguyên.
- R3 khói (20 s, 1 luồng): `ma_tran_nb` trùng `luoi.ma_tran` 0 ô lệch; nb ≈ 0,021 (48k/576) / 0,030 (44,1k/1024) CPU-RTF mỗi giả thuyết. Cổng R3 giữ nguyên.

## Kết quả (11/12 14:45; chi tiết `experts/P4/dem/N1211_R.md`)
- R2: S(q) 0,2092; `sq` 0,93 S(q) (RTF đầu 0,176); `sq_l0l11` 0,87 S(q) (0,217) ⇒ **TRƯỢT ⇒ ĐÓNG**, không dựng VA_r.
- R3 (i): 79 / 79, lật nb ↔ luoi_cd 0, nb ↔ cache 0, ô q lệch 0 / 180 535 424 ⇒ **QUA**.
- R3 (ii): RTF CPU 1 luồng tệp vi 302 s 0,131 (trung vị 0,940 / 0,1315 / 0,1308); 4 luồng tường 0,100 ⇒ **TRƯỢT** (cổng 0,03).
- Đo thêm, không đặt trước, không cổng: KBD của LEN qua FFT fp64 (0 ô lệch so aac.ma_tran fp64 trên 8 s); sự kiện LEN CPU ↔ cache GPU (job 9h_r_07).
- Sự kiện LEN CPU (mdct_nb + FFT) ↔ cache GPU: 40 / 40 vi, 40 / 40 en trùng (job 9h_r_07; đo thêm, không cổng).
