# BAO A1F — MDCT trượt bằng cộng dồn cho lưới codec, CPU (cổng đặt trước, 06/12 19:30)

Mã: `experts/P4/n1206/a1f/luoi_cd.py`. Job: `9f_a1f_NN_…` (CPU, `# GPU: 0`). Báo cáo: `experts/P4/dem/N1206_A1F.md`. Không sinh OOF / bound (thuần kỹ thuật, không đổi kết quả).

## Số đã thấy trước khi đặt cổng
- `dem/N1205_LUOI_DU.md` §3: `luoi_nhanh.py` RTF 2,57 (45 tệp natvi), 2,70 (5 tệp dài), 6,41 (tệp vi 302 s); ma_tran 96–99 %; z_cat 0,013 (tệp ngắn) / 0,09 (tệp ≥ 115 s); len_tan ≈ 0,010 (4 giả thuyết). Khớp quyết định cache 79 / 79 (lệch 0), max|Δz| 2,63 / 2,45 (nhiễu fp32 sát ngưỡng 1e-4).
- `HUONG_FABLE_0612.md` A1: cửa sổ ±0,5 s quanh ứng viên = 12 % âm (natvi); ước RTF 0,01–0,03.
- Chưa chạy dòng mã nào của luồng này.

## Cách làm (luật chính xác)
q[o, t] = tỉ lệ bin k ∈ [k0, k1) (k0 = ⌊3000 / (rate/2) · N⌋, k1 = ⌊7500 / (rate/2) · N⌋) có |X| < 1e-4, X = MDCT cửa sổ sin của khung bắt đầu s = o + N t — ĐÚNG định nghĩa `luoi.ma_tran` / `luoi_gpu.ma_tran_gpu`.
- w[n] cos(π/N (n + ½ + N/2)(k + ½)) = ½ [sin(π(k+1)n/N + φ₊) + sin(−πkn/N + φ₋)] ⇒ X(s, k) = (1/√(2N)) · Im(P_k(s) D_{k+1}(s) − Q_k(s) D_k(s)), với D_m(s) = Σ_{i=s}^{s+2N−1} x[i] e^{jπmi/N} (DFT chữ nhật trượt, chỉ cần m = k0..k1, tức K + 1 tần số), P, Q tuần hoàn 2N theo s (bảng dựng sẵn, giảm pha bằng số nguyên).
- D_m(s+1) = D_m(s) + (x[s+2N] − x[s]) e^{jπms/N}: cộng dồn (cumsum) của tín hiệu đã lược (comb) — độ lớn bị chặn bởi tổng cửa sổ, không trôi như cumsum thô. float64 toàn bộ; D(0) tính trực tiếp; theo khối B mẫu (B | N), mang D qua khối.
- z = `luoi.z_cat(q)` NGUYÊN BẢN (cả tệp), zloc ±0,5 s quanh đỉnh ứng viên, max 4 giả thuyết H = (48k/576, 44,1k/576, 44,1k/1024, 48k/1024), đổi tần số `luoi.len_tan` nguyên bản. Không đổi thống kê, không đổi tham số.
- Một luồng (OMP/MKL/OPENBLAS = 1, runner ghim 20–24). Chỉ numpy / scipy.

## Kiểm đúng
- K1 (chính xác số): so |X| với `luoi.mdct_khung` (fp64) trên vài khung; so q, z với `luoi.ma_tran` + `luoi.z_cat` (fp64, mã định giá gốc) trên vài tệp ngắn. Kỳ vọng max|ΔX| < 1e-10, q lệch ≈ 0.
- K2: đúng bộ kiểm của `9c_lc_30` (45 tệp natvi, `--n 15`) và `9c_lc_31` (5 tệp dài, `--dai 5`) = 79 ứng viên; so quyết định cộng / không cộng (zloc − Z0 theo fold, Z0 = phân vị 0,99 như MULCQG) với `luoi_nhanh.py` (chạy lại trong cùng job) VÀ cache GPU; báo max|Δz|.

## Cổng (cố định, từ phần giao việc — không đổi)
- (i) 0 quyết định lật trên 79 / 79 ứng viên so với `luoi_nhanh.py` (cùng luật Z0); báo max|Δz|.
- (ii) RTF phần thêm (len_tan + q + z_cat, 4 giả thuyết), một luồng, tệp vi 302 s (`data/scrape/cao_dd_vi/wav/yt_Ndzg_k4nRVQ_l00.wav`), bản cửa sổ quanh ứng viên: ≤ 0,03 ⇒ QUA cổng luồng; báo riêng có ≤ 0,01 (cổng gốc #449) hay không. Số chính = thời gian CPU tiến trình (`time.process_time`) / thời lượng âm; ghi kèm thời gian tường.

## Lưu ý viết trước khi đo (để không «chọn» sau)
- `z_cat` là thống kê CẢ TỆP (S_T, S_P cộng mọi khung trước / sau τ; `N1205_LUOI_DU.md` §3 (c)). Vì vậy bản «chỉ tính q trong cửa sổ quanh ứng viên» KHÔNG cho cùng z. Bản giao (cùng đầu ra) là bản CẢ TỆP; RTF của nó là số đúng nghĩa cho (ii) với thống kê giữ nguyên.
- Bản «cửa sổ» chỉ đo để biết GIÁ: q chỉ tính trên hợp các cửa sổ [đỉnh ± (0,5 s + (25 + 2 + 1) khung)] (đủ ngữ cảnh m = 25, cạnh 2 của z_cat để có z trên ±0,5 s), z_cat chạy riêng trên từng đoạn hợp. Đây là thống kê KHÁC (cục bộ). Số lật quyết định của nó trên 79 ứng viên chỉ là độ nhạy: **không đặt trước làm bản giao, không được chọn**; nếu muốn dùng phải có cổng riêng trên tệp thật (Z0 tính lại).
- Tệp 302 s không có bảng ứng viên H6 sẵn ⇒ đặt ứng viên đều, mật độ = mật độ ứng viên H6 natvi (`cache/n1113_h6i8/ung.pkl`, số ứng viên khác nhau / giây âm), tính trước khi đo, ghi vào báo cáo.
- Chưa đạt (ii): báo hồ sơ thời gian theo khâu (đổi tần số / cộng dồn / dựng X + so ngưỡng / z_cat) và phương án còn lại; không nới cổng, không đổi thống kê.
