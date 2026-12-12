# BAO TON1 — gián đoạn pha của vạch phổ nền ổn định tại chỗ cắt

Ghi 06/12 22:41, TRƯỚC mọi phép đo trên tệp sửa và trước job đầy đủ. Mã: `experts/P4/n1206/ton1/ton1.py`. Cache: `experts/P4/cache/n1206_ton1/`.

## 1. Bản (đặt trước, không đổi sau khi có số)

Mọi tệp 16 kHz, đơn kênh.

**Tìm vạch** (`vach`):
- Phổ Hann 2 s (bin 0,5 Hz), bước 0,5 s. Tệp < 2 s ⇒ không vạch.
- Phổ trung vị qua khung `Pm`. Độ trội `M = Pm − trung vị trượt ±10 Hz của Pm`.
- Ứng viên: cực đại địa phương (±2 Hz) trong 40–7 800 Hz, và:
  - (c) M ≥ 10 dB;
  - (a) hẹp: M tại ±2 Hz thấp hơn đỉnh ≥ 10 dB;
  - (b) có mặt: ≥ 70 % khung có độ trội (so trung vị ±10 Hz của chính khung đó) ≥ 6 dB trong ±1 Hz;
  - (b) ổn định tần số: lệch chuẩn tần số đỉnh (nội suy parabol) qua các khung có mặt ≤ 0,2 Hz;
  - (a') ổn định mức: lệch chuẩn mức đỉnh (dB) qua các khung có mặt ≤ 3 dB (loại nốt nhạc, tiếng lời).
- Giữ tối đa 8 vạch trội nhất. T1 đếm vạch 40–1 000 Hz; vạch 1–7,8 kHz báo riêng nhưng vẫn dùng trong z.

**Thống kê bước nhảy** (`z_vach`), mỗi vạch f:
- Khối Hann 0,2 s, bước 0,1 s. Hệ số phức c_b tại đúng f, pha tham chiếu thời gian tuyệt đối.
- Nhiễu mỗi khối N_b = TB |X|² các bin cách f 15–40 Hz; trọng số w_b = 1/N_b.
- Trôi tần số: ρ = ½ · góc(Σ c_{b+2} c̄_b w_b w_{b+2}) trong ±3 s, bỏ 3 cặp vắt qua t.
- Tại t = k · 0,1 s: L = TB trọng số các khối trọn trong [t − 1 s, t], R = các khối trọn trong [t, t + 1 s] (khối vắt qua t bị bỏ), mỗi khối được xoay theo ρ tới t. Cần ≥ 4 khối mỗi bên.
- z_l(t) = |góc(R · L̄)| / σ, với σ² = 1/(2|L|²Σw_L) + 1/(2|R|²Σw_R) (độ lệch chuẩn pha dự đoán từ nhiễu phần dư quanh vạch).
- Chuẩn hoá theo chính vạch: z_l ← z_l · 0,3186 / max(q25(z_l), 0,3186) (chỉ hạ, không nâng; 0,3186 = q25 của |N(0, 1)|).
- Gộp vạch: S = Σ_l z_l², z = √(−2 ln P(χ²_n ≥ S)) (P quá nhỏ ⇒ √S). Tệp không vạch ⇒ z ≡ 0.

**Ngưỡng:** phân vị 0,5 % «higher» của z max cả tệp, trên 521 tệp thật natvi gốc không VSS (gộp fold, như `DINH_GIA_LUOI.md`; tệp không vạch có z max = 0).

## 2. Mô phỏng T2 (chỉ tệp thật vi có ≥ 1 vạch; hạt ngẫu nhiên = crc32(id))

- `noi_thang`: bỏ một đoạn 0,3–1,2 s bắt đầu ở 25–65 % độ dài, nối thẳng (không chọn chỗ lặng, không qua 0).
- `crossfade`: như trên, crossfade tuyến tính 20 / 30 / 50 ms.
- `ky`: chép nguyên `a3r.cat` (lặng → lặng, qua 0, làm mượt 20 / 30 / 50 ms) + `a3r.room_tone` cả tệp + `a3r.tay` một kiểu ngẫu nhiên trong {chuan_hoa, aac_128, aac_64, mp3_96}.
- `doi` (đối chứng): cùng room tone + cùng kiểu tẩy, KHÔNG cắt.
- Mỗi bản chạy lại toàn bộ (tìm vạch + z) như một tệp mới. Bắt = z max trong ±0,5 s quanh mốc ≥ ngưỡng. Đối chứng vượt = z max cả tệp ≥ ngưỡng.

## 3. Cổng (giao việc, không đổi)

- **T1:** ≥ 15 % tệp thật vi (natvi gốc không VSS: celeb / vsasv / vox) có ≥ 1 vạch 40–1 000 Hz. Báo en (voxp / edacc / ami), không vào cổng.
- **T2:** trong tệp có vạch: bắt ±0,5 s ≥ 50 % ở `ky` VÀ ≥ 50 % ở `crossfade`; `doi` vượt ngưỡng ≤ 2 %.
- **T3** (chỉ khi qua T1 + T2): bắt ≥ 15 mối xoá vi mà MULCQG_DU đang SÓT (thước cuối A2X + A1R, bound `gt_p4_w6b2m3mulcqg_<s>_ns005`, cây `VA_i8du`, TB 3 nền), trong đó ≥ 5 mối bậc kỹ.
- **Bước 4** (chỉ khi qua T1–T3): như giao việc. Cách quy thang (ghi trước): với fold f, Z0_lưới(f) = p99 z lưới cục bộ (±0,5 s) tại ứng viên H6 của tệp thật các fold khác (= MULCQG); Z0_vạch(f) = p99 z vạch cục bộ tại cùng các điểm đó; z vạch quy = z vạch · Z0_lưới(f) / Z0_vạch(f); z dùng = max(z lưới, z vạch quy). Còn lại giữ nguyên luật MULCQG (`cuc_bo.dung --mu --z0q 0.99 --bo_ghep --lam 1`).
- Gate tự động trong hàng đợi: job T3 có DEP `grep "Cổng T1.*QUA"` và `grep "Cổng T2.*QUA"` trên `phu.md`.

## 4. Số đã thấy trước khi đặt cổng (chỉ tệp thật + vết cắt tự tạo)

- Smoke `thu`: tín hiệu tổng hợp (50 / 150 Hz + nhiễu) — tìm đúng 2 vạch; z sạch max 5,5, cắt 0,31 s ⇒ z 50,5 đúng mốc. Cùng lệnh in z max CẢ TỆP (không nhìn mốc, không nhãn) của 12 tệp mẫu, trong đó 11 tệp sửa — sơ suất của smoke, ghi lại cho minh bạch.
- Thăm dò bản đầu (chưa có (a'), chưa chuẩn hoá): 75 tệp thật vi (mỗi 7 tệp lấy 1) ⇒ 21 có vạch (28 %); 40 tệp thật en ⇒ 0.
- Chọn (a') và chuẩn hoá q25 trên 174 tệp thật vi (mỗi 3 tệp lấy 1) + 1 vết nối thẳng + 1 crossfade 30 ms tự tạo mỗi tệp có vạch. Luật chọn (đặt trước lượt chạy thứ hai): lấy bản có TB(bắt nối thẳng, bắt crossfade) cao nhất ở ngưỡng = z max hạng 2 của tệp thật mẫu; chênh ≤ 0,02 thì lấy bản phủ cao hơn.

| bản | phủ | z max tệp thật có vạch p50 / p90 | ngưỡng hạng 2 | bắt nối thẳng / crossfade |
|---|---|---|---|---|
| (b) 0,7, không (a'), không chuẩn hoá | 25,3 % | 10,30 / 33,15 | 62,7 | 0,02 / 0,05 |
| như trên + chuẩn hoá | 25,3 % | 2,73 / 6,65 | 13,2 | 0,05 / 0,05 |
| (b) 0,9 + (a') 3 dB + chuẩn hoá | 16,1 % | 2,44 / 3,42 | 5,1 | 0,19 / 0,21 |
| **(b) 0,7 + (a') 3 dB + chuẩn hoá (chốt)** | 19,0 % | 2,47 / 3,23 | 5,0 | 0,19 / 0,18 |
| (b) 0,8 + (a') 3 dB + chuẩn hoá | 17,8 % | 2,47 / 3,23 | 5,0 | 0,21 / 0,19 |
| (b) 0,9 + (a') 6 dB + chuẩn hoá | 17,8 % | 2,44 / 3,88 | 5,8 | 0,14 / 0,23 |

Đọc trước: ở mẫu này z tại vết cắt (trung vị 2,2–2,4) chỉ ngang z max của tệp thật (2,5). Dự kiến T2 khó qua. Không đổi cổng.

## 5. Kết quả (thêm 23:10, sau job; cổng không đổi)

- T1: 16,1 % (84 / 521) tệp thật vi có ≥ 1 vạch 40–1 000 Hz ⇒ **QUA** (sát). en 3,0 % (19 / 639).
- Ngưỡng z 0,5 % «higher» = 9,266.
- T2 (104 tệp có vạch): kỹ 0,0 %, crossfade 5,2 %, nối thẳng 5,3 %, đối chứng vượt 0,0 % ⇒ **TRƯỢT** ⇒ dừng. Job T3 `9f_ton1_03_moi` đổi tên `.job.tat`, không phát.
- Bảng đủ: `experts/P4/cache/n1206_ton1/phu.md`; báo cáo `experts/P4/dem/N1206_TON1.md`.
