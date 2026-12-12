# BAO_A2S2 — cổng «trong lời» bản 2: đặt tại bước nhảy lưới + độ hữu thanh (MULCQS2_DU)

Ghi lúc 06/12 20:22 (sửa giờ ghi sai «20:38» lúc 20:24; nội dung không đổi), TRƯỚC mọi phép đo trên tập học, trước thước cuối, trước bộ thực tế. Mã: `experts/P4/n1206/a2s2/a2s2.py`. Báo cáo: `experts/P4/dem/N1206_A2S2.md`.
Đã chạy trước khi ghi tệp này: chỉ `a2s2.py tu_kiem` (tín hiệu tổng hợp, không đụng dữ liệu thật).

## 1. Bản (khoá)

MULCQS2_DU = MULCQG_DU (luật giữ nguyên: λ 1; Z0 = p99 theo fold; 4 giả thuyết codec; z = max trong d ± 0,5 s; bỏ nếu cột ghép nền ± 0,5 s ≥ b0) + MỘT cổng, áp ngay trước bước cộng, chỉ khi add > 0 và cột nền > 0:

1. **Định vị** `dinh_vi(rs, t) -> tau` (t = d · 0,02 s là đỉnh được cộng):
   - giả thuyết thắng h* = giả thuyết có max z trong [t − 0,5, t + 0,5] s (đúng cửa sổ của `zloc`, tức giả thuyết sinh ra add);
   - τ̂ = argmax z của h* trong [t − 2, t + 2] s, quy ra giây = (j + 1) · hop (z_cat tách khung < j − 2 và > j + 2, tâm khung j là (j + 1) · hop).
   - z là z_cat có sẵn (`cache/n1205_luoimu*`, `cache/n1206_a2s_luoi/rl.pkl`): không tính thêm MDCT.
2. **Hữu thanh** `huu_thanh(wav, tau) -> m`, `trong_loi2(wav, tau, rho) = m ≥ rho`:
   - âm mono, đúng tần số lấy mẫu của tệp, KHÔNG lọc;
   - khung 30 ms, bước 10 ms, chỉ lấy khung nằm trọn trong phía; phía trái [τ̂ − 100, τ̂ − 10] ms, phía phải [τ̂ + 10, τ̂ + 100] ms (7 khung mỗi phía);
   - độ tuần hoàn khung = max NCCF tại các đỉnh cục bộ theo trễ, trễ sr/400 … sr/60 (60–400 Hz); NCCF(k) = Σ x[n] x[n+k] / √(Σ_{n<L−k} x² · Σ_{n≥k} x²), khung trừ trung bình; không có đỉnh cục bộ = 0; khung lặng số = 0;
   - m = min(max khung phía trái, max khung phía phải); phía không có khung nào (mép tệp) = −1.
   - «Trong lời» ⇔ CẢ HAI phía có ít nhất một khung tuần hoàn ≥ ρ. Không trong lời ⇒ KHÔNG cộng, đỉnh giữ điểm nền.
3. Một tham số ρ ∈ {0,3; 0,4; 0,5; 0,6; 0,7}, chọn theo mục 2.

Chi tiết kỹ thuật đổi so với phần giao việc (đổi TRƯỚC mọi phép đo, rồi khoá):
- Cửa sổ tìm τ̂ là ± 2 s quanh đỉnh, không phải ± 0,5 s. Lý do (từ phần giao việc, không từ số): đỉnh H6 có thể cách chỗ cắt thật 0,5–2 s; z_cat giảm dần ra xa chỗ cắt, nên với ± 0,5 s argmax sẽ nằm ở mép cửa sổ (trong lời), không tới được chỗ cắt. Giả thuyết thắng vẫn chọn trong ± 0,5 s.
- Không lọc thông dải trước NCCF. Lý do (suy luận, không đo): bộ lọc bậc cao có mép 60 Hz «rung» vài chục ms, kéo tuần hoàn của lời vào khoảng lặng, mà NCCF không phụ thuộc biên độ. Thay bằng điều kiện đỉnh cục bộ theo trễ (loại ù tần thấp đơn điệu).
- Khung 30 ms trong-khung (trễ nằm trong khung), bước 10 ms.

Hàm gọi lại (cho phiên chính gộp): `dinh_vi(rs, t) -> tau`, `huu_thanh(wav, tau) -> float`, `trong_loi2(wav, tau, rho) -> bool`, `tang_s2(CB, c0, D, rs, z0_, pg, tg, n, wav, rho)` (= `a2s.tang_s` với cổng mới; `rho=None` tắt cổng, phải tái lập `h6w6b2m3mulcqg_vft4v` từng tệp — job `kiem`).

## 2. Chọn ρ và định giá — CHỈ tập HỌC (job `9f_a2s2_03_chon`)

Cùng hai tập như A2S (`a2s.py chon`), không đổi định nghĩa:
- **Mối natvi:** đơn vị = (nền vft4v / vft4vs1 / vft4vs2, mốc xoá thật `C.joints2(meta)[1]` của tệp natvi gốc không VSS có lưới) có ≥ 1 đỉnh được cộng lưới (add > 0, không bị bỏ vì ghép, cột nền > 0) cách mốc ≤ 0,3 s. Đơn vị «giữ» ở ρ nếu ≥ 1 đỉnh đó trong lời (mỗi đỉnh: τ̂ = `dinh_vi` của đỉnh, rồi `huu_thanh`).
- **Chỗ nối rút lặng:** 1 741 bản rút lặng B2 (`cache/n1120_b2/rl.json`, z ở `cache/n1206_a2s_luoi/rl.pkl`); «đỉnh» = chỗ nối tc (không có H6 cho các tệp này); «được cộng» nếu z (4 giả thuyết) trong tc ± 0,5 s > Z0[fold]; «chặn» ở ρ nếu không trong lời tại τ̂ = `dinh_vi(rs, tc)`.
- **Lồng theo fold:** ρ của fold k = giá trị trong lưới chặn NHIỀU chỗ nối rút lặng nhất (cả tập) trên các fold ≠ k, với điều kiện giữ ≥ 98 % đơn vị natvi các fold ≠ k (3 nền gộp). Hoà ⇒ ρ nhỏ hơn. Không ρ nào giữ ≥ 98 % ⇒ ρ = 0,3 và ghi cảnh báo. (Số bị chặn tăng theo ρ, số giữ giảm theo ρ ⇒ luật tương đương «ρ lớn nhất giữ ≥ 98 %».)
- **Cổng định giá (đặt sẵn trong phần giao việc, không đổi):** ở ρ đã chọn (theo fold của từng chỗ nối), chặn ≥ 70 % chỗ nối rút lặng TIẾNG VIỆT (nguồn natvi của rl.json) được cộng lưới. Bản năng lượng A2S: 48 / 311 = 15 %.
  - **Trượt ⇒ đóng luồng.** Không chạy thước cuối, không chạy bộ thực tế. Ghi số chặn / giữ theo từng ρ và theo nguồn.
- Báo thêm (không đặt cổng, không dùng để chọn): sai số định vị |τ̂ − vị trí thật| trên chỗ nối rút lặng (tc) và trên mối xoá natvi (mốc thật) — trung vị, p75, p90, tỉ lệ ≤ 50 / 100 / 250 ms; độ nhạy khi tâm tìm kiếm lệch δ ∈ {−1; −0,5; +0,5; +1} s khỏi tc (giả lập đỉnh H6 cách chỗ cắt); chi phí CPU (RTF) của định vị + hữu thanh.

## 3. Cổng natvi (chỉ khi mục 2 QUA; thước cuối, A2X + A1R học lại trên bound mới, TB 3 nền, vi = natvi (b) không VSS)

OOF `h6w6b2m3mulcqs2_<s>`, bound `gt_p4_w6b2m3mulcqs2_<s>_ns005`, A1R → `cache/n1126_gmh/mulcqs2/`. Job `9f_a2s2_10_dung`, `11_a1r_<s>`, `12_bao`.

| cổng | đạt khi |
|---|---|
| N1 | 7b vi ≥ MULCQG_DU − 0,005 (= 0,5290) |
| N2 | tệp thật vi bị báo (vg + v03, tổng 3 nền) ≤ MULCQG_DU (32) |
| N3 | 7a vi ≥ 0,8188 (nền DU − 0,005) |
| N4 | 10g vi ≥ 0,7261 (nền DU − 0,005) |

Số MULCQG_DU / nền DU lấy lại từ đúng các tệp json đã đo (như `a2s.py bao`).

## 4. Bộ ghi âm thật — ĐÚNG MỘT LẦN, chỉ khi mục 3 QUA (job `9f_a2s2_20_tt`)

Driver = `a2s.py tt` (luoi_tt_du + du.py tt, ghép `h`, nền DU), chỉ thay `tang_s` bằng `tang_s2` và OOF natvi ngưỡng harness = `h6w6b2m3mulcqs2_vft4v`. Ra `tt_rows_mulcqs2_du.json`, `bat_mulcqs2_du.json`. So nền `w6b2m3du`, cùng đường chấm.

| cổng | đạt khi |
|---|---|
| T1 = #480 6b(i) | tệp thật bị báo mỗi ngôn ngữ tăng ≤ 1 điểm % so nền |
| T2 = #480 6b(ii) | không bộ nào có ≥ 3 tệp thật bị báo THÊM |
| T3 | xoá vi gộp bắt ≥ nền + 25 (128 + 25 = 153 / 553) |
| T4 | số ô tăng > số ô giảm |

Không chỉnh gì sau khi thấy số. Báo riêng catlang_B vi và bảng mọi bộ. Đây sẽ là lần THỨ HAI một biến thể cổng «trong lời» được chấm trên bộ thực tế (lần 1 = A2S); thiết kế bản 2 dựa trên số của tập học (A2S `chon.md`) và trên chẩn đoán cơ chế ghi trong N1206_A2S.md mục 5.

## 5. Số đã thấy trước khi đặt cổng

- Toàn bộ `experts/P4/dem/N1206_A2S.md` và `BAO_A2S.md`: bảng chọn X trên tập học (natvi rl chặn 15 % ở X = 30; 69 % ở X = 20 nhưng giữ 93 % mối), thước cuối MULCQS_DU ≈ MULCQG_DU (7b vi 0,5341, vg + v03 32), bộ thực tế MULCQS_DU (catlang_B vi tệp thật bị báo 0 → 4 → 4 / 13; xoá vi 128 → 160; vu oan vi 65 → 71 / 1 590), và mục 5 (giải thích vì sao trượt).
- Cách dựng bản rút lặng B2 (`n1118/b2/b2.py`, `e2_sua_thuoc.rut`): khoảng lặng năng lượng ≥ 0,25 s, rút 40–60 % ở giữa. Mối xoá natvi cắt theo ranh giới từ (meta `joint`). Chỉ đọc mã, chưa đo gì.
- Chưa mở âm, chưa tính tuần hoàn / τ̂ trên tệp thật nào của bất kỳ tập nào (học hay chấm). Chưa đọc tệp hay số riêng nào của catlang_B ngoài các số tổng trong N1206_A2S.md.

## 6. Kết quả (ghi 20:50, sau job `9f_a2s2_03_chon`) — không đổi cổng

- ρ = 0,4 cả 5 fold (giữ 506 / 512 mối natvi). Chặn rút lặng vi 19 / 311 = 6,1 % < 70 % ⇒ **cổng định giá TRƯỢT ⇒ đóng luồng**. Không dựng natvi, không thước cuối, không bộ thực tế; job 10 / 11 / 12 / 20 đã rút khỏi hàng trước khi phát (cất ở `experts/P4/n1206/a2s2/huy/`).
- Chẩn đoán sau khi trượt (không đặt trước): `experts/P4/n1206/a2s2/chan_doan.md`; báo cáo: `experts/P4/dem/N1206_A2S2.md`.
