# BAO_A2S — cổng «trong lời» cho lưới codec (MULCQS_DU)

Ghi lúc 06/12 19:22, TRƯỚC mọi phép đo thước cuối, trước khi chọn X, trước khi chạy bộ thực tế. Mã: `experts/P4/n1206/a2s/a2s.py`. Báo cáo: `experts/P4/dem/N1206_A2S.md`.

## 1. Bản

MULCQS_DU = MULCQG_DU, luật giữ nguyên, cộng thêm MỘT cổng.

- MULCQG_DU (không đổi): tại mỗi đỉnh ứng viên H6 của cột xoá nền DU, d = argmax cột xoá trong t ± 2 khung; z = max của 4 giả thuyết codec (MP3 48k / 44,1k bước 576, AAC 44,1k / 48k bước 1024) trong d ± 0,5 s; add = max(0, z − Z0[fold]), Z0 = phân vị 0,99 z cục bộ tại ứng viên tệp thật các fold khác; bỏ nếu cột ghép nền trong ± 0,5 s ≥ ngưỡng kênh ghép b0; logit + add (λ = 1), 2 khung kề nhân tỉ lệ (`cuc_bo.cong`).
- Cổng mới, áp ngay trước bước cộng, chỉ khi add > 0:
  - năng lượng khung 10 ms (không chồng, mono) e = 10·log10(trung bình bình phương mẫu), tính bằng dB so với phân vị 95 % của chính tệp;
  - đỉnh tại t (= d · 0,02 s) là «trong lời» nếu max e trong [t − 60, t − 10] ms (5 khung trái) VÀ max e trong [t + 10, t + 60] ms (5 khung phải) đều ≥ −X dB; cửa sổ rỗng (mép tệp) = không trong lời;
  - không trong lời ⇒ KHÔNG cộng (đỉnh giữ điểm nền).
- Một tham số: X. Hàm: `trong_loi(wav_or_energy, t, X) -> bool` (đường dẫn wav, hoặc mảng `nang_luong(...)`).
- Mã tái lập MULCQG khi tắt cổng: job `9f_a2s_02_kiem` (X = 1e9 phải trùng `h6w6b2m3mulcqg_vft4v` từng tệp).

## 2. Chọn X — chỉ trên tập HỌC, đặt trước

- Lưới X ∈ {20, 25, 30, 35, 40} dB.
- Mối natvi: đơn vị = (nền vft4v / vft4vs1 / vft4vs2, mốc xoá thật `C.joints2(meta)[1]` của tệp natvi gốc không VSS có lưới) có ≥ 1 đỉnh-được-cộng-lưới (add > 0, không bị bỏ vì ghép, cột nền > 0) cách mốc ≤ 0,3 s. Đơn vị «giữ» ở X nếu ≥ 1 đỉnh đó trong lời.
- Tập âm cùng cơ chế: 1 741 bản rút lặng lành tính dùng làm âm khó B2 (`cache/n1120_b2/rl.json`: 1 015 từ `p4_hoc_am_mien`, 438 từ natvi, 288 từ naten; host của mọi tập chỉ chấm đã bị loại khi dựng). Không có điểm H6 cho các tệp này, nên «đỉnh» = chỗ nối `tc` (nơi duy nhất có thao tác). Đỉnh «được cộng» nếu z lưới (4 giả thuyết, trích bằng `9f_a2s_01_trich_rl`) trong tc ± 0,5 s > Z0[fold]. «Chặn» ở X nếu không trong lời.
- Lồng theo fold: X của fold k = giá trị trong lưới chặn NHIỀU đỉnh rút lặng nhất trên các fold ≠ k, với điều kiện giữ ≥ 98 % đơn vị natvi các fold ≠ k (3 nền gộp). Hoà ⇒ X lớn hơn. Không X nào giữ ≥ 98 % ⇒ X = 40 và ghi cảnh báo. Mọi fold ra cùng X ⇒ một X.
- Ghi chú (biết trước khi có số): số đỉnh bị chặn giảm dần theo X (ngưỡng p95 − X hạ thì nhiều khung tính là lời hơn), nên luật này tương đương «X nhỏ nhất giữ ≥ 98 % mối natvi». Tập âm chỉ dùng để báo cơ chế.
- Báo: % đỉnh-được-cộng trên tập rút lặng nằm trong lặng (bị chặn) ở X đã chọn, cả tập và từng nguồn. Cả tập < 50 % ⇒ cơ chế không như dự đoán: ghi cảnh báo, vẫn làm tiếp.

## 3. Cổng natvi (thước cuối, giải mã A2X + A1R học lại trên bound mới, TB 3 nền vft4v / vft4vs1 / vft4vs2, vi = natvi (b) không VSS)

OOF `h6w6b2m3mulcqs_<s>`, bound `gt_p4_w6b2m3mulcqs_<s>_ns005`, A1R → `cache/n1126_gmh/mulcqs/`.

| cổng | đạt khi |
|---|---|
| N1 | 7b vi ≥ 7b vi MULCQG_DU − 0,005 |
| N2 | tệp thật vi bị báo (vg + v03, tổng 3 nền) ≤ MULCQG_DU |
| N3 | 7a vi ≥ nền DU − 0,005 |
| N4 | 10g vi ≥ nền DU − 0,005 |

Số MULCQG_DU / nền DU lấy lại từ đúng các tệp json đã đo (`cache/n1113_thuoc_cuoi`, `cache/n1126_gmh[/mulcqg]`).

## 4. Bộ ghi âm thật — chạy ĐÚNG MỘT LẦN cho bản ở mục 1 với X ở mục 2

Driver = `luoi_tt_du.py` (du.py tt, ghép `h`, nền DU) chỉ thay `tang` bằng `tang_s` (thêm cổng) và OOF natvi ngưỡng harness = `h6w6b2m3mulcqs_vft4v`. Ra `tt_rows_mulcqs_du.json`, `bat_mulcqs_du.json`. So nền `w6b2m3du` (cùng manifest, cùng driver, cùng đường chấm như `N1205_LUOI_TT_DU.md`).

| cổng | đạt khi |
|---|---|
| T1 = #480 6b(i) | tệp thật bị báo mỗi ngôn ngữ tăng ≤ 1 điểm % so nền |
| T2 = #480 6b(ii) | không bộ nào có ≥ 3 tệp thật bị báo THÊM (đếm từng tệp từ `bat_*.json`, fold 1–4, bộ điều kiện kênh đủ fold) |
| T3 | xoá vi gộp bắt ≥ nền DU + 25 mối (`dm_tt.py cong` mục 6a) |
| T4 | số ô tăng > số ô giảm (mục 6a) |

Bộ thực tế chạy một lần dù cổng natvi qua hay trượt; không chỉnh gì sau khi thấy số. Báo riêng catlang_B vi (tệp thật bị báo: nền / MULCQG_DU / MULCQS_DU) và bảng mọi bộ.

## 5. Số đã thấy trước khi đặt cổng

- natvi (N1205_LUOI_DU.md, A2X + A1R, TB 3 nền): nền DU 7a 0,8238 / 7b 0,4739 / 10g 0,7311; MULCQG_DU 7a 0,8228 / 7b 0,5340 / 10g 0,7292; v03 vi tổng 3 nền 19 → 20.
- bộ thực tế (N1205_LUOI_TT_DU.md): nền DU → MULCQG_DU xoá vi gộp 128 → 161 / 553, ô tăng / giảm 6 / 0; tệp thật bị báo THÊM: catlang_B vi +4, vlsp vi +1, yodas2 vi +1; vu oan vi 65 → 71 / 1 590.
- Bảng chẩn đoán 6 tệp thật catlang_B (N1205_LUOI_DU.md mục 1: `rut_tai`, vị trí dòng, z) — đã đọc trong báo cáo cũ. KHÔNG dùng để chọn X hay định nghĩa cổng (định nghĩa do phiên chính giao, X chọn theo mục 2). Chưa mở âm, chưa tính năng lượng tệp nào của catlang_B hay bộ thực tế.
- Chưa có số nào của MULCQS hay của tập rút lặng.

## 6. Bổ sung 19:57 (sau bước chọn X, TRƯỚC mọi số thước cuối / bộ thực tế) — không đổi cổng

- 19:30 chạy thử mã `chon` trên 20 tệp rút lặng với z giả (mọi chỗ nối coi là được cộng) để bắt lỗi mã; thấy tỉ lệ chỗ nối trong lặng theo X trên 20 tệp đó. Không dùng cho việc chọn.
- Job `9f_a2s_03_chon` (19:54): X = 30 ở cả 5 fold (giữ mối natvi 0,997–1,000 fold khác; X = 25 chỉ giữ 0,941–0,979) ⇒ một X = 30 dB. Toàn bộ: giữ 511 / 512 đơn vị mối natvi.
- Ở X = 30, đỉnh rút lặng được cộng bị chặn (nằm trong lặng): 607 / 917 = 66 % cả tập (≥ 50 % ⇒ không kích cảnh báo theo luật mục 2). Theo nguồn: p4_hoc_am_mien 434 / 477 = 91 %, naten 125 / 129 = 97 %, **natvi chỉ 48 / 311 = 15 %**. Phần tiếng Việt — đúng loại tệp của catlang_B — phần lớn KHÔNG bị chặn (dải động tiếng Việt hẹp: khoảng lặng nằm trên p95 − 30 dB). Dự báo (chưa đo): cổng T2 ở catlang_B vi có thể vẫn trượt. Không chỉnh X.
