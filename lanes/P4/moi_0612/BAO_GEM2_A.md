# BAO GEM2-A — bước 0 M1 / M3 / M6 + câu hỏi 1, 3 (Gemini vòng 2, 12/12)

Ghi 12/12 ≈ 11:00, TRƯỚC mọi số của M1 / M3 / M6 / câu 1 / câu 3. Số đã thấy trước khi đặt: bảng nền W45 (`dem/N1211_WG.md`), kiểm toán vòng 1 (`dem/N1211_GEM_KIEM.md`), không số nào của vòng 2.
Cổng = nguyên văn CONTEXT #600, KHÔNG đổi. Tệp này chỉ khoá **bản** (tham số) và **cách đo** ở chỗ script Gemini giả định đầu vào hoặc cổng cần diễn giải. Mỗi PP đúng một bản; trượt ⇒ ghi, đóng, không chỉnh rồi chạy lại. Số ngoài các bản dưới đây là «độ nhạy, không đặt trước, không được chọn».
Mã: `experts/P4/n1212/gem2/a/`. Kết quả: `experts/P4/dem/N1212_GEM2_A.md`.

## Chung
- **Nền đo = W45**: vi = records `cache/n1211_w/rec_vi_w4_R1_<s>.pkl` (bound W4 `gt_p4_w6b2m3mulcqgw4_<s>_ns005`: ghép `w4g0_<s>` cột 0, xoá `h6w6b2m3mulcqg_<s>` cột 1; A2X + A1R học trên bound đó; LEN7V-R1) + MK1 (`n1211/w/w.py mk1`, G6 `day_ft_g6`, (W, m) theo fold như `n1211/wg/wg.py MK`); en = `rec_en_w4_R0_<s>` (LEN2). TB 3 nền vft4v / vft4vs1 / vft4vs2; vi = natvi (b) không VSS, en = naten. Chỉ tiêu bằng `n1210/chac/chac.py vec / chi` (thước P0 cuối).
- **Chuỗi của một PP** (chỉ đổi cột xoá vi; en giữ `h6w6b2m3mulcqg`): cột mới → bound `gt_p4_w6b2m3mulcqgw4g2a<m>_<s>_ns005` (ghép `w4g0_<s>`) → A1R «nhanh» học lại (`n1211/gem/a/gt.py hoc`, biến thể `khong_ft`) → records A2X + A1R f03 0,5 % → LEN như `n1211/w/w4b.py cham` (vi LEN7V-R1 QTH 1,0, **PB mặc định** `n1209_len5/pb_<s>` — giữ đúng như nền W45 đã dùng, để LEN là phần nền cố định; en LEN2 R0 QTH 0,995) → MK1 vi cùng (W, m) → so với nền W45.
- **Tái lập nền** trước khi đo: (a) records W4 + MK1 lưu sẵn phải ra đúng bảng WG W45 (vi 7a 0,8357 / 7b 0,5691 / 10P4 0,6746 / 11P4 0,8364 / tệp thật 13,7; en 0,8806 / 0,7094 / 0,8135 / 0,8675 / 17,3, từng nền như `N1211_WG.md`); (b) chuỗi trên chạy với cột xoá KHÔNG đổi (A1R học lại ra tệp riêng, không ghi đè A1R W4) phải tái lập (a) mỗi nền.
- **Bảng đề cử** mỗi nền s (thay cho «bảng đề cử đỉnh» giả định của Gemini): đề cử = `X0.dinh(c0_s)` (mọi cực đại cục bộ ≥ 0,02 của cột tầng 1 c0_s: vi `q06i8d_zw_<s>q` nếu tệp có trong bảng H6 vi, còn lại `q06i8d_<s>`, như `n1206/d1s/d1s.py h6`), khớp hàng bảng H6 `n1113_h6i8/ung.pkl` theo thứ tự lệch 0, ±1, ±2 khung (= `h6ft8.cot1`); không khớp ⇒ không có hàng (cột giữ nguyên). Cột: `z_tang1` = logit c0_s(t); `logit_w2v_s0..s2` = `oof_ft_w6b2{,_s1,_s2}.npy` tại hàng; `score_base` = logit cột xoá nền `h6w6b2m3mulcqg_<s>` tại t; `mulcqg` = logit(`h6w6b2m3mulcqg`) − logit(`h6w6b2m3`) tại t; `nhan_03` = tệp 03 và tâm (t + 0,5)·0,02 cách mốc một thao tác xoá ≤ 0,5 s; `la_tep_that` = expected 01; `crossfade_ms` = `fade_ms` của mốc xoá gần nhất khớp; `fold` = fold OOF; chỉ tệp có trong records (natvi không VSS / naten).
- **Đưa điểm học vào cột** (M1, M3): mỗi nền, mỗi fold f, logit mới tại đề cử = Q_base(F_r(r)), F_r = hàm phân phối thực nghiệm của điểm học r trên mọi đề cử vi các fold ≠ f (r trong mẫu), Q_base = phân vị của `score_base` trên cùng tập ⇒ **chỉ đổi THỨ TỰ đề cử, giữ nguyên phân phối logit đề cử** (để khung không phải đề cử vẫn đứng đúng chỗ so với ngưỡng P0). Hai khung kề ±1 (không phải đề cử) đổi cùng tỉ lệ, không vượt đỉnh (= luật `gop` / `cot1`). Khung khác giữ nguyên. Ngưỡng P0 tính lại trong giải mã như mọi bound.
- «tệp 01 / tệp thật» = tệp thật bị báo (k4) cùng ngôn ngữ của vế, TB 3 nền. «Bắt thêm ròng mối xoá» = số thao tác xoá vi (natvi không VSS) có ≥ 1 dòng xoá `seg_match` trong records cuối, mới − nền, TB 3 nền.
- Số in kèm từ script Gemini (proxy trên bảng đề cử: ngưỡng q 0,995 file-max tệp thật fold khác) chỉ để tham khảo; **cổng chấm bằng thước P0 cuối**.

## Câu hỏi 1 (PHAN_TICH §4.1) — chỉ mô tả, không cổng
Trên nền W45, mỗi nền: (a) top-20 tệp thật vi theo max cột xoá nền (`h6w6b2m3mulcqg`), khung max ↔ hàng bảng ±2 khung (không khớp ⇒ ghi «không phải đề cử»); (b) mối xoá vi bị sót (không `seg_match` trong records W45) có đề cử D_s trong ±0,5 s — lấy đề cử có TB 3 đầu cao nhất. Báo TB / trung vị `std(s0..s2)`, `min(s0..s2)`, `mean`, và nguồn: thẻ `source` (celeb / vox / vsasv …), tâm trong lặng / hữu thanh (hàm lặng Gemini), `fade_ms` (xoá). Không nghe audio, không phân loại «ho / chạm mic» được ⇒ chỉ báo các thẻ trên.

## Câu hỏi 3 (§4.3) và M6 nhánh A
- Tập ≈ 92 = mỗi nền, mối xoá vi bị sót trong records W45 VÀ không có đề cử D_s nào trong ±0,5 s quanh mốc.
- Đường z_tang1 = logit c0_s (kẹp 1e-6 ⇒ sàn −13,8); cực đại cục bộ + NMS 15 khung, sàn −13 (= `find_local_maxima` của script, giữ nguyên); `existing_k_peaks` K = số đỉnh sau NMS có c0 ≥ 0,02 (= ngưỡng đề cử thật); hạng = hạng (giảm dần) của đỉnh đầu tiên trong ±0,5 s. Câu 3: phân bố hạng K+1 … K+10, > K+10, phẳng (không đỉnh trong ±0,5 s).
- **M6 A cổng (#600):** số mối có hạng ≤ K + 4 («≤ 4 cửa sổ thêm / tệp») ≥ 25, TB 3 nền. Script chỉ nới z_tang1; phần «đỉnh cross-fade» không có trong script ⇒ không tính (nếu M3 trượt AUC thì đỉnh cross-fade cũng không mang tín hiệu).

## M1 — tail reranker (bản duy nhất, chỉ vi)
- Đặc trưng = 14 cột của script (`build_tail_features`), `--curve-dir` = logit cột xoá nền theo khung (hình thái đỉnh). Âm = đề cử file-max của mọi tệp thật fold train + đề cử tệp thật ≥ q 0,90 (theo `score_base`), trọng số file-max 2×; dương = đề cử `nhan_03`; trọng số dương cân tổng âm (đúng script). Học trong từng (nền, fold) trên các fold khác, chỉ OOF natvi.
- Siêu tham số bằng CV lồng (4 fold trong của fold train, theo fold OOF): lưới cố định {LR L2 C ∈ {0,03; 0,1; 0,3}, HGB max_depth 2 / 100 vòng / lr 0,05 / l2 1,0}; tiêu chí = `f1_7b_proxy` của `eval_at_p0_filemax_budget` (script) trên fold trong, TB; hoà ⇒ chọn mô hình đơn giản hơn (LR, C nhỏ).
- **Cổng #600:** bắt thêm ròng ≥ +18 mối xoá / nền VÀ 7b vi ≥ +0,015 VÀ tệp 01 vi ≤ nền + 1 (TB) VÀ không fold nào > +1 (Δ tệp thật vi của fold, TB 3 nền; báo kèm từng nền).

## M3 — 12 đặc trưng cross-fade (bản duy nhất, chỉ vi)
- `extract_12_crossfade_features_at_t` nguyên văn trên wav `items_nat` (16 kHz), tâm = (t + 0,5)·0,02 s của từng đề cử (một vectơ / đề cử — đối xứng 1-1). AUC (vế 1) đúng hàm script: nền đầu (vft4v), LR C 0,3 balanced học trên fold khác (dương xoá + top-5 % đề cử tệp thật theo `score_base`, ngưỡng q 0,95 fold train), AUC OOF trên xoá cross-fade > 5 ms vs top-5 % tệp thật fold kiểm.
- Ghép (vế 2): `score_fused` của script (LR C 0,2 trên [score_base, 12 đặc trưng], dương cross-fade > 5 ms ×2) → vào cột như trên → chuỗi.
- **Cổng #600:** AUC ≥ 0,70 VÀ 7b vi ≥ +0,012 VÀ tệp 01 vi ≤ nền + 1. Vế AUC trượt ⇒ trượt, không chạy chuỗi.

## M6 nhánh B — cổng w2v cho dòng LEN biên yếu (en)
- Dòng LEN = dòng có ở records W4 en cuối mà không có ở records W4 en trước LEN (`VA_i8du cache/n1211_w/rec_w4_<s>.pkl`), cả xoá lẫn ghép.
- `len_zg_margin` = ln λ*(tệp) − ln θ_fold (LEN2 en; θ = q 0,995 λ* tệp thật fold khác, như `chac.cham`) — độ vượt ngưỡng của quyết định LEN. `local_w2v_score` = max TB 3 đầu LoRA của hàng bảng H6 (en) cùng tệp trong ±0,5 s quanh dòng (xoá: tâm; ghép: một trong hai mép); không có hàng ⇒ −∞ (không có xác nhận).
- Lọc đúng script: bỏ dòng nếu margin < q 0,40 (dòng LEN fold train) VÀ w2v < q 0,75 (dòng LEN trên tệp thật fold train; < 4 dòng ⇒ q 0,30 mọi dòng fold train). Records dựng lại như `chac.cham` (giữ ≥ 1 dòng LEN ⇒ 03 như cũ; bỏ hết ⇒ records trước LEN).
- **Cổng #600:** tệp thật en giảm ≥ 1,5 / nền (TB) VÀ 7b en tụt ≤ 0,004.

## Sau bước 0
Qua ⇒ G1–G4 (`HUONG_NGOAI_1112.md` §2, G2 so nền W45: 7b vi ≥ 0,5691 + 0,010 cho luồng nhắm xoá) rồi bộ thực tế (`n1210/chac/tt_cur.py`, không bộ nào tăng tệp thật > 1, không ô bắt nào tụt > 1 tệp).

## Kết quả (ghi 12/12 ≈ 11:05, SAU số; cổng không đổi) — chi tiết `experts/P4/dem/N1212_GEM2_A.md`
- Tái lập nền W45: records lưu sẵn và chuỗi đầy đủ, Δ = 0 mọi tệp, cả 3 nền.
- M1: TRƯỢT. Bắt thêm ròng +12,0 (cần +18). Các vế khác qua: 7b vi +0,0324, tệp 01 +0,3, fold max +1,00.
- M3: TRƯỢT. AUC 0,488 (cần 0,70); không chạy chuỗi.
- M6 A: TRƯỢT. Phủ thêm 17,3 (cần 25). M6 B: TRƯỢT. Tệp thật en +0,0 (0 dòng bị lọc).

## M1R (CONTEXT #604 A — cổng ĐẶT SAU SỐ M1) — ghi 12/12 ≈ 11:30, TRƯỚC mọi số bộ thực tế
- Natvi: dùng nguyên records chuỗi `m1` (#601), không chạy lại. Cổng #604: G1 tệp thật vi và en đều ≤ nền + 1 (TB 3 nền), và không nền nào > nền + 2. G2 7b vi ≥ 0,5791. G3 7a / 10P4 / 11P4 vi ≥ nền W45 − 0,005. G4 en 7b / 10P4 / 11P4 ≥ nền − 0,005.
- **Bộ thực tế** (chỉ chấm, không học). Harness = đúng harness W45 (`n1211/wg/tt_wg.py --ung w45` trên `tt_cur.py`, nền vft4v, 24 bộ), so với `tt_rows_wgw45.json` / `bat_wgw45.json`. Chỉ đổi ba chỗ:
  1. Cột xoá natvi mà harness đọc (`NAT`) = `g2a_m1x_vft4v` (cột M1 của #601), để ngưỡng tệp thật natvi khớp với cột M1.
  2. A1R = `giai_ma_hoc_w6b2m3mulcqgw4g2am1_vft4v_ns005.pkl` (học trên bound M1 vft4v).
  3. Tệp vi của bộ thực tế: sau MULCQG (`luoi_tt.tang`), mỗi đề cử D = `r["h6"]["D"]` được chấm lại bằng M1. Đặc trưng y như natvi:
     - `z_tang1` = logit cột verify xoá P[:, 3] (kẹp 1e-4).
     - `s0..s2` = điểm dày LoRA W6B2 từng seed tại khung (`n1116_thuc_te/ft/day_ft_w6b2{,_s1,_s2}_<bộ>.pkl`).
     - `score_base` = logit cột sau MULCQG; `mulcqg` = logit sau − logit trước MULCQG.
     - Hình thái lấy từ logit cột sau MULCQG; clutter tính theo tệp.
     - Đề cử thiếu điểm seed thì giữ nguyên.
- **Mô hình cho tệp ngoài natvi = mô hình của FOLD của tệp theo harness** (`tep_bo(bo)[i][2]`). Đây là đúng fold mà mọi thành phần khác của harness đã dùng: ngưỡng, A1R oof, LoRA dày. Chọn cách này thay vì TB 5 fold vì các bộ dựng từ tệp natvi (điều kiện kênh, …) sẽ bị rò nếu dùng mô hình đã học trên chính fold của tệp nguồn.
  - Mô hình LR (nền vft4v, fold f) học lại tất định từ bảng đề cử + cấu hình đã chọn ở #601. Kiểm: điểm OOF natvi phải trùng `m1_diem_vft4v.pkl` (max |Δ| < 1e-9).
  - Ánh xạ phân vị dùng đúng F_r / Q_base của fold f trên natvi. Hai khung kề ±1 đổi theo luật `gop`. Tệp en không đổi.
- Luật cổng bộ thực tế (HUONG_NGOAI §2): không bộ nào tăng tệp thật > 1, không ô bắt nào tụt > 1 tệp. Báo kèm mọi ô kênh / sửa tay, và #430 / #480 như WG.
- (Số, ghi sau) M1R: natvi G1–G4 ✅. Bộ thực tế: vu oan vi 105 → 81, en 55 → 55, không bộ nào tăng. 4 ô bắt tụt > 1: tepdai_dev_vi thay −2, suatay_claude xoá −3, catlang_B xoá −5, xoakhop_mophong xoá −5 ⇒ **TRƯỢT**. Chi tiết ở `experts/P4/dem/N1212_GEM2_A.md` §M1R.
