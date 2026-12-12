# BAO GEM_A — kiểm toán + bước 0 PP3 / PP1 / PP2 của bản Gemini (11/12 tối)

Ghi 11/12 ≈ 23:15, TRƯỚC mọi số thước cuối của PP1 / PP2 / PP3. Số đã thấy trước khi đặt: bảng nền (N1211_WG: vi 7a 0,8301 / 7b 0,5688 / 10P4 0,6609 / 11P4 0,8273 / tệp thật 13,7; en 0,8807 / 0,7094 / 0,8152 / 0,8692 / 17,3); kiểm toán nền vft4v (`n1211/gem/a/out/kiem.log`, không phải số của PP nào).

Cổng = nguyên văn CONTEXT #593, KHÔNG đổi. Tệp này chỉ khoá **bản** (tham số chính xác) và **cách đo** cho chỗ script Gemini giả định đầu vào. Mỗi PP đúng một bản; trượt ⇒ ghi, đóng, không chỉnh rồi chạy lại. Số nào ngoài các bản dưới đây là «độ nhạy, không đặt trước, không được chọn».

## Chung
- Nền: bound `gt_p4_w6b2m3mulcqg_<s>_ns005` (cột ghép `fbgme3_<s>`, cột xoá `h6w6b2m3mulcqg_<s>`, cây VA_i8du), A2X + A1R học lại trên bound của bản, f03 0,5 %, LEN sau giải mã (vi LEN7V-R1, en LEN2) như `n1210/chac/chac.py cham`, TB 3 nền vft4v / vft4vs1 / vft4vs2, bootstrap tệp 500 lần (`n1211/w/w.py bang_g`, seed 0). vi = natvi (b) không VSS; en = naten.
- A1R học lại bằng `n1211/gem/a/gt.py hoc` = `giai_ma_hoc.hoc` chỉ biến thể `khong_ft` (biến thể duy nhất giải mã dùng); kiểm tái lập: dự đoán trùng mô hình A1R hiện hành trên bound nền (max |Δ| < 1e-9) trước khi dùng.
- «tệp 01 bị báo» = tệp thật bị báo (k4) TB 3 nền, cùng ngôn ngữ của vế cổng (vi nếu cổng chỉ nói vi).
- Các chỉ tiêu tỉ lệ so theo TB 3 nền; «≤ nền + 0» về số tệp so theo TB 3 nền (báo kèm từng nền).

## PP3 — LEN nội tuyến + nén đuôi lõm (bản duy nhất)
Cột xoá mới (vi và en), mỗi nền s, mỗi tệp: logit = g(A; τA, 1,5) + g(B; τB, 2,0) + g(C; τC, 3,5), g = `concave_soft_clamp` của Gemini (u ≤ τ: u; trên: τ + β ln(1 + (u − τ)/β)).
- A = logit nền tầng 1 (vi `q06i8d_zw_<s>q` với tệp có đề cử H6, còn lại `q06i8d_<s>`), B = logit `h6w6b2m3` − A (thành viên a2z / x1x / x1g / LoRA w2v-BERT tại đỉnh), M = logit `h6w6b2m3mulcqg` − logit `h6w6b2m3` (MULCQG). Kiểm: A + B + M tái lập cột nền (max |Δp| ≤ 2e-3).
- C = M + 0,6 · LEN · w_speech. LEN: tệp có lưới (zg ≥ 10; vi cache LEN7V `n1209_len7/q_vi.pkl`, Viterbi trôi D 12; en `n1209_len2/q_en.pkl`, LEN2): λ* = `lam_sao`; nếu λ* > 1, các điểm đổi lưới = sự kiện `su_kien(vit(u, 0,99 λ*))` (xoá: t; ghép: cả hai mép), mỗi điểm cộng ln(λ*/θ_k) vào khung chứa nó; θ_k = ngưỡng LEN hiện hành (vi max, en q 0,995 λ* tệp thật fold khác). w_speech = exp(−khoảng cách tới khung hữu thanh / 0,25 s), hữu thanh = không lặng theo hàm lặng của Gemini (p85 − 22 dB, khung 20 ms).
- τ = p95 trên tệp thật (goc, không VSS) cùng ngôn ngữ, fold khác: τA mọi khung; τB, τC trên khung có thành phần ≠ 0.
- Không có LEN sau giải mã (đã nội tuyến). Bound `gt_p4_w6b2m3mulcqg_gemp3_<s>_ns005`.
- Cổng #593: Req 4 giảm ≥ 2 tệp thật / nền (đọc: ở mỗi nền, mỗi ngôn ngữ), cả 3 nền < 2,80 %, P(Req 4 ≤ 3 %) ≥ 0,85 (bootstrap), không chỉ tiêu nào (7a, 7b, Req 10 P4, ô kênh gốc) tụt > 0,003 / 1 tệp — vi và en. «Ô kênh gốc» = ô `dieukien_kenh:goc` của bộ thực tế; chỉ chấm nếu mọi vế natvi đã qua.

## PP1 — router (L, M, R) (bản duy nhất, chỉ vi; en = nền)
`goc/step0_pp1` giữ nguyên hằng số: γ_cao 1,35, α 3,5, β 1,2, quầng ±6 khung, p_đảo > 0,7 / < 0,3, ρ < 1,15, đoạn ≤ 25 khung; đoạn đề cử = logit cột ghép ≥ 0,85 τ_g (≥ 8 khung), τ_g = q 0,995 (higher) max logit cột ghép tệp thật fold khác; LR (C 1, 500 vòng) 6 đặc trưng học lại mỗi fold trên tệp 03 natvi (goc, không VSS) fold khác (ghép thật = 1, xoá thật ±5 khung = 0). Điểm = logit (cột ghép `fbgme3`, cột xoá `h6w6b2m3mulcqg`); cột xoá mới = sigmoid(logit đã định tuyến). φ_env = MFCC 1–12 chuẩn hoá trung bình / độ lệch từng tệp (không có cache tầng sớm XLS-R theo khung). Áp cho mọi tệp vi của OOF. Bound `gt_p4_w6b2m3mulcqg_gemp1_<s>_ns005`, A1R học lại, LEN vi R1 / en R0 như nền.
- Cổng #593: 7b vi ≥ +0,012, Req 10 P4 vi ≥ +0,010, tệp 01 bị báo (vi) ≤ nền + 0, tập con tệp vi chỉ có thao tác xoá: số tệp bắt được (≥ 1 mối xoá trúng) giảm 0 tệp (mỗi nền).

## PP2 — A1R mục tiêu 500 ms + SSM / copy-move (bản duy nhất)
- Bước 0 trần (đo trước, không phải cổng): mọi dòng ghép cổng (nhánh vùng / rộng / capdp / gán) có nhãn, trong ~24 đề cử: v3 / A1R hiện hành / tồn tại đề cử trúng cả hai mép ≤ 500 ms (`gt.py tran`).
- Bản: A1R học lại trên bound NỀN với nhãn y = 0,35 IoU + 0,65 · 1(cả hai mép ≤ 0,5 s) và 4 đặc trưng `compute_ssm_and_copymove_features` của Gemini nối vào mỗi đề cử (env = MFCC 1–12 CMVN tệp; prosody = [log F0 yin, MFCC 1–4] CMVN tệp — không có formant; khối 200 ms). HGB giữ cấu hình A1R (31 lá / min 20 / 300 vòng / lr 0,05). Records A2X + A1R mới, LEN như nền.
- Cổng #593: Req 10 P4 vi ≥ +0,012, Req 11 P4 vi tụt ≤ 0,005, tệp 01 (vi) +0.

## Sau bước 0
PP nào QUA ⇒ G1–G4 (`HUONG_NGOAI_1112.md` §2) trên đúng records đó; qua nữa ⇒ bộ thực tế `n1210/chac/tt_cur.py` (cổng HUONG_NGOAI §2: không bộ nào tăng tệp thật > 1, không ô bắt nào tụt > 1 tệp).

## Kết quả (ghi 12/12 ≈ 02:50, sau số; cổng không đổi) — chi tiết `experts/P4/dem/N1211_GEM_A.md`
- Tái lập nền qua đường chấm của luồng: Δ = 0 mọi chỉ tiêu (`n1211/gem/a/out/bang_nenkiem.md`); A1R nhanh trùng A1R hiện hành (max |Δ| 0).
- PP3: TRƯỢT (vi Req 4 13/12/16 → 12/12/15; 7b vi −0,031, 10P4 vi −0,016; en 10P4 −0,048).
- PP1: TRƯỢT — bản khoá ở trên là no-op (0 đoạn đề cử: cột ghép `fbgme3` là đỉnh 1 khung, mọi chuỗi ≥ 0,85 τ_g dài đúng 1 khung < 8). Số = nền.
- PP2: TRƯỢT (10P4 vi −0,003, 11P4 vi −0,020).
Không PP nào qua ⇒ không chấm G1–G4 riêng / bộ thực tế.

## PP1b (cổng khoá CONTEXT #594, ghi 12/12 ≈ 03:40 TRƯỚC số PP1b)
Bản: y hệt PP1 (hằng số, LR khớp trong fold, MFCC 1–12 CMVN tệp, τ_g) trừ đoạn đề cử = dòng GHÉP (`via ranh_gioi_ghep`, đoạn) đã giải mã A2X + A1R của records nền trước LEN (`VA_i8du n1206_bac1/rec_mulcqg_<s>`, cùng nền s); [i0, i1] = khung của start / end; đỉnh ghép = max logit cột ghép trong [i0 − 2, i1 + 2] (dòng ghép là cặp đỉnh mép). Chỉ tệp natvi (b) (có records); tệp vi khác (VSS) giữ cột nền. Giảm logit xoá ±6 khung (±120 ms) quanh hai mép khi đỉnh ≥ τ_g, p > 0,7, ρ > 1,35; chuyển hướng khi p < 0,3, ρ < 1,15, ≤ 25 khung. Cột xoá mới → bound `gt_p4_w6b2m3mulcqg_gemp1b_<s>_ns005` → giải mã lại (ngưỡng tính lại) → A1R học lại → pb → LEN vi R1 / en R0 → bảng. Cổng = PP1 #593.
- PP1b (12/12 03:11): TRƯỢT — 7b vi +0,0033 (cần +0,012), 10P4 vi +0,0000, tệp 01 +0 ✓, tệp chỉ-xoá 244/244/249 → 245/244/248 ✗.
