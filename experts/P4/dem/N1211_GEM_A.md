# N1211 GEM-A — kiểm toán + bước 0 PP3 / PP1 / PP2 (bản Gemini 11/12), xong 12/12 01:15

Cổng = CONTEXT #593 nguyên văn; bản + cách đo khoá trước số ở `lanes/P4/moi_0612/BAO_GEM_A.md`. Kiểm toán: `dem/N1211_GEM_KIEM.md`.
Mã: `experts/P4/n1211/gem/a/{kiem.py, dac.py, ga.py, gt.py, cham.py}`. Số: `n1211/gem/a/out/bang_{nenkiem,gemp3,gemp1,gemp2}.md`, `tran_*.log`, `kiem.json`.
Job (0 lỗi trừ `9j_a_01` lỗi KeyError rồi chạy lại `01b`): `9j_a_01b_kiem`, `02_dac`, `03_kiem_a1r`, `04_p3_cot`, `05_tai_lap`, `06_p3_chuoi`, `07_p1_cot`, `08_p1_chuoi`, `09_p1_cham`, `10_p3_cham`, `11_p2_chuoi`, `12_p2_cham`.
Cache mới: `cache/n1211_gema/` (kho gốc: `dac.pkl`, `gemp{1,3}x_<s>.pkl`, `rec_gemp{1,2,3}_<s>.pkl`, `pb_gemp1_<s>.pkl`, `gemp{1,2}/rec_*`); cây VA_i8du: oof `gemp{1,3}x_<s>`, bound `gt_p4_w6b2m3mulcqg_gemp{1,3}_<s>_ns005`, A1R `cache/giai_ma_hoc_w6b2m3mulcqg_gemp{1,3}_<s>_ns005.pkl`, `cache/n1211_gema/a1r_gemp2_<s>.pkl`.

## Tái lập nền
- A1R «nhanh» (`gt.py hoc`, chỉ biến thể `khong_ft` mà giải mã dùng) trùng A1R hiện hành trên bound nền vft4v: 34 863 đề cử, max |Δ dự đoán| = 0.
- Đường chấm của luồng (records trước LEN cây → `cham.py len` vi / en tiến trình riêng → `bang`): Δ = 0 mọi chỉ tiêu, cả 3 nền: vi 7a 0,8301 / 7b 0,5688 / 10P4 0,6609 / 11P4 0,8273 / tệp thật 13,7; en 0,8807 / 0,7094 / 0,8152 / 0,8692 / 17,3; P(Req 4 ≤ 3 %) vi 0,69, en 0,64.

## Kiểm toán (tóm tắt, đủ số ở N1211_GEM_KIEM.md)
- Q1: 537 mối xoá vi; bỏ sót ~277; ⅓ số bỏ sót không có đề cử tầng 1 trong ±0,5 s (lỗi tầng 1), ⅔ có đề cử và điểm LoRA w2v-BERT trung vị ở hạng 0,98 so điểm đề cử tệp thật (nửa số > p98) nhưng dưới ngưỡng cấp tệp.
- Q2: mốc xoá trong lặng gần như 0 (vi 2 / 537); 31–37 % mối xoá vi bắt được chỉ nhờ MULCQG / LEN (12–13 % chỉ nhờ LEN); cross-fade > 5 ms ≈ 28 % trong nhóm bắt vs ≈ 52 % trong nhóm sót.
- Q3: FP dòng xoá vi ~153, 66 % nằm ≤ 250 ms mép ghép thật, 29 % lơ lửng trong tệp 03; sai loại ghép → xoá 46–50, xoá → ghép 27–35; lệch mép ghép 55–60; trần 24 đề cử: 42 / 42 / 32 dòng A1R chọn sai trong khi đã có đề cử trúng cả hai mép (cận ≈ +0,025–0,029 Req 10 P4 vi). Mọi ghép OOF là copy-move cùng bản ghi.
- Q4: tệp thật vi bị báo 13 / 12 / 16 = ghép 3 / 3 / 6, xoá trước LEN 3 / 2 / 3, **LEN chỉ 1 / 1 / 1**, kênh 02 lane khác 6 / 6 / 6; en 18 / 16 / 18, LEN (cả giao) 3 / 3 / 3, lane khác 7 / 6 / 7. Không rút lặng / tệp > 2 phút trong OOF.
- Q5: ctx P0 chỉ có hs[0] XLS-R int8 (không 12 tầng); ngân sách lane 0,06 đo trên tệp 300 s; 3 seed LoRA xoá cùng thân w2v-BERT 2.0 + cùng vị trí LoRA (tầng 7–18, 8 lớp, r 16) nhưng đầu phi tuyến riêng.

## PP3 — LEN nội tuyến + nén đuôi lõm: **TRƯỢT**
| | nền (3 nền) | PP3 (3 nền) | Δ TB |
|---|---|---|---|
| vi tệp thật bị báo | 13 / 12 / 16 | 12 / 12 / 15 | −0,7 |
| vi Req 4 | 2,55 / 2,35 / 3,14 % | 2,35 / 2,35 / 2,94 % | P(≤ 3 %) 0,69 → 0,78 |
| vi 7a / 7b / 10P4 / 11P4 | 0,8301 / 0,5688 / 0,6609 / 0,8273 | 0,8240 / 0,5381 / 0,6453 / 0,8244 | −0,006 / **−0,031** / **−0,016** / −0,003 |
| en tệp thật bị báo | 18 / 16 / 18 | 16 / 13 / 16 | −2,3 |
| en Req 4 | 2,89 / 2,57 / 2,89 % | 2,57 / 2,09 / 2,57 % | P 0,64 → 0,86 |
| en 7a / 7b / 10P4 / 11P4 | 0,8807 / 0,7094 / 0,8152 / 0,8692 | 0,8689 / 0,7043 / 0,7676 / 0,8673 | −0,012 / −0,005 / **−0,048** / −0,002 |
Vế cổng: vi giảm ≥ 2 tệp/nền ✗ (−1 / 0 / −1); vi cả 3 nền < 2,80 % ✗ (2,94 %); vi P ≥ 0,85 ✗ (0,78); en ba vế Req 4 ✓; không tụt > 0,003: ✗ ở 7a / 7b / 10P4 cả hai ngôn ngữ. Ô kênh gốc: không chấm.
Cơ chế: τA (p95 logit tầng 1 trên mọi khung tệp thật) = −13,82 = sàn clip (cột tầng 1 gần như 0 ở > 95 % khung) ⇒ g(A) nén gần như mọi đỉnh tầng 1 về ≈ −10 — thông tin tầng 1 bị san phẳng; đỉnh còn lại do thành viên tại đề cử (τB 1,7–2,7) và mã codec (τC ≈ −0,4) quyết định. Bỏ LEN sau giải mã mất phần bắt chỉ-nhờ-LEN (en 10P4 −0,048). Giảm Req 4 en là do bớt báo, đổi lấy recall. Theo luật: đóng, không chỉnh β / τ.

## PP1 — router (L, M, R): **TRƯỢT (no-op)**
Bản khoá trước cho 0 đoạn đề cử ở cả 3 nền × 5 fold (`p1.log`: dao 0, chan 0, doi 0) ⇒ records trùng nền: 7b vi +0,0000, 10P4 vi +0,0000 (cần +0,012 / +0,010); tệp 01 +0 ✓; tệp chỉ-xoá bắt 244 / 244 / 249 → không đổi ✓.
Nguyên nhân (đo sau): cột ghép `fbgme3` là cột ĐỈNH MÉP (2 843 khung vi ≥ 0,85 τ_g, mọi chuỗi dài đúng 1 khung), không phải cột vùng; script Gemini giả định điểm ghép liên tục phủ cả đoạn (≥ 8 khung). Bản dịch đúng ý phải lấy đoạn = dòng ghép đã giải mã (cặp mép) — đó là bản MỚI, cần phiên chính khai cổng; không chạy lại ở đây.

## PP2 — A1R mục tiêu 500 ms + SSM / copy-move: **TRƯỢT**
Trần bước 0 (không phải cổng): có sẵn đề cử trúng cả hai mép cho 42 / 42 / 32 dòng ghép cổng vi mà A1R chọn sai.
| | nền | PP2 | Δ |
|---|---|---|---|
| vi 10P4 | 0,6609 | 0,6578 (0,6655 / 0,6510 / 0,6568) | **−0,0031** (cần +0,012) |
| vi 11P4 | 0,8273 | 0,8074 | **−0,0199** (cho phép −0,005) |
| vi 7a | 0,8301 | 0,8296 | −0,0005 |
| vi tệp thật | 13,7 | 13,7 | 0 ✓ |
| en 10P4 / 11P4 | 0,8152 / 0,8692 | 0,8085 / 0,8506 | −0,007 / −0,019 |
Nhãn trộn 0,65 · 1(500 ms) kéo mô hình khỏi IoU (11P4 rơi 0,02) mà không chọn đúng thêm mép (10P4 còn giảm): HGB hồi quy trên nhãn gần nhị phân, 4 đặc trưng SSM / copy-move trên MFCC không tách được 42 dòng trần. Đóng.

## Không qua bước 0 ⇒ không chấm G1–G4 riêng, không chạy bộ thực tế.
Dư địa duy nhất kiểm toán chỉ ra mà chưa ai lấy được: trần chọn mép A1R ≈ +0,025–0,029 Req 10 P4 vi (đề cử đúng đã có sẵn), và ~180 mối xoá vi có đỉnh + điểm w2v-BERT cao nhưng dưới ngưỡng cấp tệp.

## PP1b — router (L, M, R) trên dòng GHÉP đã giải mã (cổng CONTEXT #594 = PP1 #593): **TRƯỢT**
Bản (khoá ở `BAO_GEM_A.md` trước số): như PP1, đoạn = dòng ghép A2X + A1R của records nền trước LEN (cùng nền), đỉnh ghép = max logit cột ghép trong [i0 − 2, i1 + 2]; cột xoá mới → bound `gt_p4_w6b2m3mulcqg_gemp1b_<s>_ns005` → giải mã lại (ngưỡng tính lại) → A1R học lại → pb → LEN vi R1 / en R0. Job `9j_a_20_p1b_cot`, `9j_a_21_p1b_chuoi`, `9j_a_22_p1b_cham` (0 lỗi). Số: `n1211/gem/a/out/bang_gemp1b.md`, `cache/n1211_gema/p1b.log`.
Router hoạt động: 806–836 đoạn / nền, dập xoá 170–176, chuyển hướng 0–5.
| vế | nền | PP1b | |
|---|---|---|---|
| 7b vi ≥ +0,012 | 0,5696 / 0,5695 / 0,5675 | 0,5755 / 0,5720 / 0,5690 | **+0,0033** ✗ |
| 10P4 vi ≥ +0,010 | 0,6683 / 0,6539 / 0,6604 | 0,6691 / 0,6539 / 0,6597 | +0,0000 ✗ |
| tệp 01 vi ≤ nền + 0 | 13 / 12 / 16 | 13 / 12 / 16 | ✓ |
| tệp chỉ-xoá bắt giảm 0 (mỗi nền) | 244 / 244 / 249 | 245 / 244 / 248 | ✗ (−1 ở vft4vs2) |
7a / 11P4 vi và mọi số en không đổi. Hướng đúng (7b vi tăng cả 3 nền, P(Δ > 0) 1,00) nhưng chỉ ≈ ¼ cổng: dập xoá giả ở mép ghép chỉ gỡ được một phần nhỏ trong ~100 FP mép ghép / nền, và ngưỡng tính lại sau khi dập. Đóng.
