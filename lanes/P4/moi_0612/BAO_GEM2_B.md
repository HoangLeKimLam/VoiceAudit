# BAO GEM2-B — câu hỏi 2, 5 + bước 0 M2 (A1R xếp hạng nhóm) và M5 (phân định ghép–xoá copy-move), Gemini vòng 2

Ghi 12/12 ≈ 10:35, TRƯỚC mọi số của câu 2, câu 5, M2, M5. Cổng = nguyên văn CONTEXT #600, KHÔNG đổi. Tệp này chỉ khoá **bản**, **cách đo** và mọi chỗ phải diễn giải vì script Gemini (`experts/P4/n1212/gem2/goc/step0_v2_m{2,5}_*.py`) giả định đầu vào. Mỗi M đúng một bản; trượt ⇒ ghi, đóng, không chỉnh rồi chạy lại. Số ngoài các bản dưới đây là «độ nhạy, không đặt trước, không được chọn».

Số đã thấy trước khi đặt: bảng nền W45 (`dem/N1211_WG.md`: vi 7a 0,8357 / 7b 0,5691 / 10P4 0,6746 / 11P4 0,8364 / tệp thật 13,7; en 0,8806 / 0,7094 / 0,8135 / 0,8675 / 17,3); kiểm toán GEM-A (`dem/N1211_GEM_KIEM.md`, trần A1R 42 / 42 / 32 dòng trên nền MULCQG trước W4); không có số nào của M2 / M5 / câu 2 / câu 5.

## Chung
- **Nền = nền hiện hành (#599):** vi = records W4 (bound `gt_p4_w6b2m3mulcqgw4_<s>_ns005`, A2X + A1R bound W4, LEN7V-R1: `cache/n1211_w/rec_vi_w4_R1_<s>.pkl`) + MK1 sau LEN (G6 `cache/n1118_vong/ft8/day_ft_g6_tatca.pkl`, (W, m) theo fold {0: (2, 4), 1: (3, 2), 2: (2, 2), 3: (2, 4), 4: (2, 4)} như `n1211/wg/wg.py`); en = records W4 (`rec_en_w4_R0_<s>.pkl`). Tên ngắn trong báo cáo: «W45».
- **Tái lập trước khi đo:** dựng lại W45 từ records W4 + MK1 phải khớp `N1211_WG.md` (10P4 vi 0,6746, 11P4 vi 0,8364, 7b vi 0,5691, tệp thật vi 13,7, en như bảng). Với M2 thêm kiểm chuỗi: chạy chính đường mã M2 (vá `de_cu` + bọc mô hình) nhưng bọc = A1R W4 hiện hành ⇒ records phải trùng `rec_w4_<s>` (cây) từng dòng.
- Thước: `n1210/chac/chac.py` `vec` / `chi` (hàm P0 `req_check`), TB 3 nền vft4v / vft4vs1 / vft4vs2; vi = natvi (b) không VSS; en = naten. G1–G4: `n1211/w/w.py bang_g` (bootstrap tệp 500, seed 0), so với W45. LEN thêm bằng `chac.cham` (vi R1 QTH 1,0, en R0) như `w4b.cham`.
- «tệp 01» = tệp thật vi bị báo (k4); «= +0» đọc: TB 3 nền không tăng VÀ không nền nào tăng.
- Học: chỉ tệp natvi / naten không nguồn VSS của các fold khác (fold người nói của `items_nat`). Không chạm bộ thực tế / lockbox / VSS / `p4_dieukien*` / sửa tay khi học.

## Câu hỏi 2 (rẻ, OOF natvi, mô tả — không phải cổng)
(a) **copy-paste hay cut-move.** Mọi thao tác ghép natvi không VSS trong records (meta `donor_where`; báo phân bố `cung_ban_ghi` / `ban_ghi_khac`). Với mỗi thao tác ghép (đoạn [start, end] nhãn), tính `compute_copy_move_twin_corr` NGUYÊN VĂN của Gemini trên wav gốc (`items_nat()[id]["wav"]`, 16 kHz). Phân phối không (null): cùng hàm trên một đoạn cùng độ dài đặt ngẫu nhiên (rng seed 0) trong một tệp thật natvi không VSS (mỗi thao tác một đoạn null; tệp thật chọn ngẫu nhiên, đủ dài). «Có bản sao» ⇔ corr(thao tác) > q99 của null. **Luật quyết cm_twin cho M5 (khoá tại đây):** tỉ lệ thao tác «có bản sao» > 50 % ⇒ copy-paste đa số ⇒ M5 BẬT cm_twin; ngược lại TẮT. Báo kèm AUC(thao tác vs null) và các ngưỡng 30 / 70 %.
(b) **Trên dòng A1R chọn sai:** dòng ghép vi không VSS thuộc nhánh cổng A1R (vung / rong / capdp / gan), có nhãn (giao thao tác ghép), bound W4, mô hình A1R W4 OOF; «sai» = đề cử A1R chọn không trúng cả hai mép ≤ 500 ms trong khi có ≥ 1 đề cử trúng. «Ứng viên trúng» = đề cử trúng có dự đoán A1R cao nhất. Báo theo nền: số dòng; tỉ lệ ứng viên trúng > ứng viên A1R chọn ở `g6_box_fit`, `xoa_min_both_edges`, min(`mul_at_s`, `mul_at_e`) (định nghĩa = hàm Gemini của M2). Chỉ để đọc; không chọn tham số.

## Câu hỏi 5 (đính chính: «3 / 3 / 6» là 3 nền, không phải seed 3)
Trên W45 (records W4 sau LEN, trước MK1 — MK1 chỉ dời mép, không đổi tệp bị báo; kiểm lại bằng số), mỗi nền: tệp thật vi bị báo mà mọi dòng sống là dòng ghép có trước LEN («chỉ do cột ghép», cùng luật phân nguồn của GEM-A `kiem.py`). Báo: danh sách theo nền, fold mỗi tệp, tệp nào chỉ bị báo ở vft4vs2. Phân rã tại khung đỉnh của dòng ghép bị báo (argmax cột ghép W4 trong [start, end]): logit nền `<s>h` (FT-4v của nền), cộng của từng thành viên gộp muộn wh (Whisper) / zf (Zipformer) / w2b (LoRA w2v ghép của nền) theo đúng `thanh_vien.he_so` (cộng tuyến tính nên tách từng thành viên = hệ số của thành viên đó), giá trị sau MEPD (= cột W4 thật), ngưỡng ghép fold (logit). «Thành phần bắn đỉnh» = thành phần mà bỏ nó đi thì đỉnh rơi dưới ngưỡng (có thể nhiều; không có ⇒ «nền tự vượt»). Mô tả, không phải cổng.

## M2 — A1R xếp hạng nhóm (bản duy nhất)
- **Thứ tự: THAY A1R** cho dòng ghép **vi** trong nhánh cổng A1R (vung / rong / capdp / gan), trong giải mã A2X của bound W4; dự đoán A1R W4 hiện hành (`pred_iou_base`) là MỘT đặc trưng của bộ xếp hạng. en và dòng ngoài cổng giữ A1R W4. Sau đó LEN (như nền) rồi MK1 (G6, (W, m) theo fold cố định như W45) — MK1 vẫn chạy sau.
- Nhóm = một dòng ghép; ứng viên = `GH.de_cu` (≈ 24). u = IoU · exp(−max(|Δs|, |Δe|) / 0,5) với thao tác ghép giao lớn nhất (như A1R `hang`). Đặc trưng = 31 đặc trưng A1R (`f_*`) + `pred_iou_base` + 9 đặc trưng ghim biên của Gemini (`extract_boundary_signal_features` nguyên văn): G6 = `day_ft_g6_tatca` (logit 20 ms), xoa = cột 1 của bound (xác suất), mulcqg = logit(cột xoá `h6w6b2m3mulcqg_<s>`) − logit(cột xoá `h6w6b2m3_<s>`) (phần MULCQG cộng vào). + đặc trưng tương đối x − max_nhóm(x) cho `pred_iou_base`, `g6_*`, `xoa_*`, `mul_*` (nhóm lúc học = mọi đề cử của dòng; lúc giải mã = tập đề cử còn lại sau lọc chồng của `chon`).
- Học (mỗi nền s, mỗi fold k): dòng ghép vi natvi không VSS có nhãn của fold ≠ k (mọi nhánh, như A1R học mọi dòng có nhãn). Cặp: top-3 theo u vs mọi đề cử khác với u_i − u_j ≥ 0,05, cả hai chiều, trọng số |Δu|; `HistGradientBoostingClassifier(max_depth 4, max_iter 150, l2 2,0, random_state 42)`; điểm = Borda (xác suất thắng TB trong nhóm) — nguyên văn Gemini.
- **`pred_iou_base` không rò:** hàng học thuộc fold j ≠ k lấy dự đoán A1R học lồng (cùng công thức A1R `GH.HGB_KW`, cùng dữ liệu A1R — vi + en, mọi nguồn như A1R hiện hành — bỏ fold k và j); hàng giải mã fold k lấy A1R W4 `oof[k]` hiện hành.
- **Cổng #600 (đọc):** (i) gỡ ròng ≥ +16 dòng trúng ≤ 500 ms / nền = Δ tử số Req 10 P4 vi (k10) TB 3 nền ≥ +16 **và** Δ 10P4 vi TB ≥ +0,0115 (thước cuối sau LEN + MK1); (ii) Δ 11P4 vi TB ≥ −0,004; (iii) tệp 01 = +0. Báo kèm (không phải cổng) proxy của script Gemini (số nhóm trúng trên dòng cổng trước LEN / MK1).
- Diễn giải: Gemini lọc `lang == vi`; ta không học trên VSS dù A1R hiện hành có (A1R hiện hành vẫn là đặc trưng — thừa kế nền). G6 có hàng VSS trong bảng học (#595, câu hỏi mở) — thừa kế nền W45.

## M5 — phân định ghép–xoá copy-move (bản duy nhất; cm_twin theo luật câu 2a)
- Áp trên records vi W45 cuối (sau LEN + MK1); en = nền. «Dòng ghép đã giải mã» = mọi dòng sống `row_type == ghep`, đoạn (kể cả dòng LEN thêm); «dòng xoá» = mọi dòng sống `row_type == xoa`, đoạn; t = tâm dòng.
- `is_tp_ghep` / `is_tp_xoa` = dòng trúng một thao tác cùng loại theo `req_check.seg_match` (định nghĩa TP của 7a / 7b P0).
- 8 đặc trưng `extract_ghep_island_features` nguyên văn: score_ghep = max cột ghép bound W4 (xác suất) trong [i0 − 2, i1 + 2] (dòng LEN: cùng công thức); dur; G6 mean / min lõi / area; xoa (cột 1 bound, xác suất) edge_min / edge_sym; cm_twin (hàm Gemini, wav gốc) hoặc 0 nếu TẮT.
- LR (C 0,5, StandardScaler) học trong fold trên dòng ghép của tệp vi (thật + sửa) fold khác, mỗi nền. τ_hi fold k = max(0,85; q0,98 p của dòng ghép SAI fold khác) — nguyên văn. Dập dòng xoá fold k có tâm cách mép (start hoặc end) của một dòng ghép fold k có p ≥ τ_hi ≤ 0,25 s. Dập = bỏ dòng (như W3 `bo`), `final` giữ nguyên.
- Nhánh «cứu chiều ngược xoá → ghép» chỉ có trong văn bản §2, KHÔNG có trong script ⇒ không làm.
- **Cổng #600 (đọc):** 7b vi TB Δ ≥ +0,015; 10P4 vi TB Δ ≥ +0,000; FP dập / TP dập = TB 3 nền của sup_fp / max(1, sup_tp) ≥ 6,0 (như script); «tệp thuần xoá bị rớt» = tệp vi có thao tác P4 đoạn và mọi thao tác đều là xoá, trước có ≥ 1 dòng xoá TP, sau dập còn 0 — max theo nền ≤ 1 («toàn OOF»: lấy max nền như script); tệp 01 = +0.

## Sau bước 0
M nào QUA ⇒ G1–G4 (#581, `bang_g` so W45; G2: M2 10P4 vi ≥ 0,6709, M5 7b vi ≥ 0,5788) ⇒ bộ thực tế (HUONG_NGOAI §2: không bộ nào tăng tệp thật > 1, không ô bắt nào tụt > 1 tệp). Trượt ⇒ đóng.

## Quyết cm_twin cho M5 (ghi 12/12 ≈ 10:40, sau số câu 2a, TRƯỚC mọi số M5; theo luật đã khoá ở trên)
Câu 2a: 907 / 907 thao tác ghép natvi không VSS `donor_where = cung_ban_ghi`; tỉ lệ «có bản sao» (cm_twin > q99 null 0,954) = 0,011; AUC thao tác vs null 0,505 ⇒ KHÔNG phải copy-paste đa số (bản sao không còn trong tệp, hoặc lấy từ phần bản ghi ngoài đoạn cắt) ⇒ **M5 chạy với cm_twin TẮT** (đặc trưng thứ 8 = 0). Không chạy bản BẬT.

## Kết quả (ghi 12/12 11:05, sau số; cổng không đổi). Chi tiết ở `experts/P4/dem/N1212_GEM2_B.md`
- Tái lập W45: khớp (`n1212/gem2/b/out/nen.md`). Kiểm đường mã M2 bằng A1R W4: 0 tệp khác `rec_w4`.
- **M2: TRƯỢT.** Δk10 = +3,0 dòng / nền (+5 / +4 / +0; cổng cần ≥ +16) ✗. 10P4 vi +0,0022 ✗. 11P4 vi +0,0081 ✓. Tệp 01: +0 ✓.
- **M5 (cm_twin TẮT): TRƯỢT.** 7b vi −0,0002 ✗. 10P4 vi −0,0010 ✗. Tỉ số FP dập / TP dập 2,17 ✗. Tệp thuần xoá rớt 1 / 1 / 2 ✗. Tệp 01: +0 ✓.
- Không M nào qua ⇒ không chạy G1–G4 riêng, không chạy bộ thực tế.
