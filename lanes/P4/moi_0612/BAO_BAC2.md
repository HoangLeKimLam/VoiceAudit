# BAO BAC2 — 7b GIẢ ĐỊNH khi dòng xoá ở mép thao tác ghép thật không bị tính sai

Luồng ĐO. Không dựng bản, không cổng, không đổi ngưỡng / bound / giải mã, không chọn gì từ kết quả. Ghi 06/12 23:25 (giờ máy), TRƯỚC khi tính bất kỳ số nào.

## Định nghĩa — chép nguyên văn CONTEXT #527 (06/12 23:37)

> **Mở BAC2 (agent Opus) — luồng ĐO, không dựng bản, không cổng; định nghĩa ghi TRƯỚC số.** Câu hỏi: dòng xoá sai của 7b phần lớn nằm ở mép đoạn GHÉP (MULCQG_DU: 57,0 mép ghép sót + 31,0 mép ghép đã bắt / 123,7 mỗi nền); với thao tác `ghep_thay` (thay lời) thì lời gốc ĐÃ bị xoá tại đúng chỗ đó, nên dòng «xoá» ở mép đoạn thay là mô tả đúng một nửa thao tác, nhưng `req_check` tính là fp_xoa. Đo giả định (không đổi thước, chỉ để Long cân nhắc hỏi P0): **V0** nguyên trạng; **V1** dòng xoá có tâm ≤ 0,5 s tính từ một mép của thao tác `ghep_thay` THẬT (nhãn) thì bỏ khỏi phép đếm (không tp, không fp); **V2** như V1 nhưng cho mọi thao tác ghép thật (thay + chèn) — chỉ là cận trên của «tách loại hoàn hảo»; **V3** = V1 + bỏ tệp kỹ (cách (ii) của BAC1); **V4** = V2 + bỏ tệp kỹ. Trên DU và MULCQG_DU, vi (b) không VSS + en, thước cuối A2X + A1R, TB 3 nền, bootstrap tệp 500 lần cho KTC 90 % và P(7b vi ≥ 0,65). Báo kèm: phân rã dòng xoá sai theo kiểu ghép (thay / chèn) × (thao tác sót / đã bắt) × bậc; chiều ngược lại (dòng ghép phủ mối xoá thật). Ngưỡng, bound, giải mã giữ nguyên; không chọn gì từ kết quả.

Phần giao việc thêm (nguyên văn ý): V0 phải khớp tuyệt đối số BAC1 / N1205 (7b vi 0,4739 và 0,5340; 7b en 0,6773). Mối xoá thật vẫn đếm như cũ; dòng xoá vừa trúng mối xoá thật vừa sát mép thay thì GIỮ là tp. V3 / V4 bỏ tệp kỹ đúng cách (ii) của BAC1: bỏ mọi tệp `*_ky`, giữ ngưỡng. Bootstrap lấy riêng tệp thật và tệp sửa, cùng mẫu cho hai bound; báo KTC 90 %, P(7b vi ≥ 0,65), P(7b en ≥ 0,65). Báo kèm (a) phân rã dòng xoá sai theo kiểu ghép gần nhất (thay / chèn / thao tác lane khác như `nen_cuc_bo`, `giong_cuc_bo` / không gần gì) × (thao tác đó sót hay đã bắt) × bậc (vụng / trung bình / kỹ / đa); (b) chiều ngược lại: số dòng GHÉP sai phủ lên mối xoá thật, và số mối xoá thật đang bắt mà cũng có dòng ghép phủ; (c) 7a, Req 10 / 11 phần P4 không đổi theo định nghĩa — chỉ in lại V0 để đối chiếu.

## Luật đếm chính xác (cài trong `experts/P4/n1206/bac2/bac2.py`)

- Records: đúng records thước cuối của BAC1 (`VA_i8du/experts/P4/cache/n1206_bac1/rec_{nen,mulcqg}_<s>.pkl`, `on_dinh.ghi_rec`, A2X + A1R, higher, tách xoá, 0,5 %; vi = natvi (b) không VSS, en = naten). Không tạo lại.
- Tâm dòng t = (start + end) / 2. «Sát mép» thao tác e: min(|t − e.start|, |t − e.end|) ≤ 0,5 s.
- Thao tác `ghep_thay` thật = edit dạng đoạn có `RC.edit_type(e) == "ghep"` và `op == "ghep_thay"` (sub `thay_that`); «mọi thao tác ghép» = `RC.edit_type(e) == "ghep"` (thay + chèn). Kể cả trong tệp `da_*`.
- V1 / V2: một dòng x bị bỏ khỏi `rows` của record khi và chỉ khi `RC.row_type(x) == "xoa"`, `RC.is_segment(x)`, KHÔNG có mối xoá thật e nào với `RC.seg_match(e, x, "xoa")`, và x sát mép một thao tác thuộc tập (V1: thay; V2: thay + chèn). Sau đó gọi nguyên `RC.contrib` / `RC.metrics`. Nhãn cuối của tệp (`final`) giữ nguyên ⇒ Req 1–4 không đổi; dòng bị bỏ không trúng mối xoá nào nên chỉ `fp_xoa` đổi (7a, Req 10 / 11 không đổi — kiểm bằng assert).
- V3 / V4: như V1 / V2 trên tập bỏ mọi tệp có `kind` kết thúc `_ky` (đúng `bac1.py`).
- Bootstrap: `bac1.boot` (rng seed 0, 500 lần, tệp thật / sửa lấy riêng, một ma trận trọng số dùng chung cho mọi bound × biến thể trong cùng tập tệp). Tập đủ (V0, V1, V2) và tập không kỹ (V0-không-kỹ, V3, V4) mỗi tập một lần gọi.
- (a) Phân rã: dòng xoá sai ở V0 (không `seg_match` mối xoá thật nào). Ứng viên «gần» = mọi edit dạng đoạn KHÔNG phải xoá (thay / chèn / `02_nen_cuc_bo` / `02_giong_cuc_bo` / giọng máy). Lấy edit có mép gần tâm nhất; nếu ≤ 0,5 s thì nhóm = loại edit đó; không thì «tệp thật» (expected 01) hoặc «không gần gì». Trạng thái: edit đó «đã bắt» nếu có dòng cùng loại (`row_type == edit_type`) `seg_match`; còn lại «sót». Bậc = `bac1.bac` của tệp. Kèm số đếm đúng kiểu D1S/D1P (mép ghép bất kỳ ≤ 0,5 s, sót / bắt / chỗ khác) để kiểm chéo với `cache/n1206_d1p_bao.md`.
- (b) Chiều ngược: dòng ghép sai = dòng `row_type == "ghep"` không `seg_match` thao tác ghép thật nào; «phủ» mối xoá thật e khi `RC.joint_dist(joint(e), dòng) ≤ 0,5` (báo thêm = 0, tức chứa hẳn mối). Mối xoá thật: đã bắt / sót × có dòng ghép (bất kỳ) phủ trong 0,5 s.
- (c) V0: `s5b.chi` (7a, 7b, 10P4, 11P4, 4) mỗi nền, TB 3 nền.

## Kiểm chéo bắt buộc
- V0 7b vi DU 0,4739 / MULCQG_DU 0,5340, en 0,6773; từng nền trùng `cache/n1126_gmh/{,mulcqg/}cuoi_A1R_<s>.json`.
- V0 không kỹ: 0,5373 / 0,5967, KTC trùng BAC1 ([0,501; 0,572] / [0,565; 0,630]).
- Đếm kiểu D1S trên MULCQG_DU / DU: 57,0 + 31,0 + 35,7 (2,7 tệp thật) / 22,3 + 27,0 + 6,7 (2,3) mỗi nền.

## Số đã thấy trước khi đặt
- Chỉ các số trong phần giao việc và CONTEXT #524 / #527: 7b vi 0,4739 / 0,5340; bỏ kỹ 0,5373 / 0,5967 [0,565; 0,630]; phân rã dòng xoá sai MULCQG_DU 123,7 = 57,0 + 31,0 + 35,7 (+ 2,7 tệp thật), DU 56,0 = 22,3 + 27,0 + 6,7 (+ 2,3). Chưa thấy số V1–V4 hay tách thay / chèn nào.

## Báo kèm (d) — thêm 23:32 (giờ máy) theo yêu cầu phiên chính, TRƯỚC khi có số của nó; mô tả, không dùng để chọn, không đổi V0–V4

- Câu hỏi: mối xoá thật ĐANG SÓT ở thước cuối (V0) có bao nhiêu mối mà cột xoá của bound (cột 1 của OOF bound) đã có đỉnh ≥ ngưỡng kênh xoá b1 của fold tệp đó trong ±0,5 s quanh mối (tức «rơi ở bước giải mã»)?
- Ngưỡng: đúng công thức `Ctx9.th("b1", {i: PB[i][:, 1].max()}, 0,005)` = phân vị 1 − 0,005 (`higher`) của đỉnh cột 1 trên tệp thật cùng ngôn ngữ ở các fold KHÁC (tệp thật = tệp `expected 01` trong records thước cuối, đã bỏ VSS như `ghi_rec`). Tính lại trực tiếp từ `VA_i8du/.tmp_v6/cache/boundary_oof_<bound>.pkl` (chỉ đọc), không dựng Ctx9. Kiểm: ngưỡng phải trùng `nm − margin` của các dòng xoá trong records (dòng do `rows03` sinh có nm = margin + ngưỡng cột của tệp). Lệch thì báo và bỏ bảng.
- Khung k có thời điểm (k + 0,5) × 0,02 s (như `detect.decode_file`); «trong ±0,5 s» = |thời điểm − joint| ≤ 0,5.
- Mối sót có đỉnh ≥ ngưỡng chia lý do theo thứ tự ưu tiên: (iii) tệp có `final` ≠ 03; (i) có dòng GHÉP với `joint_dist ≤ 0,5 s` (đổi loại); (ii) có dòng xoá cách mối 0,5–2 s (lệch / bị gộp); (iv) không rõ (gồm cả trần 2 dòng / khúc 16 s của `decode_file`, bước A1R / A2X bỏ dòng).
- Theo bound (DU, MULCQG_DU) × ngôn ngữ × bậc, TB / nền. Cận trên GIẢ ĐỊNH: mỗi mối loại này thêm một dòng xoá đúng (tp + 1, hr + 1, fp giữ nguyên) ⇒ 7b vi / en.

## Báo kèm (e) — thêm theo yêu cầu phiên chính, ghi 23:42 (giờ máy) TRƯỚC khi tính (mô tả, không cổng, không chọn gì; MULCQG_DU, vi, 3 nền)

- Nguồn (chỉ đọc, cây VA_i8du): records BAC1; `boundary_oof_gt_p4_w6b2m3{,mulcqg}_<s>_ns005.pkl`; z lưới `cache/n1205_luoimu/all.pkl` (4 giả thuyết, z[k] ở thời điểm k × hop như `cuc_bo.zloc`); Z0 theo fold lấy nguyên từ log dựng MULCQG_DU (`cache/n1205_i8du/luoi_du_dung.log`: {0: 4,25, 1: 4,25, 2: 4,2890625, 3: 4,25, 4: 3,939453125}), fold = `_m.fold` của tệp.
- Khung được lưới cộng: khung k có cột 1 của bound MULCQG_DU > cột 1 của bound DU (cùng nền). Gom các khung liền nhau thành một cụm; khung «d» của cụm = khung tăng nhiều nhất. Đỉnh z sinh ra cụm = (giả thuyết, chỉ số) có z lớn nhất trong [d × 0,02 − 0,5; d × 0,02 + 0,5] (đúng cửa sổ `cuc_bo.dung`).
- Dòng xoá «được lưới đẩy» = dòng có ít nhất một khung d (thời điểm (d + 0,5) × 0,02) nằm trong [start; end] của dòng; đỉnh sinh của dòng = đỉnh sinh của khung d gần tâm dòng nhất.
- Dòng «do lưới sinh» = dòng xoá SAI của MULCQG_DU mà bản ghi DU cùng nền, cùng tệp không có dòng xoá nào (đúng hay sai) có tâm cách ≤ 0,25 s. Báo kèm số dòng trong nhóm này có / không «được lưới đẩy».
- (e1) khoảng cách từ tâm dòng tới (a) mép ghép thật gần nhất (start / end của edit loại ghép), (b) mối xoá thật gần nhất (joint), (c) đỉnh z gần nhất vượt Z0 của fold (đỉnh = cực đại cục bộ `scipy.signal.find_peaks(z, height=Z0)` trên từng giả thuyết, gộp 4 giả thuyết); dải 0–0,1 / 0,1–0,25 / 0,25–0,5 / 0,5–1 / > 1 s / không có.
- (e2) «trùng» = đỉnh sinh của dòng cũng là đỉnh sinh của một dòng xoá khác cùng tệp (đúng hoặc sai) có tâm gần đỉnh hơn.
- (e3) nhóm «không gần gì, tệp không có mối xoá» (19,7 / nền ở bảng 3): khoảng cách từ đỉnh sinh của dòng tới mép ghép thật gần nhất (cùng dải); dòng không được lưới đẩy báo riêng.
- (e4) số GIẢ ĐỊNH (không phải bản dựng; dựng thật sẽ đổi ngưỡng vì đỉnh tệp thật đổi): mỗi đỉnh z chỉ sinh tối đa MỘT dòng — với mỗi đỉnh sinh, giữ dòng xoá có tâm gần đỉnh nhất; bỏ các dòng còn lại do cùng đỉnh đó đẩy VÀ không có ở DU (luật ±0,25 s ở trên). Rồi tính fp_xoa, tp_xoa, 7b vi MULCQG_DU ở V0, V1, V3 bằng đúng hàm của bac2 (TB 3 nền, không bootstrap).
