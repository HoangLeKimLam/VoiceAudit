# BAO GEM_B — bước 0 PP4 / PP8 / PP6 của bản Gemini (11/12 tối)

Ghi lúc 11/12 ~23:30, TRƯỚC mọi số của PP4 / PP6 / PP8. Số đã thấy trước khi đặt: không (chỉ đếm tập: 1 380 tệp natvi (b) có thao tác P4, 976 có lưới zg ≥ 8 ⇒ 404 tệp không lưới; 438 bản rút lặng vi).

Cổng = nguyên văn CONTEXT #593 (KHÔNG đổi). Tệp này chỉ khoá CÁCH ĐO (diễn giải) cho phần script Gemini giả định đầu vào.

## Chung
- Tập: natvi (b) = `v6natvi`, cfg `goc`, nguồn ≠ vss: 521 tệp thật + 2 659 tệp sửa. Fold = fold người của kho (`items_nat()['fold']`).
- **Tệp không lưới**: tệp có thao tác P4 (`03_ghep_giong_that`) mà max zg qua 5 giả thuyết lưới (cache VETO1 `cache/n1206_veto1/vi2_s*of3.pkl`, cùng 5 giả thuyết của `n1206_luoimuk`) < 8 (`CO_LUOI` của VETO1 / VETOF). Con số «1 749 / 2 543» không tìm thấy định nghĩa gốc trong CONTEXT / dem; mọi thao tác P4 chỉ nằm trên tệp có thao tác P4 nên tập thao tác dùng ở đây là đủ.
- **Rút lặng 01**: `cache/n1120_b2/rl.json`, `vi = True` (438 bản; công thức B2: rút 40–60 % một khoảng lặng ≥ 0,25 s; fold = fold tệp gốc).
- Mọi mô hình học trong fold ≠ k, chấm fold k. Không chạm tập chỉ-đánh-giá.

## PP4 — vế AUC (≥ 0,76)
- 24 đặc trưng đúng công thức `step0_pp4_micro_dsp_16k.py` (LPC hai phía bậc 16, cửa sổ 320, bước 32, dự báo 64 mẫu; trượt pha STFT 128 / 256; gãy đuôi vang; z vành khuyên ±8 khung / đệm 2). Vector hoá, kiểm khớp số với bản gốc trên tệp thử.
- Mẫu: dương = mối xoá (`cat_bo`) → max đặc trưng trên khung [giữa − 2, giữa + 2]. Âm = mỗi tệp thật và mỗi bản rút lặng: 20 khung linspace như script; bản rút lặng thêm 1 mẫu tại điểm cắt `tc`.
- **Diễn giải (khoá trước số):** mẫu âm cũng lấy max trên [i − 2, i + 2] như mẫu dương (script gốc lấy 1 khung cho âm, 5 khung cho dương ⇒ thổi AUC). Bản đối xứng = SỐ CỔNG. Bản nguyên văn (âm 1 khung) chỉ báo kèm, không được chọn.
- Học: HGB max_depth 4, max_iter 200, random_state 42; học trên mọi mối xoá fold ≠ k (cả có lưới). Chấm fold k: dương = mối xoá trong tệp không lưới; âm = mẫu âm fold k. AUC gộp 5 fold.
- Qua vế AUC ⇒ mới khai cách ghép vào cột xoá (khai ở đây TRƯỚC khi chạy thước), cổng 7b vi ≥ +0,012, tệp 01 ≤ nền + 1.

## PP8 — bắt ròng ≥ 15 thao tác trên tập không lưới, tệp 01 +0
- Đúng `step0_pp8_hf_phoneme_residual.py`: 6 dải log-công-suất 5,0–7,9 kHz (cửa sổ 512, bước 320), mức nền 0,3–3,5 kHz, mặt nạ SNR > 15 dB trên p10; Ridge α 10 trên khung có mặt nạ của tệp THẬT fold ≠ k; nhảy = ‖TB r trái 25 khung − TB r phải 25 khung‖ (≥ 5 khung có mặt nạ mỗi phía).
- **Diễn giải:** «XLS-R tầng 12» = khung XLS-R P0 có sẵn của kho (`data_labels/realistic_v4/xlsr_frames`, 64 chiều, 20 ms) — kho không lưu tầng 12 thô.
- Ngưỡng = phân vị 0,995 của max-nhảy trên tệp thật (gộp 5 fold, như script). Thao tác bị PP8 bắt = có ít nhất 1 mép (ghép: start / end; xoá: joint) có max nhảy trong ±5 khung ≥ ngưỡng.
- **Ròng** = thao tác PP8 bắt mà nền KHÔNG bắt (nền = records thước cuối `cache/n1210_chac/rec_vi_f5_R1_<s>.pkl`; «nền bắt» = `RC.edge_ok` với một dòng cùng loại, như Req 10). Tính theo từng nền, lấy TB 3 nền.
- **Tệp 01 +0** = số tệp thật có max nhảy ≥ ngưỡng mà nền CHƯA báo, phải = 0 ở cả 3 nền.
- QUA khi TB ròng ≥ 15 VÀ tệp 01 +0 ở cả 3 nền.

## PP6 — vế AUC đầu B (≥ 0,78)
- Điểm: (a) dương = mối xoá `cat_bo` của tệp P4 (mọi tệp, có hay không lưới) NẰM TRONG KHOẢNG NGHỈ: log_e khung 20 ms tại mối < `thr_e` của chính script (p85 − 2,0); (b) âm «01 rút lặng» = điểm cắt `tc` của 438 bản rút lặng vi; (c) âm «01 nghỉ tự nhiên» = tâm ≤ 3 khoảng lặng (hàm `khoang_lang` của B2, chọn bằng rng md5 theo id) trên mỗi tệp thật.
- Đặc trưng: 16 đặc trưng ngữ điệu đúng `anchor_speech_islands_features` + **Δ w2v-BERT 2.0 tầng 12** (TB khung S_R − TB khung S_L, 1 024 chiều) + `spk_cos` = cos(TB tầng 16 trên S_L, S_R) (**diễn giải**: script để `spk_emb` tuỳ chọn; dùng tầng 16 thay ECAPA). w2v-BERT chạy cả tệp, fp16, chỉ lưu vector tại điểm.
- HGB max_depth 4, max_iter 200, random_state 42, fold người. SỐ CỔNG = AUC (a) vs (b) trên xác suất ngoài fold. Báo kèm (không chọn): AUC gộp (a) vs (b)+(c); bản chỉ 16 đặc trưng.
- Qua vế AUC ⇒ khai cách nhân vào cột xoá trước khi chạy thước; cổng 7b vi ≥ +0,012.

## Trượt ⇒ đóng, không chỉnh rồi chạy lại.
