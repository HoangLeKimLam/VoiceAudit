# N1211 GEM_B — bước 0 PP4 / PP8 / PP6 (bản Gemini, CONTEXT #593)

Cổng = nguyên văn #593 (không đổi). Cách đo (diễn giải) khoá TRƯỚC số ở `lanes/P4/moi_0612/BAO_GEM_B.md` (11/12 ~23:00).
Mã: `experts/P4/n1211/gem/b/gemb.py` (gọi thẳng hàm trong `gem/goc/step0_pp{4,6,8}_*.py`; chỉ LPC hai phía được vector hoá, kiểm khớp bản gốc max |Δ| 1,1e-5). Số: `experts/P4/n1211/gem/b/out/{pp4,pp8,pp6}.json`. Cache: `experts/P4/cache/n1211_gemb/` (24 đặc trưng PP4 cho 1 486 tệp; điểm PP6).
Job: `9j_b_01_pp4_s0`, `9j_b_02_pp8_pp4_s1`, `9j_b_03_pp4_auc` (rc 0); `9j_b_04_pp6` (rc 1: `items_nat` ghi đè HF_HOME trước khi nạp w2v-BERT — lỗi nạp, chưa có số) → `9j_b_04b_pp6` (rc 0, GPU 1, VRAM đỉnh 1,55 GB, 12 phút).

## Kết luận

| PP | vế | cổng | số | kết quả |
|---|---|---|---|---|
| PP4 DSP vi mô | AUC mối xoá không lưới | ≥ 0,76 | **0,715** (fold 0,69–0,76) | **TRƯỢT ⇒ đóng**, không ghép vào 7b |
| PP8 dư cao tần | bắt ròng thao tác trên tập không lưới | ≥ 15 | **0** (PP8 bắt 1 / 421 thao tác, cả 3 nền đã bắt) | **TRƯỢT** |
| PP8 | tệp 01 thêm | +0 | **+3** ở cả 3 nền | **TRƯỢT** |
| PP6 đầu B | AUC xoá trong nghỉ vs rút lặng | ≥ 0,78 | **0,632** (CI bootstrap 95 % [0,44; 0,78], P(≥ 0,78) 0,02; chỉ 14 điểm dương) | **TRƯỢT ⇒ đóng**, không nhân vào cột xoá |

## Tập dùng chung
- natvi (b): `v6natvi`, cfg goc, không VSS: 521 tệp thật + 2 659 tệp sửa; 1 380 tệp có thao tác P4 (1 444 thao tác).
- «Không lưới» = tệp có thao tác P4 với max zg (5 giả thuyết, cache VETO1) < 8: **404 tệp, 421 thao tác, 151 mối xoá**. Con số «1 749 / 2 543» không tìm được định nghĩa gốc (chỉ có trong thư nháp P0 và đề Gemini); tệp 02 không có thao tác P4 nên không đổi kết luận về số thao tác.
- Rút lặng 01: 438 bản vi của B2 (`cache/n1120_b2/rl.json`).

## PP4 — 24 đặc trưng DSP vi mô (`out/pp4.json`)
Học HGB (depth 4, 200 vòng) trên mọi mối xoá fold ≠ k (cả có lưới) vs mẫu âm (20 khung / tệp thật và bản rút lặng + điểm cắt rút lặng); chấm fold k.

| bản | AUC cổng | vs khung tệp thật | vs khung rút lặng | vs ĐIỂM CẮT rút lặng | mối xoá có lưới vs âm |
|---|---|---|---|---|---|
| **đối xứng (số cổng)** | **0,715** | 0,722 | 0,719 | **0,457** | 0,670 |
| nguyên văn script (âm 1 khung, dương max 5 khung) — chỉ báo kèm | 0,983 | 0,993 | 0,993 | 0,538 | 0,983 |

- Số 0,98 của script gốc là do lệch cách lấy mẫu: dương lấy max 5 khung, âm 1 khung. Đặc trưng nào cũng tăng khi lấy max, nên mô hình học được «max hay 1 khung» chứ không học được mối nối. Lấy max cho cả hai phía thì còn 0,715.
- Đáng chú ý nhất: **trên điểm cắt rút lặng 01, AUC chỉ 0,46–0,54**. Bộ DSP vi mô thấy vết cắt trong lặng y như mối xoá. Đây đúng là lỗi cấu trúc §4.6 mà PP4 hứa vượt qua.
- Gần với «dải 8 kHz» đã đóng (#408) ở đâu: nhóm trượt pha dải 4,5–7,8 kHz và gãy đuôi vang đều đo gián đoạn năng lượng / pha tức thời. Khác ở chỗ PP4 dùng LPC hai phía + chuẩn hoá vành khuyên, không dùng dải trống. Kết quả cùng hướng: tín hiệu gián đoạn không tách được mối xoá khỏi cắt lặng lành tính.

## PP8 — dư cao tần bù ngữ âm (`out/pp8.json`)
Ridge α 10 trên khung XLS-R P0 (64 chiều; kho không lưu tầng 12 thô) + mức nền, fit trên tệp thật fold ≠ k; nhảy 2 phía ±25 khung; ngưỡng = q0,995 max-nhảy trên tệp thật.
- Ngưỡng 80,1. Do 3 tệp thật vượt: `v6nat_nen_toan_cuc_0175`, `v6nat_nguyen_ban_0373`, `v6nat_nguyen_ban_0419`. Không tệp nào trong 3 tệp này đã bị nền báo ⇒ **tệp 01 +3** ở cả 3 nền.
- Thao tác không lưới: 421 (691 mép). PP8 bắt 1 thao tác (2 mép), và nền đã bắt thao tác này ở cả 3 nền ⇒ **ròng 0**. Nền tự bắt 218–225 / 421 thao tác trên tập này.
- Khác với «dải 8 kHz» (#408): PP8 trừ dự báo ngữ âm rồi mới đo nhảy bậc, chứ không đo năng lượng tức thời ở dải trống. Nhưng kết quả cùng chiều: đuôi phân bố trên tệp thật (khử ồn cả tệp, nguồn nhiều codec) cao hơn hẳn mọi mép sửa.

## PP6 — đầu B (`out/pp6.json`)
Điểm: 03 xoá TRONG khoảng nghỉ (log_e tại mối < p85 − 2,0 của chính script) **14 / 537 mối xoá P4**; 438 điểm cắt rút lặng; 786 tâm khoảng nghỉ tự nhiên (≤ 3 / tệp thật). Đặc trưng: 16 ngữ điệu + Δ w2v-BERT 2.0 tầng 12 (S_R − S_L, 1 024 chiều) + cos tầng 16.

| bản | xoá trong nghỉ vs rút lặng (CỔNG) | tất cả | vs nghỉ tự nhiên |
|---|---|---|---|
| **16 + w2v-BERT (số cổng)** | **0,632** | 0,684 | 0,713 |
| chỉ 16 đặc trưng (báo kèm, không chọn) | 0,509 | 0,596 | 0,644 |

- 16 đặc trưng ngữ điệu một mình không phân biệt được xoá với rút lặng (0,51). Phần lên được 0,63 đến từ vector w2v-BERT.
- Theo định nghĩa khoảng nghỉ của script, chỉ 14 / 537 mối xoá vi nằm trong khoảng nghỉ (mức năng lượng tại mối thấp hơn đỉnh 20 dB). Vậy tập «xoá trong nghỉ» mà PP6 nhắm tới rất nhỏ. Mối xoá của natvi chủ yếu nằm giữa tiếng nói, nên dù vế AUC có qua thì trần lãi 7b cũng nhỏ.
- Cổng tính trên 14 điểm dương nên nhiễu lớn. Nhưng cận trên CI 0,78 vẫn chỉ chạm ngưỡng, và P(≥ 0,78) = 0,02.

## Ghi chú trung thực
- Không quét tham số. Không chạy lại bản nào sau khi thấy số. Lần chạy lại `9j_b_04b` chỉ sửa lỗi nạp mô hình, không đổi cách đo.
- Diễn giải đã khoá trước số: dùng XLS-R P0 64 chiều thay tầng 12 (PP8); lấy mẫu âm đối xứng (PP4); spk_cos lấy từ w2v-BERT tầng 16 (PP6).
- Không có bước nào chạm tập chỉ-đánh-giá. Không ghép vào thước cuối vì không vế AUC / ròng nào qua.
