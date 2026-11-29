# h05 — Req 11 IoU ghép: giải mã HỌC (đề cử + chấm IoU) thay quy tắc tay

Khoá h05 · 09/11/2026 · agent nghiên cứu. Mọi số «thăm dò» dưới đây: OOF natvi / naten, bound `gt_p4_t5` (cột 0–1 = t5, cột 2–5 = fuse1, đã kiểm), giải mã v3 `(τ 0,15, cap 0,5, bám 0,2, gần 0,2, rong 0,1)` ở `C.OP` (0,4 %), học / chấm theo `person_fold` (học fold ≠ k, chấm fold k). Tái lập đúng số hiện hành: **vi 0,7956 (n 828) / en 0,8035 (n 769)** — khớp `dinh_vi` (`GIAI_MA_V3_QUET3.md`). Script: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h05/` (`thu.py` thu dòng + điểm khung, `a3.py`…`a9.py`). Tổng CPU ≈ 8 phút, `nice 19`, 2 luồng.

## 1. Chẩn đoán từ số có sẵn (lỗ nằm ở đâu, bao nhiêu điểm)

Thiếu hụt IoU (1 − IoU, chia cho n) theo nhánh giải mã v3:

| nhánh (dòng khớp) | vi n | vi IoU | phần thiếu | en n | en IoU | phần thiếu |
|---|---|---|---|---|---|---|
| `vung` (vùng cột 4 τ 0,15 + bám) | 574 (69 %) | 0,783 | **0,151** | 403 (52 %) | 0,732 | **0,140** |
| `capP0` (cặp đỉnh của P0) | 220 | 0,889 | 0,030 | 320 | 0,943 | 0,024 |
| `rong` (một đỉnh ± 0,1 s) | 28 | 0,397 | 0,020 | 34 | 0,389 | 0,027 |
| `capdp` (cặp dự phòng) | 6 | 0,464 | 0,004 | 12 | 0,668 | 0,005 |

- **Lỗ chính là nhánh `vung`, và trong đó là vùng ngắn**: vùng dự đoán < 0,2 s (vi 166 / en 112 dòng) IoU 0,61 / 0,57, chiếm **51 % / 44 %** thiếu hụt của nhánh. Lệch có HỆ THỐNG: mép đầu trễ **+27 ms** (en +15), mép cuối sớm **−17 ms** (en −27), độ dài thật / dự đoán trung vị **1,30**. Vùng 0,3–1 s thì gần không lệch (≤ 16 ms).
- **Cơ chế (từ mã):** nhãn khung `tcn.make_labels` gán lớp «trong đoạn ghép» chỉ cho khung `y == 0`, còn ±`POS_R` = ±60 ms quanh mỗi mối nối đã là lớp ranh giới (softmax loại trừ). ⇒ cột 4 bị **co ~3 khung mỗi phía** so với đoạn thật, và đoạn < 0,12 s **không có khung cột 4 nào trong nhãn** → (i) «đoạn rất ngắn chỉ một đỉnh». Bám mép v3 chỉ sửa khi đỉnh cột 0 ≥ 0,5 ngưỡng; với đoạn ngắn hai đỉnh dính làm một. Ở đoạn 0,2 s, lệch 20 ms mỗi mép đã hạ IoU còn 0,83, 40 ms còn 0,71 → lệch nhỏ có hệ thống «ăn» IoU mạnh ở đúng nơi 64 % dòng vi nằm.
- Đuôi IoU < 0,5 (vi 100 / en 106 dòng): `vung` ngắn < ½ đoạn dài ≥ 1 s (chỉ bắt một mép) vi 15 / **en 31**; `rong` lệch, đoạn < 0,3 s 17 / 15; `capP0` dài > 2× đoạn < 0,3 s 14 / 6 (cặp nhầm đỉnh xa).
- Kết luận 08/11 «trần ≈ 0,80 là độ chính xác bộ phát hiện» SAI: phần lớn thiếu hụt là lệch **có hệ thống, phụ thuộc độ dài** — giải mã tay không học được, giải mã học được.

**Câu hỏi 1 — cột 4 có thông tin độ dài không?** Có, nhưng yếu đúng ở đuôi:
- AUC khung «trong đoạn» (cửa sổ ±2,5 s quanh đỉnh neo): fuse1 c4 0,898 / 0,900; **TB 5 thành viên FT c4 0,905 / 0,917**; riêng dòng đuôi IoU < 0,5: fuse1 0,767 / 0,748, FT TB **0,799 / 0,805** (từng thành viên 0,74–0,81; ft3ds1 tốt nhất). Thứ tự cột FT-3r = `[ghép, xoá, khử ồn, đổi giọng, đoạn ghép, giọng máy]` (softmax lớp 1–6 làm mượt) — cùng thứ tự fuse1; cột 0 của t5 là điểm BIÊN (AUC trong-đoạn 0,53, không mang vùng).
- Spearman(độ dài vùng tìm kiểu g3, độ dài thật): toàn bộ 0,85–0,88 (cả hai nguồn), **trên dòng đuôi: fuse1 0,13–0,23, FT TB 0,34–0,41**. ⇒ FT mang thêm thông tin vùng ở đuôi.
- Chỉ đổi nguồn vùng sang FT TB c4 (A, τ 0,1–0,3, không học): vi 0,784–0,792 / en 0,809–0,814 → **không đủ**, phải học cách đọc.

## 2. Ý tưởng (xếp hạng)

1. **C — giải mã học kiểu đề cử + chấm IoU (temporal localization dạng proposal-scoring), CPU** — rất hứa hẹn, ĐÃ đo thăm dò.
2. **B — hồi quy biên trực tiếp (start, end) quanh đỉnh neo** — phương án đơn giản hơn / trộn với C.
3. **C+ — thêm đặc trưng wav hai phía mép đề cử (sàn nhiễu, MFCC, F0 — tái dùng 44 đặc trưng `arm_verify`) vào bộ chấm** để chọn cặp đúng ở đoạn dài một mép — đáng thử.
4. **Sửa gốc ở lúc học: nhãn cột 4 phủ cả ±60 ms mép (đa nhãn sigmoid) + đầu hồi quy «khoảng cách tới mép đầu / cuối» mỗi khung (ActionFormer / CFPRF)** trong lượt FT tới — đáng thử, GPU.
5. (thấp) Bám mép về ranh giới từ (ASR) / thung năng lượng — thăm dò âm (§4).

## 3. Cơ chế

- **C:** mỗi dòng ghép (đỉnh neo t) sinh ~24 đề cử: dòng hiện tại; vùng FT-TB-c4 và fuse1-c4 ở τ ∈ {0,1; 0,2; 0,3}; cặp (t, đỉnh phụ) với 3 đỉnh cao nhất mỗi phía (0,06–5 s) của t5 c0/ngưỡng và FT-TB c0; t ± {40, 80, 120, 200} ms; một phía [t, t+L], [t−L, t] L ∈ {0,1; 0,2; 0,3}. Đặc trưng đề cử (22): vị trí / độ dài / loại, TB c4 (FT, fuse1) bên trong và 100 ms ngay ngoài hai mép, tỉ lệ khung ≥ 0,15, đỉnh c0 (t5, FT) tại hai mép, + 7 đặc trưng dòng (nhánh, độ cao đỉnh / ngưỡng…). HGB hồi quy IoU(đề cử, đoạn thật); chọn đề cử điểm cao nhất. Chỉ áp cho nhánh `vung / rong / capdp / gan`; `capP0` giữ nguyên (áp vào làm en tụt). Học được đúng thứ v3 không có: hiệu chỉnh phụ thuộc độ dài (vùng ngắn → nới), chọn đỉnh phụ làm mép thứ hai khi vùng chỉ phủ một mép.
- **B:** HGB (loss tuyệt đối) dự đoán `start − t`, `end − t` từ 230 đặc trưng (hồ sơ 0,1 s × ±2,5 s của t5 c0/ngưỡng, fuse1 c4, FT TB c4, FT TB c0; độ dài chạy vùng ở 5 τ; dòng v3). Loss L2 HỎNG (−0,05 / −0,09) — mép có đuôi nặng, phải dùng trung vị.

## 4. Bằng chứng

**Thăm dò (OOF theo fold người nói, n sửa có khớp 828 vi / 769 en; Δ và SE = bootstrap 200–300 lần theo TỆP, ghép cặp trên cùng sửa):**

| giải mã | vi IoU | en IoU | Δ vi (SE) | Δ en (SE) | Req 10 ghép vi / en |
|---|---|---|---|---|---|
| hiện tại v3 rong 0,1 | 0,796 | 0,803 | — | — | 0,504 / 0,672 |
| A: vùng FT TB c4 (τ tốt nhất) | 0,792 | 0,814 | ≈ 0 | ≈ +0,01 | 0,503 / 0,680 |
| hiệu chỉnh median lệch mép theo nhánh | 0,799 | 0,807 | +0,004 | +0,003 | không đổi |
| B gate (`vung/rong/capdp`) | 0,852 | 0,847 | +0,056 (0,006) | +0,043 (0,006) | 0,502 / 0,669 |
| B gate, bỏ vị trí tuyệt đối + ngôn ngữ | 0,853 | 0,846 | +0,057 (0,006) | +0,043 (0,005) | 0,502 / 0,669 |
| B chỉ 7 đặc trưng dòng (không hồ sơ) | 0,834 | 0,831 | | | |
| **C gate** | **0,857** | **0,870** | **+0,061 (0,006)** | **+0,066 (0,008)** | 0,509 / **0,685** |
| C, siêu tham số khác (15 lá, min 50) | 0,851 | 0,865 | | | |
| **C học ngôn ngữ KIA** (vi→en, en→vi) | 0,854 | 0,858 | | | |
| C KHÔNG dùng FT (chỉ t5 c0 + fuse1 c4) | 0,831 | 0,846 | +0,036 (0,005) | +0,043 (0,007) | 0,503 / 0,680 |
| TB mép B và C | 0,864 | 0,865 | +0,068 (0,006) | +0,061 (0,006) | 0,505 / 0,674 |
| đối chứng: C với nhãn IoU XÁO TRỘN | 0,456 | 0,602 | | | (không rò rỉ) |
| trần: đề cử tốt nhất (oracle) | 0,901 | 0,920 | | | 0,523 / 0,720 |

- Phân bố sau C: IoU < 0,5 **12,1 → 6,8 %** (vi), **13,8 → 6,4 %** (en); IoU ≥ 0,8 67,0 → 83,6 % / 70,1 → 83,5 %. Riêng nhánh `rong` (B): 0,397 → 0,668 vi, 0,389 → 0,613 en.
- Giữ / mất giao (ảnh hưởng 7a): C mất giao 2 / thêm 3 sửa (vi), 2 / 2 (en); B gate 1 / 5, 1 / 6 → 7a gần như không đổi (cần đo chính thức).
- **Thung năng lượng / ranh giới từ (thăm dò âm):** mẫu 500 dòng, hạng năng lượng của khung tại mép THẬT trong cửa sổ ±100 ms = 0,36 (0,5 = ngẫu nhiên), chỉ 26 % mép thật là thung; bám mép C về cực tiểu RMS ±20 ms: IoU 0,829 → 0,815, ±40 ms → 0,793. ⇒ bộ sinh cắt ở ranh giới từ trong lời liền, thường KHÔNG có thung; bám ASR (mốc từ ±40 ms trở lên, lệch mép sau C đã ~20 ms) khó giúp.

**Tài liệu:**
- CFPRF — Wu et al., ACM MM 2024, «Coarse-to-Fine Proposal Refinement Framework for Audio Temporal Forgery Detection and Localization», https://arxiv.org/abs/2407.16554 : khung 2 tầng — mạng khung cho vùng thô, mạng tinh chỉnh đề cử dự đoán độ tin cậy + **độ lệch hồi quy mép**; cắm được vào bộ phát hiện ghép bộ phận có sẵn; SOTA trên LAV-DF, ASVS2019PS, HAD. Mã `ItzJuny/CFPRF` (chưa kiểm giấy phép — chỉ dùng ý tưởng). Ý C ở đây chính là tầng tinh chỉnh đề cử của CFPRF thu nhỏ thành HGB trên điểm khung sẵn có.
- BAM — Interspeech 2024, https://arxiv.org/abs/2407.21611 : dùng thông tin BIÊN làm chú ý cho định vị PartialSpoof (ủng hộ việc cột biên + cột vùng bổ sung nhau).
- AuViRe (arXiv 2511.18993, 2025), HBMNet (arXiv 2508.02000, 2025): đầu phân loại khung + **đầu hồi quy mép** / xác suất biên–nội dung hai chiều cho đoạn giả chỉ vài khung — ủng hộ ý 4.
- Split and Conquer (arXiv 2604.02913, 2026): tách phát hiện biên khỏi phân loại đoạn trên PartialSpoof.
(Chưa xác nhận trong tài liệu: các bài này có báo IoU trung bình như Req 11 hay không — chỉ AP@IoU / EER.)

## 5. Khác gì các hướng đã đóng

- «Giải mã cặp» (đóng 10/2025) là luật cặp mù trên đỉnh, đổi 7a lấy IoU. «v3 / capho / rong / lech / gan» là luật tay, 28 + 24 cấu hình chỉ nhích ±0,005. C / B **không thêm / bỏ dòng** (chỉ đổi mép của dòng đã có) và **học** hiệu chỉnh phụ thuộc độ dài + chọn mép thứ hai từ dữ liệu OOF — cơ chế khác (hàm học trên hồ sơ điểm, không phải ngưỡng).
- Không đụng mô hình khung, không đổi ngưỡng / ngân sách / 7a / vu oan (các hướng FT-3r, D3, E6b, siết ngưỡng đã đóng không liên quan).

## 6. Cách làm trong khung P4

1. `experts/P4/giai_ma_v4.py` (≈ 120 dòng, tái dùng `giai_ma_v3.patch` / `g3_ghep` / `giai_ma_thu.vung`): `de_cu(row, P, FT)` → đề cử + đặc trưng (đúng như `a7.py`); `hoc` → HGB 5 fold (học natvi + naten fold ≠ k, cả hai ngôn ngữ chung) + 1 mô hình đủ cho nộp; `patch()` như v3 nhưng thay mép dòng nhánh `vung/rong/capdp/gan` bằng đề cử điểm cao nhất, dùng **mô hình của đúng fold** của tệp (OOF), tệp thật cũng đi qua (vu oan không đổi vì không thêm / bỏ dòng).
2. Đo chính thức: `dinh_vi("gt_p4_t5")` + `bao_3_dong.py` / `bao_3_dong_en.py` dưới `patch` mới (giống `giai_ma_v3.bao`), không chạy `ghep_thu` mới vì cột điểm không đổi.
3. Nộp: mô hình HGB đủ (≈ 100 KB) + mã đề cử. Cần cột c4 của các thành viên FT trong gói (t5 đã chạy 5 thành viên FT để làm đặc trưng verify nên đã có sẵn); gói không có FT → biến thể «C không FT» (0,831 / 0,846).
4. **RTF CPU:** ≤ 2 dòng / 16 s × ~24 đề cử × 22 đặc trưng, `find_peaks` trên cửa sổ ±5 s, HGB 300 cây → ước ≈ 1–3 ms / dòng ⇒ **RTF thêm < 0,001** (ước tính, chưa bấm giờ trong gói). Học: CPU ~30 s, 0 GPU.

## 7. Ước lượng tăng điểm

- **C (hoặc TB B + C): Req 11 IoU ghép vi 0,796 → ≈ 0,85–0,86, en 0,803 → ≈ 0,86–0,87** (OOF thăm dò; trừ ~0,005–0,01 cho việc đã nhìn ≈ 12 biến thể). Căn cứ: Δ +0,061 / +0,066 với SE 0,006–0,008, bền qua siêu tham số (0,851 / 0,865) và **học chéo ngôn ngữ** (0,854 / 0,858), nhãn xáo trộn sập → không rò rỉ.
- Phụ: Req 10 ghép en +0,013 (0,672 → 0,685), vi +0,005 — nhỏ vì Req 10 bị chặn bởi sửa KHÔNG có dòng (chỉ 828 / 1 546 sửa vi có dòng giao).
- C+ (ý 3, đặc trưng wav ở mép đề cử): trần đề cử 0,90 / 0,92 so với C 0,857 / 0,870 → khoảng bộ chấm 0,044 / 0,050; ước lấy được ¼–½ → **+0,01–0,02** (suy đoán).
- Ý 4 (sửa nhãn + đầu hồi quy mép): nâng trần đề cử ở đoạn < 0,12 s; ước thêm +0–0,02 trên C (suy đoán; phải kiểm C có còn cần không).

## 8. Chi phí

| ý | công | GPU-giờ | RTF thêm |
|---|---|---|---|
| C / B | 0,5 ngày (mã + đo chính thức) | 0 | < 0,001 |
| C+ đặc trưng wav ở mép | 1 ngày (tái dùng `arm_verify` tại mép đề cử) | 0 | ≈ 0,002–0,005 (ước) |
| sửa nhãn c4 + đầu hồi quy mép | 1–2 ngày + 1 lượt FT 5 fold (≈ 10 GPU-giờ, ước từ dấu giờ OOF ft3* 08–09/11) | ≈ 10 | 0 (cùng lượt XLS-R) |

## 9. Rủi ro

- Học trên edit do bộ sinh tạo: hiệu chỉnh «nới vùng ngắn» phản ánh định nghĩa nhãn (±60 ms) và có thể khác ở sửa tay thật — chỉ BÁO trên bộ sửa tay, không chọn.
- Thay mép có thể đổi giao → 7a lệch vài sửa (thăm dò: ±2–6 sửa); dòng vu oan đổi mép nhưng không đổi số tệp bị báo.
- Mô hình gắn với điểm t5 + FT hiện tại: đổi thành viên / bound thì phải học lại (rẻ, CPU).
- Bộ điều kiện (vang / nén / kênh) chưa thử: mô hình có thể quá tin c4 khi c4 nhoè → đo IoU trên `p4_dieukien`, `p4_khacnguoi_mophong` như bài báo cáo.

## 10. Cổng đo để biết thành / bại

- **Sai số chuẩn:** sd IoU / sửa = 0,255 (vi) / 0,267 (en) → SE tuyệt đối ≈ **0,009 / 0,010** (n 828 / 769; ≈ 1 sửa / tệp nên cụm ≈ iid). Δ ghép cặp (cùng sửa) SE ≈ **0,005–0,008** (bootstrap theo tệp).
- **«≥ 0,80 chắc chắn»** = cận dưới một phía 95 %: IoU − 1,645·SE ≥ 0,80 ⇒ cần **≥ ≈ 0,816 (vi) / 0,817 (en)**. Hiện tại 0,796 / 0,803 KHÔNG qua; C 0,857 / 0,870 (cận dưới 0,845 / 0,858) qua.
- **Cổng chọn (khóa trước khi đo chính thức, không quét thêm trên OOF):** (1) một cấu hình định sẵn (C gate, HGB 31 lá / min 20 / 300 vòng, tập đề cử như §3); (2) Δ − 2·SE_cặp > 0 ở **cả hai** ngôn ngữ; (3) **học chéo ngôn ngữ** giữ ≥ 70 % Δ; (4) đối chứng nhãn xáo trộn phải sập; (5) `bao_3_dong` vi + en: 7a lệch ≤ 0,005, Req 4 / vu oan kênh 03 **y nguyên**; (6) báo (không chọn) IoU trên `p4_khacnguoi_mophong`, `p4_dieukien`, `p4_catlang_B`: không tụt quá 2·SE. Mọi biến thể thêm (C+, ý 4) chỉ được nhận nếu Δ so với C qua (2)–(3); chênh < 0,01 giữa hai giải mã học là trong nhiễu chọn — giữ cái đơn giản hơn.
- **Bại:** Δ chính thức < +0,02 ở một ngôn ngữ, hoặc 7a / vu oan đổi.

## 11. Kết luận

- **C (giải mã đề cử + chấm IoU, CPU) — RẤT HỨA HẸN:** +0,06 / +0,07 OOF, đưa Req 11 lên ≈ 0,85–0,87 cả hai ngôn ngữ, vượt cận «chắc chắn» 0,817 với dư ~0,04; RTF ≈ 0, 0 GPU, 0,5 ngày công. Nguyên nhân lỗ được xác định: nhãn c4 loại ±60 ms quanh mối nối → vùng ngắn bị co có hệ thống (+27 / −17 ms, tỉ lệ 1,30), luật tay v3 không sửa được.
- B: đáng thử như dự phòng / trộn (TB B+C 0,864 / 0,865). C+ đặc trưng wav ở mép: đáng thử. Sửa nhãn + đầu hồi quy mép: đáng thử khi có lượt FT kế tiếp. ASR / bám thung năng lượng: thấp (thăm dò âm).

## Pha A1 — mã chính thức (09/11)

Mã: `experts/P4/giai_ma_hoc.py` (tệp mới; `hoc` / `patch` / `bao` / `selftest` — selftest đạt). Cấu hình khoá như §3 / §10 (HGB 31 lá / min 20 / 300 vòng, đề cử §3, cổng nhánh `vung/rong/capdp/gan`). Mô hình: `experts/P4/cache/giai_ma_hoc_{t5,fcombo}.pkl` (oof 5 fold + học chéo ngôn ngữ + nhãn xáo + full để nộp). Bảng đầy đủ + 3 dòng vi / en: `experts/P4/dem/GIAI_MA_HOC.md`. Đo ở **f03 0,004**, vi = dòng (b) không VSS (n sửa có giao ≈ 453, nhỏ hơn thăm dò vì chỉ tệp không VSS), en = (a) / (b1). `gt_p4_t2n` chưa tồn tại lúc chạy.

| bound · giải mã | vi (b) Req 11 | en Req 11 | Δ vi (SE) | Δ en (SE) | Req 10 ghép vi / en | 7a vi / en | cổng §10 |
|---|---|---|---|---|---|---|---|
| t5 · v3 | 0,781 | 0,801 | — | — | 0,473 / 0,664 | 0,655 / 0,817 | |
| t5 · học **khong_ft** | 0,832 | 0,842 | +0,050 (0,008) | +0,041 (0,006) | 0,476 / 0,672 | 0,656 / 0,817 | KHÔNG (học chéo en +0,028 < 70 % = 0,029) |
| t5 · học **ft** | **0,863** | **0,869** | +0,081 (0,009) | +0,068 (0,007) | 0,484 / 0,682 | 0,659 / 0,819 | **ĐẠT** |
| fcombo · v3 | 0,781 | 0,801 | — | — | 0,434 / 0,663 | 0,617 / 0,808 | |
| fcombo · học khong_ft | 0,817 | 0,842 | +0,037 (0,008) | +0,041 (0,006) | 0,436 / 0,673 | 0,617 / 0,808 | **ĐẠT** |
| fcombo · học ft | 0,861 | 0,869 | +0,080 (0,009) | +0,068 (0,007) | 0,441 / 0,680 | 0,617 / 0,811 | **ĐẠT** |

- Nhãn xáo trộn sập ở mọi biến thể (Δ −0,19 … −0,37) → không rò rỉ. Req 4, 7b, vu oan 03 (vi (b) 5/570, en (a) 12/660 · fcombo 10/660) **y nguyên**; 7a lệch ≤ 0,003.
- **Đã sửa (bản 2):** bản đầu làm 13 / 9 010 tệp sửa mất một dòng ghép (mép mới chồng > 0,3 lên dòng 03 kề → `cap_rows` bỏ). Nay `chon(..., khac)` loại đề cử chồng > 0,3 (`D._ov`) lên dòng 03 khác mà dòng v3 không chồng → cột «dòng / tệp y nguyên» = **có** ở mọi biến thể chính; bảng trên là số bản 2 (mô hình không học lại).
- **Kiểm (điều phối hỏi):** t5 và fcombo trùng 3 chữ số ở v3 (0,7814 vs 0,7807; 0,8011 vs 0,8010) là **trùng hợp**, không phải lỗi cache: hai tiến trình tách biệt cho vi dòng ghép live 496 vs 473, sửa có giao 453 vs 419, Req 10 0,473 vs 0,434, 7a 0,655 vs 0,617; en 866 vs 875 dòng, 763 vs 758 sửa. Khác `GIAI_MA_V3_QUET3.md` vì ở đây vi = dòng (b) không VSS và f03 0,004 (QUET3: toàn bộ, 0,005). `gt_p4_t2n` chỉ có `_ns004 / _ns005`, không có bound gốc → chưa đo.
- Cận dưới một phía 95 % (SE tuyệt đối vi (b) ≈ 0,010–0,012 vì n ≈ 453): t5 · ft vi ≈ 0,845 / en ≈ 0,857 → **Req 11 ≥ 0,80 chắc chắn, ≥ 0,85 đạt ở en, vi sát**; khong_ft t5 vi ≈ 0,81 (qua 0,80, không qua 0,85).
- Kết luận: nộp biến thể **ft** khi gói có 5 thành viên FT (t5 đã chạy chúng); không có FT thì khong_ft (+0,04, qua 0,80 nhưng cổng học chéo en trượt sát trên t5).
- Tái lập: `OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python -m experts.P4.giai_ma_hoc hoc --bound gt_p4_t5 --f03 0.004` rồi `... -m experts.P4.giai_ma_hoc bao --bounds gt_p4_t5,gt_p4_fcombo --f03 0.004` (≈ 25 phút CPU; `bao` tự `hoc` bound thiếu mô hình).
