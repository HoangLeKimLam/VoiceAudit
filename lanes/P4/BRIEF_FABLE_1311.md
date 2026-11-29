# P4 — brief cho Fable (13/11/2026 07:30): 6 chỉ tiêu chưa đạt, những gì đã thử, và những gì vừa mở ra

Đọc riêng tệp này là đủ, không cần mở kho. Mọi số đều đã đo trên OOF (out-of-fold), trừ chỗ ghi «ước». Bản trước: `lanes/P4/BRIEF_FABLE_1211.md`. Từ đó đến nay có ba thay đổi lớn, ghi ở mục 2.

---

## 1. Bài toán

### 1.1 Đề bài
VoiceAudit là hệ thống pháp chứng âm thanh tiếng Việt và tiếng Anh. Lane **P4** phụ trách nhãn **03 lời thật**, gồm hai loại sửa bằng lời người thật:
- **ghép**: thay một đoạn bằng lời thật lấy từ chỗ khác, hoặc chèn thêm đoạn lời thật;
- **xoá lời**: cắt bỏ một đoạn, chỉ còn lại một mối nối trong cùng bản ghi.

Đầu ra của P4 là **điểm mỗi khung 20 ms cho hai cột**, `ghep` và `xoa`. Phần chung của P0 biến các đỉnh vượt ngưỡng thành dòng thao tác (giải mã), rồi chấm.

### 1.2 Thước đo
- **Dữ liệu dev:** natvi (tiếng Việt, 5 200 tệp gốc) và naten (tiếng Anh, 3 810 tệp gốc). OOF 5 fold chia theo người nói.
- **Tiếng Việt báo 3 dòng:** (a) toàn bộ, (b) không VSS (VSS là nguồn YouTube đã biên tập), (c) riêng VSS. Mọi số «vi» dưới đây là dòng (b): 570 tệp thật, khoảng 885 thao tác ghép.
- **Ngưỡng:** mỗi kênh có ngân sách vu oan 0,5 %. Ngưỡng = phân vị 99,5 % của **điểm max mỗi tệp** trên tệp thật cùng ngôn ngữ, lấy ở các fold khác.
- **Chấm chính thức chạy int8 trên CPU.** Lúc ghép cuối, P0 dùng thêm hai thứ:
  - phân vị «higher» (chặt hơn);
  - **tách dòng xoá khỏi dòng ghép** (trước đây dòng xoá và dòng ghép cùng mã có thể nuốt nhau).

  Gọi chung là «thước cuối».
- **Định nghĩa chỉ tiêu:**
  - **7a:** F1 phát hiện ghép theo đoạn; dòng dự đoán giao với đoạn thật là trúng.
  - **7b:** F1 phát hiện xoá; trúng khi mối nối cách vùng khoanh ≤ 500 ms.
  - **Req 10 ghép:** tỉ lệ thao tác có một dòng cùng loại mà **cả hai mép** lệch ≤ 0,5 s. Đo được: Req 10 ≈ 0,92 × recall, nên muốn Req 10 = 0,78 thì 7a vi phải khoảng 0,86–0,87.
  - **Req 10 xoá:** mối nối cách vùng khoanh ≤ 500 ms.
  - **Req 11:** IoU vùng khoanh ghép.

### 1.3 Hệ thống hiện tại của P4

| tầng | là gì |
|---|---|
| **Nền** | Thân XLS-R (wav2vec2-large, 16 tầng; phần chung, int8) → `hidden_states[0]` → nhánh **FT-4v** riêng của P4: LoRA rank 16 trên cả **12 tầng** transformer + TCN → điểm khung 6 cột. Sau đó là verify_v1, một bộ chấm lại đã học trên đặc trưng đỉnh. |
| **Thành viên gộp muộn** | Chấm lại cửa sổ ±0,6–1 s quanh các đỉnh ứng viên của nền: **whisper-small 6 tầng** đã tinh chỉnh («A1») và **Zipformer tiếng Việt** đã tinh chỉnh. Logit trộn λ = 0,5 cho tệp vi. Tệp en dùng whisper («W»). Cổng: chỉ chạy thành viên khi p nền ≥ 0,1. |
| **Cột xoá** | Nền + thành viên X0 (Zipformer, và whisper cho en). Từ 13/11 có **H6**: tệp vi thêm X1 (đầu xoá Zipformer) với λ = 1,0. |
| **Giải mã** | A1 / A2X: giải mã học, ghép cặp đỉnh. |
| **Ứng viên nộp hiện tại** | **C4 (cột ghép) + H6 (cột xoá)**. C4 = thành viên lấy **trung bình logit 3 seed** (cả whisper lẫn Zipformer) + cổng p ≥ 0,1, kèm cổng cho nhánh en và cột xoá. |

- `ctx` lúc ghép (P0 cung cấp): `hidden_states[0]` int8 của thân chung, điểm `fuse1` chung (FT-2 + TCN, T × 6 cột), ngôn ngữ, độ dài tệp.
- Bản cuối đã học trên **toàn bộ dữ liệu**: FT-4v, thầy ft3d, whisper × 3 seed, Zipformer × 3 seed. Còn thiếu verify_v1 bản toàn bộ.

---

## 2. Ba thay đổi lớn từ 12/11

1. **P0 bỏ trần tốc độ cho lane.** RTF và bộ nhớ chỉ ghi vào `card.json`. Mô hình riêng của P4 được chạy **int8 hoặc fp32** trên CPU 4 nhân, offline, Python 3.13 + torch 2.14. Nghĩa là **những hướng trước đây bị loại vì RTF giờ mở lại**: ensemble lớn hơn, mô hình lớn hơn, nhiều seed, test-time augmentation, chạy fp32.
2. **P0 thu hẹp phạm vi của P4.** Phần của P4 chỉ gồm kênh ghép / xoá, các chỉ tiêu 7a / 7b / Req 10 / Req 11, và vu oan **của kênh mình** trong ngân sách. Req 4 hệ thống, kênh lane khác, `fuse1` chung và tốc độ hệ thống là việc của P0. P4 tự quyết mọi cách làm, chỉ hỏi P0 khi đổi mục tiêu / thước / hợp đồng / chính sách dữ liệu / tập khoá.
3. **Thước cuối hạ 7a vi khoảng 0,010, int8 hạ thêm khoảng 0,010.** Đã đo trên các bản sẵn có:

| bản | thước hiện hành | thước «tách» | thước cuối (higher + tách) |
|---|---|---|---|
| REF fp32 (1 seed thành viên) | 0,798 (1/3 seed ≥ 0,80) | 0,798 | **0,788** (0/3) |
| C4 fp32 | **0,802** (2/3) | 0,802 | **0,789** (1/3) |
| REF int8 | 0,788 (0/3) | 0,788 | **0,776** |

---

## 3. Bảng 8 chỉ tiêu P4 (ứng viên C4 + H6)

| # | chỉ tiêu (P0) | thước hiện hành, fp32 | thước cuối | trạng thái |
|---|---|---|---|---|
| 1 | **7a ghép ≥ 0,80** | vi 0,802 · en 0,865 | vi 0,789 · en 0,860 | ❌ vi (int8 còn thấp hơn ≈ 0,01) / ✅ en |
| 2 | **7b xoá ≥ 0,65** | vi 0,429 · en 0,523 | vi 0,420 · en 0,488 | ❌ |
| 3 | **Req 10 ghép ≥ 78 %** | vi 0,68 · en 0,81 | vi 0,66 · en 0,80 | ❌ vi / ✅ en |
| 4 | **Req 10 xoá ≥ 78 %** | vi 0,31 · en 0,40 | vi 0,30 · en 0,36 | ❌ |
| 5 | Req 11 IoU ≥ 0,80 | vi ≈ 0,80 · en ≥ 0,85 | vi ≈ 0,80 | ✅ (vi sát) |
| 6 | Vu oan ≤ 0,5 %/kênh | đúng theo cách đặt ngưỡng | còn thấp hơn | ✅ |
| 7 | **Không nhóm điều kiện nào < 60 % mức gốc** | xem mục 4.5 | | ❌ |
| 8 | **Tập sửa tay ≥ 60 %** (báo riêng) | vi 37 % [KTC 27–49] / 73 ca · en 53 % [42–64] / 80 ca | | ❌ |

Còn **6 / 8 chưa đạt**. Riêng 7a và Req 10 ghép thì en đã đạt, chỉ còn vi.

---

## 4. Từng chỉ tiêu: đã biết gì, đã thử gì

### 4.1 7a ghép vi (gần nhất, cần khoảng +0,02 ở thước cuối + int8)
**Đã có lãi thật:**
- thành viên khác nền, có tinh chỉnh, gộp muộn (whisper +0,045, Zipformer cộng thêm);
- trung bình 3 seed thành viên (+0,004);
- ZB (trung bình Zipformer sạch và Zipformer tăng cường điều kiện), +0,004, nhưng ZB trượt mục khác.

**Đã đóng:**
- **Đặc trưng đóng băng:** đưa vào HGB / LightGBM cho lãi 0.
- **Thành viên thêm:**
  - đầu kiểu BAM cho whisper: +0,002;
  - phổ đa thang (CNN học từ đầu): trượt bước 0;
  - WavLM-base-plus: độc lập (corr 0,14) nhưng yếu (AUC 0,84), làm AUC vùng đuôi giảm.
- **Mô hình hoá:**
  - chưng cất nhiều seed về một: thầy thuộc bài, nhãn mềm gần như bằng nhãn cứng;
  - soup trọng số, nhiều thầy: đều hại.
- **FT-4v:**
  - 6 tầng: 0,560;
  - học lại kèm 1 160 tệp «giống sửa tay» (v5a): AUC ứng viên +0,006, đuôi +0,021, proxy sửa tay +3,8 điểm, chưa qua cổng;
  - rank 64 (v5b): AUC +0,009, đuôi +0,017, proxy −1.
- **Cascade** (chỉ chạy FT-4v trong cửa sổ quanh `fuse1`): đầu FT trừ trung vị theo khúc, nên cửa sổ ngắn làm lệch chuẩn hoá (đỉnh lệch p95 0,7). Đã đóng; giờ cũng không cần vì không còn trần tốc độ.
- **int8 theo kênh, hoặc giữ fp32 1–2 tầng:** sai số đầu FT vẫn ở p95 khoảng 0,12–0,17.

**Đang chờ:**
- **H32** (thân int8 + đầu FT-4v **fp32**): xem lấy lại được bao nhiêu phần int8 làm mất. Báo cáo sắp xong.
- **H3:** khoảng 10 tệp «thật» vi của 4–6 người nói YouTube đang giữ ngưỡng ghép. Mỗi tệp có một đỉnh đơn, cao, ở giữa tệp, nhảy mức 6,9 dB (mối ghép thật chỉ 2,9 dB). Nếu đây là vết cắt hậu kỳ thật thì 7a vi tăng tối đa **+0,024** (trần; theo seed +0,003 / +0,020 / +0,048). Bộ nghe mù đã sẵn, **chưa gửi P0**. Chỉ P0 được phán xử nhãn, và phải làm cùng việc đó trên tập khoá.

**Phân rã lỗ** (trên STACK cũ):
- khoảng 0,03 là thứ hạng tín hiệu tại mối crossfade;
- khoảng 0,01 là precision trên tệp sửa;
- tập trung ở mức «kỹ», fade ≥ 30 ms, ghép cùng giọng;
- tập ứng viên không phải nút thắt: 93 % thao tác có đỉnh ở cả hai mép.

### 4.2 Req 10 ghép vi (0,68 → 0,78)
Phân rã 885 thao tác:

| nhóm | tỉ lệ |
|---|---|
| đạt | 68,5 % |
| dưới ngưỡng 0,5–1× | 14,2 % (thứ hạng, không phải ngưỡng: nới ngân sách lên 2 % chỉ được 0,745) |
| dưới ngưỡng < 0,5× | 7,5 % |
| lệch mép | 6 % |
| nhầm loại ghép ↔ xoá | 2,9 % |

Trần nếu giải mã và phân loại ghép/xoá hoàn hảo: 0,782. Mô phỏng: cần thêm một thành viên độc lập có AUC riêng khoảng 0,91. Hai cách sửa bằng giải mã (kênh cặp X cho vi, nới ngân sách cặp) đều khoảng +0,001.

### 4.3 7b xoá (vi 0,43, en 0,52 → 0,65)
**Đã chứng minh (kiểm lại 12/11):**
- nhãn xoá đúng vị trí (sai ≤ 25 ms);
- 91 % mốc xoá vi nằm sát lời, không phải cắt trong khoảng lặng;
- giả định Gauss của chứng minh cũ lạc quan ×1,7–3: AUC ứng viên +0,052 chỉ cho 7b +0,034. Theo tỉ giá này, tới 0,65 cần AUC > 1;
- mô hình ngôn ngữ «thiếu nội dung» (xlm-roberta với văn bản hoàn hảo): AUC 0,65–0,70.

**Lãi mới:** H6 (+0,04 vi) sau khi tách dòng. Trần ước (λ chọn sau): vi khoảng 0,44, en khoảng 0,55.

**Vật lý:** xoá trong cùng bản ghi, cắt ở ranh giới từ, nên chỉ để lại **một** mối nối mà hai bên cùng người, cùng kênh, cùng nền. Ghép thì có hai mối nối và một đoạn lạ.

### 4.4 Req 10 xoá (vi 0,31, en 0,40 → 0,78)
Mọi cách chỉ chấm lại các đỉnh sẵn có đều bị chặn ở **0,71–0,78**, kể cả khi verify hoàn hảo. Chỉ một **nguồn đề cử ứng viên dày hơn** mới mở trần lên 0,98. Trước đây hướng này bị loại vì tốn RTF khoảng +0,03; **giờ không còn trần tốc độ**.

### 4.5 Nhóm điều kiện (≥ 60 % mức gốc)
Bản nộp, × = tỉ lệ bắt dưới điều kiện ÷ mức gốc (tệp sạch). Số là ô < 0,6 / tổng ô:

| nhóm | ghép vi | ghép en | xoá vi | xoá en |
|---|---|---|---|---|
| vang (áp **sau** khi sửa) | 8/8 (vang03 ×0,17, vang06 ×0,04) | 8/8 | 4/4 | 4/4 |
| ồn | 0/12 | 0/12 | 2/6 | 3/6 |
| kênh gọi / app | 5/14 (Zalo tin nhắn ×0,46) | 0/14 | 6/7 | 5/7 |
| nén ≥ 24 kbps | 0/12 | 0/12 | 1/6 | 0/6 |

- **Trần T1 (ngưỡng riêng theo điều kiện, in-sample):** vang03 vi ×0,68–0,71, Zalo ×0,66–0,71, gọi ghi lại ×0,67–0,78, tức qua mốc. vang06 ×0,32 và chồng điều kiện ×0,19 vẫn ngoài tầm. Ở vang06 chỉ 46–48 % thao tác còn đỉnh ứng viên.
- **Ước điều kiện mù rồi đặt ngưỡng theo tầng đều trượt:**
  - định tuyến vang (m07);
  - tầng «băng hẹp» theo năng lượng 3,8–8 kHz (H5): 29 % tệp dev rơi vào tầng, vu oan tăng.
- **Tăng cường điều kiện cho thành viên:** thay thành viên thì điều kiện +0,05 nhưng 7a −0,012; trung bình bản sạch với bản tăng cường thì chỉ +0,014.
- **Đo theo định nghĩa «vang có sẵn TRƯỚC khi sửa»** (`p4_vangtruoc`, 206 tệp): vi thay ×0,65, chèn ×0,84, xoá ×0,66, đạt cả 3 ô; en chèn ×0,71, thay ×0,55, xoá ×0,46. Nghĩa là cách áp vang sau khi sửa (gần với phát lại qua loa, vốn ngoài phạm vi bản nộp) là nguyên nhân chính của ×0,17. Muốn đổi định nghĩa thì phải hỏi P0, vì đó là đổi thước.

### 4.6 Tập sửa tay (vi 37 %, en 53 % → 60 %)
- Bộ do Claude sửa (153 ca, P0 chấp nhận tính chỉ tiêu). **Chỉ được dùng để báo, không học, không chọn.**
- **Khác dữ liệu máy sinh:**
  - cắt ở thung năng lượng giữa hai từ trong lời liền (−13…−26 dB so với p95);
  - hố năng lượng tại mối nối sâu hơn;
  - đoạn chèn lấy từ bản ghi khác ở 65–78 % ca (dev chỉ 0–17 %);
  - độ dài, phổ, sàn nhiễu gần như không khác.
- **63 % ca vi bị trượt có điểm FT-4v thấp hơn ngưỡng hơn 3 logit tại mốc**, nên thành viên gộp muộn không kéo được.
- **Đã thử:** học lại whisper kèm tập «giống sửa tay» (+1,6 điểm proxy); FT-4v v5a (+3,8 điểm proxy). Cả hai chưa đủ.
- **Cỡ mẫu:** muốn kết luận ≥ 60 % cần khoảng 250 ca mỗi ngôn ngữ nếu tỉ lệ thật là 0,65.

---

## 5. Tài nguyên và luật
- **GPU:** 1 × 11 GB (cuda0), tối đa 4 job GPU cùng lúc.
- **CPU:** tối đa 5 job, ≤ 700 %.
- **Một hàng đợi duy nhất.** Mọi thay đổi phải đặt cổng trước khi có số, qua smoke → bước 0 rẻ → 5 fold × 3 seed nền → `ghep_thu`. Mỗi lần chấm `ghep_thu` mất khoảng 10–20 phút CPU.
- **Thời gian mỗi lần học:** FT-4v 5 fold khoảng 10–15 giờ GPU; whisper 5 fold khoảng 15 phút; Zipformer 5 fold khoảng 2 giờ.
- **Dữ liệu:**
  - kho nghiên cứu (kể cả NC: Vietnam-Celeb, VoxVietnam, VSASV) và VSS được học, chỉ dùng nội bộ;
  - dữ liệu cào mới chỉ được CC BY / BY-SA / CC0;
  - không chạm tập khoá;
  - không học hay chọn trên bộ sửa tay hay tập chấm.
- **Phủ dữ liệu còn thiếu nặng** (yêu cầu P0): tệp ≥ 5 phút, tệp hai kênh, hội thoại 2–4 người, ghép khác thiết bị đều là 0; công cụ giữ kín chưa có.

---

## 6. Câu hỏi cho Fable
1. **Không còn trần tốc độ.** Nên tiêu «ngân sách tốc độ» vào đâu để được nhiều nhất cho 7a vi ở **thước cuối + int8**? Ví dụ:
   - thành viên lớn hơn: whisper-medium / large-v3-turbo, Zipformer lớn;
   - nhiều seed hơn;
   - test-time augmentation;
   - đầu FT-4v fp32;
   - nền thứ hai đầy đủ (một FT trên backbone khác).

   Hãy xếp theo lãi kỳ vọng ÷ giờ GPU, với dữ kiện ở mục 4.1: lãi thật đến từ thành viên khác nền có tinh chỉnh; thành viên độc lập mà yếu thì hại.
2. **Req 10 xoá và 7b.** Giờ có thể dùng nguồn đề cử dày hơn mà không lo RTF. Thiết kế cụ thể nào hợp lý: quét cửa sổ trượt bằng thành viên, hay một bộ đề cử riêng cho mối nối xoá? Ước trần thực tế là bao nhiêu?
3. **Tập sửa tay.** Lỗ nằm ở FT-4v (thấp hơn ngưỡng > 3 logit). Có cách nào thu hẹp khoảng cách giữa dữ liệu máy sinh và sửa tay mà hiệu quả hơn v5a, khi không được học trên bộ sửa tay?
4. **Nhóm điều kiện.** Trần T1 cho thấy ngưỡng riêng theo điều kiện là đủ cho vang03 và kênh gọi. Có cách nào ước điều kiện mù đủ chính xác (hoặc chuẩn hoá điểm theo điều kiện) mà không lặp lại hai lần đã trượt?
5. **Ưu tiên:** với 6 chỉ tiêu chưa đạt và tài nguyên ở mục 5, nên dồn sức vào đâu trước? Chỉ tiêu nào nên báo bằng bằng chứng thay vì tiếp tục đốt GPU?
