# h10 — Độ bất ngờ theo chính mục tiêu tiền huấn luyện SSL làm điểm zero-shot tại mối nối

> Agent h10, 07/11/2026. Thăm dò CPU 2 luồng, 564 s, chỉ trên `p4_xoakhop_mophong` (không dùng `p4_suatay_claude`, không mở bộ nghe mù). Số dưới đây là **số thăm dò** (n nhỏ), không phải số chính thức. Mã và kết quả thô ở `scratchpad/nc0711/h10_bat_ngo_ssl/` (`run.py`, `phan_tich.py`, `ci.py`, `res_xlsr.jsonl`).

## 1. Ý tưởng
Không học gì thêm. Dùng nguyên đầu tiền huấn luyện của mô hình SSL có sẵn (wav2vec2: bộ lượng tử hoá + `project_q` + `project_hid`; HuBERT / WavLM: `final_proj` + bảng nhúng nhãn) làm thước đo độ bất ngờ: che một khối khung quanh điểm nghi, cho mạng dự đoán từ ngữ cảnh hai phía, rồi đo xem mã lượng tử thật khó đoán đến mức nào. Giả thuyết: ở mối nối, ngữ cảnh hai bên không đi liền nhau, nên khối bị che khó đoán hơn so với chỗ ngừng tự nhiên.
Điểm dùng: `s_t = −log softmax_j cos(c_t, q_j)/κ` (κ = 0,1, j chạy trên mọi khung của cửa, bỏ các mã trùng hệt q_t như `neg_is_pos` của HF) và `−cos(c_t, q_t)`.

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót)
- verify_v1 và fuse1 bắt **bất liên tục băng rộng tại seam** (CONTEXT §19.A). Nối khớp dạng sóng, cắt vào khoảng lặng, vang và codec đều xoá dấu này.
- Mục tiêu tiền huấn luyện đo **độ nhất quán ngữ cảnh ở mức đơn vị ngữ âm** (khoảng 25 ms đến 1 s), không đo vi gián đoạn mẫu. Trên giấy, nó có thể còn tín hiệu khi dấu băng rộng đã mất, ví dụ đồng cấu âm bị gãy hoặc âm đầu từ không khớp với âm cuối bên trái.
- Phản biện (suy đoán của tôi, đã được thăm dò ủng hộ): codebook 2×320 được học để mã hoá **nội dung ngữ âm** và bất biến với kênh. Một vết cắt sạch rơi vào chỗ lặng hoặc ranh giới từ trông giống hệt một ranh giới từ tự nhiên, vì ranh giới từ vốn là nơi ngữ cảnh "nhảy". Bộ dự đoán không có lý do gì để ngạc nhiên hơn.

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Kết quả chính | Liên quan |
|---|---|---|---|
| wav2vec 2.0, Baevski+ ([2006.11477](https://arxiv.org/abs/2006.11477)) | 2020 | InfoNCE trên mã lượng tử hoá ở khung bị che (≈ 49 % khung), κ = 0,1 | định nghĩa điểm |
| Ravuri, Cooper, Yamagishi — *Uncertainty as a predictor* ([2312.15616](https://arxiv.org/abs/2312.15616)) | 2023 | Entropy / max logit của xác suất contrastive (wav2vec, không học thêm) cho **SRCC ≈ 0,70** với MOS ở VoiceMOS 2022, so với ≈ 0,92 của baseline có giám sát. wav2vec (v1) contrastive tốt hơn wav2vec2 | bằng chứng gần nhất: đầu tiền huấn luyện đo được **chất lượng toàn câu**; không định vị |
| SpeechLMScore, Maiti+ ([2212.04559](https://arxiv.org/abs/2212.04559), ICASSP 2023) | 2022–23 | log-prob trung bình của chuỗi token HuBERT dưới unit-LM, tương quan với MOS (VC / TTS / SE) | mức câu |
| VQScore, Fu+ ([2402.16321](https://arxiv.org/abs/2402.16321), ICLR 2024) | 2024 | sai số lượng tử của VQ-VAE học trên lời sạch; vượt SpeechLMScore (0,716 vs 0,708) và nêu rằng **suy giảm nhỏ không làm đổi token**, nên perplexity không thấy | lý do token / codebook mù với vi gián đoạn |
| Liu, Shi, Wang — zero-shot APA bằng HuBERT masked prediction ([2305.19563](https://arxiv.org/abs/2305.19563), Interspeech 2023) | 2023 | che rồi đếm token HuBERT khôi phục sai; ngang hồi quy có giám sát trên speechocean762 | masked-prediction zero-shot dùng được ở mức đoạn, nhưng cho **nội dung phát âm** |
| Discrete-token surprisal APA ([2606.19910](https://arxiv.org/abs/2606.19910), Interspeech 2026) | 2026 | PCC 0,60 → 0,66 (có văn bản) | như trên |
| Trajectory dynamics one-class ([2608.13817](https://arxiv.org/abs/2608.13817)) | 2026 | LSTM dự đoán khung kế tiếp chỉ học trên lời thật, đặt trên SSL anti-deepfake; DE2024 tầng 1 one-class EER 30,35 %; **không thử partial spoof** | họ hàng của «bất ngờ Ridge» đã đóng |
| TRACE ([2604.01083](https://arxiv.org/abs/2604.01083)) | 2026 | bước nhảy embedding không học, PartialSpoof EER 8 % | **P4 đã đóng** (§19.C: AUC ≤ 0,56 ở mọi tầng) |
| GRIDS / LID theo tầng ([2605.02715](https://arxiv.org/abs/2605.02715)) | 2026 | AUROC 0,78–1,00 cho ồn / đối kháng, mức câu | mức câu, nhiễu toàn cục |

- **Không tìm thấy bài nào** dùng loss tiền huấn luyện SSL để định vị mối nối hay partial spoof (đã tra 5 truy vấn). Đây là ô trống, nhưng cũng có nghĩa là không có bằng chứng nào ủng hộ.
- **Mã / mô hình có đầu tiền huấn luyện:**
  - `facebook/wav2vec2-xls-r-300m` (Apache-2.0, 128 ngôn ngữ có vi): `Wav2Vec2ForPreTraining` nạp đủ quantizer, **đã kiểm** trong phiên này.
  - `facebook/wav2vec2-base` (Apache-2.0, chỉ en).
  - `nguyenvulebinh/wav2vec2-base-vi` (CC-BY-NC-4.0, không dùng thương mại được): chưa kiểm có quantizer hay không.
  - HuBERT / WavLM bản HF **không có** `final_proj` / `label_embs`. Checkpoint fairseq HuBERT và mHuBERT-147 (CC-BY-NC-SA-4.0) có thể còn đầu này, chưa kiểm.
  - Cả hai mô hình hệ thống đang có trong cache (Gustking deepfake, nguyenvulebinh-250h CTC) **không có quantizer**.

## 4. Thăm dò
**Thiết lập.**
- Mô hình: XLS-R 300M tiền huấn luyện (24 tầng + quantizer).
- Bộ thử: `p4_xoakhop_mophong` (nối khớp dạng sóng `sox splice`). Đây đúng là bộ mà verify_v1 chỉ bắt được xoá 7 % / 4 %, chèn 21 % / 29 %.
- Đối chứng: **cùng thời điểm trên tệp gốc** (`host_file` = `nguyen_ban` natvi / naten): cùng người, cùng bản ghi, cùng ngữ cảnh trái, nối tiếp tự nhiên. Đây là đối chứng khớp chặt nhất và có lợi nhất cho hướng này.
- Cửa 3 s quanh điểm, một lượt chạy, che các khối 10 khung xen kẽ (≈ 50 % như lúc tiền huấn luyện), khối chứa điểm nằm giữa.
- Mẫu: seed 0, hết giờ sau 81/125 cửa. Xoá được 27 cặp (vi 14, en 13). Chèn được 9 tệp (vi 5, en 4), mỗi tệp 2 mối nên có 18 mối, so với 9 điểm gốc.
- Mốc so sánh: điểm fuse1 tại cùng vị trí (max ±0,25 s, cột xoá cho xoá, cột ghép cho chèn). Tệp sửa lấy từ `fuse1_p4_xoakhop_mophong.pkl`, tệp gốc lấy từ OOF `boundary_oof_fuse1.pkl`.

**Kết quả (AUC mối nối vs gốc cùng vị trí, CI 95 % bootstrap theo cặp, 2 000 lần):**
| | xoá nối khớp (27 cặp) | chèn nối khớp (9 tệp, 18 mối) |
|---|---|---|
| `−cos(c_t, q_t)` khối che | **0,619** [0,528; 0,717] (vi 0,668 · en 0,604) | 0,685 [0,494; 0,889] |
| `s_max` (InfoNCE) | 0,601 [0,466; 0,739] | 0,654 [0,444; 0,852] |
| `s_mean` | 0,565 (thắng cặp 56 %) | 0,660 |
| **z / hạng của khối mối nối so với các khối khác trong cùng cửa** | **0,510 / 0,514** | 0,611 / 0,599 |
| fuse1 cùng vị trí | **0,796** [0,679; 0,899] | **0,969** [0,87; 1,0] |
| tổ hợp hạng fuse1 + `−cos` | 0,730 (< fuse1) | 0,877 (< fuse1) |
| Spearman(`s_mean`, verify_v1) trên mối nối | 0,00 | |

(Cột verify_v1 tại cùng vị trí ra 0,43 / 0,81, nhưng điểm tệp sửa và điểm OOF tệp gốc lấy từ hai lần chấm khác nhau, nên không dùng để so.)

**Đọc kết quả.**
1. **Có tín hiệu, nhưng yếu.** `−cos` cho AUC 0,62 với cận dưới CI 0,53, ngang cỡ TRACE (≤ 0,56) và cùng họ «khả năng dự đoán embedding».
2. **Không định vị được.** z và hạng ≈ 0,51 ở xoá: khối chứa mối nối không bất ngờ hơn các khối khác trong cùng cửa 3 s. Ngân sách 0,5 % lấy ngưỡng từ max cả tệp thật, nên một đặc trưng không nổi lên trong chính cửa của nó sẽ bắt gần 0 %.
3. **Không bổ sung cho fuse1.** Trộn hạng làm AUC giảm (0,80 → 0,73 và 0,97 → 0,88), dù tương quan với verify_v1 bằng 0: độc lập nhưng quá yếu.
4. **Tốc độ.** 81 cửa 3 s mất 564 s, tức ≈ 7 s mỗi lượt cửa 3 s khi máy tải 75 trên 40 nhân, 2 luồng. RTF một lượt ≈ 2,3 trong điều kiện này.

## 5. Khớp lỗ nào của P4
Hướng nhắm vào `xoa_ky` và `noi_khop`, và trên lý thuyết cả `vang` / `kenh_ung_dung`, vì đây là tín hiệu ở mức ngữ âm. Thăm dò cho thấy hướng **không lấp được** lỗ `noi_khop`: tín hiệu ở mối nối không nổi lên trong tệp. Vang và kênh không được thử, vì đã không qua được bước sạch.

## 6. Khác gì các hướng đã đóng
- **«Độ bất ngờ» Ridge (H3):** Ridge tự học trên PCA64 L12 của mô hình đã fine-tune. Ở đây dùng **đầu tiền huấn luyện gốc**: dự đoán hai phía có che, mục tiêu là mã lượng tử, mô hình chưa fine-tune.
- **TRACE (§19.C):** TRACE đo khoảng cách giữa các khung kề. Ở đây đo sai số dự đoán có che.
- Khác cơ chế như vậy, nhưng kết quả **cùng hướng**: tín hiệu dự đoán ngữ cảnh tại mối nối sạch gần như ngẫu nhiên khi so trong cùng tệp. Đây là lần thứ ba họ «khả năng dự đoán biểu diễn SSL» thất bại ở P4.

## 7. Cách thử trong khung P4 (nếu vẫn muốn)
- Đưa vào làm 1–2 đặc trưng thêm cho HGB của verify_v1 tại ≤ 8 ứng viên / kênh: `−cos`, `s_max` và hiệu trái / phải. Không dùng làm đề cử, vì bài học `fz` là thêm ứng viên yếu thì vu oan tăng.
- Đo theo đúng thước: OOF 5 fold theo người trên 9 010 tệp natvi / naten; ngansach3, báo 3 dòng; chấm thêm `p4_xoakhop_mophong`, `p4_dieukien`, `p4_dieukien_kenh`.
- Điều kiện nhận: dòng (b) không giảm, vu oan không tăng.
- Ngưỡng thử trước khi bỏ công: trên `p4_xoakhop_mophong`, z trong tệp phải có AUC ≥ 0,70. Thăm dò hiện chỉ được 0,51.

## 8. Chi phí
- **Đo đầy đủ:** XLS-R 300M 24 tầng trên ≈ 9 000 tệp cùng các bộ P4 cần ≈ 1–2 GPU-h, cộng 1 ngày viết mã.
- **Sản phẩm:** chạy thêm nguyên một XLS-R 300M đến tầng 24. Hệ thống đang dùng bản fine-tune cắt ở tầng 12 nên không chia sẻ được, và quantizer gắn với trọng số tiền huấn luyện. Ước RTF trên 4 nhân CPU ≈ 0,3–0,5 cho mỗi lượt cả tệp (suy từ số đo khi máy đầy tải; chưa đo khi máy rảnh), gấp **5–8 lần** ngân sách 0,06. wav2vec2-base (95 M) rẻ hơn ≈ 3 lần nhưng chỉ có en, vẫn vượt ngân sách. Bản vi của nguyenvulebinh lại vướng giấy phép NC.

## 9. Rủi ro
- RTF vượt trần là chắc chắn.
- Tín hiệu yếu và không định vị được (đã đo).
- n thăm dò nhỏ (27 + 9). CI của `−cos` rộng ±0,1, nhưng z ≈ 0,51 thì khó lật thành ≥ 0,70.
- Đặc trưng có thể bắt theo nội dung ngữ âm. Không trái luật «không dùng nghĩa câu», nhưng sát ranh.
- Đầu HuBERT / WavLM không tải được từ HF. Muốn dùng phải lấy checkpoint fairseq, chưa kiểm.

## 10. Kết luận: **đóng**
Đầu tiền huấn luyện wav2vec2 / XLS-R tải được và chạy được zero-shot. Tại mối nối khớp dạng sóng, nó cho AUC cục bộ 0,62 (xoá) và 0,69 (chèn) so với cùng vị trí trên tệp gốc. Nhưng nó **không nổi lên trong chính tệp** (z AUC 0,51), yếu hơn fuse1 tại cùng điểm (0,80 / 0,97), trộn vào còn làm hại, và đòi một XLS-R 300M thứ hai, vượt RTF 0,06 nhiều lần. Kết quả này khớp với TRACE và Ridge-surprise đã đóng: biểu diễn SSL mã hoá nội dung ngữ âm và không thấy mối nối «sạch». Chỉ nên mở lại nếu một mô hình có đầu tiền huấn luyện **nhỏ** (≤ 95 M, giấy phép dùng được) cho z trong tệp ≥ 0,70 trên `p4_xoakhop_mophong`.
