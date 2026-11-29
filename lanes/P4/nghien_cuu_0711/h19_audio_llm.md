# h19 — Mô hình nền âm thanh lớn / audio-LLM (Whisper encoder, BEATs, CLAP, Qwen2-Audio, SALMONN) làm đặc trưng hoặc kiểm chứng tầng hai

> Agent h19, đợt nghiên cứu 07/11/2026. Số ở §4 là **thăm dò**: CPU, 2 luồng, tổng ≈ 6 phút, máy đang tải 65–92 / 40 nhân. Không phải số chính thức. Không dùng `p4_suatay_claude`, không mở bộ nghe mù.
> Mã và số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h19_audio_llm/`. Gồm `probe.py` (nối khớp), `probe2.py` (bộ sinh nhóm, sạch và vang), `phan_tich.py`, `phan_tich2.py`, `kq_xoakhop.txt`, `kq_nat_vang.txt`, `rows_*.json`.

**Kết luận một dòng: THẤP. Riêng audio-LLM làm kiểm chứng viên thì ĐÓNG.** Tôi so 13 tầng Whisper-small encoder tại mối nối thật với cùng vị trí trên tệp gốc (cùng ngữ cảnh trái). Tín hiệu ngang XLS-R L12 mà `verify_v1` đã dùng, không hơn: AUC 0,60–0,76 so với 0,58–0,84. Cộng vào `verify_v1`, TPR ở FPR 5 % còn **giảm** (0,54 → 0,39). Dưới vang RT60 ≥ 0,5 s, tín hiệu về ngẫu nhiên (AUC 0,47–0,57). Audio-LLM thì có ba vấn đề, cả ba đều có bằng chứng tài liệu: zero-shot ≈ ngẫu nhiên và lệch về «giả»; khi tinh chỉnh, phần định vị dựa gần hết vào detector khung đi kèm; và nó dùng **nội dung lời**, trái Scope. Thêm vào đó, nó vượt ngân sách RTF ≥ 50 lần.

## 1. Ý tưởng
Hai cách dùng mô hình nền lớn đã huấn luyện sẵn, đúng luật «đóng băng hoặc học đầu nhỏ»:
- **(A) Đặc trưng cho kiểm chứng viên tầng hai.** Tại ≤ 8 ứng viên / kênh / tệp do fuse1 đề cử, cắt cửa ~1,2 s. Lấy biểu diễn của một mô hình khác họ XLS-R, rồi đưa thống kê trái/phải hoặc bước nhảy vào HGB của `verify_v1`. Các ứng viên:
  - Whisper encoder: học giám sát yếu ASR trên 680 k giờ đa ngôn ngữ, có tiếng Việt, khung 20 ms.
  - BEATs: học sự kiện âm thanh, patch 160 ms.
  - CLAP / HTSAT: nhúng mức clip, cửa 10 s.
- **(B) Audio-LLM làm trọng tài.** Cho Qwen2-Audio / SALMONN / Qwen2.5-Omni nghe đoạn quanh ứng viên và hỏi «có vết cắt / nối không». Có thể zero-shot, hoặc LoRA kiểu ALLM4ADD / PELM. Câu trả lời dùng làm điểm hoặc làm câu giải thích cho `signs.py`.

## 2. Cơ chế (vì sao *có thể* bắt được cái verify_v1 bỏ sót) và vì sao trên thực tế không
- **Giả thuyết ủng hộ:** mỗi mô hình nền học một mục tiêu khác: Whisper học ASR bền ồn và kênh, BEATs học cảnh âm. Có thể chúng giữ lại thông tin mối nối mà XLS-R L12 PCA64 đã mất dưới vang / băng hẹp (§19.G: «thông tin mối nối đã mất trong biểu diễn đóng băng»). Tầng cao của Whisper mã hoá ngữ cảnh âm vị, nên về lý thuyết thấy được đồng cấu âm gãy ở mối xoá.
- **Phản bác (tài liệu + thăm dò):**
  1. Mục tiêu ASR của Whisper được thiết kế để **bất biến** với kênh, ồn và vang. Đó đúng là các vết mà mối nối «sạch» còn để lại, nên Whisper bỏ đúng thứ P4 cần. TRACE 2026 đo được Whisper-Base yếu nhất trong 6 encoder đóng băng cho bước nhảy tại mối nối. Thăm dò của nhóm (§4) cho thấy tầng tốt nhất của Whisper là **L0–L2**, tức gần phổ. Các tầng ngữ cảnh L6–L9 ở AUC ≈ 0,50: lời nói tự nhiên vốn nối từ tuỳ ý, nên xoá một từ ở chỗ lặng không tạo bất thường ở mức ngữ âm học cao.
  2. BEATs / CLAP có độ phân giải 160 ms – 10 s, không đặt được mốc 20 ms (Req 10 ≤ 500 ms thì được). Trên lời nói, BEATs kém các SSL lời nói: EER 19,2 % so với WavLM-base 9,9 % (ASVspoof5). Thứ BEATs / CLAP có thể thấy là **khác cảnh / thiết bị** giữa hai mảnh. Đó là hướng h12 (nhúng người nói / thiết bị), và 79 % ghép vi là cùng bản ghi (h13 §2).
  3. Audio-LLM: phần âm học của nó chính là một encoder Whisper-large (Qwen2-Audio, SALMONN) cộng một LLM. Phần LLM không thêm bằng chứng âm học. Nó thêm **mô hình ngôn ngữ**, tức đoán từ nội dung. Tài liệu đo được việc này (§3: chỉ đọc bản ghi lời mà định vị từ giả đạt WordF1 83,6 %). Scope P4 cấm đúng điều này: không dùng nghĩa câu để kết luận.

## 3. Bằng chứng (tài liệu + mã)
| nguồn | năm | kết quả chính | ý nghĩa cho P4 |
|---|---|---|---|
| Dutta, Ranjan, Sathvik, Vatsa, Singh, «Can Quantized Audio Language Models Perform Zero-Shot Spoofing Detection?», Interspeech — [ISCA](https://www.isca-archive.org/interspeech_2025/dutta25b_interspeech.html) | 2025 | GAMA, LTU-AS, MERaLiON, Qwen-Audio, SALMONN zero-shot trên ASVspoof2019 / ITW / WaveFake: **lệch nặng về «giả», balanced accuracy ≈ ngẫu nhiên**; INT8 làm lệch nặng hơn, FP16 ≈ FP32 | Zero-shot = vu oan hàng loạt; không dùng được ở ngân sách 0,5 % |
| Gu, Yi+ «ALLM4ADD» — [arXiv 2505.11079](https://arxiv.org/abs/2505.11079) | 2025 | Zero-shot Qwen-Audio / Qwen2-Audio «không hiệu quả». LoRA Qwen-Audio-Chat (encoder Whisper học cùng) đạt EER 0,41 % ASVspoof2019 LA (AASIST 0,83 %); 1/16 dữ liệu 2,45 % | Chỉ là phân loại **cả câu, TTS / VC**; không có ghép thật–thật, không định vị |
| Xue+ «PELM: Prior-Enhanced Audio LLMs» — [arXiv 2601.21463](https://arxiv.org/abs/2601.21463), dữ liệu [AiEdit](https://huggingface.co/datasets/JunXueTech/AiEdit) | 2026 | Qwen2.5-Omni-3B + prior từ detector khung **BAM (WavLM)**. Định vị EER 0,57 % HumanEdit (PartialSpoof) / 9,28 % AiEdit, BAM riêng 3,78 / 15,89 %. **Bỏ prior: EER 18,77 % / 35,80 %**; chỉ có prior: 0,49 / 9,41 %. Qwen2-Audio-7B tinh chỉnh cùng cách: 44,88 % trên AiEdit | Phần định vị gần như **toàn bộ đến từ detector khung**. LLM là bộ chấm lại, giống vai trò `verify_v1` (HGB), nhưng nặng gấp vạn lần |
| Zhang, Thebaud, Cai, Khudanpur, Povey+ «Can LLMs Help Localize Fake Words in Partially Fake Speech?» — [arXiv 2603.11205](https://arxiv.org/abs/2603.11205) | 2026 | TinyLlama-1.1B + WavLM-base+ (LoRA). PartialEdit WordF1: chỉ âm thanh 54,1 %, **chỉ bản ghi lời 83,6 %**, cả hai 90,8 %. Mô hình học mẹo «đổi từ tích cực ↔ tiêu cực» của bộ sinh. Chéo miền AV1M → PartialEdit 0,04–0,09 % | LLM thắng **nhờ nội dung**, trái Scope. Bộ `p4_suatay_claude` cũng sửa theo nghĩa (thêm / bỏ phủ định, đổi số, tên), nên một trọng tài LLM sẽ **trông tốt giả** trên T4.7 |
| Xu+ «ThinkOmni» (ACM MM 2026) — [arXiv 2607.26553](https://arxiv.org/abs/2607.26553) | 2026 | LLM đa phương thức suy luận + định vị, bộ FACoT 100 k; tóm tắt báo «tổng quát chéo bộ tốt» | Chỉ đọc tóm tắt, **chưa có số**; không rõ có ghép thật–thật hay không |
| Khan+ TRACE (CVPRW 2026) — [arXiv 2604.01083](https://arxiv.org/abs/2604.01083) | 2026 | Bước nhảy embedding không huấn luyện, PartialSpoof EER theo encoder (tầng tốt nhất): WavLM-L 11,07 % (L18), WavLM-B 12,43 %, HuBERT-L 14,82 %, XLS-R 19,31 % (L20), w2v2-B 21,14 %, **Whisper-Base 27,83 % (L4), kém nhất** | Whisper là encoder tệ nhất cho bước nhảy tại mối nối. TRACE trên XLS-R đã đóng ở P4 (§19.C) |
| Kawa, Plata, Czuba, Szymański, Syga — [arXiv 2306.01428](https://arxiv.org/abs/2306.01428), mã [deepfake-whisper-features](https://github.com/piotrkawa/deepfake-whisper-features) | 2023 | Whisper tiny.en encoder + MFCC làm đầu vào LCNN / MesoNet: EER In-the-Wild giảm 21 % tương đối | Lợi ở **TTS cả câu**, không phải mối nối thật–thật |
| Combei+ «WavLM model ensemble for audio deepfake detection» — [arXiv 2408.07414](https://arxiv.org/abs/2408.07414) | 2024 | ASVspoof5: BEATs 19,23 % EER, WavLM-base 9,93 %, w2v2-base 13,33 % | Mô hình nền «âm thanh chung» kém SSL lời nói trên bài lời nói |
| BUT, ESDD 2026 — [arXiv 2512.08319](https://arxiv.org/abs/2512.08319) | 2025 | BEATs / EAT / Dasheng ≈ 0 % EER dev cho deepfake **âm thanh môi trường**; WavLM 4,75 % | BEATs mạnh ở cảnh âm, không ở lời nói. Chỉ có ích nếu donor khác cảnh (h12) |
| TimeAudio (11/2025), TimePro-RL, TAG-Bench (09/2026) | 2025–26 | LALM kém ở mốc onset / offset, hay bịa mốc, tỉ lệ «không đọc được đầu ra» cao | Chỉ đọc tóm tắt. Không có lý do tin LLM đặt được mốc ≤ 500 ms tốt hơn detector khung |

Giấy phép theo trang mô hình (chưa kiểm lại từng tệp): Whisper MIT; Qwen2-Audio / Qwen2.5-Omni Apache-2.0; BEATs (microsoft/unilm) MIT; LAION-CLAP CC0 (mã) / Apache (trọng số HF); SALMONN Apache-2.0 nhưng kéo theo trọng số Vicuna (giấy phép LLaMA). AiEdit chưa rõ giấy phép.

**Có bằng chứng và suy đoán, tách riêng:**
- *Có bằng chứng:*
  - audio-LLM zero-shot ≈ ngẫu nhiên và lệch về «giả»;
  - định vị của audio-LLM dựa vào prior khung;
  - LLM dùng nội dung;
  - Whisper yếu nhất cho bước nhảy mối nối trên PartialSpoof;
  - BEATs kém SSL lời nói trên lời nói.
- *Suy đoán của tôi:* trên ghép thật–thật cùng bản ghi tiếng Việt, audio-LLM tinh chỉnh không vượt `verify_v1`, vì chưa ai đo bài này. Ước RTF ở §7 là tính tay.

## 4. Thăm dò (CPU, 2 luồng, ≈ 6 phút; không phải số chính thức)
**Thiết kế.** Mỗi cặp gồm:
- *dương*: mối nối thật đầu tiên trong tệp sửa (xoá: `joint`; ghép: `start`);
- *âm*: **cùng thời điểm trên tệp gốc** `nguyen_ban` của chính tệp đó. Ngữ cảnh trái trùng mẫu (đã kiểm sai khác < 5 % biên độ trên 0,54 s trước mốc). Phía phải là lời tự nhiên, gồm từ bị xoá hoặc từ bị thay.

Đây là đối chứng chặt nhất cho câu hỏi «biểu diễn có thấy nối không».

Cách tính:
- Whisper-small encoder (cache sẵn, `openai/whisper-small`), cửa 1,2 s quanh mốc, cắt `embed_positions` còn 60 khung (20 ms), lấy 13 trạng thái ẩn.
- Mỗi tầng hai thống kê:
  - *jump*: 1 − cos(trung bình 180 ms trái, 180 ms phải);
  - *trace*: max 1 − cos khung kề ±100 ms trừ trung vị cửa.
- So với cùng thống kê trên khung XLS-R L12 PCA64 có sẵn và với điểm `verify_v1` (max ±250 ms; OOF `fcombo_p4_xoakhop_mophong.pkl` / `oof_verify_v1.pkl`).
- LR = hồi quy logistic 26 đặc trưng Whisper, GroupKFold 5 theo `person`.
- TPR@5 % = tỉ lệ dương vượt phân vị 95 % của âm *cùng nhóm*. Đây là thước cục bộ, **không** phải ngân sách 0,5 % theo max tệp.

**(a) `p4_xoakhop_mophong`** (nối khớp dạng sóng, bậc khó). 179 cặp: vi đủ 125 ca, en lấy ngẫu nhiên 75 (seed 0); xoá vi 41 · xoá en 16 · ghép vi 71 · ghép en 51.

| nhóm | `verify_v1` AUC (TPR@5 %) | XLS-R L12 jump | Whisper jump, tầng tốt nhất | Whisper LR 26 đt | v1 + Whisper LR (TPR@5 %) so với v1 LR |
|---|---|---|---|---|---|
| xoá vi | 0,43* (0,44) | 0,610 | 0,609 (L0); trace max 0,68 | 0,502 | 0,558 (0,20) so với 0,576 (0,41) |
| xoá en (n 16) | 0,31* (0,31) | **0,840** | 0,762 (L12) | — | — |
| ghép vi | **0,794** (0,63) | 0,583 | 0,634 (L0) | 0,681 | 0,741 (0,37) so với 0,756 (0,59) |
| ghép en | **0,814** (0,63) | 0,701 | 0,712 (L0) | 0,699 | 0,783 (0,31) so với 0,801 (0,55) |
| tất cả | 0,672 (0,56) | 0,649 | 0,657 (L0) | 0,698 | 0,761 (**0,39**) so với 0,712 (**0,54**) |

\* Ở xoá, `verify_v1` bằng 0 ngoài đỉnh đề cử (trung vị 0 ở cả dương lẫn âm), nên AUC bị hoà chi phối. TPR@5 % ở đây ≈ «có đề cử gần mốc». Đọc cột ghép và bảng (b) thay cho dòng này.

AUC jump theo tầng Whisper (cả 179 cặp), L0 → L12: 0,66 0,64 0,62 0,61 0,59 0,57 **0,52 0,49 0,52** 0,53 0,55 0,54 0,57. Tín hiệu nằm ở tầng gần phổ (vết nối), **không** ở tầng ngữ cảnh.

**(b) Bộ sinh nhóm natvi / naten, `xoa_loi` mức thường** (fade 0 / 5 / 20 ms: 21 / 33 / 26 ca), 40 cặp vi + 40 en, không VSS. Mỗi cặp chấm **sạch** và **qua vang**: cùng một RIR ngẫu nhiên từ `rir_bank.npz` với RT60 ≥ 0,5 s, áp cho cả tệp sửa lẫn tệp gốc.

| | `verify_v1` sạch AUC (TPR@5 %) | XLS-R L12 jump sạch | Whisper jump L0 sạch → vang | Whisper tầng tốt nhất vang | Whisper LR sạch (TPR@5 %) | LR học + chấm trên vang (TPR@5 %) |
|---|---|---|---|---|---|---|
| vi | **0,859** (0,65) | 0,621 | 0,600 → **0,496** | 0,581 (L12) | 0,644 (0,25) | **0,469** (0,05) |
| en | **0,950** (0,90) | 0,661 | 0,637 → **0,522** | 0,598 (L12) | 0,749 (0,38) | **0,503** (0,05) |
| cả hai | 0,910 (0,84) | 0,641 | 0,616 → 0,513 | 0,583 | 0,746 (0,30) | 0,521 (0,10) |

**Đọc:**
1. Whisper-small chứa tín hiệu mối nối **cùng cỡ** XLS-R L12, và cùng loại: tầng thấp, tức bất liên tục phổ tại seam. Đây đúng là thứ `verify_v1` đã có qua khung XLS-R trái/phải và 44 đặc trưng. Ở vùng chính xác cao, nơi ngân sách 0,5 % quyết định, thêm Whisper **làm giảm** TPR ở mọi nhóm đo được.
2. Dưới vang RT60 ≥ 0,5 s, Whisper về ngẫu nhiên kể cả khi học trên chính dữ liệu vang (LR 0,47–0,50). Huấn luyện ASR bền vang **không** giữ thông tin mối nối, giống XLS-R (§19.C, §19.G). Lỗ vang không được lấp.
3. Tầng ngữ cảnh (L6–L9) ≈ 0,50 trên cả hai bộ. Không có dấu hiệu «đồng cấu âm / mạch ngữ âm gãy» mà một encoder ASR nhìn thấy được ở mối xoá. Đây cũng là bằng chứng gián tiếp cho h15: ở mức biểu diễn ASR, xoá một từ tại chỗ lặng trông như lời tự nhiên.
4. Giới hạn của thăm dò:
   - n nhỏ, SE AUC ≈ 0,04–0,07; xoá en khớp dạng sóng chỉ 16 cặp.
   - Chỉ thử Whisper-small. BEATs / CLAP không có sẵn trong bộ đệm nên không thử; theo tài liệu thì chúng yếu hơn ở lời nói (§3).
   - **Kênh ứng dụng chưa đo**: 36 cặp app khớp được trong natvi / naten nhưng không có OOF `verify_v1` để so.
   - Cửa 1,2 s với vị trí cắt ngắn không phải điều kiện huấn luyện của Whisper (30 s). Cách này whisper.cpp vẫn dùng (`audio_ctx`) và có thể làm yếu tầng cao một chút.

## 5. Khớp lỗ nào của P4
Về danh nghĩa nhắm: `xoa_ky` (đồng cấu âm), `noi_khop`, `vang`, `kenh_ung_dung` (biểu diễn bền hơn), `suatay_kieu_nguoi`.

Thực tế đo được:
- `noi_khop`: không hơn XLS-R.
- `vang`: ≈ ngẫu nhiên.
- `xoa_ky`, đồng cấu âm: không có tín hiệu ở tầng ngữ cảnh.
- `kenh_ung_dung`: chưa đo.
- `suatay_kieu_nguoi`: audio-LLM có nguy cơ *ăn gian* bằng nội dung (§6).

Không có lỗ nào được lấp có bằng chứng.

## 6. Khác gì các hướng đã đóng
- (A) jump / trace không huấn luyện trên Whisper chính là **TRACE trên encoder khác**. TRACE trên XLS-R tầng 3–24 đã đóng (§19.C). Điểm khác duy nhất là mục tiêu tiền huấn luyện (ASR giám sát yếu so với contrastive SSL). Thăm dò cho thấy điểm khác đó không đổi kết quả, và tài liệu (TRACE) xếp Whisper kém nhất.
- (A) LR / HGB trên nhiều tầng Whisper gần với «HGB trên XLS-R PCA64» và «khung XLS-R trái/phải» trong `verify_v1`. Khác ở nguồn biểu diễn, nhưng tín hiệu trùng: tầng thấp, tức seam.
- (B) audio-LLM là cơ chế mới với P4 (chấm bằng mô hình sinh văn bản). Tài liệu chỉ ra phần âm học của nó là encoder Whisper-large cộng prior khung. Phần thêm vào là mô hình ngôn ngữ, mà đó là thứ Scope cấm. Như vậy (B) không thêm cơ chế âm học nào mà (A) chưa có.

## 7. Cách thử trong khung P4 (nếu vẫn muốn làm, không khuyến nghị)
- **(A) tối thiểu, 1 ngày CPU:**
  - Trích Whisper-**base / tiny** encoder (rẻ hơn small 4–10×) tại các đỉnh fuse1 đã đề cử của 9 010 tệp natvi / naten.
  - Thêm 2 × 13 đặc trưng vào HGB `verify_v1` (`cham_bo_moi --ban vwh`). OOF 5 fold theo người, `ghep_thu` ngansach3, 3 dòng, T4.5 (`p4_dieukien`, `p4_dieukien_kenh`), `p4_xoakhop_mophong`.
  - Tiêu chí: 7a / 7b (b) tăng và vu oan không tăng. Đo riêng `p4_dieukien_kenh`, vì đó là ô duy nhất thăm dò chưa phủ.
  - Kỳ vọng theo thăm dò: không đạt. Kết cục giống 35 đặc trưng tay và đặc trưng ngôn điệu.
- **(B)** không làm trong gói nộp. Nếu muốn có dữ liệu cho bài báo: zero-shot Qwen2-Audio-7B trên ~100 cặp (a), chạy GPU (được phép khi thử, không được trong gói). Báo balanced accuracy và tỉ lệ «có vết cắt» trên tệp **thật**, để đo trực tiếp độ lệch vu oan theo Dutta 2025. Nếu báo, phải kèm phép thử «chỉ bản ghi lời» (ASR → LLM text-only) để tách phần nội dung.
- **RTF.** Đo được: Whisper-small encoder **0,37 s / cửa 1,2 s** (2 luồng, máy tải nặng). Với 16 cửa trên một tệp 10 s, RTF ≈ 0,6 ở 2 luồng; ước ≈ 0,15–0,2 ở 4 nhân rảnh, tức **3× ngân sách 0,06** (`verify_v1` hiện chỉ 0,0013–0,0025). Whisper-tiny có thể vừa ngân sách nhưng còn yếu hơn. Audio-LLM 7B trên CPU, ước tay: encoder Whisper-large-v3 (~0,6 B) + prefill ~70 token × 8 B ≈ 2–3 TFLOP / truy vấn, khoảng 20–40 s / truy vấn trên 4 nhân. 16 truy vấn / tệp 10 s cho RTF ≈ 30–60; 1 truy vấn / tệp vẫn RTF ≈ 2–4. **Vượt ngân sách 50–1 000 lần.**

## 8. Chi phí
- (A): ~1 ngày (trích ~9 k tệp × 16 cửa ≈ 150 k cửa, khoảng 1–2 giờ trên vài GPU hoặc ~1 đêm CPU nhiều nhân; học HGB vài phút).
- (B) thử zero-shot trên GPU: 0,5 ngày, 15 GB VRAM cho bản 7B FP16 (2080 Ti 11 GB thì phải 8-bit, mà INT8 làm lệch nặng hơn theo Dutta 2025).
- Gói nộp: thêm 250 MB (whisper-small) đến 16 GB (7B).

## 9. Rủi ro
- **Vu oan.** Audio-LLM zero-shot lệch về «giả» (Dutta 2025). Ở ngân sách 0,5 %, chỉ cần lệch nhỏ là hỏng Req 4. VSS (talk show, nhạc hiệu, cười, vỗ tay) đúng là loại âm thanh dễ bị LLM «nghe ra» vết cắt.
- **Vi phạm Scope và rò nội dung.** LLM định vị từ giả nhờ nghĩa (WordF1 83,6 % khi chỉ đọc bản ghi lời). Bộ T4.7 `p4_suatay_claude` được sửa theo nghĩa (phủ định, số, tên), nên trọng tài LLM sẽ cho số T4.7 đẹp mà không phải dấu vết kỹ thuật. Đó là lỗi đánh giá khó phát hiện. Tệp thật có câu «lạ» (nói nhịu, đổi ý giữa câu) sẽ bị vu oan.
- **Hồ sơ bịa.** Dùng LLM viết lời giải thích trong `signs.py` có nguy cơ bịa bằng chứng («nghe thấy tiếng click ở 2,3 s»). P1 không kiểm được.
- **RTF:** §7.
- **Tầng ngữ cảnh của encoder ASR bất biến với mối xoá** (thăm dò §4): ngay cả khi tinh chỉnh, khó kỳ vọng nó học được thứ nó được dạy để bỏ qua.

## 10. Kết luận
- **(B) Audio-LLM (Qwen2-Audio, SALMONN, Qwen2.5-Omni) làm kiểm chứng tầng hai hoặc trọng tài: ĐÓNG.** Bốn lý do:
  1. zero-shot ≈ ngẫu nhiên và lệch về vu oan;
  2. khi tinh chỉnh thì định vị dựa vào detector khung (PELM bỏ prior: EER 0,55 → 18,8 %), tức không cứu được ca fuse1 không đề cử;
  3. dùng nội dung, trái Scope;
  4. RTF vượt 50–1 000×.
- **(A) Mô hình nền lớn làm đặc trưng (Whisper encoder; BEATs / CLAP theo tài liệu): THẤP.**
  - Thăm dò: Whisper-small ngang XLS-R L12, cùng loại tín hiệu seam ở tầng thấp. Cộng vào `verify_v1` làm giảm TPR ở FPR thấp (0,54 → 0,39).
  - Dưới vang ≈ ngẫu nhiên.
  - TRACE xếp Whisper kém nhất. BEATs kém SSL lời nói trên lời nói.
  - Phần duy nhất chưa đo là **kênh ứng dụng**. Nếu muốn khép hẳn, cách rẻ nhất là chạy (A) với Whisper-base trên `p4_dieukien_kenh` (1 ngày). BEATs / CLAP cho ghép khác bản ghi thì nên gộp vào h12.
- Bài học chung khớp §19–§20: đổi biểu diễn đóng băng sang một mô hình nền khác **không** mang lại thông tin mối nối mới. Mô hình nền lớn được học để bỏ qua kênh, phòng và mạch nối, nên càng bỏ qua đúng thứ P4 cần.
