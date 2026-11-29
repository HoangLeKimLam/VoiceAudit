# h02 — 7b xoá: tầng CHẤM LẠI (verifier) và mục tiêu học cho kênh xoá

*Agent nghiên cứu P4, 09/11/2026. Kết luận: **một hướng đáng thử nhưng hẹp, chỉ cho en** (bộ xử loại mối ghép ↔ xoá ở giải mã: 7b en +0,02…+0,035). **Mục tiêu học** (đuôi, max-tệp, cặp trong tệp) và **8 tín hiệu vật lý mới** ở tầng verify cho kết quả **thấp / đóng**. Lỗ 7b nằm ở **thông tin** và ở **vài tệp thật đặt ngưỡng**, không nằm ở hàm mất mát.*

> Mọi số dưới đây là **thăm dò**: CPU, `nice 19`, 2 luồng, tổng ≈ 14 phút. Dữ liệu là OOF 5 fold theo người nói trên natvi / naten (9 010 tệp có wav, cache `experts/P4/cache/verify_feats.pkl`, 7 170 ứng viên xoá, 1 088 dương). Không chạy `ghep_thu`. Không dùng `p4_suatay_claude`, VSS nghe hay lockbox.
>
> **Bộ chấm xấp xỉ 7b** (`danh_gia.py`):
> - Ngưỡng = phân vị 1 − q của điểm max trên tệp thật cùng ngôn ngữ, lấy ở fold khác. vi dùng dòng (b), tức bỏ VSS cả tệp thật lẫn tệp sửa; en dùng (b1), ngưỡng tính trên mọi tệp thật en.
> - Dòng = đỉnh ≥ ngưỡng, hai đỉnh cách nhau ≥ 0,3 s. Trúng = mốc xoá cách đỉnh ≤ 0,5 s (`req_check` TOL).
> - **Hiệu chuẩn:** fcombo q 0,5 % cho vi (b) **0,380** (chính thức 0,373), en **0,403** (0,390). t5 q 0,4 % cho **0,411 / 0,424** (chính thức 0,401 / 0,408). Như vậy bộ xấp xỉ lệch +0,01…+0,016, đều cả hai phía, nên dùng được để so **chênh**.
> - Đã kiểm tái lập: HGB kênh xoá học lại trên cache khớp `fcombo_v_vbal.pkl` (corr 1,0, |Δ| = 0).
>
> **Sàn nhiễu:** HGB không có subsample nên seed 0 / 1 / 2 cho kết quả y hệt. Đổi `class_weight` ↔ `sample_weight` tương đương làm số dịch ±0,007. SE nhị thức của R ≈ ±0,019 (n ≈ 540–600 mốc). → Chênh < 0,03 **không phân giải được**.
>
> Mã và số thô: scratchpad `…/scratchpad/nc0911/h02/` (`p1…p10*.py`; thư mục này có thể bị dọn).

---

## 1. Chẩn đoán từ số có sẵn (lỗ nằm ở đâu, bao nhiêu điểm)

**1.1 F1 7b bị chặn bởi recall.**
- t5 @ 0,4 %: vi (b) P 0,70 / R 0,29, en P 0,76 / R 0,30.
- Muốn F1 0,65 với P ≈ 0,75 thì cần R ≥ 0,57, tức gấp đôi hiện nay.

**1.2 Phân rã mốc xoá (verify_v1 tái lập @ 0,4 %, mốc tính trong ±0,5 s):**

| | vi (b), 537 mốc | en, 594 mốc |
|---|---|---|
| **không được đề cử** (fuse1 cột 1 không có đỉnh ≥ 0,02 gần mốc) | **31 %** (`xoa_loi_ky` **47 %**) | 15 % (`ky` 32 %) |
| đề cử nhưng dưới ngưỡng | 43 % | **60 %** |
| bắt | 25 % | 25 % |

- Ở các mốc t5 bỏ sót, fuse1 cột xoá trong ±0,5 s có trung vị chỉ **0,031** ở vi (43 % dưới sàn 0,02), so với 0,26 ở en.
- **Hệ quả cho vi:** trần recall của mọi bộ chấm lại là 0,69. Muốn R 0,57 thì phải bắt **83 %** số mốc được đề cử. Không thể làm vậy bằng chấm lại.

**1.3 Precision mất vì nhầm loại, không vì tệp thật.**
- Đỉnh xoá dương giả (FP): vi **44 / 59** và en **41 / 48** nằm ở **mốc ghép**. Chỉ 2 / 4 FP nằm trên tệp thật.
- Chiều ngược lại: ở en, **9,9 %** mốc xoá chỉ được cột GHÉP báo (59 / 594); vi chỉ 1,3 %.
- Trần nếu xử loại hoàn hảo (số học trên t5): en 7b 0,42 → **≈ 0,56**, vi 0,41 → **≈ 0,45**.

**1.4 Ngưỡng do 2–3 tệp thật quyết định.**
- q 0,4 % trên ≈ 465 tệp thật ở fold khác nghĩa là ngưỡng nằm giữa tệp thứ 2 và thứ 3.
- Nếu hạ đúng r tệp thật có điểm max cao nhất (chỉ để chẩn đoán, **không** đề xuất đổi thước):

| | r = 0 | r = 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|
| t5 en 7b | 0,424 | 0,462 | 0,491 | **0,527** | 0,535 | 0,573 |
| t5 vi (b) 7b | 0,411 | 0,414 | 0,416 | 0,413 | 0,418 | 0,440 |

- en: ba tệp VoxPopuli (`n_nguyen_ban_0334 / 0341 / 0538`) đứng hạng **0–2 ở cả 5 bản** (fcombo, t5, vfdt5, ve5, vft3b). Tệp 0341 có rms trái **−55,7 dB** (gần lặng số) so với phải −36,6 dB ở 11,95 / 13,6 s, nhiều khả năng là vết nối thật của khâu cắt / gộp đoạn.
- Vì vậy **khoảng 0,10 trong lỗ 7b en là do ≤ 1 % tệp thật**. Khớp với E6b: học thêm âm VoxPopuli không đẩy các tệp này xuống được.
- vi: đuôi phẳng hơn. Top-10 tệp đổi giữa các bản (trùng 4–7 / 10). 10 / 12 tệp đầu bảng có đỉnh nằm **giữa dòng lời** (vadL = vadR ≈ 1), **không** ở chỗ ngừng.

**1.5 HGB kênh xoá không phải bộ kiểm chứng vật lý.**
- Độ quan trọng hoán vị (giảm AUC dương vs âm tệp thật, trung bình 5 fold):
  - `ratio` (đỉnh này có phải đỉnh cao nhất tệp) **+0,051**
  - `T` (độ dài tệp) **+0,045**
  - fuse1 cột 1 +0,021
  - fuse1 cột 0 tại đỉnh +0,015
  - cột 4 +0,012
  - **Mọi đặc trưng tính từ wav** (sàn nhiễu, MFCC, F0, gián đoạn, flux, VAD, XLS-R trái / phải, Ridge bất ngờ) đều **≤ 0,003**.
- Bỏ 3 cột vị trí / độ dài (t, T − t, T) thì 7b tụt **0,372 → 0,295** (vi) và **0,371 → 0,325** (en).
- Diễn giải: verify xoá là bộ **hiệu chỉnh lại fuse1** theo thứ hạng trong tệp và **số phép thử** (tệp dài có nhiều đỉnh hơn, nên max của tệp thật lớn hơn). Ở vi, độ dài tệp có xoá và tệp thật bằng nhau (AUC 0,51), nên `T` không phải nhãn lọt mà là hiệu chỉnh đa phép thử. Ở en, tệp xoá ngắn hơn (7,1 so với 8,4 s, AUC 0,61), nên có thêm một phần **thiên lệch bộ sinh**.
- **Trả lời câu hỏi chính:** HGB không tách được đỉnh thật khỏi đỉnh giả trên tệp thật, vì AUC dương vs âm khó (top 10 % max tệp thật) ≈ **0,50** (HGB 0,51 vi / 0,50 en). Không đặc trưng nào trong 44 vượt |AUC − 0,5| > 0,2, trừ vị trí (tend 0,31) và fuse1 cột ghép (0,69 / 0,75). Thông tin để tách **không có trong 44 cột**.

## 2. Ý tưởng (xếp hạng)

| # | Ý tưởng | Thăm dò | Xếp |
|---|---|---|---|
| **1** | **Bộ xử loại mối ghép ↔ xoá ở giải mã (chỉ en)**: mỗi đỉnh đã vượt ngưỡng (của cột ghép hoặc cột xoá) được gán lại loại theo p(xoá \| mối) của một HGB nhỏ. Ngưỡng và tập tệp bị báo giữ nguyên | t5 en 7b **0,424 → 0,447** (τ 0,2 / 0,8) / 0,459 (τ 0,5); 7a~ en +0,008…+0,010; vi **−0,01…−0,03** → chỉ bật cho en | **đáng thử (hẹp)** |
| 1b | Như 1 nhưng ở **tầng verify**: mục tiêu «có mối (bất kỳ loại)» × p(xoá \| mối), đề cử từ cả hai cột | trên nền verify_v1: en **0,371 → 0,402–0,433**, vi **0,372 → 0,28–0,32** | thấp (en trùng cơ chế với 1, vi hại) |
| 2 | Mục tiêu học ở tầng verify: trọng số âm tệp thật ×10, âm max-tệp (MIL) ×10, âm ở mốc ghép ×5, **cặp trong tệp** ×5, bỏ nhãn lệch 0,1–0,5 s, tổ hợp | cả 7 biến thể nằm trong **±0,02** quanh nền, dấu vi / en **ngược nhau** (bảng §4.2) | **đóng** |
| 3 | 8 tín hiệu vật lý mới tại mối xoá (nhảy F0, F0 ngoại suy, khe vô thanh, độ dài ngừng, dốc tắt / lên năng lượng, kéo dài cuối ngữ đoạn, tương quan chu kỳ qua mối) | AUC có điều kiện trong dải điểm cao 0,35–0,57; gia tăng AUC +0,003…+0,006; tín hiệu «mạnh» duy nhất là **bẫy bộ sinh** (§4.3) | **đóng** |

## 3. Cơ chế

**Ý tưởng 1.** Mối ghép và mối xoá có cùng dấu vết cục bộ ở mép, nên cả hai cột fuse1 đều bắt được cả hai loại (§1.3). Phân biệt hai loại cần **ngữ cảnh cặp**:
- ghép có hai mép cách ≤ 5 s và một đoạn lạ ở giữa (cột 4 «trong đoạn ghép»);
- xoá chỉ có một mối.

HGB xử loại dùng 44 cột của ứng viên cộng 6 cột cặp lấy từ fuse1: max cột ghép / xoá ở 0,3–5 s hai phía, trung bình cột 4 trong 2 s trái / phải, hiệu và max của hai trung bình đó.
- Kết quả OOF: AUC xử loại **0,897 vi / 0,937 en**. Nếu chỉ tin vào kênh đã đề cử thì đúng 0,71 / 0,67.
- Xử loại chạy **sau** khi đã đặt ngưỡng: không thêm, không bỏ đỉnh nào, nên **vu oan kênh 03 và Req 4 giữ nguyên theo cấu trúc**.
- Lý do vi không được lợi: ở vi, cột ghép hầu như không bắt mốc xoá (1,3 %), nên xử loại chỉ còn chiều xoá → ghép, và chiều này mất 9 TP thật ở p < 0,2.

**Vì sao mục tiêu học (ý 2) không cứu được:**
- Phép so của thước là **liên tệp**: điểm tại mối so với max của 2–3 tệp thật. Mất mát cặp trong tệp chỉ sắp thứ tự trong cùng tệp, tức nhắm sai phép so (V4: vi +0,017, en −0,018).
- Khi trọng số đã nhắm đúng những âm đặt ngưỡng (V1, V2), HGB vẫn không có cột nào tách chúng khỏi dương (§1.5). Focal loss cũng chỉ là một cách dồn trọng số về ca khó, nên cùng kết cục (không chạy riêng).

## 4. Bằng chứng

### 4.1 Tài liệu 2023–2026 (riêng cho xoá)

| Bài | Năm | Kết quả chính | Liên quan / giấy phép |
|---|---|---|---|
| PELM + AiEdit, Xue et al., [arXiv 2601.21463](https://arxiv.org/abs/2601.21463) | 2026 | Nói thẳng: giám sát mức khung **hạn chế với xoá**, vì nội dung bị xoá «vắng hẳn khỏi tín hiệu». Thêm prior xác suất mức TỪ, audio-LLM, loss nhất quán âm học. AiEdit ≈ 140 h, song ngữ, có thêm / xoá / sửa | Xác nhận xoá là ca khó nhất. Lời giải dựa vào từ / LLM thì **sát luật «không dựa nghĩa lời»** và vượt RTF. Giấy phép chưa ghi rõ (bản HF) → coi như cần hỏi |
| PartialEdit, Zhang, Tian, Zhang, Duan, Interspeech 2025 ([ISCA](https://www.isca-archive.org/interspeech_2025/zhang25g_interspeech.html)) | 2025 | Bộ phát hiện học trên PartialSpoof **hỏng** trên dữ liệu sửa bằng neural editing | Thêm một ca «học bộ sinh, không học vật lý» |
| LlamaPartialSpoof, Luong et al., ICASSP 2025 ([arXiv 2409.14743](https://arxiv.org/abs/2409.14743)) | 2025 | EER tốt nhất ≈ 24,5 %; CM **thiên lệch theo cách nối / TTS** | Khớp bẫy bộ sinh ở §4.3 |
| SAL, [arXiv 2601.21925](https://arxiv.org/html/2601.21925) | 2026 | Mô hình dựa biên **dựa quá nhiều vào vết biên**; dữ liệu học thiên lệch theo **độ dài, vị trí, loại** đoạn | Khớp phát hiện `T` / vị trí ở §1.5 |
| AV-Deepfake1M ([2311.15308](https://arxiv.org/abs/2311.15308)) / ++ ([2507.20579](https://arxiv.org/pdf/2507.20579)) | 2024 / 2025 | Có thao tác xoá từ. Bản ++ khi xoá thì **chỉ giữ nền tiếng**, khớp độ to | Xoá «thay bằng nền», không rút ngắn → khác kiểu của ta. Giấy phép ++ là research-only → chỉ được đo, phải hỏi trước |
| DKU-DUKEECE, ADD 2023 Track 2 hạng 1 ([2308.10281](https://arxiv.org/abs/2308.10281)) | 2023 | Gộp detector biên + detector khung + **VAE chỉ học trên lời thật**; F1 60,66 % | Hướng một lớp. Không có ablation riêng cho xoá |
| BAM, Zhong et al., Interspeech 2024 ([2407.21611](https://arxiv.org/abs/2407.21611)); SigPointer, Moussa et al., 2023 ([2307.05641](https://arxiv.org/abs/2307.05641)) | 2023–2024 | Định vị biên bằng attention / pointer | Không riêng cho xoá; không xét ngân sách tệp thật |
| Layton et al., hơi thở ([2404.15143](https://arxiv.org/abs/2404.15143)) | 2024 | Hơi thở tách giả toàn phần; cần mẫu dài | Không áp được cho mối xoá cục bộ (h04 đã đóng) |
| pAUC một phía: Zhu et al., ICML 2022 ([2203.00176](https://arxiv.org/abs/2203.00176)); Yao et al., NeurIPS 2022 ([2203.01505](https://arxiv.org/abs/2203.01505)); thư viện LibAUC | 2022 | Tối ưu AUC ở FPR thấp | Là công thức «đúng» cho thước max-tệp. Nhưng §4.2 cho thấy trọng số nhắm đuôi cũng không có gì để khai thác trên 44 cột |

**Không bài nào** xét xoá lời thật trong tình huống ngưỡng đặt trên max của tệp thật. Kỹ thuật riêng cho xoá trong tài liệu hoặc dựa vào **nghĩa / từ** (PELM), hoặc **thay đoạn xoá bằng nền** (AV-1M++); cả hai đều không dùng được nguyên cho P4. Phần này là bằng chứng tài liệu; mọi suy luận về P4 ở các mục khác là của agent.

### 4.2 Thăm dò mục tiêu học (`p4_muc_tieu.py`; cùng 44 cột, cùng ứng viên, OOF; F1 7b xấp xỉ @ 0,4 %, w = trọng số logit HGB khi trộn với fuse1)

| biến thể | vi (b) w 0,5 | en w 0,5 | en w 1,0 |
|---|---|---|---|
| V0 cân lớp (= verify_v1) | 0,365 | 0,369 | 0,383 |
| V1 âm tệp thật ×10 | 0,354 | 0,392 | **0,397** |
| V2 âm max-tệp (MIL) ×10 | 0,375 | 0,380 | 0,368 |
| V3 âm ở mốc ghép ×5 | 0,345 | 0,338 | 0,337 |
| V4 cặp trong tệp ×5 | **0,382** | 0,351 | 0,395 |
| V5 bỏ âm 0,1–0,5 s quanh mốc | 0,384 | 0,365 | 0,376 |
| V6 V1 + V3 | **0,386** | 0,353 | 0,394 |

- Không biến thể nào vượt sàn (±0,03) đồng thời ở cả hai ngôn ngữ.
- Riêng «en w 1,0» (bỏ trộn fuse1 ở en) cho +0,014…+0,028. Cũng trong sàn, và CONTEXT #61 (`vfdt5m1`) không thấy lợi en.
- V3 làm R tụt (vi 0,248 → 0,225): bắt verify xoá học «không phải mốc ghép» thì phải trả bằng recall. Đây là lý do nên tách việc phân loại khỏi verify (ý 1).

### 4.3 Thăm dò 8 tín hiệu vật lý mới (`p5_vat_ly.py`)

- Tập con: dương đã đề cử vi (b) 345, en 497; âm = mọi ứng viên của tệp thật trong bể ngưỡng, vi 366, en 261.
- Tính bằng pyworld DIO và năng lượng 5 ms.

**AUC dương vs âm** (cột đầu: toàn bộ; cột sau: trong dải điểm cao, mix ≥ p80 của âm):

| tín hiệu | vi toàn bộ | vi dải cao | en toàn bộ | en dải cao |
|---|---|---|---|---|
| nhảy F0 qua mối | 0,520 | 0,474 | 0,438 | 0,379 |
| F0 ngoại suy | 0,524 | 0,521 | 0,488 | 0,447 |
| khe vô thanh | 0,426 | 0,442 | 0,389 | 0,410 |
| **độ dài ngừng** | **0,371** | **0,346** | 0,449 | 0,466 |
| dốc tắt trái / lên phải | 0,47–0,49 | 0,49 | 0,49–0,52 | 0,51–0,57 |
| kéo dài cuối ngữ đoạn | 0,469 | 0,443 | 0,481 | 0,561 |
| tương quan chu kỳ qua mối | 0,479 | 0,485 | 0,505 | 0,556 |

- **Gia tăng trên điểm verify** (logistic theo fold): AUC vi 0,872 → 0,878, en 0,887 → 0,890. TPR tại max tệp thật của tập con: vi 0,23 → 0,28, en 0,14 → 0,13 (n nhỏ, ngưỡng thô).
- **Bẫy:** «độ dài ngừng» có AUC đảo 0,35 ở vi chỉ vì đỉnh giả trên tệp thật nằm trong ngừng dài, còn bộ sinh natvi đặt mối xoá **giữa dòng lời**. Theo h16, 0 % mối natvi nằm trong lặng; người sửa thật đặt 84–97 % mối trong lặng. Học tín hiệu này là học bộ sinh, và sẽ **hại** đúng kiểu sửa thật.

### 4.4 Thăm dò xử loại (`p9_xu_loai.py`, `p9b.py`)

| t5 (OOF khung) | vi 7b (R / P) | vi 7a~ | en 7b (R / P) | en 7a~ |
|---|---|---|---|---|
| gốc | 0,411 (0,291 / 0,700) | 0,658 | 0,424 (0,295 / 0,758) | 0,833 |
| xử loại τ 0,5 | 0,383 | 0,667 | **0,459** (0,318 / 0,825) | 0,843 |
| xử loại τ ghép < 0,2, xoá > 0,8 | 0,401 | 0,668 | **0,447** (0,308 / 0,813) | 0,841 |
| chỉ ghép → xoá (p > 0,8) | 0,411 | 0,658 | 0,443 | 0,834 |
| chỉ xoá → ghép (p < 0,2) | 0,401 | 0,668 | 0,428 | 0,840 |

- 7a~ là 7a xấp xỉ theo đỉnh: gốc 0,658 / 0,833, chính thức 0,666 / 0,827.
- Đã chọn trong 6 cấu hình trên OOF, nên có lệch chọn nhỏ. Cấu hình định trước nên dùng là **τ 0,2 / 0,8**.

## 5. Khác gì các hướng đã đóng

- **Loss đuôi E3 bước 2 / hinge LoRA H2** học detector mức khung. Âm là các **khung ngừng** của tệp thật trong minibatch; top-3 của một minibatch ước lượng thân phân bố, không phải đuôi 0,4 % của ~465 tệp.
  - Số mới (§1.4) cho thấy đỉnh đặt ngưỡng ở vi nằm **giữa dòng lời**, tức E3 đã nhắm sai tập âm.
  - Ở tầng verify, h02 dùng **đúng** những âm đặt ngưỡng (V1 / V2), vẫn hoà. Hai cách thất bại vì hai lý do khác nhau: chọn sai âm, và thiếu thông tin. Kết luận chung: **mục tiêu học không phải nút thắt**.
- **E6 / E6b** (âm ngoài, âm đúng miền) thêm DỮ LIỆU âm. h02 chỉ ra là cả khi đã chọn đúng đúng tệp âm và tăng trọng số, 44 cột vẫn không tách được. Ở en, ≤ 1 % số tệp giữ khoảng 0,10 điểm 7b.
- **h01–h04, h07, h14, h15** (ngừng, nền, hơi thở, pha, thanh, đồng cấu) đo AUC **đứng riêng**. h02 đo **có điều kiện trên điểm verify, trong dải điểm cao** và trên đúng âm đặt ngưỡng. Kết cục giống, nhưng nay đóng cả nhánh «thêm vào verify».
- **Mô hình âm vị / ASR posterior qua mối:** không đo. Mối xoá cắt tại ranh giới từ. Tiếng Việt đơn lập (âm tiết nào cũng đứng sau âm tiết nào được), ranh giới từ tiếng Anh cũng gần như tự do âm vị. Vì vậy xác suất chuyển âm vị qua mối hầu như **không mang thông tin theo cấu trúc**. Phần còn lại là đồng cấu (h15 đã đóng, 0,54). Thêm vào đó Zipformer RTF 0,17 vượt ngân sách (h14), và tín hiệu ở mức từ nằm sát luật nội dung (PELM dùng chính tín hiệu này). → **Không đề xuất.**
- **Ý 1 là mới:** chưa hướng nào xử lý **nhầm loại** ghép ↔ xoá, trong khi đó là nguồn của 75–85 % FP 7b. Sáu biến thể cột xoá trước đây (CONTEXT §16–§26) đều đổi **điểm**, không đổi **loại**.

## 6. Cách làm trong khung P4 (ý 1)

1. **Dữ liệu học:** ứng viên verify (cả hai cột) của natvi / naten nằm trong 0,1 s quanh mốc thật; nhãn = loại mốc gần nhất. Đặc trưng = 44 cột cache + 6 cột cặp lấy từ fuse1 (đã có trong `p9_xu_loai.py`). HGB, OOF theo `person_fold`.
2. **Áp ở giải mã v3 của P4** (đã duyệt cho nhánh 03, `2310_P4_giai-ma-moc.md`):
   - đặt ngưỡng trên cột gốc như cũ;
   - với mỗi dòng 03 **chỉ khi tệp là en** (nhãn ngôn ngữ K1x en ≈ 83 %): p(xoá) > 0,8 thì gán xoá, < 0,2 thì gán ghép, còn lại giữ loại cũ.

   Không đổi cột điểm nộp. Nếu P0 cần dạng cột, có thể chuyển điểm đỉnh giữa hai cột, nhưng như vậy ngưỡng thay đổi → phải đo lại bằng `ghep_thu`.
3. **Bộ chấm:** các bộ con (`cham_bo_moi` đã có `file_feats` + fuse1 theo bộ) dùng mô hình fold của người nói.
4. **RTF:** một HGB trên ≤ 16 ứng viên mỗi 16 s, cộng vài lát fuse1 → không đáng kể (≪ 0,001). Không cần GPU.

## 7. Ước lượng tăng điểm (có căn cứ)

| | t5 hiện tại (chính thức) | ước lượng | căn cứ |
|---|---|---|---|
| 7b en | 0,408 | **+0,02…+0,035 → ≈ 0,43–0,44** (chạm M1 0,44) | bộ xấp xỉ: τ 0,2 / 0,8 cho +0,023, τ 0,5 cho +0,035 |
| 7a en | 0,825 | **+0,005…+0,010** | |
| Req 10 xoá en | ≈ 0,25 | **+0,01–0,02** | đi cùng R |
| vi | — | 0 | không bật |
| vu oan kênh 03, Req 4 | — | không đổi | theo cấu trúc |

- Trần nếu xử loại hoàn hảo là en ≈ 0,56. Mức đạt được chỉ ~15–25 % trần, vì xử loại vẫn sai ở đúng dải đỉnh vượt ngưỡng.
- **Không hướng nào ở tầng verify đưa 7b tới 0,65.** vi bị chặn bởi đề cử (31 % mốc không có đỉnh) và bởi thiếu thông tin. en bị chặn bởi 3–5 tệp thật đặt ngưỡng (§1.4).

## 8. Chi phí

- Ý 1: **½–1 ngày công** (mã HGB + móc vào `giai_ma_v3` + chấm 15 bộ). **0 GPU-giờ**, ~5 phút CPU để học.
- Ý 1b: +½ ngày nếu muốn thử ở tầng verify cho en. Không khuyến nghị trước khi ý 1 qua cổng.

## 9. Rủi ro

- Bộ xấp xỉ chưa mô phỏng logic **ghép cặp dòng** của `decode_file` / v3. Một đỉnh ghép bị đổi sang xoá có thể làm vỡ một cặp ghép, nên 7a / Req 11 en có thể tụt dù 7a~ tăng.
- Lệch chọn τ trên OOF, cỡ 0,01.
- Nhãn ngôn ngữ en của K1x đúng ≈ 83 %. Tệp vi bị nhận nhầm là en sẽ bị xử loại → vi có thể tụt nhẹ, vì ở vi xử loại có hại.
- Xử loại học từ bộ sinh của nhóm, nơi xoá chỉ có một mối và ghép có cặp mép. Sửa kiểu người (ghép một mép rơi vào lặng) có thể bị gọi là xoá. Cần đo trên `p4_suatay_mophong`, `p4_catlang_B`, amilong.

## 10. Cổng đo

- **Lệnh:** `ghep_thu` (chạy bởi người có khoá) cho t5 + xử loại en @ f03 0,4 %, rồi `bao_3_dong.py` / `bao_3_dong_en.py`.
- **Qua khi đồng thời:**
  - 7b en ≥ +0,02;
  - 7a en ≥ −0,003, IoU en ≥ −0,005;
  - vi (b) không đổi;
  - vu oan en thô 0 / 53, nguồn đã xử lý không tăng;
  - catlang B / suatay mô phỏng / amilong không tụt xoá lẫn ghép quá 2 điểm.
- **Bại khi:** 7b en < +0,015 (dưới sàn), hoặc 7a en / Req 11 tụt vì vỡ cặp.

## 11. Kết luận

- **Ý 1 — xử loại ghép ↔ xoá ở giải mã, chỉ en: ĐÁNG THỬ (hẹp).** +0,02…+0,035 7b en, 0 GPU, RTF ≈ 0, không chạm ngân sách vu oan. Không cứu vi.
- **Ý 1b — verify «mối chung» × xử loại: THẤP.** Trùng cơ chế với ý 1 ở en, hại vi.
- **Ý 2 — mục tiêu học ở tầng verify (đuôi, MIL max-tệp, cặp trong tệp, focal, âm đúng miền): ĐÓNG.** Các biến thể nằm trong ±0,02, dấu vi / en ngược nhau. Lý do: thiếu thông tin, không phải sai mục tiêu.
- **Ý 3 — 8 tín hiệu vật lý mới: ĐÓNG.** Gia tăng ≈ 0; tín hiệu «độ dài ngừng» là bẫy bộ sinh.
- **Phát hiện để ghi lại:**
  - (i) verify xoá thực chất là bộ hiệu chỉnh fuse1 theo thứ hạng trong tệp và độ dài tệp, không phải bộ kiểm chứng vật lý. Nên kiểm cột `T` ở tệp dài (T4.6 xoá 0 %), vì HGB ngoại suy hằng số khi tệp dài hơn mọi tệp học.
  - (ii) 7b en phụ thuộc ~0,10 điểm vào 3–5 tệp VoxPopuli, đỉnh của chúng có mặt ở mọi bản mô hình (chỉ báo độ nhạy, không đề xuất đổi thước).
  - (iii) Ở vi, 31 % mốc xoá không được đề cử. Tầng chấm lại không thể vượt trần R 0,69.

---

## Pha A3 — mã chính thức (09/11, sau khi người dùng duyệt A3)

- **Mã:** `experts/P4/xu_loai.py` (mới, không sửa tệp có sẵn).
  - `hoc` học HGB 5 fold theo `person_fold` trên các dòng lẻ đã vượt ngưỡng q 0,02 (đã qua v3); đặc trưng chỉ lấy từ 6 cột khung của bound + ngưỡng.
  - `patch` bọc `Ctx9.rows03` hiện hành, sau giai_ma_v3. Chỉ đổi loại dòng lẻ của tệp en khi p > 0,8 / p < 0,2; không thêm / bỏ dòng.
  - Cấu hình khoá trước khi đo.
  - Mô hình lưu ở `experts/P4/cache/xu_loai_<bound>.pkl`; bảng số ở `experts/P4/dem/XU_LOAI.md`.
- **Số chính thức** (bộ chấm chính xác `Ctx9.records` + `req_check`, f03 0,4 %, đo trên t5):

| | v3 | v3 + xử loại |
|---|---|---|
| en 7b | 0,408 | **0,421** |
| en 7a | 0,817 | 0,824 |
| en Req 10 ghép / xoá | 0,664 / 0,256 | 0,671 / 0,259 |
| en Req 11 IoU | 0,801 | 0,800 |

  vi (b), vu oan và Req 4 không đổi. Trên fcombo, 7b en chỉ +0,005.
- **Cổng §10: không đạt** (+0,013 < +0,02). Không vỡ cặp, không tụt 7a / IoU. Bản chính thức thấp hơn thăm dò vì đặc trưng dùng được lúc nộp yếu hơn (AUC 0,81 so với 0,94).
- **Không đo được `gt_p4_t2n`:** bound này chưa có trong `.tmp_v6/cache`, và tạo nó cần `ghep_thu`.
- **Tái lập:** `nice -n 19 env OMP_NUM_THREADS=4 .venv/bin/python -X utf8 -m experts.P4.xu_loai bao --bound gt_p4_t5 gt_p4_fcombo` (tự `hoc` nếu chưa có pkl; ≈ 40 phút CPU).
