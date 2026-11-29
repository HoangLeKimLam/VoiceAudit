# m01_nen_vi — Biểu diễn / mô hình nền mới cho 7a ghép vi (TB 3 seed 0,684 → 0,80)

Agent m01, 11/11/2026. Chỉ nghiên cứu + đề xuất, không học mạng, không GPU, không `ghep_thu`.
- Số **[đo]**: thăm dò CPU trên OOF / cache có sẵn, không phải số chính thức.
- Số **[mô phỏng]**: dựng trên điểm thật, có giả định ghi rõ.
- Mã và số thô ở scratchpad `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/m01_nen_vi/`: `p1.py`, `p2.py` → `p2.out`, `p3.py` → `p3.out`, `p4.py` → `p4.out`, `p4b.py` → `p4b.out`. onnxruntime cài riêng ở `pylib/` của scratch, không đụng `.venv`.
- Job đã chạy: `00_m01_nen_vi_p2`, `00_m01_nen_vi_p3`, `00_m01_nen_vi_p4` (rc 0).
- Không đụng VSS, bộ nghe, lockbox, `p4_suatay_claude`.

**Giao thức chung của thăm dò.**
- Đơn vị là **ứng viên**: tập khung đỉnh p6 kênh 0+1 của nền ft4v ∪ ft4vs1, cache `experts/P4/cache/n1011_k01_whisper/wh_nat.pkl`. Có 19 756 ứng viên vi, 3 934 dương (cách mốc ghép ≤ 100 ms).
- Tệp: 581 tệp thật vi không VSS (416 tệp có ứng viên; tệp không có ứng viên tính −∞) và 1 543 tệp sửa có mốc ghép, 110 người.
- Điểm tệp:
  - tệp thật lấy max trên các ứng viên;
  - tệp sửa lấy max trên các ứng viên dương.
- Ngưỡng: phân vị điểm tệp thật ở fold khác.
- «Dải đuôi» = TPR trung bình ở 6 mức FPR, chia log từ 0,2 % đến 2 % (giao thức h10 / k01). SE lấy bằng bootstrap 200 lần theo người nói.
- Probe nền đóng băng: StandardScaler → PCA 32 → LR (C 0,05), OOF 5 fold theo người nói, trên vector `|tb trái − tb phải|` quanh ứng viên.

## 1. Chẩn đoán từ số có sẵn

- **Cần bao nhiêu.** 7a vi TB 0,684 (0,698 / 0,698 / 0,655). Với P ≈ 0,92 (h03 §1.1), 0,80 đòi R ≈ 0,71, trong khi hiện R ≈ 0,54, tức thiếu **≈ 17 điểm R**.
  - [đo] Proxy TPR@0,4 % mức tệp trên ba seed là 0,632 / 0,628 / 0,557 (TB 0,606).
  - Quy đổi lấy seed 0 làm mốc, R ≈ 0,89 × TPR. Để 7a = 0,80 thì **TPR@0,4 % phải ≈ 0,79–0,80**, tức Δ ≈ +0,19.
- **Lỗ chia hai phần** (h03 §1.2, k10 §1):
  - ≈ 60 % do **ngưỡng**: 15 tệp thật YouTube của 10 người; 4 người giữ 10 tệp; fold 4 chứa 8/15.
  - ≈ 40 % do tín hiệu tại mối.
- **Đuôi là đuôi chung của nền Gustking.**
  - Thành viên cùng nền trùng top-10 tệp đuôi 5–7/10, tương quan logit ứng viên 0,81–0,91 (h10 §1.4, k10 §1).
  - Mọi cách trộn OOF cùng nền đều âm (k10: 19 cấu hình, Δ −0,010…−0,131).
  - ⇒ Nền mới chỉ có ích nếu nó **xếp các tệp đuôi khác đi** *và* đủ mạnh ở ứng viên. Nâng AUC thân thôi là không đủ: bài học k01, probe +0,09 ở mốc biết trước → 0 ở ứng viên.
- **[đo, P2/P3] Nền đóng băng: đuôi độc lập nhưng tín hiệu vùng đuôi gần như không có.**

  | biểu diễn đóng băng (giấy phép) | AUC ứng viên vi | AUC có điều kiện ở vùng đuôi (ứng viên vft4v p ≥ 0,5) s0 / s1 / s2 | corr logit với vft4v | top-15 tệp thật vft4v trùng |
  |---|---|---|---|---|
  | vft4v (nền hiện tại, đối chứng) | 0,897 / 0,901 / 0,891 | **0,772 / 0,794 / 0,773** | 1 | — |
  | whisper-small L4 W06 (Apache-2.0) | 0,656–0,667 | 0,590 / 0,595 / 0,592 | 0,19–0,28 | 1/15 (P1); 2–3/15 (P3) |
  | XLS-R Gustking L12 PCA64, cùng dạng diff | 0,639–0,649 | 0,554 / 0,552 / 0,551 | 0,25–0,30 | 0/15 (P1); 2–5/15 (P3) |
  | **VietASR Zipformer-vi** tầng cuối (Apache-2.0, 70 k giờ vi) [P3, tập con] | **0,568** | 0,539 / 0,490 / 0,536 | 0,07–0,09 | 0–2/15 |

  Đọc bảng:
  - Ba nền đóng băng đều xếp đuôi **khác** vft4v; hạng trung vị của top-15 vft4v trong nền mới là 62–193 trên 581.
  - Nhưng ở đúng vùng quyết định ngưỡng chúng **gần ngẫu nhiên**: AUC 0,49–0,60, so với 0,77–0,83 của nền hiện tại.
  - «Học tiếng Việt» (Zipformer 70 k giờ) **không** cho thêm thông tin mối. Nó còn kém whisper gốc, khớp h03b (PhoWhisper ≤ whisper).
- **[đo, P2] Gộp muộn whisper đóng băng** (z dịch theo tệp thật, ngoài HGB; khác k01 vốn cho vào HGB). λ = 0,25, Δ dải đuôi so với nền cùng seed: **+0,024 / +0,009 / +0,018**, SE 0,012 / 0,010 / 0,030, P(Δ > 0) 0,86 / 0,78 / 0,62. λ ≥ 0,5 thì phần lớn âm.
  - Trên tập con P3 (202 tệp ghép, probe học trên 4 k ứng viên) cùng cấu hình cho −0,006 / −0,013 / −0,006.
  - ⇒ Lãi cỡ +0,01–0,02 dải đuôi, **không bền**. Đó là sàn của mọi nền đóng băng.
- **Kết luận chẩn đoán.**
  - Đổi biểu diễn *đóng băng* không đóng được lỗ.
  - Còn một đường: **một thành viên nền khác, đã tinh chỉnh**, giữ được đuôi độc lập. Mô phỏng ở §5 định giá đường này.

## 2. Ý tưởng (xếp hạng)

| # | ý tưởng | nhắm vào | kết luận |
|---|---|---|---|
| **A** | **Thành viên thứ hai khác nền, tinh chỉnh khung như FT-3r / FT-4v, gộp muộn chỉ cho vi.** Nền ứng viên: (A1) encoder whisper-small, 6 tầng đầu, chạy cửa sổ quanh ứng viên; (A2) VietASR Zipformer-vi 65 M. Có cổng fold 0 theo «AUC ứng viên × độ độc lập đuôi» | ngưỡng (đuôi chung) + tín hiệu | **đáng thử** (chỉ khi qua cổng A-0; xác suất qua thấp) |
| B | Gộp muộn whisper-L4 **đóng băng** (cache k01 có sẵn, 0 GPU) | đuôi | **thấp**: P2 +0,017 TB, không bền ở P3 |
| C | Thay nền toàn hệ Gustking → Omnilingual W2V-300M (Meta 11/2025, Apache-2.0, 1 600+ ngôn ngữ, cùng cỡ XLS-R 300M nên RTF +0 nếu **thay**) | cả hai | **thấp**, và là quyết định của P0: phải học lại TCN / FT / verify, mất bước hậu huấn luyện deepfake; tài liệu cho thấy ngôn ngữ không phải trục chính |
| D | Thích nghi miền tự giám sát (DAPT / «post-training») tầng 7–12 Gustking trên lời Việt YouTube không nhãn trước khi chạy FT-4v | đuôi | **thấp**: VSS (YouTube vi đã biên tập) vốn đã là âm trong mọi verify mà đuôi vẫn còn (k10) |

## 3. Cơ chế
- **A.** Ngưỡng vi do một nhóm nhỏ tệp thật giữ, và nhóm này **chung** cho mọi thành viên Gustking: cùng nền, cùng dữ liệu, tương quan 0,8–0,9.
  - Gộp muộn hai thành viên chỉ hạ được ngưỡng khi các tệp đuôi của thành viên này **không** cao ở thành viên kia, trong khi mối thật cao ở cả hai.
  - Nền khác nhau về tiền huấn luyện (ASR đa ngữ / ASR Việt so với XLS-R + ASVspoof) và kiến trúc (whisper conv+transformer, Zipformer) là nguồn khác biệt đuôi duy nhất chưa thử ở dạng **đã tinh chỉnh**.
  - P1 / P3 cho thấy khi đóng băng thì đuôi gần như độc lập (0–3/15). Câu hỏi mở: sau khi tinh chỉnh trên **cùng** bộ sinh, đuôi còn độc lập không? Cổng A-0 đo đúng câu này.
  - Gộp đặt **ngoài HGB**, bằng tổng logit đã dịch theo phân vị tệp thật vi (z). k01 cho thấy HGB học log-loss trên thân phân bố và bỏ cột mới; P2 cho thấy cùng thông tin đó, gộp ngoài HGB, có tác dụng ở đuôi (dù nhỏ).
- **B.** Như A nhưng thành viên chỉ là probe đóng băng (AUC 0,66). Trần thấp vì vùng đuôi gần ngẫu nhiên (0,59).
- **C / D.** Đổi biểu diễn cho cả hệ, nên mọi thành viên vẫn chung một nền. Chúng không tạo ra độc lập đuôi; chỉ có thể nâng thân.

## 4. Bằng chứng

### 4.1 Tài liệu và mô hình (tra 11/11/2026)
| nền / tài liệu | năm | giấy phép | điểm chính cho m01 |
|---|---|---|---|
| [VietASR](https://arxiv.org/abs/2505.21527) (Interspeech 2025), checkpoint [zzasdf/viet_iter3_pseudo_label](https://huggingface.co/zzasdf/viet_iter3_pseudo_label) | 2025 | **Apache-2.0** (thẻ HF) | Zipformer ≈ 65–68 M; HuBERT-kiểu trên 70 k giờ vi + 50 giờ nhãn; có ONNX fp32 / int8 và `pretrained.pt`, nên tinh chỉnh được bằng icefall. Đã có trong cache (`VoiceAudit_dl/.cache/hf/zipformer-vi-2025-04-20`). [đo P3] encoder cả tệp **0,079 cpu-s/s 1 luồng** (9 201 s âm, máy tải ≈ 36/40) |
| [ViP-VL](https://arxiv.org/abs/2606.10360), [khanhld/vip-vl-base-vie](https://huggingface.co/khanhld/vip-vl-base-vie) | 2026 | Apache-2.0 (thẻ HF) | SSL BEST-RQ trên 17 k giờ vi, ChunkFormer 12 × 512, subsampling 8× ⇒ khung ≈ 80 ms, thô cho mép 20 ms. Chưa đo. Dự phòng cho A |
| [Omnilingual ASR](https://arxiv.org/abs/2511.09690), W2V 300M / 1B / 3B / 7B ([HF](https://huggingface.co/facebook/omniASR-CTC-1B)) | 2025 | Apache-2.0 | 300M = 317 M tham số, cùng cỡ XLS-R. Thêm vào gói là vượt RTF, nên chỉ dùng khi **thay** cả hệ (C) hoặc làm thầy. Chưa kiểm số giờ vi |
| whisper-small / PhoWhisper | 2022 / 2024 | Apache-2.0 / BSD-3 | h03b: whisper L4 W06 tốt nhất ở mốc biết trước; PhoWhisper không hơn. k01: cột vào HGB → 0 |
| w2v-BERT 2.0 (MIT, 600 M); XLS-R 1B / 2B (Apache) | 2023 / 2021 | mở | quá nặng cho CPU; chỉ dùng làm thầy (h10 ý 3, «thấp») |
| wav2vec2-base-vi 13 k giờ, MMS, mHuBERT-147, XEUS, NII AntiDeepfake | — | **NC** | chỉ đo; h03b: w2v-vi L8 +0,011 (SE 0,025) ở âm khớp |
| [TRACE](https://arxiv.org/abs/2604.01083): động học khung SSL đóng băng, không cần học | 2026 | — | PartialSpoof EER 8,08 %, LlamaPartialSpoof 24,12 %. Cùng họ với probe diff của P1–P3; **đã đóng** ở P4 (brief 0911 §4) |
| [SPADE](https://arxiv.org/abs/2609.25197), 12 ngôn ngữ | 2026 | dữ liệu (HF) | «ngôn ngữ chưa gặp làm tụt **ít hơn** hệ sinh chưa gặp», ồn làm tụt mạnh ⇒ ngôn ngữ **không** phải trục chính. Khớp h03: đuôi vi là theo nguồn, không theo tiếng |
| [HQ-MPSD](https://arxiv.org/abs/2512.13012), 8 ngôn ngữ | 2025 | Zenodo | các mô hình tụt > 80 % ngoài miền |
| PartialEdit (Interspeech 2025) | 2025 | — | mô hình học trên PartialSpoof hỏng với chỉnh sửa thần kinh. Không có checkpoint mở |

Không tìm thấy mô hình định vị partial-spoof / splice nào có trọng số mở, giấy phép dùng được, mà lại có tiếng Việt và ghép lời **thật**. Các bài 2025–2026 chủ yếu công bố dữ liệu.

### 4.2 Thăm dò
- **P1 / P2** (đều [đo], toàn bộ ứng viên vi, 3 seed): bảng §1, gộp muộn whisper.
- **P3** ([đo], tập con 581 tệp thật + 500 tệp sửa ngẫu nhiên, trong đó 202 tệp ghép; 4 056 ứng viên): Zipformer-vi đóng băng tầng cuối (512-d, 40 ms, diff ±3 khung).
  - AUC ứng viên 0,568. Gộp muộn: −0,030 / +0,003 / −0,034 (λ 0,25).
  - Giới hạn: chỉ có **tầng cuối** (ONNX không xuất tầng giữa). h03b cho thấy tầng nông thường tốt hơn, nên đây là cận dưới của Zipformer đóng băng.
- **P4 / P4b** ([mô phỏng]): xem §6.

## 5. Khác gì các hướng đã đóng
- **k01 / k05** (whisper L4 đóng băng làm cột HGB): A **tinh chỉnh** encoder trên nhãn mối và gộp **ngoài** HGB, có cổng theo độc lập đuôi. B gần k01 nhất; khác ở chỗ gộp ngoài HGB, và đã có số P2 / P3 nên không cần chạy thêm.
- **h10 ý 3** (thầy khác nền XLS-R 1B / WavLM, chưng cất, không vào gói): nền ở A **nằm trong gói**, vì rẻ trên CPU (Zipformer 65 M; whisper chạy cửa sổ).
- **k10 gộp OOF** (19 cấu hình, đều cùng nền Gustking): A gộp thành viên **khác nền**. P2 / P3 cho thấy đây là điều kiện cần (top-15 trùng 0–3/15, so với 5–7/10 khi cùng nền).
- **h03b / #121** (probe tại mốc biết trước): mọi cổng của m01 đo ở **ứng viên / tệp** trên dải đuôi, đúng bài học k01.
- **S4 / S6 / S8** (đa thầy, soup): vẫn một nền.
- **TRACE**: đã đóng, và cũng là nền đóng băng.

## 6. Ước lượng tăng điểm ([mô phỏng] P4 / P4b)

**Dựng thành viên giả.**
- Thành viên mới n = (1 − w)·z(whisper đóng băng) + w·z(vft4v) + d·y, tính ở ứng viên.
- Cách dựng này giữ **nguyên phân bố điểm tệp thật thật** của một nền khác (đuôi độc lập kiểu whisper). Chỉ phần dương được đẩy lên để đạt AUC ứng viên mong muốn. w là phần «đuôi chung» với vft4v.
- Gộp z(vft4v) + λ·n, λ ∈ {0,5; 1}, chọn λ tốt hơn nên **lạc quan**. Không bootstrap.

| thành viên mới (AUC ứng viên · corr với vft4v) | TPR@0,4 % s0 / s1 / s2 (nền 0,632 / 0,628 / 0,557) | TB | 7a quy đổi* |
|---|---|---|---|
| đóng băng thật (0,667 · 0,28) | 0,668 / 0,640 / 0,590 | 0,633 | ≈ 0,70 |
| 0,822 · 0,39 (đuôi độc lập) | 0,733 / 0,706 / 0,668 | 0,702 | ≈ 0,74 |
| 0,860 · 0,42 (đuôi độc lập) | 0,758 / 0,747 / 0,700 | 0,735 | ≈ 0,76 |
| **0,893 · 0,45** (bằng vft4v, đuôi độc lập) | 0,785 / 0,780 / 0,734 | 0,766 | **≈ 0,78** |
| 0,863–0,871 · 0,69–0,72 (đuôi chung một phần, w 0,3) | 0,700 / 0,673 / 0,620 | 0,664 | ≈ 0,72 |
| 0,899–0,904 · 0,71–0,73 (w 0,3) | 0,732 / 0,705 / 0,657 | 0,698 | ≈ 0,74 |
| 0,948–0,950 · 0,73–0,76 (w 0,3) | 0,802 / 0,763 / 0,751 | 0,772 | ≈ 0,79 |

\*Quy đổi: R = 0,89 × TPR, P giữ 0,92, F1 = 2PR / (P + R). Nền TB 0,606 → 0,680 (thật 0,684). Đây là giả định thô; P có thể tụt khi ngưỡng hạ (h03 §1.3: dòng sai ở mối xoá / giọng máy).

**Đọc bảng.**
- Chạm 0,80 cần một thành viên **mạnh ngang vft4v** (AUC ứng viên ≈ 0,89) **và** có đuôi độc lập như nền đóng băng (corr ≈ 0,45). Nếu không, cần AUC ≈ 0,95 khi đuôi chung một phần.
- Mức thực tế:
  - Một thành viên FT đơn trên nền Gustking (có hậu huấn luyện deepfake) đạt 0,886 (h10 §1.1).
  - Nền ASR (whisper / Zipformer) không có bước đó, nên dự đoán 0,82–0,87 (suy đoán).
  - Tinh chỉnh trên **cùng** bộ sinh dự đoán kéo corr lên 0,6–0,75 (suy đoán; cùng nền là 0,8–0,9).
- ⇒ **Kịch bản trung tâm: 7a vi +0,03…+0,05** (0,684 → 0,71–0,74). Kịch bản tốt: +0,08…+0,10.
- **Xác suất đạt 0,80 ≈ 5–10 %.** Xác suất qua cổng A-0 ≈ 25–35 %.
- 7b vi: không nhắm tới, vì A chỉ gộp kênh ghép. Có thể mở cho kênh xoá sau.
- **B** (đóng băng): +0,01…+0,02 dải, ≈ 0 ở 7a sau nhiễu seed. Không đề xuất chạy.
- **C / D**: 0 ± 0,02 (suy đoán), chi phí lớn.

## 7. Cách làm A trong khung P4

### 7.1 Dữ liệu
Cùng tập học như FT-3r / FT-4v: dữ liệu chung + `p4_hoc_ft3` (cắt giữa lặng, vang trước khi sửa, NS + AGC, twin thật). Nhãn khung 7 lớp ±60 ms theo `tcn.make_labels`, giống `VoiceAudit_dl/he_thong_p1/v6/boundary/ft.py`. OOF 5 fold theo người nói (`person_fold`). Thêm mã mới ở `experts/P4/n1111/m01_nen_vi/` (chép, không sửa `ft3.py` / `ft4.py`).

### 7.2 Hai nền
- **A1 — whisper-small 6 tầng đầu** (Apache-2.0).
  - Học: cửa sổ 4 s, positional embedding cắt theo độ dài như `k01_whisper/wh.Enc` (không đệm 30 s), đầu tuyến tính 7 lớp trên khung 20 ms. Tinh chỉnh toàn bộ 6 tầng, lr 1e-5.
  - Suy luận: chỉ chạy cửa sổ 1,2–2,4 s quanh ứng viên. k01 đã đo L4 ở natvi TB 0,029 cpu-s/s 1 luồng (p90 0,062); 6 tầng ước ×1,3, tức ≈ **0,01 trên 4 nhân**.
  - Ưu: hạ tầng cửa sổ, cache và ứng viên đã có (k01). Nhược: tệp 3 s nhiều ứng viên là ca xấu (k01: 0,12 trên 4 nhân).
- **A2 — VietASR Zipformer-vi** (Apache-2.0, `pretrained.pt` + mã icefall, Apache).
  - Encoder đủ, đầu 7 lớp trên khung 40 ms, nội suy về 20 ms. Học toàn bộ, lr 5e-5.
  - Suy luận cả tệp: [đo] 0,079 cpu-s/s 1 luồng trên máy tải, ≈ **0,02–0,03 trên 4 nhân** (fp32). int8 ONNX có sẵn, chưa đo. Trong ngân sách 0,06, vì phần thêm hiện là +0.
  - Nhược: khung 40 ms; nền ASR thuần (P3 tầng cuối gần ngẫu nhiên).

### 7.3 Gộp
- Chỉ áp cho tệp vi (LID K1); en giữ vft4v.
- Tại mỗi ứng viên của vft4v: s = z(vft4v) + λ·z(new). z dịch theo trung vị / p99 của ứng viên tệp thật vi ở fold học. λ = 0,5 **đặt trước**.
- Ghi cột ghép vi = σ(s); không đổi đề cử, không đổi giải mã. RTF = phần encoder.

### 7.4 GPU và chi phí
- A1: fold 0 ≈ 0,5–0,7 GPU-giờ; 5 fold ≈ 3 GPU-giờ.
- A2: fold 0 ≈ 0,8–1 GPU-giờ; 5 fold ≈ 4–5 GPU-giờ.
- Mỗi nền cần 1 ngày mã. **Làm A1 trước**: hạ tầng có sẵn, và trong các nền đóng băng thì whisper đứng đầu ở cả mốc biết trước lẫn vùng đuôi.

### 7.5 Đo chính thức (Long chạy)
`ghep_thu` @ `--f03 0.004` và 0,005 → `bao_3_dong` (b), `bao_3_dong_en` (b1), 3 nền seed vft4v / s1 / s2.

## 8. Cổng đo đặt trước
- **A-0 (fold 0, CPU sau khi học, ~10 phút).** Trên ứng viên vi fold 0, tính theo giao thức P2. Đạt khi đủ cả ba:
  - AUC ứng viên ≥ **0,84**;
  - corr logit với vft4v ≤ **0,65**;
  - AUC có điều kiện ở vùng vft4v p ≥ 0,5 ≥ **0,65** (nền đóng băng 0,59; vft4v 0,77).

  Hụt một điều kiện ⇒ dừng nền đó, ghi đóng. Ngưỡng 0,84 / 0,65 lấy từ P4b: dưới mức này thì TB TPR@0,4 % < 0,70, tức 7a < 0,74.
- **A-1 (5 fold, CPU).** λ = 0,5 cố định. Đạt khi đủ ba:
  - Δ dải đuôi 7a vi ≥ **+0,03** ở **cả 3 seed nền**;
  - P_boot(Δ > 0) ≥ 0,90 mỗi seed;
  - top-15 tệp thật vi trùng ≤ 6/15.
- **A-2 (chính thức @ 0,4 %).** Đạt khi đủ năm:
  - 7a vi (b) TB 3 seed ≥ **0,714** (+0,03);
  - không seed nào tụt;
  - vu oan (b) mỗi seed ≤ nền + 1;
  - en (b1) không đổi (đúng bằng);
  - 7b vi không tụt quá 0,01.

  Báo kèm @ 0,5 % và dải 0,2–2 %.

## 9. Rủi ro
- **Đuôi hết độc lập sau khi tinh chỉnh**: cùng bộ sinh, cùng nhãn nên dễ học cùng «kiểu đỉnh giả» (nhảy mức 6,9 dB giữa lời, h03 §1.4). Đây là rủi ro chính, và A-0 chặn nó sớm.
- **Đuôi là vết biên tập thật** (m02 đang kiểm). Nếu vậy, nền tốt hơn sẽ chấm các tệp đó **cao hơn**, nên mọi hướng mô hình đều bị chặn ở R ≈ 0,58–0,62 (h03 §8). A khi đó vô ích; câu hỏi chuyển thành câu hỏi nhãn / nguồn cho P0.
- **Mô phỏng lạc quan**: dịch dương đều nhau; λ chọn trong 2 giá trị; quy đổi R = 0,89·TPR và P cố định.
- **P2 nhạy với cỡ tập học probe**: P3 tập con cho dấu ngược. Số đóng băng chỉ là cận dưới / chỉ báo.
- **RTF**: tệp 3 s nhiều ứng viên (A1); int8 Zipformer chưa đo; số 1 luồng đo trên máy tải 36/40.
- **Giấy phép**: thẻ HF ghi Apache-2.0 cho VietASR / ViP-VL / Omnilingual; dữ liệu học của VietASR có cả pseudo-label và nguồn chưa rõ. Cần P0 duyệt trước khi nộp.

## 10. Kết luận
- **Đổi nền đóng băng: đóng.** Đã đo whisper, XLS-R và Zipformer-vi (70 k giờ, Apache) ở mức ứng viên / tệp. Cả ba có đuôi gần độc lập, nhưng vùng đuôi gần ngẫu nhiên (AUC 0,49–0,60). Gộp muộn được +0,017 dải đuôi, không bền. Thêm «tiếng Việt» vào nền không cho thêm thông tin mối; khớp h03b và SPADE.
- **A — thành viên khác nền đã tinh chỉnh, gộp muộn cho vi: đáng thử, có cổng A-0.**
  - Làm A1 (whisper 6 tầng) trước: ≈ 0,6 GPU-giờ đến cổng, ≈ 3 GPU-giờ cho 5 fold.
  - RTF ≈ 0,01–0,03.
  - Kịch bản trung tâm 7a vi +0,03…+0,05. **P(≥ 0,80) ≈ 5–10 %**: cần thành viên mạnh ngang vft4v với đuôi độc lập.
- **B: thấp. C, D: thấp.**
- Muốn chạm 0,80 thì gần như chắc phải có lời đáp của m02 về ~15 tệp đuôi. Mô hình nền một mình không có căn cứ đưa 7a vi lên 0,80.
