# q10_sota — Phương pháp định vị partial spoof / splice / deletion 2024–2026 CHƯA thử ở P4: chọn 2 cái chuyển được thành thành viên tinh chỉnh gộp muộn

Agent q10, 11/11/2026 tối. Chỉ nghiên cứu + đề xuất: không học mạng, không GPU, không `ghep_thu`, không spawn, không sửa tệp có sẵn. Không đụng VSS / bộ nghe / lockbox / `p4_suatay_claude`.
- **[đo]** = thăm dò CPU của tôi trên OOF / cache có sẵn (job `00_q10_sota_p1`, mã + số thô ở scratchpad `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111b/q10_sota/p1.py` → `p1.out`). Không phải số chính thức.
- **[tài liệu]** = số công bố, kèm link. **[suy đoán]** ghi rõ.
- Nền so: **STACK** (vft4v + m01 A1 + giải mã A1 + A2) — 7a vi TB 0,758; Req 10 ghép en TB 0,779. Thước: @ 0,5 %/kênh, dải đuôi FPR 0,2–2 % để chọn.

## 0. Kết luận ngắn
1. **Phần lớn SOTA 2024–2026 đã được P4 thử, hoặc đã có tương đương.** Cụ thể: TDL, SAL / CSM, TRACE, Split & Conquer, phần PRN / hồi quy mép của CFPRF, audio-LLM, dữ liệu ngoài, nền SSL khác. Chưa thử ở bất kỳ dạng nào chỉ còn ba ý:
   - **đa thang + sai phân khung trên phổ** (MRM / Temporal Pyramid / TDAM / PET);
   - **đầu nhận biết biên** (BAM);
   - **loss nhất quán trong đoạn** (BISL).
2. **Không mô hình định vị công bố nào có trọng số mở dùng được trực tiếp.**
   - BAM: mã không giấy phép.
   - BISL, TDAM, Temporal Pyramid: không có mã.
   - CFPRF (MIT) và WeDefense (Apache-2.0): chỉ có mã. Không có checkpoint nào học trên ghép thật–thật hay tiếng Việt.
   
   ⇒ Mọi đề xuất là **công thức** đem học lại trong khung P4, không phải mô hình tải về.
3. **Hai đề xuất**, xếp hạng. RTF còn ≈ 0,01–0,02 sau STACK + Zipformer.
   - **M1 — thành viên phổ phân giải cao, đa thang + sai phân khung, CNN nhỏ học từ đầu, gộp muộn vi.** Khác nền tuyệt đối: không SSL, không ASR. RTF ≈ 0,003.
     - [đo] Bản đóng băng trên log-mel 10 ms cache của A1 (HGB, OOF): AUC ứng viên vi **0,723** (whisper đóng băng 0,66, XLS-R 0,64, Zipformer 0,57), corr với vft4v **0,36**, với A1 0,42, top-15 tệp thật trùng 2–5/15.
     - Gộp lên vft4v: dải đuôi +0,022 / +0,017 / +0,012. Đúng cỡ whisper đóng băng (+0,017) trước khi tinh chỉnh thành A1 (+0,047).
     - Gộp lên vft4v + A1: chỉ **+0,009 / +0,014 / +0,001** (A1 seed 0) và +0,018 / +0,013 / +0,000 (A1 seed 1) ⇒ tín hiệu có nhưng chưa bền.
     - **Đáng thử, có cổng bước 0 CPU.** Ước 7a vi trên STACK **+0,01…+0,025**.
   - **M2 — đầu BAM (boundary enhancement + boundary-guided frame attention) thay đầu «TB 5 khung trái / phải» của A1 (và Zipformer).** RTF +0, vì dùng lại encoder đã chạy.
     - [tài liệu] BAM: −38 % EER tương đối trong miền.
     - [đo] Thông tin phổ nằm ở thang ngắn (AUC ≤ 40 ms 0,628 so với ≥ 160 ms 0,567). Vì vậy phần «nhất quán trong đoạn dài» của BISL có căn cứ yếu; chỉ giữ phần biên.
     - **Thấp–đáng thử.** Ước +0,005…+0,015.
4. **P(7a vi ≥ 0,80):**
   - M1 riêng < 5 %.
   - STACK + Zipformer (nếu nhận) + M1 ≈ 10 %.
   - Cộng M2 thêm ≈ 2–3 điểm %.
   
   Không đề xuất nào chạm 7b / Req 10 xoá: không có SOTA nào so được (§6, khớp m10).
5. **Chi phí:**
   - M1: bước 0 CPU 15 phút; học ≈ 0,3–1 GPU-giờ (5 fold × 2 seed).
   - M2: ≈ 1,4 GPU-giờ (A1 đầu mới × 2 seed), + ≈ 1,6 nếu làm cả cho Zipformer.

## 1. Đối chiếu: SOTA 2024–2026 × đã thử ở P4

Danh sách «đã thử» lấy từ `NGHIEN_CUU_2510.md` §8, `NGHIEN_CUU_0711.md` §6, `NGHIEN_CUU_0911.md` §3–4, `NGHIEN_CUU_1111.md` §3, brief n1111b §2, h08 / h10 / h19 (0711, 0911), m01.

| phương pháp (link) | năm | ý chính | số công bố [tài liệu] | mã / giấy phép (kiểm API GitHub 11/11) | ở P4 | còn gì chưa thử |
|---|---|---|---|---|---|---|
| **BAM** — [2407.21611](https://arxiv.org/abs/2407.21611), Interspeech | 2024 | Đầu khung trên SSL tinh chỉnh: frame-attention (FA), boundary enhancement (BE, loss biên phụ λ 0,5), boundary-guided frame attention (BFA) | PartialSpoof @160 ms, ablation EER: nền 5,79 → FA 4,62 → FA+BE 3,91 → BFA+BE **3,58**; @20 ms EER 5,20, F1 95,8 | [media-sec-lab/BAM](https://github.com/media-sec-lab/BAM): **không ghi giấy phép** → chỉ lấy ý; [WeDefense](https://github.com/zlin0/wedefense) (**Apache-2.0**) có công thức SSL-BAM | chỉ trích (h04, h05, h08, h10). FT-x = đầu tuyến tính 7 lớp; A1 / Zipformer = TB 5 khung trái / phải | **toàn bộ phần đầu nhận biết biên** |
| **CFPRF** — [2407.16554](https://arxiv.org/abs/2407.16554), ACM MM | 2024 | FDN khung + PRN chấm lại đề xuất + hồi quy offset | PS @20 ms EER 7,61; ngoài miền LlamaPartialSpoof **43,25**, HAD 27,59 ([2507.03468](https://arxiv.org/abs/2507.03468)) | [ItzJuny/CFPRF](https://github.com/ItzJuny/CFPRF) **MIT** | PRN ≈ `verify_v1` (chấm lại đề cử); hồi quy mép ≈ h05 giải mã học (NHẬN) + k07 bộ chọn mép (Δ ≤ +0,002, đóng) | không còn phần riêng |
| **TDL** — [2309.03036](https://arxiv.org/abs/2309.03036), ICASSP | 2023/24 | XLS-R đóng băng + embedding khung tương phản | PS @160 ms EER 7,04 | [xieyuankun/TDL-ADD](https://github.com/xieyuankun/TDL-ADD): không giấy phép | «detector chỉ biên L12 đóng băng» (2510 §4.4): đóng | loss tương phản — nhưng trên nền đóng băng, họ đã đóng |
| **SAL** — [2601.21925](https://arxiv.org/abs/2601.21925) | 2026 | Cross-Segment Mixing + RawBoost + nhãn S/M/E | PS: RawBoost 5,05 → 3,95; CSM 3,50 → 3,32, LPS kém đi | [SentryMao/SAL](https://github.com/SentryMao/SAL) **MIT** | CSM / nối hai tệp thật (v2a, 4.4): đóng | — |
| **TRACE** — [2604.01083](https://arxiv.org/abs/2604.01083) | 2026 | bước nhảy embedding SSL, không học | PS @20 ms EER 8,08 | — | §19.C: đóng (AUC ≤ 0,56) | — |
| **Split & Conquer** — [2604.02913](https://arxiv.org/abs/2604.02913) | 2026 | ngưỡng theo câu (histogram) | PS mAP 55 → 71 | có mã | 2510 §4.3 đề cử tương đối: đóng | — |
| **PET** — He+ (trích qua survey [2506.14396](https://arxiv.org/abs/2506.14396)) | 2025 | tự-nhất quán thời gian của thành phần **tần cao** (EWT), độ giống khung kề | PS @20 ms EER 11,81 | chưa thấy | đặc trưng tay tần cao vào HGB (h02 «8 tín hiệu», k09) — đóng **ở dạng đóng băng vào HGB** | **thành viên tinh chỉnh trên phổ tần cao, gộp muộn** |
| **TDAM** — [2507.15101](https://arxiv.org/abs/2507.15101) | 2025 | attention trên **sai phân khung** hai mức (mịn / thô), không cần nhãn biên | PS EER 0,59, HAD 0,03 (mức câu, không phải định vị) | không có mã | không | như trên |
| **Temporal Pyramid** — [2606.16837](https://arxiv.org/abs/2606.16837) | 2026 | adapter tích chập thời gian song song nhiều trường nhìn trên XLS-R (+ nhánh Mel, Sinc) | PS EER 3,87 (mức câu); tụt khi đổi miền / ngôn ngữ | bài CC BY 4.0, không mã | không | **đa thang thời gian** |
| **MRM** đa phân giải — PartialSpoof ([2204.05177](https://arxiv.org/abs/2204.05177)) | 2023 | học đồng thời 20–640 ms | — | [nii-yamagishilab/PartialSpoof](https://github.com/nii-yamagishilab/PartialSpoof) **BSD-3** | không (TCN / FT một thang 20 ms) | như trên |
| **BISL** — [2609.25822](https://arxiv.org/abs/2609.25822) | 09/2026 | học biên + **nhất quán trong đoạn** (frame / boundary / segment cùng lúc) | PS EER 2,52, F1 97,4; LPS «cải thiện», không số | «công bố khi được nhận» | FT 7 lớp có lớp «trong đoạn ghép» (cột 4); A2 kênh cặp (NHẬN). Loss nhất quán trong đoạn: chưa | **loss trong đoạn ở đầu thành viên** |
| Moussa+ seq2seq splice — [2207.14682](https://arxiv.org/abs/2207.14682) | 2022/23 | Transformer trên phổ, xuất chuỗi điểm cắt | hơn EfficientNet / RegNet (không số ở tóm tắt) | GitLab FAU, không rõ giấy phép | trích (h07) | ý «phổ, không SSL» |
| **Audio-LLM**: PELM [2601.21463](https://arxiv.org/abs/2601.21463); LLM định vị từ [2603.11205](https://arxiv.org/abs/2603.11205); HoliAntiSpoof, Whisper FT từ giả (2026, qua survey [2610.37640](https://arxiv.org/html/2610.37640)) | 2025–26 | LLM sinh văn bản định vị; dựa prior khung hoặc nội dung | PELM bỏ prior BAM: EER 18,77 / 35,80 (prior riêng 0,49); chỉ bản ghi lời WordF1 83,6 vs chỉ âm 54,1 | Qwen Apache; AiEdit chưa rõ | h19: **đóng** (RTF ×50–1 000; dùng nội dung, trái luật dấu vết kỹ thuật) | — |
| Dữ liệu: SPADE, HQ-MPSD, PartialEdit, AiEdit, LlamaPartialSpoof | 2025–26 | đoạn sửa là TTS / neural edit | SOTA tụt > 80 % ngoài miền | — | h17: đóng | — |

**Kết quả lọc.** Chỉ còn ba ý *chưa thử ở bất kỳ dạng nào*, và cả ba đều là **cách học / kiến trúc của thành viên**, không phải nền mới:
1. **Đa thang thời gian + sai phân khung trên phổ tần cao** (MRM / Temporal Pyramid / TDAM / PET) — làm được thành viên **khác nền tuyệt đối** (không SSL, không ASR).
2. **Đầu nhận biết biên** (BAM BE + BFA) — chỉ thay đầu.
3. **Loss nhất quán trong đoạn** (BISL) — chỉ thay đầu / loss.

(2) và (3) cùng chỗ cắm (đầu của thành viên đã có encoder), nên gộp thành **M2**. (1) thành **M1**.

**Loại vì ràng buộc:**
- Audio-LLM: RTF ×50–1 000, dùng nội dung. Phần âm học của nó là một encoder Whisper, mà P4 đã có A1.
- CFPRF: các phần riêng của nó đã có tương đương ở P4.
- TDL / SAL-CSM / TRACE / Split & Conquer: họ đã đóng có số.
- Thêm SSL thứ hai (WavLM-L cho BAM gốc, XLS-R 1B): RTF > 0,06 chỉ riêng CNN front-end (h09: 0,13–0,20 ở 2 luồng).

## 2. Ngân sách còn lại quyết định hình dạng thành viên
- RTF hiện có: STACK +0,02 (A1). Nếu nhận Zipformer thì thêm +0,02–0,03 ⇒ còn **≈ 0,01–0,02**.
- ⇒ Thành viên 3 phải hoặc (a) **không có encoder lớn** (CNN phổ nhỏ, h09 đo CNN 1D log-mel 0,45 M tham số: RTF **0,003** cả tệp), hoặc (b) **dùng lại encoder đã chạy** (chỉ thêm đầu).
- M1 thuộc (a), M2 thuộc (b).

## 3. Hạn mức quy đổi (khung P4)
- **Δ7a vi ≈ Δ dải đuôi.** A1 là thành viên gộp muộn duy nhất đã có cả hai số trên 3 seed:
  - dải đuôi +0,043 / +0,038 / +0,060 (TB +0,047);
  - 7a vi @ 0,5 % +0,037 / +0,048 / +0,049 (TB +0,045).
  
  ⇒ hệ số ≈ 0,95 (n = 3; dùng 0,8–1,0).
- **Đích 7a vi 0,80** từ STACK 0,758 cần **≈ +0,042**, tức khoảng một «A1 nữa» ở cùng số vu oan.
- Mô phỏng m01 P4b (`nghien_cuu_1111/m01_nen_vi.md` §6): thành viên AUC ứng viên ≈ 0,86 và corr ≈ 0,42 thêm +0,10 TPR@0,4 % lên **nền vft4v**. Lên nền đã có A1 thì phần lợi nhỏ hơn: phần độc lập đã bị A1 lấy một phần (thăm dò P1 bên dưới đo đúng chuyện này).

## 4. Thăm dò P1 [đo] — họ «đa thang + sai phân khung» ở dạng đóng băng, mức ứng viên / tệp

**Thiết kế** (giao thức m01 P2, để so thẳng với bảng nền đóng băng của m01):
- **Ứng viên:** `cache/n1111_m01_nen_vi/ung.pkl`, 26 239 ứng viên (đỉnh cột 0 của vft4v ∪ s1 ∪ s2). Log-mel whisper đã cache (80 bin, 10 ms, cửa sổ ±0,6 s).
- **71 đặc trưng:**
  - (a) đa thang: |TB trái − TB phải| ở thang 20 / 40 / 80 / 160 / 320 ms × 4 dải (< 1 kHz, 1–3,4 kHz, > 3,4 kHz, cả dải);
  - (b) sai phân khung kiểu TDAM: max |Δmel| ±30 ms quanh tâm, thô và z theo cửa sổ, × 4 dải;
  - (c) kiểu PET: 1 − cos khung kề trên dải cao và cả dải, trừ trung vị;
  - (d) 40 dải |trái − phải| @ 80 ms và chênh mức.
- **Học / gộp:** HGB OOF 5 fold theo người nói, học trên vi + en. Gộp muộn z + λ·z(mới); chỉ đỉnh vi; tệp thật vi không VSS = 581 tệp, tệp sửa ghép = 1 543 tệp, 110 người.
- **Thước:** dải đuôi FPR 0,2–2 %, SE bootstrap 200 lần theo người.
- **Thời gian:** 174 s.

**Mức ứng viên (vi, 16 938 ứng viên, 3 880 dương):**

| tập đặc trưng | AUC ứng viên | AUC vùng đuôi (vft4v p ≥ 0,5) s0 / s1 / s2 | corr ~vft4v / ~A1 | top-15 tệp thật trùng (s0 / s1 / s2) |
|---|---|---|---|---|
| **full** (71) | **0,723** | 0,622 / 0,618 / 0,612 | 0,36 / 0,42 | 2 / 3 / 5 |
| chỉ sai phân + PET (10) | 0,658 | 0,558 / 0,552 / 0,550 | 0,26–0,28 / 0,33 | 2 / 3 / 4 |
| chỉ đa thang (20) | 0,650 | 0,532 / 0,541 / 0,531 | 0,25–0,26 / 0,30 | 1 / 1 / 2 |
| thang ≤ 40 ms (8) | 0,628 | | | |
| thang ≥ 160 ms (8) | 0,567 | | | |
| 40 dải @ 80 ms | 0,616 | | | |
| *đối chứng:* A1 (whisper FT) | 0,852 | 0,733 / 0,714 / 0,726 | 0,55–0,57 / 1 | |
| *đối chứng:* vft4v | 0,906–0,910 | 0,784 / 0,804 / 0,785 | 1 | |
| *m01 P2:* whisper L4 đóng băng | 0,656–0,667 | 0,590 / 0,595 / 0,592 | 0,19–0,28 | |

**Gộp muộn, Δ dải đuôi so với nền cùng seed (SE · P(Δ > 0)):**

| nền | +0,25 full | +0,5 full | +0,25 sai phân / PET | +0,25 đa thang |
|---|---|---|---|---|
| vft4v s0 / s1 / s2 | **+0,022** (0,012 · 0,96) / +0,017 (0,010 · 0,93) / +0,012 (0,017 · 0,62) | +0,026 / +0,014 / +0,005 | −0,006 / −0,008 / −0,008 | +0,001 / +0,001 / −0,011 |
| vft4v + A1 seed 0, theo nền s0 / s1 / s2 | +0,009 (0,011 · 0,83) / +0,014 (0,013 · 0,73) / +0,001 (0,012 · 0,45) | +0,005 / +0,009 / −0,010 | −0,010 / +0,001 / −0,010 | −0,010 / −0,007 / −0,006 |
| vft4v + A1 seed 1 | +0,018 (0,009 · 0,92) / +0,013 (0,010 · 0,81) / +0,000 (0,012 · 0,54) | +0,017 / +0,013 / −0,005 | −0,012 / −0,003 / −0,013 | +0,001 / −0,008 / −0,003 |

Nền dải đuôi: vft4v 0,658 / 0,669 / 0,617; vft4v + A1 0,707 / 0,709 / 0,675. Nền + A1 tăng **+0,049 / +0,040 / +0,058**, khớp số A1 chính thức, nên phép đo này đáng tin.

**Đọc:**
- Họ phổ đóng băng **mạnh hơn mọi nền đóng băng m01 đã đo** (0,723 so với 0,57–0,67) và **độc lập nhất** (corr 0,36, top-15 trùng 1–5).
- Tín hiệu nằm ở **thang ngắn** (≤ 40 ms: 0,628; ≥ 160 ms: 0,567) và ở **phối hợp** các dải. Sai phân / PET riêng hoặc đa thang riêng đều **không** gộp được (Δ ≤ 0). ⇒ M1 phải học **phổ đầy đủ ở thang ngắn**, không phải một thống kê TDAM / PET riêng lẻ.
- Trên vft4v, cỡ lãi của nó (+0,017 TB) bằng whisper đóng băng (+0,017 TB, m01 P2). Whisper đi từ đóng băng lên tinh chỉnh (A1) thì lãi ×2,8 (+0,047), nhờ AUC 0,66 → 0,85 và AUC đuôi 0,59 → 0,73.
- Trên nền đã có A1, lãi của bản đóng băng còn khoảng một nửa (TB +0,009). Chỉ seed s0 / s1 dương; s2 bằng 0. **Chưa đủ để nhận ở dạng đóng băng** (khớp bài học k01 / m03). Giá trị của P1 là **cận dưới** cho M1, và bằng chứng rằng đuôi của họ phổ khác đuôi của vft4v / A1.
- **Giới hạn:** log-mel whisper có hop 10 ms, 80 bin; H0 (#19.1) cho thấy dấu seam nằm nhiều ở > 3,4 kHz với độ phân giải < 10 ms, nên P1 là cận dưới **cả về độ phân giải**. Chưa đo kênh xoá: bảng ứng viên chỉ có đỉnh cột 0.

## 5. Hai đề xuất

### M1 — Thành viên phổ phân giải cao, đa thang + sai phân khung (MRM / Temporal Pyramid / TDAM / PET), CNN nhỏ học từ đầu, gộp muộn chỉ vi

**Cơ chế.**
- Bài học m01: thành viên **khác nền, có tinh chỉnh, gộp muộn** mới hạ được ngưỡng bị đuôi chung giữ.
- Ba nền đã thử đều xuất phát từ biểu diễn lời học sẵn: XLS-R, whisper, Zipformer. Cả ba được huấn luyện để **bất biến** với kênh / seam (h19).
- Phổ thô thì ngược lại: nó giữ đúng «bất liên tục băng rộng tại seam» mà H0 xác định là nguồn tín hiệu chính.
- Đuôi tệp thật của vft4v là nhảy mức giữa lời, nhạc chèn, YouTube. Họ phổ xếp đuôi đó khác hẳn: P1 corr 0,36, top-15 trùng 2–5.

**Kiến trúc.**
- Đầu vào: STFT 512 / hop 40 mẫu (2,5 ms), 0–8 kHz, log, cửa sổ ±0,6 s quanh ứng viên (cùng bảng ứng viên A1).
- Thân: 2 nhánh ≤ 0,5 M tham số.
  - (i) **Kim tự tháp thời gian:** conv1d song song k = 3 / 7 / 15 / 31 khung trên trục thời gian, mỗi dải tần là một kênh. Đây là Temporal Pyramid, nhưng trên phổ thay vì XLS-R.
  - (ii) **Sai phân khung hai mức** (TDAM): Δ₁ và Δ₄ của phổ, attention theo thời gian.
- Đầu: lấy đầu A1 (trái / phải / |hiệu| ±5 khung quanh tâm), BCE nhãn ±100 ms.
- Dữ liệu và tăng cường: như A1 (vi + en). Thêm tùy chọn **tiền học** trên khung mốc của tập FT (`p4_hoc_ft3`) để bù việc không có nền học sẵn.

**Khác các hướng đã đóng.**
- h02 / k09 / k05 / m03: đặc trưng tay hoặc đóng băng **vào HGB**. M1 là thành viên **học end-to-end, gộp ngoài HGB**.
- h09 «học sinh log-mel»: chưng cất **từ thầy cùng nền**, nên kế thừa đuôi chung. M1 học **thẳng từ nhãn**.
- 2510 §4.4 detector chỉ biên: dùng XLS-R L12 đóng băng.
- Đề cử theo câu / TRACE: không học.

**RTF.**
- h09 đo CNN 1D log-mel 0,45 M tham số: **0,003** cả tệp (ước 4 nhân).
- Theo cửa sổ quanh ứng viên, STFT 2,5 ms: ước **0,002–0,005** [suy đoán; đo trong job cổng].

**GPU.**
- Học từ đầu 26 k cửa sổ: ≈ 2–4 phút / fold ⇒ 5 fold × 2 seed ≈ **0,3 GPU-giờ**.
- Có tiền học trên tập FT: + ≈ 0,5 GPU-giờ.

**Ước lượng.**
- Mức thành viên [suy đoán, neo vào P1]: tinh chỉnh nâng AUC 0,72 → 0,78–0,83, AUC đuôi 0,62 → 0,66–0,72, corr 0,36 → 0,45–0,55.
- Mô phỏng m01 P4b (AUC 0,82, corr 0,39) cho +0,07 TPR trên vft4v. Trên nền + A1, P1 cho thấy lãi còn ≈ ½, và Zipformer sẽ lấy thêm một phần.
- ⇒ **Δ dải đuôi trên STACK +0,01…+0,025 ⇒ 7a vi +0,01…+0,025** (hệ số §3). Kịch bản tốt +0,035.
- Req 10 ghép vi đi theo 7a; 7b / en / Req 11 không đổi (chỉ cột ghép vi).
- **P(qua A-0) ≈ 35 %. P(7a vi ≥ 0,80)**: M1 trên STACK < 5 %; STACK + Zipformer + M1 ≈ 10 %.

**Cổng đặt trước.**
- **Bước 0 (CPU, 0 GPU, ≈ 15 phút, job `00_`):** lặp P1 với STFT 2,5 ms (đọc wav, cùng 71 đặc trưng). ĐẠT khi có một trong hai:
  - AUC ứng viên vi ≥ **0,743** (P1 + 0,02);
  - Δ dải đuôi trên vft4v + A1 ≥ +0,015 ở ≥ 2/3 seed.
  
  BẠI thì vẫn được làm M1 trên log-mel 10 ms (đã cache), nhưng hạ kỳ vọng còn +0,005…+0,015.
- **A-0 (fold 0 sau khi học):** đủ cả bốn:
  - AUC ứng viên vi ≥ **0,80**;
  - corr ~vft4v ≤ 0,55 và ~A1 ≤ 0,60;
  - AUC vùng đuôi ≥ 0,65;
  - top-15 tệp thật trùng với vft4v + A1 ≤ 5/15.
- **A-1 (5 fold × 2 seed M1, CPU):** λ = 0,5 cố định, nền = vft4v + A1 (+ Zipformer nếu đã nhận). Đạt khi:
  - Δ dải đuôi ≥ **+0,015** ở 3/3 seed nền với **cả 2** seed M1;
  - P(Δ > 0) ≥ 0,85.
- **A-2 (chính thức, luật #174):** đạt khi:
  - tại f03 có vu oan (b) ≤ nền @ 0,5 %: 7a vi > nền ở ≥ 2/3 seed, TB Δ ≥ +0,015;
  - 7b vi, en (b1), Req 11 không đổi;
  - RTF đo ≤ 0,005;
  - điều kiện: tỉ số ×điều kiện / gốc của vang03, ồn, Zalo **không giảm quá 0,02** (xem rủi ro).

**Rủi ro riêng.**
- Phổ thô là thứ **bị codec / vang xoá đầu tiên** (H0: dải 300–3 400 Hz ×0,4). M1 nâng mức gốc mà không nâng ô điều kiện ⇒ **tỉ số điều kiện có thể tụt**, vì chỉ tiêu «≥ ×0,6 mức gốc» là tỉ số. Phải báo kèm.
- Đuôi tệp thật có thể là jump cut thật: m02 / q01. M1 bắt seam, nên sẽ chấm chúng cao. Cổng top-15 + AUC đuôi chặn rủi ro này.

### M2 — Đầu nhận biết biên (BAM: BE + BFA) thay đầu «TB 5 khung» của A1 (và Zipformer), RTF +0

**Cơ chế.**
- A1 hiện chỉ đọc 2 × 5 khung (±100 ms) quanh tâm cửa sổ 60 khung: TB trái, TB phải, |hiệu|. Phần ngữ cảnh còn lại và vị trí đỉnh thật (lệch tâm 20–60 ms) bị bỏ.
- BAM thêm:
  - (i) **nhánh biên khung** trên 60 khung (loss phụ λ 0,5, nhãn biên ±1 khung) — boundary enhancement;
  - (ii) **attention khung có hướng dẫn biên** (2 khối, 1 head, d 256): khung gần biên dự đoán chú ý chéo qua biên;
  - (iii) pool có trọng số thay TB cứng.
- [tài liệu] Ablation BAM @160 ms: FA −20 % EER, +BE −15 %, +BFA −8 %.
- [đo P1] Tín hiệu nằm ở thang ngắn ⇒ chỉ lấy phần **biên**. Phần «trong đoạn dài» của BISL (thang ≥ 160 ms AUC 0,567) để sau.

**Khác các hướng đã đóng.**
- k07: bộ chọn mép HGB trên đặc trưng **đóng băng**, cho Req 10. h05: giải mã dòng.
- M2 đổi **đầu của thành viên đã tinh chỉnh**, học lại cùng encoder, đo ở ứng viên.
- Chưa có thành viên nào của P4 dùng attention / nhánh biên. FT 7 lớp có lớp biên, nhưng đầu tuyến tính từng khung.

**RTF.** +0 (đầu ≈ 1 M tham số trên 60 khung; < 1 ms / ứng viên). Encoder whisper / Zipformer đã tính trong STACK.

**GPU.** Học lại A1 đầu mới: ≈ 40 phút / seed (5 fold × 4,5–8 phút) ⇒ 2 seed ≈ **1,4 GPU-giờ**. Zipformer đầu mới (nếu nhận) + ≈ 1,6.

**Ước lượng.**
- [suy đoán] AUC thành viên 0,852 → 0,865–0,88. Theo m01 P4b, mỗi +0,01 AUC thành viên ở corr ≈ 0,6–0,7 cho ≈ +0,01 TPR trên vft4v. Trên STACK chỉ một phần.
- ⇒ **7a vi +0,005…+0,015.** P(≥ 0,80) riêng < 3 %; cộng vào M1 + Zipformer thêm ≈ 2–3 điểm %.
- Cùng đầu này dùng được cho thành viên **en** nếu q02 dựng (Req 10 ghép en cần +0,001…+0,02): nhánh biên làm đỉnh sắc hơn, có lợi cho mốc ≤ 500 ms [suy đoán].

**Cổng đặt trước.**
- **A-0 (fold 0):** đủ cả hai:
  - AUC ứng viên vi ≥ A1 cùng fold + **0,015** (0,847 → ≥ 0,862);
  - corr ~vft4v ≤ 0,65.
- **A-1:** thay A1 bằng A1-BAM trong STACK (λ 0,5). Đạt khi:
  - Δ dải đuôi ≥ **+0,01** ở 3/3 seed nền × 2 seed thành viên;
  - P(Δ > 0) ≥ 0,85.
  
  Lưu ý: A1 s0 so với s1 đã lệch 0,004–0,006 trên dải, nên phải đủ 2 seed.
- **A-2:** như M1 (luật #174).

**Rủi ro.** Đầu mạnh hơn kéo corr với vft4v lên, nên lãi gộp có thể nhỏ hơn lãi AUC. Cổng corr chặn rủi ro này.

## 6. So số công bố với thước của P4 — chỗ KHÔNG so được

| khác biệt | công bố | P4 | hệ quả |
|---|---|---|---|
| loại đoạn sửa | TTS / VC / neural edit (PS, HAD, LPS, AiEdit) | **lời thật ghép lời thật**, cùng / khác bản ghi, xoá lời | đoạn TTS có dấu nội dung + dấu vocoder; mối thật–thật chỉ còn dấu seam. Số EER công bố là **cận trên lỏng** |
| điểm vận hành | EER (FPR = FNR, ≈ 2–10 %) | **FPR mức tệp 0,5 %/kênh**, ngưỡng do ~3 tệp thật quyết | thắng ở EER không suy ra thắng ở đuôi (bài học k01: +0,09 AUC → 0 ở ngân sách) |
| đơn vị | EER / F1 khung 20–160 ms | F1 dòng thao tác (7a / 7b), mốc ≤ 500 ms (Req 10) | ablation BAM / BISL đo trên khung trong miền; không có số mức tệp |
| miền | trong miền, cùng bộ sinh train / test | OOF theo người nói, cùng bộ sinh nhóm; đuôi = tệp thật YouTube | CFPRF ngoài miền: EER 7,61 → 43,25 (×5,7). Ta đang ở «trong miền» với tệp sửa, nhưng «ngoài miền» với đuôi tệp thật |
| xoá lời | PartialEdit tự nhận chưa định vị được xoá; AiEdit có «deletion» nhưng là neural edit | 7b 0,34 / 0,45 | **không có số công bố nào so được cho 7b / Req 10 xoá** (khớp m10) |
| tiếng Việt | SPADE / HQ-MPSD: ngôn ngữ ít quan trọng hơn hệ sinh | vi = trục yếu nhất | không có mô hình định vị mở nào có vi |

⇒ Tôi **không** dùng số tương đối của bài công bố làm lãi kỳ vọng trực tiếp:
- BAM: −38 % EER tương đối (5,79 → 3,58), trong miền;
- Temporal Pyramid: 3,87 so với TRACE 8,08.

Tôi chỉ dùng chúng để chọn **cơ chế**. Lãi P4 ước bằng: số thăm dò P1 ở mức ứng viên / tệp + hệ số A1 (§3) + mô phỏng m01.

## 7. Rủi ro chung
- **Đuôi là vết biên tập thật** (m02 / q01): M1 bắt seam băng rộng ⇒ có thể chấm jump cut YouTube **cao hơn** vft4v. Cổng «top-15 trùng» và «AUC đuôi» ở A-0 chặn rủi ro này.
- **Lãi đổi lấy vu oan:** A1 đã +3 vu oan ở seed 0. Mọi cổng dưới đây so ở **cùng số vu oan (b)** (luật #174), không chỉ @ 0,5 %.
- **Hai thành viên mới cùng lúc** (Zipformer + M1/M2): λ chọn trên OOF sẽ lạc quan. Vì vậy λ = 0,5 đặt trước, không quét.
- **Giấy phép:** chỉ dùng ý từ BAM (mã không giấy phép). Mã mẫu lấy từ WeDefense (Apache-2.0) / CFPRF (MIT) / PartialSpoof (BSD-3). M1 không cần trọng số học sẵn nào.

## 8. Kết luận
| # | hướng | requirement | ước lượng (7a vi trên STACK) | P(7a vi ≥ 0,80) | GPU-giờ | RTF | nhãn |
|---|---|---|---|---|---|---|---|
| **M1** | thành viên phổ 2,5 ms, đa thang + sai phân khung, CNN ≤ 0,5 M, gộp muộn vi | 7a vi, Req 10 ghép vi | +0,01…+0,025 (tốt +0,035) | < 5 % riêng; ≈ 10 % cùng Zipformer | bước 0: 0; 0,3–0,8 | 0,002–0,005 | **đáng thử** (bước 0 CPU trước) |
| M2 | đầu BAM (BE + BFA) cho A1 / Zipformer | 7a vi; Req 10 en nếu có thành viên en | +0,005…+0,015 | + 2–3 điểm % | 1,4 (+1,6) | +0 | thấp–đáng thử |
| — | audio-LLM, CFPRF, TDL, SAL-CSM, TRACE, S&C, SSL thứ hai | | đã đóng / đã có tương đương | | | | đóng |

- 7b, Req 10 xoá: không có phương pháp công bố nào so được; không đề xuất nào trong q10 nhắm tới. Mở M1 cho kênh xoá chỉ sau khi q03 dựng bảng ứng viên cột 1.
- Điều kiện (vang / Zalo): M1 có thể làm tụt tỉ số; M2 trung tính.

**Việc ngay, 0 GPU:** job `00_q10_sota_p2` (bước 0 M1, STFT 2,5 ms). Tôi **chưa** xếp job này. Long chọn thì xếp: ETA ≈ 15 phút; mã là P1 thay nguồn phổ.

## 9. Bước 0 M1 — chạy thật (12/11, Long duyệt xếp job CPU)

**Nền so mới (theo điều phối, #196):** STACK ĐẦY ĐỦ = vft4v + Zipformer-vi + whisper (thay A1), OOF `experts/P4/oof/m01_a2z_zipwh_<vft4v|vft4vs1|vft4vs2>.pkl`, 7a vi TB 0,802. Mọi Δ dưới đây tính trên nền này, so đúng seed nền. Số P1 ở §4 (nền vft4v + A1) giữ nguyên để tham chiếu.

**Cổng đặt TRƯỚC khi chạy** (ghi 12/11, trước khi job ra số; job `00_q10_sota_p2`, CPU, 0 GPU):
- Thành viên thử: 71 đặc trưng §4 tính lại trên **STFT 512 / hop 40 mẫu (2,5 ms), 257 bin, 0–8 kHz** từ wav (cùng cửa sổ ±0,6 s, cùng bảng ứng viên `ung.pkl`), HGB OOF 5 fold theo người nói như P1. Gộp z + **λ = 0,25 (cố định, bằng λ tốt của P1)**; λ 0,5 chỉ báo.
- **(i) tín hiệu:** AUC ứng viên vi (hi-res, full) ≥ **0,743** (= P1 0,723 + 0,02).
- **(ii) lãi trên STACK đầy đủ:** Δ dải đuôi FPR 0,2–2 % ≥ **+0,015** ở **≥ 2/3 seed nền**, mỗi seed đạt có P(Δ > 0) ≥ 0,85 (bootstrap 200 theo người).
- **ĐẠT bước 0 = (ii)**. (i) đạt mà (ii) trượt ⇒ «tín hiệu có, không cộng được trên nền mới» → không đề xuất GPU cho M1 ở dạng hiện tại, báo lại. (ii) đạt ⇒ đề xuất A-0 GPU (§5), **chờ báo lại, không tự xếp GPU**.
- Báo kèm: hi-res + mel 10 ms ghép (142 đặc trưng), corr, AUC vùng đuôi, top-15 trùng với nền mới, TPR @ 0,5 %.

**Kết quả** (job `00_q10_sota_p2`, rc 0, 12/11 02:56, 308 s; [đo] OOF, `scratchpad/n1111b/q10_sota/p2.out`):

| | hi-res 2,5 ms | mel 10 ms (P1) | hi-res + mel |
|---|---|---|---|
| AUC ứng viên vi (16 938 ứng viên) | **0,715** | 0,723 | 0,733 |
| AUC vùng đuôi (vft p ≥ 0,5), s0 / s1 / s2 | 0,615 / 0,619 / 0,602 | 0,622 / 0,618 / 0,612 | 0,632 / 0,634 / 0,613 |
| corr ~STACK | 0,39–0,40 | 0,39–0,41 | 0,41–0,43 |
| top-15 trùng STACK | 2 / 2 / 4 | 2 / 2 / 5 | 2 / 2 / 4 |

Đối chứng: STACK đầy đủ có AUC ứng viên 0,918–0,922, AUC vùng đuôi **0,830–0,840**. Dải đuôi nền 0,802 / 0,780 / 0,753 (TPR @ 0,5 % 0,793 / 0,769 / 0,723).

| Δ dải đuôi trên STACK (SE · P) | s0 | s1 | s2 |
|---|---|---|---|
| **+0,25 hi-res (cột cổng)** | **+0,000** (0,012 · 0,45) | +0,004 (0,012 · 0,62) | +0,001 (0,016 · 0,45) |
| +0,5 hi-res | −0,030 | −0,018 | −0,023 |
| +0,25 mel | −0,005 | −0,002 | −0,008 |
| +0,25 hi-res + mel | −0,005 | +0,002 | −0,005 |
| *(tham chiếu) trên vft4v: +0,25 hi-res* | +0,012 | +0,010 | +0,019 |

**CỔNG bước 0: BẠI.**
- (i) AUC 0,715 < 0,743.
- (ii) Δ dải đuôi trên STACK 0/3 seed ≥ +0,015 (+0,000 / +0,004 / +0,001).

**Đọc:**
- **Độ phân giải 2,5 ms không thêm thông tin** so với log-mel 10 ms (0,715 so với 0,723). Ghép cả hai chỉ +0,01 AUC. Giả thuyết «dấu seam < 10 ms bị log-mel làm mờ» **bị bác ở mức ứng viên**.
- Lãi đóng băng của họ phổ chỉ còn trên nền **vft4v trơn** (+0,010…+0,022). Đã có A1 thì còn ≈ ½ (P1). Có STACK đầy đủ (Zipformer + whisper) thì **về 0**: hai thành viên tinh chỉnh khác nền đã lấy hết phần độc lập mà phổ thô mang. Vùng đuôi của STACK ở mức 0,83–0,84, còn phổ thô chỉ 0,60–0,63.
- ⇒ **M1 không đề xuất bước GPU.** Tinh chỉnh chỉ có lý khi nó nâng AUC vùng đuôi từ 0,62 lên ≳ 0,80, tức ngang STACK. Khác whisper, M1 không có nền học sẵn để dựa vào, nên không có căn cứ cho mức nâng đó [suy đoán]. M1 **đóng** ở dạng hiện tại. Chỉ mở lại nếu có kênh mới mà STACK chết còn phổ sống: kiểm trên bộ điều kiện của q07, không phải 7a gốc.

**Cập nhật kết luận (thay §0 ý 3–4 và bảng §8):**
- **M1:** BẠI bước 0, đóng.
- **M2** (đầu BAM cho whisper / Zipformer, RTF +0): chưa đo, vẫn **thấp**. Trên nền 0,802 (đã chạm 7a vi 0,80 ở TB 3 seed), M2 chỉ còn ý nghĩa **tăng biên an toàn**, đặc biệt cho seed yếu (s2: dải đuôi 0,753). Ước +0,005…+0,015. Không xếp GPU khi chưa được duyệt.
- **Không phương pháp SOTA 2024–2026 nào còn lại có bằng chứng cộng được trên STACK đầy đủ.** 7b / Req 10 xoá: không có số công bố so được.
