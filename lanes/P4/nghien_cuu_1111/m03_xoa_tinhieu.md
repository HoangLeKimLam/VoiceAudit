# m03_xoa_tinhieu — họ tín hiệu MỚI cho mối xoá (7b vi / en, Req 10 xoá)

*Agent m03, 11/11/2026. Chỉ nghiên cứu + thăm dò CPU. Không học mạng, không GPU, không chạy ghep_thu.*

**Kết luận ngắn:**
- Đo 3 họ mới ở mức **ứng viên** (OOF, nền vft4v / vft4vs1): chồng nguồn trong crossfade (A), click / phần dư LPC cho cắt cứng (C), posterior CTC tiếng Việt (B).
- **A, C: đóng.** Đứng riêng AUC 0,58–0,73, nhưng gia tăng trên điểm hiện có = 0.
- **B (entropy CTC tại mối): dương nhỏ, có ý nghĩa thống kê.** Gia tăng AUC +0,007 (SE 0,003); dải điểm cao +0,03…+0,04 (P > 0 = 0,99). Bổ sung được cho whisper (whisper trên cùng tập +0,000). Mô hình đo là NC nên **chỉ được đo**: muốn dùng phải thay bằng mô hình Apache (espeak-phoneme) hoặc đầu CTC tự học.
- Phát hiện cấu trúc: **lỗ 7b vi nằm ở mối crossfade ≥ 20 ms** (40 % số mốc). Nhóm này được đề cử 49–56 %, bắt 3–15 %. Kể cả bắt hết mọi mốc cắt cứng / fade 5 ms đã được đề cử, 7b vi vẫn chỉ ≈ 0,61 < 0,65.

Mã và số thô: scratchpad `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/m03_xoa_tinhieu/`.
- `bang.py`: bảng ứng viên.
- `chan_doan.py`: phân rã theo fade.
- `tin_hieu.py`: trích họ A / B / C.
- `danh_gia.py`, `boot.py`, `voi_whisper.py`, `kiem_bay.py`: đo.
- Đầu ra: `*.out`.

Job đã chạy: `00_m03_xoa_tinhieu_A` (13 phút), `_B` (15 phút), `_C0_danhgiaA`, `_C_danhgia`. Cả 4 đều rc = 0.

---

## 1. Chẩn đoán từ số có sẵn

**1.1 Phân rã mốc xoá theo cách nối của bộ sinh** (`chan_doan.py`)
- Dữ liệu: oof vft4v / vft4vs1 cột 1, natvi / naten gốc. vi bỏ VSS.
- Ngưỡng xấp xỉ = phân vị 99,6 % của max tệp thật (không tách fold), tức xấp xỉ thô của thước @ 0,4 %.
- Đề cử = có ứng viên y = 1 trong ±0,1 s. Bắt = cột xoá ≥ ngưỡng trong ±0,5 s.

| fade (ms) | vi n | vi đề cử (s0 / s1) | vi bắt (s0 / s1) | en n | en đề cử | en bắt |
|---|---|---|---|---|---|---|
| 0 (cắt cứng) | 219 | 0,84 / 0,88 | **0,34 / 0,26** | 222 | 0,91 / 0,93 | 0,34 / 0,42 |
| 5 | 101 | 0,73 / 0,74 | 0,21 / 0,13 | 130 | 0,88 / 0,89 | 0,25 / 0,37 |
| 20 | 140 | **0,56 / 0,54** | **0,15 / 0,09** | 181 | 0,78 / 0,81 | 0,18 / 0,27 |
| 30 | 45 | 0,49 / 0,51 | 0,09 / 0,09 | 33 | 0,70 / 0,73 | 0,12 / 0,21 |
| 50 | 32 | 0,56 / 0,50 | 0,12 / 0,03 | 28 | 0,57 / 0,64 | 0,14 / 0,14 |
| **tất cả** | 537 | 0,70 / 0,71 | 0,23 / 0,16 | 594 | 0,84 / 0,86 | 0,25 / 0,34 |

Đọc bảng:
- Bộ xấp xỉ khớp R chính thức: 0,23 so với 0,25.
- Bộ sinh dùng `vaudit/edits.join`: crossfade cộng chồng cos nâng, cắt tại mốc âm tiết ASR (`build_natural.py`).
- Số tự đo ở mức ứng viên (dương so với âm tệp thật, nền ft4v): AUC của điểm s là 0,919 ở fade 0, 0,851 ở fade 5, **0,831 ở fade ≥ 20**. TPR tại p99 của âm lần lượt 0,45 / 0,32 / **0,25**.

**1.2 Trần nếu chỉ sửa được mốc cắt cứng** (số học trên bảng, vi s0)
- Giả sử bắt 100 % mốc fade 0 / 5 đã được đề cử (184 + 74), còn fade ≥ 20 giữ mức hiện tại (29 mốc). Khi đó R = 287 / 537 = 0,53. Với P ≈ 0,70 thì F1 ≈ **0,61**.
- ⇒ **Không có đường tới 0,65 nếu không nâng nhóm crossfade.** Mọi họ «dấu cắt cứng» (click, gián đoạn mẫu, LPC) có trần dưới đích.

**1.3 Vì sao nhóm crossfade ít dấu vết**
- Mốc cắt là ranh giới âm tiết ASR, thường rơi vào khe năng lượng thấp giữa hai âm tiết.
- Crossfade 20–50 ms ở đó trộn hai phần đuôi / đầu yếu. Thăm dò A tại **mốc thật** (chỉ để kiểm tính hợp lý, n = 25 mỗi nhóm) cho AUC 0,48–0,59 ở fade 20 / 30 / 50 (§4.2).
- Khớp với h02 / NGHIEN_CUU_0711 §E: «cắt ở khe năng lượng thấp xoá cả ba dấu».

## 2. Ý tưởng (xếp hạng)

| # | ý | thăm dò mức ứng viên | xếp |
|---|---|---|---|
| **1** | **Độ bất định posterior CTC / âm vị tại mối** («căn chỉnh rẻ»): entropy, JS trái–phải, độ tụt độ tin của mô hình CTC đã huấn luyện sẵn. Đưa 1–3 cột vào HGB kênh xoá | gia tăng AUC +0,007 (P 0,99); dải cao +0,03…+0,04 (P 0,99); bổ sung cho whisper | **đáng thử (nhỏ)** |
| 2 | Chồng nguồn trong crossfade (A): tụt độ tuần hoàn, đỉnh tự tương quan phụ không hài hoà, tụt tuần hoàn / tụt năng lượng | đứng riêng 0,43–0,67; gia tăng −0,001 (P 0,43) | **đóng** |
| 3 | Click / phần dư LPC 16 cho cắt cứng (C) | đứng riêng 0,64–0,65 vi (fade 0: 0,71–0,73); gia tăng **0,0000** | **đóng** (FT-4v đã có) |
| 4 | Đầu CTC tự học trên khung XLS-R sẵn có (RTF +0), thay cho mô hình NC | chưa đo; suy đoán | để ngỏ, chỉ làm nếu 1 qua cổng |

## 3. Cơ chế

**Ý 1 (B).** Mô hình CTC học phân bố chuyển tiếp âm vị liên tục của lời tự nhiên.
- Ở mối xoá giữa lời, khung quanh mối là trộn đuôi âm tiết A (đã đồng cấu về phía âm tiết bị xoá) với đầu âm tiết C. Mô hình chưa từng thấy chuyển tiếp này, nên posterior **dàn trải**: entropy tăng, độ tin tụt.
- Đây là thông tin ở **tầng nhãn âm vị**, không phải biểu diễn ẩn. Đó là lý do có thể bổ sung cho whisper L4 (biểu diễn ẩn trái / phải) và XLS-R Gustking (học phân biệt giả).
- **Không dùng nghĩa lời:** chỉ dùng độ bất định khung, không giải mã từ, không mô hình ngôn ngữ.

**Ý 2 (A, đóng).** Crossfade cộng hai nguồn hữu thanh thì trong 5–50 ms có hai F0 cùng lúc. Trên dữ liệu thì mối nằm ở khe yếu (§1.3), nên không có hai nguồn mạnh để chồng.

**Ý 3 (C, đóng).** Cắt cứng để lại bước sóng, nhìn thấy trong phần dư LPC (fade 0: 0,71–0,73). Nhưng điểm hiện tại đã bắt đúng nhóm này (AUC s 0,919), nên LR / HGB không lấy được gì thêm.

## 4. Bằng chứng

### 4.1 Thăm dò mức ỨNG VIÊN (OOF 5 fold theo người nói; đo, không phải mốc biết trước)

- Dương = ứng viên kênh xoá y = 1 (trong ±0,1 s mốc xoá thật). Âm = ứng viên kênh xoá trên **tệp thật** (vi bỏ VSS).
- s = cột xoá vft4v / vft4vs1 tại khung ứng viên.
- «dải cao» = chỉ giữ ứng viên có s ≥ p80 của âm (như h02).
- LR theo fold: [logit s] so với [logit s + họ]. HGB: 44 cột so với 44 + họ, trộn 0,5 logit với p6 (như `cham_bo_moi`), học riêng mỗi ngôn ngữ.
- TPR@q = tỉ lệ dương ≥ phân vị 1 − q của max ứng viên mỗi tệp thật. Với khoảng 430 âm thì đây là proxy **rất nhiễu**: @0,4 % tương ứng khoảng 1–2 tệp.

**Họ B (CTC, `nguyenvulebinh/wav2vec2-base-vietnamese-250h`, CC BY-NC 4.0, chỉ đo).** Tập vi nền ft4v: 805 ứng viên (376 dương, 429 âm thật). Riêng nền ft4vs1 chỉ đo phần giao: 433.

| đặc trưng | AUC riêng | dải cao | dương fade ≥ 20 | fade 0 |
|---|---|---|---|---|
| B_ent (entropy ±2 khung − trung vị cửa sổ) | **0,659** (s1 0,675) | 0,679 | 0,609 | 0,697 |
| B_conf_dip | 0,609 | 0,641 | 0,561 | 0,636 |
| B_js (JS posterior 80 ms trái / phải) | 0,580 | 0,595 | 0,555 | 0,580 |
| B_blank / B_dtok / B_dchg (dấu đảo) | 0,40 / 0,41 / 0,42 | 0,36–0,42 | | |

| gia tăng (bootstrap theo người nói, 300 lần, nền ft4v vi) | ΔAUC | Δ dải cao |
|---|---|---|
| s → s + CTC (6 cột) | +0,0067 (SE 0,0041, P 0,94) | **+0,0404** (SE 0,0135, P 0,99) |
| s → s + B_ent | +0,0071 (SE 0,0031, P 0,99) | +0,0314 (SE 0,0115, P 1,00) |
| s → s + whisper probe (k05, cùng tập) | −0,0006 (P 0,41) | −0,0023 (P 0,37) |
| s + whisper → + B_ent | **+0,0068** (P 0,98) | **+0,0295** (P 1,00) |
| s + whisper → + CTC | +0,0063 (P 0,93) | +0,0374 (P 0,99) |

- Proxy đuôi, LR 6 cột:
  - nền ft4v: TPR@0,4 % 0,301 → 0,218 (giảm), TPR@2 % 0,351 → 0,378;
  - nền ft4vs1 (433 ứng viên): ΔAUC +0,015, dải cao +0,031, TPR@0,4 % 0,245 → 0,216, TPR@2 % 0,357 → 0,444.
- ⇒ Thân và dải cao tăng ở cả hai nền. Đuôi @0,4 % chưa phân giải được (dấu âm, n ≈ 1–2 tệp).
- **Kiểm bẫy bộ sinh** (`kiem_bay.py`): chỉ giữ ứng viên giữa lời (VAD trái & phải ≥ 0,8; 330 dương / 346 âm) thì B_ent vẫn 0,641, B_js 0,553. Như vậy B_ent không chủ yếu là «trong lời so với trong ngừng».
- Ba cột dấu đảo (B_blank, B_dtok, B_dchg) có mùi bẫy: dương nằm giữa token. **Đừng đưa vào.**

**Họ A + C (mọi ứng viên kênh xoá, 2 nền, vi + en; `danh_gia_A.out`).**

| | vi ft4v | vi ft4vs1 | en ft4v | en ft4vs1 |
|---|---|---|---|---|
| AUC riêng tốt nhất | C_lpc 0,652 (fade 0: 0,729) | C_lpc 0,653 | A_dip_per_db 0,645 | A_dip_per_db 0,672 |
| A_dual (hai F0) | 0,446 | 0,430 | 0,496 | 0,504 |
| LR s → s + A + C | 0,875 → 0,874 | 0,885 → 0,886 | 0,920 → 0,918 | 0,916 → 0,915 |
| HGB 44 → 44 + A + C (trộn) | 0,872 → 0,875 | 0,877 → 0,877 | 0,916 → 0,916 | 0,909 → 0,907 |
| TPR@0,4 % HGB (44 → +A+C) | 0,125 → 0,199 | 0,162 → 0,139 | 0,273 → 0,237 | 0,210 → 0,120 |
| TPR@2 % HGB | 0,327 → 0,332 | 0,291 → 0,254 | 0,343 → 0,394 | 0,390 → 0,455 |

- Bootstrap trên tập 805 (vi ft4v): A + C ΔAUC −0,0011 (P 0,43); C riêng ΔAUC 0,0000.
- Dấu đuôi lẫn lộn ở 4 ô (2 lên, 2 xuống) ⇒ **null**.

### 4.2 Kiểm tính hợp lý tại mốc thật (chỉ để hiểu cơ chế; không phải thước)

`sanity.py`, vi, mỗi nhóm 25 mốc so với 60 ứng viên tệp thật:

| fade | A_dip_v | A_dual | C_lpc | C_lpc_rel |
|---|---|---|---|---|
| 0 | 0,64 | 0,35 | 0,75 | 0,81 |
| 5 | 0,60 | 0,45 | 0,56 | 0,56 |
| 20 | 0,59 | 0,50 | 0,45 | 0,61 |
| 30 / 50 | 0,48 / 0,56 | 0,50 / 0,47 | | |

Đọc: «hai nguồn trong crossfade» không có tín hiệu ngay cả tại mốc thật ⇒ đóng A ở gốc, không phải do đề cử. C chỉ sống ở cắt cứng, đúng nhóm đã được bắt tốt.

### 4.3 RTF (đo trên máy tải 40–76, 1 luồng; số thật trên máy rảnh sẽ thấp hơn)

| họ | cpu-s / ứng viên | ứng viên / s trên tệp thật vi (k05) | RTF 1 luồng | ước 4 nhân |
|---|---|---|---|---|
| A + C (numpy, ±250 ms) | 0,074 | 0,084 | **0,006** | 0,002 |
| B, cửa sổ ±1 s wav2vec2-base | 1,12 | 0,084 | 0,094 | ≈ 0,024 |
| B, cả tệp 10 s, 1 lần | — | — | 0,64 (tải 76) | ≈ 0,16 |

- Cửa sổ 2 s đo riêng: 2,87 cpu-s, tức máy đang chậm khoảng 5–10 lần. **Suy đoán** trên máy rảnh: cửa sổ wav2vec2-base 0,15–0,3 s ⇒ RTF 0,013–0,025 1 luồng.
- Bản Apache espeak (300M, xlsr-53) ước khoảng 3 lần chậm hơn ⇒ 0,04–0,08 1 luồng, ≈ 0,01–0,02 trên 4 nhân.
- Tệp 3 s với 16 ứng viên vẫn là ca xấu nhất (như k01). Cần trần số ứng viên được chạy CTC: chỉ ứng viên có s ≥ sàn.

### 4.4 Tài liệu 2023–2026 (ngoài bảng h02 §4.1)

| bài | năm | kết quả chính | liên quan / giấy phép |
|---|---|---|---|
| Negroni et al., «Analyzing the Impact of Splicing Artifacts in Partially Fake Speech» [arXiv 2408.13784](https://arxiv.org/abs/2408.13784) | 2024 (ASVspoof5 WS) | Chỉ ngưỡng trên dấu nối, không học: EER 6,16 % PartialSpoof, 7,36 % HAD ⇒ dữ liệu partial-spoof **thiên lệch theo dấu nối** | Khớp C: dấu cắt cứng dễ, đã có trong FT. Bài CC BY 4.0; mã không rõ |
| Wu et al., CFPRF [arXiv 2407.16554](https://arxiv.org/abs/2407.16554) | 2024 (ACM MM) | Khung + đề xuất tinh chỉnh biên; mAP HAD 99,2 %, LAV-DF 93,0 %, PartialSpoof **55,2 %** | Kiến trúc đề cử → tinh chỉnh giống verify; không riêng xoá, không xét ngân sách tệp thật |
| PhonemeFake [arXiv 2506.22783](https://arxiv.org/abs/2506.22783) | 2025 | Có thao tác xoá từ; bộ phát hiện 2 tầng (LSTM 1 s → khung 10 ms có cổng); không báo riêng xoá | Kiểu «thô → mịn có cổng» = đề cử + chấm lại; dữ liệu trên HF, giấy phép chưa rõ (bài CC BY-NC-ND) |
| PELM / AiEdit [arXiv 2601.21463](https://arxiv.org/abs/2601.21463) | 2026 | Prior xác suất mức từ (gom theo biên MFA) + audio-LLM; EER định vị 0,57 % HumanEdit, 9,28 % AiEdit; nói rõ khung-level **yếu với xoá** | Gần ý 1 nhất (căn chỉnh + gom theo từ), nhưng dùng LLM / nghĩa và vượt RTF. Ý 1 chỉ giữ phần âm vị, không giữ từ |
| Moussa et al., SigPointer [arXiv 2307.05641](https://arxiv.org/abs/2307.05641); [2207.14682](https://arxiv.org/abs/2207.14682) | 2023–2024 | Định vị xoá / chèn bằng pointer / seq2seq | Đã ghi ở h02 |
| `facebook/wav2vec2-xlsr-53-espeak-cv-ft` ([HF](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft)) | — | CTC nhãn âm vị đa ngữ (CV) | **Apache-2.0** ⇒ thay được cho mô hình vi NC, dùng chung vi + en |

- Không tìm thấy bài nào dùng **chồng hai nguồn / F0 kép trong crossfade** làm dấu sửa lời (tìm 2 lần); pháp y cổ điển chỉ nói crossfade 50–100 ms «khó thấy». Thăm dò §4.2 giải thích vì sao.
- Không bài nào dùng **entropy posterior CTC tại mối** làm dấu xoá ⇒ ý 1 chưa có tài liệu đỡ. Bằng chứng chỉ là thăm dò ở trên.

## 5. Khác gì các hướng đã đóng

- **h10 (bất ngờ SSL quantizer / InfoNCE), Ridge bất ngờ, h11 (codec):** dự đoán *biểu diễn* khung từ ngữ cảnh. B đo độ bất định của bộ phân loại **âm vị có giám sát**, tầng khác.
- **whisper L4 W06 (k01 / k05):** hiệu biểu diễn ẩn trái / phải. Trên cùng tập, whisper +0,000 còn B_ent +0,007 / dải cao +0,03 **sau khi đã có whisper** ⇒ không trùng thông tin.
- **h02 §5 «posterior âm vị qua mối không mang tin»:** đó là lập luận theo **xác suất chuyển âm vị** (ngữ âm học tiếng Việt đơn lập), chưa đo. Ở đây không dùng xác suất chuyển, mà dùng **độ dàn trải posterior khung**. Đã đo, và nó mang tin (P 0,99).
- **h15 đồng cấu (formant, VC / CV, VOT; 0,54), 12 đặc trưng tay (CONTEXT dòng 726), h02 8 tín hiệu (F0, ngừng, tương quan chu kỳ):** đặc trưng tay. A là họ «hai nguồn», chưa ai đo, nay **đóng bằng số**.
- **k09 (GLR fade, gai LPC) làm cột max-gộp / đặc trưng verify:** k09 đo trên sửa tay / cắt trong lặng. C đo ở mức ứng viên natvi / naten giữa lời: cùng kết cục null, nay **đóng cả cho natvi**.

## 6. Cách làm trong khung P4 (ý 1)

1. **Bước 0, 0 GPU, CPU ≈ 30–40 phút (job `00_`).**
   - Lặp `tin_hieu.py` họ B với `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (Apache) trên tập 805 vi và tập en tương ứng (≈ 800).
   - Đo `boot.py` + `voi_whisper.py`.
   - Cổng: Δ dải cao ≥ +0,02 với P > 0,95 ở vi, **và** không âm ở en.
2. **Bước 1, cổng thật, ≈ 0,2 GPU-h + CPU 1–1,5 h.**
   - Trích B_ent, B_js, B_conf_dip cho mọi ứng viên xoá natvi / naten của 3 nền (ft4v, ft4vs1, ft4vs2). GPU chỉ để trích offline; nộp chạy CPU.
   - Bản chép `k05.py` (giữ nguyên thước Ctx9 `Thuoc`, đã tái lập 0,347) với 3 cột mới thay cho `wh` / `v`.
   - Cột ghép giữ vft4v. Chỉ chạy ứng viên có s ≥ 0,02 để giới hạn RTF.
3. **Bước 2, nếu qua cổng:** chấm chính thức 3 seed + T4.5 + bộ báo như `50_k05_xoa_vi_du`.
4. **(Để ngỏ) Ý 4:** đầu CTC nhỏ học trên Common Voice vi / en (CC0), đặt trên khung XLS-R đã tính ⇒ RTF +0, không phụ thuộc mô hình ngoài. GPU 1–2 h. Chỉ làm nếu bước 1 qua mà RTF bước 1 sát 0,06.

## 7. Ước lượng tăng điểm (căn cứ)

- **Căn cứ 1:** h02 có ΔAUC +0,003…+0,006 ⇒ 7b trong nhiễu. k05 whisper có HGB +0,001 ⇒ 7b −0,012.
- **Căn cứ 2:** B có ΔAUC +0,007 (gấp khoảng 2 lần h02). Dải cao +0,03…+0,04 (gấp 5–10 lần), và đây đúng là vùng quyết định thước max-tệp.
- **Căn cứ 3:** proxy đuôi lẫn lộn (@0,4 % giảm, @2 % tăng +0,03…+0,09).
- **Ước (suy đoán):**
  - 7b vi +0,00…+0,03, xác suất qua cổng (+0,02) khoảng 1/4;
  - en: chưa đo; nếu dùng espeak thì +0,00…+0,02;
  - Req 10 xoá chạy theo recall 7b: +0…+2 điểm.
- **Xác suất đạt P0 (7b ≥ 0,65):** < 2 % cho cả vi lẫn en, kể cả khi ý 1 thành công. §1.2: trần chỉ với mốc cắt cứng là 0,61. Nhóm crossfade ≥ 20 ms cần dấu vết mà mọi họ cục bộ đo đến nay (kể cả A) đều không thấy.

## 8. Cổng đo đặt trước (bước 1)

So «+CTC» với «base» (k05 `base` w 0,5) trên **3 nền** ft4v / ft4vs1 / ft4vs2. Đạt khi thoả cả 6 điều kiện:
1. tb Δ7b vi (b) @ 0,4 % ≥ +0,02, và Δ > 0 ở ≥ 2/3 nền;
2. tb Δ trên dải 0,2 / 0,4 / 0,75 / 1 / 2 % ≥ +0,015, và ≥ 10/15 ô dương;
3. vu oan (b) @ 0,4 % tăng ≤ 1 tệp mỗi nền;
4. Δ7a vi ≥ −0,005;
5. tb Δ7b en (b1) ≥ −0,02, hoặc ≥ +0,02 nếu dùng espeak cho en;
6. RTF đo trên tệp thật vi (cpu-s / s, 1 luồng) ≤ 0,03.

Trượt điều kiện nào thì ghi lý do và dừng. Không chọn biến thể sau khi xem số.

## 9. Rủi ro

- **Bẫy bộ sinh:** cả tín hiệu B lẫn toàn bộ đích 7b natvi đều đo trên mối **giữa lời**. Người sửa thật cắt trong lặng 84–97 %; ở đó CTC thấy blank hai phía, nên B gần như **không có tác dụng** cho sửa tay (chỉ báo `p4_suatay_*`).
- **Giấy phép:** mô hình vi đã đo là CC BY-NC. Bản espeak Apache chưa đo, có thể yếu hơn ở tiếng Việt vì nhãn âm vị CV ít tiếng Việt.
- **Đuôi:** lãi thân / dải cao không chắc ra đuôi 0,4 % (bài học k01 / k05). Proxy @0,4 % ở đây đã âm ở cả 2 nền.
- **RTF:** số đo trên máy tải 40–76 không tin được. Phải đo lại trên máy rảnh trước bước 1.

## 10. Kết luận

- **Ý 1 (entropy CTC tại mối): đáng thử, mức nhỏ.** Họ đầu tiên trong 3 đợt có gia tăng **có ý nghĩa thống kê** ở mức ứng viên, và bổ sung được cho whisper. Nhưng cỡ lãi gợi ý +0…+0,03 7b, không đưa 7b tới 0,65.
- **Ý 2 (hai nguồn trong crossfade), ý 3 (click / LPC): thấp → đóng.** Có số mức ứng viên, 2 nền, 2 ngôn ngữ.
- **Chẩn đoán cho Long:** lỗ 7b vi chủ yếu ở mối crossfade ≥ 20 ms tại ranh giới âm tiết ASR. Kể cả bắt hết mọi mốc cắt cứng thì trần ≈ 0,61. Câu hỏi «có nên đặt kỳ vọng 0,65 trên kiểu nối này» thuộc m04 (dữ liệu) / m10 (trần).

## 11. Pha chạy 11/11 — bước 0 bằng espeak-phoneme (Apache-2.0): TRƯỢT

- Job `00_m03_xoa_tinhieu_s0` (cuda:0, 2 phút cho 10 147 cửa sổ). Mã ở `experts/P4/n1111/m03_xoa_tinhieu/m03.py`, bảng ở `experts/P4/dem/N1111_M03_XOA_TINHIEU.md`, CONTEXT #164 (tự ghi).
- Kết quả trên vi, 805 ứng viên: ΔAUC −0,0006 (P 0,45), Δ dải cao +0,0055 (P 0,81). AUC đứng riêng 0,56–0,60. Bản vi NC trước đó cho +0,0067 / +0,0404.
- en, 808 ứng viên: ΔAUC −0,0003, Δ dải cao +0,0025.
- ⇒ Tín hiệu nằm ở mô hình CTC **tiếng Việt** (NC), không chuyển sang mô hình âm vị đa ngữ. Không xếp cổng §8, không đo RTF.
- Đường còn mở duy nhất là ý 4 (đầu CTC tiếng Việt tự học trên Common Voice CC0, RTF +0). Chưa làm: cần Long quyết GPU.
