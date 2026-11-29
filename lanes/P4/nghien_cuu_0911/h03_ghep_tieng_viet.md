# h03 — 7a ghép tiếng Việt 0,662 vs tiếng Anh 0,825: vì sao thua 0,16 và cách đóng khoảng cách

> Agent nghiên cứu P4, 09/11/2026. Mọi số có nhãn **[thăm dò]** đều tự tính trên CPU (`nice 19`, 2 luồng, tổng ≈ 14 phút). Chúng **không phải số chính thức `ghep_thu`**. Mã và số thô nằm ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h03/p1…p10.py` (thư mục tạm, có thể bị dọn). Không đụng `p4_suatay_claude`, bộ nghe hay quarantine.
> Thước tái tạo gọi là **proxy**: chạy lại `fuse9.rows03` (chỉ kênh 03, `decode_file`) trên OOF `experts/P4/oof/t5.pkl`, f03 0,4 %, ngưỡng theo (ngôn ngữ, fold khác); vi tính theo dòng (b). Proxy cho 7a vi **0,653** / en **0,809**, chính thức là 0,662 / 0,825. Phần chênh còn lại do `cap_rows` và gộp dòng vùng; proxy không mô phỏng hai bước này.

## 1. Chẩn đoán từ số có sẵn: lỗ nằm ở đâu, bao nhiêu điểm

### 1.1 Toàn bộ khoảng cách nằm ở **recall**, precision vi còn cao hơn en
| [thăm dò] t5 @ 0,4 % | precision dòng ghép | recall thao tác ghép | F1 |
|---|---|---|---|
| vi (b) | **0,920** (457 / 497) | **0,506** (459 / 907) | 0,653 |
| en | 0,889 (779 / 876) | 0,742 (776 / 1 046) | 0,809 |

Muốn F1 vi = 0,80 khi P giữ 0,92 thì R phải lên **≈ 0,71** (+0,20). Nếu P tụt về 0,85 thì R cần ≈ 0,76.

### 1.2 Tách 23,6 điểm recall
| thành phần | số đo [thăm dò] | ≈ điểm R |
|---|---|---|
| **Ngưỡng (đuôi tệp thật vi)** | Ngưỡng ghép vi 0,84–0,87, en 0,41–0,66 (`DIEU_KIEN_verify_v1_kenh.md` của verify_v1: 0,88 / 0,60). Giữ nguyên điểm vi, chỉ thay bằng ngưỡng en cùng fold: R vi 0,506 → **0,655** | **≈ 15** |
| **Tín hiệu tại mối** (cùng một ngưỡng) | Ở ngưỡng tuyệt đối 0,6: R vi 66,7 % so với en 77,1 %. AUC (điểm tại mối so với max tệp thật) vi **0,931**, en **0,979** | **≈ 9** |
| trong đó: đề cử fuse1 (≤ 8 đỉnh, ±0,1 s quanh mép) | ≥ 1 mép có đỉnh: vi 93,2 %, en 97,5 %. Cả 2 mép: vi **54,9 %**, en 70,8 % | ≈ 4 |
| trong đó: cấu thành mức × fade | Chuẩn hoá vi theo tỉ trọng (mức × fade_ms) của en: R 0,506 → 0,520. vi có nhiều kỹ hơn (24 % so với 13 %) và nhiều fade 50 ms hơn (11 % so với 5 %) | **1,4** |
| thay / chèn, cùng / khác bản ghi | Tụt đều cả hai trục (thay −23, chèn −24). Dòng (b) vi 100 % là `cung_ban_ghi`, nên trục donor không giải thích được gì | 0 |

Đọc bảng: khoảng **60 % khoảng cách là do ngưỡng**, khoảng **40 % do tín hiệu tại mối**; cấu thành bộ sinh gần như không đóng góp.

### 1.3 Hạ ngưỡng vi một mình không tới 0,80, vì precision sập
[thăm dò] Khi vi dùng ngưỡng en: P 0,920 → **0,816**, F1 0,727, tệp thật vi có dòng ghép 2,4 %. Quét ngưỡng tuyệt đối 0,7 / 0,6 / 0,5 cho F1 0,713 / 0,734 / **0,748**. Ở ngưỡng 0,6 có 122 dòng sai, chia ra:
- **40** dòng nằm ở mối **xoá**: kênh ghép bắn ở mối nối đơn;
- **31** dòng nằm trên tệp **giọng máy** `may_thay` / `may_chen`. naten không có loại tệp này; ở ngưỡng gốc nó đã chiếm 23 / 40 dòng sai;
- 12 dòng trên tệp thật, 15 dòng trên tệp 02 cục bộ.

Vì vậy, nếu kéo được ngưỡng xuống thì phải đồng thời phân xử loại ghép / xoá, bằng không phần R được thêm sẽ mất qua P.

### 1.4 Ngưỡng vi cao vì tệp thật nào?
Ở 0,4 % với khoảng 465 tệp thật mỗi tổ hợp fold, ngưỡng mỗi fold chỉ là tệp đứng **thứ 2–3**. Toàn bộ đuôi do khoảng **10 tệp** quyết định.
- [thăm dò] Max cột ghép t5 vượt 0,6: vi **12 / 581 = 2,1 %**, gồm celeb 1,9 %, vox 2,7 %, vsasv 2,0 %; en **5 / 679 = 0,7 %**, toàn bộ từ EDACC (2,6 %; voxp 0 / 415, ami 0 / 72). Trong 7 tệp vi cao nhất có 4 tệp vsasv. Đỉnh phần lớn nằm **giữa lời** (75 % không ở chỗ lặng), nhảy mức |ΔdB| trung vị 6,9 dB. Ở mép đầu các đoạn ghép bắt được, con số này là 2,9 dB. Đỉnh không dồn về đầu tệp.
- [thăm dò] Độ nhạy: đưa N tệp thật vi cao nhất về 0 thì ngưỡng tb / R (proxy điểm mối) như sau. N = 2: 0,81 / 0,56. N = 5: 0,75 / 0,60. **N = 8: 0,66 (≈ en) / 0,64**. N = 11: 0,56 / 0,69. N = 15: 0,48 / 0,72. **Mỗi tệp đuôi đáng ≈ +1,5 điểm R.**
- **Đuôi bám theo nguồn YouTube, không bám theo tiếng Việt** ([thăm dò] verify_v1 `fcombo_v_vbal`, OOF cùng fold, tỉ lệ tệp có max ghép > 0,8):
  - lời đọc vi CV / FOSD / VLSP: **0 / 450** (vượt 0,5 cũng là 0);
  - cuộc gọi app vi thô DataHive: **0 / 117** (2 / 117 vượt 0,6, p99 0,60);
  - natvi celeb / vox / vsasv: 0,4 / 0,9 / 0,5 %;
  - nguồn đã biên tập VSS 2,8 %, YODAS2 **6,7 %**;
  - en: voxp / ami 0 %, edacc 0,5 %, cven 0 %, ICSI 5 %.

  Cả ba nguồn thật vi của dòng (b) đều gốc YouTube: celeb và vox theo tên shard; vsasv thì bản thật lấy từ các bộ xác minh người nói công khai, theo mô tả VLSP 2025 ([ISCA](https://www.isca-archive.org/interspeech_2024/hoang24b_interspeech.html)). Đây là suy luận, chưa kiểm thẻ bộ. Lời Việt thô không tạo đuôi. → Cơ chế khớp E4b (§23): đuôi vi gần như chắc là **vết hậu kỳ thật / xử lý trong tư liệu gốc**, giống VSS nhưng nhẹ hơn, **không phải** thuộc tính âm vị tiếng Việt. Không nghe thì không chốt được.

### 1.5 Tín hiệu tại mối: vi thua ở đâu
- [thăm dò] Theo nguồn: celeb R **47,7 %** (điểm mối trung vị 0,844), vox 55,3 % (0,921); en voxp 79,4 %, edacc 73,8 %, ami 60,2 %.
- Theo mức: vi thường 53,7 / kỹ **33,3** / vụng 72,5 / đa 46,9 %; en lần lượt 74,4 / 61,4 / 85,0 / 79,2 %. Điểm mối trung vị của vi kỹ chỉ 0,646.
- Theo fade_ms 0 / 20 / 50: vi 65,7 / 45,5 / **28,3 %**, en 81,5 / 70,6 / 55,1 %. Theo độ dài đoạn ≥ 1,5 s: vi 32 %, en 62 %.
- **Chất lượng thu khác hẳn** ([thăm dò] tệp thật). Dải động p95 − p5: vi **21–25 dB**, en 40–61 dB. Sàn p5: vi −38…−43 dBFS, en −58…−79 dBFS. Tức tư liệu vi có nền / nhạc liên tục. Trong vi, R ở bậc dải động thấp (≤ 27 dB, 70 % số thao tác vi) là **45,4 %**, bậc giữa là 63,6 % (en bậc giữa 75,7 %, ở ngưỡng riêng từng ngôn ngữ). Như vậy nền ồn giải thích một phần lớn chênh tín hiệu, nhưng **không** giải thích đuôi: tỉ lệ tệp thật vi vượt 0,6 là ≈ 2 % ở mọi bậc dải động.

### 1.6 Tách kiểm chứng viên theo ngôn ngữ: **hại vi**
[thăm dò p8] HGB 44 đặc trưng `verify_feats.pkl`, kênh ghép, 1 seed, OOF 5 fold; recall proxy ở 0,4 %.

| cách học | R vi | R en |
|---|---|---|
| gộp (như verify) | 0,480 | 0,777 |
| gộp + cờ ngôn ngữ | 0,423 | 0,800 |
| tách riêng từng ngôn ngữ | 0,432 | 0,750 |

Với n = 907, SE ≈ 0,017, nên vi −0,05 là khoảng 3 SE. vi **cần** dữ liệu en: phần thiếu là **thông tin**, không phải hàm quyết định lệch. → Đóng nhánh «verify / ngưỡng học riêng cho vi».

## 2. Chẩn đoán (tiếp): thanh điệu và mô hình nền

### 2.1 F0 qua mối: **không** mạnh hơn ở tiếng Việt
[thăm dò] parselmouth 10 ms, |ΔF0| giữa 60 ms hai phía mối, chỉ tính khi hai phía hữu thanh, so với điểm tự nhiên ngẫu nhiên trên tệp thật:

| | điểm tự nhiên \|ΔF0\| p50 / p90 / p99 (st) | tại mối p50 / p90 | AUC | AUC riêng ca **bị trượt** | TPR @ FPR 1 % mỗi điểm |
|---|---|---|---|---|---|
| vi | 0,96 / **6,26 / 19,4** | 5,69 / 14,7 | 0,819 | 0,800 (n 316) | **3,2 %** |
| en | 0,70 / 2,66 / 12,5 | 2,55 / 8,66 | 0,797 | 0,727 (n 132) | 5,0 % |

Ở mối, F0 tiếng Việt nhảy mạnh hơn. Nhưng lời Việt tự nhiên cũng nhảy mạnh: thanh, ngã / nặng hầu hoá, đuôi p99 19 st. Nên ở vùng FPR thấp mà ngân sách đòi, tiếng Việt còn **kém** en. AUC này còn lạc quan, vì điểm đối chứng rơi giữa âm tiết. h14 đối chứng đúng ranh giới âm tiết thì chỉ được AUC 0,59–0,68, và thanh chỉ cộng thêm +0,004–0,007. → **Không phải đòn bẩy cho 7a.** verify đã có F0 trái / phải (cửa sổ 300 ms), nên thêm F0 cục bộ trùng với §19.E và h14 đã đóng.

### 2.2 Mô hình nền thiên tiếng Anh: đúng
- Gustking = XLSR-53 → tinh chỉnh **nhận giới tính trên LibriSpeech (en)** → tinh chỉnh **deepfake ASVspoof2019 (en)** (thẻ mô hình trong `VoiceAudit_dl/.cache/hf`, Apache-2.0). XLSR-53 học 56k giờ thuộc 53 ngôn ngữ; tiếng Việt chỉ có phần BABEL (điện thoại hội thoại), chưa tới 1 % (ước tính; bảng chi tiết trong bài XLS-R là hình, chưa trích được: [arXiv 2111.09296](https://arxiv.org/abs/2111.09296)). Hai bước tinh chỉnh sau đều chỉ dùng tiếng Anh.
- Tài liệu: localizer chuyển ngôn ngữ thì **AUC giữ, còn chỉ số theo ngưỡng tụt**, và tác giả đề nghị hiệu chuẩn theo ngôn ngữ (Temporal Pyramid, [arXiv 2606.16837](https://arxiv.org/abs/2606.16837), 2026). Mọi hệ thống tụt mạnh trên HQ-MPSD đa ngôn ngữ ([arXiv 2512.13012](https://arxiv.org/abs/2512.13012), 2025). SPADE 12 ngôn ngữ ([arXiv 2609.25197](https://arxiv.org/pdf/2609.25197), 2026): học đa ngôn ngữ thì localizer tổng quát tốt hơn. Không bài nào có tiếng Việt và ghép lời thật.
- **[thăm dò p7] SSL tiếng Việt so với khung hệ thống.** Mô hình thử là wav2vec2-base-vietnamese-250h, có sẵn trong cache, giấy phép CC BY-NC-SA nên **chỉ đo**.
  - Dữ liệu: mỗi ngôn ngữ 70 tệp có 1 thao tác ghép (thường + kỹ, không VSS), tức 140 mép, cộng 50 tệp thật.
  - Probe: |tb 5 khung trái − tb 5 khung phải| → chuẩn hoá → PCA 32 → logistic C 0,05, GroupKFold 5 theo người nói.
  - Âm A: vị trí ngẫu nhiên. Âm B: chỗ nhảy mức lớn nhất trong tệp thật.

  | AUC | vi-SSL L4 | **vi-SSL L8** | vi-SSL L12 | XLS-R Gustking L12 PCA64 (hệ thống) |
  |---|---|---|---|---|
  | vi, âm A / B / A+B | 0,682 / 0,750 / 0,675 | **0,757 / 0,802 / 0,751** | 0,643 / 0,643 / 0,603 | 0,690 / 0,720 / 0,661 |
  | en (đối chứng), âm A / B / A+B | 0,700 / 0,842 / 0,653 | 0,639 / 0,855 / 0,639 | 0,544 / 0,818 / 0,581 | **0,727 / 0,871 / 0,715** |

  → Kết quả **bắt chéo**. Trên vi, tầng giữa của SSL học bằng tiếng Việt (YouTube vi, cùng miền nguồn) hơn khung hệ thống **+0,07…+0,09 AUC**. Trên en thì thua 0,02…0,09. Đây là dấu hiệu thông tin mối vi bị thiếu trong biểu diễn nền, không chỉ thiếu ở dữ liệu học. Giới hạn: n = 140 dương mỗi ngôn ngữ (SE AUC ≈ 0,03, chênh ≈ 2–3 SE); khung hệ thống đã nén PCA64; probe tuyến tính thô (E3 dùng âm khớp nguồn / ngừng / dB, ở đây chưa khớp).
  - RTF wav2vec2-base: **0,22** khi đo trên 2 luồng, máy tải 34 / 40 nhân. Trên 4 nhân rảnh, ước 0,04–0,07 cho cả tệp; ước tính này chưa đo.

### 2.3 SSL tiếng Việt / đa ngôn ngữ dùng được
| mô hình | cỡ | dữ liệu vi | giấy phép | dùng được? |
|---|---|---|---|---|
| [nguyenvulebinh/wav2vec2-base-vi](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vi) (và `-250h` có sẵn trong cache) | 95M | **13k giờ YouTube vi**, cùng miền celeb / vox | **CC BY-NC 4.0** (bản 250h: NC-SA) | chỉ đo, phải hỏi |
| wav2vec2-large-vi (cùng tác giả) | 317M | 13k giờ | NC | chỉ đo; quá nặng cho CPU |
| [mHuBERT-147](https://arxiv.org/pdf/2406.06371) | 95M | 147 ngôn ngữ, 90k giờ | CC BY-NC-SA 4.0 | chỉ đo |
| [w2v-BERT 2.0](https://huggingface.co/facebook/w2v-bert-2.0/blob/refs%2Fpr%2F3/README.md) | 600M | đa ngôn ngữ, hàng triệu giờ (chưa kiểm số vi) | **MIT** | mở, nhưng RTF CPU vượt xa 0,06 → chỉ làm thầy (chưng cất) |
| [PhoWhisper](https://github.com/VinAIResearch/PhoWhisper) tiny / base / small (encoder) | 39–244M | Whisper + 844 giờ vi | BSD-3 (thẻ HF) / Apache-2.0 (GitHub): **mở** | **có**. Encoder nhận 30 s đệm, phải cắt cửa sổ |
| whisper-small (có sẵn trong cache) | 244M | 680k giờ, có vi | MIT | có, cùng ràng buộc 30 s |

## 3. Ý tưởng (xếp hạng)
| # | hướng | nhắm vào | kết luận |
|---|---|---|---|
| **A** | Thành viên **SSL học bằng tiếng Việt** (encoder mở, chỉ chạy quanh ứng viên) → cột đặc trưng cho verify (ensemble-as-features) | ≈ 9 điểm tín hiệu tại mối; có thể một phần đuôi | **đáng thử** (hứa hẹn nhất) |
| **B** | FT-3r với dữ liệu **«nền / nhạc TRƯỚC khi sửa»** (miền dải động thấp kiểu YouTube vi) → thêm 1 thành viên đặc trưng | R ở bậc dải động thấp (70 % mối vi, R 45 %) | **đáng thử** |
| **C** | Giải mã v3: **phân xử loại** đỉnh ghép đơn trùng mối xoá | precision khi ngưỡng hạ (40 / 122 dòng sai ở 0,6) | **thấp** một mình; chỉ bật kèm A / B nếu ngưỡng vi tụt |
| — | verify / ngưỡng riêng cho vi; F0 / thanh; âm cứng YouTube vi | — | **đóng / thấp** (§1.6, §2.1; đuôi nhiều khả năng là vết cắt thật nên làm âm là học sai nhãn, như E6b) |

## 4. Cơ chế
- **A.** Biểu diễn nền đi theo chuỗi XLSR-53 → LibriSpeech → ASVspoof, chỉ có tiếng Anh ở hai bước tinh chỉnh. p7 cho thấy một SSL học 13k giờ YouTube vi mang **thêm thông tin mối riêng cho vi**: tầng 8 hơn +0,07…+0,09 AUC trên vi và thua trên en. Đây là bằng chứng bắt chéo, nên không thể chỉ là probe dễ hơn. verify (HGB) đã cho thấy thêm thông tin trực giao dưới dạng cột thì lãi: vfdt5 được +0,022 7a vi chỉ nhờ 5 thành viên **cùng nền**. Cột từ nền **khác ngôn ngữ** là trục mới. Nếu cột mới cũng đẩy điểm của các tệp đuôi xuống (đuôi là vết hậu kỳ, không giống mối của bộ sinh, xét trong không gian vi-SSL), thì phần ngưỡng cũng có lợi. Đây là suy đoán.
- **B.** 70 % mối vi nằm trong bản ghi dải động ≤ 27 dB, có nền / nhạc liên tục; en gần như không có (19 / 1 046). Bộ phát hiện học ghép trên lời sạch, nên khi mối bị nền che thì R vi ở bậc này chỉ còn 45 %. Khi trộn nền vào bản gốc **trước** khi cắt dán, đoạn cho mang nền ở thời điểm khác, nên mối có **gián đoạn nền**. Đây đúng là vết mà ghép thật trên tư liệu YouTube để lại. Cách làm cùng logic với «vang trước khi sửa» đã thắng ở D′: ghép en 14 → 32 %, xoá 2 → 31 % trên bộ vang-trước. Bản sinh đôi thật (trộn nền, không sửa) bắt buộc phải có làm âm, để mô hình không học «nền = sửa».
- **C.** Một mối xoá là mối đơn. Kênh ghép bắn ở đó tạo dòng ghép sai. Phân xử: đỉnh ghép **không cặp được**, mà trong ±0,1 s có đỉnh xoá vượt ngưỡng xoá với logit xoá ≥ logit ghép, thì bỏ dòng ghép.

## 5. Bằng chứng
- **Tài liệu:**
  - Chuyển ngôn ngữ: AUC giữ nhưng chỉ số theo ngưỡng tụt, cần hiệu chuẩn ([2606.16837](https://arxiv.org/abs/2606.16837), 2026).
  - HQ-MPSD: tụt mạnh trên đa ngôn ngữ ([2512.13012](https://arxiv.org/abs/2512.13012), 2025).
  - SPADE: học đa ngôn ngữ giúp localizer trên ngôn ngữ chưa gặp ([2609.25197](https://arxiv.org/pdf/2609.25197), 2026).
  - Thẻ Gustking (Apache-2.0): nền XLSR-53 → giới tính LibriSpeech → ASVspoof2019.
  - wav2vec2-base-vi 13k giờ YouTube vi (CC BY-NC 4.0); PhoWhisper (BSD-3 / Apache-2.0); w2v-BERT 2.0 (MIT); mHuBERT-147 (CC BY-NC-SA).
  - Tất cả là bằng chứng gián tiếp. Chưa bài nào làm ghép lời thật tiếng Việt.
- **Thăm dò của h03** (§1–§2): p1–p4 (tách P / R, ngưỡng, đề cử, dòng sai), p5 (chất lượng thu, F0), p6 (tệp đuôi), p7 (SSL vi so với XLS-R), p8 (verify theo ngôn ngữ), p9 (độ nhạy đuôi), p10 (đuôi theo nguồn trong và ngoài).
- **Suy đoán** (chưa có bằng chứng trực tiếp):
  - đuôi vi là vết hậu kỳ thật;
  - A làm hạ đuôi;
  - RTF trên 4 nhân rảnh.

## 6. Khác gì các hướng đã đóng
- **A** khác h10 (XLS-R 300M lần hai, cùng ngôn ngữ nền, vượt RTF), TRACE / chọn tầng (cùng một XLS-R), H2 LoRA và FT-3r (cùng nền Gustking), h09 (chưng cất, hoãn vì không có thầy).
  - Điểm khác: **nền tiền huấn luyện bằng tiếng Việt / đa ngữ mạnh vi**, được chọn bằng một probe **bắt chéo vi / en** (bằng chứng mới, p7).
  - Chỉ chạy ở cửa sổ quanh ứng viên, và vào verify dưới dạng cột (con đường đã thắng duy nhất: vfdt5).
- **B** khác «tăng cường vang / ồn trong tập HỌC verify» (ồn thêm **sau** khi sửa, đặc trưng tay), D3 (vang **sau**), kcombo (kênh truyền) và tvcombo (tệp dài).
  - Điểm khác: nền **trước** khi sửa, để cắt dán cắt cả nền. Đích là chế độ dải động thấp mà §1.5 chỉ ra.
- **C** khác «giải mã cặp» (đóng §19.B: bắt buộc cặp nên mất R) và `capho`. C không đòi cặp, chỉ đổi loại của đỉnh đơn trùng mối xoá.
- **Đóng thêm bằng thăm dò này:**
  - verify / ngưỡng theo ngôn ngữ (p8: vi −0,05 R);
  - F0 / thanh qua mối ghép (p5: TPR @ 1 % mỗi điểm 3,2 % vi so với 5,0 % en; khớp h14).

## 7. Cách làm trong khung P4
- **A.**
  - (0) Cổng CPU: lặp p7 với **encoder mở**, cụ thể PhoWhisper-base / small và whisper-small (có sẵn trong cache). Âm khớp nguồn + độ dài ngừng + dB như E3, và ≥ 300 mép mỗi ngôn ngữ. Đo RTF trên 4 nhân rảnh với tệp 3 s / 10 s / 300 s.
  - (1) Trích tầng tốt nhất ở cửa sổ ±0,6 s quanh ≤ 3 ứng viên fuse1 mỗi 16 s, cho natvi / naten và 15 bộ P4 (GPU khi HỌC, khoảng 1–2 giờ).
  - (2) Mỗi fold k: học đầu nhỏ (logistic / MLP 1 lớp) trên fold ≠ k, rồi ra 3 cột tại ứng viên: logit, ‖L − R‖ chuẩn hoá, z cục bộ.
  - (3) `cham_bo_moi.py --ft-dt …` thêm thành viên `vissl` → `vfdt6` → t6 = ghép vfdt6 + xoá tb 7 bản.
  - OOF giữ theo fold người nói.
  - Nộp chạy CPU: chỉ quanh ứng viên. Nếu RTF vẫn vượt thì chưng cất tầng đó sang CNN nhỏ (h09) hoặc dùng PhoWhisper-tiny.
- **B.**
  - Sinh `p4_hoc_nentruoc` (`e2_sua_thuoc.py` thêm hàm). Lấy nguồn natvi / naten **không VSS**, người nói ngoài bộ chấm như `p4_hoc_ft3`. Trộn MUSAN nhạc / ồn ở SNR 12–25 dB vào bản gốc, rồi mới ghép / chèn / xoá (S1–S4 + thường). Kèm bản sinh đôi thật có nền.
  - FT-3r `+p4_hoc_ft3 +p4_hoc_nentruoc`, 5 fold (`run_ft3_fold.sh`, tag `ft3n`), làm thành viên thứ 6 trong `--ft-dt`.
  - Chấm thêm một bộ mới `p4_nentruoc` (seed khác, chỉ chấm) để đo đúng cơ chế.
- **C.** Thêm cờ `--phanxu` vào `experts/P4/giai_ma_v3.py`, quét 1 tham số (cửa ±0,1 s). Chỉ bật khi A / B đã kéo ngưỡng vi xuống.
- **Đo chính thức (Long chạy):**
  - `bash .tmp_v6/wf/run_serial.sh .venv/bin/python -m v6.product.ghep_thu --name p4_t6 --col ghep=experts/P4/oof/t6.pkl:0 --col xoa=experts/P4/oof/t6.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025`
  - rồi `experts/P4/bao_3_dong.py --bound gt_p4_t6 --f03 0.004` và `experts/P4/bao_3_dong_en.py`.
  - Lọc nhanh trước khi chạy `ghep_thu`: proxy p1 (17 s CPU, lệch ≤ 0,016 so với chính thức).

## 8. Ước lượng tăng điểm (7a vi dòng b, @ 0,4 %)
| hướng | ước lượng | căn cứ |
|---|---|---|
| A | **+0,01…+0,04** (0,662 → 0,67–0,70) | p7: +0,07–0,09 AUC thô trên vi. Sau khi xếp chồng vào 61 cột verify, lợi thường co 3–5 lần (vfdt5: 5 thành viên cùng nền cho +0,022). Nếu A hạ được ≥ 5 tệp đuôi thì cộng thêm khoảng +0,04 (p9: mỗi tệp đuôi ≈ +1,5 điểm R) — đây là phần không chắc |
| B | **+0,01…+0,03** | Nâng R bậc dải động thấp 45 → 50–55 % (70 % số mối vi) thì R tổng +4–7 điểm. Thành viên dữ liệu trước nay hay đổi 7a lấy 7b (D′), nên lấy cận dưới |
| C | +0,002 (ngưỡng hiện tại); +0,02 nếu ngưỡng vi về ≈ 0,6 | đếm dòng sai §1.3 |
| A + B + C | **≈ 0,68–0,72** | Qua M1 (0,68); **không tới 0,80** chừng nào ≈ 10 tệp đuôi YouTube vi còn quyết định ngưỡng. Với P 0,92, 0,80 cần R 0,71. Tín hiệu tốt nhất mà không hạ đuôi chỉ tới R ≈ 0,58–0,62 |

## 9. Chi phí
- **A:** cổng 0,5 ngày CPU; trích + học 1,5 ngày, ≈ 2 GPU-giờ (encoder base trên 9 010 + bộ P4) + 1 giờ CPU HGB; RTF phải đo.
- **B:** 0,5 ngày sinh dữ liệu (CPU); 5 fold × ≈ 1,5 giờ = **8–10 GPU-giờ** (+ seed 2 nếu cần); 0,5 ngày gộp / đo.
- **C:** 0,5 ngày CPU.
- Không hướng nào thêm ứng viên, nên Req 4 / vu oan chỉ đổi qua điểm.

## 10. Rủi ro
- **Giấy phép A:** SSL vi mạnh nhất (13k giờ YouTube) là NC, chỉ được đo. Encoder mở (PhoWhisper / Whisper) có thể không lặp lại được hiệu ứng bắt chéo, vì Whisper chỉ học ASR và encoder nhận cửa sổ 30 s. Cổng (0) kiểm điều này trước khi tốn GPU.
- **RTF A:** 0,22 đo trên 2 luồng ở máy tải cao. Cả tệp ngắn có thể vượt 0,06, nên phải giới hạn số cửa sổ hoặc chưng cất.
- **Đuôi ≈ 15 điểm nằm ngoài tầm mô hình** nếu đó là vết hậu kỳ thật trong celeb / vox / vsasv. Ủng hộ cho điều này: lời Việt thô / đọc 0 / 567 tệp > 0,8, trong khi nguồn YouTube 0,4–0,9 %, nguồn đã biên tập 2,8–6,7 %. Đây là thông tin để người dùng tự quyết; h03 **không** đề xuất đổi thước.
- B có thể dạy «nền = sửa» (cần bản sinh đôi). Kinh nghiệm D′ / ve*: thành viên mới hay đổi 7a lấy 7b, nên cổng phải giữ 7b.
- Số thăm dò nhỏ: p7 có 140 mép / ngôn ngữ; p8 chỉ 1 seed; proxy lệch 0,01–0,016.

## 11. Cổng đo
- **A-0 (CPU):** vi-AUC (encoder mở, âm khớp kiểu E3, ≥ 300 mép) ≥ XLS-R + 0,04, CI 95 % không chứa 0. RTF quanh 3 ứng viên trên 4 nhân ≤ 0,03. Hụt → dừng A, hoặc hỏi Long dùng NC để đo trần.
- **A-1 / B-1 (chính thức):**
  - vi (b) 7a ≥ **0,682** (+0,02) @ f03 0,4 %;
  - vu oan kênh 03 vi (b) ≤ 5 / 570, en thô 0 / 53;
  - en 7a ≥ 0,82;
  - 7b vi / en không tụt quá 0,01;
  - 3 seed HGB. Thiếu một điều kiện → không nhận.
- **Chẩn đoán đi kèm:** số tệp thật vi (b) vượt 0,6 (hiện 12 / 581) và ngưỡng ghép vi tb (hiện 0,857). A giảm đuôi khi số tệp ≤ 8.
- **C:** 7a vi ≥ +0,005 và 7b không giảm, ở điểm vận hành mới.

## 12. Kết luận
- Vi thua en 0,16 về 7a **chỉ do recall**: R 0,51 so với 0,74, trong khi P vi còn cao hơn (0,92 so với 0,89). Khoảng 23,6 điểm R tách được như sau:
  - **≈ 15 điểm do ngưỡng.** Ngưỡng ghép vi 0,86 so với en 0,66, và khoảng 10 tệp thật YouTube vi quyết định ngưỡng đó. Lời Việt thô không có đuôi này, nên đây nhiều khả năng là vết hậu kỳ trong tư liệu, không phải đặc tính tiếng Việt.
  - **≈ 9 điểm do tín hiệu tại mối**: nền ồn với dải động 21–25 dB, mô hình nền chỉ học tiếng Anh, đề cử 4 điểm.
  - Cấu thành bộ sinh chỉ 1,4 điểm.
- **F0 / thanh không phải đòn bẩy.** Tách verify theo ngôn ngữ thì hại.
- **A — đáng thử** (hứa hẹn nhất, có bằng chứng bắt chéo mới).
- **B — đáng thử.**
- **C — thấp** (chỉ đi kèm).
- Kỳ vọng thực tế: 7a vi **0,68–0,72** (qua M1). Mức 0,80 chưa thấy đường nếu không hạ được đuôi tệp thật YouTube vi.
