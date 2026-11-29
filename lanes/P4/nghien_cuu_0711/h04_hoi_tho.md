# h04: Hơi thở, tiếng môi, từ đệm và phân bố độ dài ngừng (07/11/2026)

Kết luận ngắn: **thấp**. Khi cắt kiểu người (cắt ở điểm năng lượng thấp nhất trong khoảng ngừng), chỗ ngừng tại mối chỉ dài hơn chỗ ngừng tự nhiên một chút (AUC 0,56–0,65). Ở ngân sách vu oan 0,5 %/tệp, tín hiệu này gần như không bắt được gì (0–0,5 %), và ghép OR với verify_v1 chỉ thêm ≤ 0,6 điểm. Riêng giả thuyết «cắt cụt hơi thở» chưa kiểm được bằng bộ phát hiện hơi thở thật: lệnh chạy Respiro-en bị chặn vì nó là mã tải từ ngoài về.

## 1. Ý tưởng
Khi người sửa xoá lời trong Audacity, họ cắt ở chỗ lặng giữa hai từ. Vì vậy tín hiệu «vết nối» (seam) mà fuse1 / verify_v1 đang bắt gần như biến mất. Những thứ có thể còn sót lại:
- (a) **Độ dài ngừng bất thường** so với phân bố ngừng của chính người nói trong tệp. Sau khi xoá, chỗ ngừng tại mối = phần trái của khoảng ngừng i + phần phải của khoảng ngừng j.
- (b) **Hơi thở bị cắt cụt** (tiếng hít bị chặt giữa chừng), hoặc **hơi thở bị xoá** làm hai nhịp thở dính thành một chuỗi nói quá dài không hít.
- (c) **Tiếng môi / click** trước tiếng nói bị lệch chỗ.
- (d) **Xoá từ đệm** («ừm / à / uh / um»): đây là thao tác xoá phổ biến nhất ngoài đời.

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót)
verify_v1 bắt bất liên tục băng rộng tại seam. Các tín hiệu (a)–(d) là **cấu trúc thời gian và sinh lý của lời nói**, không phụ thuộc vào việc mối nối có mượt hay không. Về lý thuyết, chúng sống qua nối khớp dạng sóng và crossfade.

Đo trên dữ liệu thì cơ chế yếu hơn kỳ vọng, vì ba lý do:
1. **Điểm cắt «như người» rơi vào room tone thuần.** Ở 80 % (en) / 89 % (vi) số khoảng ngừng, điểm năng lượng thấp nhất (đúng quy tắc `bien()`) cách sàn nhiễu < 3 dB. Tức là người sửa gần như không bao giờ chặt vào giữa tiếng thở; tiếng thở, nếu có, còn nguyên ở một phía.
2. **Độ dài ngừng sau khi xoá ≈ trung bình của hai khoảng ngừng tự nhiên.** Trung vị chỗ ngừng tại mối là 0,17 s, so với 0,13 s ở chỗ ngừng tự nhiên. Phân vị 90 / 99 % của ngừng tự nhiên là 0,44 / 0,90 s (vi) và 0,50 / 0,97 s (en). Một chỗ ngừng «hơi dài» là chuyện thường gặp.
3. **Phạt so sánh bội.** Mỗi tệp 3–20 s có khoảng 10 khoảng ngừng ≥ 80 ms. Muốn vu oan 0,5 % mỗi tệp thì vu oan mỗi khoảng ngừng phải ở cỡ 0,05 %. Với AUC 0,6 thì không thể.

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Kết quả chính | Liên quan P4 |
|---|---|---|---|
| Layton+ «Every Breath You Don't Take» [arXiv 2404.15143](https://arxiv.org/abs/2404.15143) | 2024 | Bộ phát hiện hơi thở CNN-BiLSTM học trên 5 h podcast. Dùng 3 đặc trưng cấp tệp (số hơi thở/phút, độ dài, khoảng cách): AUPRC 1,00, EER 0,00 trên 33,6 h tin tức (TTS so với người đọc); wav2vec2 chỉ đạt AUPRC 0,72. Mã «khi công bố». | **Chỉ TTS toàn tệp**; bài nói rõ không xét giả một phần; tệp dài hàng phút |
| Kulangareth+ JMIR Biomed Eng 9:e56245 ([PMC11041410](https://pmc.ncbi.nlm.nih.gov/articles/PMC11041410/)) | 2024 | 5 đặc trưng hồ sơ ngừng (Silero VAD, micro 0,1–0,5 s / macro ≥ 0,5 s), AdaBoost: bal-acc 0,81, AUC 0,88 với giọng nhân bản | Tác giả tự ghi «cần audio dài, không hợp với clip < 5 s»; không có cắt / xoá |
| Respiro-en, Yang+ Interspeech 2024 ([arXiv 2402.00288](https://arxiv.org/abs/2402.00288), [GitHub, MIT](https://github.com/ydqmkkx/Respiro-en)) | 2024 | Conformer + BiLSTM, khung 10 ms, 16 kHz, ~8,8 M tham số (35 MB). Trên LibriTTS-R test: IoU 0,836, P 0,924, R 0,897 (baseline Székely 2019: 0,710 / 0,836 / 0,824). Chỉ 480 hơi thở trong 2 051 khoảng ngừng (23 %) | **Bộ phát hiện hơi thở mở duy nhất có trọng số.** Chỉ học tiếng Anh đọc sách; chưa kiểm khác miền |
| BreathNet, Ye+ [arXiv 2602.13596](https://arxiv.org/abs/2602.13596) | 2026 | Mặt nạ hơi thở (bộ phát hiện kiểu Respiro) đưa vào XLS-R qua FiLM. EER ITW 4,70 % (bỏ mô-đun: 6,16 %) | Cấp câu, không định vị. Thử mặt nạ toàn 0 / toàn 1 cho EER gần như bằng nhau, nghĩa là lúc suy luận mô hình **không thực sự dùng** hơi thở |
| PodcastFillers, Zhu+ Interspeech 2022 ([arXiv 2203.15135](https://arxiv.org/abs/2203.15135), [Zenodo 7121457](https://zenodo.org/records/7121457)) | 2022 | 145 h, 85 803 sự kiện gán tay (≈ 35 k uh/um, ≈ 50 k thở / cười / nhạc / lặp từ) | Nguồn duy nhất để dựng bộ **chấm** «xoá từ đệm / xoá hơi thở» cho en; nhãn giấy phép NC (chỉ dùng nội bộ) |
| CrisperWhisper, Wagner+ Interspeech 2024 ([arXiv 2408.16589](https://arxiv.org/abs/2408.16589)) | 2024 | ASR nguyên văn có mốc thời gian cho từ đệm (SOTA phát hiện filler có mốc) | Sinh bộ xoá từ đệm cho en; vi không có công cụ tương đương |
| Lea+ ICASSP 2022 ([arXiv 2202.07750](https://arxiv.org/abs/2202.07750)) | 2022 | Phát hiện 15 loại tiếng miệng (click, pop…) cho người nói khó | Không có mô hình mở cho click / tiếng môi trong lời nói tự nhiên. Phần «tiếng môi» không có công cụ dùng được |
| Pháp y cổ điển (ví dụ [Forensic Mag](https://www.forensicmag.com/3425-Featured-Article-List/623734-When-Voices-Lie-Detecting-AI-Generated-Audio-in-a-Courtroom/)) | — | Chỉ có nhận xét định tính kiểu «không có dấu hít / thở quanh câu nói» | **Không tìm thấy bài nào có số đo** về dùng hơi thở / độ dài ngừng để phát hiện cắt-ghép |

Phân biệt rõ: các con số hơi thở / ngừng trong tài liệu đều là **phát hiện TTS toàn tệp trên audio dài**. Việc áp chúng cho định vị mối cắt trong clip 3–20 s là **suy đoán**, chưa có bài nào làm.

## 4. Thăm dò (CPU 2 luồng, ≈ 4 phút; số thăm dò, KHÔNG phải số chính thức)
Mã và kết quả nằm ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h04_hoi_tho/` (`src/probe.py`, `src/phan_tich.py`, `out/phan_tich.txt`, `out/cat_o_dau.txt`).

**Cách làm**
- *Khoảng ngừng*: VAD năng lượng thích nghi (100–7 000 Hz, khung 10 ms; ngưỡng = sàn + 0,4 × (p95 − sàn)), giữ các chuỗi ≥ 80 ms.
- *Đặc trưng mỗi khoảng ngừng*:
  - `ldur`: log độ dài.
  - `pct`, `zl`: phân vị và z-log **so với các khoảng ngừng khác của chính tệp**.
  - `exc`, `frac`: proxy hơi thở / tiếng miệng, tức phần nhô so với sàn nhiễu.
  - `stepE`, `stepH`: bước nhảy lớn nhất của đường bao 40 ms trong khoảng ngừng, băng rộng và 2–6 kHz.
- *Mẫu âm*: 12 439 khoảng ngừng của 1 200 tệp thật `nguyen_ban` natvi / naten (goc); khi so sánh chỉ dùng tệp không VSS.
- *Mẫu dương tự sinh từ tệp thật không VSS*:
  - `xoa_nguoi`: cắt từ điểm thấp nhất của khoảng ngừng i tới khoảng ngừng j (đúng quy tắc `bien()`), đoạn bị xoá 0,3–3 s. Ba kiểu nối: cắt cứng, fade 10 ms, và `noi_khop` (gọi lại `mo_phong_tay.noi_khop`).
  - `chen_nguoi`: dán một đoạn của chính tệp vào một điểm cắt.
- *Mẫu dương có sẵn*: `xoa_loi` / `xoa_loi_ky` natvi / naten và `p4_xoakhop_mophong`.
- *Không dùng* `p4_suatay_claude`.
- «Bắt @0,5 %»: ngưỡng = phân vị 99,5 % của **max qua mọi khoảng ngừng** trên mỗi tệp thật cùng ngôn ngữ (tức vu oan cấp tệp). Mối nằm ngoài khoảng ngừng tính là trượt.

**Kết quả** (vi / en)

| bộ | mối nằm trong khoảng ngừng | AUC `ldur` | AUC `pct` | AUC `stepE` | AUC kết hợp (logistic, CV 5 nhóm theo tệp) | bắt @0,5 % / @1 % / @5 % |
|---|---|---|---|---|---|---|
| xoá kiểu người (3 kiểu nối gộp) | 0,84–0,90 / 0,83–0,93 | 0,59 / 0,61 | 0,56 / 0,58 | 0,61–0,65 / 0,61–0,63 | 0,628 / 0,637 | vi 0 / 0 / 0,8 %, en 0,5 / 0,9 / 1,8 % |
| chèn kiểu người (cùng tệp) | 0,91 / 0,91 | 0,59 / 0,60 | 0,57 / 0,55 | 0,61 / 0,60 | 0,626 / 0,629 | vi 0,2 / 0,3 / 1,7 %, en 0,1 / 0,3 / 1,6 % |
| `p4_xoakhop` xoá (n 46 / 103) | 0,89 / 0,90 | 0,78 / 0,72 | 0,79 / 0,72 | 0,77 / 0,73 | 0,763 / 0,737 | vi 0 / 0 / 0 %, en 0 / 0 / 3,9 % |
| `p4_xoakhop` ghép (n 158 / 434) | 0,83–0,88 / 0,81–0,82 | 0,71–0,73 / 0,69–0,71 | | | 0,763 / 0,701 | vi 0 / 0,6 / 4,4 %, en 0 / 0,2 / 2,1 % |
| xoá của bộ sinh nhóm (`xoa_loi` + `_ky`) | **0,20 (+ky 0,55) / 0,32 (+ky 0,50)** | 0,51–0,62 / 0,59–0,71 | | | 0,579 / 0,599 | ≈ 0 / 0,2 % |

Proxy hơi thở `exc` / `frac` cho AUC 0,43–0,59 ở mọi bộ, tức **không có tín hiệu**. Lý do là proxy này không cô lập được hơi thở: 98–100 % khoảng ngừng có «bướu» ≥ 10 dB trên sàn, phần lớn là đuôi âm của từ trước (76–80 % bướu nằm trước điểm cắt). Proxy chưa được kiểm chứng như một bộ phát hiện hơi thở thật.

**Bổ sung cho verify_v1?** Lấy điểm verify_v1 / fcombo OOF max trong ±0,5 s quanh mốc. Ngưỡng xấp xỉ: phân vị 99,5 % của max tệp thật, gộp fold; với vi có cả VSS nên ngưỡng vi bị kéo lên cao.
- `xoakhop` xoá: vi 4,3 % → OR 4,3 %, en 4,9 % → 4,9 %.
- `xoakhop` ghép: vi 14,6 → 15,2 %, en 25,8 → 26,0 %.
- Xoá của bộ sinh nhóm: vi 1,7 → 1,8 %, en 25,6 → 25,8 %.
- Trong số mối verify_v1 bỏ sót, đặc trưng ngừng chỉ bắt 0–3 %, kể cả khi nới ngưỡng lên 5 %.

**Hai phát hiện phụ (có ích cho h01 / h16)**
1. **Bộ sinh xoá của nhóm đặt mối ở vị trí ngẫu nhiên so với khoảng ngừng.** Thời gian nằm trong khoảng ngừng (±30 ms) chiếm 27,8 % tệp. Mối `xoa_loi` rơi vào khoảng ngừng 20 % (vi) / 32 % (en), tức ngang mức ngẫu nhiên; `xoa_loi_ky` là 50–55 %. Trong khi đó cắt kiểu người rơi vào khoảng ngừng 83–93 %. Đây là một nguồn lệch phân bố giữa tập học và cách sửa thật (khớp với chênh lệch giữa natvi / naten và `p4_xoakhop` / `p4_suatay_*`).
2. **`p4_xoakhop_mophong` làm lộ độ dài ngừng.** Trung vị chỗ ngừng tại mối là 0,25–0,30 s, so với 0,13 s tự nhiên (AUC `ldur` 0,72–0,78). Nguyên nhân: bộ sinh chọn ngẫu nhiên hai biên VAD, nên khoảng ¼ số ca gộp hai khoảng ngừng thành một. Cắt kiểu `bien()` không lộ như vậy (0,59–0,61). Bộ học nào học trên `p4_hoc_xoakhop` có thể học «ngừng dài» như lối tắt.

## 5. Khớp lỗ nào của P4
Về lý thuyết hướng này nhắm vào: xoá kỹ, nối khớp, sửa tay kiểu người, và tệp dài (đếm nhịp thở cấp tệp). Đo trên dữ liệu thì **không lấp được lỗ nào ở ngân sách 0,5 %**.

Với kênh ứng dụng hướng này còn bất lợi hơn: VAD / DTX của AMR / Opus coi tiếng thở là lặng và thay bằng nhiễu tiện nghi (CNG). Đây là suy đoán theo chuẩn codec, chưa đo.

## 6. Khác gì các hướng đã đóng
- §19.E (ngôn điệu / nhịp nói) và `dac_trung_them` [27:32] đã thử **độ dài lặng tuyệt đối hai bên mối** và chuỗi nói liên tục, và đều thất bại.
- Phần mới ở đây: (i) chuẩn hoá theo **phân bố ngừng của chính tệp** (`pct`, `zl`); (ii) đối tượng **hơi thở** (proxy; bộ phát hiện thật chưa chạy); (iii) đo trên **cắt kiểu người** thay vì bộ sinh nhóm.
- Kết quả (i) và (iii) cùng kết cục với §19.E: chuẩn hoá theo tệp không cứu được (`pct` 0,56–0,58 ≤ `ldur` 0,59–0,61).

## 7. Cách thử trong khung P4 (nếu vẫn muốn đóng hẳn phần hơi thở)
1. **Cần Long cho phép chạy mã ngoài**: Respiro-en (MIT, trọng số trong repo, đã đọc `modules.py`, không có gì lạ; nạp với `weights_only=True`). Chạy trên 300 tệp thật + bộ `xoa_nguoi` tự sinh ở trên (scratchpad), CPU khoảng 15 phút.
   - Đo: tỷ lệ mối có hơi thở bị cắt cụt (xác suất thở > 0,5 sát mối ở một phía, bằng 0 ở phía kia), số khoảng ngừng có thở nhưng không có tiếng nói theo sau trong 400 ms, và AUC so với khoảng ngừng tự nhiên.
   - **Dừng nếu** AUC < 0,8 hoặc bắt @0,5 %/tệp < 5 %. Trần dự kiến ≤ 11–20 % (chỉ những ca cắt rơi vào chỗ ngừng có thở), sau đó còn bị phạt so sánh bội.
2. **Bộ chấm xoá từ đệm** (en): lấy PodcastFillers, xoá uh/um theo mốc tay rồi nối ở điểm năng lượng thấp nhất. Chỉ dùng để chấm verify_v1 (bậc khó mới cho T4.5 / T4.7), không học. Việc này thuộc h16 / h17 nhiều hơn h04.
3. **Thống kê nhịp thở cấp tệp chỉ dành cho tệp ≥ 60 s**, đưa vào hồ sơ `signs.py` như một dấu hiệu tham khảo, không vào điểm 20 ms. Kiểm trên `p4_tepdai_dev_vi` / `_en`: AUC cấp tệp và vu oan trên tệp dài thật.

Mọi bước: OOF 5 fold theo người (natvi / naten); ngưỡng là max-qua-tệp ở 99,5 % trên tệp thật fold khác; báo 3 dòng (có / không VSS).

RTF: proxy năng lượng ≈ 0,001–0,002 (khoảng 5 000 lượt tệp × ~10 s trong 64 s CPU). Respiro-en trên CPU chưa đo; ước 0,01–0,03 (suy đoán), vẫn trong ngân sách 0,06.

## 8. Chi phí
- Thăm dò đã làm: khoảng 4 phút CPU.
- Bước 1: nửa ngày, 0 GPU, cần duyệt quyền chạy mã ngoài.
- Bước 2: khoảng 1 ngày (tải PodcastFillers 145 h, CPU).
- Bước 3: nửa ngày.

## 9. Rủi ro
- **Vu oan**: lời nói tự nhiên (talk show VSS, hội thoại AMI / EDACC) có độ dài ngừng phân tán rất rộng (p99 0,9–1,0 s); có tới ~10 khoảng ngừng mỗi tệp nên phạt so sánh bội.
- Kênh ứng dụng (DTX / CNG) và vang (đuôi vang lấp ngừng ngắn) làm méo đúng tín hiệu này.
- Clip 3–20 s có quá ít nhịp thở để làm thống kê; tài liệu cũng ghi «không hợp với < 5 s».
- Respiro-en chỉ học tiếng Anh đọc sách, chưa kiểm cho vi và lời tự phát.
- Học trên `p4_hoc_xoakhop` có thể học lối tắt «ngừng dài» (mục 4, phát hiện phụ 2).

## 10. Kết luận: **thấp**
Tín hiệu có tồn tại nhưng quá yếu:
- Cắt kiểu người: AUC khoảng ngừng 0,63; bắt ở vu oan 0,5 %/tệp ≈ 0–0,5 %.
- OR với verify_v1: +0–0,6 điểm.
- Chuẩn hoá theo phân bố ngừng của chính tệp không hơn độ dài tuyệt đối, nên cùng kết cục với §19.E.

Phần duy nhất chưa đóng là **hơi thở bị cắt cụt hoặc bị xoá**, đo bằng bộ phát hiện thật (Respiro-en). Nhưng ở 80–89 % khoảng ngừng, điểm cắt kiểu người nằm sát sàn nhiễu, nên trần của phần này nhỏ. Chỉ đáng làm bước 1 (nửa ngày) nếu Long cho chạy mã ngoài. Cái nên giữ lại từ hướng này là **hai phát hiện phụ về bộ sinh**: mối xoá của nhóm đặt ngẫu nhiên so với khoảng ngừng, và `xoakhop` làm lộ ngừng dài. Hai điều này chuyển cho h01 / h16.
