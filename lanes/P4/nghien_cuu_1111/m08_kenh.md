# m08_kenh — kênh ứng dụng + ồn 10 dB: kiểm bitrate, chẩn đoán, hướng mới

11/11/2026 · lane P4 · khoá `m08_kenh`. Chỉ CPU, không học mạng, không GPU. Mã thăm dò: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/m08_kenh/p1…p14b*.py`. Mọi số đều là OOF có sẵn: `experts/P4/oof/vft4v{,s1,s2}{,_p4_dieukien,_p4_dieukien_kenh}.pkl`, cache whisper k01.

Cách chấm dùng lại `do_dieu_kien.nguong` / `cham_tep`: ngưỡng q = 0,5 % trên tệp thật natvi / naten gốc ở fold khác, n = 120 nguồn mỗi ô. «Gộp 3 seed» nghĩa là tổng số bắt được của vft4v + s1 + s2 chia cho tổng ở mức gốc. KTC 95 % lấy bằng bootstrap ghép đôi theo nguồn, 2000 lần (p10).

**Kết luận một dòng:**
- **Ô thực sự bị tính** theo luật ≥ 24 kbps là **Zalo + gọi ghi lại** (cùng opus24 / mp3_32, hai ô này đạt). **VoLTE phải chờ P0 phán**. WhatsApp và AMR-WB chỉ báo riêng.
- Lỗ còn tính **không do bitrate** mà do **WebRTC NS (+AGC) xoá sàn nền**. Thông tin bị xoá về mặt vật lý. Mọi đòn bẩy rẻ đo được đều thua: hiệu chuẩn theo điều kiện, whisper, trung bình seed.
- **Ồn 10 dB đang lạc quan giả**: 60 tệp MUSAN của on10 **chính là** ngân hàng ồn FT-4v đã học.

## 1. Kiểm bitrate (đề bài 1)

**Nguồn:**
- `v6/phone/channels.py`: bản chép trong kho P4, là mã P0 gửi 24/10. `he_thong_p1` của P0 **không có** `v6/phone`, chỉ gọi tới nó.
- `experts/P4/sinh_dieu_kien{,_kenh}.py`.
- `he_thong_p1/v6/natural/req_check.py` dòng 7: «bảng chính = tệp gốc + cấu hình kênh ≥ 24 kbps (kbps từ channels.py)». Mã `req_report` của P0 **không có trong kho**, nên chưa biết P0 tính kbps của chuỗi thế nào.
- 6Muc «Điều kiện chấm»: «8 cấu hình (MP3, AAC, Opus, AMR-WB, chuyển tiếp nhiều lần) — chỉ tiêu tính trên cấu hình ≥ 24 kbps». Constraint K1 đọc «tốc độ bit khai trong tệp».

**Đo thật (p1):**
- ffmpeg 7.0.2 static dùng đúng tham số `_ENC`; riêng opus24 / mp3_32 dùng ffmpeg 4.2.7 hệ thống như lúc sinh.
- 6 tệp gốc (3 vi + 3 en, 4–17 s). «Đo» = kích thước gói nhân 8 chia độ dài, tính cả container.

| cấu hình | chuỗi | nút cổ chai danh nghĩa | đo thật kbps (TB · min) | khai ở tệp cuối | **theo nút cổ chai** | theo «khai trong tệp cuối» | × gộp 3 seed: vi thay / chèn / xoá · en thay / chèn / xoá |
|---|---|---|---|---|---|---|---|
| app_zalo_tin_nhan | NS 2 + AGC → AAC-LC 32 @ 16 k | 32 | 34,1 · 33,1 | AAC 32 | **TÍNH** | tính | **0,40 / 0,42 / 0,30** · **0,59** / 0,63 / **0,31** |
| app_goi_ghi_lai | NS 2 + AGC → Opus voip 24 → mất gói 2 % → AAC 64 @ 44,1 k | 24 (Opus VBR) | Opus 23,0 · **20,8**; AAC 68 | AAC 64 | **TÍNH** (sát biên) | tính | **0,45 / 0,48 / 0,49** · 0,66 / 0,72 / **0,39** |
| app_volte_ghi_cuoc_goi | NS 1 → AMR-WB 12,65 → AAC «128» @ 16 k | 12,65 | AMR 13,2; AAC thật chỉ ≈ 64–69 (ffmpeg aac ở 16 kHz trần ~64) | AAC 64 | **báo riêng** | **tính** | 0,49 / 0,56 / 0,47 · 0,66 / 0,70 / 0,55 |
| app_whatsapp_telegram | HPF 80 → Opus voip 16 | 16 | 15,9 · 14,8 | Opus 16 | báo riêng | báo riêng | 0,72 / 0,71 / 0,64 · 0,82 / 0,83 / 0,89 |
| amrwb_12 | AMR-WB 12,65 | 12,65 | 13,2 | 12,8 | báo riêng | báo riêng | 0,62 / 0,66 / 0,53 · 0,80 / 0,79 / 0,66 |
| opus24 (p4_dieukien) | Opus voip 24 | 24 | 23,0 · 20,8 (khai container 23,9) | 23,9 | TÍNH | rơi vào vùng `KBPS_GUARD` 23–25 của K1 | 0,96 / 0,95 / 0,83 · 0,97 / 0,96 / 0,97 |
| mp3_32 (p4_dieukien) | MP3 32 | 32 | 32,7 · 32,3 | 32 | TÍNH | tính | 0,92 / 0,83 / **0,57** · 0,93 / 0,99 / 0,86 |

Ô in đậm là < 0,6. KTC 95 % và P(× ≥ 0,6):
- zalo vi ghép 0,28–0,53 (P = 0,00); zalo en xoá 0,19–0,47 (P = 0,00); zalo en thay 0,50–0,67 (P = 0,38);
- gọi vi 0,33–0,60 (P ≤ 0,02); gọi en xoá 0,24–0,55 (P = 0,01);
- mp3_32 vi xoá 0,35–0,77 (P = 0,40; mức gốc chỉ 47 lượt bắt / 3 seed);
- VoLTE vi thay 0,37–0,63 (P = 0,05).

**Kết quả kiểm:**
1. **Ô tính chắc chắn:** zalo, gọi ghi lại, opus24, mp3_32. Lỗ còn tính gồm **9 ô zalo + gọi** (vi × 3 thao tác × 2 cấu hình, en xoá × 2, zalo en thay biên) cộng **mp3_32 vi xoá**.
2. **Báo riêng chắc chắn:** WhatsApp (Opus 16) và amrwb_12. Hai ô này gỡ khỏi chỉ tiêu được 1 ô hụt (amrwb vi xoá 0,53).
3. **VoLTE mơ hồ, cần P0 phán:**
   - Theo nút cổ chai thì 12,65 kbps ⇒ báo riêng. Cách đọc này hợp với việc P0 tự xếp `amrwb_12k65` và `tandem_aac32_opus16` vào nhóm < 24.
   - Theo «khai trong tệp cuối» thì 64 kbps ⇒ tính, và thêm 4 ô hụt.
   - Đề xuất hỏi P0 bằng một câu: «chuỗi chuyển tiếp lấy kbps của chặng **thấp nhất**?»
4. **Opus là VBR.** «24 kbps» thật ra 20,8–23,9, container khai 23,9. Nếu P0 đọc theo bitrate khai thì opus24 / gọi rơi vào vùng cảnh báo «nén mạnh» (23–25). Hiện không đổi kết luận vì opus24 đạt, còn gọi có AAC 64 ở cuối chuỗi.
5. **Tệp T4.5 lưu dạng WAV PCM 16 bit (256 kbps).** Constraint K1 đọc tệp nộp nên sẽ không bao giờ thấy < 24. Vì vậy luật ≥ 24 phải áp theo **cấu hình** (thiết kế bộ chấm), không theo tệp.
6. **Thiếu so với 6Muc:**
   - 8 cấu hình của P0 (`v6/common.py CODEC_CONFIGS`) có aac_24k, aac_32k, opus_32k_48k, mp3_128k. T4.5 của P4 không có ô codec thuần nào cho 4 cấu hình này.
   - aac32 chỉ xuất hiện trong zalo (đã kèm NS) và trong `p4_tachkenh` (chỉ có xoá: ×0,72–0,86).
   - Nhóm «nén ≥ 24» của P4 vì thế chưa khớp bộ chấm P0.

**Đọc theo «nhóm» (CAY_PHAN_RA §4B T4.5: «không nhóm nào < 60 %»; các nhóm là vang · TV · SNR 10–25 · nén · kênh ứng dụng · chồng).** Bảng này chỉ để báo, không đề xuất đổi thước. Số theo p6, 3 seed:

| nhóm (chỉ phần ≥ 24 kbps) | vi gộp 3 thao tác | en gộp 3 thao tác |
|---|---|---|
| kênh ứng dụng (zalo + gọi) | 0,45 / 0,46 / 0,39 | 0,64 / 0,61 / 0,58 |
| nén (opus24 + mp3_32) | 0,90 / 0,95 / 0,82 | 0,96 / 0,97 / 0,94 |
| SNR 10–25 (on10 + on25) | 0,79 / 0,84 / 0,79 | 0,85 / 0,87 / 0,81 |

⇒ Dù gộp ở mức nào, **kênh ứng dụng vi vẫn hụt**. Đây là lỗ thật.

## 2. Chẩn đoán từ số có sẵn: lỗ ở đâu

**D1. Hỏng tỉ lệ thuận với độ NS khoét sàn nền, không theo bitrate hay băng thông** (p11: 24 nguồn, đổi năng lượng theo dải và đổi D = p10 − p90 năng lượng khung, so với gốc):

| điều kiện | 5–6 k / 6–7 k / 7–8 kHz (dB) | Δ sàn D (dB) | × gộp vi ghép · en xoá |
|---|---|---|---|
| zalo (NS 2 + AGC + AAC 32) | +0,5 / +0,3 / +0,2 (**AAC 32 @ 16 k không cắt băng**) | **−11,7** | 0,41 · 0,31 |
| gọi (NS 2 + AGC + Opus + AAC) | −1,8 / −2,7 / −8,2 | **−12,6** | 0,47 · 0,39 |
| ns2_agc_only | +0,7 / +0,7 / +0,3 | **−13,4** | — · (tachkenh xoá ×0,64–0,72) |
| VoLTE (NS 1 + AMR-WB) | −2,1 / −6,3 / −13,4 | −8,8 | 0,52 · 0,55 |
| WhatsApp (không NS) | −2,0 / −2,8 / −6,0 | −1,4 | 0,72 · 0,89 |
| amrwb_12 (không NS) | −1,9 / −5,1 / **−12,1** | −0,7 | 0,64 · 0,66 |
| opus24 | −2,7 / −3,5 / −6,9 | −1,6 | 0,95 · 0,97 |
| on10 | +0,5 / +2,4 / +0,7 | **+7,3** | 0,65 · 0,54 |
| vang 03 / 06 / 10 | ≈ +1 | +2,5 / +9,7 / +13,1 | 0,0–0,2 |

Đọc bảng:
- AMR-WB mất 12 dB ở dải 7–8 kHz mà vẫn đạt; zalo không mất băng nào mà hỏng nặng nhất.
- Thước đo hỏng thật là **|Δ sàn|**. NS kéo sàn xuống 12–13 dB; ồn và vang đẩy sàn lên. Cả hai chiều đều làm hỏng.
- ⇒ Detector dựa nhiều vào **nền / sàn quanh mối** (gồm cả nền giữa các hoạ âm ở trong lời).
- 646 / 714 tệp có mối nằm **trong lời** (p12, ngưỡng −30 dB so với p90). zalo vi ghép trong lời vẫn ×0,42. Vậy đây không phải chuyện «cắt trong lặng».
- Mức sửa thường / kỹ / vụng giảm đều nhau: zalo vi 0,43 / 0,32 / 0,43.

**D2. Không phải chuyện ngưỡng đuôi** (p8, nới điểm vận hành, ngưỡng chung cho gốc và kênh):
- zalo vi thay: 0,42 (0,5 %) → 0,47 (2 %) → 0,60 (**5 %**);
- gọi vi thay: 0,44 → 0,64 (2 %);
- zalo en xoá: 0,21 → 0,49 (2 %) → 0,57 (5 %).

⇒ Kể cả khi các hướng m02 / m06 gỡ được đuôi ~15 tệp YouTube vi, ô zalo vẫn hụt.

**D3. Kênh làm hỏng thứ hạng, không chỉ dịch điểm:**
- Spearman giữa max-tệp gốc và bản kênh chỉ 0,27–0,67 (p4).
- AUC của FT ở mức ứng viên vi ghép giảm 0,815 → 0,743 (zalo).
- Số ứng viên trúng mối giảm 591 → 440 (−26 %) (p7).

**D4. Học CE trên đúng toán tử kênh không cứu được:** 46 % tập học FT đã qua 4 cấu hình app (k04 §1). Trên cặp app_* ở dev k04 (cùng phân bố toán tử, người nói mới), ft4v ở FPR 2 % vẫn chỉ ×0,67 vi ghép và ×0,58 en xoá. ⇒ Đây là **mất tin**, không phải lệch miền.

**D5. Phương sai lớn:** n = 120; vi xoá gốc chỉ 10–21 lượt bắt mỗi seed. KTC của từng ô rộng ±0,1 (ghép) đến ±0,25 (xoá). Một seed không phân giải được bước < 0,2.

**D6. Ồn 10 dB: đang đo trên ồn mô hình ĐÃ HỌC.**
- `sinh_dieu_kien.MUSAN` = `data/musan_noise/noise` (60 tệp free-sound) là nguồn ồn của on10 / on25 / chong.
- `ft4.py NZ` cũng là cùng thư mục đó. FT-4v học `FT4_KIEU=vang:0.7,vang_on:0.3`, nên 30 % mẫu là vang cộng **chính 60 tệp ồn này** ở 10–25 dB (`run_ft4v*_fold.sh`).
- Docstring ft4 ghi «ngân hàng KHÁC tham số bộ chấm», đúng với RIR nhưng **sai với tệp ồn**.
- Hệ quả: tập khoá (ồn khác) có khả năng cho on10 thấp hơn số dev.
- Số gộp 3 seed hiện tại: vi thay 0,63 (KTC 0,52–0,74, P = 0,71), chèn 0,67 (P = 0,89), xoá 0,68 (P = 0,71); **en xoá 0,54 (0,36–0,74, P = 0,26)**.

## 3. Thăm dò các hướng rẻ: đều thua (đóng bằng số)

| thăm dò | cách | kết quả | kết luận |
|---|---|---|---|
| p2 · ngưỡng riêng theo điều kiện, chọn δ trên nhãn | hạ ngưỡng tệp kênh thêm δ logit sao cho vu oan ≤ gốc | zalo vi 0,42 → 0,74 tại δ = 2, nhưng δ chọn trong mẫu theo nhãn vu oan; en không có chỗ (vu oan 2 → 4 ngay ở δ = 0) | lạc quan, không dùng |
| p5 · router hoàn hảo + khớp đuôi tệp thật, không nhãn, leave-fold-out | dịch = logit Q90 / Q95 (thật · kênh) − (thật · gốc) | vi zalo +0,0…+0,10; gọi +0,0…+0,11; **en −0,1…−0,18** (đuôi tệp thật en **tăng** dưới NS: q95 0,066 → 0,20); on10 vi → 0,79–0,84 nhưng en → 0,60 | trần của họ hiệu chuẩn, chỉ có ích cho on10 vi |
| p14b · ngưỡng theo hiệp biến sàn D (thực tế, không router), một phía | 5 bin D, hiệu chuẩn trên tệp thật tự nhiên (A) hoặc thêm tệp thật đã qua điều kiện (B) | on10 vi 0,66 → 0,67–0,70, en xoá 0,34 → 0,44; zalo / gọi / VoLTE **giảm** 0,0–0,1; tệp thật tự nhiên vượt ngưỡng 41 → 47–50 / 939 (vi) | **đóng.** D không tách được on10 khỏi tệp thật tự nhiên (AUC 0,75 vi / 0,86 en, p13); NS lại làm D *sạch hơn* |
| p7 · whisper-small L4 (cache k01, chưa từng chấm T4.5) | probe PCA 64 + LogReg học trên natvi gốc, AUC ứng viên vi | bất biến (0,644 → 0,61–0,67) nhưng yếu; trung bình hạng với FT làm *giảm* AUC (zalo ghép 0,743 → 0,727) | **đóng** cho kênh |
| p2 · on10 en xoá: hạ ngưỡng δ = 0,5 logit (router hoàn hảo, 3 seed) | như dòng p2 ở trên | en xoá 0,34 / 0,67 / 0,57 → 0,52 / 0,78 / 0,65, nhưng vu oan en bộ on10 tăng 3 / 3 / 2 → 5 / 3 / 2 (gốc 2 / 1 / 2) | lãi chỉ có khi biết điều kiện; router thực tế (p14b) không đạt |
| p9 · trung bình điểm 3 seed FT-4v | không phải bản nộp được (RTF × 3) | zalo vi chèn 0,43 → 0,58, gọi vi chèn → 0,72, en xoá → 0,54; **nhưng on10 vi thay 0,66 → 0,51** | không phải đòn bẩy; nhắc rằng on10 vi rất mong manh |

Tài liệu cho họ hiệu chuẩn theo chất lượng: [Nautsch+ Odyssey 2016](https://www.superlectures.com/odyssey2016/robustness-of-quality-based-score-calibration-of-speaker-recognition-systems-with-respect-to-low-snr-and-short-duration-conditions) (QMF theo SNR / độ dài) và [IDLAB VoxSRC-20, arXiv 2010.11255](https://arxiv.org/pdf/2010.11255) (quality-aware calibration). Cả hai giúp ở ASV vì ở đó điều kiện chủ yếu *dịch* điểm. Ở đây kênh *phá thứ hạng* (D3), nên kỹ thuật này không chuyển sang được (p5, p14b).

Về tài liệu riêng cho phát hiện splice dưới WebRTC NS / AGC: tìm lại 11/11 vẫn **không có bài nào**, giống kết luận của h06 / h07. Các bài có tên gần nhất chỉ đo MP3 / AMR-NB / ồn: [arXiv 2207.14682](https://arxiv.org/abs/2207.14682).

## 4. Ý tưởng (xếp hạng)

### Ý 1 — Sửa phép đo trước khi tốn GPU: ồn ngoài tập học + đủ cấu hình P0 + tăng n + phán VoLTE (đáng thử, rẻ, làm trước)
- **Cơ chế:** chưa nâng điểm, nhưng quyết định ô nào thật sự hụt và hụt bao nhiêu trên tập khoá. Đó là điều kiện để mọi hướng sau đo đúng.
- **Việc cụ thể:**
  - (a) Sinh `on10b` / `on25b` bằng ồn **không giao** với 60 tệp đã học. Nguồn: phần còn lại của MUSAN noise (CC BY 4.0) hoặc DEMAND (CC BY-SA 3.0). Giữ nguyên nguồn tiếng, nguyên SNR.
  - (b) Thêm 4 ô codec thuần mà P0 có còn T4.5 thiếu: aac_24, aac_32, opus_32_48k, mp3_128. Sinh bằng `channels.CONFIGS`.
  - (c) Rút ồn / mất gói 3 lần cho on10, zalo, gọi (seed khác) ⇒ phần phương sai do điều kiện giảm √3.
  - (d) Gửi P0 câu hỏi về VoLTE (§1.3) và hỏi kiểm giả định Zalo. Kênh Zalo trong `channels.py` ghi «GIẢ ĐỊNH: không có tài liệu công khai» (NS 2 + AGC). Có thể đo D / dấu NS trên 10–20 tin nhắn thoại Zalo thật ghi bằng điện thoại, không cần nhãn.
- **Chi phí:**
  - Sinh: CPU ≈ 1 h.
  - Chấm 3 thành viên FT-4v trên bộ mới: suy luận ≈ 1–1,5 GPU-giờ, rồi `do_dieu_kien`.
  - Không học.
- **Ước lượng:** không lãi điểm.
  - Dự đoán on10 trên ồn mới thấp hơn 0,03–0,10. Căn cứ: on10 vi đã dao động 0,51–0,66 giữa các biến thể ở p9; FT-4v học đúng 60 tệp ồn đó.
  - Nếu VoLTE được báo riêng: −4 ô hụt khỏi chỉ tiêu.

### Ý 2 — FT-4v học trên ngân hàng ồn rộng, tách khỏi bộ chấm, ở chặng vang_on + on (đáng thử nếu Ý 1a cho on10 < 0,6)
- **Cơ chế:** on10 hụt ở en xoá, còn vi ghép ở biên. FT-4v chỉ thấy 60 tệp ồn, lại luôn đi kèm vang. Ồn không vang (5–15 dB) với ≥ 500 tệp khác loại (máy móc, đám đông, giao thông) dạy bất biến ồn tổng quát, không học thuộc tệp.
- **Khác các hướng đã đóng:**
  - FT-4 có «on 5–20 dB» nhưng dùng **cùng 60 tệp** và đi kèm ns2agc / hẹp, nên không tách được tác dụng. Đứng riêng thì on10 vi ×0,62, en ×0,80, không hơn FT-4v.
  - «tăng cường ồn trong tập học verify» (đóng) là ở tầng HGB; ở đây là ở thành viên FT.
- **Cách làm:**
  - Bản chép `ft4.py` (không sửa tệp cũ); `NZ` trỏ ngân hàng mới đã loại mọi tệp của `data/musan_noise/noise`.
  - `FT4_KIEU=vang:0.55,vang_on:0.25,on:0.20`, cùng thầy ft3d, 12 tầng r16 như FT-4v. RTF +0 vì thay FT-4v.
  - Fold 0 trước, rồi 5 fold × 2 seed.
- **GPU:** ≈ 7 GPU-giờ / seed (như k04).
- **Ước lượng:**
  - Căn cứ: on25 (ồn nhẹ) đạt 0,85–0,98; tất cả ô ồn đều nằm trong tập học nên con số hiện tại là trần lạc quan.
  - P(giữ on10 ≥ 0,6 mọi ô trên ồn mới, 2 seed) ≈ 30 %, so với ≈ 15–20 % nếu không làm (ước P hiện tại 0,26 × 0,7, rồi trừ phần lạc quan).
  - Rủi ro chính: lấy mất phần học vang (vang03 là chỉ tiêu khác).

### Ý 3 — Nền tiện nghi cố định ở đầu vào FT (CNG / dither, cả học lẫn suy luận) (thấp, pilot rẻ)
- **Cơ chế (D1):** NS khoét sàn 12–13 dB; ồn / vang đẩy sàn lên. Cộng một sàn hồng cố định khoảng −40…−45 dB so với p90 vào **mọi** đầu vào:
  - sàn của bản gốc và bản NS giống nhau hơn;
  - giảm vu oan en dưới NS (đuôi tệp thật en tăng 3× ở q95, p4);
  - gần như không đổi tệp có ồn (on25 ≈ sàn này, ×0,85–0,98).
- **Không hồi phục được tín hiệu đã bị xoá.** Chỉ bỏ được một trục lệch miền.
- **Khác các hướng đã đóng:**
  - NS-chuẩn hoá (đóng) áp NS cho cả hai phía ⇒ *xoá thêm* dấu vết;
  - tăng cường ồn chỉ dùng khi học, còn suy luận vẫn thấy sàn thay đổi;
  - k04 / FT-4 / FT-4v là loss nhất quán.
- **Pilot không học:**
  - chấm lại FT-4v (seed 0) với CNG lúc suy luận trên `p4_dieukien_kenh` (zalo, gọi) + gốc + tệp thật + on10, rồi `do_dieu_kien`. ≈ 0,3–0,5 GPU-giờ suy luận.
  - Có tín hiệu thì mới học lại FT-4v có CNG (≈ 7 GPU-giờ / seed).
- **Ước lượng:** P(pilot ≥ +0,08 trung bình các ô zalo / gọi × vi ghép, en xoá) ≈ 10–15 %. P(đưa mọi ô zalo / gọi lên ≥ 0,6) < 3 %.

### Ý 4 — Mô hình nền / đặc trưng bất biến cho phần lời (thấp)
- whisper bất biến nhưng AUC 0,61–0,67 (p7). Ngôn điệu đã đóng 2 lần.
- Theo D4, phần tin bị NS xoá không lấy lại được từ lời. Chỉ có ý nghĩa nếu m01 tìm được nền mới mạnh hơn hẳn ở tiếng Việt.

## 5. Khác gì các hướng đã đóng

| đã đóng | m08 |
|---|---|
| k04 chưng cất kênh, FT-4 / FT-4v nhất quán, h07 FT-3c | không đề xuất loss nhất quán. D1 / D4 cho thấy phần mất là **tin bị xoá** (sàn −12 dB) ⇒ chưng cất không có gì để chưng (r 0,05–0,12 ở k04) |
| S1 hiệu chuẩn theo tầng meta K1, h07 Ý 3 trọng số theo kênh | đo lại bằng số và đóng **cả bản trần** (router hoàn hảo, p5) lẫn bản thực tế (hiệp biến D, p14b) |
| k01 / k05 whisper ở verify (sạch) | lần đầu đo whisper trên T4.5 kênh: bất biến nhưng yếu (p7) ⇒ đóng cho kênh |
| FT-4 «on 5–20 dB» | Ý 2 dùng ngân hàng ồn **khác tệp với bộ chấm** (FT-4 / FT-4v dùng chính 60 tệp của on10) |
| NS-chuẩn hoá ở verify | Ý 3 thêm sàn cố định ở đầu vào FT, không áp NS |

## 6. Cổng đo đặt trước

- **Ý 1:** không cổng (đo). Báo theo bảng §1 cho on10b / on25b, 4 ô codec mới, KTC bootstrap nguồn, 3 seed gộp.
- **Ý 2:**
  - *Cổng fold 0:* trên dev tự sinh từ natvi / naten fold 0 với ngân hàng ồn thứ ba (không trùng học, không trùng bộ chấm), 5–15 dB:
    - TPR ghép vi / xoá en ở FPR 2 % ≥ ft4v + 1 SE;
    - TPR gốc ≥ ft4v − 1 SE;
    - TPR vang (rir_bank) ≥ ft4v − 1 SE.
  - *Cổng B (5 fold × 2 seed):*
    - on10b mọi ô ≥ 0,60 ở cả 2 seed, **hoặc** × gộp 2 seed + 0,05 so với vft4v trên on10b;
    - 7a / 7b (b)(b1) @ dải 0,2 / 0,4 / 1 % không tụt quá ±0,015;
    - vu oan (b) ≤ +1 tệp;
    - vang03 không dưới vft4v.
- **Ý 3:**
  - *Pilot:* zalo + gọi × (vi thay, vi chèn, en xoá) trung bình × tăng ≥ +0,08; ô gốc 7a / 7b dòng (b) không tụt > 0,01; vu oan tệp thật bộ kênh không tăng.
  - *Bản học lại:* như cổng B của Ý 2, thêm điều kiện zalo / gọi.

## 7. Rủi ro

- **Ý 1:**
  - Bộ ồn mới có thể cho on10 tụt dưới 0,6 ngay. Đây là thông tin đúng, không phải rủi ro của hướng.
  - Tải MUSAN đầy đủ (~11 GB) cần chỗ: lưu ý quota store ~42 GiB.
- **Ý 2:** quên vang (72 % mẫu vẫn là vang cũng không cứu được k04 ở vi xoá).
- **Ý 3:** CNG làm mờ dấu vết sàn trên tệp gốc sạch ⇒ 7a gốc giảm. Pilot đo đúng điều này.
- **Chung:**
  - n = 120 / ô ⇒ một seed chỉ phân giải bước ≥ 0,2;
  - mọi T4.5 dùng đúng thư viện WebRTC / ffmpeg của bộ chấm ⇒ lãi dev có thể lớn hơn lãi trên tập khoá.

## 8. Kết luận

| hướng | đánh giá | chi phí |
|---|---|---|
| Ý 1 sửa phép đo (ồn ngoài tập học, 4 ô codec P0, n × 3, phán VoLTE, kiểm Zalo) | **làm trước** (không lãi điểm, đổi danh sách ô hụt) | CPU 1 h + 1–1,5 GPU-giờ suy luận |
| Ý 2 FT-4v với ngân hàng ồn rộng, tách bộ chấm | **đáng thử** nếu on10b < 0,6 | ≈ 7 GPU-giờ / seed |
| Ý 3 CNG ở đầu vào FT | **thấp**; pilot suy luận rẻ | 0,3–0,5 GPU-giờ pilot |
| Ý 4 đặc trưng lời bất biến | **thấp** | — |
| hiệu chuẩn theo điều kiện / theo D, whisper cho kênh, TB seed | **đóng** (p5, p14b, p7, p9) | — |

Với zalo / gọi (NS 2 + AGC), các bằng chứng D1 + D4 + k04 cho thấy chỉ tiêu ×0,6 ở vi gần như ngoài tầm của họ mô hình hiện tại (P < 5 %). Long nên đưa ô này cho m10 ước trần, và đưa câu hỏi giả định Zalo / VoLTE cho P0.

## 9. Pha chạy (11/11 12:00, BRIEF §7)

**Mã:** `experts/P4/n1111/m08_kenh/`. Tệp có sẵn không sửa; chỉ import hàm thuần của `sinh_dieu_kien`, `ft3_ghep`, `cong_k04`, `ft4`.
- `tai_on.sh`: tải MS-SNSD (mã MIT; ồn Freesound CC0 + DEMAND CC BY-SA 3.0), bỏ các loại có tiếng nói. Chia thành ba ngân hàng:
  - `on/test`: noise_test + 8 tệp môi trường, dùng để chấm;
  - `on/train`: phần còn lại, dùng cho học ý 2;
  - `on/dev`: DEMAND NRIVER + OMEETING, dùng cho cổng fold 0 ý 2.
- `sinh_dk2.py` sinh bộ `data_labels/v6/m08_dieukien2`:
  - 960 nguồn cũ của p4_dieukien × {on10b, on10c, on25b, aac_24, aac_32, opus_32, mp3_128};
  - cộng 960 nguồn **mới** (seed 1, ngoài p4_dieukien / kenh) × {7 điều kiện trên, on10 MUSAN-60, zalo, gọi, VoLTE}.
- `tong.py`: gộp 3 seed, KTC bootstrap theo nguồn, so ghép đôi giữa on10 đã học và ồn mới.
  - **Luật kích ý 2 (đặt trước):** ô gộp on10b + c có bất kỳ ô nào < 0,60.

**Job:**

| job | việc |
|---|---|
| `00_m08_kenh_smoke` | |
| `10_m08_kenh_a_sinh` | CPU ~2 h |
| `30_m08_kenh_b_trich` | GPU |
| `30_m08_kenh_c_{ft2,ft4v,ft4vs1,ft4vs2}` | GPU, chambo 5 fold |
| `30_m08_kenh_d_tong` | CPU: cham_bo_moi + do_dieu_kien @ 0,5 % → `experts/P4/dem/N1111_M08_KENH.md` + CONTEXT |

**Khi bị kích**, job d tự xếp `10_m08_kenh_e_y2_cong`:
- học `m08on` fold 0 với `FT4_KIEU=vang:0.55,vang_on:0.25,on:0.20` và ngân hàng MUSAN-60 + on/train, rồi chạy `cong_on.py` (luật §6).
- **ĐẠT:** tự xếp 9 job `50_m08_kenh_y2_s{0,1}_f*` và `30_m08_kenh_g_y2_cham`. Job cham chạy ghep_thu ở 0,2 / 0,5 / 1 / 2 %, bao (b)(b1), rồi T4.5 trên 3 bộ, so `vft4v` / `vft4vs1`.
- **TRƯỢT:** ghi CONTEXT và dừng.
