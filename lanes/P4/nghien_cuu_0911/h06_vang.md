# h06 — T4.5 vang sau khi sửa (RT60 0,3 / 0,6 / 1,0 s) · 09/11/2026

> Mọi số thăm dò chỉ chạy trên CPU (`nice 19`, 2 luồng; riêng một lần đo tốc độ 38 s chạy 4 luồng), tổng khoảng 13 phút. **Không** dùng GPU, `ghep_thu` hay `p4_suatay_claude`. Mã và kết quả thô nằm ở scratchpad `nc0911/h06/`: `rir_stats.py`, `oof_dk.py`, `hieu_chuan.py`, `co_che.py` / `co_che2.py` / `co_che_bao.py`, `d3_trong.py`, `vat_ly.py` / `vat_ly_bao.py`, `ftcpu.py` (chấm FT trên CPU).
> «AUC cục bộ» = điểm tại mốc thật (max ±2–3 khung) so với điểm tại khung ngẫu nhiên cách mốc ≥ 0,5 s trong cùng tệp sửa. Đây là số **không OOF cấp tệp** và **không** ở ngân sách 0,4 %.

## 1. Chẩn đoán từ số có sẵn: lỗ nằm ở đâu, bao nhiêu điểm

**Số chính thức** (verify_v1, `DIEU_KIEN_verify_v1.md`): vang03 ×0,00–0,14, vang06 ×0,00–0,06, vang10 ×0,00–0,02. Thiếu 0,46–0,60 cho mỗi ô. vft3v (D3) cho kết quả như vậy.

**(a) Mất mức và mất thứ hạng cùng lúc.** Bảng dưới lấy OOF có sẵn trên `p4_dieukien`, gộp vi + en: 950 mốc ghép / 475 tệp, 239 mốc xoá, 238 tệp thật.

| fuse1 | AUC cục bộ ghép / xoá | AUC cấp tệp ghép / xoá | trung vị điểm tại mốc ghép | trung vị max tệp thật |
|---|---|---|---|---|
| gốc | 0,990 / 0,958 | 0,964 / 0,809 | 0,967 | 0,012 |
| vang03 | 0,894 / 0,804 | 0,797 / 0,652 | **0,007** | 0,006 |
| vang06 | 0,802 / 0,727 | 0,668 / 0,556 | 0,002 | 0,011 |
| vang10 | 0,727 / 0,682 | 0,611 / 0,518 | 0,002 | 0,024 |

Các thành viên FT-3r **kém bền hơn fuse1**: AUC cục bộ ghép vang03 của ft3d là 0,820, của ft3v 0,829.

**(b) Trần của việc «hiệu chuẩn theo điều kiện».** Giả sử biết đúng điều kiện và đặt ngưỡng bằng max của tệp thật cùng điều kiện, cùng ngôn ngữ (vu oan ≤ 1/120). verify_v1 bắt tại mốc (±0,25 s) như sau:
- vang03: vi thay / chèn / xoá 0,18 / 0,18 / 0,03; en 0,36 / 0,38 / 0,12. So với mức gốc chính thức là **×0,20–0,47**.
- vang06: ×0,00–0,14.
- vang10: ×0,00–0,04.

→ Chỉnh ngưỡng cho đúng cũng **không** tới ×0,6. Phải tăng khả năng tách, không chỉ dời ngưỡng.

**(c) Vang tổng hợp và vang thật ngược chiều nhau** (verify_v1, max ghép của tệp thật, các phân vị p50 / p90 / p99):

| tệp thật | p50 / p90 / p99 |
|---|---|
| vang03 tổng hợp (en) | 0 / 0,004 / 0,04 |
| tệp khô naten | 0 / 0,043 / 0,46 |
| AMI trong naten | 0 / 0,01 / 0,06 |
| **ICSI micro xa thật** | **0,05 / 0,40 / 0,93** |

Vang tổng hợp làm detector «im» ở mọi chỗ. Phòng thật lại làm detector bắn.

## 2. Ý tưởng (xếp hạng)

| # | ý tưởng | kết luận |
|---|---|---|
| **I1** | **FT-4v: học bất biến với tiếng vọng 10–50 ms bằng cặp khô↔vang.** Chưng cất posterior khung từ thầy khô sang trò nghe bản vang. Mở tầng thấp: bộ mã CNN + LoRA L0–L6. RIR bậc đầy đủ. Tăng cường đúng họ sửa của bộ sinh nhóm. | **đáng thử** (tốt nhất, nhưng khó đạt ×0,6) |
| I2 | **D3b:** sửa dữ liệu của D3. Vang sau khi sửa áp **trực tuyến lên chính các tệp học natvi / naten** (họ sửa của bộ sinh) thay vì 687 bản kiểu S. Dùng ngân hàng RIR đủ đuôi. Mục tiêu CE như FT-3r. | đáng thử (rẻ; nên gộp làm phần dữ liệu của I1) |
| I3 | Ước lượng vang mù (C50 / DRR) rồi dời ngưỡng theo điều kiện | thấp (bị ICSI chặn) |
| I4 | WPE / khử vang trước detector | **đóng**, nay có cơ chế (§3) |

## 3. Cơ chế

**Vật lý của bộ chấm.** ShoeBox 6×5×3 m, nguồn cách mic 2,71 m, vượt xa khoảng cách tới hạn (≈ 1 m ở 0,3 s). Đo lại trên RIR:

| | DRR | C50 | T20 |
|---|---|---|---|
| vang03 | −8,6 dB | 12,4 dB | 0,29 s |
| vang06 | −13,1 dB | 4,9 dB | 0,66 s |
| vang10 | −15,8 dB | 1,0 dB | 1,15 s |

Vang là phép chập tuyến tính, nên bất liên tục của tín hiệu khô **không mất**: nó bị nhân bản thành hàng chục bản trễ.

**Thăm dò tách phần RIR** (ft3d fold 0 chạy CPU; 16 tệp fold 0 của `p4_dieukien`, 24 mốc; ngưỡng p99,5 max tệp thật khô fold 0 ≈ 1,0):

| bản vang áp lên tệp khô | AUC cục bộ | trung vị điểm tại mốc | bắt |
|---|---|---|---|
| khô | 0,983 | 1,000 | 5/16 |
| chỉ nhuộm màu phổ (|H₀–₅₀ms| làm trơn 1/3 octave, pha tối thiểu) | **0,990** | **1,000** | 5/16 |
| trực tiếp + vọng 0–10 ms | 0,976 | 0,484 | 3/16 |
| **trực tiếp + vọng 10–50 ms** | **0,815** | **0,001** | 1/16 |
| trực tiếp + 0–50 ms | 0,865 | 0,005 | 0/16 |
| trực tiếp + đuôi > 50 ms | 0,944 | 0,015 | 2/16 |
| vang03 đầy đủ (khớp tệp bộ chấm, sai số 3e-5) | 0,806 | 0,001 | 0/16 |
| **WPE(vang03)** (nara_wpe, taps 10, delay 3, 3 vòng) | 0,826 | 0,001 | 0/16 |

Đọc bảng:
- **Kẻ giết chính là các tiếng vọng rời rạc trễ 10–50 ms**, tức 0,5–2,5 khung XLS-R, nằm trong trường nhìn của bộ mã CNN và các tầng thấp.
- Nhuộm màu phổ vô hại, khớp với HPF / lọc dải ×0,45–1,0 đo trước đây.
- Đuôi muộn chỉ là lỗi bậc hai.
- WPE chỉ bỏ phần muộn (delay ≈ 24 ms + cửa sổ 32 ms) nên **giữ đúng phần có hại**, vì vậy không giúp gì. Đây là lý do vật lý để đóng I4, không chỉ dựa vào tài liệu.

**Cơ chế của I1.** FT-3r (D3) chỉ học tầng 7–12; CNN và L0–6 vẫn đóng băng. Thế nhưng tiếng vọng 10–50 ms đã làm méo biểu diễn ngay từ dưới đáy mạng. Chưng cất KL theo khung (thầy nghe bản khô, trò nghe bản vang của cùng đoạn) cho:
- tín hiệu học dày, ở **mọi** khung, thay vì 1–2 mốc mỗi tệp;
- trực tiếp mục tiêu «**mức**»: thầy cho ≈ 1 tại mốc và ≈ 0 ở chỗ khác. Đây là chỗ CE nhãn cứng làm hỏng: H2 sập cột ghép, D3 bắt được mà điểm vẫn thấp (§4).

## 4. Bằng chứng

**Tại sao D3 không chuyển** (trả lời câu 2):
1. **RIR.** Với RT60 0,25–0,45, `rir_bank` gần giống bộ chấm: C50 12,5 / 12,4 dB, T20 0,30 / 0,29 s; DRR −3,6 so với −8,6 dB. Nhưng `max_order = 18` cắt đuôi: dài ≤ 0,51 s, và nhóm RT «0,75–1,0» chỉ có T20 0,54 s so với 1,15 s của bộ chấm. → D3 **chưa từng thấy** đuôi của vang06 / vang10. Ở vang03 thì RIR không phải nguyên nhân.
2. **Trên chính phân bố D3 học.** 12 tệp `p4_hoc_vangsau` của người nói fold 0 (ft3v_f0 không học fold này), 18 mốc:

   | | AUC cục bộ | trung vị điểm tại mốc | bắt |
   |---|---|---|---|
   | D′ | 0,590 | 0,000 | 0/12 |
   | D3 | **0,898** | **0,016** | 0/12 |

   → **D3 có học được thứ hạng** nhưng **không học được mức**, nên ngưỡng tệp thật khô (≈ 1,0) vẫn chặn hết.
3. **Chuyển sang họ sửa của bộ sinh nhóm** (cùng 16 tệp như §3):

   | bộ RIR | D′ | D3 |
   |---|---|---|
   | RIR họ `rir_bank` RT 0,25–0,4 (đúng họ D3 học) | 0,822 | 0,802 |
   | ShoeBox (bộ chấm) | 0,806 | 0,836 |

   OOF đầy đủ vang03: ghép 0,820 → 0,829, xoá 0,752 → 0,762. → Khoảng trống chuyển giao là **họ sửa** (kiểu S cắt giữa lặng so với bộ sinh nhóm) **cộng với mức**, không phải RIR.
4. **D3 học lối tắt.** Ở vang06 / vang10, max tệp thật của D3 tăng: ghép 0,056 / 0,117, xoá 0,215 / 0,374 (D′ chỉ 0,007–0,015). AUC cấp tệp xoá xuống **0,435 / 0,424**, dưới ngẫu nhiên. → D3 học «vang dài ⇒ có sửa». Trong 687 bản, 72 % là tệp sửa.

**Đặc trưng vật lý tay** (100 tệp ghép / 50 tệp xoá × gốc / vang03 / vang10; 7 đặc trưng: đỉnh và kurtosis dư LP bậc 16, bước nhảy năng lượng > 4 kHz và < 62 Hz, flux mel 10 ms, sàn 8 dải, khoảng cách cepstrum 1 s hai phía):
- Ở vang03, AUC từng đặc trưng chỉ 0,51–0,74, đều dưới fuse1 (0,89 / 0,79). **fuse1 + đặc trưng (logistic, CV theo tệp) = 0,89 / 0,78**, tức không thêm gì.
- Dấu vết còn lại chủ yếu ở **cắt cứng (fade 0)**: fuse1 0,97 (fade 0) so với 0,86 (fade > 0); dư LP 0,77 so với 0,48.
- → Không có đặc trưng tay nào đáng thêm. Phase / group delay không đo riêng: dư LP và flux đã phủ bất liên tục mẫu.

**Tài liệu 2022–2026.** Chưa có bài nào định vị ghép **bền vang**. Đây là bằng chứng gián tiếp.

| nguồn | năm | ý chính | liên quan |
|---|---|---|---|
| Luong+ «RIRs help attackers…» [arXiv 2409.14712](https://arxiv.org/abs/2409.14712) | 2024 SLT | Vang sau làm EER tăng gấp đôi; tăng cường RIR tổng hợp quy mô lớn đưa DF EER về 2,13 % (cấp câu) | Ủng hộ tăng cường RIR lớn; không có định vị |
| TL-SEJ [arXiv 2407.20111](https://arxiv.org/abs/2407.20111) | 2024 | Front-end SE học chung với CM; so với tăng cường dữ liệu chỉ +1,7–2,8 % độ chính xác dưới RT60 | Khử vang chỉ có lợi khi **học chung**, và lợi nhỏ (I4) |
| Enhancement độc lập trước CM ([arXiv 1603.03947](https://arxiv.org/abs/1603.03947); [DKU IEICE 2025](https://sites.duke.edu/dkusmiip/files/2025/08/IEICE_manuscript.pdf)) | 2016 / 2025 | Tăng cường đứng riêng **không** giúp phát hiện giả mạo | Khớp kết quả WPE = 0 |
| VACE-WPE / WPE theo nhiệm vụ cho SV micro xa ([arXiv 2112.13569](https://arxiv.org/abs/2112.13569)) | 2021 | Front-end WPE có thể hại, trừ khi tối ưu theo nhiệm vụ | Điều kiện để WPE có lợi |
| Chưng cất dữ liệu song song micro xa ([arXiv 1802.06941](https://arxiv.org/abs/1802.06941)) | 2018 | Thầy micro gần → nhãn mềm theo khung cho trò micro xa | Khuôn của I1 (cũ, nhưng đúng cơ chế) |
| RobustDistiller (ICASSP 2023, [HF](https://huggingface.co/Hguimaraes/robustdistiller)); DistilHuBERT bền ([arXiv 2211.06562](https://arxiv.org/abs/2211.06562)) | 2022–23 | Chưng cất khử nhiễu đặc trưng (thầy sạch → trò ồn / vang) | Học bất biến cho SSL |
| wav2vec-Switch ([arXiv 2110.04934](https://arxiv.org/abs/2110.04934)) | 2022 | Cặp gốc–ồn, −2,9…−7,8 % WER tương đối | Lợi của học cặp thường **khiêm tốn** |
| DASH ([arXiv 2606.19203](https://arxiv.org/abs/2606.19203)) | 2026 | Tự chưng cất sạch→ồn nhiều tầng, thầy EMA | Biến thể của I1 |
| HQ-MPSD ([arXiv 2512.13012](https://arxiv.org/abs/2512.13012)) | 2025 | Bộ partial-deepfake 8 ngôn ngữ có hiệu ứng nền; mọi mô hình tụt > 80 % | Ngành chưa có bộ định vị bền điều kiện |
| Luong+ định vị partial-fake ngoài miền ([arXiv 2507.03468](https://arxiv.org/abs/2507.03468)) | 2025 | Thêm câu fake một phần giúp; thêm bona fide / fake toàn phần thường hại | Giống lối tắt của D3 (tỉ lệ thật / sửa lệch) |

Giấy phép: các bài trên là bài báo (arXiv CC BY hoặc chưa ghi), **không** đề xuất dùng dữ liệu ngoài. `nara_wpe` có sẵn trong venv (MIT, cần kiểm lại). RIR sinh bằng pyroomacoustics (MIT). Nếu muốn dùng RIR thật thì phải kiểm giấy phép trước.

## 5. Khác gì các hướng đã đóng

| hướng đã đóng | I1 khác ở đâu |
|---|---|
| D3 | Không thêm 687 bản CE nhãn cứng lên tầng 7–12. I1 dùng **KL theo khung tới thầy khô** (mục tiêu mức), **mở CNN + L0–6** (nơi tiếng vọng 10–50 ms tác động), dùng **đúng họ sửa của bộ sinh**, RIR **bậc đầy đủ** (đủ đuôi 0,6 / 1,0 s) với DRR −16…+5 dB, ghép cặp mọi mẫu (p ≈ 0,5) |
| H2 LoRA aug (sập cột ghép) | H2 dùng LoRA trên tầng trên, CE nhãn cứng và đúng 3 RIR chấm. I1 giữ nhánh khô với CE gốc; nhánh vang chỉ có KL tới thầy, nên không kéo mức ở dữ liệu sạch xuống |
| v2a / v2g (học sau L12 đóng băng) | I1 học **dưới** L12 |
| H1 (aug ở verify) | Tầng đề cử vẫn chết. I1 sửa chính tầng đề cử |
| Khử vang trước detector | I4 đo lại: WPE = 0, và giải thích được vì sao (§3) |

## 6. Cách làm trong khung P4

1. **RIR mới:** ≈ 2 000 phòng pyroomacoustics, `max_order` theo `inverse_sabine` (không chặn 18) hoặc hybrid ray-tracing. Khoảng cách 0,5–4 m, RT60 0,15–1,2 s. **Loại** 3 RIR chấm và loại phòng 6×5×3 m ±0,5 m. Tỉ lệ có vọng mạnh (DRR < −5 dB) khoảng 50 %. CPU khoảng 1 giờ.
2. **Học (I1 / I2):** sửa trong lớp bọc `experts/P4/ft3.py`, giữ nguyên `ft.py` của P0. Mỗi lô gồm crop khô x và `vang(x, h)` cùng nhãn.
   - Mất mát = CE(trò(x)) + λ·KL(trò(vang) ‖ thầy(x)) + μ·‖proj64(trò(vang)) − proj64(thầy(x))‖² (λ ≈ 1, μ ≈ 0,1).
   - Thầy = ft3d_f{k}, đóng băng, fp16.
   - Trò: CNN mở (checkpoint gradient), LoRA r8 ở L0–6, cả tầng L7–12.
   - I2 = bỏ thầy, CE trên cả hai bản.
   - OOF 5 fold theo `person_fold`, cùng tập học D′.
3. **Chấm:** `ft3.py chambo` trên `p4_dieukien`, natvi / naten, ICSI, amilong. Sau đó đưa vào verify như thành viên (vfdt), rồi `do_dieu_kien` và `ghep_thu` (P4 chạy, không phải agent). Bước 2 sau khi tầng đề cử còn sống: thêm bản vang vào tập học verify (tức H1, giờ mới có nghĩa).
4. **RTF CPU:** +0. Kiến trúc suy luận không đổi, LoRA gộp vào trọng số. Gói nộp vẫn chỉ là XLS-R 12 tầng.

## 7. Ước lượng tăng điểm (có căn cứ)

**Trần cơ chế.** Nếu mạng bất biến hoàn toàn với tiếng vọng ≤ 50 ms, mức khả dĩ ≈ hàng «trực tiếp + đuôi > 50 ms»: AUC 0,944, bắt 2/16 so với 5/16 khô, tức FT riêng ≈ ×0,4. Học thêm cả đuôi thì trần lên khoảng ×0,5–0,7 ở vang03.

**Tỉ lệ học được.** Trên phân bố của chính nó, D3 lấy được ≈ 80 % khoảng cách AUC (0,59 → 0,90 so với 0,98 khô) nhưng 0 % mức. KL nhắm thẳng vào mức.

**Dự báo cho I1** (T4.5 verify, × gốc):

| | dự báo |
|---|---|
| vang03 | **×0,25–0,45** (khoảng mốc M1–M2) |
| vang06 | ×0,10–0,25 |
| vang10 | ×0,05–0,15 |

- Xác suất vang03 ≥ ×0,6 khoảng 15 %; cả ba mức ≥ ×0,6 dưới 5 %. Lý do: C50 1 dB và DRR −16 dB ở 1,0 s.
- 7a / 7b sạch: kỳ vọng ±0,01. Rủi ro tụt như H2 là có (xem §9).

**I2:** vang03 ×0,15–0,30.

**I3:** trần (oracle) vang03 ×0,20–0,47, nhưng sau cổng vu oan ICSI / AMI có thể còn ≈ 0.

## 8. Chi phí

| | công | GPU | ghi chú |
|---|---|---|---|
| **I1** | 1 ngày mã (thầy chạy trực tuyến, cặp tăng cường, LoRA tầng thấp, CNN mở) + ½ ngày RIR | pilot fold 0 ≈ 2 GPU-giờ; 5 fold ≈ 8–10 GPU-giờ | 2 lượt xuôi, khoảng 1,5–2 giờ / fold trên 11 GB, fp16, checkpoint gradient; chấm các bộ thêm ≈ 1 GPU-giờ |
| I2 | ½ ngày | 4–5 GPU-giờ (như D3) | |
| I3 | 1 ngày | 0 | |

## 9. Rủi ro

- **Vang tổng hợp ≠ vang thật.** ICSI là micro xa thật, detector *bắn* (p90 0,40), còn vang tổng hợp làm detector *im*. Học để «bắn lại» dưới vang có thể làm vu oan ICSI / amilong / AMI thô tăng (AMI thô nằm trong thước vu oan en chính thức). Lối tắt kiểu D3 («vang ⇒ sửa») là rủi ro thật.
- **Mở tầng thấp:** có thể quên miền sạch (H2 sập 7a). Biện pháp: CE khô giữ nguyên trọng số, lr CNN ≤ 1e-5, LoRA rank thấp.
- **Thăm dò còn nhỏ:** 16 / 12 tệp, SE AUC ≈ 0,03–0,04. Hiệu ứng lớn (0,98 so với 0,81, trung vị 1,0 so với 0,001) là chắc; các chênh nhỏ thì không.
- **Vang06 / vang10 có thể là giới hạn vật lý** của biểu diễn khung 20 ms (C50 1–5 dB). Có làm gì thì ×0,6 ở đó gần như ngoài tầm.

## 10. Cổng đo

**Cổng pilot I1 / I2 (fold 0, FT dùng riêng, ngưỡng p99,5 tệp thật khô fold 0).** Đạt khi đủ cả bốn:
1. `p4_dieukien` vang03 fold 0: AUC cục bộ ghép ≥ 0,92 (nay 0,82–0,84) **và** trung vị điểm tại mốc ≥ 0,1 (nay ≤ 0,006).
2. «dk vang03» bắt ≥ 3× D′: en ghép ≥ 12 %, vi ≥ 6 %.
3. Chạy lại `co_che.py` trên checkpoint mới: hàng «vọng 10–50 ms» có trung vị ≥ 0,3.
4. Natvi / naten khô fold 0: bắt không tụt quá 2 điểm so với D′; vu oan tệp thật, ICSI 100 và amilong không tăng.

Bại ⇒ đóng hướng «học lại SSL cho vang». Khi đó ghi T4.5 vang là giới hạn của khung 20 ms XLS-R.

**Cổng 5 fold:** T4.5 vang03 ≥ ×0,25 (M1) ở cả 6 ô, kèm điều kiện CHUNG §3.3 (7a / 7b dòng (b) không giảm, vu oan ≤ 1 %, ICSI không tăng).

## 11. Kết luận

- **I1: đáng thử.** Đây là hướng duy nhất có cơ chế khớp thăm dò: tiếng vọng 10–50 ms ở tầng thấp, cộng với mất mức. Kỳ vọng thực tế là đạt M1–M2 ở vang03, **không** tới ×0,6 ở vang06 / vang10.
- **I2: đáng thử nếu rẻ**, tốt hơn là gộp vào I1.
- **I3: thấp.**
- **I4 (WPE): đóng.** Thăm dò cho 0,806 → 0,826, mức không đổi, và có lý do vật lý.
- Đặc trưng tay: không thêm gì.
- Trả lời câu 2: D3 **có** học được thứ hạng trên phân bố của nó (0,59 → 0,90), nhưng không học được mức, và không chuyển sang họ sửa của bộ sinh nhóm. RIR chỉ là lý do ở vang06 / vang10, do đuôi bị `max_order 18` cắt.
