# m02_duoi_vi — đuôi tệp thật YouTube giữ ngưỡng ghép vi: vết biên tập thật hay đỉnh giả? (11/11/2026)

> Agent m02. Mọi số **[đo]** tự tính trên CPU (1 luồng; job `00_m02_duoi_vi_p12`, rc 0, log `experts/P4/dem/hang/log/00_m02_duoi_vi_p12.log`; phần nhỏ chạy trực tiếp < 15 s). Chỉ đọc meta, OOF có sẵn và wav tệp natvi celeb / vox / vsasv. **Không** nghe, không VSS, không bộ nghe / quarantine / lockbox / `p4_suatay_claude`. Mã + số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/m02_duoi_vi/` (`p0_meta`, `p1_tinhieu`, `p2_nguong`, `p3_cap`, `p4_phan_tich`, `p6_nguon` + `.txt`).
> Thước 7a / vu oan ở §1.4: đường `bao_3_dong` (b) qua `Danh` của k10 (smoke tái tạo đúng vft4v 0,698 / 0,347 / 6 trên 570). OOF dev, không phải số chính thức.

**Tóm tắt:** giả thuyết «đuôi = vết biên tập thật» **không đủ bằng chứng** để mở quyết định nhãn kiểu VSS.
- Ở cấp nguồn, natvi YouTube nằm **giữa** lời thô và vlog đã biên tập. Không tách được khỏi lời thô (p 0,09–1).
- Ở cấp tệp, tỉ lệ có vết đo được tại đỉnh đuôi bằng tỉ lệ ở các đỉnh vừa (0,1–0,6).
- Hạ ngưỡng về 0,70: 7a vi 0,762 / 0,762 / 0,770, nhưng vu oan 2,1–3,0 % (gấp 2–3 ngân sách) ⇒ **không hợp lệ**.
- Đường duy nhất còn đáng làm là để P0 / người **nghe mù** 15 đỉnh đuôi + 15 đỉnh đối chứng (0 GPU, ~1 giờ người). Kết quả đó quyết định nhãn; agent không tự chốt.

## 1. Chẩn đoán từ số có sẵn + thăm dò

### 1.1 Cấp nguồn — cùng một mô hình, tỉ lệ tệp thật vi có max cột ghép > 0,6 [đo, `p6`]

| nguồn (dài trung vị) | vft4v | vft4vs1 | vft4vs2 | Y0 (k10) | fcombo |
|---|---|---|---|---|---|
| natvi celeb / vox / vsasv (7,6 / 9,8 / 5,6 s), 581 tệp | 2,2 / 2,7 / 3,0 % | 2,2 / 2,7 / 1,5 % | 2,2 / 5,4 / 2,0 % | 2,6 / 3,6 / 2,0 % | 2,2 / 2,7 / 1,5 % |
| YODAS2: vlog vi **đã biên tập**, cửa sổ 12 s, 135 | **7,4 %** (p 0,015) | 8,1 % (p 0,001) | 7,4 % (p 0,018) | 6,7 % (học trong fold) | 6,7 % (p 0,009) |
| DataHive: cuộc gọi vi **thô**, 12 s, 117 | — | — | — | **0 %** (p 0,089) | 1,7 % (p 1,0) |
| CV / FOSD / VLSP: lời đọc, 4–8 s, 450 | — | — | — | — | 0 % (p 0,14) |

(p = Fisher, so với natvi YouTube gộp.)
- Thứ tự là lời đọc / thô (0–1,7 %) < clip YouTube natvi (≈ 2,4 %) < vlog đã biên tập (≈ 7 %). Natvi khác YODAS2 có ý nghĩa ở cả 5 mô hình, nhưng **không** khác lời thô một cách có ý nghĩa.
- Clip natvi là đoạn đã được **tuyển** cho nhận dạng người nói:
  - Vietnam-Celeb: bám mặt S3FD + TalkNet người nói chủ động, cắt theo track mặt (đọc bài [Interspeech 2023](https://www.isca-archive.org/interspeech_2023/pham23b_interspeech.html)). Nguồn gồm YouTube và **TikTok**, nơi jump cut là phổ biến.
  - VoxVietnam ([arXiv 2501.00328](https://arxiv.org/abs/2501.00328), ICASSP 2025): «remove the silence regions by a simple VAD» rồi diarization.
  - VSASV ([Interspeech 2024](https://www.isca-archive.org/interspeech_2024/hoang24b_interspeech.html), cùng nhóm HUST, CC BY 4.0 trên HF): bonafide lấy từ «bộ xác minh người nói công khai», không nêu tên.
- Kiểm giả thuyết «VAD của VoxVietnam cắt lặng rồi nối» [đo, ASR `hosts.jsonl`, 900 tệp / nguồn]: khoảng lặng dài nhất mỗi tệp p50 vox **0,72 s**, celeb 0,66, VSS 0,76; 24 % tệp vox không có lặng ≥ 0,5 s, celeb 26 %. Nếu bước VAD có cắt lặng thì lặng dài đã bị chặn trần ⇒ **bác** giả thuyết khoét lặng.

### 1.2 Cấp tệp — đặc trưng tín hiệu tại đỉnh [đo, `p1` / `p4` / `p5`]
Đo tại argmax vft4v của 581 tệp thật vi (b), và tại 400 mép ghép + 400 mối xoá GT (natvi sửa, cùng nguồn). Các đặc trưng:
- nhảy mức ±0,3 s;
- nhảy sàn nhiễu (p10, ±1 s);
- lặng tại đỉnh;
- khác phổ (±0,5 s) và **khác phổ nền** (khung < p40, ±1,5 s), cả hai lấy theo phân vị trong tệp;
- gai dư LPC ±20 ms;
- điểm dấu công cụ cắt k09 (`k09_suatay_dc`, OOF) ±0,1 s.

| tỉ lệ có vết | đuôi > 0,6 (15) | đỉnh vừa 0,1–0,6 (49) | đỉnh tệp thật ≈ 0 (517) | mép ghép bắt được (224) |
|---|---|---|---|---|
| sàn nhảy ≥ 10 dB | 4 / 15 = 27 % | — | 11 % | 21 % |
| đổi phổ nền (phân vị ≥ 0,95) | 2 / 15 = 13 % | — | 5 % | 14 % |
| dấu công cụ cắt k09 ≥ 0,2 | **3 / 15 = 20 %** (p 0,007) | — | 2 % | 10 % |
| **bất kỳ dấu nào ở trên** | **6 / 15 = 40 %** | **41 % / 25 %** (0,1–0,3 / 0,3–0,6) | 12 % | 33 % |

- Mann–Whitney đuôi so với mép ghép bắt được: **không** đặc trưng nào khác (p ≥ 0,05). Đỉnh đuôi trông giống hệt mối ghép thật trên 10 đặc trưng này. So với đỉnh vừa, tỉ lệ có vết cũng ngang nhau (hàng cuối bảng).
- ⇒ Vết đo được **đi theo việc mô hình bắn**, không đi theo đuôi. Riêng dấu công cụ cắt k09 có dư ở 3 tệp:
  - 0353 (celeb): k09 0,73, sàn 15,6 dB, mức 11,8 dB;
  - 0114 (vox:id00037): k09 0,45, đổi nền phân vị 0,97;
  - 0097 (vox:id00037): k09 0,25.
- k09 không dùng được làm luật kiểm toán: dc max ≥ 0,2 ở đâu đó trong **295 / 581** tệp thật, ≥ 0,5 ở 88 / 581.
- Từng tệp đáng nghi nhất (suy đoán, chưa nghe):

| tệp | quan sát |
|---|---|
| vsasv_0113 | mức 17 dB, sàn 17,9 dB, đổi nền phân vị 0,96: giống đổi cảnh / micro |
| 0339 | lặng 0,70 s rồi mức +23,6 dB. ASR «…thanh xuân qua ‖ để em rời xa»: có thể là lời hát / nhạc |
| vsasv_0040 / 0048 | sàn 12,8 / 15,2 dB |

### 1.3 Meta và độ ổn định [đo, `p0`]
- **Vị trí đỉnh trùng hệt qua 3 seed** (±0,04 s) ở 22 / 23 tệp có > 0,6 ở ít nhất một seed. Chỉ độ cao thay đổi (ví dụ vsasv_0113: 0,88 / 0,64 / 0,32). Đỉnh vì vậy là thuộc tính của âm thanh, không phải nhiễu mô hình.
  - Đây là lý do mọi phép gộp seed / thành viên của k10 đều âm: gộp chỉ cào bằng độ cao, không dời được đỉnh.
  - Có 8 tệp > 0,6 ở cả 3 seed: celeb 0353, 0475, 0339, 0256, 0229; vox 0114, 0097; vsasv_0179.
- **Cụm theo người chỉ có ở seed 0.** Kiểm hoán vị số tệp đuôi trùng người: vft4v p 0,006, vft4vs1 p 0,38, vft4vs2 p 0,16. Chỉ vox:id00037 (2–3 / 12 tệp) và celeb:id00903 (2 / 6) lặp lại ở cả 3 seed.
- Ngữ cảnh ASR tại đỉnh (celeb / vox): đỉnh đuôi rơi vào khe giữa từ ở 89 %, khe trung vị 0,18 s. Đỉnh của tệp thường: 94 %, 0,12 s. **Không khác.**
- Riêng 0097 là bản `nen_cuc_bo_ky`, có NS mức ≤ 2 ở 12,9–15,6 s (quyết định 18: không tính là sửa). Đỉnh ở 6,08 s, không trùng chỗ NS.

### 1.4 7a vi (b) và vu oan theo kịch bản [đo, `p2`, thước bao_3_dong (b)]

| kịch bản | 7a @ 0,4 % (vft4v / s1 / s2) | 7a @ 0,5 % | vu oan tệp thật @ 0,4 % |
|---|---|---|---|
| gốc | 0,698 / 0,698 / 0,655 | 0,706 / 0,701 / 0,684 | 1,1 / 1,4 / 1,4 % |
| **ngưỡng ghép vi ≤ 0,70** (mọi tệp vẫn chấm) | **0,762 / 0,762 / 0,770** (TB 0,765) | 0,762 / 0,762 / 0,770 | **3,0 / 2,1 / 2,5 %** ✗ |
| ngưỡng ≤ 0,64 (mức en) | 0,769 / 0,763 / 0,781 | như cột trái | 3,0 / 2,5 / 3,0 % ✗ |
| 15 tệp đuôi vft4v sang dòng (c) (kể cả bản sửa cùng host) — **trần, vòng tròn** | 0,803 / 0,775 / 0,771 (TB 0,783) | 0,806 / 0,780 / 0,774 | 1,1 / 1,3 / 1,3 % |
| mọi tệp của 9 người đuôi (125 tệp) sang dòng (c) | 0,805 / 0,770 / 0,766 | 0,802 / 0,771 / 0,772 | 1,3 / 1,1 / 1,3 % |

- Ngưỡng 0,70 một mình: +0,064 / +0,064 / +0,115, nhưng vu oan gấp 2–3 ngân sách hai kênh (1 %).
- Dù dời 15 tệp, chỉ seed 0 chạm 0,80.
- Hai dòng dời đều chọn tệp **theo điểm mô hình**, nên là trần chứ không phải ước lượng.

## 2. Ý tưởng (xếp hạng)

| # | ý | đánh giá |
|---|---|---|
| 1 | **Nghe mù có đối chứng do P0 / người làm** (thủ tục ở §3), để trả lời câu hỏi nhãn | **đáng thử**: rẻ, quyết định được. Kỳ vọng gain thấp, vì bằng chứng tín hiệu nói phần lớn đuôi không phải vết cắt |
| 2 | **Luật «đơn HOẶC cặp» chia ngân sách cho tệp vi ngắn**: đơn ở q·f, cặp (min hai đỉnh ghép cách 0,3–5 s) ở q·(1 − f) | **thấp**. Proxy [đo, `p3`, TPR mép ghép @ 0,4 %, f 0,25–0,75] cho Δ −0,02…+0,04, dấu đổi theo seed (s0 âm, s1 dương, s2 ±). Max cặp của tệp thật p99,6 vẫn 0,54–0,62: đuôi không thuần đơn |
| 3 | Dời 3 tệp có dấu công cụ cắt (0353, 0114, 0097) sang dòng (c) | **thấp**: ngưỡng chỉ dịch như N ≈ 3 (≈ 0,85), 7a ≈ +0,02. Chọn bằng một detector khác cũng là vòng tròn |
| ✘ | Thêm tệp thật vi «dễ» (đọc / thô) vào tập đặt ngưỡng | **bác**: hạ ngưỡng cơ học, đổi nghĩa ngân sách (nới thước) |
| ✘ | Luật kiểm toán bằng k09 dc | **bác**: bắn ở 51 % tệp thật |

## 3. Cơ chế, cách làm (ý 1)
- **Câu hỏi:** đỉnh ghép đuôi có trùng một vết biên tập nghe được không: jump cut, nhạc / hiệu ứng chèn, đổi micro / cảnh.
- **Bộ nghe (P0 dựng, agent không chạm):**
  - 15 đỉnh đuôi (§1.2).
  - 15 đỉnh đối chứng: tệp thật vi có max 0,1–0,3, khớp nguồn và độ dài.
  - 10 mép ghép GT bắt được, để đo độ nhạy của người nghe.
  - Đoạn ±1,5 s quanh đỉnh, trộn ngẫu nhiên. Hai người nghe không biết nhóm.
- **Nhãn từng đoạn:** {nghe ra vết cắt / chèn / đổi nền, không, không chắc}.
- **Cổng đặt trước:**
  - **Thành:** đuôi ≥ 8 / 15 «nghe ra», đối chứng ≤ 2 / 15, Fisher p < 0,05, độ nhạy trên GT ≥ 6 / 10. Khi đó viết `lanes/DE_XUAT/<ngày>_P4_duoi-youtube.md` cho P0. Luật phải **áp đối xứng cho tập khoá**: nghe mọi tệp thật vi của dev **và** lockbox có đỉnh trên một mức cố định, rồi dời tệp «nghe ra» sang dòng (c) ở cả hai. Nếu không đối xứng thì ngưỡng hạ trên dev sẽ thành vu oan trên lockbox.
  - **Bại:** ≤ 5 / 15, hoặc đối chứng ≥ 4 / 15 ⇒ đóng hướng nhãn. Đuôi là đỉnh giả của mô hình; giữ thước (b).
- **Chi phí:** 0 GPU-giờ. Dựng bộ ~10 phút CPU, nghe ~1 giờ người. RTF không đổi.

## 4. Ước lượng tăng điểm
- **Ý 1 qua cổng.** P ≈ 20 %: 6 / 15 có vết đo được, nhưng đó đúng bằng mức nền của đỉnh vừa. Giả sử 8–10 tệp được dời: 7a vi (b) @ 0,4 % ≈ 0,77–0,80 (trần §1.4: TB 3 seed 0,783), vu oan giữ 1,1–1,3 %.
  - **P(TB 3 seed ≥ 0,80) ≈ 5 %** (= 20 % × khoảng 25 %).
- **Ý 2:** P(qua cổng dải đuôi +0,015, 3 seed) ≈ 10–15 %. Lãi nếu qua +0,01…+0,03.
- **Ngưỡng 0,70 không đổi nhãn: không nộp được** (vu oan 2,1–3,0 %).

## 5. Khác các hướng đã đóng
- k10 gộp OOF / âm khó YODAS2 / FT + âm: k10 đổi mô hình. Ở đây chỉ hỏi **nhãn**, đo bằng tín hiệu + meta. Thêm vào đó §1.3 giải thích vì sao gộp chết: vị trí đỉnh trùng qua seed.
- VSS (0811): VSS được dời theo **nguồn** (talk show đã biên tập, 8,5 % so với thô 0 %). Natvi YouTube thì không tách được khỏi lời thô (§1.1), nên **không** áp được cùng lập luận nguồn. Cần bằng chứng cấp tệp (nghe).
- k08 R1 «đơn hoặc cặp» chỉ áp cho tệp > 30 s. Ý 2 áp cho tệp ngắn vi, và proxy đã cho thấy dấu không ổn định.

## 6. Rủi ro
- Dời theo điểm mô hình là vòng tròn: số §1.4 hàng 4–5 là trần.
- Tập khoá chứa cùng kiểu clip YouTube: dời một phía làm vỡ ngân sách trên lockbox.
- Người nghe có thể thiên lệch nếu biết nhóm. Đoạn có nhạc nền liên tục (96 % tệp natvi vi theo K1) khó nghe ra jump cut.
- n = 15 / 10 người: mọi p ở đây thô, chưa hiệu chỉnh đa phép thử (khoảng 10 đặc trưng × 4 nhóm).

## 7. Kết luận
- **Câu hỏi nhãn cho P0: chưa đủ cơ sở.** Bằng chứng định lượng nghiêng về «đỉnh giả trên sự kiện tự nhiên / hậu kỳ nhẹ, không riêng đuôi». Chỉ đề xuất nghe mù có đối chứng (ý 1, **đáng thử** như một phép quyết định, không phải đường điểm).
- **Cơ chế hạ đỉnh giả: chưa có ứng viên hứa hẹn** (ý 2 **thấp**). Thông tin tách đỉnh đuôi khỏi mối ghép không có trong 10 đặc trưng tín hiệu ở đây, khớp kết luận h02 / k10.
- **7a vi khi ngưỡng 0,70: 0,762 / 0,762 / 0,770** (@ 0,4 % và 0,5 %), vu oan 3,0 / 2,1 / 2,5 % ⇒ vượt ngân sách.
