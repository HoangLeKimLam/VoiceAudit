# Đề xuất đổi cách đo / hợp đồng cho các hàng Constraint trượt vì giới hạn mô hình hoặc cách đo (01/12/2026)

**Người viết:** Claude, soạn cho Huấn (P1). **Người đọc:** Huấn và P0.
**Trạng thái:** chỉ là đề xuất. **Chưa đổi ngưỡng, hợp đồng hay mã nào** theo tài liệu này. Mỗi phương án cần Huấn chọn; phương án đổi hợp đồng cần P0 duyệt.
**Căn cứ:** `lanes/P1/NHAT_KY/NHAT_KY_P1.md` mục 2.62–2.99; báo cáo sáng `BAO_CAO_0112.md`; deep-dive `DEEP_DIVE_HANG_CON_LAI_3011.md`. Mọi tỉ lệ ghi k/n, Wilson 95 % trong ngoặc. «Lạc quan» = số chọn hoặc chấm trên bộ đã mở.

---

## 0. Tóm tắt

| Hàng | Hợp đồng hiện tại | Vì sao trượt (một dòng) | Đề xuất chính của P1 | Ai quyết |
|---|---|---|---|---|
| **12** Mất tín hiệu | không có đoạn số 0 > 0,1 s giữa lời → cảnh báo + mốc | Sau Opus, «đoạn số 0» không còn tồn tại; khoảng mất 0,12 s sau Opus 24k không đo được kể cả bằng phép đo có tham chiếu | Định nghĩa theo âm học (giữ 0,1 s) + tuyên bố giới hạn cho Opus ngắn | P0 (định nghĩa), Huấn (cách đếm) |
| **13** SNR | < 10 dB → 04; 10–15 dB → cảnh báo | SNR «toàn tệp» không xác định rõ khi ồn chỉ xuất hiện từng đoạn; bộ đo bỏ sót ồn ngắt quãng (7/16) | Đo SNR **theo đoạn lời** (giữ 10 dB); cần bộ test mới | Huấn (P1 tự quyết cách đo) |
| **14** Nền | nhạc / TV / loa / tiếng động ≤ 10 % năng lượng → 04 | Chưa có bộ đo ship được; 10 % năng lượng chính là SNR 9,54 dB, tức cùng đại lượng với hàng 13 | Gộp hàng 13 + 14 thành một phép đo «năng lượng không phải lời chính»; nền có lời chuyển sang hàng 19 | P0 |
| **16** Loại âm thanh (phần podcast) | không podcast / phát thanh / sách nói → 04 | Đây là loại **nguồn gốc sản xuất**, không phải tính chất âm học: bắt 0/60 | Phần nhạc / hát kiểm tự động; phần podcast thành «không tự kiểm được» + kiểm ở khâu thu thập | P0 |
| **17** Kiểu nói (phần trẻ em) | «người lớn nói thường» | Luật dữ liệu cấm lấy nội dung trẻ em; không có dữ liệu kiểm hợp lệ | Tuyên bố giới hạn kèm số, như hàng 23 / 24 | Huấn, báo P0 |
| **19** Số người nói | 1 → nhận; 2–4 → cảnh báo; > 4 → 04 | Giới hạn thông tin: tệp 20 s có 5–6 người thì mỗi người chỉ 3–4 s lời; lỗi đều ±1 ở ranh giới 1\|2 và 4\|5 | Chỉ cam kết đếm khi mỗi người có đủ lời; dưới mức đó cảnh báo «không đếm chắc» | P0 |
| **20** Nói chồng | ≤ 10 % thời lượng lời, vượt → cảnh báo | Sai số bộ ước ±5–6 điểm % đúng quanh ngưỡng; cùng giới gây mọi lỗi | Dải biên ± 2 điểm quanh 10 % là «ca biên», báo riêng (như RT60 ± 0,1 s đã làm) | Huấn chốt, báo P0 |
| **15** Lượng tiếng nói (thêm 12:15) | ≥ 2 s và ≥ 30 % lời → không thì 04 | Trên ghi âm tự nhiên, «% thời lượng có lời» quanh 30 % lệch mạnh theo VAD (cùng tệp: 20 % / 57 % / 79 %); Silero chặn oan gấp 2–3 lần K1 | 04 chỉ khi hai VAD khác phương pháp cùng < ngưỡng; một VAD < ngưỡng thì cảnh báo | Huấn (cách đo); P0 nếu đổi hành động |

Các hàng khác không nằm trong tài liệu này:
- hàng 21 **đã đạt** cổng HĐ trên test mới và đã cài (`KE_HOACH_0112.md` §2);
- phần thì thầm / tiếng Việt của hàng 17 có kế hoạch tự ghi trong ngày (`KE_HOACH_0112.md`).

## 1. Nguyên tắc dùng khi đề xuất

1. **Không đề xuất đổi ngưỡng số nào.** Mọi ngưỡng giữ nguyên: 0,1 s, 10 dB, 15 dB, 10 %, 4 người, RT60 1,0 s. Luật P1: ngưỡng chỉ đổi khi có minh chứng thực nghiệm rõ ràng **bác bỏ** ngưỡng cũ; đêm qua không có minh chứng như vậy.
2. Chỉ đề xuất ba loại thay đổi:
   - (a) **cách đo** (định nghĩa đại lượng đo được trên tệp thật);
   - (b) **cách đếm** (ca nào tính vào cổng, ca biên);
   - (c) **phạm vi tự kiểm** (phần nào K1 tuyên bố «không tự kiểm được» kèm số đo hệ quả, như hàng 23 / 24 theo cách đếm 2.69).
3. Mỗi hàng đều đã thử ít nhất một mô hình mới đêm 30/11. Lý do trượt bên dưới là **nguyên nhân gốc** đã truy, không phải «chưa thử».
4. Phương án nào được chọn thì phải chốt luật trước, rồi chấm trên **bộ test mới hoặc chưa mở**. Số cũ trên bộ đã mở chỉ là «lạc quan».

## 2. Từng hàng

### 2.1 Hàng 12 · Mất tín hiệu

**Hợp đồng:** không có đoạn số 0 dài > 0,1 s giữa lời; vi phạm thì cảnh báo kèm mốc thời gian.

**Đã thử:** M12 (chuỗi |y| nhỏ), M12b (thêm mép dốc), M12h (lọc thông cao rồi M12b, 12 cấu hình trên bộ chọn mới `p1_chon_matTH_v1`).

**Nguyên nhân gốc: định nghĩa đo, không phải thiếu mô hình** (tracer 2.67):
- Chế độ CELT của Opus có bộ lọc chặn DC khoảng 3 Hz, biến đoạn số 0 thành đuôi tắt dần (τ ≈ 53 ms) ở mọi bitrate. Chỉ **12/24** tệp Opus còn chuỗi |y| < 3e-5 dài > 0,1 s.
- Về âm học khoảng trống vẫn là mất tín hiệu: **24/24** tệp có đoạn ≥ 0,1 s ở mức ≤ −70 dBFS, thấp hơn lời bị xoá ≥ 45 dB.
- Với khoảng mất ngắn, ngay cả **phép đo có tham chiếu** (so với bản gốc cùng codec, đòi giảm ≥ 30 dB) cũng trượt **22/384** ca dương, đều là Opus (voip 0,3 s 13/48; 0,12 s 8/48; 0,3 s 1/48).
- Mốc bắt đầu luôn trễ 44–186 ms vì đuôi CELT kéo mép. Dung sai mốc 0,04 s chỉ bằng khoảng một khung codec.

**Minh chứng (dev `p1_chon_matTH_v1`, cột «có cảnh báo», không xét mốc; k1moi):**

| codec / độ dài | có cảnh báo |
|---|---|
| wav, mp3, aac, voip | 26/26 mỗi ca |
| opus 24k 1,0 s | 26/26 |
| opus 24k 0,3 s | 18/26 |
| **opus 24k 0,12 s** | **1/26** |

- Đếm cả mốc (cách đếm P1, dung sai + một khung codec): k1moi 139/208. M12h tốt nhất 137/208 và báo oan gấp 4 (4/208 so với 1/208).

**Phương án:**

| | Đổi gì | Hệ quả | Rủi ro |
|---|---|---|---|
| **A** (cách đo) | «Mất tín hiệu» = đoạn ≥ 0,1 s ở mức ≤ −70 dBFS **và** thấp hơn lời kề bên ≥ 40 dB. Dung sai mốc = 0,04 s + một khung codec. Giữ 0,1 s | Đúng nghĩa vật lý, đo được sau mp3 / aac. T1.x theo cách đếm P1: 175/192, chỉ còn Opus trượt | Thêm báo oan ở khoảng lặng tự nhiên rất sâu (thăm dò: 8/240 tệp sạch) |
| **B** (phạm vi tự kiểm) | Với Opus ≤ 24 kbps: K1 tuyên bố «khoảng mất < 0,3 s sau Opus không đo được», kèm số 1/26 (0,12 s) và 18/26 (0,3 s) | Đạt theo cách đếm 2.69 cho phần Opus ngắn | Người dùng gửi Opus sẽ không được bảo vệ ở khoảng mất ngắn; phải ghi rõ trong ticket |
| **C** (giữ nguyên) | Không đổi | Hàng trượt; chưa có ứng viên nào hơn k1moi | – |

**Cập nhật 06/12:** P0 không duyệt A / B, và chốt «đáp án tính trên tệp hệ thống nhận được». Chấm lại với bộ đo K1 giữ nguyên thì **hàng 12 đạt trên test chưa mở**: 145/145, cảnh báo oan 0/207 (`BAO_CAO_0112.md` §6.2, NHAT_KY_P1 2.128). Phần dưới giữ để đối chiếu.

**P1 đề xuất A + B.** Câu hỏi cho P0: hợp đồng đo «> 0,1 s» trên **tệp gốc trước nén** hay trên **tệp giao**? Nếu trên tệp giao thì 0,12 s sau Opus 24k thực tế không còn là đoạn mất > 0,1 s đo được, và B là cách nói đúng.

### 2.2 Hàng 13 · SNR

**Hợp đồng:** tiếng nói so với ồn < 10 dB → 04 «ồn quá»; 10–15 dB → cảnh báo.

**Đã thử:** E0 (`cond.py` cũ), E2 (Brouhaha, không ship được), X3 / X4 / X5 trên vector XLS-R, DFN3 / GTCRN phần dư, DNSMOS BAK.

**Nguyên nhân gốc** (tracer 2.69, tách theo ca 2.95):
1. **Định nghĩa SNR «toàn tệp»** không rõ khi ồn chỉ xuất hiện từng đoạn. Nhãn là SNR trung bình cả tệp, nhưng người nghe và bộ đo cảm nhận ồn theo đoạn. X4 dùng vector gộp trung bình nên ồn ngắn bị loãng: ca **ồn ngắt quãng bắt 7/16**.
2. **Mẫu số trộn hàng 14:** 20/140 tệp «bắt rõ» thuộc ca nền nhạc / loa, tức lý do của hàng 14.
3. **Nhãn lệch thước độc lập:** 20/30 tệp sót có SNR Brouhaha ≥ 10 dB.
4. **Độ bất định số học:** điểm X4 đổi theo số luồng CPU (bắt rõ 107–111/140 cùng ngưỡng). Phải cố định tính toán trước khi cài.

**Minh chứng (X4, v5 đã mở nên «lạc quan»):**

| cách đếm | gộp | ca dưới 90 % |
|---|---|---|
| (i) 140 tệp | 110/140 (71,1–84,6 %) | ngắt quãng 7/16, nền nhạc / loa 13/20, 1 người nói nền 19/24, nhạc / loa 18/21, quán 19/22, môi trường 16/18 |
| (ii) 120 tệp «ồn quá» | 97/120 (72,9–86,9 %) | ngắt quãng 7/16, 1 người nói nền 19/24, nhạc / loa 18/21, quán 19/22, môi trường 16/18 |
| (iii) chỉ tệp Brouhaha < 10 dB | 101/112 (83,3–94,4 %) | nền nhạc / loa 9/13, ngắt quãng 6/8, môi trường 16/18 |

- Chặn oan trên tệp thật dev: cách nhóm 44/656 = 6,7 %; cách P1 (Brouhaha ≥ 10 dB) **3/656 = 0,5 %**.
- DNSMOS thêm vào thì chặn oan v4 dev lên 11,9 %: loại.

**Phương án:**

| | Đổi gì | Hệ quả | Rủi ro |
|---|---|---|---|
| **A** (cách đo; P1 tự quyết được) | SNR đo **theo cửa sổ có lời** (ví dụ 2 s). 04 khi ≥ X % thời lượng lời có SNR < 10 dB, X chốt trước. Bộ đo dùng điểm theo cửa sổ thay vì vector trung bình | Giải đúng ca ngắt quãng; giữ 10 dB | Cần dựng bộ test ồn mới (v5 đã mở) và học lại trên v4 dev; khoảng một ngày |
| **B** (cách đếm) | Cổng tính trên tệp mà phép đo độc lập xác nhận < 10 dB (cách iii), như luật đếm hàng cứng 24/11 | X4 gộp 90,2 %, nhưng vẫn trượt «mọi ca ≥ 90 %» | Chưa đủ để đạt HĐ |
| **C** (hợp đồng) | Tách «ồn ngắt quãng» khỏi hàng 13 thành cảnh báo riêng | Hàng 13 chỉ còn ồn liên tục | Đổi hợp đồng, cần P0 |

**P1 đề xuất A**, kèm cố định số luồng. Không cần P0 nếu Huấn đồng ý đây là sửa cách đo; vẫn báo cả cách đếm cũ.

**Cập nhật 01/12 13:37: «chỉ cần một pha ồn là loại» → KHÔNG** (nhật ký 2.106 / 2.110, `.tmp_v6/results/DO13_PHA_0112.md`). Thước là SNR Brouhaha theo khung lời, làm mượt 1 s; pha ồn là đoạn lời liên tục < 10 dB dài ≥ X.

| X | tệp thật dev bị chặn **thêm** (ngoài luật toàn tệp) | v4 dev: bắt dương | v4 dev: chặn oan gốc sạch |
|---|---|---|---|
| 0,5 s | 172/657 = 26,2 % | 93,4 % | 18,6 % |
| 3 s | 60/657 = 9,1 % | 64,9 % | 2,7 % |

- Không X nào giữ chặn thêm ≤ 2 %. Làm cảnh báo cũng quá cổng 5 %.
- Vì vậy phương án A, nếu làm, phải dùng tỉ lệ thời lượng lời lớn (gần trung vị), không dùng một pha đơn lẻ.

**Cập nhật 01/12 20:29: thử phương án A bằng X4 theo cửa sổ 2 s, lấy trung vị → TRƯỢT, kém X4 gộp** (nhật ký 2.116 / 2.118, `.tmp_v6/results/DO13_CUASO_0112.md`).
- Nhãn từng cửa sổ = SNR tham chiếu, tách từ lời gốc. Chấm OOF trên v4 dev, BLAS 1 luồng.

| cách đếm bắt rõ | X4 gộp: gộp · ngắt quãng | X4 cửa sổ: gộp · ngắt quãng |
|---|---|---|
| (i) nhãn dựng | 85,9 % · 18/56 | 79,8 % · 6/56 |
| (iii) `bh` < 10 | 93,5 % · 14/26 | 87,2 % · 6/26 |
| (iv) trung vị SNR theo cửa sổ < 10 | 88,5 % · 15/41 | 83,1 % · 6/41 |

- Tệp thật dev: cả hai chặn 39/656. Chặn oan theo cách P1: gộp 2, cửa sổ 5.
- ⇒ Đường đo trên XLS-R cho «ồn ngắt quãng» coi như hết. **Hàng 13 còn phương án C (hợp đồng, P0):** tách «ồn ngắt quãng» thành cảnh báo riêng, hoặc gộp với hàng 14.

### 2.3 Hàng 14 · Nền ≤ 10 % năng lượng

**Hợp đồng:** nhạc, TV, loa, tiếng động ≤ 10 % năng lượng; vượt → 04 «nền che tiếng nói».

**Đã thử:** E0, E2, X4, DNSMOS BAK.

**Nguyên nhân gốc:**
1. **Cùng đại lượng với hàng 13.** Nền 10 % năng lượng ⇔ tỉ số lời / nền 9 : 1 ⇔ **SNR 9,54 dB** (2.48). Hai hàng chỉ khác loại nền, nhưng đang được đo bằng hai phép khác nhau và chấm bằng hai cổng.
2. **Nền có lời** (TV, loa phát thanh): mọi bộ ước SNR mù coi giọng nền là tín hiệu. Đây thực chất là câu hỏi «có người nói thứ hai», tức hàng 19.
3. Vector XLS-R gộp mất thông tin mức năng lượng.

**Minh chứng (v5 ca nền nhạc / loa, đã lộ):**

| bộ đo | bắt | chặn oan | ghi chú |
|---|---|---|---|
| E0 `cond.py` | 4/74 | 0/22 | |
| X4 | 33/74 = 44,6 % | | |
| E2 | 50/74 = 67,6 % | 2/22 | dựa trên Brouhaha, không ship được |
| DNSMOS BAK < 1,5 (v4 dev) | 44/78 bắt rõ ≤ 5 dB | (a*) **2,42 % > 2 %** | tệp thật: chặn oan 4,2 % vi, 4,3 % en |

**Phương án:**

| | Đổi gì | Hệ quả | Rủi ro |
|---|---|---|---|
| **A** (hợp đồng) | **Gộp 13 + 14** thành một phép đo: «năng lượng không phải lời của người nói chính ≥ 10 %» (≈ SNR < 9,54 dB) với mọi loại nền. Phần «nền có giọng người» chuyển sang hàng 19 (cảnh báo) | Một bộ đo, một cổng, một bộ test; ngưỡng giữ nguyên | Đổi cấu trúc bảng Constraint, cần P0 |
| **B** (mô hình) | Tách nguồn bằng HTDemucs (MIT) để đo thẳng tỉ lệ năng lượng **nhạc** | Đúng nghĩa với nền nhạc | Cần tải (đã duyệt ở 2.62, còn phải xin tên tệp và dung lượng); nặng cho CPU; chưa giải nền TV có lời |
| **C** (hành động) | Bộ đo không chắc (vùng xám quanh ngưỡng) → cảnh báo thay vì 04 | Giảm chặn oan | Đổi hành động của hàng, cần P0 |

**P1 đề xuất A**, thử B song song cho nền nhạc.

### 2.4 Hàng 16 · Loại âm thanh (phần podcast / phát thanh / sách nói)

**Hợp đồng:** phải là lời nói; không podcast, phát thanh, sách nói, nhạc → 04.

**Đã giải được phần nhạc / hát** (L16m, EfficientAT + hồi quy logistic):
- `p1_loai_v1`: hát 39/40, nhạc có hát 40/40, nhạc không lời 30/30;
- T1.x 21/21;
- tệp thật thêm 2 chặn, cùng một video nhiều nhạc, đang chờ nghe xác nhận.

**Nguyên nhân gốc của phần podcast:** podcast, phát thanh, sách nói là loại **nguồn gốc sản xuất**, không phải tính chất âm học. Một người đọc rõ trong phòng yên tĩnh giống hệt sách nói. Chưa có mô hình mở nào được kiểm cho việc này (deep research 30/11).

**Minh chứng (`p1_loai_v1`):**

| bộ dò | phát thanh | sách nói | chặn oan đối chứng |
|---|---|---|---|
| L16m (đang đề xuất cài) | 0/30 | 0/30 | 3/55 (đúng 3 tệp vi mà k1moi cũng sai, chưa tra nguồn) |
| L16d (học có lớp podcast) | 10/30 | 27/30 | **13/55 = 24 %** (ngân sách 2 %) |

**Phương án:**

| | Đổi gì | Hệ quả | Rủi ro |
|---|---|---|---|
| **A** (phạm vi tự kiểm) | Tách hàng: phần nhạc / hát K1 tự kiểm; phần podcast / phát thanh / sách nói thành «không tự kiểm được», kèm số đo hệ quả (0/60), như hàng 23 / 24. Kiểm loại nguồn ở khâu thu thập (metadata, kênh, tiêu đề) | Đạt theo cách đếm 2.69 | Phụ thuộc khâu thu thập làm đúng |
| **B** (mô hình) | Dò dấu hiệu sản xuất (nhạc mở đầu, nén động mạnh) → cảnh báo | Có thể bắt một phần phát thanh | Cần cào dữ liệu CC BY, cả ngày, không chắc qua ngân sách chặn oan |
| **C** (giữ nguyên) | Không đổi | Hàng trượt | – |

**P1 đề xuất A** (Huấn đã chọn hướng này 01/12).

### 2.5 Hàng 17 · Kiểu nói (phần «người lớn»)

**Hợp đồng:** người lớn nói thường; không hát, thì thầm, la hét → cảnh báo.

**Hiện trạng:**
- hát và la hét tiếng Anh đạt trên test (16/16, 18/18; cảnh báo oan 2/758);
- thì thầm và tiếng Việt có kế hoạch tự ghi hôm nay.

**Vướng ở phần trẻ em:**
- Luật dữ liệu P1 cấm lấy nội dung trẻ em.
- Kịch bản tự ghi chỉ nhận người ≥ 18 tuổi.
- Không có dữ liệu kiểm hợp lệ, nên không thể đo bắt hay chặn oan.

**Phương án:**
- **A** (phạm vi tự kiểm): K1 tuyên bố «không tự kiểm được giọng trẻ em». Kèm số đo trên phần đo được, và ghi rõ là chưa đo trên trẻ em.
- **B:** P0 cung cấp bản ghi trẻ em có đồng ý của người giám hộ, chỉ dùng nội bộ.

**P1 đề xuất A.**

### 2.6 Hàng 19 · Số người nói

**Hợp đồng:** 1 người → nhận; 2–4 → cảnh báo; > 4 → 04.

**Đã thử:** resemblyzer (k1moi), ECAPA, WeSpeaker, CAM++, ghép WeSpeaker + CAM++ (SPKgh2), pyannote community-1, NME-SC, Sortformer (tối đa 4 người nên không dùng được cho ranh giới 4|5).

**Nguyên nhân gốc: giới hạn thông tin của tệp ngắn.**
- Tệp kiểm dài 16–23 s. Với 5–6 người, mỗi người chỉ có 3–4 s lời, tức 3–4 cửa sổ 1,5 s; gom cụm không phân biệt chắc 4 với 5 người.
- Cả 19 lỗi của SPKgh2 nằm đúng hai ranh giới hợp đồng: 1|2 có 6 tệp, 4|5 có 13 tệp. Lỗi gần như đều là ±1.
- Khoảng 5/19 lỗi có thể do nhãn («một kênh = một người»), theo nghe sơ bộ của Gemini (2.75).

**Minh chứng (`p1_nguoi_v1`, mã thật, khớp mô phỏng từng ca):**

| ca | 1 người | 2 | 3 | 4 | 5 | 6 | gộp |
|---|---|---|---|---|---|---|---|
| SPKgh2 | 23/30 | 28/30 | 24/24 | **17/24** | 22/24 | **20/24** | 134/156 (80–90 %) |
| community-1 | 21 | 25 | 24 | 24 | **0** | **0** | 94/156 |
| k1moi | | | | | | | 58/156 |

- Ca 1 người bị cảnh báo oan **7/30 = 23 %**.
- **Tệp thật dev** (Gemini nghe mù 01/12, **sơ bộ**): trong 15 tệp K1 cảnh báo «nhiều người nói», Gemini nghe **1 người ở 4/15** (11–52 %). Ước cảnh báo oan trên tệp thật khoảng **4,1 %** (1,7–8,0 %). K1 không sót tệp nào trong 10 tệp không cảnh báo (0/10).

**Phương án:**

| | Đổi gì | Hệ quả | Rủi ro |
|---|---|---|---|
| **A** (cách đo + cách đếm) | Chỉ cam kết đếm khi mỗi người có ≥ X s lời (ví dụ 5 s, chốt trước). Dưới mức đó K1 cảnh báo «không đếm chắc số người». Bộ kiểm dựng theo điều kiện này | Đo đúng phạm vi đo được; ca 5–6 người trong 20 s ra khỏi phạm vi cam kết | Phải dựng lại bộ kiểm; cần P0 chấp nhận điều kiện |
| **B** (hành động) | Đếm 4–5 → cảnh báo «có thể quá 4 người»; chỉ 04 khi đếm ≥ 6 | Không còn 04 sai ở ranh giới 4\|5 | Một số tệp 5 người chỉ được cảnh báo thay vì 04; đổi hợp đồng |
| **C** (giữ nguyên) | Chờ mô hình mới | Đã thử 7 hướng; không ứng viên nào vượt ranh giới 4\|5 | – |

**P1 đề xuất A.** Huấn nghe 6 tệp nghi sai nhãn (n002, n012, n021, n006, n036, n020) để chốt số trước khi báo P0.

### 2.7 Hàng 20 · Nói chồng

**Hợp đồng:** nói chồng ≤ 10 % thời lượng lời; vượt → cảnh báo.

**Đã thử:** pyannote seg 3.0 (quét ngưỡng), Sortformer 4spk-v2, ghép hai mô hình, tinh chỉnh seg 3.0 trên hỗn hợp cùng giới.

**Nguyên nhân gốc: sai số của bộ ước nằm đúng quanh ngưỡng.**
- Sai số tuyệt đối trung bình 5,6–6,2 điểm % trên dev cùng giới, trong khi ngưỡng là 10 %.
- **10/10** tệp sai là cặp cùng giới (ΔF0 1,3–12,5 Hz).
- Hai mô hình sai tương quan (r 0,67–0,89), nên ghép không cứu được.
- Nhãn đã kiểm: đúng định nghĩa hợp đồng, dựng lại sai ≤ 0,005 điểm.

**Minh chứng:**

| bộ | bộ đo | đúng | ô yếu |
|---|---|---|---|
| dev cùng giới (138 tệp) | seg 3.0 gốc | 107/138 (70–84 %) | ô 8 %: 12/23 |
| dev cùng giới | tinh chỉnh (lạc quan) | 109/138 (71–85 %) | ô 8 %: **7/23** |
| `p1_noichong_v2` | Sortformer | 119/120 | 1 tệp en 5 % đo ra 15,2 % |
| `p1_k1bosung_v1` | Sortformer | 91/96 | 20 % en 9/12 |

- **Tệp thật dev** (Gemini, **sơ bộ**): trong 7 tệp K1 cảnh báo «nói chồng», Gemini nghe < 5 % ở **4/7** (25–84 %). Có thể cảnh báo thừa trên tệp thật.

**Phương án:**

| | Đổi gì | Hệ quả | Rủi ro |
|---|---|---|---|
| **A** (cách đếm) | Ô trong **10 ± 2 điểm %** là «ca biên», báo riêng, không tính vào cổng. Đã có tiền lệ: RT60 \|t − 1,0\| ≤ 0,1 s và các mức SNR / nền đúng ngưỡng đều gắn `ca_bien` | Cổng đo phần bộ ước phân biệt được (0 / 5 % so với 12 / 20 / 40 %) | Phải chốt trước và chấm trên test chưa mở (`p1_noichong_v3`) |
| **B** (hợp đồng) | Đổi định nghĩa thành «có đoạn nói chồng liên tục ≥ N s» | Dễ đo hơn tỉ lệ | Đổi nghĩa hợp đồng, cần P0 |
| **C** (giữ nguyên) | Cần một bộ ước có lỗi độc lập với diarization | Chưa có ứng viên | – |

**P1 đề xuất A.** Huấn có thể tự chốt (đây là cách đếm), rồi báo P0.

**Cập nhật 01/12 12:56: Huấn đã chốt A (± 2 điểm). Kết quả: vẫn trượt** (NHAT_KY 2.103, `CHAM20_BIEN_0112.md`).
- Dev cùng giới, cảnh báo oan trên tệp r < 8: seg-3.0 **11/54 = 20,4 %**, bản tinh chỉnh **12/54 = 22,2 %** (cần ≤ 5 %). Không mở test.
- Bộ trộn khác giới `p1_noichong_v2` thì đạt: 59/60, cảnh báo oan 2/60.
- ⇒ Lỗi nằm ở **cặp cùng giới**: mô hình đếm thừa chồng khi chồng thấp. Đó là giới hạn bộ ước, không phải sai số quanh ngưỡng.
- **Phương án còn lại:**
  - **D** (phạm vi tự kiểm, P0 duyệt): K1 khai giới hạn «với hai người cùng giới, tỉ lệ nói chồng có thể lệch tới khoảng ± 6 điểm; cảnh báo oan khoảng 20 % ở chồng thấp». Kèm số đo dev, giống cách hàng 23 / 24.
  - **E** (mô hình): tìm bộ ước có lỗi độc lập với diarization cho cặp cùng giới. Chưa có ứng viên; Sortformer sai tương quan với seg-3.0 (r 0,67–0,89).

**Cập nhật 01/12 13:43: thử E bằng tách nguồn → cả hai TRƯỢT** (NHAT_KY 2.109 / 2.112, `DO20_TACH_0112.md`). Cách làm: tách 2 nguồn, VAD năng lượng từng nguồn (đúng hàm dựng nhãn), ước = khung cả hai có lời / khung có lời.

| dev cùng giới (138) | MAE | cảnh báo oan (r < 8) | Spearman với nhãn |
|---|---|---|---|
| SepFormer WSJ0-2mix (Apache-2.0) | 59,6 điểm | 54/54 | −0,09 |
| MossFormer2_SS_16K (Apache-2.0) | 21,2 điểm | 41/54 | 0,53 |
| seg-3.0 gốc / tinh chỉnh (mốc) | – | 11/54 · 12/54 | 0,79 · 0,86 |

- Mô hình tách học trên WSJ0-2mix (chồng toàn phần, tiếng Anh đọc). Trên tiếng thật cùng giới, nó chia một giọng ra cả hai đầu ra, nên đếm chồng ngay cả khi không có chồng.
- Thứ hạng còn kém seg-3.0, nên hiệu chỉnh cũng không cứu được.
- ⇒ **Hàng 20 còn phương án D** (khai giới hạn, P0 duyệt). Hướng E chưa có ứng viên mở nào tốt hơn seg-3.0.

### 2.8 Hàng 15 · Lượng tiếng nói (thêm 01/12 12:15, sau khi đo độc lập)

**Hợp đồng:** kênh nhiều lời hơn phải có ≥ 2 s và ≥ 30 % thời lượng là lời; không thì 04 «quá ít tiếng nói».

**Đã thử:** mặt nạ K1 (ctc ∪ năng lượng ∩ AST), V4 / V4b (thêm VAD pyannote), Silero SILa / SILb / SILc ở ngưỡng 0,3 / 0,5 / 0,7.
- SILa đạt T1.x: 120/120, chặn oan 0/2736.
- Nhưng **trượt trên ghi âm tự nhiên** (NHAT_KY 2.101).

**Nguyên nhân gốc: «% thời lượng có lời» không phải đại lượng đo bền trên ghi âm tự nhiên quanh 30 %.**
- Với ghi âm tự nhiên có nhạc nền, khán giả hay micro xa, mỗi VAD vạch ranh giới lời rất khác nhau. Ví dụ trên cùng tệp:

  | tệp | Brouhaha | whisper (theo từ) | Gemini (nghe sơ bộ) |
  |---|---|---|---|
  | `OneGZUiTC2w_1` | 20 % | 57 % | 79 % |
  | `ck-desXNYE4_1` | 25 % | 79 % | – |
  | `d5g6SUJDsKY_3` | 19 % | 58 % | 19 % |

- T1.x dựng từ tệp sạch, nơi các VAD gần như đồng ý, nên không lộ ra vấn đề này.

**Minh chứng** (tệp thật dev, 657 tệp accept). Xác nhận ít lời = Brouhaha **và** whisper cùng < 2 s hoặc < 30 %. Đối chứng bị xác nhận nhầm 0/20.

| cấu hình | chặn «quá ít» | được xác nhận | chặn oan (cách P1) |
|---|---|---|---|
| k1moi | 9 | 1 | 8 |
| SILa_0.5 | 28 | 2 | 26 |
| SILa_0.3 | 15 | 1 | 14 |

- Trên T1.x, k1moi trượt ở ca 20 % lời: 115/120, ca 20pct 83 %, vì đếm thừa lời trên tệp sạch.
- Silero sửa được T1.x nhưng đếm thiếu lời trên ghi âm tự nhiên. Hai bộ lệch theo hai chiều ngược nhau.

**Phương án:**

| | Đổi gì | Hệ quả | Rủi ro |
|---|---|---|---|
| **A** (cách đo; P1 tự quyết được) | 04 chỉ khi **hai VAD khác phương pháp** (ví dụ mặt nạ K1 và Silero) **cùng** cho < 2 s hoặc < 30 %. Chỉ một VAD < ngưỡng thì cảnh báo «lượng lời thấp» | Giữ ngưỡng; chặn oan trên tệp tự nhiên chỉ còn ở ca hai bộ cùng sai | Chọn trên dev, chấm trên fold 3–4 tệp thật (chưa mở) và T1.x; có thể thả sai ca 20 % trên T1.x |
| **B** (hợp đồng) | Đổi đại lượng thành «tổng giây có lời ≥ X s» (bỏ phần %) | Số giây bền hơn tỉ lệ | Đổi nghĩa hợp đồng, cần P0 |
| **C** (giữ nguyên) | Giữ k1moi | Hàng trượt ở T1.x ca 20 % | – |

**P1 đề xuất A.** Đây là cách đo nên P1 tự quyết được, nhưng phải chốt luật trước khi chấm.

**Cập nhật 01/12 22:33: sửa bước hợp «năng lượng ∩ AST» của K1** (NHAT_KY_P1 2.114, 2.115, 2.119; mô phỏng, chưa cài).
- **Nguyên nhân ô 20 %:** CTC đo đúng < 30 %, nên K1 sang bước hợp (`k1.py:427`). Sàn ồn tính theo phân vị 10 cả tệp, bị đuôi −70 dBFS của T1.x kéo xuống −70,3 dB. Vì vậy cả khoảng nghỉ dài và tiếng nền đều thành «lời».
- **Sửa (`san65`):** trong bước hợp, sàn = phân vị 10 của các khung > −65 dBFS. Bản mô phỏng khớp K1 hiện tại trên 3 531 / 3 531 tệp.

| | T1.x (i) nhãn dựng | T1.x (ii) cách P1 | tệp thật dev: chặn oan cách P1 |
|---|---|---|---|
| K1 hiện tại | 115/120, ô 20 % 83,3 % → **trượt** | 107/109 → đạt | 8/657 |
| `san65` | 118/120, ô thấp nhất 95,8 % → **đạt** | 108/109, chặn oan 1/2 738 → đạt | 8/657 (không đổi tệp nào) |

- `san60` cho quyết định giống hệt. `noi05` (bỏ AST, nối nghỉ ≤ 0,5 s) trượt: chặn oan tệp thật 11.
- **Lạc quan:** T1.x đã mở. Muốn có số chính thức thì cần cài vào `k1.py`, chạy mã thật, chạy bài kiểm dòng 61, rồi chấm trên bộ T1.x dựng lại (chưa mở).
- **03/12: đã cài vào `k1.py`** (Huấn duyệt giữ). Mã thật khớp mô phỏng; tệp thật dev không đổi; e2e Req 9 giữ 14 ca. **2 ca chặn oan mới** trên natvi (tệp khoảng 3,6 s, K1 đếm 1,9 s, M1 / M2 đo ≥ 2,2 s). Chi tiết ở `BAO_CAO_0112.md` §6.2.
- Phương án A ở trên chưa thử. `san65` không giải bài toán «% lời» trên ghi âm tự nhiên (bảng Brouhaha / whisper / Gemini ở trên), chỉ không làm nó xấu thêm.

## 3. Câu hỏi cho P0

1. **Hàng 12:** «> 0,1 s» đo trên tệp gốc trước nén hay trên tệp giao? Có chấp nhận định nghĩa âm học (≤ −70 dBFS và thấp hơn lời kề bên ≥ 40 dB) không?
2. **Hàng 13 + 14:** có gộp hai hàng thành một phép đo «năng lượng không phải lời chính ≥ 10 % (≈ SNR < 9,54 dB)» không? Nền có giọng người (TV, loa) tính ở hàng 14 hay hàng 19?
3. **Hàng 16:** có chuyển phần podcast / phát thanh / sách nói sang «kiểm ở khâu thu thập» kèm tuyên bố giới hạn không?
4. **Hàng 17:** phần «người lớn» có được tuyên bố là không tự kiểm được không, hay P0 cung cấp dữ liệu trẻ em có đồng ý?
5. **Hàng 19:** có chấp nhận điều kiện «mỗi người ≥ X s lời» cho cam kết đếm (A), hoặc đổi hành động ở ranh giới 4|5 (B) không?
6. **Hàng 15:** nếu phương án A (hai VAD cùng < ngưỡng mới 04) chưa đủ, có đổi đại lượng sang «tổng giây có lời» (bỏ phần %) không?
7. **Chung:** cổng HĐ (mỗi ca dương ≥ 90 %, Wilson cận dưới gộp ≥ 80 %, chặn oan ≤ 2 %, cảnh báo oan ≤ 5 %) có đúng là tiêu chí nghiệm thu của nhóm không?

## 4. Nguồn số

- Hàng 12: `.tmp_v6/results/trace12_3011/TRACE12.md`, `CHON_M12H_3011.md` (NHAT_KY 2.67, 2.80).
- Hàng 13: `.tmp_v6/results/trace13_3011/TRACE13.md`, `THU_H1B_SNR_2911.md`, `KIEM_X4_THAT_3011.md` (2.52, 2.69, 2.90, 2.95).
- Hàng 14: `_kiem/MO_TEST_V5.md` của `p1_dieukien_v5`, `THU_DNSMOS_3011.md` (2.48, 2.90).
- Hàng 16: `q3011_p1_loai_v1_L16{m,d}_*.md`, `q3011_that_L16m_0.8.jsonl` (2.76, 2.93).
- Hàng 17: `.tmp_v6/results/kieunoi17/TEST17.md`, `T1X17.md` (2.81, 2.87).
- Hàng 19: `q3011_p1_nguoi_v1_SPKgh2_1.5_0.75_1.md`, `DOI_CHIEU_NGHE_GEMINI_3011.txt`, `DOI_CHIEU_1920_0112.md` (2.59, 2.75, 2.88, 2.99).
- Hàng 20: `.tmp_v6/results/trace20_3011/TRACE20.md`, `OVFT_DEV_3011.md`, `DOI_CHIEU_1920_0112.md` (2.62, 2.85, 2.99).
