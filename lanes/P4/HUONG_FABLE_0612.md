# P4 — Ý tưởng để đạt các chỉ tiêu còn trượt (06/12/2026)

Viết cho: Long, và phiên chạy job kế tiếp. Long 06/12: «brain storm các idea đi, bằng mọi giá phải đạt req và sạch, ổn định». **Chỉ đề xuất — chưa chạy job nào cho tài liệu này.** Mọi con số dưới đây lấy từ phép đo đã có (ghi nguồn), phần ước lượng ghi rõ là ước.

Nền: W6B2M3_DU + A2X + A1R (int8 đủ tệp), thước cuối, TB 3 nền.

## 0. Còn trượt gì, và thiếu bao nhiêu

| chỉ tiêu | hiện | cần | thiếu thực chất |
|---|---|---|---|
| 7b vi (F1 xoá) | 0,474 | 0,65 | bắt 164 / 502 mối (0,33) → cần ≈ 276 (0,55) với ≤ ~70 dòng xoá sai |
| Req 10 phần P4, en | 0,756 (DU, đo 06/12) | 0,78 | +0,024 — chủ yếu là mối xoá en bỏ sót (10x en 0,612) |
| Req 10 phần P4, vi | 0,591 (DU, đo 06/12) | 0,78 | cả bắt ghép (10g 0,731) lẫn bắt xoá (10x 0,345) |
| Req 10 hệ thống | vi 0,534 / en 0,712 (DU, đo 06/12) | 0,78 | vi: phần P4 phải ≈ 0,95 ⇒ P4 không tự kéo được (#446) |

338 mối xoá vi đang sót gồm: 97 mối «kỹ» (che giấu + mã hoá lại; bắt 11 %), 241 mối không kỹ. Theo trục fade: mối fade ≥ 20 ms chiếm 40 % số mối, chỉ bắt 13 %.

Ba thứ đang chặn 7b vi, mỗi thứ một nhóm ý tưởng:

1. **Thiếu bằng chứng tại mối** (điểm dưới ngưỡng) → nhóm A, C.
2. **Ngưỡng bị ghim bởi vài tệp «thật» có vết cắt thật** → nhóm B.
3. **Hạ ngưỡng thì dòng xoá sai ở mép đoạn ghép tăng theo** (33 / 42 dòng sai vi; #446, BAO_LS) → nhóm A4, D.

## A. Làm cho lưới codec dùng được — đòn bẩy duy nhất đã đo ra lãi lớn

Đã đo: MULCQG trên DU đưa 7b vi 0,474 → 0,534, 7a vi −0,001 (#484); bộ thực tế bắt xoá vi 128 → 161, 6 ô tăng / 0 giảm (#489). Bị chặn bởi RTF (2,5–6,4 CPU) và catlang_B (+4 tệp thật).

### A1. MDCT trượt bằng cộng dồn — gỡ RTF (kỹ thuật, không đổi kết quả)

- Hiện `luoi.py` / `luoi_nhanh.py` tính MDCT lại ở MỌI độ lệch (576 hoặc 1 024 lần), chiếm 96–99 % thời gian.
- Cửa sổ sin nhân với hàm cos của MDCT = tổng hai hàm mũ phức. Vì vậy hệ số MDCT ở mọi độ lệch = hiệu hai giá trị của MỘT mảng cộng dồn `cumsum(x · e^{−jωn})` cho mỗi bin. Chi phí thành O(số mẫu × số bin), không còn nhân với số độ lệch.
- Ước: ~100 bin (3–7,5 kHz) × 4 giả thuyết, chỉ trong cửa sổ ±0,5 s quanh ứng viên (12 % âm) ⇒ RTF ≈ 0,01–0,03 một luồng. Dùng float64 và cộng dồn theo khối để không trôi số.
- Cổng đặt trước: (i) quyết định trùng `luoi_nhanh.py` trên 79 / 79 ứng viên kiểm (0 lật); (ii) RTF phần thêm ≤ 0,03 một luồng trên tệp 302 s. CPU, không GPU.

### A2. Cổng «trong lời» — gỡ catlang_B một cách có cơ chế

- Cơ chế đã biết (#484): tệp thật catlang_B là bản «rút lặng» — bị cắt SAU giải mã, trong khoảng lặng. Lưới bắt đúng một lần cắt mà nhãn coi là lành.
- Mối xoá của bộ đo gần như luôn nằm trong lời (chỉ 2 / 502 mối vi ở khoảng lặng, đo 18/11).
- Luật: chỉ cộng bằng chứng lưới khi hai phía chỗ cắt (±60 ms) đều là lời; chỗ cắt nằm trọn trong lặng thì không cộng (sản phẩm có thể báo riêng «cắt trong khoảng lặng», loại nhẹ).
- **Sạch:** chọn ngưỡng lời / lặng trên `p4_hoc_am_mien` (tập HỌC, cùng cơ chế rút lặng), không nhìn catlang_B; đặt trước; chấm bộ thực tế đúng một lần.
- Cổng: #480 6b (không bộ nào +3 tệp thật), xoá vi gộp bộ thực tế giữ ≥ +25 so nền, natvi 7b vi không tụt quá 0,005 so MULCQG.

### A3. Lưới AAC làm cho đúng — phần vox đang gần như bỏ trắng

- Đo (`DINH_GIA_LUOI.md`): nguồn celeb (MP3) 243 mối không kỹ, hệ thống ∪ lưới = 0,75; nguồn vox (AAC) 150 mối không kỹ, hệ thống bắt 52, lưới chỉ thêm 10 (0,41).
- Mã hiện tại chỉ dùng cửa sổ sin cho mọi giả thuyết. AAC thường dùng cửa sổ KBD và chuyển sang khối ngắn (8 × 128) ở chỗ có tiếng bật. Hai thứ này sinh «đổi pha giả» trên tệp thật (vox en p99 6,88), đẩy ngưỡng lên.
- Việc: thêm giả thuyết KBD; vùng khối ngắn coi là «không có dữ liệu» thay vì «nhảy pha».
- Định giá trước (CPU, chỉ tệp thật + mối tự tạo trên tệp thật): z đổi pha giả p99 của tệp thật vox phải xuống < 5; nếu không thì đóng.
- Ước nếu vox đạt mức celeb: +30…45 mối vi ⇒ 7b vi +0,03…0,05. Cũng là cửa cho en (voxpopuli là AAC): Req 10 phần P4 en chỉ thiếu ≈ 0,02.

### A4. Lưới có kiểu — cộng cho cả cột GHÉP

- Một mối xoá = MỘT bước nhảy pha, hai bên cùng lưới. Một đoạn ghép = HAI bước nhảy kẹp một đoạn có lưới khác hoặc không có lưới.
- Hiện `--bo_ghep` chỉ dùng cột ghép để CHẶN cộng vào cột xoá. Chưa bao giờ dùng lưới để CỘNG cho cột ghép, dù lưới bắt ghep_thay 0,50, ghep_chen 0,48 (không kỹ).
- Định giá trước (CPU, cache z có sẵn): đếm thao tác ghép vi đang sót có hai bước nhảy kẹp đúng đoạn. Cổng: ≥ +30 thao tác ghép vi ở cùng số tệp thật bị báo.
- Nhắm 10g vi 0,731 và biên 7a vi; đồng thời cho loại dòng đúng hơn ở mép đoạn ghép (chặn thứ 3).

## B. Hạ ngưỡng một cách sạch — tệp «thật» mang vết cắt từ nguồn

- Đo 24/11 (BAO_LS): các tệp thật vi đứng đầu cột xoá là `nguyen_ban_0412` (khe gần lặng 60 ms giữa lời), `0064` (cắt cứng), `0247` (lời đang to tắt trong 1 mẫu). Đây là vết cắt vật lý có sẵn trong nguồn (video đã qua biên tập), không phải lỗi mô hình.
- Ngân sách 0,5 % = tệp thật hạng 3. Chỉ cần ≥ 3 tệp kiểu này là ngưỡng bị ghim ở mức «một vết cắt thật» ⇒ chỉ bắt được mối xoá lộ hơn một vết cắt thật.
- Giá trị (cột chấm dày, đo 24/11): số tệp thật được phép vượt 3 → 5 → 8 thì tỉ lệ bắt 0,42 → 0,49 → 0,54.
- Tiền lệ: P0 đã chuyển 100 tệp `nen_cuc_bo_ky` (quyết định 21) và bỏ VSS (quyết định 22) theo đúng lập luận này.
- **Đề nghị P0 soát mù:** P4 gửi ~40 tệp trộn (tệp thật đầu bảng + tệp thật ngẫu nhiên + tệp sửa làm mồi), không kèm điểm; P0 nghe / xem sóng và phán. Tệp được xác nhận có vết cắt nguồn thì ra khỏi tập đặt ngưỡng. P4 không tự loại tệp nào.
- Một mình B chỉ cho 7b vi +0,03…0,05 (dòng sai ở mép ghép tăng theo), nhưng nó nhân với A và C.
- Cần Long quyết gửi thư. Danh sách nghe 24 tệp đã có: `experts/P4/dem/N1124_DANH_SACH_NGHE.md`.

## C. Tín hiệu mới cho nhóm fade ≥ 20 ms (40 % mối, bắt 13 %)

### C1. Thành viên dạng sóng độ phân giải cao (ý B2 ngày 26/11, chưa từng chạy)

- B1 (27/11) thêm 7 560 mẫu dương đúng nhóm này mà 7b vi +0,000. Cách đọc: mô hình hiện có không NHÌN thấy bằng chứng — w2v-BERT nhận fbank bước 20 ms, vùng fade 20–50 ms chỉ dài 1–2 khung, pha và cấu trúc chu kỳ thanh môn đã mất.
- Bằng chứng vật lý ở thang 1–2 ms: trong crossfade có hai tín hiệu lời chồng nhau (hai cao độ cùng lúc); ở kiểu fade-out / fade-in chuỗi xung thanh môn bị đứt pha.
- Việc: CNN nhỏ trên sóng thô (hoặc phổ bước 1–2 ms) trong ±150 ms quanh ứng viên; học trên bảng B1 có sẵn (`cache/n1126_b1/tam_b1.pkl` + `wav/`, có sinh đôi chưa cắt làm âm); fold theo người; vào chồng H6 như thành viên mới.
- Cổng bước 0 đặt trước (1 fold, ≈ 2 GPU-h): AUC riêng nhóm fade ≥ 20 ms ≥ 0,93, HOẶC chồng thêm bắt ≥ +40 mối vi ở 0,5 %. Trượt ⇒ đóng, và kết luận «nhóm fade không còn bằng chứng âm học» thành lập luận gửi P0.
- Xác suất qua: thấp (ước 1 / 4). Nếu qua: +0,04…0,08.

### C2. Ngữ điệu (4b của #446, chưa định giá)

Nhảy F0 / mất độ dốc ngữ điệu qua mối, dùng để xếp lại đỉnh. Kỳ vọng thấp vì tiếng Việt có thanh. Chỉ đáng một phép định giá CPU (`f0_tho.py` có sẵn); cổng như #446: +≥ 40 mối ở cùng ngân sách.

## D. Gộp và ổn định

- **D1. Chồng H6 học lại với mục tiêu đúng thước:** thêm z lưới (4 giả thuyết) + cột ghép lân cận làm đặc trưng; mất mát pAUC một phía ở mức tệp (âm = đỉnh cao nhất của từng tệp thật — đúng đại lượng đặt ngưỡng), lồng theo fold. Thay luật cộng λ = 1. CPU. Ước +0,01…0,02; lợi chính là bớt đổi loại dòng.
- **D2. Bỏ bão hoà fp16 ở cột xoá en:** 42–52 % mối en có điểm đúng 1,0, hoà ngay ngưỡng (đo 20/11). Chấm ở logit fp32 (`h6ft8.py --nen k` có sẵn). 7b en đang dư 0,027 trong khi thước lắc ±0,05–0,09 ⇒ đây là ô «đạt» dễ rớt nhất.
- **D3. Một lần xác nhận trên bộ chưa đụng:** bản gộp cuối cùng chấm đúng một lần trên `p4_xacnhan_ngoai` (1 114 tệp, 382 mối), không chỉnh gì sau đó.
- Mọi cổng ghi trước khi chạy; tham số kiểu Z0 lấy theo fold từ tệp thật fold khác (như MULCQG).

## E. Thứ nằm ngoài tầm lane — nói thẳng

- **Req 10 hệ thống vi:** không ý tưởng nào ở trên chạm được; phần P4 phải ≈ 0,95 trong khi các lane khác (610 thao tác) đang 0,40. Chỉ P0 gỡ được: chấm Req 10 theo lane, hoặc các lane khác nâng phần của họ.
- **Req 10 phần P4 vi:** kể cả lạc quan (10g 0,78, 10x 0,55) vẫn ≈ 0,70 < 0,78.
- **Mối «kỹ» (97 mối sót):** mã hoá lại xoá lưới, crossfade xoá vết nối. Không có hướng trong lane; đề nghị P0 báo 7b theo bậc (bộ sinh của P0 có sẵn nhãn bậc, `report_natural.py`).

## F. Dự báo 7b vi nếu làm hết (natvi)

| bước | 7b vi | nguồn số |
|---|---|---|
| nền | 0,474 | đo |
| + A1, A2 (lưới nhanh, cổng trong lời) | ≈ 0,53 | đo trên natvi (MULCQG 0,534); A2 chưa đo |
| + A3 (AAC) | 0,55–0,58 | ước |
| + C1 (sóng thô) | 0,55–0,64 | ước, xác suất qua thấp |
| + B (P0 soát mù) | 0,58–0,69 | ước từ đường cong 24/11 |
| + D1 | +0…0,02 | ước |

Tới 0,65 cần gần như mọi thứ cùng qua: ước 1 / 3. Req 10 phần P4 en: nhiều khả năng đạt nếu A3 qua.

## G. Thứ tự đề nghị

1. A1 → A2 (CPU, 1 ngày): biến lãi đã đo thành thứ giao được.
2. A3 và A4 định giá (CPU, song song).
3. C1 bước 0 (2 GPU-h, song song) và D2.
4. Thư P0: B (soát mù) + E — Long quyết.
5. D1 → gộp → D3 xác nhận một lần.
