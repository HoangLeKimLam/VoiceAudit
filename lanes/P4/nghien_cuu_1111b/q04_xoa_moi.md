# q04_xoa_moi: hướng KHÁC HẲN cho 7b xoá (vi 0,34 / en 0,45 → 0,65)

Agent q04, đợt n1111b, 11/11 tối. Chỉ nghiên cứu: 0 GPU, không học mạng, không chạy job. Mọi số là thăm dò CPU chạy trực tiếp (mỗi lần < 60 s, 1 luồng, `taskset 33-39 nice 19`) trên **OOF dev có sẵn** (natvi / naten, 5 fold theo người nói). Không dùng `p4_suatay_claude`, lockbox hay bộ nghe.

Mã, số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111b/q04_xoa_moi/`
- `q04b.py` → `q04b.out`: đường «tín hiệu mới phải mạnh bao nhiêu», đo trên đúng thước.
- `q04a.py`, `q04a3.py` (+ `q04a2`, `q04a4`) → `*.out`: họ ngữ cảnh trong tệp, độ lạ trong tệp, mô hình P(tệp có xoá).
- `q04c.py`, `q04c_dg.py` → `q04c.out`: họ nhịp âm tiết.

**Kết luận ngắn: KHÔNG có đường tới 0,65.**
- Đo trên đúng thước @ 0,5 %: muốn 7b vi đạt 0,65, cần một bằng chứng mới **độc lập có điều kiện** với điểm hiện có, có AUC riêng **0,94–0,95**. Lúc đó AUC ứng viên phải tăng từ 0,866 lên ≈ 0,97 (**+0,10**).
- Trong 3 đợt, họ tốt nhất từng đo (CTC tiếng Việt) chỉ cho **+0,006–0,007**, tức **≈ 1/15** mức cần.
- 4 họ mới đo đợt này (chuỗi ứng viên trong tệp, độ lạ so với mốc tự nhiên của chính người nói, P(tệp có xoá), nhịp âm tiết) đều cho **ΔAUC ≤ +0,001**.

## 1. Chẩn đoán từ số có sẵn

Nguồn: m10 §1.3, m03 §1, m04 §1.2.
- 7b bị chặn bởi recall. Ở vi: R 0,22, P 0,75–0,81.
- Mốc xoá vi chia ba nhóm:
  - **55 %** có ứng viên nhưng chấm thấp hơn đỉnh giả lớn nhất của tệp thật;
  - **23 %** không có ứng viên đúng loại;
  - 22 % bắt được.
- O1 (verify hoàn hảo trên tập ứng viên hiện có) đạt 0,87. Như vậy lỗ nằm ở **thứ hạng của ứng viên đúng so với max tệp thật**, không ở điểm vận hành.
- Theo m03, kể cả bắt hết mọi mối cắt cứng / fade 5 ms thì 7b vi chỉ ≈ 0,61. Phải nâng được nhóm crossfade ≥ 20 ms, mà ở nhóm này mọi họ tín hiệu cục bộ đã đo đều ≈ 0,5.

## 2. Phép đo chính: tín hiệu mới phải mạnh bao nhiêu (`q04b.py`)

**Cách làm:**
- Lớp `Danh` của k10, đúng đường `bao_3_dong` (b) / (b1), gọi qua `m10.py`.
- Tái lập nền ở d = 0: vft4v 7b vi 0,356, en 0,383, vu oan 6/570. Khớp CHINH_THUC_NS005.
- Mỗi khối ứng viên cột xoá (trên mọi tệp, kể cả tệp thật) nhận thêm một tín hiệu giả z ~ N(d·y, 1). Ở đây y = 1 khi khối cách mốc xoá ≤ 0,75 s.
- Gộp theo Bayes tối ưu: logit′ = logit + d·z − d²/2. AUC riêng của tín hiệu là Φ(d/√2). Cột ghép giữ nguyên.
- Đây là **trần lạc quan** cho mọi «họ tín hiệu mới»: độc lập hoàn toàn, mạnh đều ở mọi ô (kể cả crossfade), và không cứu được mốc chưa đề cử.

| d (AUC riêng) | AUC ứng viên (vi + en) | 7b vi @ 0,5 % s0 / s1 / s2 | 7b en s0 / s1 / s2 | Req 10 xoá vi (s0) | vu oan vi (b) s0 / s1 / s2 |
|---|---|---|---|---|---|
| 0 (nền) | 0,866 | 0,356 / 0,310 / 0,364 | 0,383 / 0,467 / 0,508 | 0,233 | 6 / 8 / 8 |
| 0,35 (0,60) | +0,007 | 0,367 / 0,351 / 0,383 | 0,441 / 0,481 / 0,483 | 0,243 | 6 / 8 / 8 |
| 0,70 (0,69) | +0,023 | 0,399 / 0,374 / 0,396 | 0,497 / 0,497 / 0,499 | 0,269 | 7 / 8 / 10 |
| 1,0 (0,76) | +0,041 | 0,441 / — / — | 0,570 | 0,305 | 8 |
| 1,5 (0,86) | +0,073 | 0,527 / 0,470 / 0,505 | **0,640 / 0,636** / 0,605 | 0,382 | 9 / 8 / 9 |
| 2,0 (0,92) | +0,099 | 0,618 / 0,599 / 0,580 | 0,755 / 0,721 / 0,730 | 0,478 | 9 / 9 / 10 |
| 2,5 (0,96) | +0,117 | **0,703 / 0,689 / 0,679** | 0,803 / 0,803 / 0,809 | 0,580 | 9 / 9 / 10 |

**Nội suy ngưỡng đạt:**
- **7b vi = 0,65:** d\* = 2,19 / 2,28 / 2,35, tức AUC riêng **0,94 / 0,95 / 0,95** và ΔAUC ứng viên ≈ **+0,10–0,11**.
- **7b en = 0,65:** d\* = 1,54 / 1,58 / 1,68, tức AUC riêng **0,86–0,88** và ΔAUC ≈ +0,075.
- **Req 10 xoá vi ≥ 0,78:** không đạt kể cả ở d = 2,5 (0,58). Khớp m10: trần O1 là 0,77–0,78.

**Đặt các họ đã đo lên đường này** (ΔAUC LR s → s + họ, vi, OOF, bootstrap theo người):

| họ | ΔAUC | tương đương d | 7b vi dự kiến |
|---|---|---|---|
| m03 CTC vi (NC, chỉ đo) | +0,0067 | ≈ 0,35 | +0,00…+0,04 |
| m03 đầu CTC tự học (#176) | +0,0058 | ≈ 0,3 | như trên |
| k05 whisper L4 / A + C (m03) | −0,001…+0,000 | 0 | 0 |
| **q04 (đợt này, §3)** | −0,003…+0,001 | 0 | 0 |
| **cần** | **≥ +0,10** | ≈ 2,2–2,35 | 0,65 |

Đọc bảng:
- Họ tốt nhất mới bằng khoảng **6 %** lượng thông tin cần.
- Bước d 0,35 khớp đúng tầm lãi của CTC. Vì vậy đường cong này là thước đổi ΔAUC ↔ Δ7b dùng được.

## 3. Bốn họ «khác hẳn» đo ở mức ứng viên / tệp (đợt này)

**Tập đo:**
- Tập ứng viên xoá của m03 (`bang.pkl`), nền ft4v / ft4vs1:
  - vi: 805 / 830 ứng viên (376 / 382 dương, 429 / 448 âm tệp thật, bỏ VSS);
  - en: 808 / 807.
- s = cột xoá vft4v tại ứng viên.
- So LR [logit s] với [logit s + họ], OOF theo fold, bootstrap 200 lần theo người nói.
- Proxy đuôi: TPR ở phân vị 99,5 % / 98 % max tệp thật.

| họ | cơ chế thử | AUC riêng tốt nhất | ΔAUC (P > 0) vi s0 / vi s1 / en s0 / en s1 | Δ dải cao | TPR@0,5 % vi s0 |
|---|---|---|---|---|---|
| **SEQ: chuỗi ứng viên trong tệp** (hạng, khoảng logit tới ứng viên mạnh nhì, số ứng viên > 0,1, TB logit tệp) | Mối xoá là đỉnh đơn độc; đỉnh giả trên tệp thật đi thành cụm | gap2 0,79, TB tệp 0,85 (vì tương quan với s) | −0,002 (0,17) / +0,000 (0,61) / −0,002 (0,01) / −0,000 (0,34) | −0,003 / +0,007 / −0,006 / −0,003 | 0,301 → 0,303 |
| **NOV: độ lạ trong tệp** (khoảng cách vec-tơ 30 đặc trưng wav tới các mốc tự nhiên khác của CHÍNH tệp; dạng tự giám sát một lớp trên lời thật) | Người nói có kiểu ngừng riêng; mối sửa thì lạc kiểu | 0,55 vi; **< 0,5 en** (0,39–0,45) | −0,003 (0,04) / −0,000 / −0,001 / +0,000 | ≤ 0 | 0,301 → 0,269 |
| **P(tệp có xoá)**: LR mức tệp trên ứng viên mạnh nhất + SEQ (bản sạch `q04a3`: âm = max tệp thật, dương = ứng viên đúng mạnh nhất) | Gom bằng chứng cả tệp, thước là max tệp | — | TPR@0,5 % tệp: vi 0,306 → 0,220–0,252; en 0,274 → 0,248–0,260; vi s1 0,163 → 0,144–0,157 | | **giảm** ở mọi biến thể |
| **NHỊP: nhịp âm tiết** (IOI qua mối / trung vị cửa sổ ±2 s, độ dài âm tiết kề trái / phải, tốc độ âm tiết trái / phải, chênh mức nhân) | Xoá ở ranh giới âm tiết làm lệch nhịp | 0,55 vi; en IOI 0,37 (đảo dấu: IOI qua mối **ngắn** hơn) | −0,002 (0,22) / — / +0,001 (0,68) / — | −0,002 / +0,000 | 0,301 → 0,309; @2 % 0,351 → 0,324 |

**Bẫy đã gỡ:**
- Bản đầu của mô hình mức tệp (`q04a2`) cho vi +0,05 TPR@0,5 % (P 0,84 / 0,98).
- `q04a4` tách ra: lãi này chỉ đến từ cột **hạng**.
- Lý do là cách chọn mẫu: ở tệp sửa chỉ giữ ứng viên dương, nên «hạng > 0» chỉ xuất hiện ở tệp sửa. Đó là rò nhãn, không phải tín hiệu.
- Bản sạch (`q04a3`) âm ở mọi ô.

**Đọc kết quả:**
- Mọi thông tin «ngữ cảnh tệp» đã nằm trong HGB: `col.max`, `ratio`, `zsc`, `T` (44 cột verify), và trong chính thước max-tệp.
- Độ lạ so với mốc tự nhiên của người nói không tách được. Ở en nó còn ngược dấu, vì mối xoá nằm đúng chỗ ngừng tự nhiên (h09, m04).
- Nhịp âm tiết lặp lại kết cục của «ngôn điệu / nhịp» đã đóng 2 lần (#22). Lần này đóng ở mức âm tiết.

## 4. Ý tưởng, xếp hạng

| # | ý | kết luận |
|---|---|---|
| 1 | **Dùng §2 làm cổng sàng lọc cho MỌI đề xuất xoá** (gồm q03 thành viên khác nền, m04): thay z giả bằng logit OOF thật của họ mới trong `q04b.py`, rồi đọc thẳng Δ7b trên đúng thước, 3 seed, 20 s mỗi seed | **nên làm** (không lãi điểm; chặn đốt GPU) |
| 2 | SEQ, NOV, P(tệp có xoá), NHỊP | **đóng** (§3) |
| 3 | Tự giám sát trên lời thật kiểu dự đoán / tương phản (học «liền mạch» trên lời thật, cắt ngẫu nhiên lúc học) | **thấp**: cơ chế trùng FT-4v (học cắt tổng hợp) và trùng «bất ngờ» h10 / Ridge đã đóng; NOV (§3) là bản một lớp trong tệp, null |
| 4 | Thành viên khác nền có tinh chỉnh cho kênh xoá | thuộc q03. Theo §2, nó phải cho ΔAUC ứng viên ≥ +0,10 **sau khi** gộp. m01 A1 ở kênh ghép mới tương đương lift ≈ 0,15, trong khi kênh xoá cần lift 0,46–0,50 (m10) |

## 5. Khác gì các hướng đã đóng
- **§2** là phép đo trần kiểu mới. m10 «lift f» cứu ngẫu nhiên một phần mốc đúng và giữ nguyên đuôi. §2 cho **cùng một tín hiệu đi qua cả tệp thật**, nên đuôi cũng dịch, đúng như mọi tín hiệu thật. Nhờ đó §2 đổi trực tiếp ΔAUC ứng viên ra Δ7b @ 0,5 %.
- **SEQ** khác «tự chuẩn hoá theo nền tệp» (09/11 §4): không trừ nền khỏi điểm, mà học tổ hợp. Khác h02 V4 «cặp trong tệp» (trọng số mất mát): ở đây là đặc trưng.
- **NOV** khác h10 / Ridge bất ngờ: không dự đoán khung từ ngữ cảnh, mà so mốc với **các mốc tự nhiên khác của chính tệp**.
- **NHỊP** khác #22 (F0 reset, cường độ, chuỗi nói, formant) và h02 (độ dài ngừng, kéo dài cuối ngữ đoạn): đo IOI và độ dài **âm tiết** qua mối.

## 6. Ước lượng, xác suất đạt P0

| chỉ tiêu | hiện tại (TB 3 seed @ 0,5 %) | cần (§2) | tốt nhất từng đo | P(đạt) |
|---|---|---|---|---|
| 7b vi ≥ 0,65 | 0,343 | tín hiệu độc lập AUC 0,94–0,95 (ΔAUC +0,10) | +0,007 | **< 2 %** |
| 7b en ≥ 0,65 | 0,453 | AUC 0,86–0,88 (ΔAUC +0,075) | en +0,004 (CTC tự học) | **≈ 5 %** |
| Req 10 xoá vi / en ≥ 0,78 | 0,22 / 0,32 | không đạt kể cả d = 2,5 (vi 0,58 / en 0,72) | | **≈ 0 % / < 2 %** |

Căn cứ:
- Đường §2 nằm ở 3 seed, và là trần lạc quan.
- Từ t5 (09/11) đến nay, hơn 21 hướng xoá đã đóng: 17 hướng theo m10, cộng m03 CTC, m04 pilot và 4 họ của khoá này.
- Bước lớn nhất cả dự án mới ≈ d 0,5–1 ở kênh ghép.

## 7. Chi phí
- Khoá này: 0 GPU, CPU ≈ 6 phút.
- Cổng §4.1 cho một đề xuất mới: ≈ 1 phút CPU / 3 seed, sau khi đã có OOF điểm ứng viên của họ mới. RTF +0.

## 8. Cổng đo đặt trước (cho mọi đề xuất xoá về sau)

Đưa logit OOF của họ mới vào `q04b.py`: thay `d*z − d²/2` bằng `β·(logit_mới − c)`, với β, c học OOF theo fold trên tập ứng viên m03. Tiếp tục GPU khi **đủ cả 4 điều kiện**:
1. Δ7b vi (b) @ 0,5 % ≥ +0,08 TB 3 seed, tương đương d ≈ 1 (lãi nhỏ hơn không có đường tới 0,65).
2. Dương ở 3/3 seed và ở ≥ 4/5 điểm của dải 0,2–2 %.
3. Vu oan (b) tăng ≤ 1 tệp mỗi seed.
4. ΔAUC ứng viên ≥ +0,04, với P > 0,95 (bootstrap theo người).

Không đủ thì dừng, không cần chấm.

## 9. Rủi ro / giới hạn
- **§2 giả định Gauss, độc lập có điều kiện, và gộp tối ưu.** Thực tế kém hơn, nên d\* thật còn cao hơn. Kết luận «không có đường» vì thế càng chắc.
- **§2 không cứu được 23 % mốc vi chưa đề cử.** Một họ vừa đề cử vừa chấm thì có thể lợi hơn. Nhưng h01 đã đo: ở những mốc đó, cả 8 nguồn có bằng chứng ≈ 0.
- **Proxy đuôi ở §3** dựa trên ≈ 270 tệp thật có ứng viên. TPR@0,5 % rất nhiễu (≈ 1–2 tệp). Kết luận dựa trên ΔAUC kèm bootstrap và trên §2, không dựa trên proxy đuôi.
- **Mọi số đều là natvi / naten**, cùng bộ sinh (mối trong lời 67–80 %). Với xoá kiểu người (cắt trong lặng), m04 / h09 cho thấy tín hiệu còn yếu hơn.

## 10. Kết luận
- **Không có hướng nào trong tầm** (mọi họ tín hiệu cục bộ, ngữ cảnh tệp, nhịp, tự giám sát một lớp, mô hình tệp) **đưa 7b tới 0,65**.
- Bằng số:
  - cần bằng chứng độc lập có AUC 0,94–0,95 (vi) / 0,86–0,88 (en);
  - họ tốt nhất từng đo ≈ 0,6 (ΔAUC +0,007);
  - Req 10 xoá không đạt kể cả ở AUC 0,96.
- **Đề xuất:**
  1. Đưa bảng §2 và §6 vào bằng chứng gửi P0, cùng với m10 O1.
  2. Dùng `q04b.py` làm cổng 1 phút cho q03 / m04 trước khi tốn GPU.
  3. Không mở thêm họ tín hiệu xoá trong khung hiện tại.
- Xếp hạng: ý 1 **nên làm** (cổng); ý 2 **đóng**; ý 3 **thấp**.
