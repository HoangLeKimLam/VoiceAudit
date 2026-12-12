# Đề bài vòng 2: lane P4 (phát hiện GHÉP và XOÁ lời), sau khi thử 8 phương pháp vòng 1

Bạn là chuyên gia pháp chứng âm thanh và học máy tiếng nói. Ở vòng 1, bạn đã đọc đề `GUI_GEMINI_1112.md` (gửi kèm) và đề xuất 8 phương pháp (`PHAN_TICH_DE_XUAT_P4_1112.md`, gửi kèm). Tôi đã chạy bước 0 của **cả 8 phương pháp và một bản sửa (PP1b)**. Cổng là đúng nguyên văn cổng bạn đặt, khoá trước khi có số. **Cả 9 bản đều trượt.**

Tài liệu này gồm:
- kết quả đo từng phương pháp, kèm lý do trượt;
- các giả thuyết vòng 1 mà số đo đã bác;
- các sự thật mới đo được.

Hãy dùng chúng để phân tích lại rồi đề xuất vòng 2.

**Yêu cầu bắt buộc:** mọi đề xuất phải nhất quán với các số đo ở §3 và §4. Nếu một đề xuất dựa trên giả thuyết đã bị bác ở §3, hãy nói rõ vì sao giả thuyết đó vẫn đúng ở dạng khác.

## 1. Hiện trạng chỉ tiêu (thước P0, trung bình 3 nền, bản mới nhất)

Bản mới nhất là nền vi (MULCQG + LEN7V-R1) cộng thêm W45, nền en là MULCQG + LEN2. W45 gồm hai thay đổi:
- cột ghép vi bỏ thành phần G = 0;
- hậu xử lý MK1 dời mép dòng ghép theo một đầu ghép dày (G6).

| Chỉ tiêu | Cần | vi | en |
|---|---|---|---|
| 7a F1 dòng ghép | ≥ 0,80 | 0,836 ✅ | 0,881 ✅ |
| **7b F1 dòng xoá** | ≥ 0,65 | **0,569 ❌** | 0,709 ✅ |
| **Req 10 phần lane** (thao tác có mốc lệch ≤ 500 ms) | ≥ 0,78 | **0,675 ❌** | 0,815 ✅ |
| Req 11 phần lane (IoU dòng ghép) | ≥ 0,80 | 0,836 ✅ | 0,869 ✅ |
| **Req 4** (% tệp thật bị báo, toàn hệ thống) | ≤ 3 % | 2,74 % ⚠ (P(≤ 3 %) ≈ 0,69) | 2,78 % ⚠ (P 0,64) |
| **Nhóm điều kiện kênh**: tỉ lệ bắt qua kênh app so với bản gốc | ≥ ×0,6 | **mối xoá ×0,17–0,33 ❌**; mối thay Zalo ×0,54 ❌ | **mối xoá ×0,28–0,48 ❌** |
| **Bộ sửa tay** | ≥ 60 % | sửa bằng LLM: chèn 50 %, xoá 53 %; mô phỏng 29–38 % ❌ | mô phỏng 52–57 % ❌ |
| RTF CPU 4 nhân | (P0 không đặt trần cho lane) | ≈ 6,4 (tệp 302 s) | ≈ 1,9 |

**Đính chính đề vòng 1:** con số «1 749 / 2 543 tệp sửa vi không có lưới codec» **không có nguồn**. Định nghĩa lại bằng điểm lưới (max zg qua 5 giả thuyết codec < 8) chỉ ra **404 tệp natvi có thao tác P4, gồm 421 thao tác, trong đó 151 là mối xoá**.

## 2. Cách giải mã của P0 (cố định, cần hiểu đúng để đề xuất)

- **Ngưỡng:** mỗi cột (ghép, xoá) có một ngưỡng riêng cho từng fold. Ngưỡng là phân vị trên **max-theo-tệp** của các tệp thật, sao cho chỉ 0,5 % tệp thật bị báo. Với khoảng 580 tệp thật vi, ngưỡng thực chất là **điểm max của tệp thật đứng hạng khoảng 3**.
- **Hệ quả:** một đỉnh xoá chỉ được giải mã nếu nó cao hơn **gần như mọi điểm max của mọi tệp thật**, chứ không chỉ cao hơn phần lớn đỉnh trong tệp thật.
- **Sau ngưỡng:** P0 tách dòng, rồi chọn mép bằng A1R (HGB dự đoán IoU trên 24 đề cử mép).
- **LEN:** thêm dòng **sau** giải mã.

## 3. Kết quả vòng 1 (đo trên OOF natvi / naten, thước P0 cuối)

| PP | Ý tưởng | Cổng (của bạn) | Số đo | Lý do trượt |
|---|---|---|---|---|
| PP1 | Router (L, M, R) chuyển logit xoá ↔ ghép trước giải mã | 7b vi ≥ +0,012; Req 10 vi ≥ +0,010; tệp 01 +0 | không có tác dụng (no-op) | Cột ghép là đỉnh rộng 1 khung, nên không có đoạn nào ≥ 8 khung để router chạy |
| PP1b | Như PP1, nhưng đoạn = dòng ghép đã giải mã (MFCC 1–12, LR trong fold) | như PP1 | 7b vi **+0,0033** (tăng cả 3 nền); Req 10 vi +0,0000; tệp 01 +0 | Router dập khoảng 174 dòng xoá / nền nhưng chỉ chuyển hướng 0–5; đa số dòng bị dập là xoá đúng |
| PP2 | A1R nhắm thẳng 500 ms + SSM / copy-move | Req 10 vi ≥ +0,012; Req 11 vi tụt ≤ 0,005 | Req 10 vi −0,003; Req 11 vi −0,020 | Mục tiêu 500 ms làm mất IoU mà không thêm dòng đúng mốc |
| PP3 | LEN nội tuyến trước ngưỡng + nén đuôi cực trị | Req 4 giảm ≥ 2 tệp / nền; P ≥ 0,85 | tệp thật vi chỉ −0,7; P 0,78; **7b vi −0,031**; Req 10 en −0,048 | Phân vị 95 của logit tầng 1 trên tệp thật nằm ở sàn clip −13,82, nên nén đuôi san phẳng mọi đỉnh |
| PP4 | 24 đặc trưng DSP vi mô (LPC, pha, đuôi vang) trên mối xoá không lưới | AUC ≥ 0,76 và 7b vi ≥ +0,012 | **AUC 0,715** (lấy mẫu đối xứng); so với điểm cắt rút lặng 0,46–0,54 | Script gốc ra 0,983 vì lấy mẫu lệch: dương lấy max 5 khung, âm lấy 1 khung |
| PP5 | Thác RTF: Goertzel thay lưới, LoRA-soup, side-adapter | RTF giảm ≥ ×6; 7b vi lệch ≤ 0,004 | RTF chỉ **×1,53** (trần ×2,0 kể cả bỏ hẳn LoRA xoá) | Goertzel 16 kHz không mang tín hiệu lưới: khớp MULCQG 63 / 79, bằng đoán «không cộng», AUC 0,58. LoRA-soup ≈ 1 seed |
| PP6 | Tách «rút lặng» khỏi «xoá lời» bằng ngữ điệu / khoảng nghỉ | AUC đầu B ≥ 0,78 và 7b vi ≥ +0,012 | AUC 0,632 [0,44; 0,78] | **Chỉ 14 / 537 mối xoá vi nằm trong khoảng nghỉ** |
| PP7 | Học bất biến chuỗi VoIP (WebRTC NS/CNG, PLC, Opus) | Tỉ số giữ vết qua VoIP mô phỏng thay +0,08, xoá +0,12 | Nền: thay **1,020**, xoá 0,796 (**vi 0,45**, en 1,00) | Mối thay đã giữ vết qua VoIP mô phỏng, nên cổng +0,08 không thể đạt về nguyên lý. Chỉ mối xoá vi mất vết. Đóng, không chạy học |
| PP8 | Dư cao tần 5–7,9 kHz, nén kép | Bắt thêm ròng ≥ 15 thao tác trên tập không lưới; tệp 01 +0 | bắt ròng **0**; tệp 01 **+3** cả 3 nền | Tệp thật cũng có dư cao tần (ngưỡng q0,995 tệp thật 80,1) |

### Giả thuyết vòng 1 đã bị số đo bác

1. **«Mối xoá không lọt vào top đỉnh tầng 1 thì không bao giờ được w2v-BERT chấm»:** chỉ đúng với ⅓ số mối bị sót.
   - Trong khoảng 277 mối xoá vi bị sót, **⅓ không có đề cử tầng 1 trong ±0,5 s**.
   - **⅔ còn lại có đề cử**, và điểm LoRA w2v-BERT của chúng có trung vị **hạng 0,98 so với đề cử trên tệp thật** (một nửa vượt p98). Chúng bị chặn bởi **ngưỡng max-theo-tệp ở §2**, chứ không phải bởi tầng 1.
2. **«FP dòng xoá khoảng 200–300»:** sai. Thực đo FP dòng xoá vi khoảng **153 / nền**:
   - 66 % nằm cách mép một đoạn ghép thật ≤ 250 ms;
   - 29 % lơ lửng trong tệp 03.
3. **«Nhiều mối xoá nằm gọn trong khoảng lặng / nghỉ»:** sai. Chỉ **2 / 537** mốc xoá nằm trọn trong lặng, và 14 / 537 nằm trong nghỉ.
4. **«LEN báo lố 4–6 tệp thật, gây bất ổn Req 4»:** sai. Tệp thật vi bị báo ở 3 nền là 13 / 12 / 16, chia ra:
   - chỉ do cột ghép: 3 / 3 / 6;
   - chỉ do cột xoá trước LEN: 3 / 2 / 3;
   - **chỉ do LEN: 1 / 1 / 1**;
   - **kênh 02 của lane khác: 6 / 6 / 6** (en: LEN 3, lane khác 6–7).
5. **«1 749 tệp không lưới»:** không có nguồn (xem §1).

## 4. Sự thật mới đo được (dùng làm nền cho vòng 2)

1. **Vì sao mối xoá vi bị sót:** khoảng 277 / 537 mối bị sót.
   - ⅔ trong số đó **đã có điểm cao** (hạng 0,98 so với đề cử tệp thật) nhưng vẫn thua điểm max của khoảng 3 tệp thật mạnh nhất trong fold.
   - Đây là bài toán **tách đuôi cực trị**: một vài tệp thật có đỉnh rất cao quyết định ngưỡng cho tất cả.
2. **31–37 % mối xoá vi bắt được là nhờ lưới codec** (MULCQG / LEN), trong đó riêng LEN 12–13 %.
3. **Cross-fade > 5 ms** chiếm 52 % nhóm mối xoá bị sót, so với 28 % nhóm bắt được.
4. **Bộ chọn mép A1R chọn sai khá nhiều dòng:** 32–42 dòng / nền chọn sai trong khi trong 24 đề cử đã có đề cử trúng cả hai mép ≤ 500 ms. Trần nếu chọn đúng hết là **+0,025–0,029 Req 10 vi**.
5. **Nhầm loại ghép / xoá:** ghép → xoá 46–50 dòng, xoá → ghép 27–35 dòng.
6. **Mọi thao tác ghép trong OOF là copy-move cùng bản ghi.**
7. **Ba seed LoRA xoá** dùng chung thân và vị trí, chỉ khác đầu phi tuyến. Ngữ cảnh P0 chỉ cung cấp hs[0].
8. **Qua VoIP mô phỏng** (HPF + CNG + PLC 2 % + Opus 14 kbps): chỉ mối xoá vi mất vết (tỉ số giữ 0,45 ± 0,15). Điều này khớp với bộ điều kiện kênh thật (×0,17–0,33).
9. **Đã thử ở các vòng trước và đã đóng:**
   - chuẩn hoá nội tệp (L − λ·Q90, CFAR);
   - nâng / chia ngân sách;
   - NMS mù quanh mép ghép;
   - NMS có điều kiện chỉ áp cho vi: 7b vi +0,015, nhưng ô kênh gốc ở bộ thực tế tụt 2 tệp nên trượt;
   - hàm mất mát file-max / pAUC: số hạng top về 0 sau khoảng 200 bước.

## 5. Ràng buộc (giữ nguyên từ vòng 1)

- **Không học trên tập chỉ dùng để đánh giá:** bộ thực tế, lockbox, các bộ điều kiện kênh, bộ sửa tay, bộ xác nhận ngoài, VSS. Không đổi nhãn.
- **Không viết luật từ việc soi tập test.** Mọi cổng phải đặt trước khi có số.
- Ngân sách 0,5 % mỗi kênh và cách giải mã của P0 (§2) là cố định. Lane chỉ được đổi **hai cột điểm đầu ra** và phần hậu xử lý của mình (A1R, LEN, MK1).
- **Phần cứng:** lúc chạy là CPU 4 nhân, RAM ≤ 8 GB. Lúc học có 2 GPU dùng chung, VRAM trống 2–10 GB.
- **Cổng chung để nhận một phương pháp:**
  - tệp thật bị báo ≤ nền + 1;
  - chỉ tiêu nhắm tới tăng ≥ 0,010;
  - các chỉ tiêu khác không tụt quá 0,005;
  - ở bộ thực tế, không bộ nào thêm quá 1 tệp thật bị báo, không ô bắt nào tụt quá 1 tệp.

## 6. Bạn cần trả về

1. **Phân tích lại nguyên nhân gốc cho từng chỉ tiêu chưa đạt.** Chỉ dựa trên số ở §3–§4 và nói rõ đã sửa điểm nào của phân tích vòng 1. Với mỗi chỉ tiêu, đánh giá xem nó **có thể đạt bằng âm thanh đơn thuần trong ràng buộc §5 không**. Nếu không, hãy nêu lập luận định lượng.

2. **Tối đa 6 phương pháp mới, xếp theo kỳ vọng lãi trên chi phí.** Ưu tiên hai trần đã đo được:
   - (a) **⅔ mối xoá vi bị sót có điểm cao nhưng bị ngưỡng max-theo-tệp chặn.** Làm thế nào để đuôi cực trị của tệp thật thấp xuống mà đỉnh xoá thật không thấp theo? Đừng lặp lại chuẩn hoá nội tệp hay nén đuôi đơn thuần, vì cả hai đã chết. Nếu muốn dùng lại, hãy chỉ ra cơ chế khác.
   - (b) **Trần chọn mép A1R +0,025–0,029.**

   Mỗi phương pháp gồm:
   - tên và một câu ý tưởng;
   - cơ chế: vì sao nó tránh được lý do trượt của PP tương ứng ở §3;
   - chỉ tiêu nhắm tới và mức lãi kỳ vọng, **tính từ số ở §4** (ví dụ: bắt thêm bao nhiêu trong khoảng 185 mối có điểm cao, giá bao nhiêu tệp thật);
   - **bước 0 dưới 2 giờ**, kèm cổng qua / trượt cụ thể. Cổng phải đạt được về nguyên lý: đừng đặt cổng như PP7, đòi vượt tỉ số đã bằng 1;
   - chi phí: GPU-giờ, RTF, RAM;
   - rủi ro tăng báo nhầm tệp thật;
   - tài liệu tham khảo.

3. **Script bước 0 cho từng phương pháp.** Python 3, chỉ dùng numpy / pandas / scikit-learn / scipy / torch.
   - Đầu vào là **các bảng đã có sẵn**. Hãy khai rõ đầu vào bằng một đoạn docstring liệt kê cột cần có, tôi sẽ nối vào dữ liệu kho. Ví dụ:
     - bảng đề cử đỉnh: `file, fold, nen, lang, t, z_tang1, logit_w2v_s0..s2, mulcqg, nhan_03, la_tep_that`;
     - cột điểm khung `.npy (T,)`.
   - **Không tự sinh dữ liệu giả để báo AUC.** Lấy mẫu dương / âm phải **đối xứng**, vì PP4 từng sai đúng chỗ này.
   - Script in đúng các số trong cổng bước 0.

4. **Câu hỏi đo thêm, tối đa 5 câu.** Chỉ đo trên OOF natvi / naten, kèm lý do số đo đó sẽ đổi quyết định nào.
