# Đề bài phân tích nguyên nhân và đề xuất phương pháp: lane P4 (phát hiện GHÉP và XOÁ lời trong tệp ghi âm)

Bạn là chuyên gia pháp chứng âm thanh (audio forensics) và học máy tiếng nói. Hãy đọc toàn bộ đề bài, tìm **nguyên nhân gốc** khiến các chỉ tiêu dưới đây không đạt, rồi đề xuất **phương pháp cụ thể, kiểm được**.

Đừng đề xuất lại những hướng đã đóng ở §5, trừ khi bạn chỉ ra được vì sao lần thử trước sai cách và lần này khác ở điểm nào. Tôi sẽ chạy thử từng phương pháp với cổng đặt trước khi có số.

## 1. Bài toán

- **Đầu vào:** tệp wav 16 kHz mono, tiếng Việt (vi) hoặc tiếng Anh (en), dài từ vài giây tới khoảng 5 phút. Tệp có thể đã qua codec (MP3, AAC, AMR, Opus), qua app gọi (Zalo, WhatsApp, VoLTE, gọi rồi ghi lại), có vang, có ồn.
- **Nhãn tệp:**
  - 01 = thật;
  - 02 = sửa bởi lane khác (lồng tiếng, khử ồn, đổi giọng, …);
  - 03 = có thao tác của lane này.
- **Thao tác của lane này:**
  - **ghép**: chèn hoặc thay một đoạn lời thật, lấy từ chỗ khác hay tệp khác;
  - **xoá**: cắt bỏ một đoạn lời rồi nối hai phía lại.
- **Đầu ra của lane:** hai cột điểm theo khung 20 ms, `ghep` (T,) và `xoa` (T,). Hệ thống chung (P0) giải mã hai cột thành các dòng (thời điểm bắt đầu, kết thúc, loại) bằng ngưỡng phân vị trên tệp thật.
- **Ngân sách cố định:** mỗi kênh chỉ được báo nhầm 0,5 % số tệp thật.
- **Dữ liệu:**
  - vi: 581 tệp thật và 2 599 tệp sửa; trong 2 543 tệp sửa vi có thao tác, khoảng 1 387 thao tác thuộc lane này trên mỗi nền.
  - en: 679 tệp thật và 3 131 tệp sửa.
  - Chấm OOF 5 fold. Kết quả là trung bình 3 nền (3 seed của đầu nền), bootstrap theo tệp 500 lần.
  - Ngoài ra có «bộ thực tế» gồm 24 bộ ghi âm ngoài đời (khoảng 1 590 tệp thật vi, 1 078 tệp thật en, cùng các tệp sửa qua kênh app, tệp dài và bộ sửa tay).

## 2. Chỉ tiêu (do P0 đặt, không đổi được) và hiện trạng

| Chỉ tiêu | Cần | vi | en |
|---|---|---|---|
| 7a F1 dòng ghép | ≥ 0,80 | 0,830 ✅ | 0,881 ✅ |
| **7b F1 dòng xoá** | ≥ 0,65 | **0,569 ❌** | 0,709 ✅ |
| **Req 10 phần lane** (tỉ lệ thao tác ghép + xoá có mốc lệch ≤ 500 ms) | ≥ 0,78 | **0,661 ❌** (0,675 với bản mới nhất) | 0,815 ✅ |
| Req 11 phần lane (IoU dòng ghép) | ≥ 0,80 | 0,827 ✅ | 0,869 ✅ |
| **Req 4** (% tệp thật bị báo, toàn hệ thống) | ≤ 3 % | 2,68 % ⚠ (1 nền 3,14 %; P(≤ 3 %) = 0,69) | 2,78 % ⚠ (P = 0,64) |
| **Nhóm điều kiện kênh**: tỉ lệ bắt qua kênh app so với bản gốc | ≥ ×0,6 | **mối xoá ×0,17–0,33 ❌**; mối thay Zalo ×0,54 ❌ | **mối xoá ×0,28–0,48 ❌** |
| **Bộ sửa tay** | ≥ 60 % | sửa bởi LLM: chèn 50 %, xoá 53 % ❌; mô phỏng 29–38 % ❌ | mô phỏng 52–57 % ❌ |
| **RTF trên CPU** (ngân sách của lane) | ≈ 0,06 | **≈ 1,9–3,0 ❌** | **≈ 1,8–1,9 ❌** |

Ghi chú về Req 4: khoảng một nửa số tệp thật bị báo là do kênh 02 của lane khác (vi 6, en 7 tệp mỗi nền), nằm ngoài tầm lane này.

## 3. Hệ thống hiện tại

**Cột ghép:**
- Nền P0: đầu FT-4v (LoRA r16 trên XLS-R 12 tầng), sau đó là bộ xác nhận HGB với 44 đặc trưng hai phía.
- Gộp muộn tại đỉnh: tiếng Việt dùng Zipformer (3 seed, có mẫu âm «tiếng động đột ngột») cộng whisper-small; tiếng Anh dùng whisper.
- Cộng thêm LoRA w2v-BERT 2.0 tầng 13–18, chấm trên đoạn 3 s quanh đỉnh, học có tăng cường vang, ồn và codec.
- MEPD: đầu nhỏ đoán mép còn lại của dòng ghép.

**Cột xoá:**
- Trung bình z của ba đầu xoá theo tầng (XLS-R, Zipformer).
- Cộng trung bình logit 3 seed LoRA w2v-BERT 2.0, chấm trên đoạn 6 s quanh đỉnh, có mẫu âm khó (bản «rút lặng» lành tính, hội thoại ngoài miền).

**Lưới khung codec** (tính toán tín hiệu, không dùng mô hình học):
- MULCQG (chỉ vi, cột xoá): tại đỉnh xoá, đo «đổi pha» lưới MDCT của 4 giả thuyết codec (MP3 khối 576, AAC khối 1024, 44,1 / 48 kHz). Nếu cao hơn ngưỡng p99 của tệp thật thì cộng vào logit.
- LEN: Viterbi tìm điểm lưới codec bị đổi trên cả tệp, thêm dòng sau giải mã.

**Giải mã:** đặt ngưỡng phân vị trên tệp thật theo fold, tách dòng xoá, rồi dùng bộ chọn mép A1R (HGB dự đoán IoU trong khoảng 24 đề cử mép).

## 4. Những gì đã biết về nguyên nhân (đã đo)

1. **7b vi chạm trần theo recall, không theo ngưỡng.** Nâng ngân sách báo nhầm từ 0,5 % lên 2 % chỉ đưa 7b vi từ 0,569 lên 0,579. Các mối xoá bị bỏ sót gần như không tạo ra đỉnh nào.
2. **Phân rã Req 10 vi trên 1 387 thao tác mỗi nền:** bỏ sót hẳn 330, đúng chỗ nhưng sai loại 80, mép lệch quá 500 ms 60. Nếu sửa hoàn hảo «mép kia» của dòng ghép thì trần chỉ thêm +0,039.
3. **1 749 / 2 543 tệp sửa vi không có lưới codec để dò** (tệp gốc không qua nén khối, hoặc nén lại sau khi sửa). Tín hiệu nội dung lời (mô hình ngôn ngữ, văn bản) cho mối xoá chỉ đạt AUC 0,65–0,70.
4. **Mối xoá đi qua kênh app gần như mất hết dấu vết.** Codec thoại và tách kênh xoá vết nối ngắn, và lưới codec gốc cũng không còn.
5. **Dòng xoá sai thường nằm ở mép đoạn ghép.** Lưới thấy đúng «có cắt» ở hai mép đoạn ghép nhưng lại quy thành xoá. Nếu bỏ mù các dòng xoá gần mép ghép thì số dòng đúng bị bỏ ngang với số dòng sai.
6. **Bản «rút lặng»** (cắt khoảng lặng sau khi giải mã, nhãn 01 = thật) làm lưới nhảy pha y như mối xoá. Đây là lỗi cấu trúc của mọi bộ dò dựa trên gián đoạn.
7. **Ngưỡng do tệp thật có điểm cao nhất của mỗi kênh quyết định** (ngưỡng ≈ tệp thật hạng 3). Sàn nhiễu của thước khoảng ±0,03–0,05 với cột xoá.
8. **RTF:** riêng LoRA xoá w2v-BERT tốn khoảng 1,3 CPU-RTF, FT-4v ghép fp32 0,54, Zipformer + whisper 0,74, lưới khoảng 0,4. Thân XLS-R của P0 đã tốn 0,32.

## 5. Hướng đã thử và đã đóng (kèm số)

| Hướng | Kết quả |
|---|---|
| Nâng hoặc chia lại ngân sách báo nhầm giữa hai cột | 7b vi đi ngang 0,569–0,579; đóng |
| Bỏ mù dòng xoá sát mép ghép (NMS liên kênh) | 7b vi 0,564–0,573; đóng |
| NMS có điều kiện theo bộ phân loại loại thao tác, chỉ áp cho vi | 7b vi 0,5843 nhưng ô kênh gốc tụt 2 tệp ở bộ thực tế; trượt |
| Đầu 3 lớp (thật / mép ghép / mối xoá) | định giá chết |
| Gộp cộng log-odds nhiều nguồn; chuẩn hoá nội tệp (L − λ·Q90, CFAR) | F1 cột tụt, vu oan tăng; đóng |
| Hàm mất mát file-max / pAUC cho LoRA xoá và LoRA ghép | bước 0 chỉ thêm +3 và +6 tệp bắt (cần +10); số hạng top về 0 sau khoảng 200 bước |
| Mạng chuỗi theo âm tiết trên ranh giới CTC của ASR | bắt mới 4 (cần ≥ 40), báo nhầm +3; 7b vi giảm |
| Tăng cường vang trước khi sửa | 7b vi +0,006 (dưới sàn nhiễu) |
| Mô hình ngôn ngữ / văn bản cho mối xoá | AUC 0,65–0,70; định giá chết |
| GLR / CUSUM tìm mép kia | trần +0,039 |
| PhoWhisper thay whisper-small | yếu hơn |
| H1 FT-4v theo cửa sổ; int8 theo kênh; SmoothQuant | int8 lệch quá cổng; SmoothQuant chỉ bớt 7 % lệch |
| Ngưỡng Gumbel theo số khung hữu hiệu | tệp ngắn ghim ngưỡng; đóng |
| Dải 8 kHz, lặng số, hấp thụ dòng | đóng |
| Chưng cất w2v-BERT về mô hình nhỏ | chỉ định giá: 60–120 GPU-giờ, lãi trần 0,35–0,6 RTF, rủi ro mất 7b cao |

## 6. Ràng buộc

- **Không học trên tập chỉ dùng để đánh giá:** bộ thực tế, lockbox, các bộ điều kiện kênh, bộ sửa tay, bộ xác nhận ngoài. Không đổi nhãn.
- **Không viết luật từ việc soi tập test.** Mọi cổng phải đặt trước khi có số.
- Ngân sách 0,5 % mỗi kênh, cách giải mã của P0 và các chỉ tiêu là cố định.
- **Phần cứng lúc chạy:** CPU 4 nhân, RAM ≤ 8 GB. Lúc học có 2 GPU dùng chung, VRAM trống khoảng 2–10 GB.
- Mỗi hướng mới phải qua bước 0 định giá rẻ trước, rồi mới tới cổng chung:
  - tệp thật bị báo ≤ nền + 1;
  - chỉ tiêu nhắm tới tăng ≥ 0,010;
  - các chỉ tiêu khác không tụt quá 0,005;
  - ở bộ thực tế, không bộ nào thêm quá 1 tệp thật bị báo, không ô bắt nào tụt quá 1 tệp.

## 7. Bạn cần trả về

1. **Phân tích nguyên nhân gốc** cho từng chỉ tiêu chưa đạt: 7b vi, Req 10 vi, mối xoá qua kênh app, bộ sửa tay, độ bất ổn của Req 4, RTF. Với mỗi chỉ tiêu, nói rõ đây là giới hạn của **tín hiệu** (thông tin không còn trong âm thanh), của **mô hình**, hay của **cách chấm / giải mã**. Chỉ ra chỉ tiêu nào bạn cho là không thể đạt bằng âm thanh đơn thuần, kèm lập luận.
2. **Tối đa 8 phương pháp, xếp theo kỳ vọng lãi trên chi phí.** Mỗi phương pháp gồm:
   - tên và một câu ý tưởng;
   - cơ chế: vì sao nó bắt được thứ mà các hướng ở §5 bỏ sót;
   - chỉ tiêu nhắm tới và mức lãi kỳ vọng (có lập luận, không đoán bừa);
   - **bước 0 định giá rẻ**: thí nghiệm dưới 2 giờ CPU/GPU, kèm tiêu chí qua/trượt cụ thể;
   - chi phí: GPU-giờ, RTF lúc chạy, RAM;
   - rủi ro chính, nhất là rủi ro tăng báo nhầm tệp thật;
   - tài liệu tham khảo (bài báo, mã nguồn mở) nếu có.
3. **Những câu hỏi bạn cần tôi đo thêm** để phân tích chắc hơn: đo gì, trên tập nào.

Ưu tiên phương pháp có bằng chứng công bố trong forensics ghép/xoá âm thanh (ví dụ: dấu vết ENF, nhất quán kênh/thiết bị, dư lượng nén kép, dấu vết resampling, nhất quán vang/phòng, ngữ điệu/nhịp, nhất quán thời gian–tần số ở mối nối), và nói rõ nó có sống được qua codec thoại hay không.
