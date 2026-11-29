# Đề xuất hạ chặn oan K1 theo cách đếm của nhóm (26/11)

**Đích:** chặn oan ≤ 2 % trên tệp natvi / naten, theo cách đếm của nhóm (mọi tệp tầng gốc bị 04 đều tính là chặn oan).

**Hiện trạng:**

| bản | vi | en |
|---|---|---|
| baseline 18/10 | 53/1 385 = 3,8 % | 38/642 = 5,9 % |
| P1 26/11 (mẫu 788 tệp) | 19/529 = 3,6 % | 17/259 = 6,6 % |

**Nguồn số liệu:**
- `.tmp_v6/results/e2e_v9F_p1_2611.json`;
- đo độc lập `.tmp_v6/results/doc_lap_e2e_p1_2611.jsonl` (NHAT_KY 2.33).

## 1. Chặn oan đến từ đâu (36 tệp, mẫu 26/11)

| nhóm | tệp | vi | en | là gì | sửa ở đâu |
|---|---|---|---|---|---|
| **A. AMI quá nhỏ** | 12 | 0 | 12 | Cả 12 ca «quá nhỏ» đều từ AMI (họp, micro xa); đo độc lập −41,8 đến −49,4 dBFS. AMI bị chặn 15/61 = 25 %, ba nguồn en khác 2/198 = 1 %. AMI chiếm 1 279/9 064 = 14 % naten | **Dữ liệu** (P0). Có thể có bằng chứng về ngưỡng (mục 3) |
| **B. Tệp sửa ngắn hơn 3 s** | 9 | 6 | 3 | Cả 9 tệp «độ dài» là tệp **đã chỉnh sửa** (xoá lời 5, hai chỗ 2, ghép 2) mà sau khi sửa còn 2,1–2,99 s; bản gốc ≥ 3 s. Đo từ header tệp xác nhận cả 9 | **Bộ sinh dữ liệu** (P0) |
| C. Băng hẹp | 2 | 1 | 1 | Đo độc lập xác nhận (6–8 kHz thấp hơn −50 dB) | Không sửa: chặn đúng |
| **D. Quá ít tiếng nói** | 7 | 6 | 1 | 4 ca không xác nhận: ba tệp 3,6–3,8 s mà K1 đếm 1,5–1,7 s lời, Brouhaha đếm 1,8–2,5 s (sát mốc 2 s); một tệp 8,8 s mà Brouhaha thấy 100 % lời, K1 chỉ 1,7 s | **K1: cách đo lời nói** (P1) |
| **E. Ồn quá** | 6 | 6 | 0 | 04 của bộ học trong Product (`cond.py` của nhóm), không phải hàng cứng K1 | **Cách đo ồn** (P1, đã có cách đồng thuận) |

**Hệ quả:** A + B + C = 23/788 = 2,9 % là vi phạm thật đã được đo độc lập xác nhận. Theo cách đếm của nhóm, **sửa K1 không thể đưa tiếng Anh xuống dưới 2 %**: riêng A + B ở en đã là 15/259 = 5,8 %.

**Trần có thể đạt, ước trên mẫu 26/11:**

| sửa gì | vi | en |
|---|---|---|
| hiện tại | 3,6 % | 6,6 % |
| chỉ sửa K1 / cách đo (D, E) | khoảng 1,9 % (10/529) | khoảng 6,2 % (16/259) |
| sửa K1 + dữ liệu (A, B) | khoảng 0,8 % | khoảng 0,4 % |

Đây là ước lượng điểm, chưa chạy. Phải chọn trên dev và đo lại một lần.

## 2. Việc P1 tự làm được (sửa cách đo, không đổi ngưỡng)

### 2.1 D: «Quá ít tiếng nói». Đo bằng mô hình phát hiện lời nói thay cho mặt nạ ASR
- Hợp đồng ghi đo bằng «mô hình nhận dạng tiếng nói», không bắt buộc ASR.
- Mặt nạ hiện tại có hai lỗi:
  - Mặt nạ là «khung có chữ CTC ± 0,1 s», nên **đếm thiếu ở hai mép câu**. Trên tệp 3,6 s, chỉ lệch 0,3–0,5 s là lật quyết định.
  - ASR tiếng Việt không ra chữ ở một số giọng (ví dụ `Op30S3w9RAI`, `Q_J_ZYAFw6Y`: Brouhaha đo > 90 % lời, K1 đếm < 30 %).
- **Ứng viên:**

  | ứng viên | mô hình | trạng thái trên máy | giấy phép |
  |---|---|---|---|
  | V1 | pyannote segmentation 3.0 bản onnx (lớp «có người nói») | **đã có** (đang dùng cho nói chồng) | MIT |
  | V2 | Silero VAD | **cần tải**, khoảng 2 MB | README có cả nhãn MIT lẫn CC BY-NC, phải đọc tệp LICENSE trước khi dùng |
  | V3 | hợp V1 ∪ mặt nạ hiện tại; chỉ dùng khi sắp chặn, như cách AST làm 23/11 | | |

  Không dùng Brouhaha, vì Brouhaha đang là phép đo độc lập để đếm theo cách P1.
- **Luật chọn** (chốt trước khi chạy):
  - Chọn trên P1 dev: v1 / v2 fold 0–2, cộng T1.x `tinhieu.tiengnoi_*`, `loai.chi_tieng_on`, `loai.am_thuan`.
  - Phải giữ đúng mọi ca «phải 04» của T1.x hàng Lượng tiếng nói và Loại âm thanh, tức không thả sai.
  - Chọn ứng viên giảm nhiều chặn oan nhất. Báo đủ chặn oan, thả sai, ca dựng.
  - Rồi đo một lần trên natvi / naten.

### 2.2 E: «Ồn quá». Dùng cách đo đồng thuận
- Huấn đã duyệt cách đo đồng thuận ngày 26/11; chưa cài.
- **Cảnh báo:** trên tệp thật của P1 (YouTube, ồn hơn), đồng thuận chặn 7,5 % theo cách đếm nhóm. Trên natvi, `cond.py` của nhóm chỉ chặn 1,1 %. Thay thẳng có thể **làm tăng** chặn oan theo cách đếm của nhóm.
- **Ứng viên:**
  - E1: chỉ 04 khi **cả** `cond.py` của nhóm **và** đồng thuận cùng báo < 10 dB; một bên báo thì cảnh báo. Chặt hơn cả hai.
  - E2: thay hẳn bằng đồng thuận.
- **Cần trước:** Huấn đồng ý nạp `cond_models.joblib` (tệp pickle, nguồn là nhóm trưởng).
- **Luật chọn:** như 2.1, cộng thêm phần bắt < 10 dB trên v3 / v4 dev, không được tụt quá 5 điểm % so với đồng thuận.

## 3. Việc cần P0 / nhóm trưởng (P1 đề xuất, kèm số)

### 3.1 B: bộ sinh dữ liệu tạo tệp sửa ngắn hơn 3 s
- 9/36 ca chặn là do bộ sinh dữ liệu cắt tệp xuống dưới 3 s, mà 3 s là ngưỡng hợp đồng.
- Đề xuất, chọn một:
  - (a) bộ sinh chỉ chọn bản gốc đủ dài để đầu ra ≥ 3 s;
  - (b) gắn `mong_doi` = 04 «độ dài» cho các tệp này và tách khỏi mẫu số chặn oan.
- Cách (a) sạch hơn. Đây không phải lỗi K1.

### 3.2 A: AMI quá nhỏ
- Các tệp này **vi phạm thật** «mức tiếng nói trung bình ≥ −40 dBFS» (đo độc lập −41,8 đến −49,4 dBFS). Theo hợp đồng, chặn là đúng.
- Đề xuất, chọn một:
  - (a) gắn `mong_doi` = 04 cho tệp AMI dưới −40 dBFS, đo bằng một phép đo độc lập;
  - (b) chỉnh mức (gain) bản gốc AMI lên khoảng −26 dBFS trước khi sinh bộ. Đổi mức là thao tác vô hại, nhưng làm đổi «bản gốc», nên P0 phải quyết;
  - (c) chấp nhận cách đếm P1 cho các hàng cứng (đề xuất `lanes/DE_XUAT/2111_P1_chan-oan-hang-cung.md`).
- **Hướng bằng chứng về ngưỡng** (chỉ khi Huấn muốn mở; luật P1 §1 yêu cầu minh chứng thực nghiệm rõ ràng mới được đổi ngưỡng):
  - Thí nghiệm: lấy các tệp AMI ở −42 dBFS, chỉnh mức lên −26 dBFS, chạy lại phát hiện chỉnh sửa và so kết quả.
  - Nếu kết quả không đổi (pipeline tự chuẩn hoá mức) thì mốc −40 dBFS không bảo vệ độ chính xác của hệ thống. Đó là minh chứng để hỏi P0 về ngưỡng.
  - Nếu kết quả đổi thì giữ ngưỡng, và đó cũng là bằng chứng ngưỡng đúng.

## 4. Thứ tự đề xuất

| bước | việc | ai | tốn |
|---|---|---|---|
| 1 | Chờ e2e `k1.py` gốc (đang chạy) để chốt Req 9 không tăng và tách nguyên nhân Req 4 | P1 | đang chạy |
| 2 | D: thử V1 / V3 trên P1 dev (luật 2.1) | P1 | khoảng 2–3 giờ CPU |
| 3 | E: nạp `cond.py`, thử E1 / E2 trên dev | Huấn đồng ý nạp pickle | khoảng 1 giờ |
| 4 | Gửi P0 mục 3.1 và 3.2, kèm số | Huấn | |
| 5 | Đo một lần trên natvi / naten với bản đã chọn, báo cả hai cách đếm | P1 | khoảng 45 phút |

## Nguồn tham khảo
- ITU-T P.56 (đo mức lời nói tích cực): https://itu.int/rec/T-REC-P.56
- Kabal 1999, «Measuring speech activity» (thuật toán P.56): https://www.mmsp.ece.mcgill.ca/Documents/Reports/1999/KabalR1999.pdf
- Silero VAD (giấy phép cần kiểm): https://pypi.org/project/silero-vad/ · https://thegradient.pub/one-voice-detector-to-rule-them-all
- AMI: chênh chất lượng giữa micro đeo đầu (IHM) và micro xa (SDM): https://www.cstr.ed.ac.uk/downloads/publications/2007/ICASSP07.AMIasrsystem.pdf · https://arxiv.org/pdf/1802.06941
