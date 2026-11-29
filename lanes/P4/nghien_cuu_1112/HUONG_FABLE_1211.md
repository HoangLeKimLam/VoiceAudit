# Hướng tiếp cho P4 sau brief 12/11 (Fable, 12/11/2026 22:00)

Chỉ đề xuất, chưa chạy gì. Mọi xác suất và mức lãi ghi «ước» là phán đoán, chưa đo. Trước khi viết đã rà `k10_nguong.md`, `m06_vuoan.md`, `m07`, CONTEXT (#33, dòng 754 «đóng theo tài liệu») để không đề xuất lại hướng đã đóng.

## 0. Ba điều thay đổi cục diện trong ngày 12/11
Thư P0 hôm nay mở ba cửa mà các đợt nghiên cứu trước chưa có:
1. **FT-4v thành nhánh riêng của P4 (A2 = b).** Chồng 12 tầng này giờ là của riêng P4, nên P4 được tự quyết cách chạy (chạy trên đoạn nào), cách lượng tử hoá và cách học lại. Trước đây cả ba đều bị khoá vì dùng chung với lane khác.
2. **Chấm chính thức ở int8 (A3).** 7a vi mất 0,010 vì int8, và chưa ai thử giảm sai số lượng tử.
3. **Kho NC và VSS được học nội bộ (C2); việc học lại FT không còn phải chờ P0.**

Một điều rà lại từ ghi chú cũ, quan trọng: theo `k10_nguong.md` §1, **ngưỡng ghép vi (b) do khoảng 10 tệp «thật» của 4–6 người nói YouTube giữ**. Đỉnh của các tệp này là đỉnh đơn, cao, nằm giữa tệp, có nhảy mức trung vị 6,9 dB (mối ghép bắt được là 2,9 dB). Bỏ 10 tệp đó khỏi tập đặt ngưỡng thì ngưỡng hạ từ 0,887 xuống 0,697 và recall tăng ×1,25 (đo trên vft4v). Nhiều khả năng đó là vết cắt hậu kỳ thật của video. Hệ quả:
- Hướng «chuẩn hoá điểm theo tệp / theo nguồn» **chết từ đầu** cho dev sạch: một đỉnh đơn, cao, cô lập trong tệp thật trông y hệt mối ghép, không có gì để chuẩn hoá. Tôi đã định đề xuất hướng này, và bỏ sau khi đọc k10.
- Lỗ lớn nhất của 7a vi và Req 10 ghép vi là **nhãn «thật» chưa chắc**, không phải thiếu mô hình (H3).

## 1. Sáu hướng, xếp theo giá trị ÷ chi phí

| # | hướng | nhắm chỉ tiêu | chi phí | P(qua cổng), ước |
|---|---|---|---|---|
| H1 | Chạy nhánh FT-4v riêng theo cửa sổ quanh đề cử của phần chung (cascade ở nền) | RTF; mở đường cho bag3 / ZB → 7a vi | CPU bước 0; GPU chỉ suy luận 3–5 giờ | 35 % (quần thể mọi tệp) · 85 % (tệp thật / tệp dài) |
| H2 | int8 đúng cách cho nhánh riêng: lượng tử theo kênh, giữ fp32 vài lớp nhạy, dựng lại ứng viên và ngưỡng trên điểm int8 | 7a vi int8 (lấy lại phần −0,010) | CPU | 55 % lấy lại ≥ nửa |
| H3 | Nghe mù các tệp «thật» giữ ngưỡng vi (b); P0 phân xử | 7a vi, Req 10 ghép vi, 7b vi | CPU + P0 nghe khoảng 20 phút | 60 % P0 xác nhận ≥ nửa số tệp là vết cắt |
| H4 | Học lại FT-4v «v5»: dữ liệu kiểu sửa tay, thêm người nói vi, nhấn mức kỹ / fade dài, mở dung lượng | sửa tay, 7a vi, Req 10 ghép vi | GPU 2,5 giờ / fold; đủ 3 seed khoảng 37 giờ | 50 % sửa tay +5 điểm; 35 % 7a vi +0,01 |
| H5 | Dịch điểm theo băng thông đo được cho kênh gọi / app | nhóm điều kiện (5/14 ô ghép vi) | CPU | 50 % |
| H6 | Kênh xoá: λ cố định + `--tach-xoa`; phần còn lại trình P0 là giới hạn | 7b vi +0,03…0,05 (không tới 0,65) | CPU, cần chép mã P0 | 45 % |

### H1 — Cascade cho nhánh FT-4v riêng
- **Cơ chế.** Với (b), nhánh 12 tầng chạy trên cả tệp, tốn 0,051 (đo thật), trong khi phần lớn thời lượng không có gì đáng xét.
  - Phần chung vẫn tính sẵn điểm khung `fuse1` (FT-2 + TCN) cho mọi tệp, P4 không tốn gì.
  - Đề xuất: chỉ chạy nhánh riêng trên cửa sổ ±2 s quanh khung có điểm chung ≥ τ thấp, rồi gộp các cửa sổ chồng nhau.
  - FT-4v vốn được học trên đoạn cắt 4 s (`train4(crop=4)` trong `experts/P4/ft4.py`; cần xác nhận đơn vị là giây), nên cửa sổ 4 s nằm trong phân phối học.
- **Khác hướng đã đóng.** Các cổng trước đây đều đặt ở thành viên (whisper, Zipformer), và cascade của r1 là cho seed thành viên. Chưa ai đặt cổng cho nền, vì trước hôm nay nền là phần chung.
- **Bước 0 (CPU, OOF có sẵn, vài phút).** Lưới cố định τ ∈ {0,001; 0,003; 0,01; 0,03} trên điểm chung. Đo:
  - (i) tỉ lệ thao tác mà bản nộp đang bắt được (@ 0,5 %) nằm trong cửa sổ;
  - (ii) tỉ lệ thời lượng phải chạy, tách theo quần thể: mọi tệp vi dev, chỉ tệp thật, en, tệp dài (`p4_tepdai_dev_*`, `amilong`).
- **Cổng bước 0.** Có τ cho (i) ≥ 99,5 % và (ii) ≤ 0,70 trên mọi tệp vi. Khi đó (b) tổng ≈ 0,051 × 0,7 + 0,0025 + 0,021 = 0,059.
- **Bước 1 (GPU, chỉ suy luận).** Dựng lại OOF vft4v 3 seed theo cửa sổ. Nhận nếu mọi chỉ tiêu lệch ≤ 0,002 so với bản chạy cả tệp, và RTF thật (phương pháp q12) ≤ 0,060.
- **Rủi ro.**
  - Tệp dev ngắn (trung vị ≈ 7 s) có 1–2 chỗ sửa nên cửa sổ phủ gần hết tệp. Lãi chủ yếu ở tệp thật và tệp dài.
  - Vì vậy trên quần thể «mọi tệp dev» có thể chỉ vừa sát trần. Nên ghép với FT-4v 8 tầng (đang chạy fold 0), và vẫn cần P0 trả lời A6.
  - P0 đo RTF hệ thống trên tệp ở mọi dải độ dài, có tệp 300 s (`PHU_DU_LIEU_5_LANE.md` mục 3). Trên tệp như vậy cascade gần như xoá hết chi phí nhánh.
- **Nếu qua:** bag3 (C4: 7a vi 0,802, 2/3 seed, đã qua mọi mục chất lượng) hoặc ZB thành hợp lệ về RTF.

### H2 — int8 đúng cách cho nhánh riêng
- **Cơ chế.** int8 hiện tại là lượng tử động theo cả tensor. Sai số so với fp32: corr 0,68–0,98, max|Δp| 0,106 (`q06_rtf.md` §1). Kết quả: 7a vi 0,798 → 0,788. Ba việc chưa thử:
  1. Lượng tử trọng số **theo kênh đầu ra** cho Linear của nhánh riêng (`per_channel_dynamic_qconfig` của PyTorch; cần kiểm bản torch đang dùng có hỗ trợ cho Linear động không). Chi phí chạy không đổi.
  2. Quét độ nhạy từng lớp (12 tầng × {attention, FFN}) rồi giữ fp32 một hai lớp nhạy nhất. Chỉ nhận nếu RTF tăng ≤ 0,003.
  3. Dựng lại bảng ứng viên, hằng số gộp z và ngưỡng trên đỉnh int8. Hiện có 294–335 đỉnh int8 vi không khớp bảng ứng viên dựng trên fp. Thành viên không cần học lại.
- **Bước 0 (CPU).** Trên 5 tệp của q06 cộng 200 tệp vi (100 thật, 100 sửa): so corr và max|Δp| với fp32 của ba bản (theo tensor, theo kênh, theo kênh + giữ lớp nhạy).
  - Cổng: corr trung vị ≥ 0,99, max|Δp| ≤ 0,03, RTF nhánh tăng ≤ 5 %.
- **Cổng nhận (3 seed, int8).** 7a vi (b) ≥ fp32 − 0,003; vu oan ≤ +1; Req 10 ghép en ≥ fp32 − 0,003.
- Phần thân XLS-R chung và FT-2 vẫn là int8 của P0; H2 chỉ đụng nhánh của P4.

### H3 — Nghe mù các tệp «thật» giữ ngưỡng vi (b)
- **Bằng chứng có sẵn.** k10 §1 (tóm ở mục 0). `PHU_DU_LIEU_5_LANE.md` mục 2.2.3 của chính P0: bản cào về chỉ là «01 có khả năng». Celeb, vox, vsasv đều gốc YouTube.
- **Bước 0 (CPU, 3 s mỗi lần chấm).** Trên bản nộp hiện tại (không phải vft4v): đường cong 7a / Req 10 ghép / 7b vi (b) khi bỏ N = 0, 3, 5, 8, 10, 15 tệp thật có điểm cao nhất khỏi tập đặt ngưỡng và tập chấm vu oan. Đây là **trần**, không phải số báo.
- **Nếu trần đáng kể** (7a vi ≥ +0,02 ở N = 10): dựng bộ nghe mù gửi P0, cùng định dạng bộ 6 cặp:
  - 15 tệp đuôi + 15 tệp thật đối chứng cùng nguồn, chọn ngẫu nhiên;
  - mỗi tệp một đoạn 6–8 s quanh đỉnh (đối chứng: quanh một vị trí ngẫu nhiên);
  - câu hỏi: «có nghe thấy vết cắt / nhảy cảnh không»;
  - khoá gửi riêng.
- **Phân xử.** Tệp P0 xác nhận có vết cắt thì gắn cờ `tam_loai` theo quy trình 2.5.7 của P0. Đây là sửa nhãn, không phải hạ chỉ tiêu.
- **Hai điều phải nói rõ với P0.**
  - Chọn tệp theo điểm mô hình rồi loại ra là vòng tròn, nên chỉ phán quyết của người nghe mới được dùng.
  - Tập khoá cũng lấy từ các nguồn này. Nếu P0 không làm cùng việc đó trên tập khoá thì số chính thức sẽ không đổi.
- Claude không phân tích âm thanh của bộ nghe; chỉ cắt đoạn theo mốc.

### H4 — Học lại FT-4v «v5»
- **Vì sao lúc này.** 63 % ca sửa tay vi bị trượt có điểm FT-4v thấp hơn ngưỡng hơn 3 logit tại mốc, nên thành viên gộp muộn không cứu được (r4). Lỗ của Req 10 ghép vi nằm ở mức kỹ và fade ≥ 30 ms (q13). Cả hai đều ở tầng FT, và FT nay là của riêng P4.
- **Công thức.** Một công thức gốc; mỗi biến thể chỉ đổi một yếu tố; cổng fold 0 trước:
  - **v5a (dữ liệu):** thêm bộ sinh «cắt ở thung năng lượng giữa hai từ trong lời liền» + donor khác bản ghi khoảng 70 % + fade 5–20 ms. Thêm người nói vi từ kho NC (nay được phép). Lấy mẫu dày mức kỹ và fade ≥ 30 ms.
  - **v5b (dung lượng):** v5a + rank 64, hoặc tinh chỉnh đầy đủ 12 tầng riêng. Chi phí chạy không đổi, vì đằng nào cũng là bản sao riêng.
  - **v5c (thoát sớm):** LoRA tầng 0–7, đọc ra ở tầng 8 (khoảng 8/12 chi phí). Khác bản 8 tầng đang chạy (tầng 4–11): bản này giữ thích nghi ở tầng nông, là thứ I1 cho thấy quan trọng với vang.
- **Cổng fold 0 (so vft4v fold 0, cùng tập ứng viên).**
  - AUC ứng viên vi (b) ≥ +0,010;
  - AUC đuôi ≥ +0,010;
  - proxy sửa tay `p4_suatay_mophong` ≥ +5 điểm %;
  - 7a vi fold 0 ≥ −0,01.
  - Chỉ biến thể qua cổng mới học đủ 5 fold × 3 seed.
- **Ghi chú minh bạch.** Bộ sinh dựa trên thống kê mô tả của `p4_suatay_claude`. Số sửa tay báo sau đó phải kèm ghi chú này. Mốc thật vẫn là ≥ 150 ca do người ngoài nhóm sửa; việc đó chỉ Long tổ chức được.

### H5 — Kênh gọi / app: dịch điểm theo băng thông
- **Bằng chứng.** Trần T1 của r3: với ngưỡng riêng theo điều kiện, Zalo vi lên ×0,66–0,71, gọi ghi lại ×0,67–0,78, VoLTE ×0,74–0,78. Hiện là ×0,46–0,62.
- **Cơ chế.** Kênh gọi / app nhận biết mù được bằng băng thông hiệu dụng và dấu codec; K1 đã đo «dải tần thực». Vang thì khác: vang03 chồng lấn tệp thật khô (m07 §4.3), nên **H5 không áp cho vang**.
  - P4 tự cộng một hằng số δ vào điểm của mình khi tệp thuộc tầng băng hẹp. δ đặt sao cho vu oan trong tầng đó vẫn là 0,5 %.
  - Đây là biến đổi trên cột điểm của P4, không đổi giải mã của P0. Vẫn nên báo P0 biết.
- **Bước 0 (CPU, điểm đã có trong `cache/n1112_r3_dieukien/`).** Ngưỡng trong tầng tính bằng CV theo fold người nói (không in-sample). Đếm số ô ghép vi < 0,6. Đếm số tệp natvi / naten gốc rơi vào tầng băng hẹp, và vu oan của chúng.
- **Cổng.** Ô ghép vi kênh gọi / app < 0,6 giảm từ 5/14 xuống ≤ 1/14; 7a vi dev ≥ −0,002; vu oan trong tầng ≤ 0,7 %.

### H6 — Kênh xoá
- **Thử một việc.** Chấm lại «A2Z + X1 chỉ vi» với **λ = 1,0 cố định** (đặt trước, không lồng) và `--tach-xoa`. Bản L2 trượt vì ba lý do:
  - dòng xoá nuốt dòng ghép: `--tach-xoa` gỡ, và P0 sẽ bật lúc ghép cuối;
  - λ dao động giữa các fold: λ cố định gỡ;
  - vu oan xoá +4: chưa có cách gỡ.
- **Cổng** như L2 (r2 §6). Số hậu nghiệm của r2 là 7b vi +0,04…+0,06, nên không dùng làm kỳ vọng; kỳ vọng thật thấp hơn.
- **Điều kiện.** Cần chép mã P0 trước. RTF +0,008, nên chỉ nộp được nếu H1 qua.
- **Phần còn lại** của 7b ≥ 0,65 và Req 10 xoá ≥ 0,78: **trình P0 là giới hạn**, kèm số đã có:
  - trần 7b vi ≈ 0,44, en ≈ 0,55;
  - Req 10 xoá bị chặn 0,71–0,78 kể cả khi verify hoàn hảo;
  - 91 % mốc xoá nằm sát lời, nhãn đúng vị trí.
- **Lý do vật lý.** Xoá trong cùng bản ghi, cắt ở ranh giới từ, chỉ để lại một mối nối mà hai bên cùng người, cùng kênh, cùng nền. Ghép thì có hai mối nối và một đoạn lạ.

## 2. Với từng chỉ tiêu: làm tiếp hay trình P0

| chỉ tiêu | khuyến nghị | đường |
|---|---|---|
| 7a ghép vi ≥ 0,80 | **Làm tiếp** | H1 mở RTF cho bag3 / ZB; H2 lấy lại phần int8; H3 nếu P0 xác nhận. Ước P(đạt ở int8, ≥ 2/3 seed) khoảng 50 % không có H3, khoảng 75 % nếu có. |
| RTF ≤ 0,06 | **Làm tiếp** + chờ P0 | H1; dự phòng 8 tầng (đang chạy) hoặc v5c. |
| Tập sửa tay ≥ 60 % | **Làm tiếp, kỳ vọng thấp** | H4. Ước P(vi ≥ 60 %) khoảng 10 %. Cần ≥ 150 ca người thật mới kết luận được. |
| Nhóm điều kiện | **Chia đôi** | Kênh gọi / app: H5. Vang: trình P0 (vang06+ chỉ còn 46–48 % thao tác có đỉnh ứng viên). |
| Req 10 ghép vi ≥ 0,78 | **Chủ yếu trình P0** | Tương đương 7a vi ≈ 0,87. Chỉ H3 có cỡ lãi đủ lớn; ước tới 0,70–0,74. |
| 7b ≥ 0,65 | **Trình P0** | H6 chỉ thêm vài điểm. |
| Req 10 xoá ≥ 0,78 | **Trình P0** | Không có đường trong RTF. |
| Req 4 ≤ 3 % | **Trình P0** | vi: tắt hẳn kênh của P4 vẫn còn 4,39 % (do P3). en: phân vị «higher» của P0 lúc ghép cuối sẽ kéo xuống. |

**Câu có thể hỏi lại P0 (Long quyết có hỏi không).** Áp vang hoặc ồn **sau** khi sửa thì về vật lý tương đương phát lại qua loa hoặc phủ nhiễu che. Cả hai đều nằm ngoài phạm vi theo Assumption của bản nộp. Với vang **trước** khi sửa (`p4_vangtruoc`, RT60 ≈ 0,9 s), ghép bắt được 50 % (CONTEXT #33). Nhóm vang nên đo theo cách nào?

## 3. Thứ tự chạy đề nghị
1. **CPU, ngay, song song:** bước 0 của H1, H2, H3, H5. Cả bốn dùng OOF và cache có sẵn, mỗi cái vài phút đến một giờ.
2. **cuda0:** ba biến thể fold 0 của H4 (v5a, v5b, v5c), khoảng 2,5 giờ mỗi cái, khai 4 700 MiB. FT-4v 8 tầng fold 0 đang chạy.
3. **Sau bước 0:**
   - H1 bước 1 (GPU, chỉ suy luận), rồi chấm lại bag3 / ZB ở int8 kèm H2.
   - H3: dựng bộ nghe gửi P0.
   - H6: sau khi chép mã P0.
4. **Không làm:**
   - thêm thành viên thứ ba (WavLM đã cho thấy độc lập nhưng yếu thì hại);
   - chuẩn hoá theo tệp cho dev;
   - khử vang trước detector, lưới MDCT, ENF (đã đóng theo tài liệu ở #33, và tập khoá không mang các vết đó).
