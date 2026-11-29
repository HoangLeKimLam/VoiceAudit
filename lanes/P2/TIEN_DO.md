# P2 — Tóm tắt tiến độ (cập nhật 29/11/2026)

Người làm: Nhật (P2) cùng Claude. Lane P2 giữ nhãn 01: ghi âm thật, truyền tải qua ứng dụng, cổng 01, kho tệp thật, bộ âm cứng. Tệp này gom lại toàn bộ tiến độ từ 12/11 tới nay. Số liệu và cách đo chi tiết nằm trong các báo cáo theo đợt: `BAO_CAO_1211.md`, `BAO_CAO_2611.md`, `BAO_CAO_2711.md`, `BAO_CAO_2811.md`.

## Tóm tắt

- **Đã có:** bộ âm cứng v1 (82 tệp), kho phân vị tệp thật ngoài đời v1 (2 260 tệp, đủ mọi hàng «01 phủ những gì»), bộ lành tính ghép cặp (1 860 tệp, 31 điều kiện), bộ ghi âm thật tiếng Việt mới `p2x_caovi` (219 tệp, 28 nhóm kênh mới). Mọi bộ đều qua `kiem_bo --moi` và `lockbox check`.
- **Ghi âm thật tiếng Việt:** từ 8 lên **36 nhóm kênh** (đích ≥ 30). Lô tải 29/11 có thêm 5 kênh dùng được, chưa đưa vào bộ.
- **Hiểu được vu oan tới đâu:** vu oan trên ghi âm thật chủ yếu thuộc về chính bản ghi gốc, không do biến đổi lành tính. Nó tập trung ở các nguồn mô hình chưa thấy (VSS trong natvi, ghi âm cào). Bốn cách xử lý sau khi các kênh đã chấm điểm đều đổi vu oan lấy phát hiện với tỷ giá xấu. Hai cách có lợi là cho mô hình học thêm tệp thật ngoài đời, và đặt ngưỡng kênh đoạn có tính cả tệp thật ngoài đời.
- **Chưa đạt:** Req 4 ≤ 3 % và vu oan ngoài đời ≤ 8 % mỗi cơ chế. Cổng 01 chưa nộp, AUC thăm dò 0,78 / 0,89 so với đích 0,98.
- **Chưa có gói nào được P0 ghép vào sản phẩm.** Ba đề xuất đang chờ P0 trả lời.

## 1. So với đích của P2

| Đích (`lanes/P2/CLAUDE.md` mục 2) | Hiện tại | Trạng thái |
|---|---|---|
| Req 4 ≤ 3 % trên natvi / naten (ngân sách 3 %) | vi 7,0 % · en 3,8 % (baseline tái tạo khớp tài liệu); bỏ nguồn VSS thì vi 4,9 % | chưa đạt |
| Vu oan ghi âm thật ngoài đời, mỗi cơ chế ≤ 8 % | bộ cào cũ 13,2 % (GPU fp32); 36 nhóm tiếng Việt gộp 9,9 % (khoảng 95 %: 5,9–13,8) | chưa đạt |
| Cổng 01: AUC ≥ 0,98, ≤ 10 % tệp thật bị báo, Req 2 tụt ≤ 5 điểm | thăm dò tốt nhất AUC 0,784 (vi) / 0,889 (en); tệp thật bị báo vi 20 %; Req 2 vi tụt 7,5 điểm | chưa đạt, chưa nộp |
| Kho phân vị tệp thật thay kho VIVOS, mỗi hàng ≥ 10 tệp, ≥ 5 người nói | `experts/P2/kho_that_v1/`: mọi hàng đạt ở cả hai ngôn ngữ | đạt về số lượng; chưa gắn vào sản phẩm (cần chấm lại bằng int8) |
| Bộ âm cứng cấp cho P3 / P4 / P5 | `experts/P2/am_cung_v1/`: 82 tệp, 23 nhóm kênh (P3 75, P4 8, P5 0) | đã dựng; chưa gửi âm thanh |
| Ghi âm thật tiếng Việt ≥ 30 nhóm kênh | 36 nhóm trong bộ; thêm 5 kênh dùng được, chờ dựng lại bộ | đạt |

## 2. Các đợt đã làm

### 12/11 — Cài đặt, tái tạo baseline, thăm dò (`BAO_CAO_1211.md`)
- Tái tạo baseline khớp tài liệu (`ghep_thu --name nen` và `ngansach3`); các lệnh tự kiểm đều đạt.
- **Vu oan tiếng Việt trên tệp 01 gốc tập trung ở VSS:** 31 / 42 ca. 293 / 296 tệp thuộc một kênh và 99 % nằm ở fold 0, nên mô hình fold 0 gần như chưa thấy nguồn này. Bỏ VSS thì vu oan còn 2,2 %. Trong 65 ca vu oan tiếng Việt, 54 ca có lời giải thích: nguồn VSS và các tệp vừa chuyển nhãn sang 01 mà mô hình còn học nhãn cũ.
- **Cổng 01 thăm dò** (4 biến thể hồi quy logistic): AUC 0,71–0,78 (vi), 0,81–0,89 (en). Kết luận: chỉ dùng lại thông tin của các kênh sẵn có thì trần khoảng 0,8–0,9.
- Gửi P0 `lanes/DE_XUAT/1211_P2_cho-cam-cong01-va-cau-hoi-dau.md`: chỗ cắm cổng trong `ghep_thu`, định nghĩa AUC 0,98, câu hỏi về VSS, xin mã bộ lành tính cũ.

### 26/11 — Bộ lành tính ghép cặp, bộ âm cứng v1 (`BAO_CAO_2611.md`)
- **Bộ lành tính** `p2xlanhvi` / `p2xlanhen`: 60 tệp thật × 31 điều kiện (nén, nén lặp, tinh chỉnh thiết bị, đổi tần số, cắt, rớt gói, tạm dừng, cổng ồn).
- **Vu oan do bản ghi gốc, không do biến đổi:** bản không biến đổi đã bị vu oan 23 %; 10 tệp gốc chiếm 68 % lượt vu oan. Nén lại còn làm giảm vu oan. Có dấu hiệu tăng ở tự chỉnh mức (35 %) và tạm dừng ghi (32 %, có ra 03), nhưng chưa còn ý nghĩa thống kê sau hiệu chỉnh.
- **Ai nổ:** hai kênh đổi giọng (đoạn và cả tệp) gây 76 % vu oan. Dòng báo bám đúng một thời điểm qua mọi biến đổi.
- **Nghe 11 điểm nổ:** 7 / 10 không nghe ra gì. Kênh khử ồn đoạn nổ đúng chỗ nền tắt hẳn (dấu vết cổng ồn của ứng dụng họp, thuộc 01; p = 0,002). Dấu hiệu cho P3: im lặng số chỉ có trong vùng báo, ngoài vùng không có, xuất hiện ở 29 / 112 dòng đúng và 0 / 21 dòng nhầm.
- **Bốn cách xử lý sau chấm điểm đều không đủ:** cổng thăm dò, bác dòng khi nền tắt (hai biến thể), bộ kiểm từ đặc điểm dòng (AUC 0,68).
- **GPU:** `lanes/P2/lanh_tinh/chay_gpu.py` vá lúc chạy để XLS-R, FT-2, Whisper, AST lên GPU, nhanh gấp 10 lần CPU. Nhãn int8 (CPU) và fp32 (GPU) lệch ở khoảng 5 % số tệp, nhưng ở mức tổng thì gần bằng nhau (13,2 % so với 13,0 %). Đã gửi P0 `lanes/DE_XUAT/2611_P2_int8-vs-fp32.md`.
- **Bộ âm cứng v1:** `data_labels/v6/p2xamcung/` (82 tệp, 32 MB) và thẻ ở `experts/P2/am_cung_v1/`; fold theo nhóm kênh.

### 27/11 — Học thêm tệp thật, kho phân vị, ngưỡng ngoài đời (`BAO_CAO_2711.md`)
- **Đầu đổi giọng cả tệp học thêm tệp thật cào** (bản sao, đúng fold theo nhóm kênh): vu oan trên nhóm kênh chưa thấy giảm từ 14,0 xuống 2,5 % (vi) và từ 5,5 xuống 3,0 % (en); không nhóm kênh nào tăng. Cái giá là phát hiện trên tệp cào đã sửa tụt 10 điểm (vi). Cái được ở đây là điểm của tệp ngoài đời được kéo về đúng mức so với ngưỡng, không phải mô hình tách giỏi hơn: AUC giữ nguyên.
- **Kho phân vị tệp thật ngoài đời** `experts/P2/kho_that_v1/`. Kho hiện tại ghi «bất thường» sàn nhiễu cho 52 % tệp thật tiếng Việt ngoài đời, trong khi kỳ vọng là 10 %.
- **Chuẩn hoá điểm theo điều kiện ghi: bác.** Cách này làm đầu đổi giọng cả tệp mất khả năng bắt (68 → 1 %).
- **Đặt ngưỡng kênh đoạn có tính cả tệp thật ngoài đời:** vu oan trên bộ cào giảm từ 13,3 xuống 11,3 %, Req 2 chỉ tụt 0,6 điểm. Đây là tỷ giá tốt nhất từ trước tới nay. Cộng thêm đầu đổi giọng học lại thì vu oan còn 10,1 %.
- **Phát hiện cho P0:** tính lại ngưỡng kênh khử ồn đoạn từ manifest hiện tại thì ra 1,0 (kênh coi như tắt), trong khi sản phẩm đang dùng 0,42 / 0,55.
- Đã gửi P0 `lanes/DE_XUAT/2711_P2_mau-am-that-va-kho-phan-vi.md` (3 việc, chạm P3 và P1).

### 27–29/11 — Cào thêm kênh tiếng Việt, bộ `p2x_caovi` (`BAO_CAO_2811.md`)
- Chạy đúng chuỗi cào `v6/scrape` của nhóm, không sửa mã chuỗi. Các lớp bọc ở `lanes/P2/cao/` giới hạn mỗi bước vào đúng các kênh mới; bộ `scrapevi` và host của nhóm không bị đụng tới.
- **Phễu:** 1 223 kênh tìm được → bỏ 144 kênh thuộc tập khoá → chọn tay 81 kênh không chuyên dưới 10 nghìn đăng ký → tải 160 tệp / 72 kênh → **42 tệp / 33 kênh qua lọc nội dung**. Bộ lọc chỉ cho qua khoảng 30 % tệp, chủ yếu loại vì «quá nhiều vết cắt».
- **Bộ `p2x_caovi`** (dựng 28/11, trước lô 29/11): 219 tệp bản gốc, 0,75 giờ, 28 nhóm kênh mới, giấy phép CC BY; fold 1–4 (fold 0 là tập khoá).
- **Vu oan** (v9F, điểm F, GPU fp32):

| Bộ | Nhóm kênh | Vu oan (02 / 03) | 04 vùng xám |
|---|---|---|---|
| `scrapevi` bản gốc (cũ) | 8 | 12,6 % (7,4–19,1) | 14,4 % |
| `p2x_caovi` (mới) | 28 | 6,4 % (2,6–11,0) | 11,9 % |
| Gộp | 36 | 9,9 % (5,9–13,8) | 13,3 % |

  Mọi ca vu oan trên bộ mới đều bị gán 02, từ các đầu khử ồn và đổi giọng; không ca nào bị gán 03. Hai khoảng tin cậy chồng nhau, nên chưa kết luận được là kênh mới ít bị vu oan hơn.
- **Lô tải 29/11:** tải được 32 / 61 tệp còn lại, không bị chặn. 5 tệp qua lọc, cả 5 thuộc 5 kênh mới. Đã chạy cắt đoạn, nhận dạng lời, nhận dạng ngôn ngữ và gom giọng: thêm 123 đoạn chuẩn và 13 đoạn dài; 41 kênh tiếng Việt, không cặp kênh nào bị gộp.
- **Còn lại:** 29 tệp chưa tải. Lô hẹn chạy sau 3 giờ đã không chạy vì phiên làm việc kết thúc trước giờ đó.

## 3. Đang chờ nhóm trưởng (P0)

| Tệp đề xuất | Nội dung chính | Trạng thái |
|---|---|---|
| `lanes/DE_XUAT/1211_P2_cho-cam-cong01-va-cau-hoi-dau.md` | chỗ cắm cổng 01 trong `ghep_thu`; định nghĩa AUC 0,98; VSS; xin mã bộ lành tính cũ, âm thanh VSS, `scores.npz` | chưa trả lời |
| `lanes/DE_XUAT/2611_P2_int8-vs-fp32.md` | lệch nhãn int8 / fp32; P2 nên báo số theo cấu hình nào | chưa trả lời |
| `lanes/DE_XUAT/2711_P2_mau-am-that-va-kho-phan-vi.md` | (1) đầu cả tệp học thêm tệp thật (P3); (2) kho phân vị ngoài đời (P1); (3) ngưỡng kênh đoạn có tính tệp thật ngoài đời; câu hỏi về ngưỡng khử ồn đoạn | chưa trả lời |
| `lanes/P2/BAO_CAO_2811.md` mục 5 | giữ `p2x_caovi` là bộ riêng hay gộp vào `scrapevi`; giữ hay gạch kênh công ty nhỏ; có nới ngưỡng vết cắt của bộ lọc không | chưa trả lời |

## 4. Bước tiếp

1. **Tải nốt 29 tệp:** `P2_CHI_KENH=lanes/P2/cao/kenh_thieu_2811.txt RATE=1M RETRY=1 TAG=d_ VONG=4 bash lanes/P2/cao/tai.sh 4 5 10800`, rồi `bash lanes/P2/cao/sau_tai.sh`. Không dùng cookie; nếu YouTube đòi xác minh thì dừng và chờ vài giờ.
2. **Dựng lại `p2x_caovi`** với khoảng 33 kênh trở lên. Bộ dựng không ghi đè bộ cũ, nên phải chuyển bộ hiện tại sang `_quarantine` trước; việc này cần Nhật đồng ý. Sau đó chấm lại vu oan (`lanes/P2/cao/vu_oan_caovi.py`).
3. **Nghe kiểm:** 5 % host mới, và 10 tệp bị loại vì «quá nhiều vết cắt».
4. **Bộ âm cứng v2:** thêm tệp sát ngưỡng, tệp dài, các nhóm kênh tiếng Việt mới; kèm vector gộp và fold để P3 dùng ngay; kiểm lại bằng int8.
5. **Dựng bản sửa 02 / 03 từ host mới** để đo Req 2 trên nhóm kênh chưa thấy.
6. **Cổng 01:** chờ P0 trả lời về chỗ cắm, rồi nộp bản baseline đúng hợp đồng H3 kèm số thật.
7. **Việc cần người:** tự thu tệp chắc chắn 01 qua ứng dụng thật (Zalo, Messenger, Telegram, WhatsApp); nghe nốt các dòng còn trống trong `lanes/P2/lanh_tinh/NGHE_DIEM_NO.csv`.

## 5. Giới hạn chung của mọi số trên

- `scrape*`, `long*`, `p2x_caovi` là tập kiểm thử của cả nhóm. Mọi số trên các bộ này là số thăm dò để chọn hướng; không chọn ngưỡng nào trên chúng.
- Phần lớn số đo chạy bằng GPU fp32. Cấu hình phát hành là int8 trên CPU; nhãn lệch ở khoảng 5 % số tệp.
- Dữ liệu cào chỉ là «01 có khả năng». Ngoài 11 điểm nổ, chưa ai nghe kiểm để xác nhận bản ghi «chưa biên tập».
- Gói dữ liệu của P2 không có âm thanh natvi / naten và không có tập học đầy đủ của P3. Các bản sao mô hình của P2 vì vậy kém mô hình sản phẩm, và lợi ích đo được chỉ là ước lượng.
