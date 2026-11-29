# 2711 · P2 · Cho các đầu cả tệp học thêm tệp thật ngoài đời · kho phân vị tệp thật · ngưỡng kênh đoạn

Ba việc cần P0 quyết: việc 1 chạm P3 (đầu đổi giọng / khử ồn cả tệp), việc 2 chạm P1 (hồ sơ), việc 3 chạm điểm vận hành (ngưỡng) và kèm một câu hỏi về ngưỡng kênh khử ồn đoạn. Số liệu đầy đủ: `lanes/P2/BAO_CAO_2711.md`, `lanes/P2/dau_ca_tep/KET_QUA_GIONG.md`, `lanes/P2/chuan_hoa/KET_QUA_NGUONG.md`, `experts/P2/kho_that_v1/`.

## Việc 1 — Đầu «đổi giọng cả tệp» nên học thêm tệp thật cào làm mẫu âm

- **Lane / người đề xuất:** P2 / Nhật
- **Muốn đổi gì:** khi P3 học lại các đầu cả tệp, thêm tệp thật của `scrapevi` / `scrapeen` vào tập học với nhãn 01, chia fold theo nhóm kênh (mô hình fold k chỉ học tệp cào fold ≠ k), lặp khoảng 5 lần để đủ trọng lượng so với 19 nghìn tệp tự nhiên.
- **Vì sao:** P2 học lại **một bản sao** của đầu này bằng đúng công thức `heads2.fit_final`, không sửa gì của P3. Ngưỡng đặt theo luật hệ thống (fh = 0,005 trên tệp thật tự nhiên fold khác), không chọn gì trên bộ cào. Đo trên nhóm kênh mô hình chưa thấy:

| Chỉ thêm tệp thật cào, lặp 5 lần (`that_x5`) so với không thêm (`goc`) | vi | en |
|---|---|---|
| Vu oan trên tệp thật cào | 14,0 → **2,5 %** (40 → 7 / 285) | 5,5 → **3,0 %** (29 → 16 / 532) |
| Số nhóm kênh có vu oan giảm / tăng | 4 / 0 (trên 8) | 8 / 0 (trên 35) |
| Bắt đổi giọng trên tập tự nhiên (OOF) | 67,7 → 70,9 % | 77,8 → 78,0 % |
| Vu oan trên tệp thật tự nhiên (OOF) | 0,5 → 0,7 % | 0,6 → 0,7 % |
| Bắt đổi giọng trên tệp cào đã sửa | 61,5 → **51,1 %** | 84,0 → 78,6 % |

  Chỉ thêm 77 tệp của bộ âm cứng v1 (lặp 5 lần) đã được khoảng một nửa: vu oan vi 14,0 → 8,8 %, en 5,5 → 3,4 %; bắt đổi giọng trên tệp cào 61,5 → 58,5 % và 84,0 → 81,7 %.

- **Phải đọc kèm — cái được là chỉnh đúng mức, không phải tách giỏi hơn:**
  - Ở cùng mức vu oan 3 % trên tệp thật cào, tỷ lệ bắt đổi giọng trên tệp cào gần như không đổi: vi 48,9 → 51,1 %, en 77,9 → 80,2 %. AUC trong nội bộ bộ cào cũng vậy (vi 0,868 → 0,876; en 0,974 → 0,974).
  - Nghĩa là mẫu âm thật kéo điểm của ghi âm ngoài đời về đúng chỗ so với ngưỡng, nên ngân sách vu oan đặt trên tập tự nhiên mới giữ được ngoài đời. Nó không làm đầu này phân biệt tốt hơn.
  - Hệ quả: mức 61,5 % bắt đổi giọng tiếng Việt trên tệp cào hiện nay có được là nhờ vu oan 14 %. Ở mức vu oan 3 %, đầu này chỉ bắt khoảng 50 % (vi) và 80 % (en) trên ghi âm ngoài đời. Muốn cao hơn phải đổi đặc trưng hoặc mô hình — việc của P3.
  - Thêm cả bản đã sửa của tệp cào làm mẫu dương (`cap_x5`) không giúp thêm cho tiếng Việt (ở vu oan 3 %: 45,9 %), tiếng Anh nhích lên 83,2 % (131 tệp, nằm trong sai số).
- **Ghép thử:** chưa chạy `ghep_thu` vì đây là bản sao, không phải mô hình nộp. Mô phỏng trên lượt e2e bộ cào (thay quyết định của riêng đầu này, luật «điểm ≥ ngưỡng»):

| | Vu oan tệp thật | Req 2 |
|---|---|---|
| Bản sao không thêm gì (`goc`) | 115/622 = 18,5 % | 953/1512 = 63,0 % |
| Thêm bộ âm cứng v1 ×5 | 90/622 = 14,5 % | 936/1512 = 61,9 % |
| Thêm mọi tệp thật ×5 | 74/622 = 11,9 % | 902/1512 = 59,7 % |
| Đầu sản phẩm hiện tại, cùng luật | 91/622 = 14,6 % | 933/1512 = 61,7 % |
| Tắt hẳn đầu này | 55/622 = 8,8 % | 748/1512 = 49,5 % |

  Bản sao của P2 học trên tập nhỏ hơn đầu sản phẩm (gói P2 chỉ có natvi + naten, 19 385 tệp; không có cover, tts, aug), nên `goc` kém đầu sản phẩm. So đúng là `goc` → biến thể: vu oan −6,6 điểm, Req 2 −3,3 điểm. Bốn cách xử lý sau khi chấm điểm P2 thử trước đó đều tệ hơn tỷ giá này (ví dụ −1,6 điểm vu oan đổi −2,9 điểm Req 2).
- **Giới hạn:** bộ cào là tập kiểm thử của nhóm, số trên là thăm dò; hệ số lặp 1 và 5 đặt trước, không dò; vector tệp cào trích trên GPU fp32; tiếng Việt chỉ 8 nhóm kênh nên kết quả vi dựa trên ít nguồn; kiểm định theo tệp lạc quan vì tệp cùng kênh không độc lập (đã kèm đếm theo nhóm kênh).
- **Ảnh hưởng tới lane khác:** P3 — đổi tập học của đầu đổi giọng cả tệp (và nên thử cho đầu khử ồn cả tệp: 17,9 % tệp thật vi ngoài đời có điểm `nen` ≥ p99 của tệp thật tự nhiên). P0 — ngưỡng và bộ hiệu chỉnh xác suất phải dựng lại sau khi học lại; Req 2 trên bộ cào sẽ tụt vài điểm vì lý do nêu trên. P2 — cấp vector gộp của tệp cào (`.tmp_v6/cache/p2_gop_scrape*.npz`, trích bằng `lanes/P2/dau_ca_tep/trich_gop.py`) và danh sách fold.
- **Cách quay lại nếu không ổn:** giữ `heads_final_h2*.joblib` hiện tại; đầu mới mang tag khác.
- **Câu hỏi cho P0:**
  1. Bộ cào vừa là tập kiểm thử vừa được đem học (đúng fold): sau khi P3 học, vu oan «ngoài đời» đo ở đâu? P2 đề nghị: giữ riêng một số nhóm kênh không bao giờ đem học, và P2 cào thêm kênh mới để làm tập đo.
  2. Có cho P2 gửi thẳng P3 gói vector + fold này không, hay đi qua P0?
- **Tái tạo:** `python lanes/P2/dau_ca_tep/hoc_lai_giong.py` (khoảng 4 phút, 4 luồng CPU) sau khi có vector từ `trich_gop.py` (GPU, 8 phút).
- **P0 duyệt:**

## Việc 2 — Kho phân vị tệp thật ngoài đời cho hồ sơ

- **Lane / người đề xuất:** P2 / Nhật
- **Muốn đổi gì:** hồ sơ (K9) so dấu hiệu với kho dựng từ ghi âm thật ngoài đời (`experts/P2/kho_that_v1/`) thay cho kho 400 tệp thật tự nhiên.
- **Vì sao:** với kho hiện tại, 52 % tệp thật tiếng Việt ngoài đời bị ghi «bất thường» về sàn nhiễu (kỳ vọng 10 %): nền của ghi âm ngoài đời yên hơn tệp tự nhiên 14 dB (trung vị −59,9 so với −45,8 dB). Điểm khử ồn cả tệp: 41 % bị ghi «bất thường». Bảng đủ ở `experts/P2/kho_that_v1/README.md`.
- **Đã có:** hai tệp cùng khoá, cùng dạng với thứ sản phẩm đang đọc (`refbank_signals.json`, mục `refs`); 588 tệp thật nguyên bản (vi 285 / 8 nhóm kênh, en 303 / 20 nhóm kênh) + 1 672 tệp phủ sáu hàng «Nhãn 01 phủ những gì», hàng nào cũng ≥ 10 tệp và ≥ 5 người nói.
- **Chưa xong:** bảng điểm chuyên gia chấm bằng fp32, phải chấm lại bằng int8 trước khi gắn; nhãn mới là «01 có khả năng»; hàng 1–5 giả lập bằng ffmpeg, chưa qua ứng dụng thật.
- **Ảnh hưởng tới lane khác:** P1 — số «phân vị so với tệp thật» và cờ «bất thường» trong hồ sơ đổi; nhãn tệp không đổi. P0 — nếu đồng ý thì P2 cần biết tệp nào P0 muốn thay (tệp `refbank_signals.json` chung, hay đường dẫn riêng trong gói).
- **Câu hỏi cho P0 / P1:** kho dựng từ bộ cào (tập kiểm thử) nhưng chỉ dùng để hiển thị phân vị, không đặt ngưỡng — cách dùng này có được không?
- **Cách quay lại nếu không ổn:** giữ tệp cũ; kho mới nằm riêng trong `experts/P2/`.
- **P0 duyệt:**

## Việc 3 — Đặt ngưỡng bốn kênh đoạn trên cả tệp thật ngoài đời

- **Lane / người đề xuất:** P2 / Nhật
- **Muốn đổi gì:** khi đặt ngưỡng ghép, xoá, khử ồn đoạn, đổi giọng đoạn, gộp thêm tệp thật của `scrapevi` / `scrapeen` (nhóm kênh khác fold) vào tập tệp thật; giữ nguyên luật phân vị và ngân sách (1 % / 1 % / 3 % / 3 %). Không mô hình nào phải học lại.
- **Vì sao:** mô phỏng bằng đúng hàm giải mã dòng của hệ thống (`detect.decode_file`, `fusion.decode_regions`) và chỉnh ngưỡng theo độ dài như sản phẩm. Với ngưỡng sản phẩm, mô phỏng cho đúng nhãn lượt e2e ở 2 131 / 2 134 tệp.

| Ngưỡng kênh đoạn | Cào: vu oan tệp thật | Cào: Req 2 | Tự nhiên: vu oan 01 gốc vi · en | Tự nhiên: Req 2 vi · en |
|---|---|---|---|---|
| Hiện tại (chỉ tệp thật tự nhiên) | 83/622 = 13,3 % | 913/1512 = 60,4 % | 8,0 · 6,5 % | 53,7 · 74,0 % |
| Gộp thêm tệp thật cào | 70/622 = **11,3 %** | 904/1512 = 59,8 % | 6,9 · 4,7 % | 52,6 · 70,7 % |
| Gộp thêm tệp thật cào + đầu đổi giọng học lại (việc 1) | 63/622 = **10,1 %** | 893/1512 = 59,1 % | — | 53,8 · 71,2 % |

  Lợi nằm ở hai kênh 02 đoạn: đổi giọng đoạn 27 → 20 tệp thật bị báo, khử ồn đoạn 19 → 15, tỷ lệ bắt đúng loại gần như giữ (80 → 77 % và 76 → 76 %).
- **Ô tụt:** Req 2 tập tự nhiên −1,1 điểm (vi), −3,3 điểm (en); Req 2 bộ cào −0,6 điểm.
- **Giới hạn:** bộ cào là tập kiểm thử (thăm dò); cột tự nhiên tính đầu cả tệp theo luật điểm, không có hiệu chỉnh xác suất; bỏ qua luật tối đa 2 dòng mỗi khúc (lệch 3 tệp); điểm tệp cào từ GPU fp32. Cả việc 1 và việc 3 cộng lại vẫn còn 10 % vu oan ngoài đời — xa đích 3 %.
- **Đã thử và bác:** chuẩn hoá điểm theo điều kiện ghi (dự đoán mức điểm của tệp thật từ vector gộp rồi đặt ngưỡng trên phần dư) — làm đầu đổi giọng cả tệp mất khả năng (bắt 68 → 1 % trên bộ cào) và không giúp kênh đoạn. Lấy ngưỡng cao hơn giữa hai tập — vu oan còn 8,2 % nhưng mất 5,7 điểm Req 2.
- **Ảnh hưởng tới lane khác:** P0 — đổi tệp ngưỡng và `lencal`; P3 / P4 — phát hiện của kênh mình trên tập tự nhiên giảm nhẹ ở ngưỡng mới.
- **Cách quay lại nếu không ổn:** giữ `thresholds_v9F.json`; tệp ngưỡng mới mang tên khác.
- **Tái tạo:** `python lanes/P2/chuan_hoa/nguong_ngoai_doi.py` (vài giây; cần lượt e2e `_p2_scrape_all_gpu`).
- **P0 duyệt:**

### Câu hỏi kèm theo — ngưỡng kênh khử ồn đoạn đang lệch giữa `ghep_thu` và sản phẩm?

- `thresholds_v9F.json` ghi ngưỡng khử ồn đoạn 0,416 (vi) và 0,545 (en). Ngưỡng này trùng với ngưỡng P2 tính trên tệp thật **không gồm** nhóm WebRTC NS ≤ 2 vừa đổi nhãn sang 01.
- Tính lại bằng `fuse9.Ctx9.export_thresholds(0.01, 0.03, 0.005, 0)` với manifest trong gói P2 thì ra **1,0** ở cả hai ngôn ngữ: 139 tệp vi và 79 tệp en đổi nhãn nay nằm trong tập «tệp thật», và 82 / 139 (vi), 34 / 79 (en) có điểm khử ồn đoạn ≥ 0,99.
- Nếu đúng như vậy: `ghep_thu` (tự tính ngưỡng) đang chạy với kênh khử ồn đoạn gần như tắt, còn sản phẩm chạy với ngưỡng 0,42 / 0,55; và chạy lại `fuse9 thr` sẽ tắt kênh này. Xin P0 xác nhận P2 hiểu đúng, và cho biết số Req 4 nào là số chuẩn để P2 so.
