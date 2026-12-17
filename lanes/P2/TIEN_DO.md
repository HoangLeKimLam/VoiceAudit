# P2 — Tóm tắt tiến độ (cập nhật 18/12/2026)

Người làm: Nhật (P2) cùng Claude. Lane P2 giữ nhãn 01: ghi âm thật, truyền tải qua ứng dụng, cổng 01, kho tệp thật, bộ âm cứng. Tệp này gom lại toàn bộ tiến độ từ 12/11 tới nay. Số liệu và cách đo chi tiết nằm trong các báo cáo theo đợt: `BAO_CAO_1211.md`, `BAO_CAO_2611.md`, `BAO_CAO_2711.md`, `BAO_CAO_2811.md`, `BAO_CAO_2911.md`, `BAO_CAO_3011.md`, `BAO_CAO_0212.md`, `BAO_CAO_0312.md`, `BAO_CAO_1212.md`.

## Tóm tắt

- **Đã có:** bộ âm cứng v3 (319 tệp, 13/12, thay v2; thêm `p2x_caoen`), kho phân vị tệp thật ngoài đời v3 (2 174 tệp, 13/12, thay v2; thêm `p2x_caoen`; không có nhóm giữ riêng), bộ lành tính ghép cặp (1 860 tệp, 31 điều kiện), bộ ghi âm thật tiếng Việt mới `p2x_caovi` (273 tệp, 37 nhóm kênh mới). Mọi bộ đều qua `kiem_bo --moi` và `lockbox check`.
- **Ghi âm thật tiếng Việt:** từ 8 lên **45 nhóm kênh** (đích ≥ 30). Đã tải hết các kênh đã chọn.
- **Ghi âm thật tiếng Anh (12/12):** thêm bộ `p2x_caoen`, 47 nhóm kênh mới (379 tệp, dựng lại 13/12 sau lô tải cuối; ngoài 12 nhóm `scrapeen` dùng được). Đưa vào quần thể ngưỡng «max» thì ở ns3 vu oan `scrapeen` ngoài đời còn 1,3 %, Req 4 naten 1,1 %, nhưng Req 2 naten mất 12,1 điểm.
- **Hiểu được vu oan tới đâu:** vu oan trên ghi âm thật chủ yếu thuộc về chính bản ghi gốc, không do biến đổi lành tính. Nó tập trung ở các nguồn mô hình chưa thấy (VSS trong natvi, ghi âm cào). Bốn cách xử lý sau khi các kênh đã chấm điểm đều đổi vu oan lấy phát hiện với tỷ giá xấu. Hai cách có lợi là cho mô hình học thêm tệp thật ngoài đời, và đặt ngưỡng kênh đoạn có tính cả tệp thật ngoài đời.
- **Chưa đạt:** Req 4 ≤ 3 % và vu oan ngoài đời ≤ 8 % mỗi cơ chế. Cổng 01 bản 1 (02/12) đạt AUC 0,85 / 0,94, đích 0,98; đã đóng gói `experts/P2/cong01_v1/`, chưa nộp (chờ P0 trả lời ba câu).
- **Chưa có gói nào được P0 ghép vào sản phẩm.** Ba đề xuất đang chờ P0 trả lời.

## 1. So với đích của P2

| Đích (`lanes/P2/CLAUDE.md` mục 2) | Hiện tại | Trạng thái |
|---|---|---|
| Req 4 ≤ 3 % trên natvi / naten (ngân sách 3 %) | nhãn cũ: vi 7,0 % · en 3,8 % (baseline tái tạo khớp tài liệu). Nhãn đã sửa (câu 7), ns3: vi 4,9 % · en 3,2 %; ngưỡng «max»: vi 4,2 % · en **1,6 %**; «max» bỏ VSS: vi **1,0 %** (06/12, `lanes/P2/tham_do/KET_QUA_NATVI_MAX.md`). Vu oan vi còn lại: 30 / 35 tệp là VSS, cùng một người nói, chủ yếu do kênh ghép | en đạt với «max»; vi chưa đạt (vướng VSS). 13/12: «max» + `p2x_caoen`, ns3: en **1,1 %** |
| Vu oan ghi âm thật ngoài đời, mỗi cơ chế ≤ 8 % | bộ cào cũ 13,2 % (GPU fp32); 45 nhóm tiếng Việt gộp 9,1 % (khoảng 95 %: 5,4–13,0). 12/12, tiếng Anh `scrapeen` với «max» + `p2x_caoen`: ns3 **1,3 %** (0,0–3,7), F **7,0 %** | en đạt ở ns3 (12 nhóm, dao động lớn); vi và F chưa đạt |
| Cổng 01: AUC ≥ 0,98, ≤ 10 % tệp thật bị báo, Req 2 tụt ≤ 5 điểm | bản 1 (02/12, biến thể C): AUC 0,848 (vi) / 0,936 (en) trên tập tự nhiên, 0,861 / 0,909 ngoài đời; tệp thật tự nhiên bị báo vi 18,6 % (fold VSS) / en 10,3 %; ở cùng vu oan, en bắt nhiều hơn không cổng, vi tự nhiên kém khoảng 4 điểm | chưa đạt AUC; đã đóng gói `experts/P2/cong01_v1/` (02/12) |
| Kho phân vị tệp thật thay kho VIVOS, mỗi hàng ≥ 10 tệp, ≥ 5 người nói | `experts/P2/kho_that_v3/` (13/12): vi 492 tệp / 35 nhóm kênh, en 341 / 35; mọi hàng đạt trừ khử ồn ứng dụng en (7 tệp) | gần đạt; chưa gắn vào sản phẩm (cần chấm lại bằng int8) |
| Bộ âm cứng cấp cho P3 / P4 / P5 | `experts/P2/am_cung_v3/` (13/12): 319 tệp (99 bị báo nhầm, 220 sát ngưỡng), 58 nhóm kênh (P3 302, P4 23, P5 0), kèm vector và fold; v2 (245 tệp) còn nguyên trong v3 | đã dựng; thư v3 đã viết (`lanes/DE_XUAT/1712_P2_gui-P3-P4-am-cung-v3.md`), chưa gửi; chưa gửi âm thanh |
| Ghi âm thật tiếng Việt ≥ 30 nhóm kênh | 45 nhóm (8 trong `scrapevi` + 37 trong `p2x_caovi`) | đạt |

Mức đạt Req 1–5, 9 của hệ thống hiện tại trên ghi âm thật ngoài đời (cào cũ và 37 nhóm mới, đo 30/11): `lanes/P2/tham_do/KET_QUA_CONSTRAINT.md`. Không chỉ tiêu nào đạt chắc trên tiếng Việt; trên 37 nhóm mới vu oan 5,5 % (3,4–8,9), bắt tệp sửa 52,6 %. Thêm 14/12, 47 nhóm tiếng Anh mới (`p2x_caoen` + `p2x_caoensua`): macro-F1 0,695, bắt tệp sửa 67,0 %, đáng tin 95,4 %, vu oan 11,3 % (8,4–14,9), ra 04 9,7 % — không chỉ tiêu nào đạt.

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

### 27–29/11 — Cào thêm kênh tiếng Việt, bộ `p2x_caovi` (`BAO_CAO_2811.md`, `BAO_CAO_2911.md`)
- Chạy đúng chuỗi cào `v6/scrape` của nhóm, không sửa mã chuỗi. Các lớp bọc ở `lanes/P2/cao/` giới hạn mỗi bước vào đúng các kênh mới; bộ `scrapevi` và host của nhóm không bị đụng tới.
- **Phễu:** 1 223 kênh tìm được → bỏ 144 kênh thuộc tập khoá → chọn tay 81 kênh không chuyên dưới 10 nghìn đăng ký → tải 189 tệp / 74 kênh → **46 tệp / 37 kênh qua lọc nội dung**. Bộ lọc chỉ cho qua khoảng 25 % tệp, chủ yếu loại vì «quá nhiều vết cắt». YouTube chặn hai lần ở lượt đầu (27–28/11); hai lô bổ sung 29/11 ở 1 MB/s không bị chặn.
- **Bộ `p2x_caovi`** (dựng lại 29/11; bản 28/11 đã chuyển sang `_quarantine`): 273 tệp bản gốc, 0,93 giờ, 37 nhóm kênh mới, 46 video, giấy phép CC BY; fold 1–4 (fold 0 là tập khoá).
- **Vu oan** (v9F, điểm F, GPU fp32):

| Bộ | Nhóm kênh | Vu oan (02 / 03) | 04 vùng xám |
|---|---|---|---|
| `scrapevi` bản gốc (cũ) | 8 | 12,6 % (7,4–19,1) | 14,4 % |
| `p2x_caovi` bản 29/11 | 37 | 5,5 % (2,1–9,6) | 13,2 % |
| Gộp | 45 | 9,1 % (5,4–13,0) | 13,8 % |

  Mọi ca vu oan trên bộ mới đều bị gán 02, từ các đầu khử ồn và đổi giọng; không ca nào bị gán 03. Hai khoảng tin cậy chồng nhau, nên chưa kết luận được là kênh mới ít bị vu oan hơn.
- **Kiểm lại «học thêm tệp thật» trên 37 nhóm mới** (`lanes/P2/dau_ca_tep/KET_QUA_NHOM_MOI.md`): bản sao đầu đổi giọng học thêm tệp thật cào cũ vu oan 0 / 273 tệp của nhóm chưa thấy, so với 12 / 273 khi không thêm, ở cùng mức bắt trên tập tự nhiên. Phần vu oan còn lại trên bộ mới đều do đầu khử ồn.

### 30/11 — Bản sửa 02 / 03 trên nhóm kênh mới (`BAO_CAO_3011.md`)
- **Bộ `p2x_caovisua`:** 966 bản sửa (7 loại × 138) từ 37 nhóm mới. Công cụ 02 do P2 dựng lại (gói P2 thiếu `v6/tools/backends.py`); bộ đối chứng `p2x_doichung02` cho thấy điểm trùng bản của nhóm (tương quan 1,00 trên 227 cặp).
- **Mức bắt trên nhóm mới gần bằng nhóm cũ** (51,8 % so với 55,4 %, trung bình đều 7 loại), trừ đầu đổi giọng cả tệp kém rõ (47,8 % so với 62,2 %).
- **«Học thêm tệp thật» chỉ chỉnh mức, không tách giỏi hơn**, nay khẳng định trên nhóm chưa thấy: vu oan 4,4 → 0 % nhưng bắt đổi giọng 57,8 → 44,4 %; AUC giữ khoảng 0,92; ở cùng mức vu oan, các biến thể bắt như nhau.
- **Hai đầu cả tệp học cặp đối chứng + vector ba tầng: tách tốt hơn một ít** (`lanes/P2/dau_ca_tep/KET_QUA_CAP.md`). Rõ nhất ở đầu khử ồn tiếng Anh (+21 điểm mức bắt ở vu oan 3 %, trên bản sửa của nhóm); ở tiếng Việt chỉ thấy trên bản sửa do P2 sinh. Mô phỏng hệ thống trên 37 nhóm mới: thêm 1–5 điểm Req 2 ở cùng mức vu oan. Phần giảm vu oan (5,5 % → khoảng 1–2 %) đến từ việc đặt ngưỡng trên cả tệp thật ngoài đời, không phải từ cách học, và nó làm mức bắt trên tập tự nhiên giảm. Báo P0 / P3: `lanes/DE_XUAT/3011_P2_cap-doi-chung-cho-dau-ca-tep.md`.

### 02/12 — Làm theo trả lời của P0, ngưỡng gộp / max cho 6 kênh (`BAO_CAO_0212.md`)
- **P0 đã trả lời cả 21 câu (01/12, thư ngoài git).** Đã làm:
  - sửa nhãn 424 bản ghi khử ồn một đoạn về 02 (câu 7);
  - giữ riêng 12 nhóm kênh tiếng Anh làm tập đo chung (câu 3; danh sách `lanes/P2/nguong_gop/GIU_RIENG.md`);
  - đặt `v6/tools/backends.py` vào kho (câu 5);
  - so int8 / fp32 theo cặp (câu 6);
  - sửa hai thư gửi P3 / P1 (câu 21).
- **Ngưỡng có tính ghi âm ngoài đời** (`lanes/P2/nguong_gop/KET_QUA_NGUONG_GOP.md`). Công cụ giải mã lại tái tạo đúng nhãn e2e ở 3 380 / 3 381 tệp. Ở điểm F, cách «max» (max của ngưỡng tự nhiên và ngưỡng ngoài đời) hạ vu oan ngoài đời so với sản phẩm hiện tại:
  - vi cũ: 12,8 → 7,2 %;
  - vi mới: 4,8 → 2,4 %;
  - en: 16,6 → 10,2 %.

  Req 2 giảm 4–8 điểm, chủ yếu ở đổi giọng cả tệp. Cách «gộp» theo đúng chữ câu 2 hạ ngưỡng ghép / xoá tiếng Việt, nên vu oan natvi không giảm; P2 đề nghị P0 chọn «max».
- **int8 so với fp32:** khoảng 7 % tệp đổi nhãn (chủ yếu 01 ↔ 04), Req 4 lệch ≤ 1 điểm.
- **Phát hiện:** 12 nhóm tiếng Anh vừa giữ riêng có trong các gói đã giao: âm cứng v1 17 tệp, kho phân vị v1 484, `p2xlanhen` 372. Các bản v2 sẽ bỏ.
- **Cổng 01 bản 1** (đợt 2, chỉ GPU; `lanes/P2/cong01/`, `BAO_CAO_0212.md` mục 7). Cổng học thêm ghi âm ngoài đời. AUC tăng: tự nhiên 0,78 → 0,85 (vi), 0,90 → 0,94 (en); ngoài đời 0,80 → 0,86 (vi), 0,86 → 0,91 (en). Quét ngân sách cho thấy, ở cùng mức vu oan:
  - cổng giúp tập tự nhiên tiếng Anh;
  - cổng giúp ghi âm ngoài đời tiếng Việt khi cần vu oan rất thấp;
  - cổng làm tập tự nhiên tiếng Việt kém khoảng 4 điểm, do fold VSS;
  - cổng gần như không đổi ghi âm ngoài đời tiếng Anh.
- **Gói `experts/P2/cong01_v1/`** (đợt 3, chỉ GPU; `BAO_CAO_0212.md` mục 8). Gói gồm `score.py` chạy numpy, `signs.py`, trọng số 5 fold × 3 hạt giống, OOF H3 đủ 9 010 id goc, thẻ và test 14/14. Tách tệp thật bị cổng báo theo nguồn: VSS (fold 0) bị báo 39,5 %, các nguồn vi khác 6,0 %. Vì vậy tỉ lệ 18,6 % đến từ một nguồn mô hình chưa từng thấy, không phải lỗi luật cổng.

### 03/12 — Bộ âm cứng v2, kho phân vị v2 (`BAO_CAO_0312.md`)
- **Bộ âm cứng v2** `data_labels/v6/p2xamcung2/` (245 tệp, 92 MB, vector gộp kèm theo): 75 tệp bị báo nhầm và 170 tệp sát ngưỡng; bỏ nhóm giữ riêng, thêm 27 nhóm tiếng Việt mới. Đạt `kiem_bo --moi` và `lockbox check`.
- **Kho phân vị v2** `experts/P2/kho_that_v2/`: vi 492 tệp / 35 nhóm kênh, en 150 / 12; không có nhóm giữ riêng.
- **Rà mã:** `meta.fold` của bộ cào gốc là số cũ (v2 đã sửa; v1 có 64 / 82 bản ghi lệch, đã báo P3).

### 11–12/12 — Cào kênh tiếng Anh, bộ `p2x_caoen` (`BAO_CAO_1212.md`)
- Chuỗi cào `lanes/P2/cao/` nhận `P2_LANG=en` (mặc định vi không đổi); thêm luật khoá người nói tiếng Anh và chốt `kiem_khong_khoa` trước khi ghi host / manifest.
- **Phễu:** 2 119 kênh → bỏ 761 kênh tập khoá → chọn tay 68 kênh không chuyên → 5 lô tải, 126 tệp / 64 kênh, hết kế hoạch, không bị chặn → **66 tệp / 49 kênh qua lọc nội dung** (37,3 h).
- **Bộ `p2x_caoen`** (dựng lại 13/12 sau lô 5; bản 251 và 337 tệp đã chuyển sang `_quarantine`): 379 tệp bản gốc, 47 nhóm kênh, 64 video, 1,29 giờ, fold 1–4; ĐẠT `kiem_bo --moi` và `lockbox check`. Chưa có luật nhóm giữ riêng.
- **Ngưỡng «max» có thêm bộ này:** ns3 — vu oan `scrapeen` 5,7 → 1,3 %, Req 4 naten 1,6 → 1,1 %, Req 2 naten −4,4 điểm. F — vu oan 10,2 → 7,0 %, Req 4 naten 2,7 → 4,2 %: số 2,7 % cũ do 4–5 tệp FOSDEM đẩy ngưỡng kênh `den` lên 0,96, quần thể lớn thì mất. Kết luận: chốt «max» ở ns3.
- **Kho phân vị v3** `experts/P2/kho_that_v3/` (13/12): thêm `p2x_caoen`, bỏ 23 / 46 nhóm giữ riêng theo cùng luật crc32 → en 341 tệp / 35 nhóm kênh (v2: 150 / 12), tổng 2 174 thành viên. Với kho tự nhiên hiện tại, khoảng 11 % tệp thật tiếng Anh ngoài đời có điểm `giong` / `voi` ≥ p99 (kỳ vọng 1 %).
- **Bộ âm cứng v3** `data_labels/v6/p2xamcung3/` (13/12, mã `lanes/P2/am_cung/dung_am_cung_v3.py`): 319 tệp = 245 của v2 + 74 tệp `p2x_caoen` (24 bị báo nhầm, 50 sát ngưỡng, 22 nhóm kênh); nhãn `p2x_caoen` giải mã lại bằng cùng ngưỡng F đã lưu (kiểm trên tệp cũ khớp 100 %); bỏ 24 / 47 nhóm giữ riêng (tính cả nhóm chỉ có tệp K1 04; kho phân vị đếm 23 / 46 vì chỉ xét tệp được chấm); đạt `kiem_bo --moi` và `lockbox check`.

### 14/12 — Bản sửa 02 / 03 trên 47 nhóm kênh tiếng Anh mới (`p2x_caoensua`)
- `lanes/P2/cao/dung_ban_sua.py` nhận `P2_LANG=en` (mặc định vi không đổi; thêm chốt tập khoá trên nhóm host). Bộ `data_labels/v6/p2x_caoensua/`: 1 337 tệp = 7 loại × 191, 47 nhóm, 64 video; ĐẠT `kiem_bo --moi`, `lockbox check` ok. E2e GPU fp32 tag `_p2_caoensua_gpu` 1 337/1 337, không lỗi.
- **Đo** (`lanes/P2/tham_do/bat_sua_en.py` → `KET_QUA_BAT_SUA_EN.md`; 1 298 tệp tính, bỏ 30 K1 04 và 9 tệp LID ra vi):

| ns3 | `scrapeen` cũ (12 nhóm, 251 tệp) | `p2x_caoensua` (47 nhóm) |
|---|---|---|
| tự nhiên | 69,3 % | 57,1 % (53,3–60,8) |
| «max», 3 bộ | 61,4 % | 48,7 % (45,3–52,3) |
| «max», 4 bộ | 56,2 % | 44,2 % (41,1–47,8) |

  Nhóm mới bị bắt ít hơn khoảng 12 điểm ở mọi cách đặt ngưỡng, cả loại 03 (cùng hàm của nhóm), nên `scrapeen` làm số Req 2 ngoài đời tiếng Anh trông khá hơn thực tế. Cái giá của «max» ở ns3 trên nguồn chưa thấy: −8,4 điểm (3 bộ), −12,9 điểm (4 bộ). Đã thêm vào thư `1212_P2_chot-nguong-max-o-ns3.md` (chưa gửi).

### 14/12 — «max» nới ngân sách phía ngoài đời (hệ số k)
- Ý: «max» dùng cùng ngân sách mỗi kênh cho tệp ngoài đời như tập tự nhiên (ns3 ≈ 2,5 % tổng), chặt hơn đích ≤ 8 %. Thử phân vị phía ngoài đời ở k·q, k = 0 (tự nhiên), 1 («max», 3 bộ cũ), 1,5, 2, 3, 4. Đo sạch trên `p2x_caoen` (vu oan) và `p2x_caoensua` (bắt bản sửa), không nằm trong quần thể ở mọi k (`lanes/P2/tham_do/max_noi.py` → `KET_QUA_MAX_NOI.md`; reviewer: không lỗi, 3 góp ý nhỏ đã sửa).

| ns3 | Vu oan `p2x_caoen` | Bắt `p2x_caoensua` | Req 4 natvi | Req 4 naten | Req 2 naten |
|---|---|---|---|---|---|
| tự nhiên | 8,0 % (4,9–11,5) | 57,1 % | 4,9 % | 3,2 % | 60,0 % |
| k = 1 («max» cũ) | 4,6 % | 48,7 % | 4,2 % | 1,6 % | 52,3 % |
| k = 2 | 5,4 % | 50,4 % | 4,7 % | 1,8 % | 54,6 % |
| k = 3 | 5,9 % | 51,7 % | 4,7 % | 2,7 % | 56,5 % |

- **Nới không cho điểm tốt hơn, chỉ trượt dọc cùng một đường đánh đổi.** Mỗi điểm vu oan ngoài đời giảm được tốn khoảng 2,5 điểm bắt bản sửa ở mọi k (tự nhiên → k = 1: −3,4 / −8,4; → k = 3: −2,1 / −5,4). «max» là một điểm trên đường đó, không phải luật tốt hơn.
- Ở ns3, **ngưỡng tự nhiên đã cho vu oan 8,0 % trên nguồn tiếng Anh chưa thấy** — đúng mức đích (khoảng tới 11,5 %), Req 4 naten 3,2 %. Ở F thì không: tự nhiên 15,8 %, chỉ k = 1 xuống dưới 8 % (7,2 %).
- «max» gần như không giúp Req 4 natvi (4,9 → 4,2–4,7 % ở ns3); phần còn lại là VSS, đúng như các báo cáo trước.
- Hệ quả cho thư `1212_P2_chot-nguong-max-o-ns3.md`: P0 chọn một điểm trên đường đánh đổi, không phải chọn «max» hay không. Đã thêm vào thư (chưa gửi). Không chọn k trên số này (tập kiểm thử).

### 14/12 — Cổng 01 trên 47 nhóm kênh tiếng Anh mới (`lanes/P2/cong01/cong_v2.py` → `KET_QUA_CONG_V2.md`)
- Biến thể C của bản 1 (điểm kênh, mạng hai lớp), học lại: **v1** = tự nhiên + bộ cào cũ; **v2** = thêm `p2x_caoen` + `p2x_caoensua` trừ 24 nhóm luật crc32 sẽ giữ (tập đo sạch của v2). Reviewer: không rò rỉ; bản sửa và bản gốc cùng nhóm, cùng fold, cùng phía giữ riêng.
- **Cổng bản 1 giữ được trên nguồn chưa thấy:** AUC 0,884 trên 47 nhóm mới (ngoài đời cũ en 0,909). Nhưng báo 18,8 % tệp thật mới (đích ≤ 10 %), bắt 80,1 % bản sửa.
- **Cắm cổng tốt hơn «max» nhiều trên tiếng Anh ngoài đời** (ngưỡng kênh tự nhiên, mọi nhóm mới, nguồn chưa thấy với v1):

| | Vu oan `p2x_caoen` | Bắt `p2x_caoensua` | Req 4 / Req 2 naten | Req 4 / Req 2 natvi |
|---|---|---|---|---|
| ns3, không cổng | 8,0 % | 57,1 % | 3,2 / 60,0 % | 4,9 / 44,8 % |
| ns3, cổng v1 | 5,4 % | 55,5 % | 2,7 / 59,3 % | 4,2 / 39,9 % |
| ns3, «max» cũ (để so) | 4,6 % | 48,7 % | 1,6 / 52,3 % | 4,2 / 37,9 % |
| F, không cổng | 15,8 % | 71,0 % | 7,1 / 71,2 % | 9,6 / 56,1 % |
| F, cổng v1 | 8,8 % | 66,0 % | 4,0 / 69,2 % | 7,3 / 48,6 % |
| F, «max» cũ (để so) | 7,2 % | 57,6 % | 2,7 / 60,8 % | 7,5 / 51,4 % |

  Tỷ giá của cổng trên tiếng Anh: khoảng 0,6–0,7 điểm bắt cho mỗi điểm vu oan ngoài đời, so với 2,5 của «max». Trên naten cổng gần như miễn phí (Req 2 −0,7 điểm ở ns3). **Tiếng Việt thì không:** Req 2 natvi mất 4,9 điểm (ns3) và 7,5 điểm (F) để đổi 0,7–2,3 điểm Req 4 — như bản 1 đã thấy.
- **Học thêm nhóm mới không giúp:** v2 trên 24 nhóm giữ AUC 0,896 so với v1 0,890; vu oan / bắt sau khi cắm gần như trùng. Nút thắt của cổng là đặc trưng (chỉ dùng lại điểm kênh), không phải thiếu dữ liệu ngoài đời tiếng Anh. Không cần đóng gói lại `cong01_v1`.
- Hệ quả cho câu 1 của thư `0312_P2_goi-cong01-v1-va-cau-hoi.md` (bật cổng cả hai ngôn ngữ hay chỉ en): số mới ủng hộ **bật cổng cho en**, và dùng cổng thay «max» cho en. Thư 0312 đã gửi nên không sửa; số này ghi vào thư `1212_P2_chot-nguong-max-o-ns3.md` (chưa gửi).

### 14/12 — Đường đánh đổi của cổng 01 (`lanes/P2/cong01/cong_quet_v2.py` → `KET_QUA_CONG_QUET_V2.md`)
- Quét ngưỡng cổng v1 (phân vị Q trên tệp thật, Q cao = cổng gỡ nhiều hơn), hai quần thể đặt ngưỡng: chỉ tự nhiên («tn») và thêm tệp thật ngoài đời bộ cũ («gop», câu 2 của thư 0312). Đo trên 47 nhóm tiếng Anh mới, nguồn chưa thấy ở mọi hàng. Reviewer: không lỗi.

| Cùng mức vu oan | Vu oan `p2x_caoen` | Bắt `p2x_caoensua` | Req 4 / Req 2 naten | Req 4 / Req 2 natvi |
|---|---|---|---|---|
| ns3, «max» cũ | 4,6 % | 48,7 % | 1,6 / 52,3 % | 4,2 / 37,9 % |
| ns3, cổng tn 95 % | 4,3 % | 53,0 % | 2,4 / 56,9 % | 3,3 / 35,2 % |
| F, «max» cũ | 7,2 % | 57,6 % | 2,7 / 60,8 % | 7,5 / 51,4 % |
| F, cổng tn 95 % | 6,2 % | 61,2 % | 3,2 / 64,9 % | 4,6 / 41,0 % |

- **Tiếng Anh: ở cùng mức vu oan ngoài đời, cổng bắt hơn «max» khoảng 4 điểm** (ns3 53,0 so với 48,7 %; F 61,2 so với 57,6 %) và Req 2 naten hơn 4–5 điểm. Đổi lại Req 4 naten cao hơn «max» (2,4 so với 1,6 % ở ns3; ở F 3,2 % vượt đích 3 %).
- **Tiếng Việt: cổng kém «max» về Req 2** (ns3 35,2 so với 37,9 %; F 41,0 so với 51,4 %), nhưng Req 4 natvi thấp hơn (3,3 so với 4,2 % ở ns3).
- **Ngưỡng cổng tính thêm tệp ngoài đời («gop») chỉ là một điểm khác trên cùng đường**: gop 95 % cho 3,5 % / 51,5 % ở ns3, tỉ giá vẫn khoảng 1; không có lợi riêng. Trả lời câu 2 của thư 0312: không cần.
- **Ngưỡng cổng không giữ được «≤ 10 % tệp thật bị báo» trên nguồn chưa thấy**: Q 90 % báo 18,8 % tệp thật mới, Q 95 % báo 9,9 % — gấp đôi mức danh nghĩa.

### 15/12 — Nới kênh rồi lọc bằng cổng chặt (`lanes/P2/cong01/noi_kenh.py` → `KET_QUA_NOI_KENH.md`)
- Ý: nới ngân sách sáu kênh để có nhiều ứng viên, rồi cổng 01 (v1, không học 47 nhóm mới) lọc chặt. Điểm vận hành chọn chỉ trên OOF tự nhiên: Req 4 ≤ 3 %, Req 2 cao nhất; bên «không cổng» được 30 ngân sách, bên «có cổng» 24 cấu hình.

| Điểm chọn, tiếng Anh | Req 4 / Req 2 naten | Vu oan `p2x_caoen` | Bắt `p2x_caoensua` | Đúng cả nhãn 02 / 03 |
|---|---|---|---|---|
| không cổng («mịn 14», gần ns3) | 2,9 / 58,4 % | 7,5 % | 56,2 % | 54,6 % |
| 8 × F + cổng 97 % | 2,9 / 66,7 % | 6,2 % | 60,9 % | 56,9 % |

- **Tiếng Anh: bắt thêm 4,6 điểm (+1,2 đến +8,0)** trên 47 nhóm chưa thấy; vu oan −1,3 điểm (−4,7 đến +1,8, chưa chắc). Naten Req 2 +8,3 điểm ở cùng Req 4. Đúng cả nhãn chỉ +2,3 điểm.
- **Lợi nằm ở loại 03, loại 02 bị mất:** xoá lời 24,6 → 51,3 %, ghép thay 66,8 → 85,3 %, ghép chèn 66,0 → 82,4 %; nhưng khử ồn cả tệp 34,3 → 15,5 %, đổi giọng một đoạn 86,6 → 76,9 %, đổi giọng cả tệp 43,8 → 38,9 %.
- Trên 47 nhóm mới, nới quá F không thêm gì ở mức vu oan 6,2 %: F + cổng 95 % bắt 61,2 %, 4 × F + cổng 97 % bắt 60,9 %.
- **Tiếng Việt không lợi:** natvi có cổng 32,3 %, không cổng 36,9 % ở cùng Req 4 ≤ 3 %.
- Giới hạn: không mù (cổng và một phần lưới đã xem trên 47 nhóm này 14/12); lượt đầu cho +10,1 điểm vì bên không cổng chỉ có 6 ngân sách, số đó đã bỏ. Reviewer xem bản đầu; phần bổ sung sau đó chưa review lại.
- **Hướng kế tiếp:** chỉ cho cổng lọc các kênh 03 đã nới, giữ kênh 02 ở ngưỡng chặt không qua cổng; vẫn chọn điểm trên OOF tự nhiên.

### 17/12 — Ghép đầu học cặp với cổng 01; số đo âm thanh mới; thư âm cứng v3
- **Tiếng Anh: đầu cả tệp học cặp + cổng 01 trên mọi kênh là cấu hình tốt nhất tới nay** (`lanes/P2/he_de_nghi/KET_QUA_HE.md`). Điểm vận hành chọn trên tập dev, đo trên 47 nhóm kênh chưa thấy: vu oan 6,4 %, bắt bản sửa 65,9 %, Req 1 0,698, Req 3 97,3 %. Mốc chọn cùng luật (đầu cũ, không cổng): 7,0 % / 54,6 % / 0,636 / 96,5 %. Bắt thêm 11,2 điểm (8,0–14,5), vu oan không đổi rõ (−0,5; −4,3 đến +2,8). So với điểm F hiện tại (11,3 % / 67,0 %): gần bằng mức bắt, vu oan bớt gần một nửa. Req 4 naten 2,9 %, Req 2 naten 68,3 %.
- **Tiếng Việt: không cấu hình nào hơn mốc.** Chọn lồng theo fold, Req 4 natvi vẫn 6,8–13,1 %.
- **Bác: cổng chỉ lọc kênh 03.** Ở cùng trần vu oan, nó không hơn cổng trên mọi kênh.
- **Bác: số đo âm thanh mới cho cổng** (`lanes/P2/he_de_nghi/KET_QUA_AM_HOC.md`). 83 số đo (nền ồn, vết codec, phổ khoảng lặng) chỉ tăng AUC 0,873 → 0,884 (khoảng tăng 0,000–0,021). Có ích cho khử ồn cả tệp (0,636 → 0,778), hơi có hại cho loại 03.
- **Vu oan theo cơ chế lành tính** (31 điều kiện, tối đa 36 tệp mỗi ô): số điều kiện đạt ≤ 8 % là 5 ở mốc, 21 với đầu cũ + cổng, 15 với đầu mới + cổng. Chưa đạt ở rớt gói 5 %, tạm dừng, AAC 32, MP3 32, đổi tốc độ.
- **Sửa sai sót của đợt 30/11:** đầu `cap_3t` hồi đó đã học trên các nhóm tiếng Anh giữ riêng (luật cho tiếng Anh có từ 01/12) và nhãn khử ồn trước khi sửa câu 7. Đã học lại sạch (`lanes/P2/he_de_nghi/dau_moi.py`). **Không dùng bản 30/11 để đo trên tập giữ riêng tiếng Anh.**
- **Giới hạn:** tập 47 nhóm đã xem nhiều lần nên không mù; cổng và đầu mới học trên bản sửa cùng bộ công cụ với tập đo, nên mức bắt có thể lạc quan với công cụ lạ; điểm GPU fp32.

### 18/12 — Thử công cụ lạ; tách VSS cho tiếng Việt
- **Với công cụ lạ, cấu hình 17/12 (đầu học cặp + cổng mọi kênh) không hơn mốc rõ ở loại 02** (`lanes/P2/he_de_nghi/KET_QUA_CONG_CU_LA.md`). Giấu từng nhóm họ công cụ khỏi dữ liệu học rồi đo trên đúng họ đó, 47 nhóm tiếng Anh mới; mốc cũng bị giấu như vậy:
  - Bền: sửa một đoạn (đổi giọng 59,1 → 78,0 %, khử ồn 65,8 → 73,8 %).
  - Không bền: sửa cả tệp, kém mốc (đổi giọng 27,6 → 15,7 %, khử ồn 23,2 → 12,7 %).
  - Cộng mọi loại 02: 44,1 → 45,3 %, +1,2 điểm (−2,4 đến +4,6); với công cụ đã học là 50,7 → 59,3 %. Vu oan 5,6 → 5,8 %.
  - Loại 03 không có họ công cụ để giấu nên **chưa được thử với công cụ lạ**. Chỉ biết lợi ở loại 03 (60,0 → 73,9 %) không mất khi cổng học thiếu dữ liệu 02.
- **Đầu cả tệp nói chung yếu với công cụ lạ**, kể cả công thức của đầu sản phẩm (đổi giọng cả tệp: đầu sản phẩm đã học 45,9 %, bản sao cùng công thức bị giấu 27,6 %). Muốn tăng phải thêm họ công cụ vào dữ liệu học; đây là việc của P3.
- **Bác: cổng chỉ lọc kênh đoạn, thả hai đầu cả tệp.** Giữ được sửa cả tệp nhưng mất phần lợi ở sửa một đoạn, cộng lại không hơn mốc ở loại 02 với công cụ lạ (44,2 so với 44,1 %), vu oan 7,1 so với 5,6 %. Với công cụ đã học nó hơn mốc 5,2 điểm, chủ yếu nhờ loại 03, nhưng kém cổng mọi kênh.
- **Tiếng Việt: tách VSS nới được ràng buộc, không làm mô hình tách giỏi hơn** (`lanes/P2/he_de_nghi/KET_QUA_TACH_VSS.md`). Không tính VSS vào ngưỡng và ràng buộc Req 4 thì mốc có Req 2 natvi 41,1 → 48,2 % (cả bộ), bắt bản sửa cào 39,4 → 50,8 %, vu oan cào 3,9 → 7,6 %. Cái giá: Req 4 cả bộ 2,9 → 4,7 %, vu oan VSS 8,6 %. Chọn lồng: Req 4 bỏ VSS vẫn 3,5 %, chưa đạt 3 %. Hệ mới vẫn không hơn mốc ở tiếng Việt. Quyết định tách là của P0.

## 3. Đang chờ nhóm trưởng (P0)

**P0 đã trả lời toàn bộ 21 câu ngày 01/12** (thư `P2_tra_loi_3011.md`, ngoài git; việc đã làm theo: `BAO_CAO_0212.md` mục 1). Còn chờ P0:
- chốt luật ngưỡng ngoài đời («max» hay «gộp»);
- bản `kiem_bo` đã sửa theo luật mới;
- `rules.py` (nếu còn);
- kết luận nghe mù VSS (chờ phiếu của Nhật).

Bảng dưới là các tệp gốc (đã được trả lời qua tệp tổng hợp `lanes/DE_XUAT/3011_P2_cau-hoi-tong-hop.md`).

| Tệp đề xuất | Nội dung chính | Trạng thái |
|---|---|---|
| `lanes/DE_XUAT/1211_P2_cho-cam-cong01-va-cau-hoi-dau.md` | chỗ cắm cổng 01 trong `ghep_thu`; định nghĩa AUC 0,98; VSS; xin mã bộ lành tính cũ, âm thanh VSS, `scores.npz` | đã trả lời 01/12 |
| `lanes/DE_XUAT/2611_P2_int8-vs-fp32.md` | lệch nhãn int8 / fp32; P2 nên báo số theo cấu hình nào | đã trả lời 01/12 |
| `lanes/DE_XUAT/2711_P2_mau-am-that-va-kho-phan-vi.md` | (1) đầu cả tệp học thêm tệp thật (P3); (2) kho phân vị ngoài đời (P1); (3) ngưỡng kênh đoạn có tính tệp thật ngoài đời; câu hỏi về ngưỡng khử ồn đoạn | đã trả lời 01/12 |
| `lanes/DE_XUAT/3011_P2_cap-doi-chung-cho-dau-ca-tep.md` | kết quả học cặp đối chứng cho hai đầu cả tệp (thay việc 1 của 2711); xin `backends.py`; tập khoá tiếng Anh; nhóm kênh giữ riêng | đã trả lời 01/12 |
| `lanes/DE_XUAT/0312_P2_goi-cong01-v1-va-cau-hoi.md` | gói cổng 01 bản 1; (1) bật cổng cả hai ngôn ngữ hay chỉ en; (2) ngưỡng cổng có tính tệp thật ngoài đời; (3) chia lại fold VSS; bổ sung 06/12: Req 4 natvi với ngưỡng «max», tách VSS; weight cổng đã lên git | chờ trả lời |
| `lanes/DE_XUAT/1212_P2_chot-nguong-max-o-ns3.md` | chốt «max» ở ns3 (số đủ vi / en, 4 bộ ngoài đời: `lanes/P2/tham_do/KET_QUA_DIEM_VAN_HANH.md`); đầu cả tệp dùng luật điểm thô; nhóm giữ riêng cho `p2x_caoen` | chưa gửi (12/12) |
| `lanes/P2/BAO_CAO_2811.md` mục 5 | giữ `p2x_caovi` là bộ riêng hay gộp vào `scrapevi`; giữ hay gạch kênh công ty nhỏ; có nới ngưỡng vết cắt của bộ lọc không | đã trả lời 01/12 |

## 4. Bước tiếp

1. **Muốn thêm kênh tiếng Việt nữa** thì phải tìm và chọn kênh mới: 81 kênh đã chọn đã khai thác hết. Theo tỉ lệ hiện tại, chọn khoảng 3 kênh mới được 1 kênh dùng được.
2. **Dựng lại `p2x_caovi` lần sau:** chuyển bộ hiện tại sang `_quarantine` trước (bộ dựng không ghi đè; cần Nhật đồng ý), rồi `lanes/P2/cao/dung_bo.py trung_lap`, `host`, `bo`, `the_bo.py`, và chấm lại bằng tag mới.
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
