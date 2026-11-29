# P2 — Báo cáo 27/11

Nối tiếp `BAO_CAO_2611.md` (kết luận mục 10: xử lý sau khi các kênh đã chấm điểm không cứu được; đòn bẩy là dữ liệu thật mà các kênh được học). Đợt này làm hai hướng: thử đúng điều đó trên một kênh, và dựng kho phân vị tệp thật.

## 1. Giả thuyết

1. Đầu «đổi giọng cả tệp» vu oan trên ghi âm ngoài đời vì chưa từng học ghi âm ngoài đời. Cho nó học thêm tệp thật cào làm mẫu âm thì vu oan trên **nhóm kênh chưa thấy** giảm, mà phát hiện không tụt.
2. Kho phân vị hiện tại (400 tệp thật tự nhiên) không đại diện cho ghi âm ngoài đời, nên hồ sơ ghi «bất thường» sai cho tệp thật.

## 2. Đã làm

| Việc | Mã | Ra |
|---|---|---|
| Trích vector gộp XLS-R cho `scrapevi` / `scrapeen` (2 794 tệp; GPU fp32; 0,17 s / tệp) | `lanes/P2/dau_ca_tep/trich_gop.py` | `.tmp_v6/cache/p2_gop_scrape{vi,en}.npz` |
| Học lại bản sao đầu đổi giọng cả tệp, 6 biến thể × 5 fold | `lanes/P2/dau_ca_tep/hoc_lai_giong.py` | `lanes/P2/dau_ca_tep/KET_QUA_GIONG.md`, `.tmp_v6/cache/p2_giong_hoclai.pkl` |
| Dựng kho phân vị tệp thật ngoài đời | `lanes/P2/kho_that/dung_kho.py` | `experts/P2/kho_that_v1/` |
| Đề xuất gửi P0 (chạm P3, P1) | — | `lanes/DE_XUAT/2711_P2_mau-am-that-va-kho-phan-vi.md` |

Kiểm tra đã chạy: `selftest` của ba tệp mã đạt; vector trích ra cho lại đúng điểm đầu đổi giọng của lượt e2e (5/5 tệp, khớp 4 chữ số); kho mới cùng khoá và dạng với tệp sản phẩm đang đọc, `refbank.rank` chạy được. Một lượt rà soát mã độc lập xác nhận không rò fold, luật ngưỡng trùng `fuse9.Ctx9.th`, và tìm ra một lỗi ở bảng mô phỏng nhãn hệ thống (mục 5) — đã sửa trước khi ghi số.

## 3. Kết quả hướng 1 — học thêm tệp thật (thăm dò; bộ cào là tập kiểm thử)

Thiết lập: tập tự nhiên 19 385 tệp (natvi + naten của gói P2); tệp cào chia fold theo nhóm kênh, mô hình fold k chỉ học tệp cào fold ≠ k và được chấm trên fold k. Ngưỡng theo luật hệ thống (fh = 0,005 trên tệp thật tự nhiên fold khác). Biến thể: `goc` không thêm gì · `am_cung_x5` thêm 77 tệp bộ âm cứng v1, lặp 5 lần · `that` / `that_x5` thêm mọi tệp thật cào, lặp 1 / 5 lần · `cap` / `cap_x5` thêm mọi tệp cào kèm nhãn (cả bản đã sửa).

### 3.1 Riêng đầu này

| Biến thể | Vu oan tệp thật cào vi (285) | en (532) | Bắt đổi giọng tự nhiên vi / en | Bắt đổi giọng trên tệp cào vi / en |
|---|---|---|---|---|
| `goc` | 14,0 % | 5,5 % | 67,7 / 77,8 % | 61,5 / 84,0 % |
| `am_cung_x5` | 8,8 % | 3,4 % | 68,6 / 77,8 % | 58,5 / 81,7 % |
| `that` | 10,5 % | 3,9 % | 69,6 / 80,2 % | 60,0 / 80,2 % |
| `that_x5` | **2,5 %** | **3,0 %** | 70,9 / 78,0 % | 51,1 / 78,6 % |
| `cap_x5` | 6,0 % | 2,8 % | 68,9 / 76,8 % | 51,9 / 80,9 % |

- Vu oan trên nhóm kênh chưa thấy giảm rõ và nhất quán: với `that_x5`, 12 nhóm kênh giảm, 0 nhóm tăng (vi 4/8 nhóm giảm, en 8/35; các nhóm còn lại vốn không có vu oan hoặc không đổi).
- Tập tự nhiên không bị ảnh hưởng: bắt đổi giọng giữ hoặc nhích lên, vu oan tệp thật tự nhiên 0,5–0,7 %.
- Giá phải trả: bắt đổi giọng trên tệp cào tụt 10 điểm (vi) và 5 điểm (en).

### 3.2 Cái được là chỉnh đúng mức, không phải tách giỏi hơn

Đặt ngưỡng ngay trên điểm tệp cào để vu oan trên tệp thật cào bằng đúng 3 %, rồi đếm tỷ lệ bắt đổi giọng trên tệp cào:

| Biến thể | vi | en |
|---|---|---|
| `goc` | 48,9 % | 77,9 % |
| `that_x5` | 51,1 % | 80,2 % |
| `cap_x5` | 45,9 % | 83,2 % |

Gần như không đổi (135 và 131 tệp dương; sai số cỡ ± 8 điểm). AUC trong nội bộ bộ cào cũng vậy: vi 0,868 → 0,876, en 0,974 → 0,974. Vậy:

- Mẫu âm thật kéo điểm của ghi âm ngoài đời về đúng chỗ so với ngưỡng. Nhờ đó ngân sách vu oan đặt trên tập tự nhiên giữ được ngoài đời. Nó không làm đầu này phân biệt tốt hơn.
- Mức bắt 61,5 % (vi) trên tệp cào hiện nay có được là nhờ vu oan 14 %. Ở vu oan 3 %, khả năng thật của đầu này trên ghi âm ngoài đời là khoảng 50 % (vi) và 80 % (en).
- Thêm bản đã sửa làm mẫu dương (`cap`) không cải thiện tiếng Việt. Muốn tách tốt hơn phải đổi đặc trưng hoặc mô hình.

### 3.3 Mô phỏng nhãn hệ thống trên lượt e2e bộ cào (622 tệp thật, 1 512 tệp đã sửa)

Thay quyết định của riêng đầu này, các kênh khác giữ nguyên; luật «điểm ≥ ngưỡng» (cách sản phẩm xử lý đầu chưa có bộ hiệu chỉnh).

| | Vu oan vi | Vu oan en | Vu oan chung | Req 2 |
|---|---|---|---|---|
| Sản phẩm thật (có hiệu chỉnh + vùng xám) | 12,8 % | 13,6 % | 13,2 % | 60,3 % |
| Đầu sản phẩm, luật điểm | 13,4 % | 15,8 % | 14,6 % | 61,7 % |
| `goc` | 19,7 % | 17,4 % | 18,5 % | 63,0 % |
| `am_cung_x5` | 14,1 % | 14,8 % | 14,5 % | 61,9 % |
| `that_x5` | 8,9 % | 14,8 % | 11,9 % | 59,7 % |
| Tắt hẳn đầu này | 6,6 % | 11,0 % | 8,8 % | 49,5 % |

- `goc` → `that_x5`: vu oan −6,6 điểm, Req 2 −3,3 điểm. `goc` → `am_cung_x5`: −4,0 và −1,1. Tỷ giá tốt hơn cả bốn cách xử lý sau chấm điểm đã thử (ví dụ −1,6 đổi −2,9).
- Bản sao của P2 kém đầu sản phẩm (18,5 so với 14,6 %) vì gói P2 thiếu các bộ cover, tts, aug trong tập học. Lợi ích khi P3 làm trên tập đầy đủ **chưa đo được ở đây**.
- Kể cả tắt hẳn đầu này, vu oan vẫn 8,8 %: phần còn lại đến từ các kênh đoạn (đổi giọng đoạn, khử ồn đoạn, ghép). Riêng đầu này không đưa hệ thống về 3 %.

## 4. Kết quả hướng 2 — kho phân vị tệp thật ngoài đời (`experts/P2/kho_that_v1/`)

- 2 260 tệp thành viên: 588 tệp thật nguyên bản (vi 285 / 8 nhóm kênh; en 303 / 20 nhóm kênh) + 1 672 tệp phủ sáu hàng «Nhãn 01 phủ những gì». Mọi hàng, cả hai ngôn ngữ, đạt ≥ 10 tệp và ≥ 5 người nói. Hàng mỏng nhất: khử ồn đơn sơ của ứng dụng (vi 20 tệp / 6 nhóm; en 14 / 9).
- Định dạng trùng thứ sản phẩm đang đọc; có thêm bảng riêng từng hàng (`theo_hang.json`).
- Tệp thật ngoài đời so với kho hiện tại:

| Số đo / điểm | Trung vị kho hiện tại | Trung vị ngoài đời | Bị ghi «bất thường» (kỳ vọng 10 %) | ≥ p99 kho hiện tại (kỳ vọng 1 %) |
|---|---|---|---|---|
| sàn nhiễu cả tệp, vi | −45,8 dB | −59,9 dB | 52 % | 1,1 % |
| điểm khử ồn cả tệp, vi | 0,415 | 0,746 | 41 % | 17,9 % |
| điểm đổi giọng cả tệp, vi | 0,490 | 0,643 | 34 % | 14,0 % |
| điểm đổi giọng cả tệp, en | 0,382 | 0,589 | 27 % | 10,9 % |
| điểm đổi giọng đoạn, en | 0,004 | 0,008 | 16 % | 10,2 % |

- Chỉ tiêu «kho thay 160 tệp VIVOS, mỗi hàng ≥ 10 tệp, ≥ 5 người nói»: **đạt về số lượng, chưa gắn được vào sản phẩm** — bảng điểm chuyên gia phải chấm lại bằng int8; nhãn mới là «01 có khả năng»; hàng 1–5 là giả lập.

## 5. Ô tụt và lỗi đã gặp

- **Ô tụt:** bắt đổi giọng trên tệp cào đã sửa, vi 61,5 → 51,1 %, en 84,0 → 78,6 % (`that_x5`). Req 2 mô phỏng trên bộ cào −3,3 điểm.
- **Lỗi bảng mô phỏng (đã sửa):** bản đầu giữ nguyên nhãn 04 «vùng xám» của 165 tệp (66 tệp thật) dù đầu mới có nổ, nên vu oan của các biến thể bị đếm thiếu tới 12 tệp. Bản sửa: tệp 04 vì vùng xám của chính đầu này được tính lại theo đầu mới; tệp 04 vì đầu khác giữ 04 trừ khi có dòng báo. Số ở mục 3.3 là số sau sửa.
- **Lần dựng kho đầu hỏng** vì đọc sai dạng điểm đầu cả tệp trong `scores.npz` (chuỗi JSON); lần hai quá chậm vì K1 chạy mô hình nhận dạng lời trên CPU (hơn 1 s / tệp) — thêm cờ `--gpu`, còn 0,14 s / tệp.

## 6. Giới hạn

- Bộ cào là tập kiểm thử của nhóm: mọi số ở mục 3 là thăm dò để chọn hướng, không phải số nộp. Hệ số lặp (1, 5) đặt trước, không dò.
- Tiếng Việt chỉ 8 nhóm kênh, cùng một nền tảng. «Nhóm kênh chưa thấy» vẫn cùng kiểu nguồn với nhóm đã thấy.
- Kiểm định McNemar theo tệp lạc quan vì tệp cùng kênh không độc lập; đã kèm đếm theo nhóm kênh.
- Vector tệp cào và điểm chuyên gia trong kho đều từ GPU fp32, khác cấu hình phát hành int8.
- Chưa thử đầu khử ồn cả tệp (cần xử lý nhãn khử ồn ứng dụng 01 / 02 trước) và các kênh đoạn (mô hình của P3 / P4, P2 không học lại được nhanh).

## 7. Đợt hai trong ngày: hai phép thử không cần lane nào học lại mô hình

Câu hỏi: kết quả mục 3.2 nói tệp thật chỉ giúp «chỉnh đúng mức» điểm. Vậy có chỉnh được mức đó cho **mọi kênh** ở tầng ngưỡng không?

### 7.1 Chuẩn hoá điểm theo điều kiện ghi — BÁC (`lanes/P2/chuan_hoa/chuan_hoa_dieu_kien.py`, `KET_QUA.md`)

Ý: dự đoán «mức điểm bình thường của một tệp thật có vector gộp như thế này» (ridge trên PCA 32 của vector 6 144 chiều, chỉ học tệp thật), rồi đặt ngưỡng trên phần dư. Phần dư dùng để đặt ngưỡng là phần dư ngoài mẫu (lồng hai tầng fold).

- Trên bộ cào, đầu đổi giọng cả tệp gần như mất hẳn khả năng: bắt tệp đổi giọng cả tệp 68 % → 1 %; đầu khử ồn cả tệp 40 % → 25 %. Lý do: vector gộp chứa luôn dấu vết của thao tác cả tệp, nên «mức bình thường» dự đoán được cũng tăng theo và triệt tiêu tín hiệu.
- Với bốn kênh đoạn thì gần như vô tác dụng: số tệp thật cào bị báo đổi rất ít (khử ồn đoạn 61 → 58, đổi giọng đoạn 53 → 49 theo phép đếm xấp xỉ của tệp này). Điều kiện ghi chỉ giải thích 10–29 % phương sai điểm kênh đoạn trên tệp thật cào (R² ngoài mẫu).
- So cùng phép đếm: chỉ đổi ngưỡng (V1) và chuẩn hoá (V2) cho cùng mức vu oan trên bộ cào (19,8 %) nhưng chuẩn hoá bắt tệp sửa thấp hơn 8,5 điểm (56,8 so với 65,3 %).
- Lưu ý: tệp này đếm «kênh nổ khi điểm lớn nhất ≥ ngưỡng», thô hơn sản phẩm nhiều (ra 29 % vu oan khi sản phẩm là 13 %). Chỉ dùng để so giữa các biến thể; kết luận «bác» không phụ thuộc mức tuyệt đối.

### 7.2 Đặt ngưỡng kênh đoạn trên cả tệp thật ngoài đời — có lợi, cỡ vừa (`lanes/P2/chuan_hoa/nguong_ngoai_doi.py`, `KET_QUA_NGUONG.md`)

Không đổi mô hình nào; chỉ đổi tập tệp thật dùng để đặt ngưỡng của bốn kênh đoạn (ghép, xoá, khử ồn đoạn, đổi giọng đoạn): cùng luật phân vị, cùng ngân sách, nhưng gộp thêm tệp thật cào của các nhóm kênh khác fold. Dòng được giải mã bằng đúng hàm của hệ thống và ngưỡng được chỉnh theo độ dài như sản phẩm.

**Kiểm mô phỏng:** với ngưỡng sản phẩm, mô phỏng cho đúng nhãn của lượt e2e ở 2 131 / 2 134 tệp (vu oan 83 so với 82 tệp). Ngưỡng `tn` mình tự tính lại trùng `thr_fold` của `thresholds_v9F.json`.

| Ngưỡng kênh đoạn · đầu cả tệp | Cào: vu oan tệp thật (622) | Cào: Req 2 (1 512) | Tự nhiên: vu oan tệp 01 gốc vi · en | Tự nhiên: Req 2 vi · en |
|---|---|---|---|---|
| `tn` (hiện tại) · như sản phẩm | 13,3 % | 60,4 % | 8,0 · 6,5 % | 53,7 · 74,0 % |
| `tn+cao` · như sản phẩm | **11,3 %** | 59,8 % | 6,9 · 4,7 % | 52,6 · 70,7 % |
| `max` · như sản phẩm | 8,2 % | 54,7 % | 5,2 · 3,2 % | 49,3 · 65,3 % |
| `tn+cao` · đầu đổi giọng học lại (`that_x5`) | **10,1 %** | 59,1 % | — | 53,8 · 71,2 % |
| `max` · đầu đổi giọng học lại | 7,1 % | 54,1 % | — | 50,5 · 65,8 % |

- `tn` → `tn+cao`: vu oan trên bộ cào −2,0 điểm (83 → 70 tệp), Req 2 trên bộ cào −0,6 điểm. Tỷ giá tốt nhất trong mọi phép thử từ trước tới nay. Giá ở tập tự nhiên: Req 2 −1,1 điểm (vi) và −3,3 điểm (en); vu oan tự nhiên cũng giảm.
- Cái lợi nằm ở hai kênh 02 đoạn: đổi giọng đoạn 27 → 20 tệp thật bị báo (bắt đúng loại 80 → 77 %); khử ồn đoạn 19 → 15 (76 → 76 %). Ghép / xoá gần như không đổi.
- Ghép cả hai thay đổi (ngưỡng `tn+cao` + đầu đổi giọng học lại): vu oan 13,3 → 10,1 %, Req 2 60,4 → 59,1 % trên bộ cào.
- `max` (lấy ngưỡng cao hơn giữa hai tập) đẩy vu oan xuống 7–8 % nhưng mất 6 điểm Req 2: dốc hơn hẳn, không nên dùng.
- **Vẫn xa đích 3 %.** Hai thay đổi rẻ nhất cộng lại mới gỡ được khoảng một phần tư vu oan ngoài đời. Phần còn lại cần các kênh đoạn tách tốt hơn trên ghi âm ngoài đời.
- Giới hạn: cột «tự nhiên» tính đầu cả tệp theo luật điểm, không có hiệu chỉnh xác suất; bỏ qua luật tối đa 2 dòng mỗi khúc (lệch 3 tệp ở ngưỡng sản phẩm); bộ cào là tập kiểm thử.

### 7.3 Phát hiện phụ cho P0: ngưỡng kênh khử ồn đoạn

Tính lại ngưỡng bằng `fuse9.Ctx9.export_thresholds` với manifest hiện tại cho ngưỡng khử ồn đoạn = **1,0** ở cả hai ngôn ngữ (kênh coi như tắt), trong khi `thresholds_v9F.json` ghi 0,416 (vi) và 0,545 (en). Nguyên nhân: 139 tệp vi và 79 tệp en vừa đổi nhãn sang 01 (WebRTC NS ≤ 2) nay nằm trong tập «tệp thật» dùng để đặt ngưỡng, và 82 / 139 (vi), 34 / 79 (en) trong số đó có điểm khử ồn đoạn ≥ 0,99. Tệp ngưỡng sản phẩm trùng với ngưỡng tính trên tệp thật **không gồm** nhóm này. Hệ quả: `ghep_thu` (tự tính ngưỡng) và sản phẩm (đọc tệp ngưỡng) đang chạy hai ngưỡng khác nhau cho kênh này; nếu chạy lại `fuse9 thr` thì kênh khử ồn đoạn tắt.

## 8. Bước tiếp

1. Chờ P0 trả lời `2711_P2_mau-am-that-va-kho-phan-vi.md` (đã thêm việc 3 và câu hỏi về ngưỡng khử ồn đoạn) và `2611_P2_int8-vs-fp32.md`.
2. **Cào thêm kênh tiếng Việt không chuyên** (đích ≥ 30 nhóm; hiện 8): vừa là mẫu âm cho các lane, vừa để có nhóm kênh giữ riêng làm tập đo sau khi bộ cào hiện tại được đem học.
3. Bộ âm cứng v2: thêm tệp sát ngưỡng và tệp dài; cấp kèm vector gộp + fold để P3 dùng ngay.
4. Thử cùng cách cho đầu khử ồn cả tệp (17,9 % tệp thật vi có điểm ≥ p99).
5. Chấm lại bộ cào bằng int8 để dựng lại bảng điểm của kho phân vị.
6. Cần người thật: tệp chắc chắn 01 tự thu qua ứng dụng thật; nghe nốt dòng còn trống trong `NGHE_DIEM_NO.csv`.
