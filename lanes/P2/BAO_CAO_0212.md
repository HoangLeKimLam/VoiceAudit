# P2 · Báo cáo 02/12: làm theo trả lời của P0 (01/12) và đo «ngưỡng gộp tệp thật ngoài đời»

**Tóm tắt.**
- Đã sửa nhãn theo câu 7: 424 bản ghi khử ồn một đoạn trong `natvi` / `naten` trở lại 02. Sau sửa, ngưỡng kênh khử ồn đoạn và Req 4 trên tập tự nhiên khớp số P0 báo.
- Đã giữ riêng thêm 12 nhóm kênh tiếng Anh (câu 3).
- Đã dựng công cụ giải mã lại từ điểm đã lưu. Công cụ tái tạo đúng nhãn e2e ở 3 380 / 3 381 tệp.
- Đã đo ba cách đặt ngưỡng cho cả 6 kênh trên tập tự nhiên và trên ghi âm ngoài đời, có cả bản sửa của ghi âm ngoài đời (câu 2).
- Kết quả chính: cách **«max»** đặt ngưỡng cho mỗi kênh bằng số lớn hơn giữa ngưỡng tự nhiên và ngưỡng chỉ trên tệp ngoài đời. Ở điểm F, cách này hạ vu oan ngoài đời so với sản phẩm hiện tại:
  - vi cũ: 12,8 % → 7,2 %;
  - vi mới: 4,8 % → 2,4 %;
  - en: 16,6 % → 10,2 %.

  Giá phải trả là Req 2 giảm 4–8 điểm, và mất nhiều nhất ở đổi giọng cả tệp.
- Cách «gộp» (phân vị của quần thể gộp, đúng chữ câu 2) có thể **hạ** ngưỡng ghép / xoá tiếng Việt, nên vu oan trên natvi không giảm. P2 đề nghị P0 chọn «max».

Mọi số ngoài đời là điểm GPU fp32, chưa chạy lại theo int8 (xem mục 5).

## 1. Đã làm theo từng câu trả lời

| Câu | Việc | Kết quả |
|---|---|---|
| 1 | `scrapeen` hợp lệ | Không phải chạy lại gì |
| 2 | Ngưỡng gộp cho 4 kênh đoạn + 2 đầu cả tệp | Mục 3 và `lanes/P2/nguong_gop/KET_QUA_NGUONG_GOP.md` |
| 3 | Giữ riêng nhóm kênh tiếng Anh, cùng luật `crc32('giu_rieng:<nhóm>') % 3 == 0` | 12 / 35 nhóm, 709 / 1 563 tệp. Danh sách 10 vi + 12 en (tên kênh, `channel_id`): `lanes/P2/nguong_gop/GIU_RIENG.md`, `giu_rieng.json` (gửi P0). Không vào quần thể đặt ngưỡng, không vào bảng chính |
| 4 | `p2x_caovi` để riêng | Commit whitelist kèm ghi chú khi bạn cho phép commit |
| 5 | `v6/tools/backends.py` | Đã đặt vào kho (chưa commit). Chưa sinh lại bản sửa bằng tệp này |
| 6 | So int8 / fp32 | Mục 5 |
| 7 | Sửa nhãn khử ồn một đoạn | 304 natvi + 120 naten → `02_ai_hau_ky` / `02_nen_cuc_bo`. Bản cũ ở `data_labels/v6/_quarantine/<bộ>_manifest_truoc_0112.json`, nhật ký ở `doi_nhan_0112.jsonl`. 283 mã `aug` / `chain` / `cover` không có trong gói P2 |
| 10, 21 | Kho phân vị, gửi thẳng P1 / P3 | Hai thư 30/11 đã sửa theo lưu ý của P0 |

Ghi chú về câu 7:
- `kiem_bo` trong máy vẫn là bản cũ, nên báo 304 «lỗi» trên natvi đã sửa (luật cũ: WebRTC ≤ 2 phải là 01). P0 nói đã sửa `kiem_bo` nhưng bản sửa chưa có trên git. Xin P0 gửi.
- Kiểm lại sau sửa, ngưỡng khử ồn đoạn và vu oan đều khớp số P0:
  - ngưỡng khử ồn đoạn, ngân sách 3: vi 0,955, en 0,969;
  - ngưỡng khử ồn đoạn, điểm F: vi 0,42, en 0,65;
  - vu oan OOF ở ngân sách 3: vi 4,9 %, en 3,2 % (P0: 4,85 %, 3,21 %).

**Phát hiện cần báo.** 12 nhóm tiếng Anh vừa giữ riêng được chọn sau khi P2 đã giao dữ liệu, nên đã có mặt trong các gói đã giao:
- bộ âm cứng v1 (đã gửi P3): 17 tệp;
- kho phân vị v1: 484 tệp;
- `p2xlanhen`: 372 tệp.

Thư gửi P3 đã xin bỏ 17 tệp đó. Các bản v2 sẽ không có chúng.

## 2. Cách đo

- **Giải mã lại** (`lanes/P2/nguong_gop/nguong.py`, `mo_phong.py`):
  - Điểm khung và điểm đầu cả tệp lấy từ `scores.npz` của các lượt e2e GPU fp32 (`_p2_scrape_all_gpu`, `_p2_caovi2_gpu`, `_p2_caovisua2_gpu`).
  - Giải mã bằng đúng hàm sản phẩm (`decode_file`, `decode_regions`, `merge`, `cap_rows`), rồi áp luật hồ sơ (`ticket.to_ticket_rows_full`, `channel_label`).
  - Lencal áp lên ngưỡng như sản phẩm.
  - Với ngưỡng sản phẩm, công cụ tái tạo đúng nhãn e2e ở **3 380 / 3 381 tệp**. Tệp lệch duy nhất có điểm ghép 0,9971 khi lưu ở float16, so với 0,9973 của sản phẩm; ngưỡng là 0,9973.
- **Tập tự nhiên:** OOF `fuse1` / `h2` qua `fuse9.Ctx9`, cùng thước với `ghep_thu`.
- **Ba cách đặt ngưỡng**, mỗi cách cho fold k dùng tệp thật cùng ngôn ngữ ở các fold ≠ k:
  - **tự nhiên:** phân vị 1 − ngân sách trên tệp thật tự nhiên (vi 839, en 639). Nhóm kênh dùng `crc32(person) % 5`, đúng fold mà sản phẩm định tuyến.
  - **gộp:** cùng phân vị nhưng trên tự nhiên **cộng** tệp thật ngoài đời (vi 512, en 157; không gồm nhóm giữ riêng, không gồm K1 04). Điểm kênh đoạn của tệp ngoài đời quy về độ dài tham chiếu bằng nghịch đảo lencal, dùng sigma của fold đích.
  - **max:** lấy số lớn hơn giữa ngưỡng tự nhiên và ngưỡng chỉ trên tệp ngoài đời. Cách này giữ ngân sách trên **cả hai** quần thể.
- **Hai luật cho đầu cả tệp:**
  - `_hc`: như sản phẩm, xác suất đã hiệu chỉnh ≥ 0,6, vùng xám 0,4–0,6 ra 04;
  - `_diem`: điểm thô ≥ ngưỡng, không có vùng xám, giống `ghep_thu`.

  Ngưỡng của đầu cả tệp chỉ có tác dụng với luật `_diem`. Với luật `_hc`, sản phẩm dùng mức xác suất 0,6 cố định.
- Bản sửa của ghi âm ngoài đời: bản sửa nhóm dựng từ `scrapevi` / `scrapeen`, và `p2x_caovisua` (7 loại, công cụ P2 dựng lại).
- Đợt này mình chỉ đo hai mức ngân sách: điểm F (0,01 · 0,03 · 0,005) và ngân sách 3 (0,005 · 0,005 · 0,0025).

## 3. Kết quả chính (điểm F; đầy đủ trong `KET_QUA_NGUONG_GOP.md`)

**Ghi âm ngoài đời** (Req 4 = tệp thật bị gán 02/03; khoảng 95 % lấy mẫu theo nhóm kênh):

| Cách | vi cũ (8 nhóm): Req 4 / Req 2 | vi mới (27 nhóm): Req 4 / Req 2 | en (23 nhóm): Req 4 / Req 2 |
|---|---|---|---|
| Sản phẩm hiện tại (nhãn e2e thật) | 12,8 % (8,4–18,8) / 52,8 % | 4,8 % / 52,5 % | 16,6 % / 75,4 % |
| Tự nhiên, nhãn mới, `_hc` | 12,8 % / 53,0 % | 4,8 % / 52,9 % | 15,3 % / 75,4 % |
| **Gộp** 6 kênh, `_diem` | 8,9 % / 51,0 % | 5,3 % / 53,3 % | 14,0 % / 75,0 % |
| **Max** 6 kênh, `_diem` | **7,2 % (4,3–11,4) / 46,9 %** | **2,4 % (0,0–5,9) / 48,8 %** | **10,2 % (4,6–16,2) / 67,5 %** |
| Tự nhiên `_hc`, ngân sách 3 (đối chứng cùng hướng) | 8,2 % / 44,1 % | 4,3 % / 44,7 % | 9,6 % / 69,0 % |
| Max 6 kênh `_diem`, ngân sách 3 | 2,3 % / 33,4 % | 1,9 % / 38,1 % | 5,7 % / 61,1 % |

**Tập tự nhiên (OOF):**

| Bộ | Tự nhiên: Req 4 / Req 2 | Gộp: Req 4 / Req 2 | Max: Req 4 / Req 2 |
|---|---|---|---|
| natvi | 9,6 % / 56,1 % | 10,0 % / 55,2 % | 7,5 % / 51,4 % |
| naten | 7,1 % / 71,2 % | 5,1 % / 67,2 % | 2,7 % / 60,8 % |

Đọc kết quả:
1. **So ở cùng mức vu oan, max tốt hơn hạ ngân sách cho tiếng Việt.**
   - vi mới: max ở điểm F có vu oan 2,4 %, bắt 48,8 %. Hạ ngân sách xuống mức 3 (ngưỡng tự nhiên) chỉ còn vu oan 4,3 % và bắt 44,7 %.
   - vi cũ: max ở điểm F có vu oan 7,2 %, bắt 46,9 %. Tự nhiên ở ngân sách 3 có vu oan 8,2 %, bắt 44,1 %.
   - Tiếng Anh: hai cách gần như ngang nhau (10,2 % / 67,5 % so với 9,6 % / 69,0 %).
2. **Gộp theo đúng chữ câu 2 có thể hạ ngưỡng.** Tệp ngoài đời tiếng Việt có điểm ghép / xoá **thấp hơn** tệp tự nhiên, nên phân vị của quần thể gộp thấp hơn ngưỡng tự nhiên:
   - ghép 0,986 → 0,979;
   - xoá 0,947 → 0,912.

   Vì vậy vu oan natvi không giảm (9,6 → 10,0 %). Cách max không có nhược điểm này. P2 đề nghị P0 chốt luật «max», không chốt «gộp».
3. **Vu oan tiếng Việt cũ đến chủ yếu từ đầu đổi giọng cả tệp:** 19 / 39 tệp với luật `_hc`.
   - Ngưỡng max cho đầu này hạ vu oan của nó còn 3 tệp. Nhưng mức bắt đổi giọng cả tệp giảm 62 → 37 % (vi cũ) và 50 → 37 % (vi mới).
   - Đây là giá chính của Req 2, và là việc của P3 khi học lại.
4. **Kênh đổi giọng đoạn và khử ồn đoạn (vi cũ, 8 + 8 tệp) không đổi theo bất kỳ cách đặt ngưỡng nào:** điểm của chúng sát 1. Các tệp này đã có trong bộ âm cứng, để P3 học.
5. **Kênh khử ồn đoạn bật lại** (câu 7, ngưỡng vi 0,42 / en 0,65 ở điểm F):
   - trên ghi âm ngoài đời, kênh này gây vu oan ở 8 / 305 tệp (vi cũ), 1 / 207 (vi mới), 4 / 157 (en);
   - nó bắt được 73 % / 82 % / 88 % số bản khử ồn một đoạn.

   Đây là số P0 nhờ đo (câu 7).
6. **Luật `_diem` không cho ra 04** (Req 9 = 0). Luật `_hc` hiện cho ra 04 ở khoảng 10 % tệp tiếng Việt. Một tệp 04 không tính là vu oan nhưng tính là bỏ sót, nên so Req 4 giữa luật `_hc` và `_diem` là có lợi cho `_hc`.

## 4. Đề nghị cho P0 (quyết định ngưỡng sản phẩm thuộc P0)

- Luật ngưỡng ngoài đời: **max(ngưỡng tự nhiên, ngưỡng chỉ trên tệp thật ngoài đời)**, mỗi kênh, mỗi ngôn ngữ, fold khác. Nếu P0 vẫn muốn phân vị của quần thể gộp, cần chấp nhận rằng vu oan natvi có thể tăng (mục 3, ý 2).
- Hai đầu cả tệp: muốn ngưỡng gộp / max có tác dụng thì sản phẩm phải dùng luật điểm thô cho hai đầu này, hoặc dời mức xác suất 0,6 lên bằng xác suất đã hiệu chỉnh của ngưỡng mới. Hiện mức hiệu chỉnh 0,6 đã chặt hơn ngưỡng điểm tự nhiên.
- Trước khi chốt: chạy tập đo chung (10 vi + 12 en nhóm giữ riêng) **một lần** cho cấu hình đã chọn (`mo_phong.py --giu-rieng`). P2 chưa chạy.

## 5. int8 so với fp32 (câu 6; `lanes/P2/nguong_gop/SO_INT8_FP32.md`)

So theo cặp 1 326 tệp chung giữa lượt chính thức int8 (19/10, đã bỏ tập khoá) và lượt GPU fp32 của P2, cùng ngưỡng v9F:
- **8,0 %** tệp `scrapevi` và **6,3 %** tệp `scrapeen` đổi nhãn. Chủ yếu là 01 ↔ 04 (vùng xám của đầu cả tệp): 22 + 14 tệp đi từ 01 sang 04.
- Req 4 gần như không đổi: vi 11,8 % (int8) và 12,8 % (fp32); en 13,9 % và 13,6 %. Trên tệp thật, 32 / 38 tệp bị vu oan ở cả hai lượt.
- Kết luận: số fp32 của P2 dùng được để so cách đặt ngưỡng. Số nộp phải chạy lại int8 trên CPU (mục 6), vì khoảng 7 % tệp đổi nhãn.

## 6. Bước tiếp (chờ bạn xác nhận)

1. Chốt cấu hình ngưỡng với P0, rồi chạy tập đo chung **một lần**.
2. ~~Chạy e2e int8 trên CPU~~ — bạn chọn chỉ dùng GPU (02/12); số nộp int8 để P0 chạy lúc ghép.
3. ~~Quét ngân sách liên tục~~ — đã làm cùng cổng 01, mục 7.
4. Dựng bộ âm cứng v2 và kho phân vị v2, cùng bỏ nhóm giữ riêng. Kho phân vị v2 chấm lại (GPU).
5. Sinh lại bản sửa và cặp đối chứng bằng `v6/tools/backends.py` (đủ N4; backends không có N7). So V3 (WORLD) với bản P2.
6. ~~Kịch bản ghép thử cổng 01~~ — đã làm, mục 7. ~~Đóng gói `experts/P2/cong01_v1/`~~ — đã làm, mục 8.

## 7. Cổng 01 bản 1 (đợt 2 ngày 02/12; `lanes/P2/cong01/`)

Mọi số là OOF / dev, GPU fp32, chưa phải số nộp. Nhóm giữ riêng không vào học, không vào đánh giá.

**Cách làm.** Cổng học «tệp có dấu vết sửa (02 / 03)» so với «tệp thật (01)». So với thăm dò 12/11 có hai thông tin mới:
- ghi âm ngoài đời: 2 603 tệp `scrapevi` / `scrapeen` / `p2x_caovi` / `p2x_caovisua`, fold theo nhóm kênh;
- vector XLS-R ba tầng (6 144 chiều).

Bốn biến thể:

| Biến thể | Đặc trưng | Dữ liệu học | Mô hình |
|---|---|---|---|
| A | điểm kênh | chỉ tự nhiên | hồi quy logistic (gần baseline tài liệu) |
| B | điểm kênh + vector XLS-R | chỉ tự nhiên | mạng hai lớp |
| C | điểm kênh | tự nhiên + ngoài đời | mạng hai lớp |
| D | điểm kênh + vector XLS-R | tự nhiên + ngoài đời | mạng hai lớp |

«Điểm kênh» gồm thống kê quỹ đạo điểm 6 kênh, 3 đầu cả tệp và độ dài. Cổng cắm theo luật tạm P0 duyệt ở câu 8. Kịch bản: `hoc_cong.py` (học và ghép thử), `quet.py` (quét ngân sách), `che_giau.py` (AUC theo mức che giấu).

**Khả năng tách** (`KET_QUA_CONG01.md`, `CHE_GIAU_CONG01.md`):

| | AUC tự nhiên vi / en | AUC ngoài đời vi / en | Tệp thật bị cổng báo: tự nhiên vi / en · ngoài đời vi / en |
|---|---|---|---|
| A | 0,778 / 0,899 | 0,795 / 0,863 | 17,0 / 10,0 · 4,7 / 26,8 % |
| **C** | **0,848 / 0,936** | **0,861 / 0,909** | 18,6 / 10,3 · 3,9 / 20,4 % |
| D | 0,842 / 0,937 | 0,850 / 0,896 | 18,7 / 10,4 · 3,1 / 20,4 % |

Theo mức che giấu, AUC của biến thể C:

| Ngôn ngữ | vụng | hỗn hợp | kỹ |
|---|---|---|---|
| vi | 0,90 | 0,91 | 0,87 |
| en | 0,98 | 0,99 | 0,93 |

Phần lớn tệp sửa (vi 2 821 / 4 223) không ghi mức che giấu, và AUC của nhóm này thấp nhất. Đích 0,98 chưa đạt.

**Ở cùng mức vu oan, cắm cổng có bắt sửa nhiều hơn chỉ hạ ngân sách kênh không?** (`QUET_CONG01.md`; mỗi điểm ghi «vu oan · bắt sửa»)
- **Tập tự nhiên en: có.** Cùng vu oan 4,2 %, cổng C bắt 73 %, không cổng bắt 66 %. Cổng D xuống được 1,4 % vu oan mà vẫn bắt 56 %; không cổng thấp nhất chỉ được 2,4 % (bắt 52 %).
- **Tập tự nhiên vi: không, cổng làm kém đi khoảng 4 điểm.**
  - Không cổng: 4,9 % · 45 % và 6,2 % · 49 %.
  - Cổng C: 5,2 % · 43 % và 6,1 % · 45 %.
  - Lý do: cổng báo 18,6 % tệp thật tiếng Việt thay vì 10 %. Tệp VSS dồn ở fold 0, nên ngưỡng fold 0 đặt từ các fold không có VSS. Đây là cùng nguyên nhân với vu oan tiếng Việt, đang chờ kết luận nghe mù.
- **Ngoài đời vi: có, khi muốn vu oan rất thấp.**
  - Với ngưỡng kênh của sản phẩm (`tn_hc`), vu oan `scrapevi` không cổng không xuống dưới 7,2 %. Có cổng C thì được 2,3 % · 32 % đến 4,9 % · 43 %.
  - Với cách «max», cổng C ngang không cổng trên `scrapevi`. Trên `p2x_caovi`, cổng C đạt 0,5 % · 39–43 %, so với 1,9 % · 32–42 % khi không cổng.
- **Ngoài đời en: gần như không đổi.** Với «max»: 5,7 % · 63 % so với 5,7 % · 61 %. Cổng báo 20 % tệp thật ngoài đời tiếng Anh, vì ngưỡng cổng đặt trên tập tự nhiên.
- Thêm vector XLS-R (D) giúp tập tự nhiên tiếng Anh ở mức vu oan thấp, nhưng mất bắt sửa ở ngoài đời. Ứng viên là **C**: chỉ điểm kênh, học thêm ghi âm ngoài đời, chạy rẻ.

**Câu hỏi cho P0** (sẽ gửi khi bạn đồng ý):
1. Bật cổng cho cả hai ngôn ngữ, hay chỉ tiếng Anh cho tới khi xử lý xong fold VSS?
2. Ngưỡng cổng có được gộp tệp thật ngoài đời (fold khác) như câu 2 không? Cột «ngưỡng gộp» trong `KET_QUA_CONG01.md` có số cho cách này.

## 8. Gói `experts/P2/cong01_v1/` (đợt 3 ngày 02/12; chỉ GPU)

**Gói gồm gì.** Biến thể C, đúng đặc tả gói ở `CHUNG.md` §4:

| Thành phần | Nội dung |
|---|---|
| `score.py` | Chạy bằng numpy, không cần torch hay mạng. Đầu vào là điểm khung 6 kênh và 3 đầu cả tệp của sản phẩm; đầu ra là `{"cong01": p, "nguong", "qua_cong"}`. Có định tuyến fold; nếu không có fold thì lấy trung bình 5 mô hình fold. |
| `signs.py` | 3 dấu hiệu có số, mỗi dấu hiệu kèm phân vị so với tệp thật cùng ngôn ngữ. |
| `weights/` | Trọng số 5 fold × 3 hạt giống (174 KB), ngưỡng theo luật câu 8, kho phân vị. |
| `oof_cong01.pkl` | H3 cho đủ 9 010 id goc natvi / naten. 326 tệp K1 04 chỉ được dự đoán, không dùng để học. |
| Khác | `card.json`, `README.md`, `tests/` |

Mô hình học trên GPU bằng `lanes/P2/cong01/dong_goi.py`. OOF trong gói được tính bằng chính `score.py`.

**Kiểm tra** (`lanes/P2/cong01/DONG_GOI_CONG01.md`):
- Logit OOF của torch (GPU) và numpy lệch tối đa 1,75e-6 trên đủ 9 010 tệp. Kịch bản dừng nếu lệch vượt 1e-4.
- Đặc trưng của `score.py` trùng tuyệt đối với `hoc_cong.py`, kể cả khi đưa vào nhiều kênh e2e ngoài đời.
- OOF của gói có tương quan hạng 1,0000 với lượt `hoc_cong`.
- Test gói đạt 14/14. Các test này tái tạo OOF từ điểm khung gốc của 24 tệp, so độc lập với logit torch, và kiểm đầu vào sai (NaN, thiếu trường, fold lạ, ngôn ngữ lạ).
- Phần cổng tốn 1,4 ms cho một tệp 300 s.

Agent rà mã không thấy rò rỉ fold. Mình đã sửa các điểm nó nêu:
- phân vị trong `signs.py` sai khi có giá trị trùng: một tệp bình thường có tỉ lệ khung bằng 0 bị báo ở phân vị 88–99, nay lấy hạng giữa;
- `score()` không kiểm NaN, khiến cổng lặng lẽ không bao giờ cho tệp qua;
- test so torch ↔ numpy trước đây vòng tròn;
- nhánh không có fold chưa được đo.

Nhánh không fold (lấy trung bình 5 mô hình, dùng ngưỡng `tat_ca`) báo tệp thật tự nhiên vi 4,7 %, en 10,0 %. Số này lạc quan, vì mỗi tệp đã nằm trong tập học của 4/5 mô hình. Vì vậy sản phẩm nên luôn đưa fold vào.

Số đo giữ như mục 7. Thêm số hệ thống trên tập tự nhiên, trước → sau khi cắm cổng:

| Ngân sách | vi Req 2 | vi Req 4 | en Req 2 | en Req 4 |
|---|---|---|---|---|
| ns3 | 0,448 → 0,399 | 4,9 → 4,2 % | 0,600 → 0,593 | 3,2 → 2,7 % |
| F | 0,561 → 0,486 | 9,6 → 7,3 % | 0,712 → 0,692 | 7,1 → 4,0 % |

Tiếng Anh: Req 2 tụt ≤ 2 điểm, trong mức cho phép 5 điểm, và vu oan giảm. Tiếng Việt: Req 2 tụt 4,9 điểm ở ns3 (sát mức 5) và 7,5 điểm ở F (vượt). Chỉ tiêu AUC 0,98 chưa đạt ở cả hai ngôn ngữ.

**Tệp thật tiếng Việt bị cổng báo 18,6 %: VSS gây ra.** Tách theo nguồn (tệp thật, OOF):

| Nguồn | Fold | Số tệp | Bị báo | Trung vị điểm |
|---|---|---|---|---|
| vi `vss` | 0 | 311 | **39,5 %** | 0,61 |
| vi `celeb` | 0–4 | 241 | 2–13 % | 0,23–0,30 |
| vi `vox` | 0, 1, 4 | 59 | 0–12 % | 0,22–0,43 |
| vi `vsasv` | 0, 2, 4 | 180 | 0–8 % | 0,25–0,46 |
| en `edacc` | 0 | 41 | **53,7 %** | 0,58 |
| en `edacc` | 1–4 | 141 | 5–23 % | 0,31–0,43 |
| en `voxp` | 0–4 | 392 | 3–8 % | 0,13–0,17 |

Toàn bộ tệp thật VSS nằm ở fold 0, nên mô hình fold 0 chưa từng thấy một tệp thật VSS nào. Ngưỡng vi fold 0 vì thế là 0,72, trong khi các fold khác khoảng 0,90.

Bỏ VSS ra, tệp thật tiếng Việt của các nguồn trong bảng chỉ bị báo 6,0 % (29 / 480), trong mức 10 %. Như vậy con số 18,6 % đo khả năng tổng quát sang một nguồn chưa thấy, không phải lỗi của luật cổng. Chia lại fold VSS là chính sách dữ liệu, thuộc P0.

**Câu hỏi thêm cho P0:**

3. Có chia lại người nói VSS ra các fold để cổng (và kênh) học được tệp thật VSS không? Nếu không, mình đề nghị chỉ bật cổng cho tiếng Anh ở bản 1.

Việc chỉ bạn làm được:
- Nộp phiếu nghe mù VSS cho P0 (câu 11: P0 đang chờ phiếu của bạn).
- Nghe 10 tệp bị loại vì «quá nhiều vết cắt», rồi đề xuất mức mới (câu 14).
- Gửi thư P3 và P1 (kèm bản cho P0).
- Gửi P0 danh sách giữ riêng.
- Báo P0 rằng `kiem_bo` bản sửa chưa có trên git.
