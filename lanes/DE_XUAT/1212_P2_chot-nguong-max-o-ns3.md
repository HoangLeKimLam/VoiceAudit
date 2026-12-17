# 1212 · P2 · Đề nghị chốt ngưỡng ngoài đời «max» ở ngân sách ns3

Thư này thay phần «chờ P0 chốt luật ngưỡng ngoài đời» trong `3011_P2_cau-hoi-tong-hop.md` câu 2 và phần bổ sung 06/12 của `0312_P2_goi-cong01-v1-va-cau-hoi.md`. Số mới có thêm 46 nhóm kênh tiếng Anh (`p2x_caoen`, 379 tệp, dựng lại 13/12 sau lô tải cuối).

**Cách trả lời:** ghi vào dòng «P0 trả lời» dưới mỗi câu; chỉ cần chọn (a / b / …) hoặc một câu ngắn.

- **Lane / người đề xuất:** P2 / Nhật
- **Muốn đổi gì:** ngưỡng của 6 kênh (ghép, xoá, đổi giọng đoạn, giọng máy, khử ồn cả tệp, đổi giọng cả tệp) = **max(ngưỡng tự nhiên, ngưỡng chỉ trên tệp thật ngoài đời)**, mỗi kênh, mỗi ngôn ngữ, fold khác; điểm vận hành **ns3** (f03 0,005 · freg 0,005 · fh 0,0025).
- **Số đầy đủ:** `lanes/P2/tham_do/KET_QUA_DIEM_VAN_HANH.md` (mã: `lanes/P2/tham_do/diem_van_hanh.py`). Báo cáo: `lanes/P2/BAO_CAO_0212.md`, `lanes/P2/BAO_CAO_1212.md`.
- **Cấu hình đo:** GPU fp32, giải mã lại bằng `lanes/P2/nguong_gop` (khớp nhãn e2e 3 759 / 3 760 tệp). Quần thể ngoài đời: `scrapevi`, `scrapeen`, `p2x_caovi`, `p2x_caoen`, trừ nhóm giữ riêng. Dữ liệu cào là tập kiểm thử chung, nên đây là **số thăm dò**; số nộp cần P0 chạy int8.

## Số chính (ns3)

| | tự nhiên | «max» |
|---|---|---|
| Req 4 naten OOF | 3,2 % (1,8–4,8) | **1,1 %** (0,3–2,0) |
| Req 4 natvi OOF | 4,9 % (0,9–7,6) | 4,2 % (0,4–7,0) |
| Req 4 natvi bỏ VSS | 1,8 % | **1,0 %** (0,2–2,1) |
| Req 2 naten / natvi OOF | 60,0 % / 44,8 % | 47,9 % / 37,9 % |
| Vu oan ngoài đời vi (`scrapevi` · `p2x_caovi`) | 9,2 % · 10,1 % | **2,3 %** · **1,9 %** |
| Vu oan ngoài đời en (`scrapeen` · `p2x_caoen`) | 10,8 % · 8,0 % | **1,3 %** · **1,9 %** |
| Bắt bản sửa ngoài đời vi / en | 46,0 % / 69,3 % | 35,4 % / 56,2 % |

**Đọc các hàng ngoài đời cho đúng:** ở cột «max», cả bốn bộ cào đều nằm trong quần thể đặt ngưỡng (chấm bằng ngưỡng có chính nguồn đó ở fold khác), còn ở cột «tự nhiên» chúng là nguồn chưa thấy. Vì vậy mức giảm ở các hàng này một phần là do cùng nguồn, và lạc quan hơn những gì một nguồn hoàn toàn mới sẽ gặp. Hai phép so sạch là các hàng tập tự nhiên, và phép so dưới đây.

**Bằng chứng «max» không chỉ khớp dữ liệu đã dùng:** khi quần thể chỉ có 3 bộ cũ, `p2x_caoen` (46 nhóm kênh tiếng Anh, 373 tệp đo) là nguồn hoàn toàn chưa thấy, và «max» vẫn hạ vu oan của nó ở ns3 từ 8,0 % (4,9–11,5) xuống 4,6 % (2,4–6,9); ở F từ 15,8 % xuống 7,2 % (4,1–10,6). Ở ns3 hai khoảng còn chồng nhau một phần.

## Vì sao ns3, không phải F

- Ở F, «max» với 3 bộ cũ cho Req 4 naten 2,7 %. Thêm `p2x_caoen` thì thành 4,2 % (2,6–6,1). Số 2,7 % cũ là nhờ 4–5 tệp `scrapeen` (hai phòng FOSDEM) đẩy ngưỡng kênh đổi giọng đoạn tiếng Anh lên 0,96. Quần thể lớn hơn thì ngưỡng rơi về 0,58–0,75, gần mức tự nhiên. Tức là ở F, «max» không giữ Req 4 naten một cách ổn định.
- Ở ns3, thêm 46 nhóm mới không làm số Req 4 hay vu oan nào xấu đi: Req 4 naten 1,6 → 1,1 %, vu oan `scrapeen` 5,7 → 1,3 %. Đổi lại Req 2 naten giảm thêm 4,4 điểm (52,3 → 47,9 %).

## Cái giá (P0 cần cân)

- Req 2 natvi giảm 6,9 điểm so với ngưỡng tự nhiên cùng ns3, naten 12,1 điểm; bắt bản sửa ngoài đời en giảm 13,1 điểm. Quần thể ngoài đời tiếng Anh càng lớn thì ngưỡng càng cao: P0 nên cân mức này trước khi chốt. Bắt bản sửa ngoài đời vi giảm 10,6 điểm.
- **Bổ sung 14/12 — kiểm trên 47 nhóm kênh tiếng Anh mới** (`p2x_caoensua`, 1 298 bản sửa 7 loại từ host `p2x_caoen`; `lanes/P2/tham_do/KET_QUA_BAT_SUA_EN.md`). Mức giảm vẫn như trên: ns3, bắt bản sửa 57,1 % (tự nhiên) → 48,7 % («max», 3 bộ, nguồn chưa thấy) → 44,2 % («max», 4 bộ), tức −12,9 điểm. Riêng phép so sạch tự nhiên → «max», 3 bộ đã mất 8,4 điểm. Ngoài ra, ở mọi cách đặt ngưỡng, nhóm mới bị bắt ít hơn `scrapeen` khoảng 11–12 điểm, kể cả các loại 03 dựng bằng đúng hàm của nhóm. Vì vậy số «bắt bản sửa en» trên `scrapeen` (12 nhóm) có lẽ lạc quan hơn thực tế.
- **Bổ sung 14/12 — nới «max» không cho điểm tốt hơn** (`lanes/P2/tham_do/KET_QUA_MAX_NOI.md`). Thử đặt phân vị phía ngoài đời ở k × ngân sách (k = 1 là «max» cũ, tới k = 4), đo sạch trên `p2x_caoen` / `p2x_caoensua`. Ở mọi k, mỗi điểm vu oan ngoài đời giảm được tốn khoảng 2,5 điểm bắt bản sửa. Ví dụ ở ns3: tự nhiên 8,0 % vu oan / 57,1 % bắt; «max» 4,6 % / 48,7 %; k = 3 5,9 % / 51,7 %. Như vậy «max» chỉ là một điểm trên cùng đường đánh đổi. Câu hỏi cho P0 là chọn điểm nào trên đường đó. Đáng chú ý: ở ns3, ngưỡng tự nhiên đã cho 8,0 % (khoảng 4,9–11,5 %) vu oan trên nguồn tiếng Anh chưa thấy, tức đúng mức đích, với Req 4 naten 3,2 %. «max» gần như không đổi Req 4 natvi (4,9 → 4,2 %).
- **Bổ sung 14/12 — với tiếng Anh, cổng 01 rẻ hơn «max» nhiều** (`lanes/P2/cong01/KET_QUA_CONG_V2.md`; liên quan câu 1 của thư `0312_P2_goi-cong01-v1-va-cau-hoi.md`). Cổng bản 1 (học lại, chưa từng thấy 47 nhóm mới) cắm lên ngưỡng tự nhiên, cùng hai bộ đo: ở ns3 vu oan `p2x_caoen` 8,0 → 5,4 %, bắt bản sửa 57,1 → 55,5 %, Req 4 naten 3,2 → 2,7 %, Req 2 naten 60,0 → 59,3 %. «max» để tới 4,6 % vu oan thì bắt chỉ còn 48,7 % và Req 2 naten 52,3 %. Ở F: cổng 15,8 → 8,8 % vu oan, bắt 71,0 → 66,0 %; «max» 7,2 % / 57,6 %. Tức cổng tốn khoảng 0,6–0,7 điểm bắt cho mỗi điểm vu oan, «max» tốn 2,5. Với tiếng Việt cổng vẫn đắt (Req 2 natvi −4,9 điểm ở ns3). **P2 đề nghị thêm một lựa chọn cho P0: tiếng Anh dùng ngưỡng tự nhiên + cổng 01 thay cho «max».** Giới hạn: cổng báo 18,8 % tệp thật mới (đích ≤ 10 %), AUC 0,884 (đích 0,98); số thăm dò trên tập kiểm thử.
- **Bổ sung 14/12 — so cổng với «max» ở cùng mức vu oan** (`lanes/P2/cong01/KET_QUA_CONG_QUET_V2.md`). Nâng ngưỡng cổng lên phân vị 95 % tệp thật tự nhiên thì ở ns3 được 4,3 % vu oan / 53,0 % bắt bản sửa, Req 4 / Req 2 naten 2,4 / 56,9 %; «max» là 4,6 % / 48,7 % và 1,6 / 52,3 %. Ở F: cổng 6,2 % / 61,2 %, naten 3,2 / 64,9 %; «max» 7,2 % / 57,6 %, naten 2,7 / 60,8 %. Tức với tiếng Anh, cùng mức vu oan ngoài đời, cổng giữ thêm khoảng 4 điểm bắt và 4–5 điểm Req 2 naten; «max» thắng ở Req 4 naten. Với tiếng Việt «max» giữ Req 2 natvi tốt hơn cổng (ns3 37,9 so với 35,2 %). Tính thêm tệp thật ngoài đời vào ngưỡng cổng không cho điểm tốt hơn.
- **Bổ sung 15/12 — tiếng Anh: nới kênh rồi lọc bằng cổng** (`lanes/P2/cong01/KET_QUA_NOI_KENH.md`). Chọn điểm chỉ trên naten (Req 4 ≤ 3 %, Req 2 cao nhất), rồi chấm trên 47 nhóm mới. Không cổng: 7,5 % vu oan / 56,2 % bắt, Req 2 naten 58,4 %. Ngân sách 8 × F + cổng phân vị 97 %: 6,2 % / 60,9 %, Req 2 naten 66,7 %. Bắt thêm 4,6 điểm (khoảng 95 %: 1,2–8,0). Lợi nằm ở loại 03; loại 02 bị mất, nặng nhất là khử ồn cả tệp (34,3 → 15,5 %). Tiếng Việt không lợi. Đây là hướng đang thử, **chưa đề nghị chốt**.
- **Bổ sung 17/12 — tiếng Anh: thay hai đầu cả tệp bằng bản học cặp, rồi lọc mọi kênh bằng cổng** (`lanes/P2/he_de_nghi/KET_QUA_HE.md`). Điểm chọn trên tập dev (naten + bộ cào cũ), chấm trên 47 nhóm mới: 6,4 % vu oan / 65,9 % bắt, Req 4 / Req 2 naten 2,9 / 68,3 %. Mốc không cổng chọn cùng luật: 7,0 % / 54,6 %. Điểm F hiện tại: 11,3 % / 67,0 %. **P2 đề nghị P0 xét cấu hình này cho tiếng Anh**: f03 4 %, freg 1 %, fh 4 %, ngưỡng tự nhiên, cổng phân vị 97 %. Trước khi chốt nên đo một lần trên nhóm giữ riêng. Tiếng Việt không có lợi: giữ câu hỏi như cũ.
- **Bổ sung 18/12 — cấu hình 17/12 với công cụ sửa chưa học** (`lanes/P2/he_de_nghi/KET_QUA_CONG_CU_LA.md`). Giấu từng nhóm họ công cụ khỏi dữ liệu học của đầu và cổng, mốc cũng bị giấu như vậy. Lợi còn gần nguyên ở sửa một đoạn (đổi giọng 59,1 → 78,0 %, khử ồn 65,8 → 73,8 %); sửa cả tệp lại kém mốc (đổi giọng 27,6 → 15,7 %, khử ồn 23,2 → 12,7 %). Vu oan gần như nhau (5,6 và 5,8 %). Cộng mọi loại 02, mức tăng chỉ còn +1,2 điểm (−2,4 đến +4,6), không rõ. Loại 03 không có họ công cụ để giấu nên chưa được thử với công cụ lạ. Vậy mức +11,2 điểm ở bổ sung 17/12 chỉ đúng cho công cụ đã học. Các kênh đoạn đã học mọi họ công cụ nên số này vẫn chưa hoàn toàn là công cụ lạ.
- **Bổ sung 18/12 — tiếng Việt: tách VSS** (`lanes/P2/he_de_nghi/KET_QUA_TACH_VSS.md`; liên quan câu 3 của thư 0312). Không tính VSS vào ngưỡng và vào ràng buộc Req 4, giữ mô hình cũ: Req 2 natvi 41,1 → 48,2 %, bắt bản sửa ngoài đời 39,4 → 50,8 %, vu oan ngoài đời 3,9 → 7,6 % (đích ≤ 8 %). Mức tăng đến từ việc nới ngưỡng, không phải mô hình tách giỏi hơn. Cái giá là Req 4 cả bộ 2,9 → 4,7 % (vượt đích 3 %), trong đó vu oan VSS 8,6 %; khi chọn lồng theo fold, Req 4 bỏ VSS vẫn là 3,5 %. **P2 đề nghị P0 cân nhắc cách này cho tiếng Việt**, và công bố Req 4 cả hai cách (có và không có VSS).
- Req 4 natvi vẫn 4,2 %: gần như toàn bộ là VSS (một người nói, kênh ghép), ngưỡng không chạm được — xem `0312_P2_goi-cong01-v1-va-cau-hoi.md` câu 3.
- `scrapevi` 8 nhóm, `scrapeen` 12 nhóm: khoảng tin cậy rộng.

## Câu hỏi

**Câu 1.** Chốt luật ngưỡng ngoài đời nào?
- (a) «max» ở ns3 (P2 đề nghị).
- (b) «max» ở F.
- (c) Giữ ngưỡng tự nhiên.
- (d) Tiếng Anh dùng đầu học cặp + cổng 01 (bổ sung 17/12), tiếng Việt theo (a), (b) hoặc (c).
- (e) Khác.

P0 trả lời:

**Câu 2.** Hai đầu cả tệp (khử ồn cả tệp, đổi giọng cả tệp) đang báo theo xác suất đã hiệu chỉnh ≥ 0,6. Mức đó đã chặt hơn ngưỡng điểm tự nhiên, nên «max» chỉ có tác dụng nếu hai đầu này dùng luật điểm thô (`BAO_CAO_0212.md` mục 4). Số trên đều đo với luật điểm thô. P0 chọn:
- (a) Chuyển hai đầu cả tệp sang luật điểm thô với ngưỡng «max».
- (b) Giữ xác suất, dời mức 0,6 lên bằng xác suất của ngưỡng «max».
- (c) Không áp «max» cho đầu cả tệp (khi đó số trên không còn đúng; P2 đo lại).

P0 trả lời:

**Câu 3.** `p2x_caoen` chưa có nhóm giữ riêng (`giu_rieng.BO_GIU` chỉ có `p2x_caovi`, `scrapeen`). Có cần định nhóm giữ riêng cho bộ này trước khi dùng nó đặt ngưỡng sản phẩm không?
- (a) Có — P2 áp đúng luật đã đặt trước của `giu_rieng.py` (crc32('giu_rieng:<nhóm>') % 3 == 0, khoảng 1/3 số nhóm), rồi đo lại.
- (b) Không — cả bộ dùng để đặt ngưỡng.

P0 trả lời:
