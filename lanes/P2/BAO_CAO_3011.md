# P2 — Báo cáo 30/11: bản sửa 02 / 03 trên nhóm kênh mới

Nối tiếp `BAO_CAO_2911.md` mục 6 (học thêm tệp thật làm đầu đổi giọng không còn vu oan trên 37 nhóm mới, nhưng chưa đo được giá phải trả).

**Tóm tắt:** đã dựng 966 bản sửa 02 / 03 từ 37 nhóm kênh mới, cùng một bộ đối chứng chứng minh công cụ 02 do P2 dựng lại cho điểm trùng bản của nhóm. Hai kết luận: (1) trên nhóm mới, mức bắt chung gần bằng nhóm cũ (51,8 % so với 55,4 %, trung bình đều theo loại), trừ đầu đổi giọng cả tệp bắt kém hơn rõ (47,8 % so với 62,2 %); (2) **kết quả 0 vu oan của ngày 29/11 không phải mô hình tách tốt hơn**: trên nhóm mới, AUC giữ nguyên khoảng 0,92 ở mọi biến thể, và mức bắt ở ngưỡng hệ thống tụt 57,8 → 44,4 %. Ở cùng mức vu oan, các biến thể bắt như nhau. Đợt hai trong ngày (mục 7): hệ thống hiện tại chưa đạt chắc chỉ tiêu nào trên ghi âm ngoài đời tiếng Việt; cho hai đầu cả tệp học cặp đối chứng và dùng vector ba tầng thì tách tốt hơn một ít (rõ ở khử ồn tiếng Anh), nhưng ở mức hệ thống chỉ thêm 1–5 điểm Req 2 ở cùng mức vu oan — Req 1 và Req 2 vẫn xa đích.

## 1. Giả thuyết

Việc cho đầu đổi giọng học thêm tệp thật cào (29/11) bỏ được vu oan trên nhóm mới. Nếu nó thật sự giúp tách thì trên nhóm mới mức bắt phải giữ được; nếu chỉ dịch điểm thì mức bắt tụt theo.

## 2. Đã làm

| Việc | Mã | Ra |
|---|---|---|
| Dựng lại 10 họ công cụ 02 bằng đúng thư viện và khoảng tham số nhóm đã ghi (gói P2 không có `v6/tools/backends.py`) | `lanes/P2/cao/cong_cu_02.py` | — |
| Bộ đối chứng: làm lại 231 tệp sửa cả tệp của `scrapevi`, cùng host / họ / tham số | `lanes/P2/cao/dung_ban_sua.py doi_chung` | `data_labels/v6/p2x_doichung02/` |
| Bản sửa 7 loại × 138 tệp từ host của 37 nhóm mới | `lanes/P2/cao/dung_ban_sua.py moi` | `data_labels/v6/p2x_caovisua/` |
| Chấm hai bộ (v9F, điểm F, GPU fp32) và đo | `lanes/P2/cao/do_ban_sua.py` | `lanes/P2/cao/KET_QUA_BAN_SUA.md` |
| Thêm mức bắt trên nhóm mới vào phép thử «học thêm tệp thật» | `lanes/P2/dau_ca_tep/kiem_nhom_moi.py` | `lanes/P2/dau_ca_tep/KET_QUA_NHOM_MOI.md`, mục 2b |

Cả hai bộ qua `kiem_bo --moi` (ĐẠT) và `lockbox check` (ok); thẻ bộ ở `README.md` trong từng thư mục.

## 3. Công cụ dựng lại có tương đương bản của nhóm không — có

227 / 231 cặp có điểm ở cả hai bản (4 cặp có một bản bị K1 trả 04).

| | Cặp | Tương quan điểm | Lệch tuyệt đối TB | Bị bắt: nhóm → P2 |
|---|---|---|---|---|
| Đổi giọng cả tệp (6 họ) | 135 | 1,00 | 0,001 | 84 → 84, không cặp nào khác nhãn |
| Khử ồn cả tệp (4 họ) | 92 | 1,00 | 0,006 | 44 → 43; khác nhãn 3 cặp |

Họ V3 (WORLD) cho cùng điểm (tương quan 0,97) dù sóng âm khác bản nhóm. Không làm lại được họ N4 và N7.

## 4. Mức bắt trên nhóm kênh mới

Bắt = tệp đã sửa bị gán 02 / 03. Cột «cũ» chỉ tính tệp nhãn 02 / 03 và các họ công cụ P2 cũng có. Ngoặc: khoảng 95 % theo nhóm kênh.

| Loại | Nhóm cũ (8 nhóm) | **Nhóm mới (37 nhóm)** |
|---|---|---|
| Đổi giọng cả tệp | 62,2 % (53,8–65,7) | **47,8 % (37,2–57,8)** |
| Đổi giọng một đoạn | 71,1 % | 69,6 % |
| Khử ồn cả tệp | 45,8 % | 45,7 % |
| Khử ồn một đoạn | 77,2 % | 82,6 % |
| Xoá lời | 19,1 % | 21,0 % |
| Ghép thay | 56,1 % | 49,3 % |
| Ghép chèn | 56,0 % | 46,4 % |
| **Trung bình đều 7 loại** | 55,4 % | **51,8 %** |

- **Ghép trên bộ mới thấp hơn vì cách lấy đoạn chèn, không phải vì nhóm mới khó hơn.** Bộ mới có 86 % đoạn chèn lấy từ cùng bản ghi (bộ cũ 60 %), do ít kênh có nhiều video. Tách theo nguồn đoạn chèn thì hai bộ gần nhau: cùng bản ghi 43,9 % so với 45,5 % (ghép thay), 40,7 % so với 45,7 % (ghép chèn).
- **Đầu đổi giọng cả tệp là chỗ duy nhất kém rõ trên nhóm mới:** 47,8 % so với 62,2 %, và 22 / 138 tệp ra 04. Đây cũng là đầu cho ít vu oan hơn trên nhóm mới (29/11), khớp với giải thích: điểm của nhóm mới thấp hơn đều, cả tệp thật lẫn tệp sửa.
- Xoá lời vẫn là loại khó nhất (khoảng 20 %) ở cả hai bộ.

## 5. Học thêm tệp thật: chỉnh mức, không tách giỏi hơn (khẳng định trên nhóm chưa thấy)

Bản sao đầu đổi giọng (công thức 27/11), chấm trên 135 tệp đổi giọng cả tệp và 273 tệp thật của cùng 37 nhóm mới.

| Biến thể | Vu oan tệp thật mới | **Bắt đổi giọng mới ở ngưỡng hệ thống** | Bắt ở vu oan mới 3 % · 5 % · 10 % | AUC đổi giọng / thật (mới) |
|---|---|---|---|---|
| `goc` | 4,4 % | **57,8 % (48,4–66,7)** | 50,4 · 62,2 · 69,6 % | 0,921 |
| `am_cung_x5` | 2,6 % | 57,0 % | 57,0 · 60,7 · 71,1 % | 0,918 |
| `that_x5` | 0,0 % | **44,4 % (34,4–54,0)** | 58,5 · 63,0 · 73,3 % | 0,923 |

- `goc` → `that_x5`: vu oan 12 → 0 tệp, nhưng bắt 78 → 60 tệp. AUC không đổi; ở cùng mức vu oan, các biến thể bắt gần bằng nhau (trong sai số ± 8 điểm).
- Nghĩa là: học thêm tệp thật chỉ đẩy điểm cả nguồn «YouTube» xuống so với ngưỡng đặt trên tập tự nhiên. Nó sửa được chỗ lệch mức giữa tập tự nhiên và ghi âm ngoài đời, nhưng **không thêm khả năng phân biệt**. Kết luận này giống 27/11 (trên tệp cào cũ) và nay đứng trên nhóm mô hình chưa từng thấy.
- Một điểm có lợi rõ: `that_x5` báo nhầm «đổi giọng cả tệp» trên các loại sửa khác ít hơn (40 → 10 / 819 tệp), tức nhãn cấp 2 sạch hơn.
- Hệ quả cho đề xuất gửi P3 (`lanes/DE_XUAT/2711_P2_mau-am-that-va-kho-phan-vi.md`, việc 1): nên trình bày là **cách đặt lại mức cho ghi âm ngoài đời**, có thể đạt tương tự bằng ngưỡng riêng cho nguồn ngoài đời; muốn bắt nhiều hơn ở vu oan 3 % thì phải đổi đặc trưng hoặc mô hình. Mức bắt thật của đầu này ở vu oan 3 % trên ghi âm ngoài đời tiếng Việt khoảng 50–58 %.

## 6. Ô tụt, lỗi, giới hạn

- **Ô tụt:** bắt đổi giọng cả tệp trên nhóm mới 57,8 → 44,4 % khi dùng `that_x5` (trên tệp cào cũ: 65,9 → 49,6 %).
- **Lỗi đã sửa trước khi lấy số (rà soát mã độc lập):** cách đo cao độ ban đầu so trung vị của hai tệp nên loại nhầm 28 tệp đổi giọng hợp lệ (đổi sang so từng khung); họ pyrnnoise bỏ khoảng 11 ms cuối đoạn; cổng kiểm cho qua đoạn quá ngắn không đo được; bảng đo trộn 20 tệp nhãn 01 vào cột «cũ». Hai bộ đã dựng lại sau khi sửa; bản cũ ở `data_labels/v6/_quarantine/*_qc_f0_cu`, `*_qc_lan2`.
- Bản sửa 02 dùng công cụ P2 dựng lại (đã đối chứng), thiếu họ N4, N7.
- Bộ cũ chỉ 8 nhóm kênh nên khoảng tin cậy cột «cũ» rộng.
- Mọi số chấm GPU fp32; bộ cào là tập kiểm thử của nhóm: đây là số thăm dò.

## 7. Đợt hai trong ngày: mức đạt chỉ tiêu, và hai đầu cả tệp học cặp đối chứng

### 7.1 Mức đạt chỉ tiêu của hệ thống hiện tại trên ghi âm thật ngoài đời

Bảng đủ: `lanes/P2/tham_do/KET_QUA_CONSTRAINT.md` (hàm chỉ tiêu của `e2e_test`). Trên 37 nhóm mới: Req 1 0,594 · Req 2 52,6 % · Req 3 97,1 % · Req 4 5,5 % · Req 9 9,3 %. Không chỉ tiêu nào đạt chắc; xa đích nhất là Req 2 (đích 90 %) và Req 1 (đích 0,86).

### 7.2 Giả thuyết

Hai đầu cả tệp tách kém trên ghi âm ngoài đời vì chưa từng học **cặp** (bản gốc và bản sửa của cùng một đoạn) từ nguồn này. Có cặp thì «nguồn này là thật» không còn là lời giải, mô hình phải học dấu vết của thao tác. Khác 27/11 và 29/11 (chỉ thêm tệp thật → chỉ hạ mức điểm).

### 7.3 Đã làm

- `lanes/P2/dau_ca_tep/sinh_cap.py`: 3 460 đoạn ghi âm thật / 81 nhóm kênh (vi mới 37, vi cũ 8, en cũ 36), mỗi đoạn lấy vector của bản gốc, bản đổi giọng (3 409) và bản khử ồn (3 292). Chỉ lưu vector.
- `lanes/P2/dau_ca_tep/hoc_cap.py`: học lại bản sao hai đầu theo 6 biến thể (`goc`, `that`, `cap` ở một tầng; `goc_3t`, `that_3t`, `cap_3t` ở vector cả ba tầng). **Giữ riêng 10 nhóm kênh mới** không vào tập học của mô hình nào. Bảng đủ: `lanes/P2/dau_ca_tep/KET_QUA_CAP.md`.

### 7.4 Kết quả: tách tốt hơn một ít; lợi ở mức hệ thống nhỏ

Sáu biến thể đặt trước, trong đó hai biến thể đối chứng `goc_3t` / `that_3t` (ba tầng, không cặp) thêm sau lượt rà soát mã để tách tác động của dữ liệu cặp khỏi tác động của đặc trưng.

Hiệu mức bắt ở cùng mức vu oan 3 % (điểm phần trăm; ngoặc: khoảng 95 % theo nhóm kênh):

| Quần thể (nhóm kênh mô hình chưa thấy) | Đổi giọng: riêng cặp (`cap_3t − goc_3t`) | Đổi giọng: riêng ba tầng (`goc_3t − goc`) | Khử ồn: riêng cặp | Khử ồn: riêng ba tầng |
|---|---|---|---|---|
| vi mới, 10 nhóm giữ riêng | +4,7 (−3,9 … +22,8) | +1,2 (−6,8 … +8,2) | +10,3 (+0,9 … +46,8) | +7,5 (−17,4 … +20,7) |
| vi mới, 27 nhóm còn lại | +13,2 (+3,1 … +16,5) | +2,3 (−15,7 … +19,9) | +10,6 (+4,4 … +21,9) | +9,1 (−5,3 … +19,2) |
| en cũ, cặp P2 sinh | +3,7 (+1,4 … +11,6) | +8,2 (+3,4 … +12,1) | +29,5 (+21,8 … +34,9) | +8,6 (+0,7 … +15,5) |
| vi cũ, bản sửa của NHÓM (8 nhóm) | +4,4 (−20,1 … +20,5) | +4,4 (−9,6 … +27,2) | −0,9 (−7,4 … +15,9) | −1,9 (−9,5 … +15,4) |
| en cũ, bản sửa của NHÓM | +6,1 (+0,0 … +10,2) | +6,1 (+0,8 … +13,0) | +21,1 (+12,7 … +32,7) | +8,3 (−2,6 … +15,4) |

- **Dữ liệu cặp có tác động rõ ở đầu khử ồn tiếng Anh** (+21 đến +30 điểm, cả trên bản sửa do công cụ của nhóm tạo). Ở tiếng Việt, tác động chỉ thấy trên bản sửa do P2 sinh (+10 điểm); trên bản sửa của nhóm (8 nhóm cũ) không thấy.
- **Ở đầu đổi giọng, cặp và ba tầng mỗi thứ góp vài điểm**, phần lớn khoảng tin cậy chạm 0.
- Cả hai yếu tố cộng lại (`cap_3t − goc`): AUC tăng ở mọi quần thể (khử ồn vi mới 0,805 → 0,902; đổi giọng vi mới 0,916 → 0,954).
- Theo họ công cụ (vi, vu oan 3 %): vẫn gần như mù với V4 (PSOLA, khoảng 33 %), V6 (dưới 30 %) và N5 (khoảng 30 %).

**Mô phỏng nhãn hệ thống trên 37 nhóm mới** (thay hai đầu, kênh đoạn giữ nguyên; luật điểm, không vùng xám). So đúng là giữa các biến thể ở cùng cách đặt ngưỡng:

| Hai đầu cả tệp, ngưỡng gộp | fh 0,005: Req 2 / Req 4 | fh 0,01 | fh 0,03 |
|---|---|---|---|
| `goc` | 48,7 % / 1,1 % | 50,5 % / 2,2 % | 54,2 % / 7,0 % |
| `goc_3t` | 48,3 % / 2,9 % | 50,7 % / 3,7 % | 57,2 % / 5,5 % |
| `cap_3t` | 49,5 % / 1,1 % | 52,6 % / 1,8 % | 58,8 % / 6,6 % |
| `cap_3t − goc`, Req 2 | +0,8 (−0,9 … +2,8) | +2,1 (−0,1 … +4,5) | +4,6 (+0,9 … +8,4) |

Mốc: đầu sản phẩm theo luật điểm 58,4 % / 12,8 %; sản phẩm thật (có vùng xám, không so thẳng được) 52,6 % / 5,5 %.

- **Cách học mới chỉ thêm 1–5 điểm Req 2 ở cùng mức vu oan**, và chỉ chắc ở ngân sách 3 %. Req 4 không khác (hiệu trong khoảng ± 1 tệp).
- **Phần lớn chênh lệch vu oan so với sản phẩm đến từ «ngưỡng gộp»**, tức đặt ngưỡng trên cả tệp thật ngoài đời (đề xuất 27/11, việc 3). `goc` cũng được hưởng y như vậy, không cần học lại gì.
- Ở ngưỡng tự nhiên, đầu khử ồn học cặp vu oan gấp đôi (vi mới 25,5 % so với 13,7 %) nên bắt buộc đi kèm ngưỡng gộp; đầu đổi giọng thì không tăng.
- Trên riêng 10 nhóm giữ riêng hướng giống vậy: `cap_3t − goc` Req 2 +1,3 / +3,1 / +7,9 điểm ở ba mức fh.

### 7.5 Ô tụt, giới hạn

- **Ngưỡng gộp làm giảm mức bắt trên tập tự nhiên (thước đo chính thức), với mọi biến thể:** ở fh 0,005, đổi giọng vi 69 → 43–48 %, khử ồn vi 22 → 9–11 %. Đây là giá của cách đặt ngưỡng, không phải của cách học: ở ngưỡng tự nhiên, `cap_3t` không tụt trên tập tự nhiên (đổi giọng vi 67,7 so với 69,0 %; khử ồn vi 32,2 so với 21,9 %).
- Ngân sách fh của ngưỡng gộp là ngân sách trên hỗn hợp (tệp cào chiếm đa số), không giữ được cho từng nguồn: `cap_3t` khử ồn trên tệp thật `scrapevi` vu oan 5,6 / 7,0 / 14,0 % ở ba mức fh.
- **Req 2 vẫn xa đích:** 5 trong 7 loại sửa do các kênh đoạn của P3 / P4 quyết định (xoá lời khoảng 20 %); hai đầu cả tệp sau cải tiến vẫn chỉ bắt 45–70 % ở vu oan vài phần trăm.
- Mẫu dương của tập học và bản sửa của bộ đo mới do cùng bộ công cụ P2 sinh ra; phép thử độc lập là bản sửa của nhóm trên bộ cũ, và ở tiếng Việt nó không có ý nghĩa thống kê.
- Mô phỏng không có vùng xám nên không nói được gì về Req 9; bản sao của P2 học trên gói thiếu cover / tts / aug; mỗi biến thể chạy một lần; khoảng 24 khoảng tin cậy, chưa hiệu chỉnh so sánh nhiều lần; vector GPU fp32 (tập tự nhiên dùng vector có sẵn trong gói, chưa kiểm cùng cấu hình trích).
- Rà soát mã độc lập: không tìm thấy đường rò rỉ (fold, nhóm kênh, video, nhóm giữ riêng đều đã đối chiếu trên dữ liệu). Các điểm nó nêu về diễn giải (thiếu biến thể đối chứng, so sai mốc) đã sửa trong bảng trên.
- Tập khoá: `python -m v6.data.lockbox check` trả ok cho `scrapeen`; luật bản 1 trong `v6.common.lockbox_reason` (người nói tiếng Anh, `crc32 % 2`) gắn cờ 16 / 36 nhóm tiếng Anh cào. P2 hiểu luật bản 1 không áp cho dữ liệu cào — đã hỏi lại P0 trong đề xuất.

## 8. Bước tiếp

- Gửi P0 / P3 đề xuất `lanes/DE_XUAT/3011_P2_cap-doi-chung-cho-dau-ca-tep.md`: học cặp + ba tầng cho hai đầu cả tệp, kèm ngưỡng gộp; P2 cấp bộ sinh cặp và vector.
- Tìm đặc trưng cho các họ còn mù (V4 PSOLA, V6, N5): đây là chỗ hai đầu cả tệp còn mất nhiều nhất.
- Bộ âm cứng v2 và kho phân vị: thêm 37 nhóm mới.
