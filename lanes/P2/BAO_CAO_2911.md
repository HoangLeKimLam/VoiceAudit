# P2 — Báo cáo 29/11: tải nốt kênh tiếng Việt, dựng lại `p2x_caovi`

Nối tiếp `BAO_CAO_2811.md`.

**Tóm tắt:** đã tải hết 61 tệp còn lại (hai lô, không bị YouTube chặn). Thêm được 9 kênh dùng được. Bộ `p2x_caovi` dựng lại có **273 tệp từ 37 nhóm kênh mới**, qua cả hai lệnh kiểm bắt buộc. Ghi âm thật tiếng Việt giờ có **45 nhóm kênh** (8 cũ + 37 mới). Vu oan trên bộ mới là **5,5 %** (khoảng 95 %: 2,1–9,6); gộp 45 nhóm là **9,1 %** (5,4–13,0). Vẫn cao hơn đích.

## 1. Tải và xử lý

Chỉ tải cho 53 kênh chưa có tệp qua lọc (`lanes/P2/cao/kenh_thieu_2811.txt`), tối đa 4 video / kênh, 1 MB/s, không cookie. Hai lô cách nhau khoảng 20 giờ.

| | Lô sáng 29/11 | Lô tối 29/11 | Cộng dồn đợt cào (27–29/11) |
|---|---|---|---|
| Tải được | 32 tệp | 29 tệp | **189 tệp / 74 kênh**, 0 lỗi |
| Qua kiểm định dạng | 32 | 29 | 186 |
| Qua lọc nội dung | 5 tệp / 5 kênh mới | 4 tệp / 4 kênh mới | **46 tệp / 37 kênh**, 20,2 giờ lời nói |
| Đoạn cắt được | 123 chuẩn + 13 dài | 90 chuẩn + 11 dài | 1 255 chuẩn + 132 dài |

- Hai lô bổ sung chỉ qua lọc 9 / 61 tệp (15 %), thấp hơn lượt đầu (30 %) vì đây là các kênh đã trượt lọc trước đó. Lý do loại cộng dồn: quá nhiều vết cắt 99 · méo do quá mức 44 · mức âm lượng 27 · ít lời nói 22 · không còn đoạn giữ được 11 · nhạc 12 · nhiều người nói 1.
- Gom giọng trên 45 kênh tiếng Việt (cũ lẫn mới): không cặp nào bị gộp (cặp gần nhất 0,915, ngưỡng 0,95).
- Trùng lặp: 1 cặp video trùng nhau trong cùng một kênh (`royaMeHGdh8` trùng `QLUp7lz8QbA`), bỏ một video; không trùng với host cũ hay host tự nhiên.
- 81 kênh đã chọn: 37 kênh có tệp trong bộ; 44 kênh không có tệp, lý do từng kênh ghi trong thẻ bộ. Kế hoạch tải đã trống.

## 2. Bộ `p2x_caovi` dựng lại

- Bản 28/11 (219 tệp, 28 nhóm) cùng host và tệp kiểm trùng lặp của nó đã chuyển sang `_quarantine`, không xoá (Nhật đồng ý 29/11):
  - `data_labels/v6/_quarantine/p2x_caovi_2811/`
  - `data/scrape/_quarantine/p2x_hosts_vi_2811/` và `p2x_hosts_long_vi_2811/`
  - `data/scrape/meta/_quarantine/p2x_qc_dedup_2811.json`

  Nhật ký chuyển nằm ở `data/scrape/_quarantine/moved.jsonl`.
- **Bản mới:** 273 tệp bản gốc, 0,93 giờ, 37 nhóm kênh, 46 video, toàn bộ CC BY. Mã tệp vẫn là `p2x_caovi_nguyen_ban_NNNN`: **cùng mã có thể là tệp khác với bản 28/11**, nên không so kết quả hai bản theo mã tệp.
- Số tệp theo fold người nói: fold 1: 60 · fold 2: 48 · fold 3: 48 · fold 4: 117 (số nhóm 8 · 8 · 6 · 15). Không có fold 0 (tập khoá).
- Host: chuẩn 1 215 đoạn, 4,14 giờ; dài 131 đoạn, 2,43 giờ (`data/scrape/p2x_hosts_vi/`, `p2x_hosts_long_vi/`).
- `kiem_bo --moi` → **ĐẠT**; `lockbox check` → **ok**. Thẻ bộ: `data_labels/v6/p2x_caovi/README.md`.

## 3. Vu oan

Cùng đường chấm như các lần trước: v9F, điểm F, có ngưỡng theo độ dài, GPU fp32. «Vu oan» = tệp thật bị gán 02 / 03; 04 «vùng xám» đếm riêng. Khoảng 95 % lấy mẫu lại theo nhóm kênh.

| Bộ | Tệp | Nhóm | Vu oan (02 / 03) | 04 vùng xám | Không ra 01 |
|---|---|---|---|---|---|
| `scrapevi` bản gốc (cũ) | 285 | 8 | 36 = 12,6 % (7,4–19,1) | 41 = 14,4 % | 77 = 27,0 % |
| `p2x_caovi` bản 28/11 | 219 | 28 | 14 = 6,4 % (2,6–11,0) | 26 = 11,9 % | 40 = 18,3 % |
| **`p2x_caovi` bản 29/11** | 273 | 37 | **15 = 5,5 % (2,1–9,6)** | 36 = 13,2 % | 51 = 18,7 % |
| **Gộp cũ + bản 29/11** | 558 | 45 | **51 = 9,1 % (5,4–13,0)** | 77 = 13,8 % | 128 = 22,9 % |

- 15 tệp vu oan đều là 02: đổi giọng cả tệp 7, khử ồn cả tệp 7, khử ồn một đoạn 1. Không tệp nào bị gán 03.
- 31 / 36 tệp 04 do đầu khử ồn cả tệp, 5 do đầu đổi giọng cả tệp (xác suất hiệu chỉnh 0,4–0,6).
- Vu oan dính ở 8 / 37 nhóm, nhiều nhất 3 tệp một nhóm. Kênh `UCEtEl_tlC3EIR5fkkqMr15w` vẫn lạ nhất: 12 / 12 tệp không ra 01 (3 vu oan, 9 vùng xám).
- Theo loại bản ghi: một người giảng 14 / 219 vu oan; hỏi đáp / họp 1 / 54.
- Nguồn số: `.tmp_v6/results/p2_vu_oan_caovi_p2_caovi2_gpu.json`; lệnh `python lanes/P2/cao/vu_oan_caovi.py --tag _p2_caovi2_gpu`.

**Đọc thế nào:** thêm 9 nhóm không đổi bức tranh. Vu oan trên nhóm kênh mới vẫn khoảng 5–6 %, thấp hơn 8 nhóm cũ (12,6 %), nhưng hai khoảng tin cậy vẫn chồng nhau. Bộ mới cũng lấy mẫu đều hơn (≤ 6 tệp / video), nên chưa nói được kênh mới «dễ» hơn. Con số gộp 9,1 % trên 45 nhóm là ước lượng tốt nhất hiện có cho vu oan trên ghi âm thật tiếng Việt. Nguồn vu oan vẫn là hai đầu cả tệp (khử ồn, đổi giọng), khớp đề xuất ở `lanes/DE_XUAT/2711_P2_mau-am-that-va-kho-phan-vi.md`.

## 4. Ô tụt, lỗi, giới hạn

- Không có ô tụt: đợt này chỉ thêm dữ liệu và đo.
- **Lô hẹn giờ không chạy:** lô 2 đặt chờ 3 giờ trong phiên trước, nhưng phiên kết thúc trước giờ đó, nên phải chạy tay hôm nay. Lần sau không hẹn giờ trong phiên; chạy khi có người.
- **Một lệnh kiểm bị treo khoảng 2 phút** vì đặt `< /dev/null` sau heredoc (Python mở chế độ tương tác). Đã dừng; không ảnh hưởng dữ liệu.
- Mọi giới hạn ở `BAO_CAO_2811.md` mục 4 vẫn còn: bộ lọc nội dung loại phần lớn tệp và lệch về bản ghi sạch kiểu bài giảng; chưa nghe tay; chấm fp32 trên GPU; gom giọng không tách tốt (vùng 0,85–0,92 không dùng để kết luận được).
- `p2x_caovi` là tập kiểm thử: không chọn ngưỡng nào trên bộ này.

## 5. Cần nhóm trưởng quyết

Giữ nguyên ba câu ở `BAO_CAO_2811.md` mục 5: bộ riêng hay gộp vào `scrapevi`; kênh công ty nhỏ; ngưỡng vết cắt của bộ lọc. `data/scrape/channels_whitelist.tsv` (đã thêm các kênh mới) vẫn chưa commit, chờ câu thứ nhất.

## 6. Đợt hai trong ngày: kiểm lại «học thêm tệp thật» trên 37 nhóm mới

**Giả thuyết:** kết quả 27/11 (đầu đổi giọng cả tệp học thêm tệp thật cào thì bớt vu oan) chỉ dựa trên 8 nhóm kênh tiếng Việt. Nếu đúng thật thì nó phải lặp lại trên nhóm kênh mà không mô hình nào từng thấy.

**Đã làm:** trích vector cho `p2x_caovi` (GPU), học lại bản sao đầu đổi giọng đúng công thức 27/11, chấm 273 tệp của 37 nhóm mới. Biến thể và hệ số lặp giữ nguyên từ 27/11; không chọn gì trên bộ mới. Mã: `lanes/P2/dau_ca_tep/kiem_nhom_moi.py`; bảng đầy đủ: `lanes/P2/dau_ca_tep/KET_QUA_NHOM_MOI.md`.

| Biến thể (ngưỡng theo luật hệ thống) | Vu oan trên 37 nhóm mới | Nhóm bị vu oan | Bắt đổi giọng tự nhiên vi | Bắt đổi giọng trên tệp cào cũ vi |
|---|---|---|---|---|
| `goc` (không thêm gì) | 12/273 = 4,4 % | 4/37 | 69,0 % | 65,9 % |
| `am_cung_x5` (thêm 77 tệp âm cứng v1) | 7/273 = 2,6 % | 4/37 | 68,0 % | 62,2 % |
| `that_x5` (thêm mọi tệp thật cào cũ) | **0/273** | 0/37 | 69,9 % | **49,6 %** |

- **Kết quả 27/11 lặp lại trên nhóm chưa thấy.** Ở cùng mức bắt trên tập tự nhiên (69 %), `goc` vu oan 12 tệp, `that_x5` 0 tệp. Ưu thế giữ ở mọi ngân sách đã quét: ví dụ ở mức bắt tự nhiên 75–76 %, `goc` vu oan 23 tệp, `that_x5` 5 tệp. AUC «đổi giọng tự nhiên so với tệp thật mới» tăng 0,910 → 0,945.
- **Con số 0 không nên đọc là 0 %.** 0 / 37 nhóm cho chặn trên 95 % là khoảng 8 % số nhóm. Tệp mới gần ngưỡng nhất chỉ thấp hơn ngưỡng 0,004; có 3 tệp trong khoảng 0,01 dưới ngưỡng.
- **Bằng chứng theo nhóm còn mỏng:** 12 tệp vu oan của `goc` nằm trong 4 nhóm kênh. Cả 4 nhóm đều giảm, không nhóm nào tăng (p theo nhóm 0,125; p theo tệp 0,0005 là lạc quan).
- **Mức hệ thống (mô phỏng):** thay đầu này bằng `that_x5` thì vu oan trên bộ mới từ 7,3 % (`goc`) xuống 2,9 %, bằng đúng mức khi tắt hẳn đầu này. 8 tệp vu oan còn lại và 31 tệp 04 đều do đầu khử ồn.

**Ô tụt:** bắt đổi giọng trên tệp cào cũ đã sửa giảm 65,9 → 49,6 % (27/11 đo được 61,5 → 51,1 %). Trên nhóm mới chưa đo được vì bộ mới không có bản sửa.

**Giới hạn:**
- Nhóm kênh là mới, nhưng kiểu nguồn thì không: cùng YouTube, cùng chuỗi cào, cùng kiểu mã hoá với tệp cào cũ. Mô hình có thể đang học «tệp kiểu YouTube là thật», tức hạ điểm cả tệp thật lẫn tệp sửa của kiểu nguồn này; ô tụt ở trên khớp với cách giải thích đó. Kết quả không nói gì về cuộc gọi hay ứng dụng nhắn tin.
- Học lại hai lần không cho đúng cùng số: `goc` lệch 1–4 điểm giữa lần 27/11 và lần này (chưa tìm nguyên nhân). Chênh lệch nhỏ hơn mức đó không đọc được.
- Rà soát mã độc lập: không tìm thấy đường rò rỉ dữ liệu (đã đối chiếu người nói, bản ghi, đoạn host, video, kênh với mọi bộ có thể nằm trong tập học) và không có lỗi làm sai số. Các góp ý về cách trình bày (khoảng tin cậy của số 0, cột giá phải trả, kiểm định theo nhóm) đã đưa vào bảng.

## 7. Bước tiếp

- **Dựng bản sửa 02 / 03 từ host mới** để đo mức bắt trên nhóm chưa thấy: đây là mảnh còn thiếu để biết `that_x5` đổi vu oan lấy phát hiện với giá bao nhiêu.
- **Thử cùng cách cho đầu khử ồn cả tệp:** nó gây toàn bộ 8 tệp vu oan và 31 tệp 04 còn lại trên bộ mới.
- Nghe mẫu 5 % host mới và 10 tệp bị loại vì «quá nhiều vết cắt».
- Bộ âm cứng v2 và kho phân vị: thêm 37 nhóm tiếng Việt mới.
- Dựng bản sửa 02 / 03 từ host mới để đo Req 2 trên nhóm kênh chưa thấy.
- Muốn thêm kênh nữa thì phải tìm và chọn kênh mới (81 kênh đã chọn đã khai thác hết). Theo tỉ lệ hiện tại, cần chọn khoảng 3 kênh để được 1 kênh dùng được.
