# P2 — Báo cáo 11–12/12/2026: thêm 32 nhóm kênh ghi âm thật tiếng Anh (`p2x_caoen`)

Người làm: Nhật (P2) cùng Claude. Số đo là **thăm dò**: GPU fp32, và dữ liệu cào là tập kiểm thử của cả nhóm. Đây không phải số nộp.

## Vì sao làm

Ngày 06/12, với ngưỡng «max», vu oan trên ghi âm thật tiếng Anh ngoài đời ở ngân sách F là 16/157 = 10,2 %. Đích là ≤ 8 %.

Phần lớn vu oan nằm ở fold 3: 10/70 tệp. Fold 3 chứa 70 trên 157 tệp tiếng Anh, nên ngưỡng ngoài đời cho fold 3 chỉ được đặt từ 87 tệp của 8 nhóm còn lại. Nói cách khác, tiếng Anh có quá ít nhóm kênh ngoài phần giữ riêng: chỉ 12 nhóm.

15 nhóm `scrapeen` khác bị luật tập khoá tiếng Anh loại (crc32 lẻ), nên không dùng được. Cách giải là cào thêm kênh mới.

## Đã làm

1. **Mở rộng chuỗi cào của P2 cho tiếng Anh**, chọn qua biến `P2_LANG`; mặc định vẫn là `vi`, nên luồng tiếng Việt không đổi.
   - Các tệp sửa: `lanes/P2/cao/chi_kenh_moi.py`, `goi_y_kenh.py`, `chay_gpu_cao.py`, `tinh_trang.py`, `dung_bo.py`, `the_bo.py`, `kham_pha.sh`, `tai.sh`, `sau_tai.sh`.
   - Kênh tiếng Anh phải tránh thêm luật khoá người nói tiếng Anh của `v6.common.lockbox_reason`: crc32('yt:<kênh>') % 2 == 1.
   - Sau khi gom giọng, `dung_bo.py` kiểm cả tên nhóm. Trước khi ghi host và manifest, hàm `kiem_khong_khoa` chặn lần cuối mọi bản ghi rơi vào tập khoá.
   - Hai lượt review không còn lỗi CRITICAL hay HIGH. Hai lỗi HIGH ở lượt đầu (lọt tập khoá) đã sửa.
2. **Chọn kênh.**
   - Chạy 18 truy vấn tiếng Anh có lọc CC và được 2 119 kênh. Bỏ 761 kênh thuộc tập khoá. Sơ lọc còn 144 kênh, rồi chọn tay **68 kênh không chuyên**, chủ yếu là bản ghi Zoom hay bản ghi tự quay: họp nhóm người dùng, câu lạc bộ đọc sách, journal club, bảo vệ luận án, lớp học, webinar.
   - Lý do chọn từng kênh nằm trong `lanes/P2/cao/kenh_en_1112.tsv`. Whitelist chung có thêm 68 dòng `lang=en`; bản cũ sao lưu ở `data/scrape/channels_whitelist.truoc_1112.tsv`.
3. **Tải 3 lô**, mỗi lô 30 tệp ở 1 MB/s, cách nhau ≥ 3,5 giờ, không cookie. **Không lô nào bị chặn.**

   | Bước | Kết quả |
   |---|---|
   | Có video qua cổng giấy phép CC | 64 kênh |
   | Tải về | 89 tệp / 46 kênh |
   | Qua kiểm định dạng | 89 tệp |
   | Qua lọc nội dung | **44 tệp / 34 kênh** (26,1 h). Bị loại chủ yếu vì `too_many_cuts`: 41 tệp |

   Kế hoạch tải còn 46 tệp, chưa tải.
4. **Căn chữ và nhận dạng ngôn ngữ chạy trên GPU.**
   - Máy chưa có mô hình `facebook/wav2vec2-base-960h`, nên đã tải vào `.hf_cache/hub`. Lần tải đầu lỡ vào `D:/hf-cache`; bản thừa ở đó chưa xoá.
   - Kiểm tay: cả 918 đoạn đều có chữ tiếng Anh thật.
5. **Gom giọng:** không kênh mới nào bị gộp với kênh khác. Chỉ ba phòng FOSDEM cũ gộp với nhau, và việc này không ảnh hưởng bộ mới.
6. **Bộ `data_labels/v6/p2x_caoen`:**
   - 251 tệp bản gốc (nhãn 01 «có khả năng»), 32 nhóm kênh, 42 video, 0,83 giờ. 7 tệp bị K1 loại ('04') nên không vào phép đo; còn 244 tệp / 31 nhóm.
   - Fold người nói: 1: 65 tệp · 2: 72 · 3: 30 · 4: 84.
   - `kiem_bo --moi` ĐẠT, `lockbox check` ok. Thẻ bộ: `data_labels/v6/p2x_caoen/README.md`.
   - Bộ này **chưa có luật giữ riêng** (`giu_rieng.BO_GIU` chỉ có `p2x_caovi`, `scrapeen`), nên mọi nhóm của nó vào quần thể «sau». Nếu sau này định nhóm giữ riêng cho bộ thì phải chọn trước khi dùng các ngưỡng dưới đây.
7. **Chạy e2e GPU fp32** với tag `_p2_caoen_gpu`: 251/251 tệp, không lỗi. Giải mã lại bằng công cụ ngưỡng khớp nhãn e2e 251/251.

## Kết quả: thêm `p2x_caoen` vào quần thể đặt ngưỡng «max»

Bảng đầy đủ ở `lanes/P2/tham_do/KET_QUA_VU_OAN_EN_CAOEN.md`, mã đo ở `lanes/P2/tham_do/vu_oan_en_caoen.py`.

Cách đo:
- Chế độ `max_diem`: cả 6 kênh dùng ngưỡng «max».
- Ngưỡng của fold k chỉ dùng tệp ở fold ≠ k. Nhóm giữ riêng không vào quần thể đặt ngưỡng.
- Khoảng 95 % lấy bằng bootstrap theo nhóm kênh.

| Ngân sách | Chỉ số | Trước | Sau (+ `p2x_caoen`) |
|---|---|---|---|
| **ns3** | Vu oan `scrapeen` thật (đích ≤ 8 %) | 9/157 = 5,7 % (1,6–10,6) | **3/157 = 1,9 % (0,0–4,8)** |
| ns3 | Req 4 naten OOF (đích ≤ 3 %) | 1,6 % (0,7–2,8) | **1,3 % (0,4–2,4)** |
| ns3 | Req 2 naten OOF | 52,3 % | 51,5 % (−0,8 điểm) |
| ns3 | Bắt bản sửa `scrapeen` | 61,4 % | 58,2 % (−3,2 điểm) |
| F | Vu oan `scrapeen` thật (đích ≤ 8 %) | 16/157 = 10,2 % (4,6–16,2) | 13/157 = 8,3 % (4,4–11,9) — chưa đạt |
| F | Req 4 naten OOF (đích ≤ 3 %) | 2,7 % (1,5–4,1) | 4,2 % (2,6–6,0) — tụt, không đạt |
| F | Req 2 naten OOF | 60,8 % | 63,2 % |

**Ở ns3**, mọi chỉ số về vu oan tiếng Anh đều đạt đích:
- Vu oan ngoài đời giảm từ 5,7 xuống 1,9 %. Riêng fold 3 giảm từ 7/70 xuống 1/70.
- Req 4 naten cũng giảm nhẹ.
- Cái giá là mất 0,8 điểm Req 2 naten và 3,2 điểm bắt bản sửa ngoài đời. Cả hai đều dưới mức cho phép 5 điểm.

**Ở F**, vu oan ngoài đời giảm nhưng chưa xuống dưới 8 % (8,3 %), còn Req 4 naten tăng từ 2,7 lên 4,2 %. Mình đã kiểm nguyên nhân:
- Ngưỡng «max» cũ của kênh `den` ở fold 2–3 là 0,96, trong khi ngưỡng tự nhiên chỉ 0,58–0,62.
- Ngưỡng cũ cao như vậy chỉ do 4–5 tệp `scrapeen` quyết định, chủ yếu từ hai phòng FOSDEM (`h2213`, `ub5230`): phân vị 3 % trên 87–134 tệp.
- Khi quần thể có 401 tệp, ngưỡng rơi về gần mức tự nhiên (0,64–0,74). Vì vậy con số 2,7 % ở F trước đây là nhờ may, không phải hệ thống giữ được. Ở F, Req 4 naten nằm quanh mức của ngưỡng tự nhiên.

**Kết luận:** ở điểm vận hành ns3, ngưỡng «max» có tính 32 nhóm mới đưa vu oan tiếng Anh ngoài đời xuống 1,9 % mà vẫn giữ Req 4 naten 1,3 %. Ở F không nên dùng «max» để giữ Req 4: nó chỉ ổn định khi quần thể ngoài đời đủ lớn, và khi đó nó không còn kìm được vu oan trên naten nữa.

## Giới hạn

- Số GPU fp32, chưa đo int8 CPU.
- `scrapeen` chỉ có 12 nhóm ngoài phần giữ riêng và fold 3 chiếm 70/157 tệp, nên số rất dao động (ns3: 0,0–4,8 %). Phương pháp lại được chọn để hạ đúng hàng này, nên con số 1,9 % dễ lạc quan hơn thực tế.
- Hàng vu oan `p2x_caoen` ở bảng đầy đủ không so trước/sau trực tiếp được: cột «sau» đặt ngưỡng bằng chính bộ đó ở fold khác (cùng nguồn).
- Nhãn 01 của dữ liệu cào là «có khả năng»: chưa ai nghe tay để xác nhận.
- Gom giọng bỏ qua kênh tập khoá, nên không bắt được trường hợp một kênh mới trùng giọng với một kênh khoá cũ. Giới hạn này cũng có ở luồng tiếng Việt.
- 12 nhóm `scrapeen` giữ riêng chưa được chấm: đó là tập đo chung, chỉ chạy một lần cho bản đã chốt.
- 36/68 kênh đã chọn chưa có tệp trong bộ: 4 kênh không qua cổng, 18 kênh chưa tải, các kênh còn lại bị bộ lọc loại hết. Lý do từng kênh có trong thẻ bộ.

## Việc tiếp

1. Gửi P0 kết quả này, gộp vào đề xuất ngưỡng «max». Cần nói rõ ba điều:
   - «max» phải áp cả cho đầu cả tệp;
   - nên chốt ở ns3;
   - ở F, «max» không giữ được Req 4 naten khi quần thể ngoài đời lớn.
2. ~~Tải nốt 46 tệp còn lại~~ — lô 4 và lô 5 đã tải hết kế hoạch, bộ dựng lại hai lần (các mục bổ sung cuối tệp). Còn lại: tải bù cho các kênh chưa có tệp.
3. ~~Thêm `p2x_caoen` vào kho phân vị tệp thật (bản v3)~~ — xong 13/12: `experts/P2/kho_that_v3/`, en 341 tệp / 35 nhóm kênh (v2: 150 / 12). Hàng «khử ồn ứng dụng en» (7 tệp) thì bộ này không lấp được: vẫn cần cài `webrtc-noise-gain` hoặc xin P0 tệp `v6/phone`.
4. ~~Thêm `p2x_caoen` vào bộ âm cứng v3~~ — xong 13/12: `data_labels/v6/p2xamcung3/` (319 tệp = 245 của v2 + 74 của `p2x_caoen`; bỏ nhóm giữ riêng theo luật crc32), ĐẠT `kiem_bo --moi` và `lockbox check`.

## Bổ sung 12/12 tối — lô tải 4 và dựng lại `p2x_caoen`

Các phần trên giữ số của bộ 251 tệp. Nhật đồng ý dựng lại; bộ cũ, host và tệp trùng lặp chuyển sang `_quarantine/*_1212` (nhật ký `data/scrape/_quarantine/moved.jsonl`), điểm cũ vẫn ở tag `_p2_caoen_gpu`.

- **Lô 4** (22:14–22:44): tải 29 tệp, không bị chặn; 29/29 qua kiểm định dạng, 15 video qua lọc nội dung. Cộng dồn: 118 tệp / 60 kênh tải về, 59 tệp / 45 kênh qua lọc (34,0 h); (ước tính «còn 17 tệp» lúc này là sai: kế hoạch chỉ còn 8 tệp).
- Nhận dạng ngôn ngữ: 106/479 đoạn mới dưới ngưỡng tiếng Anh, tập trung ở 5 video nói tiếng Pháp, Hà Lan, Mã Lai, Phần Lan, xứ Wales; bước dựng host bỏ từng đoạn đó (`lid_lech`). Gom giọng: không kênh mới nào bị hợp; một cặp kênh mới cần nghe (độ giống 0,93, dưới ngưỡng hợp).
- **Bộ mới:** 337 tệp, 43 nhóm, 57 video, 1,15 giờ; ĐẠT `kiem_bo --moi`, `lockbox check` ok; thẻ bộ viết lại. E2e GPU fp32 tag `_p2_caoen2_gpu` 337/337 tệp, không lỗi.
- **Đo lại** (`KET_QUA_VU_OAN_EN_CAOEN.md`, `KET_QUA_DIEM_VAN_HANH.md` đã sinh lại):

| Chỉ số | Bộ 251 tệp | Bộ 337 tệp |
|---|---|---|
| ns3, «max» 4 bộ: vu oan `scrapeen` | 1,9 % (0,0–4,8) | 1,3 % (0,0–3,7) |
| ns3, «max» 4 bộ: Req 4 naten | 1,3 % | 1,3 % (0,4–2,4) |
| ns3, «max» 4 bộ: Req 2 naten | 51,5 % | 50,3 % |
| ns3: `p2x_caoen` khi là nguồn chưa thấy, tự nhiên → «max» 3 bộ | 7,4 → 4,1 % | 6,7 → 4,5 % |
| F, «max» 4 bộ: Req 4 naten | 4,2 % | 3,4 % (2,0–4,9) |
| F, «max» 4 bộ: vu oan `scrapeen` | 8,3 % | 8,9 % |

Kết luận không đổi: chốt «max» ở ns3. Bằng chứng nguồn chưa thấy ở ns3 yếu đi (giảm 2,2 điểm, hai khoảng chồng nhau); ở F nó rõ (19,1 → 6,7 %). Thư `lanes/DE_XUAT/1212_P2_chot-nguong-max-o-ns3.md` đã dùng số mới. Nếu áp luật giữ riêng `giu_rieng.py` cho bộ này thì 20 / 42 nhóm có tệp đo bị giữ riêng.

## Bổ sung 13/12 — lô tải 5 (cuối) và dựng lại `p2x_caoen` lần nữa

Nhật đồng ý. Bộ 337 tệp, host và tệp trùng lặp chuyển sang `_quarantine/*_1312` (ghi `moved.jsonl`); điểm cũ ở tag `_p2_caoen2_gpu`.

- **Lô 5** (18:11–18:19): tải 8 tệp, hết kế hoạch, không bị chặn; 8/8 qua kiểm định dạng, 7 video qua lọc. Cộng dồn: 126 tệp / 64 kênh tải về, 66 tệp / 49 kênh qua lọc (37,3 h). LID: 9/231 đoạn mới dưới ngưỡng. Không kênh mới nào bị hợp giọng.
- **Bộ mới:** 379 tệp, 47 nhóm, 64 video, 1,29 giờ; ĐẠT `kiem_bo --moi`, `lockbox check` ok; thẻ bộ viết lại. E2e GPU fp32 tag `_p2_caoen3_gpu` 379/379, không lỗi.

| Chỉ số | 251 tệp | 337 tệp | 379 tệp |
|---|---|---|---|
| ns3, «max» 4 bộ: vu oan `scrapeen` | 1,9 % | 1,3 % | 1,3 % (0,0–3,7) |
| ns3, «max» 4 bộ: Req 4 naten | 1,3 % | 1,3 % | 1,1 % (0,3–2,0) |
| ns3, «max» 4 bộ: Req 2 naten | 51,5 % | 50,3 % | 47,9 % |
| ns3, «max» 4 bộ: bắt bản sửa en | 58,2 % | 59,8 % | 56,2 % |
| ns3: `p2x_caoen` nguồn chưa thấy, tự nhiên → «max» 3 bộ | 7,4 → 4,1 % | 6,7 → 4,5 % | 8,0 → 4,6 % |
| F, «max» 4 bộ: Req 4 naten | 4,2 % | 3,4 % | 4,2 % |
| F, «max» 4 bộ: vu oan `scrapeen` | 8,3 % | 8,9 % | 7,0 % |

Kết luận vẫn là «max» ở ns3, nhưng cái giá tăng theo cỡ quần thể tiếng Anh: Req 2 naten mất 12,1 điểm so với ngưỡng tự nhiên (trước là 8,5 rồi 9,7). Thư P0 đã dùng số 379 tệp và nêu rõ điểm này. Luật giữ riêng `giu_rieng.py` nếu áp cho bộ này: 23 / 46 nhóm.
