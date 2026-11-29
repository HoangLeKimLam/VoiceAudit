# P2 — Báo cáo 26/11/2026: bộ lành tính ghép cặp theo cơ chế

Người làm: Nhật (P2) cùng Claude. Tiếp theo `BAO_CAO_1211.md` mục 4.3, việc 3.

**Tóm tắt.** Đã dựng bộ lành tính ghép cặp (2 × 930 tệp, 31 điều kiện) và chấm đầu–cuối đủ 1860 tệp. Vu oan trên ghi âm cào chủ yếu là thuộc tính của **bản ghi gốc**, không phải của biến đổi lành tính: bản không biến đổi đã bị vu oan 14/60, và 10 tệp gốc chiếm 215/314 lượt vu oan. Phần lớn biến đổi không làm tăng vu oan; nén lại còn làm giảm. Hai cơ chế có dấu hiệu làm tăng: tự chỉnh mức và tạm dừng ghi. **Lượt chấm chạy trên GPU (fp32), khác cấu hình phát hành (int8 trên CPU), và hai cấu hình cho nhãn khác nhau trên 22/449 tệp đối chiếu** — số tuyệt đối dưới đây chưa phải số của cấu hình phát hành. Ở mức tổng trên toàn bộ tệp thật của bộ cào thì hai cấu hình gần bằng nhau (13,2 % so với 13,0 %, mục 9). Đã dựng **bộ âm cứng v1** (82 tệp, mục 9).

---

## 1. Giả thuyết

Vu oan 13 % trên ghi âm cào do một vài cơ chế lành tính gây ra (nén, tự chỉnh mức, rớt gói…). Nếu đúng: bản gốc ít vu oan, bản đã qua cơ chế đó vu oan tăng rõ.

## 2. Đã làm

- **Bộ dữ liệu** `data_labels/v6/p2xlanhvi`, `p2xlanhen` (mã: `lanes/P2/lanh_tinh/dung_bo.py`): mỗi ngôn ngữ 30 tệp thật gốc từ `scrapevi` / `scrapeen` (≥ 7 s, lấy vòng tròn theo nhóm kênh: vi 8 nhóm, en 20 nhóm) × 31 điều kiện; mọi bản ghi nhãn 01. `kiem_bo --moi` ĐẠT, `lockbox check` đạt.
- **Điều kiện:** gốc · 10 cấu hình nén · 3 nén lặp · 5 tinh chỉnh thiết bị · 2 đổi tần số · 5 cắt / âm lượng / tốc độ · 5 khác (DTX, rớt gói 2 % và 5 %, tạm dừng ghi, cổng ồn).
- **Chấm:** `e2e_test` điểm F, có ngưỡng theo độ dài, định tuyến fold, `--no-pdf`. Phân tích từng cặp so với bản gốc: `lanes/P2/lanh_tinh/phan_tich.py` → `lanes/P2/lanh_tinh/KET_QUA.md`.
- **Chạy trên GPU:** `lanes/P2/lanh_tinh/chay_gpu.py` đưa XLS-R, FT-2, Whisper, AST, nhận dạng lời lên GPU bằng cách vá lúc chạy, không sửa mã sản phẩm. 0,43 s / tệp (CPU: 4,5 s). PyTorch CUDA cài riêng ở `.cache/gpu_lib`, `.venv` giữ nguyên.

## 3. Kết quả (GPU fp32, gộp hai ngôn ngữ, 60 cặp mỗi điều kiện)

| Nhóm | Vu oan | So với bản gốc (01→vu oan / vu oan→01) |
|---|---|---|
| **Bản gốc, không biến đổi** | **14/60 = 23,3 %** (vi 8/30, en 6/30) | — |
| Nén ≥ 24 kbps (MP3, AAC, Opus 24 / 48) | 10,0–18,3 % | 0–1 / 3–9: giảm |
| Nén lặp | 11,7–13,3 % | 0–2 / 6–9: giảm |
| Opus 12 kbps (dưới 24 kbps, báo riêng) | 25,0 % | 8 / 7 |
| Tự chỉnh mức | **35,0 %** | **7 / 0** (p = 0,016) |
| Lọc thông cao, EQ, chuẩn hoá độ lớn | 13,3–23,3 % | không đổi rõ |
| Đổi tần số 44,1 kHz | 20,0 % | 1 / 3 |
| Cắt đầu–cuối, âm lượng ± 6 dB, tốc độ ± 5 % | 18,3–23,3 % | không đổi rõ |
| Rớt gói 2 % / 5 % | 21,7 % / 23,3 % | 6 / 7 · 6 / 6 (riêng en 5 %: 6 / 2) |
| Tạm dừng ghi | **31,7 %** | 9 / 4; 7 tệp bị gán **03** (en 7 / 1, p = 0,07) |
| Cổng ồn | 20,0 % | 4 / 6 |
| 8 kHz (AMR-NB, G.711, hạ 8 kHz) | không chấm | K1 chuyển 04 «băng hẹp» 54/60 mỗi điều kiện |

- **Vu oan theo tệp gốc:** 314 lượt vu oan trên 60 tệp gốc × 27–30 điều kiện; 10 tệp gốc chiếm 215 (68 %); 22 tệp gốc không bị vu oan ở điều kiện nào; 9 tệp bị vu oan ở ≥ một nửa số điều kiện.
- **Theo nhóm kênh:** bản gốc bị vu oan ở 10/28 nhóm.
- **Nhãn bị gán:** gần hết là 02; 03 xuất hiện ở tạm dừng ghi (7), rớt gói 5 % (2).
- p là McNemar hai phía, chưa hiệu chỉnh cho 30 phép so; sau Bonferroni (p < 0,002) không phép nào còn ý nghĩa. Coi các dòng trên là gợi ý.
- Đích «mỗi cơ chế ≤ 8 %» không đo được bằng số tuyệt đối khi bản gốc đã ở 23 %: gần như mọi dòng đều «vượt». Thước có nghĩa hơn là mức tăng so với bản gốc.

## 4. GPU so với cấu hình phát hành

Trên 449 tệp đã chấm bằng CPU int8 trước đó (403 tệp được chấm):

| | CPU int8 | GPU fp32 |
|---|---|---|
| Vu oan | 28 | 16 |
| Tệp đổi nhãn | — | 22 (02→04: 8 · 04→01: 5 · 02→01: 3 · 03→01: 3 · 01→02 / 03 / 04: 3) |
| Quyết định K1 khác | — | 0 |
| Lệch điểm đầu khử ồn / đổi giọng (trung bình trị tuyệt đối) | — | 0,049 / 0,035 |

- CPU vu oan → GPU không: 14; ngược lại: 2 (p = 0,004). GPU fp32 cho ít vu oan hơn một cách có hệ thống trên phần đối chiếu này.
- Chưa tách được nguyên nhân: lượng tử hoá int8 của XLS-R / FT, hay khác biệt số học khác. Chưa chạy fp32 trên CPU để tách.
- `Y_TUONG_CHUNG.md` ghi «int8 vs fp32 XLS-R: như nhau»; số ở đây không khớp nhận định đó trên ghi âm cào → gửi P0 (`lanes/DE_XUAT/2611_P2_int8-vs-fp32.md`).
- 18 bản gốc có ở cả hai lượt: nhãn trùng hết (16 × 01, 2 × 04).

## 5. Ô tụt

Không có: đợt này chỉ đo, chưa đổi mô hình hay ngưỡng.

## 6. Giới hạn

- Chưa có hàng khử ồn đơn sơ của ứng dụng (WebRTC NS 0–2): không có thư viện chạy được trên máy.
- Cổng ồn gần như không tác động trên 11/30 tệp vi và 1/30 tệp en.
- Biến đổi là giả lập (ffmpeg / numpy); tệp gốc là bản cào, chỉ «01 có khả năng».
- Bản gốc vu oan 23 % cao hơn số 13 % của cả bộ cào; mẫu ở đây chỉ lấy tệp ≥ 7 s và chia đều theo nhóm kênh, lại chấm fp32, nên không so thẳng được.
- Lượt CPU int8 dừng ở 449/1860 tệp.

## 7. Bước tiếp

1. Hỏi P0 về lệch int8 / fp32; nếu cần số của cấu hình phát hành thì chấm nốt 1411 tệp còn lại bằng CPU (`chay_song_song.py --n 6 --luong 1`, tải CPU khoảng 23 %).
2. Nghe 11 điểm nổ trong bộ nghe (mục 8) và ghi vào `danh_sach.csv` — việc của Nhật.
2b. Bộ âm cứng: gửi v1 cho nhóm trưởng (âm thanh qua Drive); v2 thêm tệp sát ngưỡng, tệp dài (`longvi`, `longen`), và kiểm lại ở int8 trước khi các lane dùng để học.
3. Tự chỉnh mức và tạm dừng ghi: tăng số cặp (≥ 100) để kết luận chắc.
4. Thêm hàng khử ồn ứng dụng khi có thư viện WebRTC.

## 8. Ai nổ, ở đâu (đọc hồ sơ của 314 tệp bị vu oan)

Mã: `lanes/P2/lanh_tinh/ai_no.py`, `lanes/P2/lanh_tinh/diem_no.py`. Cùng lượt GPU fp32 ở mục 3.

| Dòng gây vu oan | Số tệp vu oan có dòng đó | Ở bản gốc |
|---|---|---|
| Đổi giọng một đoạn (`02_giong_cuc_bo`) | 154 (49 %) | 7 |
| Đổi giọng cả tệp (`02_giong_toan_cuc`) | 86 (27 %) | 3 |
| Khử ồn một đoạn (`02_nen_cuc_bo`) | 59 (19 %) | 4 |
| Xoá lời / ghép (`03_*`) | 11 (4 %) | 0 |
| Khử ồn cả tệp (`02_nen_toan_cuc`) | 6 (2 %) | 0 |

- **Hai kênh đổi giọng gây 76 % vu oan.** Kênh ghép / xoá gần như không vu oan trên bộ này (11 tệp, phần lớn ở điều kiện tạm dừng ghi).
- **Mỗi tệp vu oan thường chỉ có một dòng:** 280/314 tệp.
- **Dòng đoạn bám đúng một chỗ trong bản ghi.** Ở 10 tệp gốc bị vu oan nhiều nhất, dòng đoạn rơi vào cùng một thời điểm (lệch ≤ 1 s) qua 10–30 điều kiện biến đổi; ví dụ `v6scrapeen_nguyen_ban_0201`: 25/25 điều kiện đều báo quanh giây 10,3. Nén, lọc, đổi âm lượng không xoá được tín hiệu này → nguyên nhân nằm trong chính âm thanh tại điểm đó.
- **Hai tệp chỉ bị đầu đổi giọng cả tệp:** `v6scrapevi_nguyen_ban_0271` (28/28 điều kiện), `v6scrapeen_nguyen_ban_0382` (25/28).
- **Không gắn với cờ QC hay kiểu kênh:** 9 tệp bị vu oan ≥ nửa số điều kiện và 22 tệp không bao giờ bị có phân bố `gated_floor`, loại kênh, nhóm nội dung tương tự nhau.

**Giả thuyết «tại điểm nổ là người khác nói» — không được ủng hộ.** Đo vector giọng (Resemblyzer, cửa sổ 1,6 s) tại 11 điểm nổ ổn định, xếp hạng so với mọi cửa sổ khác của chính tệp: độ giống giọng tại điểm nổ 0,62–0,89, gần trung vị của tệp; phân vị trung vị 21 (7 điểm đổi giọng đoạn) và 42 (4 điểm khử ồn đoạn); chỉ 2/11 điểm ở phân vị ≤ 10. Mẫu nhỏ, chưa kết luận được gì hơn; cần nghe.

**Bộ nghe:** `data_labels/v6/_p2_nghe/diem_no/` — 11 điểm nổ, mỗi điểm một đoạn ± 3 s và cả tệp gốc, kèm `danh_sach.csv` (có liên kết nguồn đúng thời điểm với video YouTube, cột trống để ghi nghe thấy gì).

### 8.1 Nghe 11 điểm nổ (Nhật, 26/11) và phép đo «nền tắt hẳn»

Ghi chú nghe: `lanes/P2/lanh_tinh/NGHE_DIEM_NO.csv`. Một người nghe, đoạn ± 3 s.

| Loại dòng | Số điểm | Nghe thấy |
|---|---|---|
| Đổi giọng đoạn | 7 | không có gì: 4 · đổi micro: 2 · tiếng cười: 1 |
| Khử ồn đoạn | 4 | không có gì: 3 · chưa ghi: 1 |

- 7/10 điểm đã ghi không nghe ra gì; 3 điểm có sự kiện tự nhiên, đều ở kênh đổi giọng đoạn.
- **Kênh khử ồn đoạn nổ ở chỗ nền tắt hẳn.** Tai không nghe ra, nhưng đo được: trên 21 dòng khử ồn đoạn của bộ âm cứng v1, tỷ lệ khung «tắt» (năng lượng sát sàn, sàn dưới −75 dBFS) quanh điểm báo có phân vị trung vị 78 so với mọi vị trí khác của chính tệp; 12/21 dòng ở phân vị ≥ 75 (ngẫu nhiên thì khoảng 5; p = 0,002). 16/21 dòng nằm trong tệp có sàn im lặng số. Đây là dấu vết của cổng ồn / khử ồn trong ứng dụng họp trực tuyến — thuộc nhãn 01. Mã: `lanes/P2/am_cung/nen_tat.py`.
- **Kênh đổi giọng đoạn thì ngược lại:** 32 dòng, phân vị trung vị 26, 15/32 dòng ở phân vị ≤ 25 (p = 0,006) — nổ ở chỗ có lời liên tục, không liên quan nền tắt. Nguyên nhân vẫn chưa rõ; hai ca «đổi micro» là gợi ý duy nhất.
- Ở cấp tệp, cờ QC `gated_floor` chỉ làm kênh khử ồn đoạn vu oan nhiều hơn một chút (10/240 = 4,2 % so với 9/382 = 2,4 %), chưa đủ để kết luận.
- Hệ quả: (a) điều kiện `cong_on` của bộ lành tính quá nhẹ (không tác động trên 12/60 tệp) nên không lộ ra cơ chế này — cần dựng lại bằng cổng tắt hẳn nền; (b) có cơ sở cho một bộ kiểm «dòng khử ồn đoạn trùng chỗ nền tắt → bác», khớp với số cũ của nhóm trưởng (luật cổng ồn: 12 → 3 %).

## 9. Chấm toàn bộ tệp thật của bộ cào trên GPU và bộ âm cứng v1

Lệnh: `chay_gpu.py chay --tag _p2_scrape_gpu -- --sets scrapevi scrapeen --n 0 --n-real 5000 --n-app 0 --no-pdf --threads 2` (622 tệp, khoảng 5 phút).

| | Tệp thật được chấm | Vu oan | Ra 04 |
|---|---|---|---|
| vi | 305 (285 bản gốc + 20 bản khử ồn ứng dụng) | 39 = 12,8 % | 47 |
| en | 317 (303 + 14) | 43 = 13,6 % | 19 |
| Tổng | 622 | **82 = 13,2 %** | 66 |

- **Khớp số chính thức ở mức tổng:** báo cáo int8 của nhóm trưởng là 95/732 = 13,0 % (vi 11,1 %, en 14,7 %). Hai mẫu không trùng hẳn. Vì vậy lệch int8 / fp32 ở mục 4 (28 → 16 trên 403 tệp của bộ lành tính) **không lặp lại ở mức tổng trên bộ cào gốc**; điều còn chắc là nhãn từng tệp đổi ở khoảng 5 % số tệp. Đã ghi vào `lanes/DE_XUAT/2611_P2_int8-vs-fp32.md`.
- **Vu oan rải nhiều nhóm kênh:** 23/28 nhóm có ít nhất một tệp bị vu oan; 5 nhóm nhiều nhất chiếm 37/82. Khác với natvi, nơi một kênh chiếm 31/42.
- **Theo chuyên gia (số tệp):** đổi giọng đoạn 26, đổi giọng cả tệp 27, khử ồn đoạn 19, ghép 6, khử ồn cả tệp 3, xoá 2. Tiếng Việt lệch về đầu đổi giọng cả tệp (19/39); tiếng Anh lệch về đổi giọng đoạn (18/43).
- **Dòng đoạn ngắn:** trung vị 0,82 s (0,4–4,8 s).

**Bộ âm cứng v1** (`lanes/P2/am_cung/dung_am_cung.py`):

- Dữ liệu `data_labels/v6/p2xamcung/` (manifest H1 + 82 tệp âm thanh, 32 MB); thẻ và bản sao manifest ở `experts/P2/am_cung_v1/` (`README.md`, `card.json`, `manifest.json`).
- 82 bản ghi (vi 39, en 43), 23 nhóm kênh, mọi bản ghi nhãn 01; `meta.am_cung.dong[]` ghi chuyên gia, lane, vị trí, điểm và ngưỡng của từng dòng báo nhầm. Cho P3: 75 tệp; cho P4: 8 tệp; P5: 0 (kênh giọng máy đang tắt).
- `kiem_bo --moi` ĐẠT, `lockbox check` đạt.
- Fold theo nhóm kênh: en f1–f4, vi f2–f4; không có fold 0 (kênh cào fold 0 là tập khoá).
- Hạn chế: nhỏ (82 tệp); chỉ gồm tệp nổ ở điểm F, chưa có tệp sát ngưỡng; chấm ở fp32; nhãn 01 của bản cào chưa nghe kiểm.

## 10. Ba phép thử ở tầng quyết định — đều không đủ

Lượt chấm `e2e_v9F_p2_scrape_all_gpu` (GPU fp32): 622 tệp thật + 1512 tệp đã sửa của `scrapevi` / `scrapeen`. Trước khi thử: vu oan 82/622 = 13,2 %; tệp sửa bị bắt (Req 2) 911/1512 = 60,3 %. `scrape*` là tập kiểm thử, nên các số dưới là **thăm dò trần của hướng**, không chọn tham số để công bố.

| Phép thử | Vu oan | Req 2 | Nhận xét |
|---|---|---|---|
| Bác dòng khử ồn đoạn khi nền tắt quanh điểm báo (`am_cung/thu_bo_kiem_nen_tat.py`, θ = 0,05) | 13,2 → 11,6 % | 60,3 → 57,4 % | mất 31/121 tệp khử ồn đoạn thật: khử ồn thật cũng tạo nền tắt |
| Như trên, chỉ bác khi nền tắt có cả trong lẫn ngoài vùng báo (φ = 0,01; chạy trực tiếp, chưa lưu mã) | 13,2 → 11,6 % | 60,3 → 58,1 % | mất 22/121 |
| Bộ kiểm cảnh báo từ đặc điểm dòng: số dòng, biên vượt ngưỡng, độ dài (`tham_do/kiem_chung_tu_dong_bao.py`) | 13,2 → 10,1 % khi bác 10 % tệp sửa | 60,3 → 54,2 % | AUC 0,68: dòng nhầm trông giống dòng đúng |

- Cộng với cổng 01 thăm dò ở `BAO_CAO_1211.md` mục 3.2 (AUC 0,78 / 0,89): **bốn cách xử lý sau khi các kênh đã chấm điểm đều đổi vu oan lấy phát hiện với tỷ giá xấu.** Với đặc trưng hiện tại, dòng báo nhầm trên tệp thật không phân biệt được với dòng báo đúng.
- **Một dấu hiệu dùng được cho P3 (bằng chứng xác nhận, không phải luật bác):** im lặng số (< −75 dBFS) có trong vùng báo mà **không có ở đâu khác** trong tệp: 29/112 dòng khử ồn đoạn đúng, 0/21 dòng nhầm trên tệp thật.
- **Giả thuyết «đổi micro / đổi kênh» cho kênh đổi giọng đoạn không đứng được ở quy mô lớn:** tương phản phổ dài hạn trước / sau điểm báo (1,5 s mỗi bên) có phân vị trung vị 34 trên 31 dòng, 0 dòng ở phân vị ≥ 90 (so với cùng thống kê ở mọi vị trí khác của tệp; chạy trực tiếp, chưa lưu mã). Lần đo đầu của mình cho kết quả ngược lại vì so sánh không công bằng (lấy cực đại trên một cửa sổ so với giá trị từng điểm); đã bỏ.

**Kết luận cho hướng đi:** đòn bẩy còn lại là chính các kênh chuyên gia và dữ liệu thật mà chúng được học — nguồn chưa thấy vu oan 10–13 %, nguồn đã thấy 1–3,4 % (`BAO_CAO_1211.md` mục 3.1).

## 11. Ghi chú vận hành

- Dừng lượt chấm giữa chừng làm tiến trình còn sống ghi dòng «không đọc được tệp»; `chay_song_song.py` và `chay_gpu.py` tự thoát khi gặp dòng này và không ghi nó.
- Chạy CPU: nhiều tiến trình, mỗi tiến trình 1 luồng. 4 tiến trình × 4 luồng làm 16 nhân vật lý bận hết mà chỉ nhanh gấp đôi.
- Quy định GPU của nhóm trưởng (26/11): huấn luyện, thử nghiệm, trích đặc trưng, cào và lọc, sinh dữ liệu chạy GPU thoải mái; phần mã và mô hình giao cho P0 để gắn vào sản phẩm phải chạy được trên CPU, không cần mạng.
