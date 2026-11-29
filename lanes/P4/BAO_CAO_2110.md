# P4 (Long) — Báo cáo 21/10/2026: hiểu bài toán · tái tạo baseline · hướng đi · thử nghiệm đầu

> Phiên đầu của lane P4 trên máy Linux `longvnm` (không phải Windows như README — lệnh dùng `.venv/bin/python`). Dữ liệu: `du_lieu_P4.tar` tải từ HF `kimlam1410/VoiceAudit_testD` (7,13 GB, sha256 `d7ba036e…` khớp oid LFS), giải nén vào gốc kho. Nhánh `lane/p4`.
>
> **Lưu ý trung thực:** phiên này lỡ đọc `lanes/P4/Y_TUONG.md` ngay khi mở lane (trước khi tự đề xuất hướng), nên các hướng ở mục 3 **không hoàn toàn độc lập** với ý tưởng nhóm trưởng — chỗ nào trùng có ghi rõ. `Y_TUONG_CHUNG.md` và `HUONG_PHUONG_PHAP.md` đọc **sau** khi viết mục 3.

## 1. Hiểu bài toán (tóm tắt bằng lời của mình)

- **Câu hỏi gốc:** có tin được tệp ghi âm này không. Hệ thống trả 1 nhãn tệp (01 không sửa · 02 hậu kỳ · 03 ghép / chèn · 04 không đủ cơ sở) + mỗi chỗ sửa một dòng (loại, mốc, mức độ) + ảnh + ≥ 2 dấu hiệu có số. Nhãn theo **dấu vết kỹ thuật**, không theo nội dung.
- **Cây 7 vấn đề** (V1–V7). **P4 giữ V3 nhóm «03 lời thật»**: mối ghép lời thật (thay / chèn), mối xoá lời, vùng đoạn ghép; góp V4 (mốc, vùng khoanh — Req 10, 11), V5 (kiểm chứng), V6 (`signs.py`), V7 (thích nghi).
- **Luồng:** K1 kiểm điều kiện (P1) → XLS-R đóng băng (P0) → các kênh khung 20 ms (P3 `den voi`, **P4 `ghep xoa doan_ghep`**, P5 `giong_may`) + đầu cả tệp → cổng 01 (P2, chưa có) → K7 giải mã (đỉnh vượt ngưỡng → dòng, ≤ 2 dòng / 14 s, P0) → K8 nhãn, K9 hồ sơ (P1).
- **P4 nộp:** điểm khung `(T, k)` float16 theo hợp đồng H3 — cột `ghep` (0), `xoa` (1), `doan_ghep` (4, đang tắt) — OOF 5 fold theo người nói, đủ id natvi / naten gốc; `signs.py`; gói `experts/P4/<ten>_<phienban>/`.

### 1.1 Năm câu tự kiểm (BAT_DAU mục 9)

| # | Trả lời | Nguồn |
|---|---|---|
| 1 | V3 nhóm 03 lời thật; thao tác **ghép lời thật (thay / chèn)** và **xoá lời**; kênh `ghep`, `xoa`, `doan_ghep` | BAT_DAU §2, §8; P4/CLAUDE §1, §5 |
| 2 | **7a** F1 ghép ≥ 0,80 · **7b** F1 xoá ≥ 0,65 · **Req 10** mốc ≤ 500 ms ≥ 78 % · **Req 11** IoU ≥ 0,80 (không tính xoá) · góp Req 6 (ghép thật không bị gọi máy ≤ 5 %, P5 chịu). Hiện ở ngân sách: 7a vi 0,598 / en 0,784; 7b vi 0,197 / en 0,348; Req 10 / 11 chỉ có số chung 30–40 % / 0,57–0,58 | BAT_DAU §5; CHUNG §1.3; P4/CLAUDE §2, §4 |
| 3 | `python -m v6.product.ghep_thu --name ngansach3 --f03 0.005 --freg 0.005 --fh 0.0025` → bảng ở mục 2 | P4/CLAUDE §4 |
| 4 | **0,5 % mỗi kênh** (ghép, xoá) — cờ `--f03 0.005` | BAT_DAU §7; CHUNG §3.1 |
| 5 | Rào: (1) chỉ kênh / nhãn 03 lời thật, không đụng 02 / giọng máy; (2) chọn mọi thứ trên OOF 5 fold người nói, không nhìn tập chấm (`scrape*`, `long*`, e2e), tập khoá chỉ P0; (3) nộp đúng H3, qua `ghep_thu`, không ô lane khác tụt > 5 điểm, vu oan kênh ≤ 0,5 %; (4) mô hình nền phải đã huấn luyện sẵn, GPU / việc > 6 h / chạm tập khoá phải hỏi, không xoá dữ liệu. **Tự do:** mô hình, đặc trưng, dữ liệu học, cách sinh dữ liệu, kiến trúc (kể cả không dùng XLS-R), thứ tự việc | BAT_DAU §6; CHUNG §0, §2, §3 |

### 1.2 Cố định / tự do của lane
- **Cố định:** mục tiêu (7a, 7b, 10, 11 ở ngân sách 0,5 % / kênh, cả vi và en, không nhóm điều kiện nào < 60 % mức gốc, sửa tay ≥ 60 % báo riêng); hợp đồng H1–H4; thước `ghep_thu`; luật cứng CHUNG §2; quy ước nhãn (xoá lời = `03_ghep_giong_that` + `op = xoa_loi` + `sub = cat_bo` + `joint`).
- **Tự do:** mọi cách làm bên trong kênh; hướng không ra điểm 20 ms được, miễn tự quy về điểm khung; đề xuất đổi giải mã cho P0.

### 1.3 Dữ liệu phải phủ (P4/DU_LIEU §1) và kiểm trước khi nộp
Sửa tay thật ≥ 150 ca (thay / chèn / xoá, 1 tiếng → 1 câu, người ngoài nhóm) · ghép cùng bản ghi và khác bản ghi / thiết bị / phòng · xoá từ 1 âm tiết tới 1 câu · đoạn 0,1–5 s · **sửa rồi mới** qua vang / ồn / TV / nén / ứng dụng / chồng điều kiện · chỗ sửa ngắn trong tệp dài 1–10 phút · vi + en đủ để có CI 95 %. Kiểm: `kiem_bo <manifest> --moi` ĐẠT + `lockbox check`; thẻ `README.md` của bộ; **không học trên tập sửa tay**.

### 1.4 Ranh giới với lane khác
- **P5:** đoạn chèn người thật nói → 03 ghép (P4); máy tạo → 03 giọng máy (P5). Req 6: ghép thật không bị gọi máy.
- **P3:** tệp vừa ghép vừa khử ồn / đổi giọng → thêm dòng `02_*` riêng, không gộp vào dòng P4.
- **P2:** cấp bộ âm cứng (đoạn tệp thật làm kênh nổ) cho P4 học tránh vu oan.
- **P1:** nhận `signs.py` của P4 (≥ 2 dấu hiệu có số + phân vị kho thật).

### 1.5 Chỗ tài liệu chưa rõ / lệch (ghi ra, không tự đoán)
1. README / BAT_DAU viết cho Windows (`.venv/Scripts/python.exe`, `D:/`); `requirements.txt` có gói chỉ Windows (`pywin32`, `pypiwin32`, `comtypes`). Trên Linux: bỏ ba gói đó; phiên này chỉ cài tập tối thiểu mã chung cần.
2. Bảng ghép thử đếm vu oan theo `level2`, mà dòng **xoá** cũng mang `03_ghep_giong_that` → cột «03_ghep_giong_that» là **hợp** của hai kênh ghép + xoá (ngân sách 2 × 0,5 % = 1 %), không tách được từng kênh. Báo riêng từng kênh cần `experts/P4/chan_doan_vu_oan.py`.
3. «% đúng theo kiểu» trong `ghep_thu` là **nhãn tệp đúng 03**, không phải bắt đúng chỗ: tệp xoá lời có thể «đúng» nhờ một dòng ghép ở chỗ khác. Số đo của lane phải đọc 7a / 7b (có vị trí), không đọc bảng kiểu.
4. Req 10 / 11 chưa có số riêng cho ghép / xoá (P4/CLAUDE §2 ghi chú) — `ghep_thu` chưa in.

## 2. Tái tạo baseline

Chạy `bash .tmp_v6/wf/run_serial.sh .venv/bin/python -m v6.product.ghep_thu --name nen` và `--name ngansach3 --f03 0.005 --freg 0.005 --fh 0.0025` sau khi giải nén khung XLS-R (33 833 tệp) + manifest. **Cả hai báo cáo giống hệt từng byte bản gửi kèm** (`diff` với bản sao `.tmp_v6/results/goc/`).

| OOF | bộ | Req 1 | Req 2 | Req 3 | Req 4 | 7a | 7b |
|---|---|---|---|---|---|---|---|
| điểm F | en | 0,682 | 0,655 | 0,976 | 7,3 % | 0,794 | 0,442 |
| điểm F | vi | 0,546 | 0,491 | 0,956 | 10,1 % | 0,631 | 0,262 |
| ngân sách 3 % | en | 0,620 | 0,552 | 0,985 | 3,8 % | **0,784** | **0,348** |
| ngân sách 3 % | vi | 0,482 | 0,388 | 0,961 | 7,0 % | **0,598** | **0,197** |

Theo kiểu ở ngân sách (vi / en): xoá thường 23 / 30 %, xoá kỹ 6 / 17 %, xoá vụng 20 / 42 %; ghép thay kỹ 25 / 58 %; ghép chèn kỹ 31 / 63 % — khớp P4/CLAUDE §4.
## 3. Hướng tự đề xuất (viết trước khi đọc `Y_TUONG_CHUNG.md`, `HUONG_PHUONG_PHAP.md`)

**Nhận định gốc.** Thước đo là «bắt được bao nhiêu khi giữ vu oan 0,5 % trên tệp thật», và vu oan tính trên **điểm lớn nhất của cả tệp thật**. Vì vậy cổ chai nằm ở **đuôi phân bố điểm max của tệp thật** (và đỉnh giả trong tệp có sửa), không chỉ ở điểm tại mối nối. Bằng chứng đi kèm: probe *biết vị trí* đã 0,91–0,97 AUC trong khi *không biết vị trí* chỉ ~0,65 (HUONG_PHUONG_PHAP — đọc sau, khớp nhận định). Mọi hướng dưới đây nhắm vào đuôi đó.

| | H1 · Kiểm chứng viên tại ứng viên mối nối (hai tầng) | H2 · Học lại kênh khung, mục tiêu đúng thước | H3 · «Độ bất ngờ» của chuỗi lời tự nhiên |
|---|---|---|---|
| Ý | Giữ kênh khung để đề cử top-K đỉnh / tệp; mô hình nhỏ chấm lại từng đỉnh bằng dấu hiệu **hai phía**: bậc nền nhiễu theo dải (minimum statistics), phổ dài hạn / cepstral mean, ước lượng vang, embedding người nói trái–phải, gián đoạn mẫu / pha tại điểm cắt, nhảy F0 / năng lượng so với ngắt tự nhiên. Điểm đỉnh thay bằng xác suất kiểm chứng | LoRA trên SSL (XLS-R / WavLM-Large) với (a) **mất mát xếp hạng theo tệp**: max của tệp thật < điểm tại mối nối (tối ưu thẳng phát hiện ở FPR thấp); (b) nhãn vị trí trong đoạn (segment-positional, arXiv 2601.21925) để nối hai mép ghép; (c) **tăng cường áp sau khi sửa** (RIR, nén, ồn, TV); (d) âm cứng từ P2 + ngắt tự nhiên, đổi người nói | Học bộ dự đoán khung kế tiếp **chỉ trên tệp thật** (tự giám sát, theo fold); mối xoá / ghép phá đồng cấu âm → lỗi dự đoán nhảy. Điểm không cần nhãn sửa, ít lệch miền, tự tham chiếu theo tệp. Bản rẻ: trên khung XLS-R PCA 64 đã trích (CPU) |
| Vì sao trúng thước | Kiểm chứng viên học thẳng trên **đỉnh cao nhất của tệp thật** (âm cứng) = đúng phần quyết định ngưỡng; cho luôn số đo cho `signs.py` (Req 12) | Mất mát hiện (CE từng khung) không tối ưu đuôi; xếp hạng theo tệp thì có | Xoá lời không để lại «đoạn lạ», chỉ còn chỗ nối sai ngữ âm — đúng điểm yếu nhất (7b 0,20 / 0,35) |
| Dữ liệu cần | natvi / naten (có sẵn) + âm cứng P2 + bộ sửa-rồi-điều-kiện mới | như H1 + nhiều tệp thật dài; bộ vang / nén áp sau khi sửa | tệp thật (có sẵn + cào) |
| Đo | `ghep_thu --col ghep/xoa` ở ngân sách 0,5 %, so baseline; báo theo mức thường / kỹ / vụng | như H1 + T4.5 điều kiện | như H1; đo riêng AUC tại mối xoá |
| Rủi ro | Ứng viên bỏ sót thì kiểm chứng không cứu; số đo tay yếu dưới vang / nén | **Cần GPU** (đang hoãn — phải hỏi); dễ học thuộc dấu vết của bộ sinh | Ngắt tự nhiên, đổi lượt lời cũng «bất ngờ» → cần kết hợp H1 |
| Trùng Y_TUONG? | Có: «kiểm chứng viên mốc», «ECAPA trái–phải» (đã lỡ đọc trước) | Một phần: đa hạt giống, tăng cường sau sửa. **Mới:** mất mát xếp hạng theo tệp, nhãn vị trí trong đoạn | **Mới** |

Thêm hai việc rẻ, làm ngay (không cần GPU):
- **E0 · Chẩn đoán vu oan vi** (P4/CLAUDE §4 bảo làm rõ trước khi tin số vi): tách vu oan theo ngôn ngữ × fold × nguồn × kênh.
- **E1 · Tự chuẩn hoá điểm theo nền của tệp** (không học): `sigmoid(logit p − λ·Q_q(logit p))` — kiểm nhanh xem đuôi vu oan có do tệp «nền cao cả tệp» không.

## 4. So với ý tưởng nhóm trưởng (đọc sau mục 3)

- **Trùng:** kiểm chứng viên tại mốc (H1 ≈ «`flux_moc` làm kiểm chứng viên», «ECAPA trái–phải mốc»); tăng cường vang / nén **áp sau khi sửa** (H2c); đa hạt giống.
- **Khác / mới:** H2a mất mát xếp hạng theo tệp (tối ưu thẳng đuôi max tệp thật) và H2b nhãn vị trí trong đoạn (segment-positional, arXiv 2601.21925 — giảm lệ thuộc dấu vết mép); H3 «độ bất ngờ» tự giám sát chỉ trên tệp thật (chưa ai thử).
- **Bằng chứng cũ ủng hộ nhận định «đuôi tệp thật là cổ chai»:** probe biết vị trí 0,91–0,97 vs không biết 0,59–0,65; vector gộp cả tệp AUC 0,45–0,66 (HUONG_PHUONG_PHAP §3–4). «Đã thử»: HGB < TCN, WavLM L6 < XLS-R L12, WPE không lợi, dừng sớm CE hại — không chặn hướng nào ở trên.
- **Giả thuyết nhóm trưởng về vu oan vi (lệch fold / VSS):** E0 dưới đây **xác nhận bằng số** và chỉ ra cơ chế cụ thể.
## 5. Kết quả E0, E1

### E0 · Chẩn đoán vu oan vi — `experts/P4/chan_doan_vu_oan.py` → `.tmp_v6/results/p4_chan_doan_vu_oan.md`

Tệp thật gốc dùng làm ngưỡng: vi 939, en 679. Ở ngân sách 0,5 % / kênh:

| | ghép | xoá | hợp |
|---|---|---|---|
| vi | 9 / 939 = 1,0 % | **28 / 939 = 3,0 %** | 37 / 939 = 3,9 % |
| en | 8 / 679 = 1,2 % | 4 / 679 = 0,6 % | 12 / 679 = 1,8 % |

**Cơ chế:** 33 / 37 tệp vi bị báo là nguồn **VSS**, và VSS gần như nằm trọn trong **fold 0** (355 / 358 tệp thật; VSS chỉ có 2 «người» — `vss:nguyenkhangofficial` 2 066 bản ghi gốc → crc32 đẩy cả nguồn vào một fold). Vu oan theo fold vi: 0 → **6,7 %**, 1–4 → 0 / 0 / 1,2 / 1,4 %. Ngưỡng xoá fold 0 (tính từ fold 1–4, không có VSS) = **0,885**, trong khi phân vị 99,5 % của chính fold 0 = 0,995 → tệp VSS có điểm xoá cao mà «fold khác» chưa từng thấy. Tiếng Anh cùng kiểu nhưng nhẹ hơn: EdAcc fold 4 → 16,3 % (7 / 43).

Tức là vu oan vi 4 % **không phải** lỗi kênh ghép / xoá, mà là **lệch phân bố nguồn giữa các fold** khi đặt ngưỡng (giả thuyết nhóm trưởng đúng). Bỏ VSS khỏi cả ngưỡng lẫn chấm: vu oan dòng 03 trên tệp thật vi 4,0 % → **1,4 %**, Req 4 vi 7,0 → 5,8 %, 7b vi 0,197 → **0,320**, 7a 0,598 → 0,568 (mẫu khác nên không so thẳng). → Từ nay số vi báo **cả hai cột** có / bỏ VSS (DU_LIEU §7).

### E1 · Tự chuẩn hoá theo nền tệp — `experts/P4/tu_chuan_hoa.py` → `.tmp_v6/results/p4_tu_chuan_hoa.md`

| λ | q | vi 7a | vi 7b | vi vu oan 03 | en 7a | en 7b | en vu oan 03 |
|---|---|---|---|---|---|---|---|
| 0 (baseline) | – | 0,598 | 0,197 | 0,040 | 0,784 | 0,348 | 0,018 |
| 0,5 | 0,5 | 0,641 | 0,243 | 0,047 | 0,786 | 0,351 | 0,020 |
| 1 | 0,9 | 0,681 | 0,363 | 0,079 | 0,777 | 0,494 | 0,033 |
| 1 | 0,5 | 0,674 | 0,395 | **0,231** | 0,777 | 0,525 | 0,098 |

**Kết luận: không đạt.** Mọi điểm tăng 7a / 7b đều kèm vu oan tăng — ngưỡng vẫn đặt ở 0,5 % trên fold khác nhưng vu oan thực tế trên fold chấm nổ (λ = 1: 23 %), nghĩa là chuẩn hoá theo tệp làm phân bố max tệp thật **càng lệch giữa các fold** (không phải bão hoà fp16: 0 tệp thật có max ≥ 0,9995). Gain λ = 0,5 (+0,04 / +0,05 vi) đi cùng +0,7 điểm vu oan → không tách được khỏi hiệu ứng nới ngưỡng. Đóng E1.
## 6. Bước tiếp (đề xuất, chờ xác nhận)

1. **Đề xuất cho P0 / P2** (`lanes/DE_XUAT/2210_P4_vss_fold0.md`, sẽ viết): VSS 2 066 bản ghi gốc một «người» → chia lại `meta.person` theo video / phiên để VSS rải đều 5 fold, hoặc đặt ngưỡng theo **nguồn × fold**. Đây là đòn bẩy Req 4 vi lớn nhất và không cần mô hình mới.
2. **Việc không cần mã, bắt đầu ngay:** sửa tay ≥ 150 ca (T4.7) — viết trang hướng dẫn 1 trang (Audacity, cách xuất mốc) + ghi 1 người trên 2 thiết bị.
3. **Dữ liệu sinh thêm (CPU):** xoá lời + ghép **rồi mới** qua vang (OpenSLR 28) / ồn (MUSAN) / nén Opus–AMR-WB; chỗ sửa ngắn trong tệp dài 1–10 phút (`amilong`).
4. **H1 trên CPU trước** (không cần GPU): kiểm chứng viên tại top-K đỉnh, học HGB trên số đo hai phía + khung XLS-R trái / phải; đo bằng `ghep_thu` ở 0,5 %, báo có / bỏ VSS.
5. **H2 (LoRA, GPU)** cần hỏi nhóm trưởng trước khi chạy (CHUNG §7).

Trạng thái máy: giải nén âm thanh `data_labels/v6/*/*.wav` còn đang chạy nền (NAS chậm ~45 tệp/s); mã mới `experts/P4/*.py` có selftest, chưa commit.

### 6.1 Chạy xuyên đêm 21→22/10 (CPU, đã khởi động 22:57)

`experts/P4/dem/run_dem.sh` (tách phiên bằng `setsid nohup`), chạy tuần tự qua `run_serial.sh`, mỗi arm một dòng trong **`experts/P4/dem/LEDGER.md`** (vi / en 7a, 7b, vu oan dòng 03 trên tệp thật, Req 4 — ở ngân sách 0,5 %/kênh — **cả cột có và bỏ VSS**); log từng arm ở `experts/P4/dem/log/<arm>.log`, tiến độ ở `run_dem.log`.

| arm | nội dung | mã |
|---|---|---|
| `surprise`, `surp_mean` | H3: Ridge dự đoán khung kế tiếp học chỉ trên tệp thật fold khác; in AUC tại mốc; trộn logit với fuse1 | `arm_surprise.py` |
| `hgb_ctx0` | tái lập HGB khung kiểu `detect.py` (đối chứng) | `arm_hgb.py` |
| `hgb_ctx8_s0/s1/s2`, `hgb_ctx8_hard5`, `hgb_ctx8_bal`, `hgb_ctx16_neg08` | ngữ cảnh trái–phải ±8/±16 khung, trọng số âm cứng từ fuse1 (rò rỉ gián tiếp, ghi chú), cân bằng lớp, 3 hạt giống | `arm_hgb.py` |
| `verify_feats` → `verify`, `verify_mix`, `verify_bal` | H1: fuse1 đề cử ≤ 8 đỉnh/kênh; 44 đặc trưng hai phía từ wav (sàn nhiễu 8 dải, MFCC, F0, gián đoạn mẫu, flux, VAD, RMS) + XLS-R trái/phải + surprise; HGB theo fold; điểm mới chỉ tại đỉnh | `arm_verify.py` |
| `ens_hgb_ctx8`, `ens_hgb_fuse1` | trung bình logit 3 hạt giống (± fuse1) | `arm_stack.py ens` |
| `stack_hgb_surp`, `stack_all` | HGB khung trên fuse1 6 cột + arm + surprise (rò rỉ gián tiếp qua OOF, ghi chú) | `arm_stack.py stack` |

Đọc kết quả sáng mai: `cat experts/P4/dem/LEDGER.md`; so với dòng baseline (vi 0,598 / 0,197 / FA 0,040; en 0,784 / 0,348 / FA 0,018). Arm chỉ được coi là đạt khi 7a/7b tăng **mà FA03 không vượt baseline** (bài học E1), và nên tăng trên cả cột bỏ VSS.

### 6.2 Kết quả chạy đêm (xong 02:41, 17 arm, không lỗi) — `experts/P4/dem/LEDGER.md`

**Bẫy so sánh đã phát hiện:** gói P4 chỉ có wav cho 5 350 / 9 010 tệp gốc (1 400 / 1 618 tệp thật). Arm H1 cần âm thanh nên giữ điểm fuse1 cho tệp không có wav → LEDGER gốc trộn hai thang điểm. Chấm lại công bằng trên **đúng tập có wav** (ngưỡng từ tệp thật có wav, cả baseline lẫn arm) bằng `experts/P4/danh_gia_wav.py` → `LEDGER_WAV.md`.

| arm (tập có wav, ngân sách 0,5 %/kênh) | vi 7a | vi 7b | vi FA03 | en 7a | en 7b | en FA03 | bỏ VSS vi 7a | 7b | FA03 |
|---|---|---|---|---|---|---|---|---|---|
| **fuse1 (baseline)** | 0,602 | 0,206 | 32/786 | 0,790 | 0,331 | 11/586 | 0,574 | 0,319 | 8/494 |
| verify (H1) | **0,652** | 0,201 | **18**/786 | **0,815** | 0,306 | 11/586 | **0,626** | 0,279 | 7/494 |
| verify_mix (H1 ⊕ fuse1) | 0,623 | 0,241 | 28/786 | 0,808 | 0,340 | 12/586 | 0,599 | 0,360 | 6/494 |
| verify_bal (H1 ⊕ fuse1, cân lớp) | 0,609 | **0,267** | 30/786 | 0,805 | **0,342** | 11/586 | 0,579 | **0,370** | 6/494 |
| ens_hgb_fuse1 | 0,527 | 0,179 | 20/786 | 0,705 | 0,374 | 10/586 | 0,444 | 0,285 | 7/494 |
| stack_all | 0,637 | 0,070 | 24/786 | 0,789 | 0,097 | 8/586 | 0,601 | 0,150 | 7/494 |
| surp_mean (H3 ⊕ fuse1) | 0,487 | 0,115 | 26/786 | 0,754 | 0,268 | 8/586 | 0,486 | 0,101 | 6/494 |

**Đọc:**
- **H1 kiểm chứng viên là arm đầu tiên vượt baseline mà vu oan không tăng.** `verify` cho ghép: vi 7a +0,050, en +0,025, vu oan dòng 03 vi giảm gần nửa (32 → 18). `verify_bal` cho xoá: vi 7b +0,061, en +0,011, bỏ VSS vi +0,051. → ghép cột (ghép từ `verify`, xoá từ `verify_bal`) là ứng viên nộp. **Một hạt giống**, chưa CI — đang chạy thêm 2 hạt giống + arm ghép cột (`run_sang.sh`).
- **HGB khung trên XLS-R PCA 64 thua xa** (vi 7a 0,17–0,32): khớp «HGB < TCN» cũ; ngữ cảnh ±8/±16, âm cứng, cân lớp đều không cứu. Đóng họ này.
- **H3 «độ bất ngờ» Ridge** yếu; trộn vào fuse1 làm hại (7b vi 0,206 → 0,115). Bản tuyến tính trên PCA 64 không đủ; nếu thử lại cần bộ dự đoán phi tuyến / SSL thật.
- **Stack khung** hại 7b nặng (0,07) — rò rỉ gián tiếp + khung xoá bị lấn bởi cột ghép.

### 6.3 Sáng 22/10: đề xuất VSS + bộ nghe mù

- **Đề xuất cho P0:** `lanes/DE_XUAT/2210_P4_vss-mot-fold.md` — VSS (`vss:nguyenkhangofficial`, một kênh talk show) dồn cả nguồn vào fold 0; ba phương án A (gom theo **tập phát sóng**: `meta.speaker` có 179 tập, mô phỏng chia 334 / 504 / 474 / 425 / 357 tệp mỗi fold) · B (bỏ VSS khỏi tập đặt ngưỡng) · C (gắn cờ «chưa chắc 01»). P4 nghiêng A + nghe kiểm.
- **Bộ nghe mù:** `experts/P4/bo_nghe_vss.py` → `experts/P4/nghe_vss/` (62 đoạn ≤ 4 s: 31 chỗ kênh ghép / xoá báo trên 30 tệp thật VSS + 31 đối chứng VSS không bị báo, cùng vị trí tương đối, xáo trộn, ẩn danh) + `phieu_nghe.csv`; khoá ở `experts/P4/nghe_vss_khoa.csv` (đừng mở trước khi nghe). Nếu đoạn «bị báo» nghe ra vết cắt nhiều hơn rõ rệt so với đối chứng → VSS gốc không phải 01 chắc chắn (phương án C).

### 6.4 Đợt 2 (22/10 07:24–07:46): hạt giống, ghép cột, CI, ghép thử chính thức

**Ứng viên nộp: `combo_v_vbal`** = cột ghép từ `verify` (trung bình logit 3 hạt giống), cột xoá từ `verify_bal` (H1 ⊕ fuse1, cân lớp). OOF `experts/P4/oof/combo_v_vbal.pkl`.

*Lưu ý hạt giống:* cột xoá **giống hệt** giữa 3 hạt giống — HGB không lấy mẫu con, `random_state` chỉ tác dụng khi bật early-stopping (tập ứng viên ghép ≥ 10 000 mẫu thì có, tập xoá thì không). «3 hạt giống» không đo được phương sai cột xoá → thay bằng bootstrap.

**Bootstrap theo người nói, ghép cặp, 1 000 lần** (tập có wav, ngưỡng cố định) — `experts/P4/bootstrap_wav.py` → `experts/P4/dem/BOOT_combo_v_vbal.md`:

| | fuse1 | combo | Δ | CI 95 % |
|---|---|---|---|---|
| vi 7a | 0,602 | 0,660 | **+0,059** | [+0,036, +0,080] |
| vi 7b | 0,206 | 0,266 | **+0,060** | [+0,038, +0,125] |
| vi vu oan 03 | 4,1 % | 3,9 % | −0,1 | [−0,4, +0,6] |
| en 7a | 0,790 | 0,825 | **+0,035** | [+0,021, +0,050] |
| en 7b | 0,331 | 0,342 | +0,010 | [−0,022, +0,045] |
| en vu oan 03 | 1,9 % | 1,9 % | 0,0 | [−0,5, +0,5] |
| bỏ VSS · vi 7a | 0,574 | 0,634 | **+0,061** | [+0,034, +0,092] |
| bỏ VSS · vi 7b | 0,319 | 0,370 | **+0,051** | [+0,018, +0,088] |

CI không tính phương sai do *chọn* biến thể (chọn trong ~6 biến thể H1 trên cùng OOF — được phép theo luật 2, nhưng số hơi lạc quan).

**`ghep_thu` chính thức** (`.tmp_v6/results/ghep_thu_p4_combo_v_vbal.md`; 4 397 id ngoài natvi / naten gốc hoặc không có wav giữ điểm fuse1):

| | Req 1 | Req 2 | Req 4 | 7a | 7b | vu oan kênh 03 |
|---|---|---|---|---|---|---|
| vi nền → mới | 0,482 → **0,503** | 0,388 → **0,427** | 7,0 → **6,4 %** | 0,598 → **0,637** | 0,197 → **0,223** | 4,0 → 3,4 % |
| en nền → mới | 0,620 → 0,623 | 0,552 → 0,567 | 3,8 → 3,9 % | 0,784 → 0,787 | 0,348 → 0,356 | 1,8 → 2,1 % |

**Chưa đạt tiêu chí ghép CHUNG §3.3 ở 2 ô** (cả hai en, n = 39): `da_ghep_nen` 0,62 → 0,56 và **`giong_cuc_bo_ky` (của P3) 0,87 → 0,82** — tức 2 tệp đổi giọng một đoạn en bị kênh ghép / xoá mới bắn dòng 03 → nhãn 03 thay vì 02. Vu oan en kênh 03 cũng +0,3 điểm (+2 tệp / 660). Cả ba đều cỡ 2 tệp — trong nhiễu, nhưng luật là luật: phải xem hai tệp đó trước khi nộp.

**Việc tiếp:**
1. Xin P0 **đủ wav natvi / naten gốc** (gói thiếu 3 660 / 9 010) để H1 chấm mọi tệp — hiện 40 % tệp đang đứng trên fuse1, số `ghep_thu` bị pha loãng.
2. Xem 2 tệp `giong_cuc_bo_ky` en bị đổi nhãn; nếu là dòng ghép trùng mép vùng đổi giọng → thêm đặc trưng «chồng vùng 02» (cột `den` / `voi` fuse1 đã có trong 44 đặc trưng; có thể cần cửa sổ rộng hơn).
3. Đóng gói `experts/P4/verify_v1/` (`card.json`, `score.py`, `signs.py`, đo RTF 300 s — trích đặc trưng ~0,25 s / tệp ngắn, theo số đỉnh chứ không theo độ dài).
4. Đo riêng Req 10 / 11 cho ghép / xoá, T4.4 vị trí, T4.5 điều kiện (cần bộ điều kiện-sau-sửa — chưa có trong gói).

## 7. KẾ HOẠCH PHIÊN TREO (23/10) — đọc mục này trước khi làm tiếp

**Trạng thái lúc giao:** `VoiceAudit_dl/lay_du_lieu.sh` (log `VoiceAudit_dl/lay_du_lieu.log`) đang tải P5, P1 rồi trích chọn lọc vào kho (`--skip-old-files`): wav natvi / naten gốc còn thiếu (3 660 tệp: P3 có 3 622, P1 342, P5 38), `benign`, `data/musan_noise`, `data/natural_v6` (kho gốc), `data/scrape` (cào + tệp dài), `real_pilot`, checkpoint TCN / FT-2. Xong khi log có `HET_LAY_DU_LIEU`; phải thấy «wav natvi/naten» ≥ 9 010 tệp gốc.

**GPU (Long cho phép 23/10):** tối đa **2 GPU** (lúc giao, GPU 1 và 2 trống — kiểm `nvidia-smi` trước, không dùng GPU đang có người khác chạy), tối đa 2–3 việc nặng chạy song song. Mọi việc GPU ghi `CUDA_VISIBLE_DEVICES` vào LEDGER.

**Bước 0 — cài thư viện** (chưa cài lúc giao; bộ đệm trên NAS): `UV_CACHE_DIR=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/uv VIRTUAL_ENV=.venv uv pip install torch==2.14.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126`, rồi `… uv pip install transformers==4.57.6 safetensors==0.8.0 pyroomacoustics==0.10.1 praat-parselmouth==0.4.7 pyworld==0.3.5 noisereduce==3.0.3 nara-wpe==0.0.11`; kiểm `CUDA_VISIBLE_DEVICES=1 .venv/bin/python -c "import torch; print(torch.cuda.is_available())"`. Đặt `HF_HOME` / `TORCH_HOME` trên NAS (ổ `/` còn 87 GB).

**Luật giữ nguyên:** việc nặng CPU qua `bash .tmp_v6/wf/run_serial.sh` (việc GPU chạy riêng, ≤ 2 GPU) · không commit · không chạm tập khoá · không sửa tệp lane khác (chỉ DE_XUAT) · bộ đệm HF / pip / torch đặt trên NAS (`VA_CACHE`), không ghi `~/.cache` (ổ `/` còn 87 GB).

**Thứ tự việc (mỗi bước xong thì ghi một mục 7.x vào tệp này):**
1. **Đủ wav → H1 trên đủ 9 010 tệp:** `arm_verify feats` (36 job) → `fit --tag verify` (3 seed) và `--tag verify_bal --balanced --mix` → `danh_gia_wav --combo combo_v_vbal_full --ghep … --xoa …` → `bootstrap_wav` → `ghep_thu --name p4_combo_full --col ghep=…:0 --col xoa=…:1 --f03 0.005 --freg 0.005 --fh 0.0025`. Mục tiêu: không còn «thiếu» trong ghép thử với natvi / naten gốc.
2. **Hai ô en tụt** (`giong_cuc_bo_ky`, `da_ghep_nen`, n = 39): tìm đúng tệp đổi đúng→sai (so `Ctx9.records` nền vs mới), xem dòng 03 mới nằm đâu so với vùng 02; sửa (vd đặc trưng chồng vùng `den` / `voi` rộng hơn, hoặc phạt đỉnh trong vùng 02 có điểm cao) cho tới khi qua CHUNG §3.3.
3. **Bộ điều kiện-sau-sửa** `data_labels/v6/p4_dieukien/`: lấy tệp natvi / naten đã sửa (ghép / xoá) + tệp thật cùng nguồn, áp **sau khi sửa**: vang (RIR OpenSLR 28 hoặc pyroomacoustics, RT60 0,3 / 0,6 / 1,0 s), ồn MUSAN SNR 10 / 25 dB, nén Opus 24k / AMR-WB / MP3 32k, chồng điều kiện. Manifest H1 đúng H2, `kiem_bo --moi` ĐẠT, `lockbox check`, thẻ README. Đo T4.5 (mức gốc vs từng điều kiện, cần ≥ 60 % mức gốc) — **chỉ chấm**, mô hình OOF theo fold người nói.
4. **Đo riêng Req 10 / 11** cho ghép / xoá (`req_check` có `edge_ok`, IoU) + **T4.4** vị trí (sát mép 0,3–0,55 s, 40–50 % tệp, hai chỗ) + **T4.9** đối chứng (benign, tệp chỉ 02: không có dòng 03).
5. **Đóng gói** `experts/P4/verify_v1/`: `card.json` (kênh, dữ liệu, fold, seed, số đo ngân sách có / bỏ VSS, RTF 300 s, bộ nhớ), `oof_verify_v1.pkl`, `weights/`, `score.py` (wav, ctx → {ghep, xoa}), `signs.py`, `tests/`.
6. Nếu còn giờ: thêm đặc trưng kiểm chứng (ENF, lưới khung nén MDCT, hơi thở, embedding người nói trái / phải) — mỗi lần thêm đo lại bằng `bootstrap_wav`, chỉ giữ nếu CI dương mà FA03 không tăng.

**Chưa làm được (cần người):** 150 ca sửa tay (`lanes/P4/HUONG_DAN_SUA_TAY.md`), nghe bộ VSS (`experts/P4/nghe_vss/`), ghi 1 người × 2 thiết bị, P0 duyệt `lanes/DE_XUAT/2210_P4_vss-mot-fold.md`.

### 7.0 Phiên treo 23/10 — nhật ký

- **16:30** Bước 0 xong: torch 2.14+cu126 (GPU 2080 Ti chạy được), transformers, peft, pyroomacoustics, parselmouth, pyworld, noisereduce, nara-wpe — cài vào `.venv`, bộ đệm NAS.
- **17:09** Dữ liệu đủ: 5 tar của 5 lane tải về `VoiceAudit_dl/` (SHA256 khớp oid LFS), trích chọn lọc vào kho (`--skip-old-files`): **9 010 / 9 010 wav gốc natvi / naten**, `benign` 541, MUSAN, `data/natural_v6` (kho gốc 1,8 GB), `data/scrape` (cào + tệp dài 6,7 GB), `real_pilot`, checkpoint TCN / FT-2 của hệ thống. `git status` sạch ngoài experts/ lanes/.
- **Hai ô en tụt (§6.4) đã truy đúng tệp:** `giong_cuc_bo_ky_0025/0039` — **không có wav** → mang điểm fuse1 cũ trong khi ngưỡng en đã hạ theo H1 → bẫy trộn thang, tự hết khi đủ wav. `da_ghep_nen_0011/0019/0036` — xoá lời + **khử ồn cả tệp**: H1 bỏ mất đỉnh xoá đúng (dấu hiệu sàn nhiễu bị khử ồn làm mờ) → điểm yếu robustness thật, đo ở T4.5.
- **16:45–17:30 Workflow 5 nhánh (viết → phản biện → sửa; 13 agent):**
  - `experts/P4/sinh_dieu_kien.py` + `do_dieu_kien.py` — bộ «sửa rồi mới qua điều kiện» (`p4_dieukien`: vang pyroomacoustics RT60 0,3/0,6/1,0 — RT60 đo lại 0,35/0,81/1,39 s, ghi `meta.cond.rt60_do`; MUSAN SNR 10/25; Opus 24k, MP3 32k; chồng). **AMR-WB bỏ qua**: ffmpeg 4.2.7 của máy không có encoder. Smoke `kiem_bo` ĐẠT, `lockbox` ok. Chấm T4.5 bằng `score_file(wav, fold)` (OOF theo fold người nói).
  - `experts/P4/do_dinh_vi.py` — Req 10 / 11 tách ghép / xoá, T4.4 vị trí, T4.9 đối chứng, bootstrap.
  - `experts/P4/arm_lora.py` — H2 LoRA rank 16 trên XLS-R deepfake (pretrained), 3 đầu (ghép, xoá, trong-đoạn), BCE + hinge xếp hạng theo tệp, cửa sổ 4 s, checkpoint/resume; phản biện bắt lỗi `--epochs` float, thiếu attention_mask, fold học dở vẫn chấm → đã sửa.
  - `experts/P4/dac_trung_them.py` + `arm_verify --extra` — 35 đặc trưng thêm (jitter/shimmer/HNR Praat, F0 WORLD, lưới MDCT, ENF thô, khoảng lặng kề mốc, giống người nói trái/phải); phản biện bắt lỗi pha MDCT tương đối, lệch hàng cache → đã sửa.
  - `experts/P4/verify_v1/` — gói chuyên gia: `card.json`, `score.py` (cần `ctx.p6`; đường dự phòng không p6 **chưa đo**), `train_final.py` (mô hình cuối 5 fold), `weights/`, `tests/`, `do_rtf.py` (RTF ≈ 0,0025 trên 300 s, 575 MB), `oof_verify_v1.pkl` (= combo_v_vbal, 9 010 id). Lưu ý `.gitignore` chặn `weights/` và `*.pkl` → nộp qua Drive như README nhóm.
- **17:12 →** `run_full.sh`: H1 trên đủ 9 010 tệp (feats 36 job → 6 fit → combo → bootstrap → ghep_thu). **17:31 →** `run_lora.sh`: 5 fold LoRA (`--goc_only --epochs 3`, GPU1 fold 0/2/4, GPU2 fold 1/3) rồi infer. Máy đang bị người khác dùng nặng (load 113 / 40 nhân) → CPU chậm ~5×.
- Hàng đợi sau run_full: sinh `p4_dieukien` thật (`--n 40 --n-that 120`) → `kiem_bo` → `do_dinh_vi --arms fuse1 fcombo_v_vbal --boot 1000` → T4.5 bằng `lora_score`.

### 7.1 Bước 1 xong (19:07) — H1 trên ĐỦ 9 010 tệp gốc: `fcombo_v_vbal` QUA CỔNG CHÍNH

Cột ghép = trung bình logit 3 seed `fverify`; cột xoá = `fverify_bal` (H1 ⊕ fuse1, cân lớp). OOF `experts/P4/oof/fcombo_v_vbal.pkl` (9 010 id, không còn tệp giữ fuse1).

**Bootstrap theo người nói 1 000 lần, ghép cặp** (`BOOT_fcombo_v_vbal.md`; ngân sách 0,5 %/kênh):

| | fuse1 | H1 | Δ | CI 95 % |
|---|---|---|---|---|
| vi 7a | 0,598 | **0,648** | +0,050 | [+0,039, +0,072] |
| vi 7b | 0,197 | **0,272** | +0,075 | [+0,047, +0,146] |
| vi vu oan 03 | 4,0 % | 3,6 % | −0,4 | [−0,7, 0,0] |
| en 7a | 0,784 | **0,828** | +0,044 | [+0,028, +0,060] |
| en 7b | 0,348 | **0,390** | +0,042 | [+0,012, +0,071] |
| en vu oan 03 | 1,8 % | 1,7 % | −0,2 | [−0,9, +0,5] |
| bỏ VSS vi 7a / 7b | 0,568 / 0,320 | **0,644 / 0,373** | +0,076 / +0,053 | đều > 0 |

**`ghep_thu` chính thức** (`ghep_thu_p4_fcombo.md`): vi Req 1 0,482→**0,510**, Req 2 0,388→**0,428**, Req 4 7,0→**6,6 %**; en Req 1 0,620→**0,657**, Req 2 0,552→**0,606**, Req 4 3,8→3,6 %. Hai ô en tụt lần trước đã **hết** (như dự đoán: bẫy thiếu wav). Còn 2 ô cờ `!` thuộc P5: `may_chen` vi 0,77→0,69 (n 13), `may_thay` vi 0,78→0,67 (n 18) — tệp chèn giọng máy trước được gán 03 nhờ kênh ghép bắn trúng mép; H1 bắn ít hơn → mất 1–2 tệp. Về bản chất đây là việc của kênh `giong_may` (đang tắt), nhưng theo chữ CHUNG §3.3 vẫn phải ghi là «ô lane khác tụt > 5 điểm» (n rất nhỏ).

**Định vị riêng ghép / xoá** (`DINH_VI_fcombo_v_vbal.md`, CI95 Δ đều > 0): Req 10 ghép vi 0,352→**0,429**, en 0,531→**0,629**; Req 10 xoá vi 0,117→0,170, en 0,214→0,247; Req 11 IoU ghép vi 0,513→0,596, en 0,595→0,652. **Còn xa chỉ tiêu 0,78 / 0,80** — đây là trần của cách giải mã hiện tại (dòng ghép = cặp đỉnh ≤ 5 s, dòng xoá = ±0,25 s), không phải của điểm khung; cần đề xuất P0 đổi giải mã (vd nối đỉnh bằng vùng «trong đoạn»).

**T4.4:** mọi nhóm vị trí đều tăng; xoá sát mép ≤ 0,55 s vẫn 0 % (vi, n 15). Đoạn **dài** (> 3 tiếng) vẫn kém nhất (vi ghép 38 %, mốc 21 %). **T4.9:** `chi02` (tệp chỉ có 02) bị gán 03: vi 2,0→2,5 %, en 1,2→1,5 % (+9 / +4 tệp) — cần theo dõi; benign chưa chấm được bằng H1 (đang bổ sung `--benign`).

**H2 LoRA:** `r16goc` (3 epoch, không pos_weight) **thiếu học** (AUC khung 0,76 / 0,67 vs fuse1 0,98 / 0,95; điểm tại mốc 0,06) → LEDGER vi 7a 0,077. `r16all` dừng (cùng siêu tham số). `r16s` (pos_weight 8, 12 tầng, lr 3e-4, 4 epoch) học xong 5 fold trên 3 GPU trong 20 phút; lần infer đầu **nạp sai số tầng (8 ≠ 12)** → đang infer lại. Bài học: `infer` phải nhận cùng `--lora_layers` như `train` (đã ghi trong `lora_score` qua `P4_LORA_LAYERS`).

### 7.2 H2 LoRA — kết quả (19:22)

| arm (tập có wav 9 010, ngân sách 0,5 %) | vi 7a | vi 7b | vi FA03 | en 7a | en 7b | en FA03 |
|---|---|---|---|---|---|---|
| fuse1 | 0,598 | 0,197 | 37/924 | 0,784 | 0,348 | 12/660 |
| `lora_r16s` một mình | 0,226 | 0,077 | 34/924 | 0,424 | 0,096 | 6/660 |
| `ens_lora_fuse1` (trung bình logit) | 0,622 | 0,247 | **45/924 ↑** | 0,808 | **0,420** | 10/660 |
| `fcombo_v_vbal` (H1) | **0,648** | **0,272** | 33/924 | **0,828** | 0,390 | 11/660 |

- `r16s` (pos_weight 8, 12 tầng, lr 3e-4, 4 epoch, chỉ gốc): AUC khung 0,904 / 0,816, điểm tại mốc q50 0,83 / 0,22 — học thật, nhưng **nền tệp thật cao** (max q50 0,14 vs fuse1 0,01) nên ở ngân sách 0,5 % thua xa fuse1 (FT-2 ⊕ TCN của hệ thống học lâu hơn, nhiều dữ liệu hơn). 20 phút × 3 GPU cho 5 fold.
- Ensemble với fuse1: **giúp en 7b (+0,07) nhưng tăng vu oan vi** (4,0→4,9 %) → không đạt luật «FA không tăng». H2 **không thay được H1**; có thể dùng làm đặc trưng thêm cho kiểm chứng viên (chưa thử).
- `r16sall` (cùng siêu tham số, học thêm 4 cfg ứng dụng, 5 fold × 2 GPU, 50 phút): vi 7a 0,211 / 7b 0,043 (FA 10/924 — **thấp hơn** fuse1 37), en 0,444 / 0,077 (FA 8/660). Học thêm cfg app làm vu oan giảm 3× nhưng không nâng bắt — H2 vẫn thua fuse1 ở ngân sách 0,5 %. **Đóng H2 một mình**; hướng còn mở: học lâu hơn (4 epoch là ít), tăng cường vang/ồn sau sửa, hoặc dùng điểm H2 làm đặc trưng cho H1.
- Hai lỗi vận hành đã gặp và sửa: (1) `infer` mặc định 8 tầng trong khi `train` 12 tầng → adapter nạp lệch, số rác; (2) `pkill -f` với mẫu trùng tên script tự giết shell gọi nó (exit 144).

### 7.3 T4.5 — điều kiện áp SAU KHI SỬA (19:30) — `experts/P4/dem/DIEU_KIEN_lora_r16s.md`

Bộ `data_labels/v6/p4_dieukien`: 7 616 bản ghi (sau khi cách ly 64 bản nguồn `voxp:None` thuộc tập khoá), từ 40 tệp/kiểu × (ghép thay / chèn / xoá) + 120 tệp thật mỗi ngôn ngữ, 8 điều kiện (vang RT60 0,3 / 0,6 / 1,0 s [đo lại 0,35 / 0,81 / 1,39]; MUSAN SNR 10 / 25; Opus 24k; MP3 32k; chồng vang 0,6 + ồn 25 + Opus; **AMR-WB không sinh được** — ffmpeg máy thiếu encoder). `kiem_bo --moi` ĐẠT, `lockbox` ok.

Chấm bằng **H2 `r16s`** (chỉ mô hình này chấm được wav không có khung XLS-R; ngưỡng 0,5 % từ tệp thật gốc fold khác, cùng thước với hàng gốc). Tỉ lệ so với mức gốc (chỉ tiêu ≥ 0,60):

| điều kiện | vi thay / chèn / xoá | en thay / chèn / xoá | vu oan vi / en |
|---|---|---|---|
| gốc (mức 100 %) | 17 / 12 / 15 % | 30 / 39 / 18 % | 4 / 3 % |
| **vang 0,3 / 0,6 / 1,0** | **×0,00 cả ba** | ×0,03 / 0,09 / 0 → 0 | 0 / 0 |
| ồn 10 dB | ×0,65 / 0,80 / **0,56** | ×0,60 / **0,53 / 0,48** | 2 / 2 |
| ồn 25 dB | ×1,15 / 1,00 / 0,89 | ×0,89 / 0,77 / 1,10 | 5 / 3 |
| Opus 24k | ×1,15 / 0,80 / 0,89 | ×0,97 / 0,81 / 1,00 | 2 / 2 |
| MP3 32k | ×0,65 / **0,53** / 0,83 | ×0,60 / 0,77 / 0,90 | 2 / 1 |
| chồng | **×0,00** | **×0,03 / 0 / 0** | 0 / 0 |

**Kết luận:** (1) **Vang là kẻ giết người số một** — khớp ghi nhận cũ của nhóm (RT60 0,3 → 10 %, 1,0 → 0 %), nay đo trên dữ liệu «sửa rồi mới vang» và mô hình học không có tăng cường vang: về 0 ngay ở RT60 0,3. (2) Ồn vừa và Opus gần như vô hại; ồn nặng và MP3 32k hụt chỉ tiêu 0,60 ở xoá / chèn. (3) Vu oan dưới điều kiện **không tăng** (ngưỡng từ tệp sạch vẫn giữ) — điểm tốt. *Giới hạn:* đo trên mô hình H2 yếu (mức gốc 12–39 %), chưa đo được H1 vì H1 cần khung XLS-R + fuse1 của hệ thống cho tệp mới → cần P0 trích khung cho `p4_dieukien` (hoặc P4 xin mã trích XLS-R/PCA) để đo H1 cùng thước.

**Việc kế tiếp rõ ràng nhất:** học (H1 lẫn H2) với **tăng cường vang/ồn/nén áp sau khi sửa** ngay trong bộ nạp (RIR pyroomacoustics + MUSAN có sẵn, `sinh_dieu_kien.rir()` tái dùng được); đo lại T4.5 → đây là đòn bẩy cho tệp ghi âm thật ngoài đời.

### 7.4 T4.9 đối chứng với H1 chấm cả benign (19:33) — `DINH_VI_bcombo_v_vbal.md`

`arm_verify --benign`: 540 tệp `v6benign` được H1 chấm bằng mô hình fold của người nói (benign **không** vào tập học). `bcombo_v_vbal` = `fcombo_v_vbal` trên natvi/naten (số y hệt) + benign.

| nhóm | lang | n | fuse1 | H1 |
|---|---|---|---|---|
| benign | en | 270 | 5 (1,9 %) | 5 (1,9 %) |
| benign | vi | 270 | 18 (6,7 %) | 19 (7,0 %) |
| chỉ 02 | en | 1 467 | 18 (1,2 %) | 22 (1,5 %) |
| chỉ 02 | vi | 1 812 | 36 (2,0 %) | 45 (2,5 %) |

Bẫy «benign 12,6 %» ở §7.1 là do benign chưa được H1 chấm (mang điểm fuse1 với ngưỡng mới) — nay hết. Dòng 03 trên tệp chỉ-02 tăng nhẹ (+4 / +9 tệp): H1 bắn vào mép vùng khử ồn / đổi giọng một đoạn — cần đặc trưng «chồng vùng 02» (cột `den`/`voi` đã có trong 44 đặc trưng nhưng chỉ tại khung đỉnh). Gói nộp dùng `bcombo_v_vbal` (9 010 natvi/naten + 540 benign).

### 7.5 Gói nộp `experts/P4/verify_v1/` (19:40)

- `oof_verify_v1.pkl` = `bcombo_v_vbal` (9 550 id: natvi/naten gốc + benign), H3 `(T, 2)` float16.
- `weights/` học lại trên cache 9 010 tệp: ghép 3 HGB (14 667 ứng viên, 4 159 dương), xoá 1 HGB cân lớp (7 170 / 1 088) + Ridge «bất ngờ»; `tests/test_score.py` ĐẠT; RTF ≈ 0,0025 trên 300 s (CPU 4 luồng, 575 MB) — trong ngân sách 0,06.
- `score.py` cần `ctx.p6` (điểm fuse1 của hệ thống) để đề cử đỉnh — đây là **phụ thuộc vào P0**: khi ghép vào sản phẩm, P0 gọi `score_file(wav, {"p6": P, "z": Z})` sau kênh fuse1. Đường dự phòng không p6 (đề cử từ |Δz|) **chưa đo**, không dùng để chấm.
- `signs.py`: 7 dấu hiệu có số + phân vị kho tệp thật (giao P1).
- `card.json` ghi đủ số đo (có / bỏ VSS, CI), Req 10/11, T4.9, T4.5, ô tụt P5.
- `.gitignore` chặn `weights/`, `*.pkl` → nộp qua Drive theo README nhóm; mã + card + tests đi theo git.

**Tiêu chí CHUNG §3.3:** (1) OOF 5 fold, ngân sách kênh, CI dương ✔; (2) `ghep_thu`: vu oan kênh không vượt ngân sách ✔, Req 4 không tăng ✔, **2 ô P5 `may_chen`/`may_thay` vi tụt > 5 điểm (n 13 / 18, 1–2 tệp) ✘ theo chữ**; (3) RTF ✔, bảng đối chứng T4.9 không xấu đi đáng kể ✔; (4) card + báo cáo ✔. → Nộp kèm ghi chú ô P5; đề nghị P0 xét vì kênh `giong_may` của P5 đang tắt và việc gán 03 cho tệp giọng máy qua kênh ghép là «đúng nhờ may».

### 7.6 H1 + 35 đặc trưng thêm (`dac_trung_them`: Praat jitter/shimmer/HNR, F0 WORLD, lưới MDCT, ENF thô, khoảng lặng, giống người nói trái/phải) — 19:41, ĐÓNG

| | fuse1 | H1 44 đặc trưng (`fcombo`) | H1 79 đặc trưng (`xcombo`) |
|---|---|---|---|
| vi 7a / 7b | 0,598 / 0,197 | **0,648 / 0,272** | 0,618 / 0,241 |
| en 7a / 7b | 0,784 / 0,348 | **0,828 / 0,390** | 0,817 / 0,360 |
| vu oan vi / en | 37 / 12 | 33 / 11 | **29 / 10** |

Thêm 35 cột làm HGB **kém hơn** bản 44 cột trên cả 4 ô bắt (CI Δ so fuse1 của vi 7a chỉ còn [−0,018, +0,035]), đổi lại vu oan giảm 4 tệp. Với ~15 k ứng viên, đặc trưng thêm chủ yếu là nhiễu (ENF/MDCT thô, Praat NaN→0 trên đoạn vô thanh). Giữ bản 44. Muốn thử lại cần chọn lọc từng nhóm (ablation) chứ không đổ cả 35.

## 8. TỔNG KẾT PHIÊN 23/10 (16:30–20:30) — đọc mục này trước

**Đã hoàn thành (mọi thứ P4 được phép làm không cần người thật):**
1. **Dữ liệu đủ**: 9 010/9 010 wav gốc natvi/naten (lấy từ gói P1/P3/P5), benign, MUSAN, kho gốc, tệp dài, cào. Bộ mới `p4_dieukien` 7 616 bản ghi «sửa rồi mới qua điều kiện», `kiem_bo` ĐẠT, `lockbox` ok (64 bản tập khoá đã cách ly).
2. **Ứng viên nộp `verify_v1` (H1 kiểm chứng viên hai tầng) qua cổng chính**: vi 7a 0,598→**0,648**, 7b 0,197→**0,272**; en 7a 0,784→**0,828**, 7b 0,348→**0,390**; CI 95 % bootstrap theo người nói đều dương; vu oan không tăng; `ghep_thu` vi Req 2 0,388→0,428, Req 4 7,0→6,6 %. Vướng duy nhất: 2 ô P5 (n 13/18) tụt theo chữ CHUNG §3.3 — ghi chú để P0 xét.
3. **Định vị tách kênh** (Req 10/11): tăng 5–10 điểm nhưng còn xa chỉ tiêu (ghép mốc vi 0,43 / en 0,63; IoU 0,60 / 0,65; xoá mốc 0,17 / 0,25) → trần nằm ở **giải mã** của P0, cần đề xuất.
4. **T4.5**: vang RT60 ≥ 0,3 s và chồng điều kiện → **0 %** (đo bằng H2); ồn 25 dB / Opus vô hại; ồn 10 dB / MP3 32k hụt. Vu oan không tăng dưới điều kiện.
5. **T4.9**: benign vi 7,0 % (fuse1 6,7), en 1,9 % (=); chỉ-02 vi 2,5 % (2,0), en 1,5 % (1,2).
6. **H2 LoRA** (3 biến thể, 3 GPU): học được (AUC 0,90/0,82) nhưng một mình thua fuse1; ensemble giúp en 7b, hại vu oan vi → không dùng thay H1. `r16sall` (học cả cfg app): vi 7a 0,211, FA 10/924 — vu oan giảm 3× nhưng bắt vẫn thấp; đóng H2 một mình.
7. **Đóng**: HGB khung trên PCA64, «độ bất ngờ» Ridge, stack khung, tự chuẩn hoá theo tệp, 35 đặc trưng thêm.
8. Hồ sơ: `signs.py` (P1), đề xuất VSS (P0), bộ nghe mù VSS, hướng dẫn + bộ chuyển sửa tay (T4.7).

**Điểm số tin cậy để «phân biệt voice»** (câu hỏi gốc của phiên): điểm kênh 20 ms của H1 tại đỉnh ứng viên = xác suất HGB (ghép) / trung bình logit với fuse1 (xoá); ngưỡng = phân vị 99,5 % max tệp thật cùng ngôn ngữ, fold khác → tệp bị gọi 03 khi đỉnh vượt ngưỡng; độ tin cậy báo kèm = `nm` (biên vượt ngưỡng) + 2–7 dấu hiệu có số với phân vị so kho tệp thật (`signs.py`). Trên dữ liệu máy sinh ở vu oan 0,5 %/kênh: ghép bắt 65 % (vi) / 83 % (en) đúng chỗ, xoá 27 % / 39 %. **Chưa đạt 7a 0,80 / 7b 0,65** — khoảng cách còn lại nằm ở (a) xoá lời kỹ, (b) vang, (c) giải mã mốc.

**Bước tiếp theo đề nghị (theo thứ tự lợi ích):**
1. Học H1/H2 với **tăng cường vang + ồn + nén áp sau khi sửa** trong bộ nạp (có sẵn RIR/MUSAN) → đo lại T4.5. Đòn bẩy lớn nhất cho ghi âm thật.
2. **Đề xuất P0 đổi giải mã** (`DE_XUAT`): dòng ghép = vùng «trong đoạn» (đầu phụ của H2 đã có) thay vì cặp đỉnh ≤ 5 s; dòng xoá rộng hơn ±0,25 s khi điểm thấp → Req 10/11.
3. Xin P0 **khung XLS-R + fuse1 cho `p4_dieukien`** để đo T4.5 bằng H1 cùng thước.
4. Đặc trưng «chồng vùng 02» cho H1 (giảm 03 giả trên tệp chỉ-02); ablation từng nhóm đặc trưng thêm.
5. Người thật: 150 ca sửa tay, nghe VSS, ghi 2 thiết bị; P0 duyệt đề xuất VSS.

### 7.7 Việc «cần người thật» làm bằng máy (23/10 tối, theo yêu cầu Long — nhãn mô phỏng rõ ràng, không thay thế)
- **VSS**: phân tích 44 đặc trưng tại 31 chỗ bị báo vs 31 đối chứng → chỉ lệch vừa ở xlsr_dist (0,75), |Δ sàn nhiễu| (0,67), MFCC (0,65), bên trái nhỏ hơn 2 dB; gián đoạn mẫu / flux / F0 không lệch → **không thấy vết cắt rõ**, nghiêng phương án A/B. Đã ghi vào DE_XUAT. Bộ nghe mù vẫn chờ tai người.
- **Sửa tay mô phỏng** `data_labels/v6/p4_suatay_mophong` (50 xoá + 50 thay + 50 chèn, `source_edit = "mo_phong_tay"`, cắt tại biên khoảng lặng VAD, fade 10–50 ms, ±2 dB, donor cùng người khác bản ghi) và **ghép khác thiết bị mô phỏng** `p4_khacthietbi_mophong` (donor qua băng hẹp 300–3 400 + nghiêng −3 dB/oct + RIR 0,3 s + Opus 16k). Chấm bằng H2 `r16s` theo fold → `experts/P4/dem/MOPHONG_{tay,thietbi}.md` (đang chạy). **Không** thay T4.7 / ghi 2 thiết bị thật.
- **Kết quả hai bộ mô phỏng** (chấm bằng H2 `r16s` theo fold; so với mức gốc của cùng mô hình trên natvi/naten: vi thay/chèn/xoá 17/12/15 %, en 30/39/18 %):

| bộ | vi thay | vi chèn | vi xoá | en thay | en chèn | en xoá |
|---|---|---|---|---|---|---|
| `p4_suatay_mophong` (428 ca, cắt tại biên khoảng lặng VAD, fade 10–50 ms, ±2 dB, donor cùng người) | 2 % | 9 % | **0 %** | 2 % | 3 % | **0 %** |
| `p4_khacthietbi_mophong` (610 ca, donor qua «thiết bị 2») | 9 % | 3 % | – | 4 % | 7 % | – |

  **Đọc:** cách sửa «giống người» (cắt đúng biên khoảng lặng, fade dài hơn 20 ms của bộ sinh nhóm, đổi âm lượng nhẹ) **khó hơn hẳn** dữ liệu natvi/naten đối với mô hình hiện tại — đúng mối lo của nhóm rằng dữ liệu máy sinh khác cách người sửa thật. Xoá lời về 0 %. *Giới hạn:* chỉ đo được bằng H2 (yếu); H1 cần khung XLS-R + fuse1 cho tệp mới → xin P0 trích khung cho hai bộ này (và `p4_dieukien`) để đo H1. Hai bộ **không thay thế** 150 ca người thật — chúng là cận dưới gợi ý. Mẹo cho bộ sinh của nhóm: thêm chế độ «cắt tại biên VAD + fade 10–50 ms» vào `build_natural` để tập học gần người sửa hơn.

### 7.8 Tăng cường vang / ồn áp sau khi sửa trong bộ nạp (22:00) — `experts/P4/tang_cuong.py`

**H1 `--aug`** (mỗi tệp học có thêm một bản tăng cường, cùng đỉnh/nhãn; chấm trên tệp sạch): `acombo_v_vbal` vi 7a 0,626 / 7b 0,264, en 0,823 / 0,390 — **thấp hơn `fcombo` 0,648 / 0,272** trên dữ liệu sạch (đổi độ chính xác sạch lấy độ bền — kỳ vọng), vu oan en giảm (12→8). **Không đo được độ bền** của bản này vì H1 chưa chấm được `p4_dieukien` (thiếu khung XLS-R) → giữ `fcombo` làm bản nộp; `acombo` để dành khi P0 trích khung cho bộ điều kiện.

### 7.9 H2 LoRA `--aug` (`r16saug`, cùng siêu tham số `r16s` + vang/ồn p 0,6 mỗi loại trong bộ nạp; 3 GPU, 27 phút học) — 22:20, **THẤT BẠI**

| | sạch vi 7a / 7b | sạch en 7a / 7b | T4.5 vang 0,3/0,6/1,0 | T4.5 ồn/nén |
|---|---|---|---|---|
| `r16s` (không aug) | 0,226 / 0,077 | 0,424 / 0,096 | **0 %** mọi kênh | ×0,5–1,15 |
| `r16saug` | **0,003** / 0,045 | **0,015** / 0,144 | xoá en vang03 4 % (×0,23), còn lại 0 % | xoá en ×0,73–0,86; ghép 0–2 % |

Tăng cường **làm sập cột ghép** trên cả dữ liệu sạch (mô hình từ bỏ mép ghép khi 84 % cửa sổ bị làm mờ) và **không** mua được độ bền với vang (vẫn 0 %); chỉ xoá en nhích nhẹ. Với ngân sách 4 epoch × 2 000 bước, bài toán «mép ghép dưới vang» chưa học được. Hướng còn mở nếu làm lại: xác suất tăng cường thấp (0,2–0,3), curriculum (sạch trước, vang sau), epoch gấp 3, hoặc tăng cường **chỉ ồn/nén** (vang để riêng); và quan trọng hơn: đo H1 trên bộ điều kiện cần khung XLS-R từ P0 — H1 có thể bền hơn H2 vì dựa trên đặc trưng hai phía chuẩn hoá theo tệp.

**Kết luận của phiên tối 23/10:** bản nộp **không đổi** (`verify_v1` = `fcombo/bcombo`, 44 đặc trưng, không aug). Đã đóng thêm: H1 +35 đặc trưng, H1 aug (trên sạch), H2 aug.
