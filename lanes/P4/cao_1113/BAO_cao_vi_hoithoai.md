# Báo cáo agent `cao_vi_hoithoai` — hội thoại tiếng Việt 2–4 người (B7 vi), 13/11/2026

Thẻ bộ: `data_labels/v6/p4_cao_vi_hoithoai/README.md`. Thẻ nguồn: `data/scrape/cao_vi_hoithoai/README.md`. Mã: `experts/P4/cao_1113/cao_vi_hoithoai/`.

> **Số cuối cùng ở mục «Đợt 2» (cuối tệp).** Mục đợt 1 / 1b giữ lại để lưu vết; tên tệp trong danh sách nghe đợt 1 đã bị thay khi sinh lại.

## Đợt 1 (CC BY + DataHive) — XONG, đã kiểm

### 1. Nguồn

| person | kênh | video / cuộc gọi | khúc dùng | phút host | giấy phép |
|---|---|---|---|---|---|
| `datahive:vi_000003` | DataHive | vi_000003 | 3 | 6,9 | CC BY 4.0 |
| `datahive:vi_000007` | DataHive | vi_000007 | 3 | 7,0 | CC BY 4.0 |
| `datahive:vi_000008` | DataHive | vi_000008 | 2 | 2,9 | CC BY 4.0 |
| `yt:UC-tMxHfMnmQJWOLZ1aIzs-A` | Túy Ngảo Vlogs | 1pszeo9LJqk | 1 | 6,0 | CC BY (YouTube) |
| `yt:UC0CQuOwcWEiI6tmSM-dJeTw` | Lộc Mai An | 1P3WZ5rXzVE | 1 | 1,0 | CC BY |
| `yt:UC1SZ1iUPRYHD_nqJZZ-59Yg` | FORMAT | zlIdGTlBhQk | 1 | 1,0 | CC BY |
| `yt:UCA0l_lkCIguu53KObSt_fow` | VTRIP | BcFXaeS82vs | 1 | 1,0 | CC BY |
| `yt:UCb4HVZnSy-WJDLImYYZeGkA` | GLINK APPS TV | IKMi79aVWik | 1 | 1,0 | CC BY |
| `yt:UCg9_jTOWvxQMZlyCCE8dRIg` | Vũ Trọng Long | l1sM-i-54Fg | 2 | 3,0 | CC BY |
| `yt:UCh5v0BW6mspwpuhhRxoe96Q` | Tâm Sự Tây Nguyên | 1z4Ef4hYjSc, jmzITY0ZHqw | 3 | 5,9 | CC BY |
| `yt:UCpF8-H7vfNa1O-2PwGDLHzA` | Nguyen Piter | 3B4Rky_DaHo | 3 | 6,9 | CC BY |
| `yt:UCqofn-2Zrz8ST-IDJNXktNw` | MEEY LAND - MEEY TÙNG GIANG | C0oVx3hDog8 | 2 | 2,9 | CC BY |

(Thêm 2 kênh có host nhưng không sinh được chỗ sửa: Út family, TOP TV.) Link, ngày cào từng khúc: `hosts.jsonl`.

### 2. Lọc và loại (số thật)
- Tìm CC: 38 từ khoá → 5 310 video; 42 thuộc kênh phụ lục A, 1 232 thuộc kênh tập khoá (crc32), 3 254 dài ≥ 4 phút.
- Metadata từng video: mới lấy **349 / 3 254** (xếp ưu tiên tiêu đề giống hội thoại; tạm dừng để không chạy 2 tiến trình nặng cùng lúc). Cả 349 đều `license = CC BY`.
- Duyệt kênh (`meta/duyet_kenh.tsv`): 81 kênh → 21 `nhan`, 33 `thu`, 27 `loai` (tôn giáo, đọc truyện, đài / truyền thông lớn, đăng lại nội dung người khác, game, nhạc, trẻ vị thành niên, dạy học). 1 video loại tay (đăng lại toạ đàm của đài). `chon.py`: 68 video / 47 kênh; 100 video loại (`meta/loai_video.tsv`).
- Tải: 67 / 68 (1 lỗi HTTP 403), 30,6 h audio (≤ 40 phút đầu mỗi video).
- Bộ lọc C1–C8 hệ thống: **24 / 67 qua**. Loại: quá nhiều vết cắt (> 4 / h) 35, nhạc 4, không còn đoạn giữ 4, ít lời 3, mức 1, băng thông < 4 kHz 1, cắt đỉnh 1. DataHive: 4 / 8 qua (4 bị bước nền > 4 / h).
- Tập khoá: DataHive `vi_000002`, `vi_000006` (crc32 % 5 = 0) bỏ.
- Khúc hội thoại (`loai.tsv`): 26 khúc / 15 bản ghi / 14 người; loại khúc vì một người nói (đa số), nói chồng > 10 %, ít đổi lượt.

### 3. Hiệu chỉnh tách người (DataHive, lượt thật từ stereo)
- Ngưỡng gom cụm: 0,70 → từ đúng người 0,897 (giữ); 0,80 → 0,672; 0,90 / 1,00 → 0,622.
- Nói chồng: ước lượng lệch tuyệt đối tb 0,030, thường thấp hơn thật; tương quan 0,67 (n = 8). Vì vậy ngưỡng «≤ 10 %» trên YouTube là ước lượng, có thể thực tế cao hơn vài điểm phần trăm.
- ECAPA cosine (gọi điện, lượt 1–6 s): ngưỡng 0,40 giữ 94 % cặp khác người, chặn 43,5 % cặp cùng người.
- VRAM đỉnh đo được: 1 440 MiB alloc / 1 500 MiB reserved (job gpu02); khai báo `# GPU: 2500`, trần cứng 2 000 MiB. Job gpu01 đầu tiên (batch 32 / 32) đã chiếm 8,7 GB — đã sửa (batch 8, trần `set_per_process_memory_fraction`, `empty_cache`, ghi đỉnh VRAM).

### 4. Đếm theo ô (đợt 1)

| ô | tệp | người | ĐẠT |
|---|---|---|---|
| ghép lời người khác vào lượt nói | 23 | 12 | ĐẠT |
| xoá trọn một lượt nói ngắn | 8 | 5 | **chưa** |
| có nói chồng, 0 < tỉ lệ ≤ 10 % (tệp sửa) | 31 | 12 | ĐẠT |
| tệp thật (vu oan) | 23 | 12 | ĐẠT |

Nói chồng tệp thật: trung vị 0,063, p90 0,092, max 0,098. Tệp 56–240 s, chưa có tệp ≥ 5 phút.

### 5. Kiểm máy
- `python -m v6.data.kiem_bo data_labels/v6/p4_cao_vi_hoithoai/manifest.json --moi` → **ĐẠT** (54 bản ghi).
- `python -m v6.data.lockbox check …` → `{"ok": true}`.
- `kiem_sua.py`: 31 / 31 tệp sửa trùng từng mẫu ngoài vùng sửa, 0 mối cắt rơi vào trong từ.

### 6. Danh sách nghe cho Long (24 tệp, rải đều ô; seed 0)

| # | id | ô | wav | chỗ sửa (s) |
|---|---|---|---|---|
| 1 | p4cvh_ghep_cuoi_yt_jmzITY0ZHqw_c00 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_thay/p4cvh_ghep_cuoi_yt_jmzITY0ZHqw_c00.wav` | 48,35–49,98 |
| 2 | p4cvh_that_datahive_vi_000007_c00 | thật | `data/scrape/cao_vi_hoithoai/datahive/datahive_vi_000007_c00.wav` | – |
| 3 | p4cvh_xoa_giua_datahive_vi_000003_c02 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_giua_datahive_vi_000003_c02.wav` | joint 155,44 |
| 4 | p4cvh_ghep_dau_yt_3B4Rky_DaHo_c01 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_chen/p4cvh_ghep_dau_yt_3B4Rky_DaHo_c01.wav` | 34,77–35,12 |
| 5 | p4cvh_that_yt_3B4Rky_DaHo_c02 | thật | `data/scrape/cao_vi_hoithoai/yt/yt_3B4Rky_DaHo_c02.wav` | – |
| 6 | p4cvh_xoa_dau_yt_BcFXaeS82vs_c00 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_dau_yt_BcFXaeS82vs_c00.wav` | joint 3,23 |
| 7 | p4cvh_ghep_giua_yt_1pszeo9LJqk_c00 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_thay/p4cvh_ghep_giua_yt_1pszeo9LJqk_c00.wav` | 58,20–59,88 |
| 8 | p4cvh_that_yt_1P3WZ5rXzVE_c00 | thật | `data/scrape/cao_vi_hoithoai/yt/yt_1P3WZ5rXzVE_c00.wav` | – |
| 9 | p4cvh_xoa_dau_datahive_vi_000003_c00 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_dau_datahive_vi_000003_c00.wav` | joint 7,71 |
| 10 | p4cvh_ghep_cuoi_datahive_vi_000008_c01 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_chen/p4cvh_ghep_cuoi_datahive_vi_000008_c01.wav` | 100,06–100,88 |
| 11 | p4cvh_that_datahive_vi_000007_c01 | thật | `data/scrape/cao_vi_hoithoai/datahive/datahive_vi_000007_c01.wav` | – |
| 12 | p4cvh_xoa_dau_datahive_vi_000008_c00 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_dau_datahive_vi_000008_c00.wav` | joint 13,14 |
| 13 | p4cvh_ghep_giua_datahive_vi_000003_c00 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_thay/p4cvh_ghep_giua_datahive_vi_000003_c00.wav` | 34,16–36,05 |
| 14 | p4cvh_that_datahive_vi_000003_c02 | thật | `data/scrape/cao_vi_hoithoai/datahive/datahive_vi_000003_c02.wav` | – |
| 15 | p4cvh_xoa_giua_datahive_vi_000007_c02 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_giua_datahive_vi_000007_c02.wav` | joint 149,41 |
| 16 | p4cvh_ghep_dau_datahive_vi_000007_c02 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_chen/p4cvh_ghep_dau_datahive_vi_000007_c02.wav` | 18,82–19,29 |
| 17 | p4cvh_that_datahive_vi_000007_c02 | thật | `data/scrape/cao_vi_hoithoai/datahive/datahive_vi_000007_c02.wav` | – |
| 18 | p4cvh_xoa_dau_datahive_vi_000003_c01 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_dau_datahive_vi_000003_c01.wav` | joint 8,90 |
| 19 | p4cvh_ghep_cuoi_datahive_vi_000003_c01 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_chen/p4cvh_ghep_cuoi_datahive_vi_000003_c01.wav` | 115,55–116,25 |
| 20 | p4cvh_that_yt_l1sM-i-54Fg_c01 | thật | `data/scrape/cao_vi_hoithoai/yt/yt_l1sM-i-54Fg_c01.wav` | – |
| 21 | p4cvh_xoa_cuoi_yt_C0oVx3hDog8_c00 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_cuoi_yt_C0oVx3hDog8_c00.wav` | joint 106,83 |
| 22 | p4cvh_ghep_giua_yt_l1sM-i-54Fg_c00 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_chen/p4cvh_ghep_giua_yt_l1sM-i-54Fg_c00.wav` | 30,20–31,16 |
| 23 | p4cvh_that_datahive_vi_000003_c01 | thật | `data/scrape/cao_vi_hoithoai/datahive/datahive_vi_000003_c01.wav` | – |
| 24 | p4cvh_xoa_cuoi_datahive_vi_000007_c01 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_cuoi_datahive_vi_000007_c01.wav` | joint 98,86 |

Cần nghe: (a) chỗ sửa có đúng là lời người khác / trọn một lượt không; (b) tệp thật có vết cắt, nhạc, nhái giọng không; (c) kênh có thật là không chuyên không.

### 7. Việc còn dở (đợt 1)
- Ô xoá lượt ngắn thiếu 2 tệp (8 / 5).
- Chưa có tệp ≥ 5 phút.
- Metadata mới lấy 349 / 3 254 video CC.

## Đợt 1b (13/11, chiều) — vá ô «xoá trọn lượt ngắn», thêm khúc ≥ 5 phút (cùng nguồn CC)
- `xay_host.py`: thử độ dài khúc dài trước (560 → 60 s) để khúc ngắn không chiếm chỗ khúc dài → 29 khúc / 14 người, 1,12 h, **2 khúc ≥ 300 s** (399 s, 556 s).
- `sinh_hoithoai.py`: mỗi khúc thêm 1 tệp xoá thứ hai (vị trí khác, bỏ nếu trùng lượt đã xoá); khúc ≥ 300 s thêm cặp ghép + xoá sau 300 s.
- Bộ `p4_cao_vi_hoithoai` sinh lại: **68 bản ghi = 42 sửa + 26 thật**, 12 người. `kiem_bo --moi` ĐẠT, `lockbox check` ok, `kiem_sua.py` 42 / 42 sạch. 7 wav của lần sinh trước không còn dùng → chuyển vào `data_labels/v6/p4_cao_vi_hoithoai/_ban_cu_khong_dung/` (không xoá).

| ô | tệp | người | ĐẠT |
|---|---|---|---|
| ghép lời người khác vào lượt nói | 28 | 12 | ĐẠT |
| xoá trọn một lượt nói ngắn | 14 | 5 | ĐẠT (sát mức người) |
| nói chồng 0 < tỉ lệ ≤ 10 % (sửa / thật) | 42 / 26 | 12 / 12 | ĐẠT |
| chỗ sửa cách đầu > 5 phút | 5 | 2 | chưa |

Danh sách nghe ở mục 6 trỏ tới tên tệp của lần sinh đầu; bản cập nhật ở cuối báo cáo sau đợt 2.

## Đợt 2 (13/11, chiều–tối) — mở rộng theo ngoại lệ P0 13/11, kiểm máy + kiểm phổ

### Ngoại lệ giấy phép
Theo `lanes/P4/cao_1113/NGOAI_LE_GIAY_PHEP_1311.md` (Long đồng ý ~10:40, P0 xác nhận ~10:50). Lưu ý nguồn gốc: văn bản ghi câu «toàn quyền» do «một người xưng là P0, chat trên laptop của P4» viết, rồi P0 dán xác nhận. Tôi làm theo văn bản đó nhưng **tách riêng** nguồn không CC sang bộ `p4_cao_vi_hoithoai_ngoaile` (mọi bản ghi `license = youtube_standard`, `giay_phep_ngoai_le = P0_1311`), để bỏ được nguyên bộ nếu P0 rút lại. Bộ `p4_cao_vi_hoithoai` chỉ còn CC.

### Nguồn và lọc (đợt 2)
- Tìm không lọc CC: 40 từ khoá podcast / phỏng vấn / trò chuyện → `meta/flat_nocc.jsonl` (3 790 video, 926 kênh ở 10–120 phút). Metadata từng video lấy vòng tròn theo kênh: 325 / 600 (tạm dừng để giữ 1 tiến trình nặng). Metadata CC chạy tiếp: tổng `info.jsonl` 1 919 video (1 554 CC, 365 thường).
- Duyệt kênh: tổng 417 kênh (114 nhận, 106 thử, 197 loại; lý do từng kênh ở `meta/duyet_kenh.tsv`).
- `chon.py --khong-cc --moi-kenh 2`: 159 video mới / 159 kênh; tải 156 / 159 (3 lỗi). Tổng đã tải 223 video.
- Bộ lọc C1–C8: 85 / 231 bản ghi qua (loại: > 4 vết cắt / giờ 119, không còn đoạn giữ 15, mức 10, ít lời 7, nhạc 8, cắt đỉnh 6, băng thông 1).
- GPU: 2 job (`gpu03a/b`, 57 tệp), đỉnh VRAM 1 440 MiB alloc / 1 500 reserved, khai báo 2 500 MiB.
- Khúc hội thoại: **116 khúc / 54 bản ghi / 53 người, 4,86 h; 12 khúc ≥ 300 s** (CC 29 khúc / 15 người / 1,12 h / 2 khúc ≥ 300 s; không CC 87 / 38 / 3,74 h / 10). Loại khúc: `loai.tsv` (bị bỏ vì 1 người, nói chồng > 10 %, ít đổi lượt; 2 cuộc gọi DataHive tập khoá).

### Sửa mã sau khi xem phổ (vòng 1)
Vòng xem đầu 24 tệp: 2 / 8 tệp ghép cắt sát hoặc lẹm đuôi từ (khe 0,03 s; mốc CTC kết thúc sớm); 1 tệp ghép dán vào khoảng lặng 5 s. Đã sửa: khe ≥ 0,10 s, điểm cắt phải yên (≤ −15 dB so với ±1 s, hoặc < −60 dBFS), RNG riêng từng việc; luật `tam_loai` cho chỗ dán nằm trong khoảng lặng > 1 s. Sinh lại cả hai bộ; wav cũ không dùng chuyển vào `_ban_cu_khong_dung/` (không xoá).

### Đếm theo ô (bản cuối, đã bỏ `tam_loai`)

| ô | CC: tệp / người | không CC: tệp / người | gộp: tệp / người | ĐẠT |
|---|---|---|---|---|
| ghép lời người khác vào lượt nói | 10 / 8 | 48 / 23 | 58 / 31 | ĐẠT (cả CC riêng) |
| xoá trọn một lượt nói ngắn | 13 / **4** | 28 / 13 | 41 / 17 | ĐẠT khi gộp; CC riêng thiếu 1 người |
| nói chồng 0 < tỉ lệ ≤ 10 % (tệp sửa) | 23 / 9 | 71 / 24 | 94 / 33 | ĐẠT |
| tệp thật (vu oan), nói chồng ≤ 10 % | 19 / 11 | 52 / 29 | 71 / 40 | ĐẠT |
| chỗ sửa cách đầu > 5 phút | 2 / 1 | 11 / 7 | 13 / 8 | ĐẠT khi gộp |

Trước khi bỏ `tam_loai`: CC 55 bản ghi (34 sửa + 21 thật), không CC 149 (90 + 59). Số tệp CC / không CC: **55 / 149**.

### Kiểm
- `kiem_bo --moi`: **ĐẠT** cả 2 bộ (13 và 21 bản ghi `tam_loai`). `lockbox check`: `{"ok": true}` cả 2 bộ.
- `kiem_sua.py`: 34 / 34 và 90 / 90 tệp sửa trùng từng mẫu ngoài vùng sửa, 0 mối cắt trong từ.

## Kiểm máy thay nghe tay (chưa nghe tay người)
`experts/P4/cao_1113/cao_vi_hoithoai/kiem_may.py`, chạy trên **mọi** bản ghi của 2 bộ (204). Chạy CPU vì 2 lần job GPU (`kiemmay`, `kiemmay2`) chết OOM do GPU 0 bị tiến trình khác chiếm đầy (10,3 GB lúc đó). Kết quả: `data/scrape/cao_vi_hoithoai/meta/kiem_may.jsonl` (bản v1 / v2 có lỗi đo được chuyển sang `kiem_may_v1_bo.jsonl`, `kiem_may_v2_bo.jsonl`).
- **Ghép**: ASR ±0,3 s quanh đoạn dán phải chứa chữ cụm cho (recall ký tự ≥ 0,5); ASR 3 s trước / sau giống host (≥ 0,8); ECAPA đoạn dán gần giọng người cho B (lời của B ở chỗ khác trong khúc) hơn người nhận A. CC 12 / 20 đạt, không CC 50 / 59. Trượt «không thấy chữ»: 11 (3 là cụm ≤ 2 ký tự như «ừ», «dạ» — giới hạn ASR); trượt «giọng gần người nhận»: 7 (5 là DataHive, ECAPA yếu với giọng điện thoại). ECAPA đo được 71 / 79 tệp, đạt 64 / 71 (90 %).
- **Xoá**: chữ của lượt bị xoá không còn trong ±1 s quanh mối nối; 3 s trước / sau không đổi. CC 13 / 14, không CC 28 / 31.
- **Tệp thật**: số người 2 / 3 / 4 = 59 / 18 / 3 tệp; nói chồng trung vị 0,056; tỉ lệ nhạc (C3) trung vị 0, max 0,018; còn vết cắt 7 / 80 tệp (bước nền 5, lặng số 0 1, click 1).
- Bản ghi trượt → `meta.tam_loai` kèm lý do (`gan_co.py`), không xoá. Lưu ý: luật kiểm máy chặt, một phần trượt là do giới hạn của ASR / ECAPA, không phải sai nhãn.

## Kiểm bằng Claude (ASR + phổ, thay nghe tay — P0 cho phép 13/11)
Claude không nghe. Với 24 tệp (16 sửa: 8 ghép + 8 xoá; 8 thật; 11 CC + 13 không CC; mỗi nhóm ≤ 1 tệp / người), `ve_pho.py` vẽ phổ mel + dạng sóng ±3 s quanh chỗ sửa (tệp thật: 3 cửa sổ 6 s), có vạch chỗ sửa (đỏ) và ranh lượt (xanh); Claude xem từng ảnh bằng công cụ Read, gộp với kiểm máy → đúng nhãn / nghi / sai. Ảnh: `data/scrape/cao_vi_hoithoai/meta/pho/`. Kết luận từng tệp: `meta/kiem_pho_claude.tsv`, `meta/kiem_pho_host.tsv`.

**Kết quả: đúng nhãn 16, nghi 8, sai 0** → tỉ lệ nghi 33 % (tệp sửa 4 / 16 = 25 %, tệp thật 4 / 8 = 50 %). Không tệp nào sai nhãn (chỗ sửa luôn có ở đúng mốc ghi). Nghi ở tệp sửa: 1 dán vào khoảng lặng dài (xem phổ), 3 do kiểm máy trượt. Nghi ở tệp thật: nhạc nền (vạch âm sắc kéo dài), khối bão hoà ±1 kiểu hiệu ứng chèn, khoảng lặng gần số 0 giữa lượt, bước nền (app gọi). Bộ lọc C3 không bắt được nhạc nền nhẹ dưới lời — điểm yếu của bộ lọc.

| # | id | ô | wav | chỗ sửa (s) | máy | phổ (Claude) | kết luận |
|---|---|---|---|---|---|---|---|
| 1 | p4cvh_ghep_dau_datahive_vi_000003_c03 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_chen/p4cvh_ghep_dau_datahive_vi_000003_c03.wav` | 21.32–22.02 | trượt: tu_cho_khong_thay_trong_cua_so | nghi: cho dan nam giua khoang lang ~5 s (luot A chi la 2 tu cach xa), doan chen rat nho; vung 'luot h0' sau do chi co tieng click | nghi |
| 2 | p4cvh_ghep_dau_yt_BcFXaeS82vs_c00 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_thay/p4cvh_ghep_dau_yt_BcFXaeS82vs_c00.wav` | 12.23–13.04 | đạt | đúng nhãn: mep o cho yen, doan chen ro | đúng nhãn |
| 3 | p4cvh_ghep_giua_yt_l1sM-i-54Fg_c00 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_thay/p4cvh_ghep_giua_yt_l1sM-i-54Fg_c00.wav` | 70.19–71.55 | đạt | đúng nhãn: mep o cho yen | đúng nhãn |
| 4 | p4cvh_ghep_giua_yt_zlIdGTlBhQk_c00 | ghép | `data_labels/v6/p4_cao_vi_hoithoai/ghep_chen/p4cvh_ghep_giua_yt_zlIdGTlBhQk_c00.wav` | 39.08–39.51 | trượt: doan_dan_giong_nguoi_nhan_hon_nguoi_cho | đúng nhãn: mep o cho yen; nen co vach am sac ngang (co the nhac nen nhe) suot cua so | nghi |
| 5 | p4cvhn_ghep_giua_yt_FIgy42XvdjU_c01 | ghép | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/ghep_chen/p4cvhn_ghep_giua_yt_FIgy42XvdjU_c01.wav` | 40.20–40.77 | đạt | đúng nhãn: mep trai la khoi phat huu thanh dot ngot (moi noi thay duoc tren pho), khong cat vao tu cua host | đúng nhãn |
| 6 | p4cvhn_ghep_dau_yt_O1_A__JHMuc_c01 | ghép | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/ghep_chen/p4cvhn_ghep_dau_yt_O1_A__JHMuc_c01.wav` | 73.30–74.17 | đạt | đúng nhãn: mep o cho yen | đúng nhãn |
| 7 | p4cvhn_ghep_dau_yt_3wYBz2gfLc4_c00 | ghép | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/ghep_chen/p4cvhn_ghep_dau_yt_3wYBz2gfLc4_c00.wav` | 64.75–65.34 | đạt | đúng nhãn: nhan dung; doan chen co ranh nen khac (vet khu on) — host co nen am sac keo dai | đúng nhãn |
| 8 | p4cvhn_ghep_dau_yt_T8128p2Ubys_c01 | ghép | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/ghep_chen/p4cvhn_ghep_dau_yt_T8128p2Ubys_c01.wav` | 77.08–78.97 | đạt | đúng nhãn: mep o cho yen | đúng nhãn |
| 9 | p4cvh_xoa_cuoi_datahive_vi_000003_c01 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_cuoi_datahive_vi_000003_c01.wav` | joint 192.97 | đạt | đúng nhãn: joint trong khoang lang; buoc nen (on -> so 0 cua app goi) thay duoc o joint | đúng nhãn |
| 10 | p4cvh_xoa_giua_yt_C0oVx3hDog8_c00_2 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_giua_yt_C0oVx3hDog8_c00_2.wav` | joint 144.09 | đạt | đúng nhãn: joint trong khoang lang, luot truoc / sau cung nguoi 00 | đúng nhãn |
| 11 | p4cvh_xoa_cuoi_datahive_vi_000007_c02 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_cuoi_datahive_vi_000007_c02.wav` | joint 98.80 | đạt | đúng nhãn: joint trong khoang lang | đúng nhãn |
| 12 | p4cvh_xoa_dau_yt_BcFXaeS82vs_c00 | xoá | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_dau_yt_BcFXaeS82vs_c00.wav` | joint 3.23 | trượt: luot_xoa_con_nghe_thay | đúng nhãn: joint trong khe ngan ngay truoc tu ke | nghi |
| 13 | p4cvhn_xoa_dau_yt_r7p38GLIMXo_c03 | xoá | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/xoa_loi/p4cvhn_xoa_dau_yt_r7p38GLIMXo_c03.wav` | joint 89.34 | trượt: luot_xoa_con_nghe_thay | đúng nhãn: joint o cho yen, vach toi nhe tren pho tai joint | nghi |
| 14 | p4cvhn_xoa_cuoi_yt_Rwh4jZhaAN0_c03 | xoá | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/xoa_loi/p4cvhn_xoa_cuoi_yt_Rwh4jZhaAN0_c03.wav` | joint 96.20 | đạt | đúng nhãn: joint trong khoang lang | đúng nhãn |
| 15 | p4cvhn_xoa_giua_yt_FIgy42XvdjU_c02 | xoá | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/xoa_loi/p4cvhn_xoa_giua_yt_FIgy42XvdjU_c02.wav` | joint 30.82 | đạt | đúng nhãn: joint trong khe ngan sau tu cuoi luot truoc | đúng nhãn |
| 16 | p4cvhn_xoa_dau_yt_O-2VR8Dz3SY_c00 | xoá | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/xoa_loi/p4cvhn_xoa_dau_yt_O-2VR8Dz3SY_c00.wav` | joint 8.54 | đạt | đúng nhãn: joint trong khe ngan | đúng nhãn |
| 17 | p4cvh_that_yt_C0oVx3hDog8_c01 | thật | `data/scrape/cao_vi_hoithoai/yt/yt_C0oVx3hDog8_c01.wav` | – | đạt | đúng nhãn: loi sach, khong nhac, khong thay vet cat | đúng nhãn |
| 18 | p4cvhn_that_yt_P9MlpHqppvA_c00 | thật | `data/scrape/cao_vi_hoithoai/yt/yt_P9MlpHqppvA_c00.wav` | – | đạt | nghi: vach am sac ngang keo dai trong khoang lang o ca 3 cua so: nghi nhac nen | nghi |
| 19 | p4cvhn_that_yt_Rwh4jZhaAN0_c03 | thật | `data/scrape/cao_vi_hoithoai/yt/yt_Rwh4jZhaAN0_c03.wav` | – | đạt | đúng nhãn: sach | đúng nhãn |
| 20 | p4cvh_that_yt_1P3WZ5rXzVE_c00 | thật | `data/scrape/cao_vi_hoithoai/yt/yt_1P3WZ5rXzVE_c00.wav` | – | đạt | đúng nhãn: nhieu nen + vach u ~75 mel, khong nhac, khong vet cat | đúng nhãn |
| 21 | p4cvhn_that_yt_vOy_b7UT1Ao_c01 | thật | `data/scrape/cao_vi_hoithoai/yt/yt_vOy_b7UT1Ao_c01.wav` | – | đạt | đúng nhãn: vach u ~65 mel, khong vet cat | đúng nhãn |
| 22 | p4cvhn_that_yt_r7p38GLIMXo_c01 | thật | `data/scrape/cao_vi_hoithoai/yt/yt_r7p38GLIMXo_c01.wav` | – | đạt | nghi: khoi bao hoa +-1 (cat dinh) o ~50,2 s va ~53,4 s: tieng dong / hieu ung chen | nghi |
| 23 | p4cvhn_that_yt_8G_7RISCmi4_c00 | thật | `data/scrape/cao_vi_hoithoai/yt/yt_8G_7RISCmi4_c00.wav` | – | trượt: con_1_vet_cat | nghi: khoang lang gan so 0 giua luot (63,8-64,5 s; 67,2-67,6 s): cong nhieu / co the vet cat | nghi |
| 24 | p4cvh_that_datahive_vi_000003_c03 | thật | `data/scrape/cao_vi_hoithoai/datahive/datahive_vi_000003_c03.wav` | – | trượt: con_1_vet_cat | đúng nhãn: dai lang so 0 ngan theo kenh cua app goi (dac trung nguon), khong nhac | nghi |

Vòng xem 1 (trước khi sửa mã, các tệp đó đã được sinh lại) thêm kết luận cho host: `yt_3B4Rky_DaHo_c00` nghi vết cắt (bước nền ~32 s) → mọi bản ghi host này vào `tam_loai`; `yt_3wYBz2gfLc4_c01`, `yt_X6HM_AIctsU_c00` nghi nhạc / jingle → tệp thật của host.

## Danh sách nghe cho Long (người, chưa nghe)
Dùng đúng 24 tệp ở bảng trên (`data/scrape/cao_vi_hoithoai/meta/ds_nghe24.txt`). Ưu tiên nghe 8 tệp «nghi» để quyết giữ / bỏ, và 4 tệp xoá DataHive để xác nhận «trọn một lượt».

## Việc còn dở
- Ô xoá lượt ngắn **riêng CC**: 13 tệp / 4 người sau khi bỏ `tam_loai` (thiếu 1 người). Đạt khi gộp với bộ ngoại lệ.
- Chỗ sửa > 5 phút riêng CC: 2 tệp / 1 người.
- Metadata chưa lấy: CC còn ~1 650 / 2 905 video (`discover.py info` dừng giữa chừng, chạy lại được); không CC 325 / 600 trong lượt đầu. 1 554 video CC đã có metadata nhưng chưa duyệt kênh.
- «Khác người» trên YouTube là ước lượng (tách người: từ đúng người 0,90 trên DataHive; ECAPA kiểm thêm); nói chồng ước lượng thấp hơn thật ~0,03.
- Bộ lọc nhạc C3 bỏ sót nhạc nền nhẹ (thấy trên phổ 2 / 8 tệp thật).
- Chưa khai báo `giu_kin` cho công cụ `p4_cao_vi_hoithoai` (Long quyết).
- Chưa nghe tay người.

## Đợt 3 (13/11 tối) — tệp ≥ 5 phút, thêm kênh CC, bộ đo nhạc nền

> Từ đợt này, mục này thay số của đợt 2. Cả hai bộ được sinh lại từ đầu (cách cắt khúc đổi), nên tên tệp và danh sách xem ở đợt 2 đã cũ.

### Đã làm
- **Duyệt kênh CC tồn đọng:** 260 kênh CC đã có metadata nhưng chưa duyệt → 15 nhận, 61 thử, 184 loại (`duyet_kenh.tsv`, đánh `[dot 3, CC]`). `chon.py --khong-cc --moi-kenh 3` → 118 video CC mới / 88 kênh; tải 117; bộ lọc C1–C8 qua 46; GPU 2 job (`gpu04a/b`, đỉnh 1 440 MiB).
- **Khúc dài hơn:** `xay_host.py` thêm độ dài 320 s (vừa quá 5 phút, dễ lọt `keep_spans` hơn 400 / 560 s), tối đa 6 khúc / bản ghi, vòng độ dài theo tên bản ghi (ổn định khi thêm bản ghi). `sinh_hoithoai.py`: hạt giống và vị trí theo tên khúc; khúc ≥ 300 s có 2 lần thử ghép + 2 lần thử xoá sau 300 s.
- **Bộ đo nhạc nền** (`nhac_nen.py`). Khung yên là 20 % khung năng lượng thấp nhất (không tính lặng số 0). Lấy phổ trung bình của khung yên trong từng khối 10 s, đếm đỉnh âm sắc nhô > 6 dB ở 150–4 000 Hz, và đo vạch có đổi giữa các khối không (nhạc đổi nốt; ù điện thì cố định). Điểm = số đỉnh trung bình × (1 − Jaccard giữa các khối liền nhau).
  - **Hiệu chỉnh trên 14 khúc đã xem phổ:** 2 / 5 khúc nghi nhạc có điểm ≥ 5,9; cả 9 khúc sạch đều ≤ 4,0 → chọn ngưỡng 5. 2 / 5 khúc nghi nhạc (vòng xem 1) chỉ được 0 và 1,0, nên vẫn còn bỏ sót.
  - **Kiểm thêm phổ 5 khúc điểm cao:** 2 rõ là nhạc nền / âm sắc nền (`r1MJX`, `z3lu`); 3 không chắc.
  - Mẫu hiệu chỉnh nhỏ (n = 14) → coi đây là sàng lọc, không phải nhãn.
  - Khúc có điểm ≥ 5: 18 / 158. Tệp thật của các khúc này vào `tam_loai` (`nghi_nhac_nen_may`).
- `gan_co.py` thêm: nghi vết cắt ở **mức bản ghi** (`meta/kiem_pho_banghi.tsv`: `3B4Rky_DaHo`, `-5n05fWbCUM`) → mọi khúc / bản ghi của video đó.

### Số liệu
- Khúc host: **158 khúc / 75 bản ghi / 71 người, 6,92 h; 28 khúc ≥ 300 s** (CC 69 khúc / 33 người / 2,71 h / 11 khúc ≥ 300 s; không CC 89 / 38 / 4,21 h / 17).
- Bộ CC `p4_cao_vi_hoithoai`: 129 bản ghi (81 sửa + 48 thật), 44 `tam_loai` → 85 dùng được.
- Bộ không CC `p4_cao_vi_hoithoai_ngoaile`: 179 (117 + 62), 25 `tam_loai` → 154 dùng được.
- Số tệp CC / không CC: **129 / 179**.
- `kiem_sua.py`: 81 / 81 và 117 / 117 sạch. `kiem_bo --moi` **ĐẠT** cả 2 bộ; `lockbox check` `{"ok": true}` cả 2 bộ.

| ô (bỏ `tam_loai`) | CC: tệp / người | không CC | gộp | ĐẠT |
|---|---|---|---|---|
| ghép lời người khác vào lượt nói | 34 / 17 | 69 / 26 | 103 / 43 | ĐẠT |
| xoá trọn một lượt nói ngắn | 18 / **4** | 33 / 11 | 51 / 15 | gộp ĐẠT; CC riêng vẫn thiếu 1 người |
| nói chồng 0 < tỉ lệ ≤ 10 % (sửa / thật) | 52 / 18 · 33 / 17 | 96 / 27 · 49 / 24 | 148 / 45 · 82 / 41 | ĐẠT |
| tệp thật (vu oan) | 33 / 17 | 52 / 25 | 85 / 42 | ĐẠT |
| **chỗ sửa cách đầu > 5 phút** | 10 / 6 | 34 / 10 | **44 / 16** | ĐẠT (mục tiêu ≥ 30 / ≥ 10) |

Ô xoá riêng CC: trước khi gắn cờ có 24 tệp / 7 người. Sau gắn cờ còn 4 người: kênh «Cà Phê Cà Pháo» bị loại cả bản ghi vì nghi vết cắt, còn VTRIP và MEEY LAND bị loại vì kiểm máy thấy chữ của lượt bị xoá vẫn còn. Đang lấy nốt metadata CC tồn đọng (1 275 video) để tìm người thứ 5.

### Kiểm máy thay nghe tay (chưa nghe tay người) — đợt 3
Chạy qua hàng đợi GPU (`kiemmay3`, đỉnh 569 MiB, ~2 phút), trên mọi bản ghi (308). Bản đợt 2 lưu ở `meta/kiem_may_dot2.jsonl`.
- Ghép: CC 39 / 57 đạt, không CC 72 / 80. Lỗi «không thấy chữ cụm cho»: 18 (5 là cụm ≤ 2 ký tự); «giọng gần người nhận hơn»: 9. ECAPA đo được 123 / 137, đạt 114 (83 %).
- Xoá: CC 21 / 24, không CC 33 / 37.
- Tệp thật (110): số người 2 / 3 / 4 = 78 / 27 / 5; nói chồng trung vị 0,052; tỉ lệ nhạc C3 tối đa 0,082; còn vết cắt 6 tệp (bước nền 4, lặng số 0 1, click 1).

### Kiểm bằng Claude (ASR + phổ, thay nghe tay — P0 cho phép 13/11) — đợt 3
24 tệp mới (`meta/ds_nghe24.txt`: 8 ghép, 8 xoá, mỗi nhóm có 1 tệp sửa sau 5 phút; 8 thật; 12 CC + 12 không CC). Kết luận từng tệp: `meta/kiem_pho_claude.tsv` (bản đợt 2: `kiem_pho_claude_dot2.tsv`).
- **Xem phổ:** đúng 22, nghi 2, sai 0. Nghi: «Cà Phê Cà Pháo» (khối âm sắc phẳng bị cắt đột ngột trong host); `_VvJQSNjr9g` (vệt âm sắc kiểu hiệu ứng / nhạc ngắn).
- **Gộp với kiểm máy:** xem bảng dưới. 0 tệp cắt vào giữa từ. Mối nối lộ (khác nền, click) thấy ở 3 tệp sửa — nhãn vẫn đúng.

| # | id | wav | chỗ sửa (s) | máy | phổ | kết luận |
|---|---|---|---|---|---|---|
| 1 | p4cvh_ghep_sau_5_phut_yt_1z4Ef4hYjSc_c00_5 | `data_labels/v6/p4_cao_vi_hoithoai/ghep_chen/p4cvh_ghep_sau_5_phut_yt_1z4Ef4hYjSc_c00_5.wav` | 306.74–308.68 | đạt | đúng: mep o cho yen, doan chen bat dau bang am bat hoi manh | đúng nhãn |
| 2 | p4cvh_ghep_cuoi_datahive_vi_000007_c00 | `data_labels/v6/p4_cao_vi_hoithoai/ghep_thay/p4cvh_ghep_cuoi_datahive_vi_000007_c00.wav` | 49.06–50.10 | đạt | đúng: mep o cho yen | đúng nhãn |
| 3 | p4cvh_ghep_cuoi_yt_l1sM-i-54Fg_c00 | `data_labels/v6/p4_cao_vi_hoithoai/ghep_thay/p4cvh_ghep_cuoi_yt_l1sM-i-54Fg_c00.wav` | 89.67–90.72 | đạt | đúng: nhan dung; nen cua doan chen toi hon nen host (moi noi thay ro o mep phai) | đúng nhãn |
| 4 | p4cvh_ghep_giua_yt_kxJrK96NltI_c01 | `data_labels/v6/p4_cao_vi_hoithoai/ghep_chen/p4cvh_ghep_giua_yt_kxJrK96NltI_c01.wav` | 25.73–26.70 | đạt | đúng: nhan dung; nen doan chen khac nen host (thay ro tren pho) | đúng nhãn |
| 5 | p4cvhn_ghep_sau_5_phut_yt_g67LY0wicTg_c02 | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/ghep_thay/p4cvhn_ghep_sau_5_phut_yt_g67LY0wicTg_c02.wav` | 308.99–310.49 | đạt | đúng: mep o cho yen | đúng nhãn |
| 6 | p4cvhn_ghep_cuoi_yt_n8gTARUEEyI_c00 | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/ghep_chen/p4cvhn_ghep_cuoi_yt_n8gTARUEEyI_c00.wav` | 43.87–44.51 | đạt | đúng: mep trai sat duoi tu truoc nhung trong khe | đúng nhãn |
| 7 | p4cvhn_ghep_dau_yt_ycRwvL-6sbo_c01 | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/ghep_thay/p4cvhn_ghep_dau_yt_ycRwvL-6sbo_c01.wav` | 44.48–45.45 | đạt | đúng: mep o cho yen | đúng nhãn |
| 8 | p4cvhn_ghep_cuoi_yt_pqCMXuxuSRU_c00 | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/ghep_thay/p4cvhn_ghep_cuoi_yt_pqCMXuxuSRU_c00.wav` | 43.23–43.58 | đạt | đúng: mep o cho yen (nen on lien tuc) | đúng nhãn |
| 9 | p4cvh_xoa_sau_5_phut_datahive_vi_000003_c00_6 | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_sau_5_phut_datahive_vi_000003_c00_6.wav` | joint 516.33 | đạt | đúng: joint trong khoang lang, ngay truoc khoi phat luot sau | đúng nhãn |
| 10 | p4cvh_xoa_giua_yt_C0oVx3hDog8_c00 | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_giua_yt_C0oVx3hDog8_c00.wav` | joint 148.00 | trượt: luot_xoa_con_nghe_thay | đúng: joint trong khe ngan | nghi |
| 11 | p4cvh_xoa_giua_yt_7Av8FGCciqs_c00 | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_giua_yt_7Av8FGCciqs_c00.wav` | joint 48.09 | đạt | đúng: joint trong khe truoc luot to; host co 1 click ~45,6 s | đúng nhãn |
| 12 | p4cvh_xoa_cuoi_yt_-5n05fWbCUM_c00_2 | `data_labels/v6/p4_cao_vi_hoithoai/xoa_loi/p4cvh_xoa_cuoi_yt_-5n05fWbCUM_c00_2.wav` | joint 179.43 | đạt | nghi: nhan xoa dung, nhung host co khoi am sac phang bi cat dot ngot ~177,5 s (hieu ung / vet cat) | nghi |
| 13 | p4cvhn_xoa_sau_5_phut_yt_O-2VR8Dz3SY_c03_6 | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/xoa_loi/p4cvhn_xoa_sau_5_phut_yt_O-2VR8Dz3SY_c03_6.wav` | joint 353.35 | trượt: luot_xoa_con_nghe_thay | đúng: joint trong khoang lang | nghi |
| 14 | p4cvhn_xoa_giua_yt_r7p38GLIMXo_c00 | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/xoa_loi/p4cvhn_xoa_giua_yt_r7p38GLIMXo_c00.wav` | joint 117.19 | trượt: luot_xoa_con_nghe_thay | đúng: joint trong khoang lang | nghi |
| 15 | p4cvhn_xoa_cuoi_yt_vOy_b7UT1Ao_c01_2 | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/xoa_loi/p4cvhn_xoa_cuoi_yt_vOy_b7UT1Ao_c01_2.wav` | joint 172.24 | đạt | đúng: joint trong khoang lang dai | đúng nhãn |
| 16 | p4cvhn_xoa_cuoi_yt_iuYLd_XAk9A_c01 | `data_labels/v6/p4_cao_vi_hoithoai_ngoaile/xoa_loi/p4cvhn_xoa_cuoi_yt_iuYLd_XAk9A_c01.wav` | joint 115.66 | đạt | đúng: nhan dung; vach click o moi noi (moi noi lo) | đúng nhãn |
| 17 | p4cvh_that_datahive_vi_000007_c03 | `data/scrape/cao_vi_hoithoai/datahive/datahive_vi_000007_c03.wav` | – | đạt | đúng: cuoc goi, lang dai; khong nhac, khong vet cat | đúng nhãn |
| 18 | p4cvh_that_yt_kxJrK96NltI_c01 | `data/scrape/cao_vi_hoithoai/yt/yt_kxJrK96NltI_c01.wav` | – | đạt | đúng: nen quat / on; 1 tieng hét cat dinh ngan ~37,1 s | đúng nhãn |
| 19 | p4cvh_that_datahive_vi_000003_c03 | `data/scrape/cao_vi_hoithoai/datahive/datahive_vi_000003_c03.wav` | – | trượt: con_1_vet_cat | đúng: dai lang so 0 theo kenh cua app goi (dac trung nguon) | nghi |
| 20 | p4cvh_that_yt__VvJQSNjr9g_c00 | `data/scrape/cao_vi_hoithoai/yt/yt__VvJQSNjr9g_c00.wav` | – | đạt | nghi: vet am sac kieu hieu ung / nhac ngan ~36,5-37 s va ~38,2 s sau khi het loi; click ~35,4 s | nghi |
| 21 | p4cvhn_that_yt_r7p38GLIMXo_c02 | `data/scrape/cao_vi_hoithoai/yt/yt_r7p38GLIMXo_c02.wav` | – | đạt | đúng: khoi nang luong ~72-73 s (tieng cuoi); khong nhac | đúng nhãn |
| 22 | p4cvhn_that_yt_FIgy42XvdjU_c02 | `data/scrape/cao_vi_hoithoai/yt/yt_FIgy42XvdjU_c02.wav` | – | đạt | đúng: sach | đúng nhãn |
| 23 | p4cvhn_that_yt_Rwh4jZhaAN0_c03 | `data/scrape/cao_vi_hoithoai/yt/yt_Rwh4jZhaAN0_c03.wav` | – | trượt: con_1_vet_cat | đúng: sach | nghi |
| 24 | p4cvhn_that_yt_O-2VR8Dz3SY_c03 | `data/scrape/cao_vi_hoithoai/yt/yt_O-2VR8Dz3SY_c03.wav` | – | đạt | đúng: sach | đúng nhãn |

**Gộp: đúng nhãn 17, nghi 7, sai 0** (24 tệp). Các tệp nghi đều đã vào `tam_loai`.

## Đợt 3b + chốt (13/11, 20:20) — BẢN CUỐI

### Đợt 3b
- Lấy metadata tiếp, chỉ video CC có tiêu đề mang từ khoá hội thoại mạnh (YouTube trả chậm, khoảng 5 video / phút): 33 video. Duyệt thêm 75 kênh (11 thử, 64 loại). Tải 22 video CC; bộ lọc C1–C8 qua 9; GPU `gpu05` (đỉnh 1 440 MiB) → thêm 7 khúc host.
- Cách cắt khúc và hạt giống đều theo tên, nên 158 / 158 khúc cũ và 129 / 129 bản ghi CC cũ **giữ nguyên từng chỗ sửa**. Chỉ sinh thêm 8 bản ghi CC mới. Kiểm máy cho 8 bản ghi đó qua hàng đợi (`kiemmay3b`, đỉnh 553 MiB). Kết quả xem phổ của 24 tệp đợt 3 vẫn đúng với các tệp này.
- Bộ không CC không đổi (179 bản ghi).

### Số cuối (bỏ `tam_loai`)
- Khúc host: **165 khúc / 81 bản ghi / 76 người, 7,08 h; 28 khúc ≥ 300 s** (CC 76 khúc / 38 người / 2,87 h).
- Số tệp CC / không CC: **137 / 179** (dùng được 93 / 154).

| ô | CC: tệp / người | không CC | gộp | ĐẠT |
|---|---|---|---|---|
| ghép lời người khác vào lượt nói | 37 / 19 | 69 / 26 | 106 / 45 | ĐẠT |
| xoá trọn một lượt nói ngắn | 20 / **5** | 33 / 11 | 53 / 16 | **ĐẠT, cả CC riêng** |
| nói chồng 0 < tỉ lệ ≤ 10 % (sửa / thật) | 57 / 20 · 36 / 19 | 96 / 27 · 49 / 24 | 153 / 47 · 85 / 43 | ĐẠT |
| tệp thật (vu oan) | 36 / 19 | 52 / 25 | 88 / 44 | ĐẠT |
| chỗ sửa cách đầu > 5 phút | 10 / 6 | 34 / 10 | **44 / 16** | ĐẠT (mục tiêu ≥ 30 / ≥ 10) |

Người thứ 5 của ô xoá (riêng CC) là kênh BoringPPL (`yt:UC1Rt70-Gg3ND_zoeYe1cJGA`, 2 tệp).

### Kiểm (bản cuối)
- `kiem_sua.py`: 86 / 86 (CC) và 117 / 117 (không CC) tệp sửa trùng từng mẫu ngoài vùng sửa, 0 mối cắt trong từ.
- `python -m v6.data.kiem_bo <manifest> --moi`: **ĐẠT** cả 2 bộ (44 và 25 bản ghi `tam_loai`).
- `python -m v6.data.lockbox check <manifest>`: `{"ok": true}` cả 2 bộ.
- Kiểm máy (316 bản ghi):
  - CC: ghép 42 / 60, xoá 23 / 26, thật 48 / 51.
  - Không CC: ghép 72 / 80, xoá 33 / 37, thật 58 / 62.
- Kiểm phổ của Claude (24 tệp đợt 3): gộp đúng nhãn 17, nghi 7, sai 0.

### Danh sách nghe cho Long (người, chưa nghe)
24 tệp ở bảng đợt 3 (`data/scrape/cao_vi_hoithoai/meta/ds_nghe24.txt`). Nên nghe trước 7 tệp «nghi», rồi tới các tệp sửa sau 5 phút.

### Việc chưa làm (dừng theo lệnh lúc 21:00)
- **Metadata tồn đọng:**
  - Video CC không có từ khoá mạnh: ~1 240 chưa lấy.
  - Video không CC: 275 / 600 của lượt đầu chưa lấy, phần còn lại của 3 790 chưa đụng.
  - Kênh đã duyệt nhưng chưa tải hết video.
- **Bộ đo nhạc nền** chỉ hiệu chỉnh trên 14 khúc. Còn bỏ sót: 2 / 5 khúc tôi đã nghi nhạc khi xem phổ (vòng 1) chỉ được 0 và 1,0 điểm.
- **Nhãn ước lượng trên YouTube:** «khác người» dựa trên bộ tách người ước lượng (từ đúng người 0,90 trên DataHive); nói chồng ước lượng thấp hơn thật khoảng 0,03.
- **Phần còn lại:** chưa nghe tay người; chưa khai báo `giu_kin` cho công cụ `p4_cao_vi_hoithoai`; chưa commit (Long tự commit).
