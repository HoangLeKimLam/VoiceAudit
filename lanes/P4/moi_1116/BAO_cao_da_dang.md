# BÁO CÁO `cao_da_dang` — dữ liệu HỌC đa dạng cho P4 (16/11)

Agent `cao_da_dang` (P4). Mã: `experts/P4/n1116/cao_da_dang/` (chép từ `experts/P4/cao_1113/cao_vi_dai/`, sửa ở bản chép). Trạng thái cào: `data/scrape/cao_dd_{vi,en,en_earn}/`. Kho mở: `data/voices_devkit/`, `data/rir_openslr28/`. Bộ ra: `data_labels/v6/p4_dd_*`.

**Trạng thái: ĐANG CHẠY đợt 1** (cập nhật 16/11 23:58). Chuỗi job `9d_*` đang chạy (`9d_02` xong 22:03, đỉnh VRAM đo 3 440 MiB → các job ASR sau khai 3 800). ĐẠT: `p4_dd_tepdai_en_earn` (22:08), `p4_dd_dk_en_earn` (22:23) — `ft_ben` dùng được ngay. `9d_03` / `9d_04` chạy tay ngay (hàng đợi hết chỗ CPU) — job trong hàng thành no-op khi tới lượt.


**00:32 17/11:** `p4_dd_tepdai_vi` ĐẠT (đợt 1 + 2 vi gộp: 109 khúc nguồn / 67 kênh qua ASR + LID, 21 khúc bỏ vì nhạc nền AST → 88 nguồn / 53 kênh); `p4_dd_dk_vi` đang sinh; `9d_10_asr_en` đang chạy (gồm cả đợt 2 en). Ghép ở bộ vi hiện toàn `cung_ban_ghi` (mỗi kênh mới có 1 video) — đợt 3 lấy thêm video của kênh đã qua lọc sẽ cho ghép khác bản ghi.

**23:58 16/11 — đang chờ GPU.** Đợt 1 tải + lọc + cắt xong 23:21: vi 68 khúc / 34 video / 5,52 h; en YouTube 91 khúc / 42 video / 8,76 h (trước ASR / LID / nhạc). `9d_06_asr_vi` đã đủ DEP nhưng hàng đợi `hang_doi_1611m.sh` đang đủ 4 job GPU (`9s_21..24`, học nhiều epoch, ETA khai 25 phút nhưng chạy > 1 h) → chưa phát. Đợt 2 vi / en đang tải.

## Bảng bộ

| bộ | số tệp | giờ | kênh / người | giấy phép | manifest | kiem_bo |
|---|---|---|---|---|---|---|
| `p4_dd_tepdai_en_earn` | 168 (126 sửa: 42 xoá / 42 thay / 42 chèn, mỗi tệp 3 chỗ sửa; 42 thật) | 21,99 (thật 5,49) | 15 cuộc gọi (person `earnings21:<id>`; 2 cuộc gọi bị Guard tập khoá loại) | CC BY-SA 4.0 | `data_labels/v6/p4_dd_tepdai_en_earn/manifest.json` | **ĐẠT** + lockbox ok (22:08) |
| `p4_dd_dk_en_earn` | 168 (mọi bản ghi của bộ trên, sửa RỒI MỚI qua: kênh ứng dụng / nén 64, vang thật 56, vang thật + kênh 48) | ≈ 22 | 15 cuộc gọi; 325 RIR thật / 247 phòng–vị trí | CC BY-SA 4.0 (âm) + Apache 2.0 (RIR OpenSLR 28) | `data_labels/v6/p4_dd_dk_en_earn/manifest.json` | **ĐẠT** + lockbox ok (22:23) |
| `p4_dd_tepdai_vi` | 352 (264 sửa: 88 xoá / 88 thay / 88 chèn, 3 chỗ sửa / tệp; 88 thật) | 27,0 (thật 6,73) | **53 kênh** YouTube (person `yt:<channel_id>`) | CC BY (kiểm từng video) | `data_labels/v6/p4_dd_tepdai_vi/manifest.json` | **ĐẠT** + lockbox ok (00:31 17/11) |
| `p4_dd_dk_vi` | 352 (mọi bản ghi của `p4_dd_tepdai_vi`, sửa RỒI MỚI qua: vang thật 101, vang thật + kênh 108, kênh ứng dụng / nén 143) | ≈ 27 | 53 kênh; RIR thật OpenSLR 28 | CC BY + Apache 2.0 (RIR) | `data_labels/v6/p4_dd_dk_vi/manifest.json` | **ĐẠT** + lockbox ok (01:00 17/11) |
| `p4_dd_tepdai_en` | 660 (495 sửa: 165 xoá / 165 thay / 165 chèn; 165 thật) | 64,58 (thật 16,11) | **79 kênh** YouTube (họp cộng đồng / panel / podcast / meetup) | CC BY (kiểm từng video) | `data_labels/v6/p4_dd_tepdai_en/manifest.json` | **ĐẠT** + lockbox ok (00:54 17/11) |

## Chuỗi job tự chạy — trạng thái 17/11 01:00

Tệp ở `experts/P4/dem/hang/cho/9d_*.job` (hàng đợi `hang_doi_1611m.sh`), xích bằng `# DEP`; log `experts/P4/dem/hang/log/9d_*.log`. Mọi bước chạy lại an toàn (bỏ mục đã làm; `sinh_dd` / `sinh_dk_dd` NỐI THÊM, giữ bản ghi cũ). Kiểm bộ: `bash experts/P4/n1116/cao_da_dang/kiem.sh <bộ>` → `data_labels/v6/<bộ>/kiem_bo.txt` (+ thẻ `README.md`).

**Đã xong:** `9d_02_asr_earn`, `9d_06_asr_vi`, `9d_10_asr_en`, `9d_15_asr_vi_d2`, `9d_09_en_tai` (no-op). Các bước sinh / kiem chạy TAY ngay khi ASR xong (hàng đợi hết chỗ CPU) bằng `experts/P4/n1116/cao_da_dang/sinh_lang.sh <nguồn> <bộ tệp dài> <tiền tố> <bộ dk> <tiền tố dk>`; vì vậy đã **huỷ** (chuyển `hang/huy/`, ghi chú `huy/GHI_CHU_cao_da_dang.txt`) `9d_01/03/04/05/07/08/11/12/16/18` — đợt 2 vi / en đã tải xong trước khi ASR chạy nên nằm sẵn trong `9d_06` / `9d_10`.

**Còn trong hàng:**

| job | GPU | DEP | việc | ra |
|---|---|---|---|---|
| `9d_17_asr_en_d2` | 3800 | (đang chạy) | ASR khúc en còn thiếu (gần như no-op) | — |
| `9d_20_asr_vi_d3` / `9d_22_asr_en_d3` | 3800 | `data/scrape/cao_dd_<lang>/log/d3.log` có `XONG lo` + job GPU trước xong/lỗi | ASR + LID + nhạc + hosts cho khúc đợt 3 | hosts nối thêm |
| `9d_21_sinh_vi_d3` / `9d_23_sinh_en_d3` | 0 | ASR d3 xong + `p4_dd_dk_<lang>/kiem_bo.txt` có `rc kiem_bo=0 lockbox=0` | **nối thêm** vào `p4_dd_tepdai_<lang>` + `p4_dd_dk_<lang>` + kiem | như trên |
| `9d_19_rir_but` | 0 | ReverbDB `tai.log` có `XONG` + không có `sinh_dk_dd` đang chạy | dựng lại `rir_that.npz` (OpenSLR 28 + ReverbDB; v1 giữ ở `rir_that_v1_slr28.npz`) | `experts/P4/cache/n1116_cao_da_dang/rir_that.npz` |
| `9d_13_voices` | 0 | `data/voices_devkit/tai.log` có `XONG rc=0` | `sinh_voices --moi-nguoi 12` + kiem | **`data_labels/v6/p4_dd_voices/manifest.json`** |
| `9d_14_dem` | 0 | không còn `9d_0*` / `9d_10..13` trong `cho/`, `chay/` | đếm mọi bộ `p4_dd_*` | `lanes/P4/moi_1116/dem_cao_da_dang.jsonl` |

- `# GPU: 3500` cho ASR: **chưa có đỉnh đo** của đúng mô hình này (w2v-base + whisper-small + AST); 3500 = đỉnh đo của job ASR cũ lớn hơn (`15_cao_cao_en_dai_asr`, 2 578 MiB với whisper-large-v3-turbo) + lề. Đỉnh thật in ở log (`VRAM_DINH_MiB`) → sửa `# GPU:` của `9d_06` / `9d_10` nếu chúng chưa chạy.
- CPU: job sinh 1 tiến trình; `sinh_dk_dd` 3 tiến trình (`--jobs 3`, mỗi tiến trình ≤ 1 ffmpeg).
- Nếu một bước lỗi (vào `loi/`): đọc log, sửa, chép job về `cho/` (đổi tên nếu cần) — job sau nó chờ `xong/`.
- Đợt 2 tải (setsid, tự chờ đợt 1 tải xong): vi 163 video / 195 kênh mới (`chon/{kenh_d2,loai_tay_d2,video_d2}`), en 148 video / 227 kênh mới (`chon/{kenh_d2,loai_tay_d2,loai_luat_d2,video_d2}`); log `data/scrape/cao_dd_{vi,en}/log/d2.log`. Nếu bị giết: `cd experts/P4/n1116/cao_da_dang && CDD_LANG=<vi|en> setsid nohup bash chay_d.sh ../../../../data/scrape/cao_dd_<vi|en>/chon/video_d2.txt > ../../../../data/scrape/cao_dd_<vi|en>/log/d2.log 2>&1 &`.
- Đợt 3 (setsid `chay_d3.sh`, tự chờ đợt 2 xong): ≤ 3 video MỚI / kênh đã qua lọc ở đợt 1 (vi 17 kênh, en 35 kênh; `kenh.py` đã liệt kê) + vi 266 video / 300 kênh mới theo luật nới (`chon.py --luat0`: nhận cả kênh tiêu đề không hội thoại, bỏ 128 kênh theo regex tên kể chuyện / sử / phim / review / tâm linh / game / tổ chức — `chon/loai_tay_d3.tsv`). Log `data/scrape/cao_dd_{vi,en}/log/d3.log`. Nếu bị giết: `cd experts/P4/n1116/cao_da_dang && CDD_LANG=<vi|en> setsid nohup bash chay_d3.sh > ../../../../data/scrape/cao_dd_<vi|en>/log/d3.log 2>&1 &`.
- Tải còn chạy ngoài hàng đợi (setsid): `chay_d.sh` vi + en (log `data/scrape/cao_dd_{vi,en}/log/d1.log`), VOiCES (`data/voices_devkit/tai.log`). Nếu bị giết: job `9d_05` / `9d_09` tự chạy lại phần tải; VOiCES phải chạy lại tay (lệnh ở mục Kho mở).

## Nguồn đợt 1 (đã chọn)

- **vi YouTube CC BY**: tìm 40 từ khoá hội thoại / họp (`tim.py`) + kết quả tìm CC của agent cũ → 5 183 kênh; bỏ tự động: tập khoá crc32 1 024, đã dùng ở bộ khác 108 (mọi `person` trong mọi manifest + hosts), 47 kênh tập chấm / phụ lục A 15, từ khoá 569; luật tên kênh (`chon.py --luat`: kể chuyện nghi giọng máy, truyền hình / báo / tổ chức lớn, nhạc, tôn giáo, ngoại ngữ, trẻ em, không phải tiếng Việt, tiêu đề không hội thoại) → 456; lấy 220 kênh đầu, loại tay 37 (`chon/loai_tay_d1.tsv`, có lý do) → 168 video (1 / kênh). Cổng giấy phép CC BY kiểm từng video.
- **en YouTube CC BY**: 40 từ khoá họp / hội thoại (community call, panel, office hours, meetup…) → 4 181 kênh → luật 1 532 → 180 kênh đầu sau loại tay 66 (chính quyền / truyền hình công cộng / công ty lớn / tôn giáo / chương trình chuyên nghiệp…, `data/scrape/cao_dd_en/chon/loai_tay_d1.tsv`) → 124 video.
- **en Earnings-21** (HF `Revai/earnings21`, CC BY-SA 4.0, không gate): 44 cuộc gọi hội nghị qua điện thoại (điều phối viên + lãnh đạo + nhà phân tích), 39 h. Lọc P2: 17 / 44 qua, 13,4 h giữ được (loại: vết cắt 19 — chủ yếu khung số 0 của cầu hội nghị, băng thông < 4 kHz 4, cắt đỉnh 3, ít lời 1). naten đang dùng Earnings-22 (bộ khác, person `earn22:*`); person ở đây `earnings21:<id>`. Lưu ý: lời mở đầu cuộc gọi có câu «may not be reproduced … without permission» — giấy phép của kho là CC BY-SA 4.0 do Rev phát hành; dùng nội bộ, không phát tán.
- kênh của 27 video yodas2 trong tập chấm `p4_that_ngoai_yodas2`: **không tra được** (video đã gỡ) → chỉ loại theo id video.

## Kho mở

- **OpenSLR 28** (Apache 2.0): tải xong, giải nén `real_rirs_isotropic_noises` → `experts/P4/cache/n1116_cao_da_dang/rir_that.npz` (325 RIR thật RWCP / REVERB 2014 / Aachen AIR, 247 phòng–vị trí, RT60 trung vị 0,58 s).
- **VOiCES devkit** (CC BY 4.0): lần tải 1 (19:57–22:51, ~1 MB/s) **đứt giữa chừng** (gzip «unexpected end of file») khi mới tới phần distractors — chưa có tệp lời nói. Lần 2 từ 22:55: chỉ giữ `speech/*/none/*` + csv/txt, `--skip-old-files` (`data/voices_devkit/tai.log`; lần 1: `tai_lan1.log`; lần 2 hỏng vì curl máy này không có `--retry-all-errors`: `tai_lan2_loi_curl.log`; lần 3 chạy từ 22:56). S3 chỉ có tar.gz nguyên khối (devkit 29,5 GB), không tải lẻ / tiếp tục được. Job `9d_13_voices` chờ `XONG rc=0`. Room-response `impulse` đã thử làm RIR và **bỏ**: không phải xung sạch (EDC chỉ tụt 8–15 dB, DRR −24…−30 dB).
- **BUT ReverbDB** (CC BY 4.0, RIR-only 8,7 GB, http://merlin.fit.vutbr.cz/ReverbDB/): đang tải luồng từ 22:30 → `data/rir_but_reverbdb/` (log `tai.log`). Job `9d_19_rir_but` (chờ `XONG`) dựng lại ngân hàng RIR = OpenSLR 28 + ReverbDB; bản v1 (chỉ OpenSLR 28, dùng cho `p4_dd_dk_en_earn`) giữ ở `rir_that_v1_slr28.npz`. Nếu bị ngắt: `cd data/rir_but_reverbdb && curl -s http://merlin.fit.vutbr.cz/ReverbDB/BUT_ReverbDB_rel_19_06_RIR-Only.tgz | tar -xz --wildcards '*RIR*' '*README*' '*.txt' '*mic_meta*' '*env_meta*'; echo XONG >> tai.log`.
