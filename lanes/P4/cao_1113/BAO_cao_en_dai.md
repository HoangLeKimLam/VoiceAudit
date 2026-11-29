# BÁO CÁO cao_en_dai — tệp dài tiếng Anh (P4, 13/11/2026)

Agent `cao_en_dai`, ô «tệp dài tiếng Anh 1–10 phút và ≥ 5 phút liền mạch» (`PHU_DU_LIEU_P4_1211.md` §6: A2 en, A3, A4 en).
**Trạng thái (13/11 ~20:20, DỪNG theo lệnh điều phối):** ĐỢT 1–4 xong trong `p4_cao_en_dai` (4 242 bản ghi). ĐỢT 5 (ngoài hội trường) nằm trong bộ riêng `p4_cao_en_dai_d5` (378 bản ghi), xem §8. Cả hai bộ: kiem_bo ĐẠT, lockbox sạch, đã có kiểm máy và kiểm phổ thay nghe tay.

## 1. Nguồn

| nguồn | link | giấy phép (kiểm từng bài) | tệp gốc (khúc) | người | giờ |
|---|---|---|---|---|---|
| FOSDEM 2017–2020, 2023, 2025, 2026 (không 2024) | `https://video.fosdem.org/<năm>/…`, lịch `https://fosdem.org/<năm>/schedule/xml` | CC BY 2.0 BE: tuyên bố trên `video.fosdem.org` cho mọi video trong cây | 523 | 523 | 45,26 |
| media.ccc.de 38c3, 39c3, WHY2025, godotfest2025, hackerhotel2025, lgm2025 | `https://media.ccc.de/v/…` | CC BY 4.0, dòng «Licensed to the public under …» trên trang từng bài | 32 | 32 | 1,72 |
| media.ccc.de emf2024, matrix-conf-2025 | như trên | CC BY-SA 4.0 | 5 | 5 | 0,30 |
| YouTube, 37 kênh nhỏ không chuyên | `https://www.youtube.com/watch?v=…` | CC BY 3.0 («Creative Commons Attribution license (reuse allowed)», metadata từng video) | 37 | 37 | 2,17 |
| YouTube, 9 kênh nhỏ không chuyên | như trên | **không CC — theo ngoại lệ P0 13/11** (`youtube_standard`, `giay_phep_ngoai_le = "P0_1311"`) | 9 | 9 | 0,62 |
| **tổng đợt 1–4** | | **CC 597 / không CC 9** | **606** | **606** | **50,06** |

- **Người:**
  - mỗi bài là 1 diễn giả: `person = "spk:<tên chuẩn hoá>"`; mỗi kênh YouTube là 1 người: `person = "yt:<channel_id>"`. Tổng 606 người khác nhau;
  - gồm 190 cặp sự kiện × phòng / kênh (7 năm FOSDEM, 8 sự kiện CCC, 46 kênh YouTube);
  - YouTube thêm điều kiện ghi khác hội trường: Zoom, micro tại nhà, phòng học;
  - giọng đa dạng (diễn giả châu Âu, Mỹ, Ấn…), nhưng chưa gắn nhãn giọng.
- **Đã thử và loại cả nguồn:**
  - CCC 36c3, camp2023, MCH2022: trang bài **không** ghi giấy phép, nên không nhận;
  - CCC emf2022, emf2018, camp2019, bornhack, nixcon, SHA2017…: 0 bài qua cổng (không ghi giấy phép, hoặc không có bài 1 người tiếng Anh ≥ 20 phút).
  - Tổng số bài bị loại ở cổng giấy phép: 714.
- **Kênh bị cấm:** không dùng phụ lục A / `supplement/kenh_tap_cham_long.md`, FOSDEM 2024 hay 37c3. Ngoài ra loại thêm:
  - **791 bài** của diễn giả **từng nói** ở FOSDEM 2024 hoặc 37c3 (nguồn của `longen`). Lý do: giọng họ có thể nằm trong tập chấm;
  - **717 bài** thuộc kênh lockbox (`crc32 % 5 == 0`).
- **Ngoại lệ giấy phép P0 13/11** (`NGOAI_LE_GIAY_PHEP_1311.md`): đã thêm `kham_pha_yt.py --khong-cc` và các trường `giay_phep_ngoai_le`. **Đợt 3 dùng:** 9 tệp gốc không CC, thành 63 bản ghi trong manifest (9 thật + 54 sửa). Mọi bản ghi này mang `meta.giay_phep_ngoai_le = "P0_1311"`.
- **YouTube:** tìm bằng `kham_pha_yt.py` (lọc CC, sau đó `--khong-cc`), cộng **duyệt tay tiêu đề / kênh** (`meta/yt_duyet_tay.txt`). Bỏ:
  - kênh tổ chức, trường lớn, công ty, truyền hình;
  - người nổi tiếng, bản đăng lại nội dung người khác;
  - nhiều người nói (phỏng vấn, lớp học, podcast nhiều người);
  - tôn giáo, trẻ em, AP / phổ thông;
  - tiêu đề ghi «edited».

  Kết quả: 127 video GIỮ / 311 ứng viên.

## 2. Các bước lọc và số bị loại

Chi tiết ở `data/scrape/cao_en_dai/README.md`. Mã ở `experts/P4/cao_1113/cao_en_dai/`.

| bước | vào | ra | loại / lý do |
|---|---|---|---|
| tìm (lịch FOSDEM + API CCC, 2 lượt) | 7 983 bài | 2 234 ứng viên (1 bài / người) | loại 5 749: nhiều người 1 406; ngắn < 20 phút 846; người tập chấm 791; lockbox 717; giấy phép 714; trùng người 684; không video 334; không phải tiếng Anh 257 |
| tải audio (lượt 1–4 + YouTube) | 725 FOSDEM / CCC chọn rải theo năm / phòng + 127 YouTube | 722 + 127 = 849 | 2 FOSDEM 404; 1 FOSDEM treo mạng, bị dừng (9 lỗi URL có dấu cách / chuyển hướng, tải lại được) |
| kiểm sạch + chọn khúc | 849 | 630 khúc | 176 không có khúc sạch ≥ 60 s (FOSDEM 83, CCC 55 vì nền dao động −34…−53 dB, YouTube 38 vì cổng ồn Zoom); 43 rớt tiếng số 0 > 20 lần (38 YouTube) |
| ASR + cổng cuối | 630 | **606** | 13 LID < 0,9; 11 lời CTC / whisper lệch (vd whisper ảo giác «Oh my God» × N, khả năng nhạc) |

Lỗi đã sửa trong lúc làm (không mất dữ liệu):
- **Bộ đo nhảy nền v0:** dùng pct 10 khối 5 s nên báo 30–60 sự kiện mỗi tệp. Đổi sang pct 5 trên 15 s trước / sau. Lần chạy cũ còn ở `khuc_v0_bo.jsonl` / `loai_v0_bo.tsv`.
- **Nền ước sai trên tệp có số 0 tuyệt đối.**
- **ASR:** `asr1` OOM 8,7 GB do `return_timestamps='word'` giữ attention. `asr2` OOM vì một job khác chiếm GPU 0. `asr3` chạy được: mốc từ CTC, đỉnh ≈ 2,6 GB.
- **`sinh_tep_dai` gốc** chọn cặp mốc ngẫu nhiên trên cả tệp. Với tệp dài thì gần như không ra cặp ≤ 2,5 s, nên bản chép khoanh quanh một mốc neo.

## 3. Bộ sửa `data_labels/v6/p4_cao_en_dai/` và đếm theo ô

Sinh bằng **bản chép** `sinh_tep_dai_dai.py`. Mỗi tệp gốc × 3 thao tác × 2 vị trí:
- **`cuoi`:** tệp ≥ 330 s thì **> 300,5 s**. Mức vừa: fade + lệch ±2 dB.
- **`dau` / `giua` luân phiên:** mức kỹ, nối khớp dạng sóng.

Kèm 1 tệp thật / gốc. **4 242 bản ghi = 3 636 sửa + 606 thật, 350,6 h.** Gồm 63 bản ghi không CC (ngoại lệ P0 13/11). Có 146 bản ghi `tam_loai`, xem mục kiểm máy; trừ chúng thì mọi ô vẫn ĐẠT.

| ô (`PHU_DU_LIEU_P4_1211` §6) | tệp | người | ĐẠT (≥ 10 / ≥ 5) |
|---|---|---|---|
| A3 · xoá lời en 1–10 phút | 1 212 | 606 | ĐẠT |
| A3 · ghép chèn en 1–10 phút | 1 212 | 606 | ĐẠT |
| A3 · ghép thay en 1–10 phút | 1 212 | 606 | ĐẠT |
| A3 · vị trí đầu / giữa / cuối × 3 thao tác | 303 / 303 / 606 mỗi thao tác | như số tệp | ĐẠT cả 9 ô |
| A2 · xoá lời, tệp ≥ 5 phút, chỗ sửa cách đầu > 5 phút | 333 | 329 | ĐẠT |
| A2 · ghép thay, tệp ≥ 5 phút, cách đầu > 5 phút | 341 | 329 | ĐẠT |
| A2 · ghép chèn, tệp ≥ 5 phút, cách đầu > 5 phút | 332 | 329 | ĐẠT |
| A2 · tệp thật ≥ 5 phút (đo vu oan) | 329 | 329 | ĐẠT |
| tệp thật 1–10 phút | 606 | 606 | ĐẠT |
| A4 en · số dương mỗi thao tác tệp dài (đích ≥ 100) | 1 212 / 1 212 / 1 212 | 606 | **ĐẠT** (cũ: ghép en 38, xoá en 19) |
| che giấu vừa / kỹ × 3 thao tác | 606 / 606 | 606 | ĐẠT |

Kiểm tác dụng thật (`kiem_sua.py`, ghi vào `meta.kiem_sua`): **3 636 / 3 636 đạt**. Phần trước chỗ sửa trùng từng mẫu với gốc, độ dài lệch đúng chiều. 58 % mối nối nằm ở chỗ lặng (< −20 dB so với pct 90).

## 4. Kiểm máy

- `python -m v6.data.kiem_bo data_labels/v6/p4_cao_en_dai/manifest.json --moi` → **«DAT»** (4 242 bản ghi, 0 lỗi; «co dac biet: tam_loai 146» sau hai lớp kiểm ở mục «Kiểm máy thay nghe tay» và «Kiểm bằng Claude»).
- `python -m v6.data.lockbox check data_labels/v6/p4_cao_en_dai/manifest.json` → **`{"ok": true}`**. Không bản ghi nào mang `meta.lockbox`.

## 5. Danh sách nghe cho Long (34 tệp: 24 từ đợt 1 + 10 từ đợt 3, chọn ngẫu nhiên có rải)

Gồm 6 xoá + 6 thay + 6 chèn + 6 tệp thật (3 tệp ≥ 5 phút). Với tệp sửa: nghe quanh mốc và kiểm nhãn có đúng chỗ không. Với tệp thật: nghe lướt tìm vết cắt / đổi micro / nhiều người nói (bộ lọc chỉ có số đo).

| # | id | loại | vị trí | che giấu | mốc (s) | dài (s) | wav |
|---|---|---|---|---|---|---|---|
| 1 | `p4ced_xoa_loi_dau_fosdem2019_8211_l00` | xoa_loi | dau | ky | 50.0627–50.5627 (nối 50.3127) | 449.61 | `data_labels/v6/p4_cao_en_dai/xoa_loi/p4ced_xoa_loi_dau_fosdem2019_8211_l00.wav` |
| 2 | `p4ced_xoa_loi_cuoi_fosdem2025_6416_l00` | xoa_loi | cuoi | vừa | 309.689–310.189 (nối 309.939) | 359.09 | `data_labels/v6/p4_cao_en_dai/xoa_loi/p4ced_xoa_loi_cuoi_fosdem2025_6416_l00.wav` |
| 3 | `p4ced_xoa_loi_dau_fosdem2023_13982_l00` | xoa_loi | dau | ky | 53.0537–53.5537 (nối 53.3037) | 389.38 | `data_labels/v6/p4_cao_en_dai/xoa_loi/p4ced_xoa_loi_dau_fosdem2023_13982_l00.wav` |
| 4 | `p4ced_xoa_loi_dau_ccc_7ca79a9c-c08d-5d37-b149-6bc876b20201_l00` | xoa_loi | dau | ky | 2.5536–3.0536 (nối 2.8036) | 119.37 | `data_labels/v6/p4_cao_en_dai/xoa_loi/p4ced_xoa_loi_dau_ccc_7ca79a9c-c08d-5d37-b149-6bc876b20201_l00.wav` |
| 5 | `p4ced_xoa_loi_cuoi_fosdem2019_8426_l00` | xoa_loi | cuoi | vừa | 215.0829–215.5829 (nối 215.3329) | 239.43 | `data_labels/v6/p4_cao_en_dai/xoa_loi/p4ced_xoa_loi_cuoi_fosdem2019_8426_l00.wav` |
| 6 | `p4ced_xoa_loi_dau_fosdem2020_10715_l00` | xoa_loi | dau | ky | 38.117–38.617 (nối 38.367) | 479.52 | `data_labels/v6/p4_cao_en_dai/xoa_loi/p4ced_xoa_loi_dau_fosdem2020_10715_l00.wav` |
| 7 | `p4ced_ghep_thay_cuoi_fosdem2020_9659_l00` | ghep_thay | cuoi | vừa | 354.444–355.2275 | 390.59 | `data_labels/v6/p4_cao_en_dai/ghep_thay/p4ced_ghep_thay_cuoi_fosdem2020_9659_l00.wav` |
| 8 | `p4ced_ghep_thay_dau_fosdem2023_14764_l00` | ghep_thay | dau | ky | 49.7591–51.163 | 344.83 | `data_labels/v6/p4_cao_en_dai/ghep_thay/p4ced_ghep_thay_dau_fosdem2023_14764_l00.wav` |
| 9 | `p4ced_ghep_thay_giua_fosdem2023_13982_l00` | ghep_thay | giua | ky | 213.8684–214.3539 | 389.4 | `data_labels/v6/p4_cao_en_dai/ghep_thay/p4ced_ghep_thay_giua_fosdem2023_13982_l00.wav` |
| 10 | `p4ced_ghep_thay_cuoi_fosdem2019_8690_l00` | ghep_thay | cuoi | vừa | 356.454–357.034 | 360.08 | `data_labels/v6/p4_cao_en_dai/ghep_thay/p4ced_ghep_thay_cuoi_fosdem2019_8690_l00.wav` |
| 11 | `p4ced_ghep_thay_cuoi_fosdem2020_10636_l00` | ghep_thay | cuoi | vừa | 447.215–447.892 | 450.01 | `data_labels/v6/p4_cao_en_dai/ghep_thay/p4ced_ghep_thay_cuoi_fosdem2020_10636_l00.wav` |
| 12 | `p4ced_ghep_thay_cuoi_ccc_31331d39-0f4a-5991-9bdc-72dc38db9d39_l00` | ghep_thay | cuoi | vừa | 325.618–328.28 | 332.04 | `data_labels/v6/p4_cao_en_dai/ghep_thay/p4ced_ghep_thay_cuoi_ccc_31331d39-0f4a-5991-9bdc-72dc38db9d39_l00.wav` |
| 13 | `p4ced_ghep_chen_dau_fosdem2020_10636_l00` | ghep_chen | dau | ky | 49.6251–51.0605 | 451.44 | `data_labels/v6/p4_cao_en_dai/ghep_chen/p4ced_ghep_chen_dau_fosdem2020_10636_l00.wav` |
| 14 | `p4ced_ghep_chen_dau_fosdem2019_7960_l00` | ghep_chen | dau | ky | 22.678–23.731 | 121.05 | `data_labels/v6/p4_cao_en_dai/ghep_chen/p4ced_ghep_chen_dau_fosdem2019_7960_l00.wav` |
| 15 | `p4ced_ghep_chen_cuoi_fosdem2023_14432_l00` | ghep_chen | cuoi | vừa | 108.632–111.5095 | 122.88 | `data_labels/v6/p4_cao_en_dai/ghep_chen/p4ced_ghep_chen_cuoi_fosdem2023_14432_l00.wav` |
| 16 | `p4ced_ghep_chen_cuoi_ccc_4f3668bf-f80f-5a14-8026-0cffd58f4d81_l00` | ghep_chen | cuoi | vừa | 313.612–317.179 | 333.57 | `data_labels/v6/p4_cao_en_dai/ghep_chen/p4ced_ghep_chen_cuoi_ccc_4f3668bf-f80f-5a14-8026-0cffd58f4d81_l00.wav` |
| 17 | `p4ced_ghep_chen_giua_ccc_af13ffb1-c049-55d5-98db-c13b064d1877_l00` | ghep_chen | giua | ky | 51.9793–53.625 | 121.66 | `data_labels/v6/p4_cao_en_dai/ghep_chen/p4ced_ghep_chen_giua_ccc_af13ffb1-c049-55d5-98db-c13b064d1877_l00.wav` |
| 18 | `p4ced_ghep_chen_cuoi_fosdem2019_7692_l00` | ghep_chen | cuoi | vừa | 118.262–119.2761 | 121.01 | `data_labels/v6/p4_cao_en_dai/ghep_chen/p4ced_ghep_chen_cuoi_fosdem2019_7692_l00.wav` |
| 19 | `p4ced_that_fosdem2020_10715_l00` | nguyen_ban | — | — | cả tệp (nghe vết cắt) | 480.0 | `data/scrape/cao_en_dai/wav/fosdem2020_10715_l00.wav` |
| 20 | `p4ced_that_fosdem2020_9162_l00` | nguyen_ban | — | — | cả tệp (nghe vết cắt) | 345.0 | `data/scrape/cao_en_dai/wav/fosdem2020_9162_l00.wav` |
| 21 | `p4ced_that_fosdem2020_9235_l00` | nguyen_ban | — | — | cả tệp (nghe vết cắt) | 540.0 | `data/scrape/cao_en_dai/wav/fosdem2020_9235_l00.wav` |
| 22 | `p4ced_that_fosdem2023_14254_l00` | nguyen_ban | — | — | cả tệp (nghe vết cắt) | 240.0 | `data/scrape/cao_en_dai/wav/fosdem2023_14254_l00.wav` |
| 23 | `p4ced_that_fosdem2020_10406_l00` | nguyen_ban | — | — | cả tệp (nghe vết cắt) | 120.0 | `data/scrape/cao_en_dai/wav/fosdem2020_10406_l00.wav` |
| 24 | `p4ced_that_fosdem2025_5083_l00` | nguyen_ban | — | — | cả tệp (nghe vết cắt) | 240.0 | `data/scrape/cao_en_dai/wav/fosdem2025_5083_l00.wav` |

Bổ sung đợt 3 (YouTube CC / không CC + CCC):

| # | id | loại | vị trí | che giấu | mốc (s) | dài (s) | wav |
|---|---|---|---|---|---|---|---|
| 25 | `p4ced_that_yt_Kotc_W13tGM_l00` | nguyen_ban (yt, CC) | — | — | cả tệp (nghe vết cắt / số người nói) | 480.0 | `data/scrape/cao_en_dai/wav/yt_Kotc_W13tGM_l00.wav` |
| 26 | `p4ced_that_yt_L_X14o5MJpY_l00` | nguyen_ban (yt, CC) | — | — | cả tệp (nghe vết cắt / số người nói) | 120.0 | `data/scrape/cao_en_dai/wav/yt_L_X14o5MJpY_l00.wav` |
| 27 | `p4ced_that_yt_d-NtRUL8s7w_l00` | nguyen_ban (yt, không CC) | — | — | cả tệp (nghe vết cắt / số người nói) | 450.0 | `data/scrape/cao_en_dai/wav/yt_d-NtRUL8s7w_l00.wav` |
| 28 | `p4ced_that_yt_d3b8VfP-gvY_l00` | nguyen_ban (yt, không CC) | — | — | cả tệp (nghe vết cắt / số người nói) | 480.0 | `data/scrape/cao_en_dai/wav/yt_d3b8VfP-gvY_l00.wav` |
| 29 | `p4ced_ghep_chen_dau_yt_0kdXUDkeWyY_l00` | ghep_chen (yt, CC) | dau | ky | 10.0409–10.5137 | 120.46 | `data_labels/v6/p4_cao_en_dai/ghep_chen/p4ced_ghep_chen_dau_yt_0kdXUDkeWyY_l00.wav` |
| 30 | `p4ced_ghep_thay_giua_yt_Kotc_W13tGM_l00` | ghep_thay (yt, CC) | giua | ky | 202.1114–202.7423 | 479.58 | `data_labels/v6/p4_cao_en_dai/ghep_thay/p4ced_ghep_thay_giua_yt_Kotc_W13tGM_l00.wav` |
| 31 | `p4ced_ghep_chen_cuoi_yt_e6gwZWmPH8Q_l00` | ghep_chen (yt, CC) | cuoi | vừa | 383.807–387.3615 | 423.55 | `data_labels/v6/p4_cao_en_dai/ghep_chen/p4ced_ghep_chen_cuoi_yt_e6gwZWmPH8Q_l00.wav` |
| 32 | `p4ced_ghep_chen_cuoi_yt_0kdXUDkeWyY_l00` | ghep_chen (yt, CC) | cuoi | vừa | 99.375–102.2631 | 122.89 | `data_labels/v6/p4_cao_en_dai/ghep_chen/p4ced_ghep_chen_cuoi_yt_0kdXUDkeWyY_l00.wav` |
| 33 | `p4ced_ghep_thay_cuoi_ccc_073dd80e-198c-5752-b4d5-59a54964f8b3_l00` | ghep_thay (ccc, CC) | cuoi | vừa | 112.487–113.7325 | 119.85 | `data_labels/v6/p4_cao_en_dai/ghep_thay/p4ced_ghep_thay_cuoi_ccc_073dd80e-198c-5752-b4d5-59a54964f8b3_l00.wav` |
| 34 | `p4ced_xoa_loi_cuoi_ccc_f36fc9f4-874c-5f4f-b35c-5b3dc4b2d6a8_l00` | xoa_loi (ccc, CC) | cuoi | vừa | 99.412–99.912 (nối 99.662) | 117.68 | `data_labels/v6/p4_cao_en_dai/xoa_loi/p4ced_xoa_loi_cuoi_ccc_f36fc9f4-874c-5f4f-b35c-5b3dc4b2d6a8_l00.wav` |

Tỉ lệ sai khi **người** nghe: **chưa có**. Ghi vào thẻ bộ `data_labels/v6/p4_cao_en_dai/README.md`. Phần thay thế bằng máy và phổ ở hai mục ngay sau.

## Kiểm máy thay nghe tay (chưa nghe tay người)

`experts/P4/cao_1113/cao_en_dai/kiem_may.py`, job GPU `15_cao_cao_en_dai_kiemmay1` + `kiemmay2` (whisper-large-v3-turbo + AST AudioSet + WavLM-base-plus-sv, đỉnh ≈ 3,3 GB). Chạy trên **toàn bộ 4 242 bản ghi** của đợt 1–4. Kết quả từng bản ghi ở `meta.kiem_may` (thô: `data/scrape/cao_en_dai/meta/kiem_may.jsonl`). **Đây không phải nghe tay người.**

**Bản sửa (3 636).** Với mỗi chỗ sửa, ASR cửa sổ ±3 s trên tệp sửa (E), rồi so với:
- lời **kỳ vọng**: ghép từ ASR từng mảnh của bản gốc (trái + đoạn cho + phải; với xoá là trái + phải);
- lời **chưa sửa**: ASR cùng chỗ trên bản gốc.

Với ghép, đoạn cho được **tìm lại trong bản gốc** bằng tương quan chuẩn hoá FFT.

| thao tác | n | ncc đoạn cho ≥ 0,9 | WER(E, kỳ vọng): trung vị / TB | WER > 0,4 | từ đoạn cho có trong E (TB) | ngữ cảnh trái / phải còn (TB) | **hỏng: E y hệt bản chưa sửa** |
|---|---|---|---|---|---|---|---|
| xoá lời | 1 212 | — | 0,118 / 0,164 | 94 | — | 0,91 / 0,91 | **44** |
| ghép thay | 1 212 | 1 212 / 1 212 | 0,167 / 0,208 | 106 | 0,73 | 0,92 / 0,91 | **5** |
| ghép chèn | 1 212 | 1 212 / 1 212 | 0,167 / 0,192 | 91 | 0,70 | 0,92 / 0,91 | **90** |

- **Vị trí nhãn khớp từng mẫu ở 100 % bản ghép** (2 424 / 2 424 đoạn cho tìm lại được với ncc ≈ 1). Phần trước chỗ sửa trùng bản gốc ở 3 636 / 3 636 (`kiem_sua`).
- **139 bản sửa (3,8 %) hỏng theo luật máy** (44 xoá, 5 thay, 90 chèn): ASR không thấy lời nào đổi. Thường là xoá hoặc chèn trúng khoảng lặng, tiếng đệm, hoặc lời mà whisper bỏ qua. Đã gắn `meta.tam_loai`, không xoá.
- **WER so với kỳ vọng chỉ để báo, không dùng để lọc.** Xem mẫu thì phần lớn WER > 0,4 do whisper ảo giác hoặc bỏ từ trên mảnh ngắn ≤ 1 s. Luật lọc lúc đầu (WER > 0,4 hoặc E giống bản chưa sửa hơn) báo hỏng 17 % mẫu đầu, phần lớn là nhiễu ASR. Vì vậy đã thay bằng luật trên; cột `hong_cu` vẫn giữ.

**Tệp thật (606):**

| đo | kết quả |
|---|---|
| AST P(Music) > 0,5, tính theo cửa sổ 10 s | 0 tệp có > 20 % cửa sổ nhạc; 5 tệp có ít nhất 1 cửa sổ nhạc |
| WavLM-SV, cửa sổ 3 s, phân cụm cosine 0,3 | 6 tệp có ≥ 2 cụm ≥ 10 %; 3 tệp vừa ≥ 2 cụm vừa > 15 % cửa sổ có sim < 0,6 |
| Vết cắt, ngưỡng chặt hơn `kiem.py` | số 0 ≥ 5 ms ở 2 tệp (YouTube); nhảy mức 6 dB ở 26 tệp (chỉ báo); nhảy nền 4 dB trung vị 2 lần / tệp (chỉ báo) |

- Gắn `tam_loai` cho **5 tệp thật** theo luật máy: 3 tệp nghi người thứ hai, 2 tệp có số 0. Thêm 2 tệp từ kiểm phổ bên dưới.
- Các ngưỡng 0,3 / 0,6 / 15 % **chưa hiệu chỉnh** trên dữ liệu có nhãn số người.

## Kiểm bằng Claude (ASR + phổ, thay nghe tay — P0 cho phép 13/11)

Áp cho **34 tệp của danh sách nghe** (24 đợt 1 + 10 đợt 3; YouTube CC, không CC, CCC):
- `ve_pho.py` vẽ phổ log 0–8 kHz cộng dạng sóng, để Claude xem bằng mắt (công cụ Read), kèm lời ASR E / kỳ vọng.
  - Tệp sửa: cửa sổ ±3 s quanh chỗ sửa trên tệp sửa, và cùng chỗ trên bản gốc. Mốc nhãn và đoạn bị thay / xoá được vẽ lên.
  - Tệp thật: 3 cửa sổ 6 s ngẫu nhiên.
- PNG ở `data/scrape/cao_en_dai/kiem_pho/`. Phán quyết từng tệp ở `data/scrape/cao_en_dai/meta/kiem_pho.tsv`, đồng thời ghi vào `meta.kiem_pho`.

| kết quả | tệp sửa (24) | tệp thật (10) | tổng (34) |
|---|---|---|---|
| đúng nhãn | 23 | 7 | **30** |
| nghi | 1 | 3 | **4** |
| sai | 0 | 0 | **0** |

- **Tỉ lệ nghi + sai: 4 / 34 = 11,8 %** (KTC 95 % Wilson 4,7–26,6 %). **Sai: 0 / 34** (KTC 95 % 0–10,2 %).
- Các tệp nghi:
  - 1 chèn: phổ thấy rõ đoạn chèn 1,6 s có tiếng, nhưng ASR cửa sổ sửa y hệt bản chưa sửa;
  - 1 tệp thật FOSDEM: có ~6 s ồn rộng / vỗ tay không lời; WavLM ra 2 cụm;
  - 1 tệp thật YouTube Zoom (không CC): nền tắt hẳn giữa các cụm từ, tức cổng ồn của ứng dụng;
  - 1 tệp thật YouTube: WavLM ra 2 cụm, 28 % cửa sổ sim < 0,6.

  Cả 4 đã vào `tam_loai`.
- **Nhận xét chung từ phổ:**
  - mối nối mức **vừa** (fade) và **kỹ** (nối khớp sóng) đều để lại vạch dọc hoặc gãy hài thấy được khi mốc rơi giữa tiếng hữu thanh;
  - khoảng 40 % mốc nằm sát hoặc trong tiếng, tức kiểu «cắt lẹm» chứ không ở khe lặng; khớp với số đo `kiem_sua`: 58 % mối nối < −20 dB.
  - Nhãn vẫn đúng vị trí. Đây là đặc điểm của bộ sinh, không phải lỗi nhãn.
- Danh sách nghe tay **vẫn giữ cho người nghe** (§5 báo cáo). Kiểm này không thay được nghe tai người.

**Sau hai lớp kiểm:**
- `tam_loai` = **146 / 4 242** bản ghi: 139 bản sửa + 7 tệp thật, trong đó 3 bản ghi không CC. Còn dùng được 4 096.
- `kiem_bo --moi` → **ĐẠT** («co dac biet: tam_loai 146»). `lockbox check` → `{"ok": true}`.

## 6. Việc còn dở / giới hạn

- **Đa dạng điều kiện ghi vẫn nghiêng về hội trường.** 560 / 606 tệp là micro hội trường (FOSDEM / CCC, đã qua mixer, Opus); chỉ 46 tệp YouTube.
  - Bản ghi Zoom / webinar bị loại nhiều (81 / 127), vì cổng ồn của ứng dụng tạo chuỗi số 0 và nền nhảy, mà bộ lọc không tách được khỏi vết cắt. Các tệp này là 01 kênh ứng dụng hợp lệ nếu nghe xác nhận được: đề nghị Long nghe vài tệp trong `loai.tsv` (`rot_tieng_so_0`) rồi quyết có nhận lại không, với `kenh = app_zoom`.
- **`so_nguoi_noi = 1` lấy theo lịch hội nghị.** Khúc bắt đầu ≥ 60–90 s nên tránh được phần giới thiệu, nhưng không loại trừ được câu hỏi khán giả xen vào. Chưa chạy phân người nói (ECAPA). Cần nghe tay.
- **Công cụ giữ kín (A5):** chưa khai báo; `p4_sinh_tep_dai_dai` là công cụ đã thấy.
- **Bản gốc là «01 có khả năng».** Bộ lọc số đo không bắt được vết sửa hậu kỳ tinh vi.
- **Ngưỡng `kiem.py`** (6 dB / 8 dB / 15 s, click K = 12) chọn theo vài tệp đầu, chưa kiểm bằng tai.
- **Chưa trích khung / chấm.** Agent chính chạy `trich_khung`, `cham_bo_moi`.

## 7. Nhật ký đợt

- **Đợt 1 (13/11 ~11:30):** 76 tệp gốc / 76 người / 6,04 h nguồn → 532 bản ghi. ĐẠT kiem_bo, lockbox sạch.
- **Đợt 2 (13/11 ~12:30):** thêm FOSDEM 2017 / 2018 / 2026, 39c3, godotfest2025, hackerhotel2025, lgm2025, matrix-conf-2025 và phần còn lại của các năm cũ. Tổng **147 tệp gốc / 147 người / 11,77 h** → 1 029 bản ghi. 532 bản ghi đợt 1 không đổi (đã so `edits`). ĐẠT kiem_bo, lockbox sạch.
- **Đợt 3 (13/11 ~15:30):** thêm 127 video YouTube đã duyệt tay; 46 qua kiểm sạch + cổng (37 CC + 9 không CC theo ngoại lệ P0 13/11). Thêm 220 bài FOSDEM / CCC (dot3). ASR chia 2 shard GPU song song (`asr6_s0/s1`, mỗi shard ≈ 2,6 GB). Tổng **390 tệp gốc / 390 người / 31,63 h** → 2 730 bản ghi. 1 029 bản ghi cũ không đổi. ĐẠT kiem_bo, lockbox sạch.
- **Kiểm máy + kiểm phổ (13/11 ~17:20):**
  - Job `kiemmay1` chạy trên 2 730 bản ghi. Claude xem phổ 34 tệp trong danh sách nghe.
  - `tam_loai` = 96: 89 bản sửa ASR không thấy lời đổi; 7 tệp thật nghi người thứ hai / số 0 / cổng ồn / vỗ tay.
  - Kiểm phổ: 30 đúng nhãn, 4 nghi, 0 sai.
  - kiem_bo ĐẠT, lockbox sạch.
- **Đợt 4 (13/11 ~18:30):**
  - thêm 249 bài FOSDEM (2017–2026, rải theo năm × phòng) → 221 khúc → 216 tệp gốc mới;
  - tổng **606 tệp gốc / 606 người / 50,06 h** → 4 242 bản ghi; 2 730 bản ghi cũ không đổi;
  - `kiem_sua` 3 636 / 3 636 đạt; `kiemmay2` cho 1 512 bản ghi mới; `ghi` lại `tam_loai` = 146;
  - kiem_bo ĐẠT, lockbox sạch.
- **Có thể làm tiếp:**
  - còn ≈ 1 500 bài FOSDEM / CCC ứng viên (1 người nói, đã qua cổng giấy phép / tập chấm / lockbox) chưa tải;
  - đĩa đang dùng ≈ 75 GB / 120 GB.


## 8. Đợt 5: điều kiện ghi ngoài hội trường, giọng không bản ngữ (`data_labels/v6/p4_cao_en_dai_d5/`)

**Mục tiêu điều phối:** ≥ 150 nguồn mới ngoài hội trường từ ≥ 100 người mới. **CHƯA ĐẠT.**

**Đã làm:**
- **Tìm YouTube** bằng `kham_pha_yt.py`, thêm các cờ `--mo-rong --min-phut 8 --dot dot5`.
  - Tham số mới ghi vào ứng viên: `kieu_noi_dung`; `ung_dung` / `thiet_bi` suy từ tiêu đề (`thiet_bi_ung_dung_suy_doan = true`); `giong_muc_tieu` lấy theo truy vấn.
  - Truy vấn: podcast / vlog châu Phi, Nam Á, Đông Nam Á, Đông Á, Mỹ Latinh; podcast một người; walk & talk; live Q&A.
  - Duyệt tay: 57 GIỮ / 104 ứng viên. Bị bỏ vì nhiều người (feat / w/ / vs / phỏng vấn / cặp đôi / gia đình), có thể TTS, đăng lại, tổ chức, không phải tiếng Anh.
- **Tải 56 / 57 video (1 lỗi tải), chỉ 11 qua bộ lọc vết cắt chặt; 9 còn lại sau cổng LID / mật độ từ.** Vlog ngoài trời và podcast có hậu kỳ thường có nền nhảy / mức nhảy (45 / 56 bị loại).
- **Tập con `app_zoom`:** 45 bài YouTube bị bộ lọc chặt loại vì cổng ồn ứng dụng (≥ 5 chuỗi số 0).
  - Gồm 40 bài từ đợt 3 (bài giảng Zoom, webinar) và 5 bài từ đợt 5.
  - Bộ lọc **không** nới. Khúc được chọn bằng cách bỏ qua riêng sự kiện số 0 và nhảy nền.
  - Ghi `kenh = "app_zoom"`, `tam_loai = "chua_nghe_cong_on"` theo chỉ đạo.
- **ASR** (`asr9`, `asr10`) → `hosts.jsonl` có 660 khúc / 660 người. Bộ `p4_cao_en_dai_d5` gồm 54 nguồn mới.

**Kết quả `p4_cao_en_dai_d5`:**
- **54 tệp gốc / 54 người mới / 4,97 h.**
  - 9 tệp lọc chặt;
  - 45 tệp `app_zoom`;
  - CC 43, **không CC — theo ngoại lệ P0 13/11: 11** (cả 11 đều là `app_zoom`).
- **378 bản ghi** (324 sửa + 54 thật). **`tam_loai` 334**, gồm 315 `app_zoom` và 19 lý do khác. **Dùng được 44 bản ghi / 7 người.**
- `kiem_sua`: 324 / 324 đạt.
- **Kiểm máy thay nghe tay (chưa nghe tay người):** ncc ≥ 0,9 ở 324 / 324; 18 bản sửa ASR không thấy lời đổi.
- **Kiểm bằng Claude (ASR + phổ, thay nghe tay — P0 cho phép 13/11):** 8 tệp mẫu → 5 đúng nhãn, 1 nghi, 2 sai.
  - Sai 1: một vlog có tiếng bíp 1 kHz chèn hậu kỳ.
  - Sai 2: một tệp `app_zoom` có khối số 0 và nền / nhạc ngắt quãng.
  - Nghi: một vlog có dấu khử ồn phổ mạnh, có thể là 02.
  - Cờ được lan sang mọi bản ghi cùng nguồn.
- `kiem_bo --moi` → **ĐẠT** («co dac biet: tam_loai 334»). `lockbox check` → `{"ok": true}`.

**Không làm (dừng lúc 21:00 theo lệnh):**
- 81 ứng viên meetup / webinar / live coding của nhà phát triển ở Nigeria, Kenya, Ghana, Ấn Độ, Pakistan, Sri Lanka, Philippines, Indonesia, Việt Nam, Đài Loan, Brazil, Mexico (`meta/kham_pha_yt_dot5_meetup.log`) **chưa duyệt và chưa tải**. Đây là nguồn có khả năng qua bộ lọc cao nhất: bản ghi một lần, micro tại nhà.
- Không làm podcast RSS. Lý do: podcast thường hậu kỳ, không biết số người dẫn, hiếm khi ghi giấy phép.

**Bài học:**
- Nội dung YouTube «tại nhà» (vlog, podcast) thường đã biên tập: tiếng bíp, cắt nhảy, khử ồn mạnh. Bộ lọc số đo chỉ bắt được khoảng ¾. Kiểm phổ bằng mắt bắt thêm 2 / 8 tệp mẫu.
- Nguồn tốt hơn là **bản ghi live** và **meetup online**, vì đều là một lần ghi.
- Tập con `app_zoom` cần người nghe để quyết có coi cổng ồn là 01 kênh ứng dụng hay không.
