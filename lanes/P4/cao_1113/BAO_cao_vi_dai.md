# BÁO CÁO `cao_vi_dai` — tệp dài tiếng Việt (ô A2-vi / A4-vi), 13/11/2026

Agent `cao_vi_dai` (P4). Không học, không chấm. Mã: `experts/P4/cao_1113/cao_vi_dai/`. Âm thanh + host: `data/scrape/cao_vi_dai/`. Bộ sửa: `data_labels/v6/p4_cao_vi_dai/`.

**Trạng thái CHỐT (13/11 ~20:45):** bộ `p4_cao_vi_dai` giữ nguyên 376 bản ghi (4 lô). Không thêm lô 3 / 4 vào manifest (xem §6). Trạng thái lúc 17:30: 4 lô đã vào manifest và qua kiểm (§3–4): lô 1 + 2b (CC BY) và lô 2a + 2c (không CC — theo ngoại lệ P0 13/11). **376 bản ghi, 71 người (kênh), 94 tệp nguồn (95 trong hosts), 8,26 h**; sau kiểm máy + Claude nhìn phổ (§5) còn **259 bản ghi dùng được, 57 người**, mọi ô A2-vi vẫn ĐẠT.

## 1. Nguồn

**Cách tìm:** `tim.py` tìm YouTube theo 55 từ khoá tiếng Việt × bộ lọc «Creative Commons + > 20 phút / 4–20 phút» (110 truy vấn, ≤ 120 kết quả / truy vấn), cộng kết quả tìm CC cũ của nhóm (`data/scrape/meta/search.jsonl`, 17/10) → 2 511 kênh có video ≥ 330 s. Sau ngoại lệ P0 13/11: thêm 40 từ khoá không lọc CC (người nói cá nhân + giọng vùng miền: miền Tây, Huế, Nghệ An, Quảng Nam, Bình Định, Thanh Hoá, Hải Phòng, Tây Nguyên…), tổng 6 943 kênh.

**Bỏ tự động** (`chon.py`, `giay_phep.py`): 10 kênh tập chấm / phụ lục A; 1 389 kênh tập khoá `crc32("yt:<id>") % 5 == 0`; 15 kênh đã dùng ở `hosts_long_vi_p4(hoc)`; 612 kênh mà ≥ nửa video trúng từ khoá tôn giáo / trẻ em / trường phổ thông / báo đài; video ngắn hơn 330 s; không CC: kênh > 1 triệu người theo dõi.

**Chọn tay** (theo tên kênh + tiêu đề, không nghe): lô 1 = 77 kênh CC (`data/scrape/cao_vi_dai/chon/kenh_lo1.tsv`, mỗi dòng có lý do chọn), bỏ dịch / lồng tiếng bài giảng nước ngoài (Tri Thức Mở, Kiến Học), kênh kể truyện nghi giọng máy, kênh tiếng Anh, tu viện / chùa còn sót.

**Kênh có tệp trong `hosts.jsonl` — lô 1, tất cả CC BY, cào 13/11/2026:**

| kênh | person | tệp | phút | tệp ≥ 5 phút | giấy phép | video |
|---|---|---|---|---|---|---|
| OMG! Ông Mười Giáo | `yt:UCx6xefRaF-gatz3QEPbWUmw` | 2 | 17.7 | 2 | CC BY | gcWGuqjGtZw, uxmwarHRdiI |
| PA Marketing | `yt:UCqgP3WYjw-SK1LZ-WQm-OMg` | 2 | 13.3 | 1 | CC BY | g4G-VXhJTFI, rfJsr1bpW_k |
| Hai Lúa học Business Analysis | `yt:UC1rB3PDZcRRzvrZundCWhQQ` | 2 | 11.7 | 1 | CC BY | UAaOkXU2M1I, uHOH14yTv1Q |
| 5S Test | `yt:UCoe-TdgyAI7PmkR_O-D9kWw` | 2 | 10.6 | 1 | CC BY | -N9SQePyOGo, VJHy4a4IBQE |
| ThuanCapital Crypto Finance | `yt:UCXn7qe0dPhZeVVlmvX5k-mA` | 1 | 10.0 | 1 | CC BY | c6wmQMVN7rE |
| Nguyễn Tất Quý | `yt:UCtByow-bA6q8N-uneAXTUdw` | 1 | 10.0 | 1 | CC BY | rHxwoMRMimo |
| Quang Huy Chứng Khoán | `yt:UCJOg9aOCqh1RttTW5QhYfvg` | 1 | 9.9 | 1 | CC BY | cEx45C5KI00 |
| Trạm Nông Nghiệp | `yt:UCvc-cgCHrgXUwl9zQlWF8cw` | 1 | 8.1 | 1 | CC BY | N-jc0M1gpHk |
| Tin Tran - Life Journey | `yt:UCQmdlB5xmBkVV3MRR_lecgw` | 1 | 6.3 | 1 | CC BY | 67DNx5hs0eQ |
| Chop TRAN | `yt:UCLF0NVcAmPy8QqK0UiOO7kg` | 2 | 6.2 | 0 | CC BY | Rj0T4bPRGFM, uynzWvUWl_k |
| Quỳnh Vũ Đỗ | `yt:UCRIGC-QXFB2S9fJChISTNGw` | 1 | 5.5 | 1 | CC BY | C45JiVSQdBc |
| miền quê Đông Bắc | `yt:UCVwzay_LRmuReBrPmv_nc-g` | 1 | 5.0 | 0 | CC BY | 72KNzY_b0YQ |
| learning and entertainment | `yt:UCQB09qtqrhgdiFeF4Cvoeug` | 2 | 3.4 | 0 | CC BY | RKvqDqudkTI, lCkslY5J9Iw |
| Phân bón Silic Tân Phát | `yt:UCCk0RCIt6MYoe1mvH8eMfQA` | 1 | 3.1 | 0 | CC BY | 5HMZp_nW1uo |
| Tiki Developers | `yt:UCM1pfRas6M31zRWvCOGvedQ` | 1 | 3.1 | 0 | CC BY | OYbYxw8mc0c |
| Tuấn Tú Đặng | `yt:UCiSnYGroWH19TWMFY8YPJQg` | 1 | 3.0 | 0 | CC BY | mM_LL80tqw4 |
| vu nguyen | `yt:UCUBA_YV4QJBu6OtB76_f4vg` | 2 | 2.9 | 0 | CC BY | lodYVUVuFbc, pyo0ucnRxCc |
| Khanh Nph | `yt:UCTmZFAeX_QgOAFnjIC701yw` | 1 | 2.0 | 0 | CC BY | vox3FjNYCiQ |
| Dương Trần Văn | `yt:UCPxfo0kptxRIENYyueStTsg` | 1 | 2.0 | 0 | CC BY | UWN3grdS4Ww |
| Vinh Nguyen Thi Cuộc Sống Mỹ | `yt:UCZxyX1b-nMtHytF2mvnWo-g` | 1 | 2.0 | 0 | CC BY | t-jL80ZFQWc |
| Nguyễn Văn Phú Thiện | `yt:UCDTSOlc2-FRaiWkA-YvJd2A` | 1 | 1.7 | 0 | CC BY | YZAMFGt_324 |
| Thích Sửa Chữa Channel | `yt:UCuNN4ureZKGw91HNHyRCiLQ` | 1 | 1.1 | 0 | CC BY | APJ4aZ4qBbE |
| **tổng** | **22 kênh** | **29** | **138.6 (2,31 h)** | **11** | | |

**Lô 2a — không CC — theo ngoại lệ P0 13/11** (`NGOAI_LE_GIAY_PHEP_1311.md`; mỗi bản ghi `meta.license = "youtube_standard"`, `meta.giay_phep_ngoai_le = "P0_1311"`; 53 kênh chọn tay ở `chon/kenh_lo2kcc.tsv`, ưu tiên giọng vùng miền):

| kênh | person | tệp | phút | tệp ≥ 5 phút | giấy phép | video |
|---|---|---|---|---|---|---|
| Vui Lên | `yt:UCNmP8evUapKVCNvjg0WtTUw` | 2 | 19.3 | 2 | youtube_standard (P0_1311) | OzgeWWF0vAI, pCb6ucnYrxM |
| Luận Sách (**tam_loai**, nghi giọng máy) | `yt:UCqaZQy8Eh5vhgMkj9KZRaew` | 2 | 15.4 | 2 | youtube_standard (P0_1311) | 3W3jnc7FqwM, e4Ax19pbGxU |
| Trung Nguyễn | `yt:UCoDhozgrPX3Z2ZUyeTHaKVQ` | 2 | 12.5 | 2 | youtube_standard (P0_1311) | etJz8Snqwio, vG2_ht7Z7j8 |
| Sunhuyn | `yt:UChgJvk6wONf-Kbsso7BRM3Q` | 1 | 10.0 | 1 | youtube_standard (P0_1311) | 6L6n0ZO8aag |
| Đặng Thu Hà (Nghệ An) | `yt:UCg2xiWW8qp8vK2CJthyLPKw` | 1 | 7.8 | 1 | youtube_standard (P0_1311) | Xnl9KoBth-s |
| Điện người xứ Nghệ | `yt:UCZ2UmmJpa5bJiM8WzvWYAXQ` | 1 | 5.5 | 1 | youtube_standard (P0_1311) | 5pijiLDTQks |
| Minh Hodler | `yt:UCfPEFCHmpq0qVRTf-7T0eKw` | 1 | 4.9 | 0 | youtube_standard (P0_1311) | Q6iClNjznYk |
| Thầy Duy Khởi Nghiệp | `yt:UCadEKLP0N5scgdWIlyqrjDA` | 2 | 4.6 | 0 | youtube_standard (P0_1311) | 0qsyW7GDvXY, XvOnLHDIG2Y |
| The Present Writer | `yt:UCRzBCxZnz7b69_9qTFp4OEA` | 1 | 3.9 | 0 | youtube_standard (P0_1311) | B4I1jscxfSg |
| Bong trang AG (nông dân miền Tây) | `yt:UC6IWemXiDf0IUU7UX21LWyA` | 1 | 2.8 | 0 | youtube_standard (P0_1311) | vuAJDBs_XcU |
| Huỳnh Nhất Linh | `yt:UCMqbUzPG8YiH64oRfuna6lQ` | 2 | 2.4 | 0 | youtube_standard (P0_1311) | 8dS71DQIwWo, hHeaMJpNJtA |
| Duy Thanh Nguyen | `yt:UCUuXPlozzyzcC0PHjLh6YaA` | 1 | 2.2 | 0 | youtube_standard (P0_1311) | Pu_Fx9SWZ_M |
| Bình Định Dấu Yêu | `yt:UCW_B4689_VYrz1PtgSzB72Q` | 1 | 1.9 | 0 | youtube_standard (P0_1311) | FQmyNWsBNO8 |
| Chu Công Ước | `yt:UCCq2I8AE8U0Po94-9Z5oGcg` | 1 | 1.2 | 0 | youtube_standard (P0_1311) | szzytFVm_98 |
| **tổng lô 2a** | **14 kênh** | **19** | **94.4 (1,57 h)** | **9** | | |

Link: `https://www.youtube.com/watch?v=<video>`; giấy phép, ngày cào, tiêu đề từng tệp nằm trong `hosts.jsonl` và `meta/giay_phep.jsonl`.

**Lô 2c — không CC — theo ngoại lệ P0 13/11** (34 kênh chọn tay ở `chon/kenh_lo2c_kcc.tsv`: podcast một người, livestream, kỹ sư / lập trình viên, giọng miền Tây / Quảng Nam):

| kênh | person | tệp | phút | tệp ≥ 5 phút | giấy phép | video |
|---|---|---|---|---|---|---|
| Đi Làm Có Gì? | `yt:UCqPvSSfVN00BX-9Fp6zUAeg` | 2 | 19.9 | 2 | youtube_standard (P0_1311) | lMeBZB1SoZY, sZowD4eg_aA |
| Mọt Công Nghệ | `yt:UC91zSg_iPgJZZL6KB91BewQ` | 2 | 14.1 | 1 | youtube_standard (P0_1311) | LK7zzkojcRM, bjCNmVlVUJE |
| TrungQuanDev | `yt:UCult29299HdljjfqJcok3Bg` | 1 | 8.0 | 1 | youtube_standard (P0_1311) | 0lhtSgkK8SA |
| Hoàng Anh Miền Tây | `yt:UCGGK-aKJCWwE94w0ZqoZRmg` | 1 | 5.6 | 1 | youtube_standard (P0_1311) | MhjlseljqHs |
| Tâm Vlog (Bến Tre) | `yt:UCRLzoa28STFAMh_9x7QWHAA` | 1 | 4.7 | 0 | youtube_standard (P0_1311) | rr5l3TsvROo |
| TAKAKI (kỹ sư ở Nhật) | `yt:UCHYI1PtkrmrXhfL7as7ri1w` | 2 | 4.1 | 0 | youtube_standard (P0_1311) | fQAymbTyIig, te6_v1-1av0 |
| Tân Minh Trí | `yt:UC5ehKynmG9iFLfyU4rXs7zw` | 1 | 3.1 | 0 | youtube_standard (P0_1311) | 4MQh6-ZJGqI |
| Pham Chailu (giọng Quảng Nam) | `yt:UCXmLblM8HoKVcZZ7mKYZFWg` | 1 | 2.1 | 0 | youtube_standard (P0_1311) | IqtubSuVLBc |
| Monsieur Tuna Stream | `yt:UCYwuQHp_3lXUPUiEfztorxQ` | 1 | 2.1 | 0 | youtube_standard (P0_1311) | F_GyLsoiFVk |
| Cosmic Writer | `yt:UCmEUDKM2yNeZ3hauTUkisAw` | 1 | 1.8 | 0 | youtube_standard (P0_1311) | nhvg2DC2osY |
| Kiều Thơ Mellow (Bến Tre) | `yt:UCAEfmlcMQ4Iw1hbxgQ4sASA` | 1 | 1.8 | 0 | youtube_standard (P0_1311) | slAPKuIhS1Y |
| **tổng lô 2c** | **11 kênh** | **14** | **67.2 (1,12 h)** | **5** | | |

**Lô 2b — CC BY** (90 kênh chọn tay ở `chon/kenh_lo2.tsv`, kiểm giấy phép từng video):

| kênh | person | tệp | phút | tệp ≥ 5 phút | giấy phép | video |
|---|---|---|---|---|---|---|
| Uông Thắng | `yt:UCUkWKCaXsBuwvN-6GZQ3fuw` | 2 | 18.5 | 2 | CC BY | 5ghogLAfDLk, sAZ28s7MmtI |
| Đỗ Hoà (Đỗ Hoà CEO) | `yt:UCFgrw-X3P-7ru--BBTbXRXw` | 2 | 17.6 | 2 | CC BY | UW_JP4my9tQ, fc-R7hhJ2J8 |
| IT NETWORK | `yt:UCSiLNgyu_6H9n92fyIdiclA` | 2 | 14.1 | 2 | CC BY | OUqFc1PbHbM, _VWqHcg1vkU |
| in hoang | `yt:UClZUaAuJMj0UKa2lccoeTmQ` | 2 | 13.3 | 2 | CC BY | _Nftg5j8Uww, y0XoptcWo54 |
| Phước Hà Vĩnh | `yt:UCqTNOqHEuojNFe1kYbTfdSA` | 2 | 13.0 | 2 | CC BY | 4Ty2mejBiM8, DU-SRsV4Qf0 |
| Vũ Văn Viêt | `yt:UCQOqYPwabZxzIiVanaBJgew` | 2 | 11.4 | 1 | CC BY | CnphTDCpPK8, bL_fLziI53w |
| Hướng dẫn … MISA SME.NET 2015 | `yt:UCT0c9zjSRvy7ahZzN4BpoJg` | 1 | 10.0 | 1 | CC BY | cwE3xaChEVA |
| Quan Ngo | `yt:UCPXcCzV_gfUy85GxJc8ZB6Q` | 1 | 10.0 | 1 | CC BY | etw0-XrZPQA |
| Phạm Minh Hoàng | `yt:UCrEwxeufNPCAoTTsBh42oDg` | 1 | 10.0 | 1 | CC BY | js21TyZLSPs |
| PNVT-Phuong Nga | `yt:UCL5iOsW4A7bT9DdcE8GLvaQ` | 2 | 9.9 | 1 | CC BY | XGJtM2PDl5I, xnFLcfJ3CsQ |
| Lê Thành Tấn | `yt:UCx1Gkaqh6EC9QgudvQX9u8g` | 1 | 8.5 | 1 | CC BY | 9F_qjR2hDWY |
| Phạm Thanh Bình | `yt:UCzmczc5f-qK_JOmLdXSou0g` | 1 | 8.2 | 1 | CC BY | hNTtjzve9Zs |
| Hùng Trần Minh | `yt:UCuuAhz4bjsYgA0_6Aqaqa3Q` | 1 | 7.9 | 1 | CC BY | CDQEyS4Nk4U |
| manh vlogs | `yt:UCsoxr1BqTb-htTol3DIJGhg` | 2 | 6.6 | 0 | CC BY | 2joCGTJQ8Do, GXgwajQGg0A |
| Trại Dúi Xuyên Việt | `yt:UCn1KLCtRVbtb_Tai9zSA1NA` | 1 | 6.4 | 1 | CC BY | 64NU8TDc57E |
| Chuyện tiền nong | `yt:UC0OFjIIfz0QeP0WTrTbjTzw` | 1 | 5.5 | 1 | CC BY | ch4G79nRQ4U |
| Phạm Quang Trường | `yt:UC28sapkFH8yxJpcr-fz0aJg` | 1 | 4.8 | 0 | CC BY | 57yWpG73f_U |
| Anh Chung Nguyễn (CAYSUADOVN) | `yt:UCWmF3wJx-aK1wr4Q_wvMj1w` | 1 | 4.6 | 0 | CC BY | aijrOHX7bTA |
| Hoàng Thành | `yt:UC4KFXWa28iP_8JglfARsYPg` | 1 | 4.0 | 0 | CC BY | IStrt8F9MiY |
| Dr. Bách Endocrinologist | `yt:UCrQyoPu42C7kryaZCMg1P-g` | 1 | 3.8 | 0 | CC BY | HABrgyW7rGI |
| Your Lawyer - Your Partner | `yt:UCgBZ1ccefKcre6GZnO9x_sA` | 1 | 1.9 | 0 | CC BY | oa8gkyn8aQc |
| Xuan Phan | `yt:UCnU9Fry-cpLIL5qF6MTfPTA` | 1 | 1.5 | 0 | CC BY | OLLVLmxcZU8 |
| DC11edu | `yt:UCP_iGaJqXeHcNhLFxcHu3Yw` | 1 | 1.5 | 0 | CC BY | Ysxr_VvyHtU |
| Thợ máy Miền tây | `yt:UC-vKiUbV-rIRbRbwAwqOjzw` | 1 | 1.3 | 0 | CC BY | BqlGAQoA7yE |
| Thế Phong Fishing | `yt:UC59NDEQzG7kVvSPH7vZq2Sw` | 1 | 1.2 | 0 | CC BY | bQk6aSZd2IY |
| **tổng lô 2b** | **25 kênh** | **33** | **195.5 (3,26 h)** | **20** | | |

(Quan Ngo: gate cũ 24/10 ghi «license_not_cc 26/30»; lần này video `etw0-XrZPQA` mang CC BY khi kiểm 13/11.)

**Tách CC / không CC:** `hosts.jsonl` 95 tệp = **62 CC BY + 33 không CC**; manifest 376 bản ghi = **244 CC + 132 không CC — theo ngoại lệ P0 13/11**.

**Nguồn đã thử và bỏ:** archive.org (7 465 mục tiếng Việt gắn CC, 2 329 mục CC BY / BY-SA / CC0): gần hết là sách nói (nghi giọng máy), nhạc, phim, đài truyền hình, tôn giáo; giấy phép do người tải tự khai trên nội dung có bản quyền → không dùng.

## 2. Các bước lọc lô 1 (số video)

| bước | vào | ra | bị loại (lý do) |
|---|---|---|---|
| cổng giấy phép từng video (`giay_phep.py`) | 285 | 279 | 3 từ khoá loại trừ, 3 không lấy được metadata |
| chọn ≤ 2 video / kênh, ≤ 60 phút | 279 | 146 | (để lô sau) |
| tải (`tai.py`) | 146 | 141 | 5 không qua cổng (danh sách chọn lấy từ kết quả tìm, cổng chặn lại) |
| lọc bản gốc sạch (`loc.py`, bộ lọc P2) | 141 | 31 | lý do đầu tiên: **quá nhiều vết cắt (> 4 / giờ) 80**, ít lời 13, cắt đỉnh 11, không còn khúc ≥ 60 s 4, nhạc nền 1, mức 1 |
| cắt khúc liền mạch ≥ 60 s (`cat.py`) | 31 | 30 | 1 khúc dài nhất < 60 s |
| ASR + LID p(vi) ≥ 0,9 (`hosts.py`) | 30 | 29 | 1 LID 0,844 (`mpIpjPGzDso`) |
| sinh chỗ sửa (`sinh_tep_dai_cao.py`) | 29 | 28 | 1 tệp 66 s quá ít ranh giới từ (37 từ) |

**Lô 2a (không CC):** cổng 105 → 97 (6 kênh > 1 triệu theo dõi, 1 từ khoá, 1 không lấy được metadata); lọc 95 → 20 (vết cắt 49, cắt đỉnh 21, ít lời 4, nhạc giữa tệp 1); cắt 20; LID 20 → 19 (`ICHBwQlOFx8` Hà Khuất, p(vi) 0,66 / p(en) 0,32: trộn tiếng Anh).

**Lô 2b (CC):** cổng 174 → 160 (6 từ khoá, 4 không CC, 4 không lấy được metadata); lọc 156 → 37 (vết cắt 81, ít lời 16, cắt đỉnh 15, không còn khúc ≥ 60 s 4, mức 3); cắt 36; LID 36 → 33 (2 video kênh Laptop Sinh Viên nói tiếng Anh, 1 video Tuấn Hiệp TV p(vi) 0,19).

**Lô 2c (không CC):** cổng 62 → 60 (2 kênh > 1 triệu theo dõi); tải 59; lọc 59 → 14 (vết cắt 38, không còn khúc ≥ 60 s 4, ít lời 2, cắt đỉnh 1); cắt 14; LID 14 → 14.

Mọi video bị loại có dòng trong `data/scrape/cao_vi_dai/loai.tsv` (bước + lý do). Không xoá tệp nào. 22 / 31 video qua lọc ở chế độ `clean` (0 vết cắt), 9 ở `split` (1–4 vết / giờ, khúc lấy tránh ±1 s quanh vết). Đọc: YouTube đa số **đã biên tập** (cắt nhảy), nên tỉ lệ qua lọc thấp (22 %) và khúc ≥ 5 phút hiếm (11 / 29).

## 3. Đếm theo ô (bộ `p4_cao_vi_dai`, 4 lô)

376 bản ghi = 282 tệp sửa (3 chỗ sửa / tệp → 846 chỗ sửa dương) + 94 tệp thật (8,24 h), **71 người (kênh)**. **CC 244 bản ghi / không CC (P0_1311) 132 bản ghi.** Cột «dùng được» = bỏ 117 bản ghi `tam_loai` (§5).

| thao tác | ô | tệp / người (tất cả) | tệp / người (dùng được) | ĐẠT (≥ 10 tệp, ≥ 5 người) |
|---|---|---|---|---|
| ghép chèn | 1–10 phút | 94 / 71 | 66 / 52 | ĐẠT |
| ghép chèn | 1–5 phút | 48 / 41 | 34 / 28 | ĐẠT |
| ghép chèn | ≥ 5 phút | 46 / 36 | 32 / 27 | ĐẠT |
| ghép chèn | ≥ 5 phút **và** chỗ sửa cách đầu > 5 phút | 45 / 35 | 31 / 26 | ĐẠT |
| ghép thay | 1–10 phút | 94 / 71 | 69 / 55 | ĐẠT |
| ghép thay | 1–5 phút | 48 / 41 | 38 / 32 | ĐẠT |
| ghép thay | ≥ 5 phút | 46 / 36 | 31 / 27 | ĐẠT |
| ghép thay | ≥ 5 phút **và** cách đầu > 5 phút | 45 / 35 | 30 / 26 | ĐẠT |
| xoá lời | 1–10 phút | 94 / 71 | 52 / 42 | ĐẠT |
| xoá lời | 1–5 phút | 48 / 42 | 27 / 24 | ĐẠT |
| xoá lời | ≥ 5 phút | 45 / 35 | 24 / 21 | ĐẠT |
| xoá lời | ≥ 5 phút **và** cách đầu > 5 phút | 45 / 35 | 24 / 21 | ĐẠT |
| tệp thật (vu oan) | 1–10 phút | 94 / 71 | 72 / 57 | ĐẠT |
| tệp thật (vu oan) | 1–5 phút | 49 / 42 | 40 / 34 | ĐẠT |
| tệp thật (vu oan) | ≥ 5 phút | 45 / 35 | 32 / 27 | ĐẠT |
| mỗi thao tác | vị trí đầu / giữa / cuối | 94 / 94 / 94 | — | ĐẠT |

(1 tệp xoá rơi xuống < 60 s sau khi xoá: nguồn 60,x s.)

Chỗ sửa dương — tất cả / dùng được: xoá **282 / 156** (cách đầu > 5 phút 51 / 28), ghép thay 282 / 207 (54 / 36), ghép chèn 282 / 198 (56 / 39). **A4-vi (≥ 100 dương mỗi thao tác trên tệp dài): ĐẠT cho cả 3 thao tác, kể cả sau khi bỏ cờ.**

## 4. Kiểm máy

- `python -m v6.data.kiem_bo data_labels/v6/p4_cao_vi_dai/manifest.json --moi` → **ĐẠT** (376 bản ghi, 0 lỗi, 0 cảnh báo; «cờ đặc biệt: tam_loai 117»).
- `python -m v6.data.lockbox check data_labels/v6/p4_cao_vi_dai/manifest.json` → **`ok: true`**. Không bản ghi nào mang `meta.lockbox`.
- Kiểm bằng mã: 282 / 282 tệp sửa trùng từng mẫu với tệp thật trước chỗ sửa đầu và ở 1 s cuối; `selftest` của bộ sinh (mốc trên tệp ra khớp tệp gốc sau khi dịch) đạt.

## 5. Nghe tay → thay tạm bằng máy + Claude nhìn phổ (chưa có người nghe)

- Danh sách cho người nghe giữ nguyên: `data_labels/v6/p4_cao_vi_dai/nghe_tay.tsv` (24 tệp, 6 / loại).
- **Kiểm máy thay nghe tay (chưa nghe tay người)** — toàn bộ 282 tệp sửa + 94 tệp thật (chi tiết trong thẻ bộ): ASR PhoWhisper-small ±3 s quanh chỗ sửa; tệp trượt (≥ 2 / 3 chỗ sửa giống bản gốc hơn bản dự kiến): ghép chèn 10 / 94, ghép thay 5 / 94, xoá 27 / 94 (phép thử yếu với xoá ngắn). WER(obs, dự kiến) 0,31 so với WER(obs, gốc) 0,52–0,56 cho ghép, 0,37 cho xoá. Tệp thật: 8 còn vết cắt, 10 có ECAPA ≥ 2 cụm (cụm chính < 0,6); bộ lọc nhạc P2 báo 0 tệp nhạc > 5 % nhưng nhìn phổ thấy 5 nguồn nghi nhạc nền → bộ lọc nhạc bỏ sót.
- **Kiểm bằng Claude (ASR + phổ, P0 cho phép 13/11)** — 24 tệp `nghe_tay.tsv` + 3 bản ghi Luận Sách (lô 1 + 2a + 2c; hình `kiem_pho/`, phán xét `kiem_pho_ket_qua.tsv`, gộp `kiem_tong.tsv`): **đúng nhãn 16, nghi 11, sai 0** (sai 0 / 27; nghi 41 %, bỏ Luận Sách 6 / 22 = 27 %). Mọi chỗ sửa nằm đúng mốc; «nghi» chủ yếu vì nguồn có nhạc / hát nền hoặc nhiều người. Lô 2b chưa có hình (chỉ kiểm máy).
- **Gắn cờ (không xoá):** 117 / 376 bản ghi `tam_loai` (asr_truot 42, nghi_nhieu_nguoi_ecapa 25, con_vet_cat 25, nghi_nhac_nen_pho 18, nghi_giong_may_chua_nghe 7); danh sách `data/scrape/cao_vi_dai/chon/tam_loai.tsv`, áp bằng `gan_co.py`. Còn dùng được **259 bản ghi, 57 người**; mọi ô vẫn ĐẠT (§3).
- Luận Sách: chỉ số đo (F0, nhịp, khoảng lặng, ECAPA) ở thẻ bộ; không kết luận giọng máy, giữ cờ chờ người nghe.

### 5b. Bổ sung 13/11 tối (sau báo cáo đầu)

- **Đo nhạc nền bằng AST AudioSet** (`nhac.py`): p(Music) trung bình theo cửa sổ 10 s, ngưỡng 0,1 (hiệu chuẩn trên nguồn đã nhìn phổ: nghi nhạc 0,20–0,56, sạch ≤ 0,04). 19 / 98 khúc là nhạc nền. Trong đó 3 nguồn Claude nhìn phổ tưởng là «sạch» → **nhìn phổ bỏ sót nhạc nền**, AST tin hơn. Nguồn cũ được gắn cờ `nghi_nhac_nen_ast`; từ lô 3, nguồn có nhạc không được dùng để sinh.
- **Khử ồn mạnh** (nhãn đúng có thể là 02): gắn cờ 5 nguồn > 800 đoạn lặng số 0 / giờ + 1 nguồn nhìn phổ thấy nén / khử ồn mạnh.
- **Nhìn phổ lô 2b** (24 tệp, `nghe_tay_lo2b.tsv`): đúng 9, nghi 14, sai 1. Tệp «sai» bị xếp theo luật gộp ASR 3 / 3 + nhìn không rõ, trên nguồn vang xa mic, nhiều khả năng do ASR hỏng. Tổng 51 tệp đã nhìn: đúng 25, nghi 25, sai 1.
- **Sau mọi cờ:** 184 / 376 bản ghi `tam_loai` → **còn 192 bản ghi = 54 nguồn, 43 người**. Ô ≥ 5 phút dùng được: ghép chèn 24 / 20, ghép thay 24 / 21, xoá 18 / 15, tệp thật 24 / 20 → vẫn ĐẠT. Chỗ sửa dùng được: xoá 111, thay 156, chèn 147.
- **Mục tiêu mới** của điều phối: ≥ 150 nguồn và ≥ 100 người dùng được; ô xoá ≥ 5 phút ≥ 50 tệp. Hiện **chưa đạt** (54 / 43 / 18). Điều phối báo 13/11 ~20:00 «mọi ô P4 đã đạt», yêu cầu dừng trước 21:00, không tìm / tải thêm.

## 6. Việc còn dở (CHƯA LÀM, chốt 13/11 21:00)

0. **Lô 3** (thêm video ở 77 kênh đã qua lọc): đã cổng 289 → 275 qua, đã tải ~273 tệp vào `raw/` (`chon/video_lo3.txt`, `meta/lo3.log`). 275 tệp `raw/`; bộ lọc vết cắt `loc.py` đã chạy 193 / 275 (74 qua: tỉ lệ 38 %, cao hơn các lô trước vì kênh đã từng qua lọc), **dừng lúc 20:38** theo lệnh chốt; 82 tệp chưa lọc, `cat.py` chưa chạy. **Chưa** chạy ASR, đo nhạc AST, `hosts.py`, sinh chỗ sửa, kiểm máy → **chưa có trong `hosts.jsonl` và manifest**. Muốn dùng thì chạy tiếp: job ASR + `nhac.py` → `hosts.py` → `sinh_tep_dai_cao` (tự bỏ nguồn có nhạc / chưa đo) → `gan_co.py` → job `kiem_may.py` → `kiem_bo` / `lockbox`.
0b. **Lô 4** (132 kênh không CC mới, `chon/kenh_lo4_kcc.tsv`, `chon/video_lo4.txt`): chỉ mới chọn kênh, **chưa tải**; đã huỷ theo lệnh dừng.
0c. Mục tiêu điều phối giao thêm (≥ 150 nguồn, ≥ 100 người dùng được; ô xoá ≥ 5 phút ≥ 50 tệp): **chưa đạt** (54 / 43 / 18).


1. **Người nghe thật** 24 tệp `nghe_tay.tsv` (+ 1 tệp Luận Sách) — kiểm máy / nhìn phổ không thay được; cờ `asr_truot` có thể oan (ASR ồn trên đoạn 6 s, nhất là xoá ngắn), cờ `con_vet_cat` loại d_click có thể là tiếng chuột.
2. **Bộ lọc nhạc nền** của chuỗi P2 bỏ sót nhạc lót → đã thêm bộ đo AST AudioSet (§5b) và gắn cờ lại mọi nguồn; bộ đo chạy sau bước cắt khúc (chưa dùng để chọn khúc không nhạc trước khi cắt).
3. Mở rộng tiếp: xem mục 0 / 0b (lô 3 đã tải, lô 4 đã chọn kênh); còn ~2 300 kênh không CC chưa xét trong `meta/kenh_ung_vien.tsv`. Tỉ lệ qua lọc vết cắt chỉ ~21–24 %, sau mọi cờ còn ~57 % nguồn → nên ưu tiên livestream / bài giảng quay một mạch.
4. `so_nguoi_noi` trong manifest là ước lượng MFCC của bộ lọc P2 (khác số ECAPA ở `kiem_may.jsonl`); `thiet_bi` / `ung_dung` không rõ.
5. Không có công cụ giữ kín trong bộ này (§1.1 cần ≥ 1 công cụ giữ kín / thao tác — để Long quyết, ví dụ coi `noi = khop_dang_song` là phần giữ kín).
6. Không phát tán âm thanh (nhất là 132 bản ghi không CC). Nếu P0 rút ngoại lệ: tách mọi bản ghi `meta.giay_phep_ngoai_le = "P0_1311"`.
