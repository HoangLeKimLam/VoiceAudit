# Báo cáo lane P4 — 12/12/2026: cách giải quyết, dữ liệu, gán nhãn, phương pháp (gói `p4_ghep_xoa_v1` 1.2.0 + W45)

Người làm: Long (P4). Kho: nhánh `lane/p4`. Báo cáo này thay `BAO_CAO_3011.md`; phần số liệu cũ vẫn đúng với bản 1.1.0.

**Phạm vi của lane P4:** phát hiện và định vị hai loại sửa trên lời người thật:
- **ghép** (`03_ghep_giong_that`, `op = ghep_thay | ghep_chen`): chèn hoặc thay một đoạn lời thật lấy từ chỗ khác;
- **xoá** (`03_ghep_giong_that`, `op = xoa_loi`, `sub = cat_bo`): cắt bỏ một đoạn lời rồi nối hai phía lại.

**Đầu ra:** hai cột điểm theo khung 20 ms, `ghep` (T,) và `xoa` (T,), theo hợp đồng H3. Hệ thống P0 giải mã hai cột thành dòng (thời điểm bắt đầu, kết thúc, loại).

**Đi kèm commit này, không nằm trong git:**

| tệp | nội dung |
|---|---|
| `p4_checkpoints_1212.zip` | Trọng số gói 1.2.0 + W45, trọng số gói cũ còn dùng lại, OOF 3 nền (§8). |
| `p4_data_dung_1212.zip` (8,9 GB) | Chỉ dữ liệu ngoài P4 tự cào / tự tải mà **mô hình trong gói thực sự học**, cộng vài bộ nhỏ đo chỉ tiêu ngoài đời; chỉ phần CC / CC0 (§2.5). Không có dữ liệu P0 giao, không có kho HF P0 giao. |
| `p4_data_khongcc_1212.zip` (3,2 GB) | Phần YouTube không CC theo ngoại lệ P0 13/11 mà `bg` đã học. **Chỉ nội bộ, không phát tán.** |

---

## 1. Cách giải quyết sơ bộ

### 1.1. Ý tưởng chung
Một chỗ ghép hay xoá để lại **vết gián đoạn** ở mối nối. Vết có hai dạng:
- **vết âm học:** đổi phổ, đổi nền, đổi vang, đổi pha;
- **vết lưới codec:** nếu bản gốc từng qua MP3 / AAC, lưới khung MDCT bị lệch pha ở chỗ cắt.

P4 dò cả hai dạng rồi gộp lại. Mọi mô hình học trên dữ liệu **tự sửa bằng mã**, nên nhãn biết chắc. Đánh giá bằng OOF 5 fold chia theo người nói, trên thước `v6/natural/req_check` của P0.

### 1.2. Kiến trúc (mỗi tầng chỉ thêm thông tin quanh các mô hình đã đóng băng)

```
wav 16 kHz ─┬─ Nền P0: XLS-R 12 tầng → FT-4v (LoRA r16) + verify HGB (44 đặc trưng hai phía)
            │
            ├─ CỘT GHÉP: đỉnh của FT-4v → gộp muộn tại đỉnh:
            │     Zipformer-vi TR × 3 seed (có mẫu âm «tiếng động đột ngột»)
            │   + whisper-small (vi) / W (en)
            │   + LoRA w2v-BERT 2.0 tầng 13–18 (đoạn 3 s quanh đỉnh; học có tăng cường vang / ồn / codec)
            │   + [W45] đầu ghép dày G6 → MK1 dời mép dòng ghép;
            │   + MEPD: đầu nhỏ đoán «mép kia» của dòng ghép
            │
            ├─ CỘT XOÁ: TB z của 3 đầu xoá (a2z, x1x, x1g trên XLS-R / Zipformer)
            │   + TB logit 3 seed LoRA w2v-BERT 2.0 (đoạn 6 s quanh đỉnh; âm khó: bản rút lặng lành tính,
            │     hội thoại ngoài miền)
            │
            ├─ LƯỚI CODEC (tính toán tín hiệu, không học):
            │     MULCQG: tại đỉnh xoá, đo đổi pha lưới MDCT của 4 giả thuyết codec
            │       (MP3 khối 576, AAC 1024, 44,1 / 48 kHz); vượt p99 tệp thật thì cộng vào logit
            │     LEN (vi LEN7V-R1, en LEN2): Viterbi tìm điểm lưới bị đổi trên cả tệp, thêm dòng SAU giải mã
            │
            └─ GIẢI MÃ A2X + A1R: ngưỡng phân vị trên tệp thật theo fold (ngân sách 0,5 % / kênh),
                  tách dòng xoá, A1R = HGB chọn mép trong khoảng 24 đề cử (dự đoán IoU)
```

### 1.3. Luật làm việc của lane
- **Cổng đặt trước khi có số.** Mỗi hướng ghi cổng nhận vào nhật ký (`CONTEXT.md`, không vào git) hoặc `lanes/P4/moi_*/BAO_*.md` **trước** khi chạy. Cổng không đổi sau khi đã thấy số.
- **Cổng chung G1–G4:**
  - G1: tệp thật bị báo ≤ nền + 1;
  - G2: chỉ tiêu nhắm tới tăng ≥ 0,010;
  - G3, G4: các chỉ tiêu khác không tụt quá 0,005.
- **Bộ thực tế** (24 bộ, chỉ chấm, không học): không bộ nào thêm quá 1 tệp thật bị báo, không ô bắt nào tụt quá 1 tệp.
- **Không học trên tập chỉ dùng để đánh giá**: bộ thực tế, lockbox, VSS, các bộ điều kiện kênh, bộ sửa tay, bộ xác nhận ngoài. Không viết luật từ việc soi tập test.

---

## 2. Quy trình làm dữ liệu, nhãn đánh giá lấy từ đâu, nguồn cào

### 2.1. Ba lớp dữ liệu

| lớp | dùng để | lấy từ |
|---|---|---|
| **Dev chung** `natvi` / `naten` | học + OOF 5 fold; **thước chỉ tiêu chính** | **P0 giao** (bộ sinh của nhóm; bản gốc vi: celeb, vox, vss, vsasv; en: voxp, edacc, ami). Không nằm trong zip |
| **Bộ học P4** `p4_hoc_*`, `p4_dd_*`, `p4_cao_*` | học thêm: mẫu dương đa dạng, âm khó, điều kiện ngoài đời | P4 tự sinh trên natvi / naten hoặc trên bản gốc P4 tự cào (§2.4) |
| **Bộ thực tế** (24 bộ, CHỈ CHẤM) | đo ngoài đời: kênh app, tệp dài, sửa tay, vu oan tệp thật ngoài | P4 tự dựng (§2.3) |

**Fold:** `person_fold = crc32(meta.person) % 5`. Một người nói, một nhóm kênh hoặc một video chỉ nằm trong một fold. Bản gốc VSS ở dev chung nằm trọn fold 0. Thước chính bỏ VSS (dòng (b)).

### 2.2. Nhãn đánh giá lấy từ đâu
Nhãn luôn đến từ **cách tạo ra tệp**, không đến từ việc nghe rồi đoán (`PHU_DU_LIEU_5_LANE.md` §2.2):

| loại nhãn | áp cho bộ | ý nghĩa |
|---|---|---|
| **Loại 1: tự sửa bằng mã** | natvi / naten (mã P0), mọi bộ `p4_*` có thao tác | Chính bước sửa ghi ra dòng `edits`: `level2`, `op`, `sub`, `start`, `end`, `joint` (với xoá), `donor_file` (với ghép), công cụ, tham số. Không gõ nhãn tay |
| **Lai loại 1–2** | `p4_suatay_claude` (153 ca) | Chỗ sửa chọn theo nghĩa, dựa trên lời ASR (VietASR / whisper-small); cắt bằng mã theo thao tác Audacity; mốc xuất thẳng ra nhãn. **Không phải người ngoài nhóm** |
| **Loại 3: «01 có khả năng»** | bản gốc tự cào (YouTube, FOSDEM, YODAS2) | Không chắc bản đó chưa từng bị biên tập. Chỉ dùng làm bản gốc để sửa, hoặc để đo vu oan |
| **Loại 5: kho nghiên cứu** | CV17, FPT FOSD, VLSP2020, DataHive, ICSI, VOiCES, AMI | Bản gốc tính là 01, ghi giấy phép của kho |

**Bộ thực tế (chỉ chấm), nhãn và nguồn:**

| bộ | đo gì | nguồn bản gốc |
|---|---|---|
| `p4_dieukien`, `_kenh`, `_loc`, `p4_tachkenh` | nhóm điều kiện kênh: sửa rồi mới qua app gọi, VoLTE, Zalo, WhatsApp, AMR-WB, vang, ồn | natvi / naten; điều kiện áp **sau** khi sửa (pyroomacoustics, MUSAN, ffmpeg, `v6.phone.channels`). Mốc giữ nguyên |
| `p4_tepdai_dev_vi/en` | chỗ sửa ngắn trong tệp dài 1–10 phút | YouTube CC BY tự cào (`hosts_long_vi_p4`), `hosts_long_en`; cắt tại ranh giới từ ASR |
| `p4_suatay_claude`, `p4_suatay_mophong`, `p4_xoakhop_mophong` | bộ sửa tay và mô phỏng kiểu sửa Audacity / sox | natvi / naten `nguyen_ban` (không VSS) |
| `p4_catlang_A/B`, `p4_vangtruoc` | cắt lặng lành tính, vang trước khi sửa | natvi / naten `nguyen_ban`, `rir_bank` |
| `p4_that_ngoai_*` (9 bộ) | vu oan trên tệp thật ngoài | CV17 vi / en, FOSD, FOSD2, VLSP, VLSP2, DataHive, ICSI, YODAS2. Bản `*2` lọc giọng trùng tập học bằng ECAPA, ≤ 2 tệp / cụm giọng |
| `p4_xacnhan_ngoai` | bộ xác nhận cuối, CẤM HỌC | — |

### 2.3. Quy trình dựng một bộ (giống nhau cho mọi bộ `p4_*`)
1. **Chọn bản gốc** và ghi mức chắc chắn: kho nghiên cứu là 01; bản cào là «01 có khả năng».
2. **Lập kế hoạch theo ô:** thao tác × ngôn ngữ × điều kiện × độ dài × người nói. Ô đạt khi có ≥ 10 tệp và ≥ 5 người. Đối chiếu ô ở `lanes/P4/PHU_DU_LIEU_P4_1211.md`.
3. **Áp thao tác bằng mã**, mã tự ghi `edits`.
   - Ghép: đoạn nguồn 0,1–5 s cùng bản ghi (copy-move) hoặc khác bản ghi, ghi `donor_file`.
   - Xoá: cắt từ một âm tiết đến một câu, ghi `joint`.
   - Chỗ cắt đặt tại ranh giới từ theo mốc từ của ASR.
   - Kiểu nối: cắt cứng, hoặc fade / cross-fade 5–50 ms (mô phỏng Audacity).
4. **Điều kiện ngoài đời áp SAU khi sửa:** vang thật (RIR OpenSLR 28, BUT ReverbDB), ồn / nhạc (MUSAN), kênh app (`v6.phone.channels`, ffmpeg), DTX, đổi mức, cắt đỉnh, đổi tốc độ (co giãn mốc theo).
5. **Kiểm tác dụng bằng mã:**
   - mốc rơi đúng ranh giới từ;
   - ngoài vùng sửa trùng bản gốc từng mẫu (bộ sửa tay Claude: lệch mốc 0,0 ms);
   - đo lại RT60, căn lệch mẫu khi qua kênh.
6. **Gắn cờ, không xoá:** `tam_loai`, `chinh_sach`, `ngoai_pham_vi`. Gỡ một bản ghi là chuyển vào `_quarantine/` kèm lý do.
7. **Kiểm máy:** `python -m v6.data.kiem_bo <manifest> --moi` và `python -m v6.data.lockbox check <manifest>`. Mã học dùng `v6.data.kiem_bo.dung_de_hoc` để bỏ bản ghi có cờ.
8. **Thẻ bộ** `data_labels/v6/<bộ>/README.md`: nguồn, giấy phép, ngày, người làm, công cụ / phiên bản / tham số, số tệp và số người.

### 2.4. Toàn bộ nguồn P4 đã tự cào / tự tải (để tra cứu; không phải tất cả đều vào gói, xem §2.5)

| thư mục | nội dung | nguồn | giấy phép | cách lấy |
|---|---|---|---|---|
| `data/scrape/hosts_long_vi_p4`, `_p4hoc` | đoạn dài tiếng Việt cho bộ dev tệp dài | YouTube, kênh không chuyên | CC BY, kiểm từng video | chuỗi `v6/scrape` (P2): discover → cổng metadata → fetch → probe → filter → segment → align → lid → spk → hosts_qc |
| `data/scrape/cao_vi_dai` | tệp DÀI tiếng Việt (bài giảng, hướng dẫn, livestream hỏi đáp) | YouTube, kênh không chuyên | lô 1: CC BY. Từ lô 2: **YouTube thường, theo ngoại lệ P0 13/11**; chỉ dùng nội bộ, **không phát tán âm thanh** | `experts/P4/cao_1113/cao_vi_dai/`: `tim.py` → `chon.py` (chọn kênh tay) → `giay_phep.py` (cổng từng video) → `tai.py` (Opus gốc → wav 16 kHz) → lọc vết cắt → ASR mốc từ |
| `data/scrape/cao_en_dai` | khúc dài liền mạch tiếng Anh, 1 diễn giả | FOSDEM (lịch XML, các năm ≠ 2024), media.ccc.de (các sự kiện ≠ 37c3) | CC BY, ghi `license_url` | `experts/P4/cao_1113/cao_en_dai/` (`kham_pha.py` …) |
| `data/scrape/cao_vi_hoithoai`, `_dz` | hội thoại tiếng Việt 2–4 người | YouTube (bộ lọc CC, 38 từ khoá), cộng DataHive (cuộc gọi 2 kênh) | CC BY + DataHive CC BY 4.0. Đợt 2: **YouTube thường theo ngoại lệ P0 13/11**, chỉ nội bộ | `discover.py` → `chon.py` (cổng giấy phép, ≤ 3 video / kênh) → tách lượt nói |
| `data/scrape/cao_dd_vi`, `cao_dd_en`, `cao_dd_en_earn` | đa dạng kênh và điều kiện (họp, community call, panel, office hours…) | YouTube, kênh không chuyên | CC BY | `experts/P4/n1116/cao_da_dang/` |
| `data/rir_openslr28` | RIR + nhiễu | OpenSLR 28 | Apache 2.0 | tải thẳng (`tai.log`) |
| `data/rir_but_reverbdb` | RIR phòng thật | BUT ReverbDB | CC BY 4.0 | tải thẳng |
| `data/musan_nhac_noi` | nhạc, lời nền | MUSAN | CC BY 4.0 | tải thẳng |
| `data/ami_hai_micro` | headset + array cùng cảnh (bộ hai micro) | AMI | CC BY 4.0 | tải thẳng; bỏ buổi họp thuộc tập khoá |
| `data/voices_devkit` | ghi âm phòng thật, 12 micro, 4 phòng | VOiCES devkit (Lab41 / SRI) | CC BY 4.0 | tải từ S3 công khai |
| `data_labels/v6/p4_that_ngoai_*` | tệp thật ngoài để đo vu oan | CV17 (CC0), FPT FOSD (CC BY 4.0), VLSP2020 VinAI (CC BY 4.0), DataHive (CC BY 4.0), ICSI (CC BY 4.0), YODAS2 (CC BY 3.0; đã lọc 9 video tôn giáo / trẻ em / trường học) | như cột nguồn | tải từ kho công khai (HF datasets / trang kho), cắt 3–20 s |
| `data_labels/v6/p4_hoc_am_ngoai`, `p4_hoc_am_mien` | âm cứng để học (tệp thật ngoài) | EdAcc, VoxPopuli, CV vi / en, FOSD, VLSP; người nói rời bộ chấm | như trên | như trên |

**Loại trừ chung khi cào:**
- 47 kênh của tập chấm `longvi` / `longen` và các kênh phụ lục A;
- kênh thuộc tập khoá (`crc32("yt:<id>") % 5 == 0`);
- nội dung tôn giáo, trẻ em, trường phổ thông;
- kênh lớn hoặc kênh đăng lại nội dung người khác;
- VIVOS, vì giấy phép NC.

**Không có trong zip:**
- dữ liệu P0 giao: natvi / naten, amilong, `hosts_*` 21/10, MIST, VSS;
- mô hình nền HF P0 dùng (§8);
- các bộ `p4_*` đã sửa. Chúng dựng lại được từ bản gốc bằng mã trong `experts/P4/**`, xem thẻ bộ của từng bộ.

### 2.5. Dữ liệu ngoài mà gói thực sự dùng (`p4_data_dung_1212.zip`)

Truy từ bảng học của từng thành phần trong gói (`tam_b2.pkl`, `tam_g6.pkl`, `n1116_ssl_ghep/tam.pkl`, khối `moi` của `ft_ben.py`, `n1115/hn/tr_fb.py`):

| bộ | thành phần gói học trên nó | vai trò |
|---|---|---|
| `p4_hoc_am_mien` (EdAcc, VoxPopuli en validation; người nói ngoài naten) | LoRA xoá × 3, G6 | 4 660 hàng âm cứng |
| `p4_that_ngoai_{cvvi,datahive,yodas2,vlsp,fosd,vlsp2,fosd2}` (gộp `p4_hn_vi`) | Zipformer TR × 3, LoRA ghép `bg` | âm khó tệp thật vi ngoài; nền chèn «tiếng động đột ngột» |
| `p4_cao_vi_dai`, `p4_cao_vi_hoithoai(_dz)`, `p4_cao_en_dai_d5` (+ bản gốc ở `data/scrape`) | LoRA ghép `bg` (khối `moi`, 6 123 hàng) | âm cứng + mẫu dương tệp dài / hội thoại |
| `data/musan_noise` | TR × 3, `bg` | tăng cường ồn / tiếng động |
| `p4_that_ngoai_cven`, `p4_that_ngoai_icsi`, `p4_hoc_am_ngoai`, `p4_tepdai_dev_vi` | — (chỉ chấm) | đo vu oan ngoài đời, sửa trong tệp dài |

Phần `youtube_standard` của `p4_cao_vi_dai` (132), `p4_cao_en_dai_d5` (77) và cả `p4_cao_vi_hoithoai_ngoaile` (179) cũng vào khối `moi` của `bg`, nằm riêng ở `p4_data_khongcc_1212.zip`.

Không mô hình nào trong gói học trên: `cao_dd_*` / `p4_dd_*`, VOiCES, AMI hai micro, MUSAN nhạc, RIR OpenSLR 28 / BUT ReverbDB (RIR của gói là RIR mô phỏng `experts/P4/rir_day.py`). Chúng chỉ phục vụ thí nghiệm đã đóng hoặc bộ đo phủ.

---

## 3. Gán nhãn và xây dựng dữ liệu theo metric

### 3.1. Chỉ tiêu P0 và mẫu số của từng chỉ tiêu

| chỉ tiêu (`req_check`) | định nghĩa | mẫu số cần có |
|---|---|---|
| **7a** F1 dòng ghép | dòng ghép khớp thao tác ghép (`seg_match`) | tệp có ghép thay / chèn |
| **7b** F1 dòng xoá | dòng xoá khớp mối xoá | tệp có xoá |
| **Req 10** phần P4 | tỉ lệ thao tác ghép + xoá có mốc lệch ≤ 500 ms | mọi thao tác P4 |
| **Req 11** phần P4 | IoU dòng ghép ≥ 0,80 | thao tác ghép |
| **Req 4** | % tệp thật bị báo (toàn hệ thống) ≤ 3 % | tệp thật (01) |
| **Nhóm điều kiện** | tỉ lệ bắt qua kênh ≥ 0,6 × mức gốc | cùng tệp sửa, có bản gốc và bản qua kênh (`p4_dieukien*`) |
| **Bộ sửa tay** | ≥ 60 % mỗi thao tác | `p4_suatay_*` |
| **Tốc độ** | RTF CPU, RAM | tệp 300 s |

### 3.2. Xây dữ liệu theo metric
- **Phủ theo ô:** mỗi ô ≥ 10 tệp, ≥ 5 người. Muốn kết luận một chỉ tiêu thì cần đủ tệp để khoảng tin cậy Wilson 95 % hẹp hơn khoảng cách tới ngưỡng. Ví dụ, phân giải ngưỡng 60 % cần khoảng 140 ca / ô. Bảng ô × ngôn ngữ và mẫu số: `lanes/P4/PHU_DU_LIEU_P4_1211.md` §1–§2.
- **Ngân sách vu oan cố định** 0,5 % mỗi kênh, nên ngưỡng do vài tệp thật mạnh nhất quyết định. Vì vậy P4 dựng riêng các bộ âm khó:
  - bản rút lặng lành tính (`p4_catlang_*`);
  - hội thoại ngoài miền;
  - tiếng động đột ngột;
  - tệp thật ngoài `p4_hoc_am_*`.
- **Đo vu oan ngoài đời** trên bộ tệp thật sạch (`p4_that_ngoai_fosd2`, `vlsp2`, lọc giọng trùng tập học) và `p4_hoc_am_ngoai`, không chỉ trên natvi.
- **Bootstrap 500 lần theo tệp** cho mọi chỉ tiêu: báo TB 3 nền, KTC 90 % và P(đạt).
- **Chống rò rỉ:** fold theo người nói; `donor_file` ghi đủ; bộ tệp thật `*2` lọc giọng ECAPA. Bộ chấm không bao giờ vào học, chọn ngưỡng hay chọn biến thể.

---

## 4. Phương pháp và quy trình học / chấm

### 4.1. Học
- **Nền P0** (FT-4v, FT-2, verify, XLS-R 12 tầng): dùng nguyên, không học lại.
- **LoRA w2v-BERT 2.0** (`facebook/w2v-bert-2.0`, r16, tầng 13–18):
  - cột ghép (`bg`): đoạn 3,015 s quanh đỉnh, 2 epoch, bs 32, lr 3e-4, OneCycle; tăng cường vang / ồn / codec với p 0,5;
  - cột xoá: đoạn 6 s, 3 seed;
  - âm khó: rút lặng lành tính, hội thoại en ngoài miền.
  - Mã: `experts/P4/n1116/ket_hop/ft_ben_s.py`.
- **Zipformer-vi TR × 3 seed** (VietASR `zzasdf/viet_iter3_pseudo_label`): có mẫu âm «tiếng động đột ngột».
- **G6 (W45):** đầu ghép dày quét cả tệp. Học fold 0–4 theo công thức `9e_1*_g6_hoc`; fold 5 học cùng công thức (seed 0).
- **A1R:** HGB chọn mép trong khoảng 24 đề cử, học lại trên chính bound của nền.
- **Lưới MULCQG / LEN:** không học; hằng số (Z0, ngưỡng nối, θ LEN) đặt từ tệp thật trong fold.
- **Hằng số z, ngưỡng:** theo fold, từ tệp thật fold train.

### 4.2. Chấm (OOF)
1. Bound: điểm hai cột theo khung, cho từng nền (vft4v / vft4vs1 / vft4vs2).
2. A1R học lại.
3. `experts/P4/n1126/kiem/on_dinh.py ghi_rec`: records f03 0,5 %.
4. LEN, rồi MK1 (vi).
5. `experts/P4/n1210/chac/chac.py cham`: `req_check` + bootstrap.
6. Bộ thực tế: chế độ sản phẩm fold k, ngưỡng lấy từ natvi (b).

### 4.3. Gói sản phẩm `experts/P4/p4_ghep_xoa_v1/` (1.2.0 + W45)
- **API:** `score.score_file(wav, ctx, fold=5)` → `{"ghep": (T,), "xoa": (T,), "g6": ...}`. Lưới chạy trước khi nạp mô hình. P0 gọi `luoi.len_dong(...)` sau khi giải mã; `luoi.mk1(...)` là hậu xử lý MK1.
- **Tắt thành phần:** tham số `bo=(...)` của `score_file` nhận các khoá trong `BO = ("mep", "bg", "w6", "w6_1", "luoi", "w4", "g6")` (dùng để đo RTF / bảng cắt thành phần; ví dụ `bo=("w4", "g6")` cho lại bản 1.2.0 không W45 khi dùng A1R `*_w6b2m3.pkl`). Bản 1.1 cũ giữ ở `score_v11.py`.
- **RTF / RAM** (CPU 4 nhân, tệp 302 s): vi ≈ 6,4 / 6,55 GB; en ≈ 1,9 / 5,97 GB. Bản 1.2.0 không có W45: vi 3,01 / 6,14 GB.
- **Kiểm:**
  - selftest đạt;
  - en trùng bit bản trước;
  - MK1 tái lập đúng 148 / 2 300 dòng dời mép;
  - lưới: 192 ứng viên, 0 lật quyết định.
- **Giới hạn đã biết:** cột ghép vi của `score.py` chưa từng trùng điểm natvi OOF. Lệch trung bình 0,035, tới 0,42, do hằng số `hs_tr3.json` (sv 4,89) khác `he_so` OOF (sv 5,41) và khác thành viên.

---

## 5. Kết quả (thước P0, TB 3 nền)

| req | chỉ tiêu | vi | en |
|---|---|---|---|
| 7a | ≥ 0,80 | 0,836 ✅ | 0,881 ✅ |
| 7b | ≥ 0,65 | **0,569 ❌** | 0,709 ✅ |
| Req 10 phần P4 | ≥ 0,78 | **0,675 ❌** | 0,815 ✅ |
| Req 11 phần P4 | ≥ 0,80 | 0,836 ✅ | 0,869 ✅ |
| Req 4 | ≤ 3 % | 2,68 % ⚠ (P(≤ 3 %) 0,69) | 2,78 % ⚠ (P 0,64) |
| Nhóm điều kiện kênh | ≥ ×0,6 | **xoá ×0,17–0,33 ❌**; thay Zalo ×0,54 | **xoá ×0,28–0,48 ❌** |
| Bộ sửa tay | ≥ 60 % | **`suatay_claude` chèn 50 %, xoá 53 %; `suatay_mophong` 29–38 % ❌** | `suatay_claude` 65–83 % ✅; `suatay_mophong` 52–57 % ❌ |

**So với bản gốc repo (fuse1, cùng thước):** 7a vi 0,562 → 0,836; 7b vi 0,307 → 0,569; 7b en 0,276 → 0,709.

**Nguyên nhân các mục chưa đạt (đã đo):**
- **7b vi:** khoảng 153 dòng xoá sai / nền, 66 % nằm ≤ 250 ms quanh mép đoạn ghép thật. `req_check` tính chúng là xoá sai. Nếu chấm theo level2, 7b vi lên 0,699.
- **Req 10 vi:** khoảng 277 / 537 mối xoá vi bị sót.
  - ⅔ đã có điểm cao nhưng thua ngưỡng max-theo-tệp của vài tệp thật;
  - ⅓ không có đỉnh nào, và ở 85 % trong số đó đường điểm phẳng hẳn.
- **Req 4:** mỗi nền có 6–7 tệp thật bị báo do kênh 02 của lane khác. Nền vft4vs2 báo thêm 3 tệp vi vì đầu nền FT-4v seed vft4vs2.
- **Kênh app:** 31–37 % mối xoá vi bắt được là nhờ lưới codec, mà codec thoại xoá mất lưới. Qua Opus mô phỏng, mối xoá vi chỉ giữ 0,45.

---

## 6. Đã thử và đóng (10–12/12; mỗi hướng có cổng đặt trước)

| hướng | kết quả |
|---|---|
| Nâng / chia lại ngân sách (tới 2 %) | 7b vi tối đa 0,579 |
| NMS có điều kiện chỉ áp vi (W3V) | 7b vi 0,584, nhưng ô gốc ở bộ thực tế tụt 2 mối xoá |
| **W45** | **nhận vào gói** |
| Phân tích ngoài vòng 1 (9 phương pháp: router liên kênh, A1R 500 ms, nén đuôi LEN, DSP vi mô, thác RTF, tách rút lặng, bất biến VoIP, dư cao tần, router trên dòng) | trượt cả 9 |
| Phân tích ngoài vòng 2 (6 phương pháp: xếp hạng lại đuôi, A1R theo nhóm, cross-fade, đầu đuôi trên embedding đóng băng, phân định copy-move, nới đề cử) | trượt cả 6 |
| M1 với cổng chung | natvi 7b vi 0,601; bộ thực tế tụt 4 ô bắt mối xoá |
| Tăng cường RIR + AGC cho cột ghép (RA) | bước 0 qua (giữ vết thay vi 0,75 → 0,86); cổng nhận đang chấm |

Các hướng đóng trước đó: `BAO_CAO_3011.md` §7, `lanes/P4/NGHIEN_CUU_*.md`, `lanes/P4/moi_*/BAO_*.md`.

---

## 7. Mã trong commit này

| đường dẫn | nội dung |
|---|---|
| `experts/P4/p4_ghep_xoa_v1/` | gói: `score.py` (1.2.0 + W45), `luoi.py` (mới), `score_v11.py`, `README.md`, `card.json`, `build.py`, `tests/` |
| `experts/P4/n1205`–`n1212/` | mã thí nghiệm 05–12/12: lưới LEN / MULCQG, CHAC, WG, SC, vòng Gemini 1 và 2 (`gem/goc`, `gem2/goc` là bản gốc của phân tích ngoài) |
| `experts/P4/dem/*.md`, `*.job` | báo cáo từng hướng (`N12xx_*.md`), job đã chạy |
| `lanes/P4/moi_0612/` | cổng đặt trước số (`BAO_*.md`), đề và tổng hợp phân tích ngoài, nháp thư P0 |
| `lanes/P4/BAO_CAO_1212.md` | báo cáo này |

**Không vào git:** `CONTEXT.md` (nhật ký lane), dữ liệu, trọng số, OOF, cache, các gói đã gửi P0, mã P0 có sửa cục bộ (`v6/boundary/fuse9.py`, `fusion.py`, `v6/product/ghep_thu.py`, `bao_3_dong.py`, `thresholds_v9F.json`).

---

## 8. Checkpoint và tái lập

**`p4_checkpoints_1212.zip`** (giải nén vào gốc kho, giữ nguyên đường dẫn):
- `experts/P4/p4_ghep_xoa_v1/weights/`:
  - LoRA xoá × 3 (`xoa_w6b2_s*_f5.pt`), LoRA ghép `ghep_bg_f5.pt`, G6 `ghep_g6_f5.pt`, MEPD `ghep_mepd_d24_cuoi.pt`, Zipformer TR × 3;
  - A1R × 3 nền (bản W4; bản cũ `*_w6b2m3.pkl`);
  - hằng số `hs_*.json`, `luoi_hang_so.json`;
  - `MANIFEST.json` (byte + sha256).
- `experts/P4/p4_ghep_xoa_v1/oof_p4_ghep_xoa_v1{,_vft4vs1,_vft4vs2}.pkl`.
- `experts/P4/h6i8_v1/weights/`: FT-4v, FT-2, verify, A1 × 3, a2z × 3, x1, PCA, hằng số, config whisper-small. **Trừ** `xlsr12/model.pt`, P0 tự dựng lại từ nền HF.
- `experts/P4/verify_v1/weights/`.

**Mô hình nền HF** (tự tải đúng revision, đặt `HF_HOME`):

| repo | revision | giấy phép |
|---|---|---|
| `facebook/w2v-bert-2.0` | `da985ba0987f70aaeb84a80f2851cfac8c697a7b` | MIT |
| `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | `f7050b586236dc910d1157f430def2d0647b02b4` | Apache-2.0. Sau khi tải chạy `python experts/P4/h6i8_v1/lay_xlsr12.py` |
| `openai/whisper-small` | `973afd24965f72e36ca33b3055d56a652f456b4d` | Apache-2.0 |
| `zzasdf/viet_iter3_pseudo_label` | sha256 trong `MANIFEST.json` | Apache-2.0 |

**Lệnh kiểm:**
```
python experts/P4/p4_ghep_xoa_v1/tests/test_build.py
python experts/P4/p4_ghep_xoa_v1/build.py kiem
python -c "import sys; sys.path.insert(0,'experts/P4/p4_ghep_xoa_v1'); import score; score.selftest()"
```

**`p4_data_dung_1212.zip` / `p4_data_khongcc_1212.zip`:** giải nén vào gốc kho (`README_DATA_P4.md` ở gốc zip). Giấy phép và nguồn của từng tệp nằm trong `hosts.jsonl`, `meta/` và thẻ bộ `README.md` của từng thư mục.

**Lưu ý:** dữ liệu YouTube «theo ngoại lệ P0 13/11» chỉ dùng nội bộ, không phát tán (`lanes/P4/cao_1113/NGOAI_LE_GIAY_PHEP_1311.md`). Gồm:
- `cao_vi_dai` từ lô 2;
- đợt 2 của `cao_vi_hoithoai`.
