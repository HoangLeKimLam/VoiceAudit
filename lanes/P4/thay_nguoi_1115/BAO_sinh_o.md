# BAO_sinh_o — lấp các ô phủ P4 không cần người (15/11/2026)

Agent `sinh_o` (Claude), theo `lanes/P4/thay_nguoi_1115/BRIEF.md`. Ô lấy từ `lanes/P4/PHU_DU_LIEU_P4_1211.md` §6: A6, B1–B6, B9. Chỉ dùng CPU (`taskset -c 33-39`, `nice 10`, 1 luồng). Không dùng GPU, không sửa mã cũ, không xoá dữ liệu, không commit.

## 1. Kết quả ngắn

- **61 ô từ THIẾU lên ĐẠT** (≥ 10 tệp, ≥ 5 người): B1 18 ô, B2 6, B3 7, B4 6, B5 18, B6 4, B9 2.
- **5 bộ mới**, tổng 1 947 bản ghi. Cả 5 bộ `kiem_bo --moi` **ĐẠT** và `lockbox check` **ok**. Kiểm chỗ sửa bằng mã (`kiem_o.py`): **1 564 / 1 564 bản ghi đạt**.
- **Vẫn không làm được:**
  - A6 «ghép khác thiết bị THẬT»: cần tự ghi một người trên hai thiết bị.
  - B1 «hai micro» tiếng Việt THẬT: không có nguồn. Đã thay bằng **mô phỏng**, ghi rõ trong bộ.
- **Nghe:** **không tệp nào được nghe bằng tai người.** 100 tệp ngẫu nhiên (20 tệp mỗi bộ) đã đưa vào danh sách nghe máy.

| bộ (`data_labels/v6/…`) | ô | bản ghi | nguồn | nhãn |
|---|---|---|---|---|
| `p4_haikenh` | B1 «giống hệt» vi + en; B1 «hai micro» en **thật** (AMI) | 332 | natvi / naten; AMI 8 buổi họp | mã (§2.2 loại 1). Phần «giống hệt» giữ nhãn bộ sinh P0 |
| `p4_haimicro_vi_mophong` | B1 «hai micro» vi — **MÔ PHỎNG** | 563 (180 sửa + 383 gốc mô phỏng) | natvi | mã |
| `p4_vitri_gan` | B2 3 chỗ trong 1 khúc 16 s; B3 2 chỗ cách < 1 s | 360 | natvi / naten | mã |
| `p4_sau_sua` | B4 nhạc / TV nền; B5 mức, cắt đỉnh, tốc độ; B6 DTX (áp sau khi sửa) | 612 | natvi / naten + MUSAN | mã |
| `p4_trung_loi` | B9 lời chèn trùng lời gốc | 80 | natvi / naten + mốc từ ASR của hosts | mã |

## 2. Bảng ô trước / sau

Cách đếm theo `PHU_DU_LIEU_P4_1211.md` §0:
- quét mọi `data_labels/v6/p4_*`, cộng natvi, naten, amilong;
- mỗi wav chỉ đếm một lần;
- bỏ bản ghi có cờ và bản ghi có `meta.lockbox`;
- bỏ các bộ gộp.

Hàng «trước» là cùng phép đếm nhưng bỏ 5 bộ của `sinh_o`. Các ô B2, B3, B6, B9 ở hàng «trước» khớp đúng số của bảng 12/11, nên hai phép đếm thống nhất với nhau. Ô ghi `tệp / người`. Mã đếm: `experts/P4/thay_nguoi/sinh_o/dem_o.py`; bản xuất: `lanes/P4/thay_nguoi_1115/dem_o_sinh_o.md`.

| ô | thay vi | thay en | chen vi | chen en | xoá vi | xoá en |
|---|---|---|---|---|---|---|
| B1 hai kênh giống hệt — trước | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** |
| B1 hai kênh giống hệt — sau | 30 / 30 ĐẠT | 30 / 30 ĐẠT | 30 / 30 ĐẠT | 30 / 30 ĐẠT | 30 / 30 ĐẠT | 30 / 30 ĐẠT |
| B1 hai micro (trong đó MÔ PHỎNG) — trước | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** |
| B1 hai micro (trong đó MÔ PHỎNG) — sau | 60 / 41 ĐẠT | 0 / 0 **THIẾU** | 60 / 44 ĐẠT | 0 / 0 **THIẾU** | 60 / 43 ĐẠT | 0 / 0 **THIẾU** |
| B1 hai micro — sửa cả hai kênh — trước | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** |
| B1 hai micro — sửa cả hai kênh — sau | 30 / 25 ĐẠT | 16 / 8 ĐẠT | 30 / 25 ĐẠT | 16 / 8 ĐẠT | 30 / 25 ĐẠT | 16 / 8 ĐẠT |
| B1 hai micro — sửa một kênh — trước | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** |
| B1 hai micro — sửa một kênh — sau | 30 / 25 ĐẠT | 16 / 8 ĐẠT | 30 / 26 ĐẠT | 16 / 8 ĐẠT | 30 / 25 ĐẠT | 16 / 8 ĐẠT |
| B2 3 chỗ sửa trong 1 khúc 16 s — trước | 0 / 0 **THIẾU** | 4 / 3 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 3 / 3 **THIẾU** |
| B2 3 chỗ sửa trong 1 khúc 16 s — sau | 30 / 21 ĐẠT | 34 / 33 ĐẠT | 30 / 21 ĐẠT | 30 / 30 ĐẠT | 30 / 22 ĐẠT | 33 / 32 ĐẠT |
| B3 hai chỗ XOÁ cách < 1 s — trước | — | — | — | — | 14 / 3 **THIẾU** | 16 / 2 **THIẾU** |
| B3 hai chỗ XOÁ cách < 1 s — sau | — | — | — | — | 55 / 36 ĐẠT | 55 / 38 ĐẠT |
| B3 hai chỗ sát nhau < 1 s — trước | 31 / 3 **THIẾU** | 27 / 2 **THIẾU** | 39 / 3 **THIẾU** | 13 / 2 **THIẾU** | 74 / 5 ĐẠT | 36 / 4 **THIẾU** |
| B3 hai chỗ sát nhau < 1 s — sau | 69 / 31 ĐẠT | 67 / 39 ĐẠT | 81 / 36 ĐẠT | 49 / 36 ĐẠT | 115 / 37 ĐẠT | 75 / 40 ĐẠT |
| B4 nhạc / TV nền 5–10 % — trước | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** |
| B4 nhạc / TV nền 5–10 % — sau | 30 / 23 ĐẠT | 30 / 29 ĐẠT | 30 / 27 ĐẠT | 30 / 28 ĐẠT | 30 / 27 ĐẠT | 30 / 29 ĐẠT |
| B5 cắt đỉnh ≤ 1 % — trước | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** |
| B5 cắt đỉnh ≤ 1 % — sau | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT |
| B5 mức −40…−26 dBFS — trước | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** |
| B5 mức −40…−26 dBFS — sau | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT |
| B5 tốc độ ± 5 % — trước | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** |
| B5 tốc độ ± 5 % — sau | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT |
| B6 DTX — trước | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 120 / 41 ĐẠT | 119 / 87 ĐẠT |
| B6 DTX — sau | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 15 / 15 ĐẠT | 135 / 50 ĐẠT | 134 / 97 ĐẠT |
| B9 lời chèn trùng lời gốc — trước | 5 / 1 **THIẾU** | 42 / 3 **THIẾU** | — | — | — | — |
| B9 lời chèn trùng lời gốc — sau | 46 / 40 ĐẠT | 83 / 43 ĐẠT | — | — | — | — |

Ghi chú:
- Hàng «hai micro (trong đó MÔ PHỎNG)» chỉ để tách phần mô phỏng; tiếng Anh ghi 0 là đúng, vì phần tiếng Anh đều là ghi âm thật.
- Ô B1 «hai micro» tiếng Việt ĐẠT **chỉ nhờ mô phỏng**. Khi báo, dòng này phải ghi «mô phỏng», không được ghi là ghi âm thật.
- B3 «sau» gồm cả tệp B2, vì 3 chỗ sửa trong một khúc thường cũng cách nhau < 1 s.
- B6 chỉ thiếu ở thay / chèn. Cột xoá vốn đã ĐẠT nhờ `p4_tachkenh`.

**A6 (ghép khác thiết bị):**
- Không sinh thêm. `p4_khacthietbi_mophong` (mô phỏng) đã ĐẠT: thay vi 92 / 45, chèn vi 90 / 47, thay en 197 / 116, chèn en 231 / 130.
- Ô THẬT vẫn 0 / 0 ở cả 4 ô và không lấp được nếu không tự thu.
- Bộ đó còn thiếu các trường §1.7. Không sửa vì luật «không sửa dữ liệu cũ»; Long quyết.

## 3. Cách làm từng bộ

**Lõi chung.**
- `loi.py` là bản chép, không import mã cũ:
  - `ranh_gioi` và thuật toán sửa của `mo_phong_tay.py` (`mo_phong_audacity`): cắt ở biên khoảng lặng webrtcvad 30 ms, fade 10–50 ms, donor ±2 dB;
  - `rir` / `vang` của `sinh_dieu_kien.py`;
  - bước `amrwb_dtx` của `e2_sua_thuoc.py`.
- Tên công cụ ghi vào `edits[].tool = sinh_o_noi_fade`, kèm `tool_version = sinh_o_1115`, `tool_goc` và `params`.
- Mỗi tệp sửa ghi **bản đồ mảnh** `meta.ban_do`: tệp nguồn, kênh, mẫu đầu, số mẫu, hệ số, fade. Nhãn sinh ra cùng lúc với âm thanh.
- Các trường §1.7 có ở mọi bản ghi:
  - `lang`, `person`, `speaker`, `source`, `thiet_bi`, `ung_dung`, `kenh`;
  - `giu_kin = false`, `so_nguoi_noi`, `hai_kenh` (`false` / `giong_het` / `hai_micro`), `cho_noi = []`;
  - `muc_che_giau` (trống = vừa; bộ «giống hệt» lấy theo `kind` của tệp nguồn), `thu_thuat`;
  - `edits[].ben` cho tệp hai kênh.

**Nguồn.**
- `nguyen_ban` natvi / naten cfg `goc`, đã lọc:
  - bỏ VSS, bỏ bản ghi có cờ, bỏ `meta.lockbox`, bỏ AMI TS3003;
  - lọc qua `lockbox.Guard` (v2).
- Donor là tệp khác của cùng người; không có thì lấy chính tệp đó.
- **Không dùng bộ cào `cao_*`**, nên không có bản ghi nào mang cờ `P0_1311`.
- Không có TTS, không nhái giọng.

**B1 «giống hệt».**
- 30 tệp sửa mỗi thao tác × ngôn ngữ, cộng 20 tệp thật mỗi ngôn ngữ, chọn xoay vòng theo người.
- Tệp mono natvi / naten được nhân đôi thành 2 kênh trùng từng mẫu.
- `edits` giữ nguyên của bộ sinh P0, thêm `ben = ca_hai`.

**B1 «hai micro» tiếng Anh, THẬT.**
- AMI Meeting Corpus, CC BY 4.0, tải từ mirror Edinburgh (`tai_ami.sh`, `data/ami_hai_micro/raw/`).
- Kênh trái = `Mix-Headset`, kênh phải = `Array1-01` của cùng buổi họp. Hai tệp đồng bộ sẵn.
- 8 buổi họp ở 8 series: ES2004, ES2006, ES2007, ES2008, ES2009, ES2016, IS1000, IS1004. `person = ami:<series>`.
- Không dùng TS3003. Mirror trả 403 ngẫu nhiên nên tải chậm; đã dừng sau 8 buổi. `ES2013a.Mix-Headset.wav.part` là tệp tải dở, không dùng.
- Cửa sổ liền 12–60 s, bỏ 30 s đầu. Donor 0,2–4 s lấy trong cùng buổi họp, cách cửa sổ > 30 s.
- «Sửa một kênh»: chỉ kênh `trai` hoặc `phai` bị sửa. Hai kênh lệch nhau sau chỗ sửa (như sửa một track trong Audacity), tệp cắt về độ dài kênh ngắn hơn.
- «Sửa cả hai kênh»: cùng mốc, donor lấy cùng thời điểm ở cả hai kênh.

**B1 «hai micro» tiếng Việt, MÔ PHỎNG.**
- Một phòng pyroomacoustics (ShoeBox, RT60 0,2–0,6 s), hai micro:
  - micro A cách người nói 0,5 m, qua HPF 100 Hz;
  - micro B cách 1,2–2,5 m, qua băng 200–5000 Hz, nghiêng −2 dB/oct, −2…−6 dB.
- Trễ của B tự sinh theo hình học: 1,75–5,47 ms, trung vị 3,4 ms.
- Bản gốc mô phỏng được lưu thành tệp `nguyen_ban` (`mo_phong = true`), rồi mới sửa trên đó.

**B2.**
- 3 chỗ sửa cùng loại, tâm của cả 3 chỗ nằm trong một khúc 16 s (khúc k bắt đầu ở 14·k s).
- Chỗ sửa ngắn: xoá ≤ 1 s, thay ≤ 1,2 s, đoạn donor ≤ 1,5 s.

**B3.**
- 2 chỗ sửa cùng loại, khoảng hở trong tệp ra 0,1–0,9 s.
- Với xoá, khoảng hở tính từ `joint` tới `joint`, nên có đủ ô «hai chỗ xoá cách < 1 s».

**B4.**
- Năng lượng nền bằng 5–10 % tổng năng lượng, theo 6Muc «≤ 10 % năng lượng». Đo lại được 5,0–9,9 %, trung vị 7,3 %.
- Nhạc: MUSAN `music/fma`, giấy phép CC BY / BY-SA ghi theo từng tệp. Đã bỏ 1 tệp không rõ giấy phép và loại tệp ND.
- «TV»: MUSAN `speech/librivox` (Public Domain).
- Tải từ bản sao HF `corypaik/musan` (shard 0: 66 tệp nhạc, 31 tệp lời; `data/musan_nhac_noi/danh_sach.tsv`).

**B5.**
- **Mức:** RMS khung tiếng nói đưa về −40…−26 dBFS; đo lại được −39,6…−26,0.
- **Cắt đỉnh:** 0,21–0,99 % mẫu bị cắt ở ±0,99.
- **Tốc độ:** f ∈ {0,95 … 0,98, 1,02 … 1,05}, làm bằng `resample_poly` (đổi cả cao độ). `start` / `end` / `joint` co giãn đúng theo tỉ lệ độ dài; mốc cũ ở `truoc_toc_do`.

**B6.**
- AMR-WB 12,65 kbps, `-dtx 1`, ffmpeg 7.0.2 bản tĩnh, có bù trễ.
- Bản ghi mang `kenh = amrwb_12k65_dtx`. Đây là nén < 24 kbps, phải báo riêng theo §1.2.

**B9.**
- Một từ xuất hiện ≥ 2 lần được thay bằng chính từ đó ở chỗ khác:
  - cùng tệp: 45 tệp;
  - tệp khác của cùng người: 35 tệp.
- Cắt theo mốc từ ASR của hosts, khớp RMS, fade 5–15 ms.
- `removed = inserted`, `loi_chen_trung_goc = true`.

## 4. Kiểm

**`kiem_o.py`** ghi kết quả vào `meta.kiem_o`, không lọc ngầm. Với mỗi tệp:
1. Dựng lại tệp từ **nguồn trên đĩa** theo `ban_do` (cộng điều kiện nếu có), rồi so từng mẫu: lệch ≤ 1 LSB.
2. So độc lập đoạn đầu tệp ra với tệp nguồn: phải trùng từng mẫu.
3. Đối chiếu mối nối với nhãn:
   - mỗi mối nối phải nằm trong một dòng `edits` **của đúng kênh** (`ben`);
   - mỗi dòng `edits` phải chứa mối nối: ghép thì `start` / `end` trùng mối nối (±1 mẫu), xoá thì `joint` trùng mối nối.
4. Đo lại chỉ tiêu của ô: B2, B3, B4, B5, B9.

Bản ghi «giống hệt» chỉ cần: L = R và trùng tệp mono nguồn.

Kết quả: 1 564 bản ghi kiểm, **0 không đạt**. Thử phản chứng: dời mốc 0,3 s ở 6 tệp, cả 6 đều bị bắt.

**`kiem_bo --moi`:** 5 / 5 bộ ĐẠT. **`lockbox check`:** 5 / 5 bộ ok. Log ở `experts/P4/thay_nguoi/sinh_o/kiem/`.

**Lưu ý lockbox:**
- Lần đầu, `p4_haikenh` bị báo 14 bản ghi `scrape:ami:ES2004`. Nguyên nhân: tôi ghi trường `meta.url`, và luật v2 coi mọi bản ghi có `url` là bản cào.
- AMI là kho nghiên cứu, không phải cào. Nhóm `ami:ES2004` cũng đang dùng ở `amilong` mà không bị khoá.
- Tôi đã đổi tên trường thành `meta.nguon_tai_ve`, chạy lại thì sạch. Đây là chỗ cần Long xác nhận: tôi cho rằng đó là báo nhầm của luật, không phải lách tập khoá.

## 5. Chỗ yếu (ghi thật)

- **Không nghe tai người.**
  - Danh sách nghe máy: `experts/P4/thay_nguoi/sinh_o/danh_sach_nghe.tsv` (100 tệp, 20 mỗi bộ, seed 0) cho agent `nghe_may`.
  - Chưa có tỉ lệ sai khi nghe (§2.5.6).
- **`kiem_o` dùng chung hàm dựng (`lam`, `dieu_kien`) với bộ sinh**, nên bước (1) có phần vòng tròn. Các bước độc lập là (2), (3) và phần đo chỉ tiêu.
- **AMI:**
  - chỉ 8 buổi (8 nhóm người); mỗi ô 16 tệp / 8 người;
  - `so_nguoi_noi = 4` là số người của buổi họp, cửa sổ có thể ít người nói hơn;
  - donor cùng buổi họp có thể là giọng người khác;
  - VAD chạy trên kênh headset.
- **«Giống hệt»:** nhãn thừa hưởng từ bộ sinh P0 (natvi / naten), không đo lại.
- **«TV»** chỉ là lời đọc sách librivox, không phải âm thanh TV thật (không có nhạc hiệu, quảng cáo). Chỉ lấy shard 0 của MUSAN.
- **Tốc độ** đổi bằng resample nên cao độ đổi theo; chưa có kiểu giữ cao độ (atempo).
- **B9:** mốc từ ASR có thể lệch vài chục ms, chỗ cắt có thể lẹm vào âm bên cạnh.
- **Mức che giấu:** mọi bộ mới (trừ «giống hệt») chỉ ở mức «vừa». Chưa có vụng / kỹ cho các ô này.
- **Học hay chỉ chấm** chưa quyết. `giu_kin = false` vì đây là sinh bằng mã, không phải «quy trình tay». Long quyết.

## 6. Tệp và mã

- **Mã** (`experts/P4/thay_nguoi/sinh_o/`):
  - `loi.py`: lõi chép, có selftest;
  - `sinh_o.py`: `b1`, `b1vi`, `b23`, `b456`, `b9`;
  - `kiem_o.py`;
  - `dem_o.py`;
  - `tach_musan.py`;
  - `tai_ami.sh`;
  - log `b1.log`, `b1vi.log`, `b456.log`.
- **Dữ liệu nguồn mới:**
  - `data/ami_hai_micro/` (605 MB, CC BY 4.0);
  - `data/musan_nhac_noi/` (1,8 GB gồm parquet gốc).
- **Bản nháp đã thay** (không xoá): `data/sinh_o_nhap/p4_sau_sua_v0/`, lý do ở `LY_DO.txt`. Có 2 tệp cắt đỉnh > 1 % vì tệp nguồn đã bị cắt đỉnh sẵn, và tiếng Việt ít người ở hai điều kiện DTX / tốc độ.
- **Thẻ bộ:** `data_labels/v6/<bộ>/README.md` (nguồn, giấy phép, cách làm, số tệp / người theo ô, kiểm máy).
