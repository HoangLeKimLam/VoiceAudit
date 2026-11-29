# P4 — Đối chiếu phủ dữ liệu với `PHU_DU_LIEU_5_LANE.md` (12/11/2026)

> Theo yêu cầu của P0 (mục 0–3 và mục 7). **Chỉ đọc** manifest và thẻ bộ: không sinh, tải, sửa hay xoá dữ liệu / manifest. Không đọc âm thanh trừ `soundfile.info` cho 110 tệp `amilong` (manifest không ghi độ dài).
> Mã đếm (ngoài kho, chỉ đọc): `phu.py`, `bang.py` trong thư mục nháp của phiên; kết quả kiểm máy ở `experts/P4/cache/phu_1211/` (job `00_0uutien_phu_kiem.job`, chỉ chạy `kiem_bo --moi` và `lockbox check`).

## 0. Phạm vi và cách đếm

**Bộ đã đọc (41 manifest, 89 075 bản ghi):** 38 bộ `data_labels/v6/p4_*`, cộng `natvi`, `naten` (bộ dev chung; tính phần ghép / xoá lời thật, tệp thật, tệp chỉ có 02) và `amilong`.

**Quy ước:**
- **Một tệp** là một đường dẫn wav, chỉ đếm một lần. Ba bộ gộp không tính lại: `p4_hoc_khop` (= `p4_hoc_xoakhop` + `p4_hoc_khacnguoi`), `p4_hoc_tepdai_vi` (= `p4_hoc_tdvi_s1..s3`). `p4_dieukien_smoke` là tập con smoke, cũng bỏ.
- Bỏ khỏi mọi ô:
  - 30 bản ghi `amilong` mang `meta.lockbox` (chỉ đếm, không dùng);
  - 1 465 bản ghi có cờ `tam_loai` / `chinh_sach` / `ngoai_pham_vi` (natvi 839, naten 178, `p4_hoc_bien` 448).
- **Người nói** = số giá trị khác nhau của `meta.person`. **Ô ĐẠT** khi có ≥ 10 tệp và ≥ 5 người (mục 1.1).
- **Thao tác** của tệp lấy từ các dòng `edits` có `level2 = 03_ghep_giong_that`. `op` thiếu thì suy từ `sub`: 82 dòng `amilong` chỉ có `sub = thay_that`, không có `op`. Một tệp có hai thao tác được đếm ở cả hai cột.
- **Độ dài tệp** lấy theo thứ tự:
  1. `meta.k1.measures.do_dai_s`;
  2. độ dài tệp gốc natvi / naten (qua `src` / `host_file`);
  3. `dur` trong `data/scrape/hosts_long_*/hosts.jsonl`;
  4. `soundfile.info` (riêng `amilong`).

  Với tệp mô phỏng, đây là độ dài **tệp gốc trước khi sửa**, lệch ≤ vài giây.

  Không có độ dài: 3 551 tệp học âm (`p4_hoc_am_*`), 1 252 tệp `p4_that_ngoai_*` (theo thẻ bộ là 3–20 s hoặc cửa sổ 12 s), 799 / 417 tệp `p4_hoc_ft3` / `p4_hoc_vangsau`, 240 tệp natvi.
- **Độ dài chỗ sửa** tính theo số tiếng: lấy `n_words`, không có thì đếm từ trong `inserted` / `deleted` / `words`. Không có chữ (bộ mô phỏng) thì **ước theo giây**: ≤ 0,35 s = 1 âm tiết; ≤ 0,7 s = 1 từ; ≤ 2 s = vài từ; dài hơn = câu. Tiếng Anh: 1 token = 1 từ, không tách được âm tiết.
- **Số người nói 1 / 2–4:** không bộ nào có `meta.so_nguoi_noi`.
  - Tiếng Việt dùng **ước lượng** `k1.kenh[0].so_nguoi_noi` của tệp gốc. Đó là số do hệ thống đoán, không phải hội thoại thật.
  - Tiếng Anh, 2–4 người là AMI / ICSI theo nguồn, cộng phần ước k1.
- **Vị trí:**
  - xoá lời lấy `joint`, ghép lấy `[start, end]`;
  - «sát mép» khi mép chỗ sửa cách đầu hoặc cuối tệp 0,3–0,55 s;
  - khúc 16 s bắt đầu tại 14·k s (chồng nhau 2 s); «vắt qua» khi chỗ sửa cắt một mép khúc;
  - «3 chỗ / khúc» khi có ≥ 3 tâm chỗ sửa trong cùng một khúc.
- **Tệp dài:** «1–10 phút» tính từ 64 s (để không trùng với nhóm 16–64 s). Cửa sổ `amilong` dài 61,7–64,2 s, nên chỉ 49 / 110 tệp rơi vào nhóm này.

## 1. Bảng ô × ngôn ngữ

Ô ghi `số tệp / số người`. Cột «thật» (tệp không có thao tác) chỉ để tham khảo, không tính vào số ô. «—» là không áp dụng.

**Tổng: 384 ô thao tác × ngôn ngữ — ĐẠT 259, THIẾU 125.** Bảng dưới có 354 ô (247 ĐẠT / 107 THIẾU). Thêm 30 ô ở bảng 1b (12 ĐẠT / 18 THIẾU).

**Mục 1.2**

| trục | giá trị | thay vi | thay en | chèn vi | chèn en | xoá vi | xoá en | thật vi | thật en |
|---|---|---|---|---|---|---|---|---|---|
| ≤ 20 s | ≤ 20 s | 7380 / 93 ĐẠT | 7798 / 253 ĐẠT | 6796 / 88 ĐẠT | 7317 / 246 ĐẠT | 8050 / 94 ĐẠT | 7563 / 243 ĐẠT | 7835 / 105 | 6355 / 259 |
| ≤ 20 s | > 20 s | 263 / 22 ĐẠT | 100 / 16 ĐẠT | 241 / 19 ĐẠT | 146 / 13 ĐẠT | 222 / 16 ĐẠT | 52 / 9 ĐẠT | 119 / 17 | 43 / 9 |
| độ dài chỗ sửa | 1–3 tiếng | 4742 / 115 ĐẠT | 4274 / 225 ĐẠT | 4963 / 123 ĐẠT | 4473 / 216 ĐẠT | 5334 / 157 ĐẠT | 4328 / 230 ĐẠT | — | — |
| độ dài chỗ sửa | dài hơn, tới 1 câu | 3018 / 112 ĐẠT | 3683 / 218 ĐẠT | 2287 / 121 ĐẠT | 3036 / 222 ĐẠT | 3416 / 168 ĐẠT | 3415 / 221 ĐẠT | — | — |
| số người nói | 1 | 5946 / 91 ĐẠT | 6157 / 236 ĐẠT | 5566 / 88 ĐẠT | 5853 / 230 ĐẠT | 6664 / 94 ĐẠT | 6062 / 225 ĐẠT | 6566 / 104 | 4950 / 243 |
| số người nói | 2–4 | 1377 / 39 ĐẠT | 1687 / 57 ĐẠT | 1160 / 38 ĐẠT | 1591 / 53 ĐẠT | 1068 / 28 ĐẠT | 1377 / 54 ĐẠT | 1333 / 61 | 1528 / 59 |
| truyền tải | nén ≥ 24 kbps | 2935 / 83 ĐẠT | 2413 / 195 ĐẠT | 2716 / 76 ĐẠT | 2273 / 179 ĐẠT | 3237 / 89 ĐẠT | 2497 / 202 ĐẠT | 3669 / 105 | 2717 / 248 |
| truyền tải | nén < 24 kbps | 386 / 70 ĐẠT | 332 / 153 ĐẠT | 354 / 62 ĐẠT | 309 / 135 ĐẠT | 548 / 73 ĐẠT | 439 / 148 ĐẠT | 522 / 88 | 484 / 189 |
| công cụ | giữ kín (meta.giu_kin) | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | — | — |
| VSS | không VSS | 5047 / 134 ĐẠT | — | 4828 / 147 ĐẠT | — | 5654 / 209 ĐẠT | — | 8209 / 2172 | — |
| VSS | riêng VSS | 2692 / 2 **THIẾU** | — | 2365 / 2 **THIẾU** | — | 2988 / 2 **THIẾU** | — | 2813 / 2 | — |

**Mục 1.3**

| trục | giá trị | thay vi | thay en | chèn vi | chèn en | xoá vi | xoá en | thật vi | thật en |
|---|---|---|---|---|---|---|---|---|---|
| độ dài | 3–16 s | 6649 / 88 ĐẠT | 7080 / 247 ĐẠT | 6049 / 86 ĐẠT | 6525 / 233 ĐẠT | 7306 / 93 ĐẠT | 6849 / 236 ĐẠT | 7258 / 102 | 5654 / 243 |
| độ dài | 16–64 s | 855 / 61 ĐẠT | 765 / 85 ĐẠT | 883 / 54 ĐẠT | 930 / 86 ĐẠT | 657 / 48 ĐẠT | 511 / 65 ĐẠT | 642 / 56 | 712 / 61 |
| độ dài | 1–10 phút | 106 / 16 ĐẠT | 20 / 8 ĐẠT | 105 / 16 ĐẠT | 8 / 2 **THIẾU** | 99 / 16 ĐẠT | 8 / 2 **THIẾU** | 54 / 16 | 32 / 8 |
| độ dài | ≥ 5 phút | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 | 0 / 0 |
| vị trí trong tệp dài | đầu (< 1/3) | 33 / 15 ĐẠT | 11 / 6 ĐẠT | 43 / 13 ĐẠT | 4 / 2 **THIẾU** | 47 / 14 ĐẠT | 3 / 1 **THIẾU** | — | — |
| vị trí trong tệp dài | giữa | 37 / 14 ĐẠT | 15 / 7 ĐẠT | 34 / 12 ĐẠT | 2 / 1 **THIẾU** | 23 / 11 ĐẠT | 2 / 2 **THIẾU** | — | — |
| vị trí trong tệp dài | cuối (> 2/3) | 36 / 14 ĐẠT | 2 / 1 **THIẾU** | 28 / 12 ĐẠT | 2 / 1 **THIẾU** | 29 / 11 ĐẠT | 3 / 1 **THIẾU** | — | — |
| vị trí trong tệp dài | cách đầu > 5 phút | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | — | — |

**Mục 1.4**

| trục | giá trị | thay vi | thay en | chèn vi | chèn en | xoá vi | xoá en | thật vi | thật en |
|---|---|---|---|---|---|---|---|---|---|
| mức che giấu | vụng | 1294 / 40 ĐẠT | 852 / 51 ĐẠT | 1144 / 28 ĐẠT | 840 / 34 ĐẠT | 1294 / 47 ĐẠT | 900 / 47 ĐẠT | — | — |
| mức che giấu | vừa (trống) | 4274 / 130 ĐẠT | 5719 / 257 ĐẠT | 3964 / 148 ĐẠT | 5411 / 247 ĐẠT | 4942 / 207 ĐẠT | 5537 / 268 ĐẠT | — | — |
| mức che giấu | kỹ | 1444 / 57 ĐẠT | 928 / 64 ĐẠT | 1294 / 43 ĐẠT | 900 / 49 ĐẠT | 1444 / 57 ĐẠT | 944 / 64 ĐẠT | — | — |
| độ dài chỗ sửa | 1 âm tiết | 2441 / 88 ĐẠT | 2052 / 184 ĐẠT | 2626 / 94 ĐẠT | 2241 / 171 ĐẠT | 2497 / 116 ĐẠT | 2311 / 178 ĐẠT | — | — |
| độ dài chỗ sửa | 1 từ (2 tiếng) | 1418 / 83 ĐẠT | 1425 / 159 ĐẠT | 1425 / 84 ĐẠT | 1290 / 143 ĐẠT | 1738 / 103 ĐẠT | 1156 / 162 ĐẠT | — | — |
| độ dài chỗ sửa | vài từ (3–6) | 2570 / 103 ĐẠT | 2719 / 212 ĐẠT | 2311 / 114 ĐẠT | 2435 / 209 ĐẠT | 3266 / 151 ĐẠT | 3075 / 222 ĐẠT | — | — |
| độ dài chỗ sửa | 1 câu (≥ 7) | 1331 / 85 ĐẠT | 1761 / 190 ĐẠT | 888 / 90 ĐẠT | 1543 / 194 ĐẠT | 1249 / 104 ĐẠT | 1201 / 163 ĐẠT | — | — |
| vị trí | giữa tệp (cách mép > 0,55 s) | 7374 / 109 ĐẠT | 7290 / 260 ĐẠT | 6783 / 101 ĐẠT | 6619 / 243 ĐẠT | 8228 / 110 ĐẠT | 7448 / 251 ĐẠT | — | — |
| vị trí | sát mép 0,3–0,55 s | 172 / 31 ĐẠT | 350 / 104 ĐẠT | 94 / 35 ĐẠT | 284 / 108 ĐẠT | 151 / 28 ĐẠT | 222 / 68 ĐẠT | — | — |
| vị trí | 40–50 % độ dài tệp | 1068 / 75 ĐẠT | 994 / 163 ĐẠT | 1048 / 67 ĐẠT | 944 / 148 ĐẠT | 916 / 67 ĐẠT | 803 / 127 ĐẠT | — | — |
| vị trí | hai chỗ sát nhau < 1 s | 31 / 3 **THIẾU** | 27 / 2 **THIẾU** | 39 / 3 **THIẾU** | 13 / 2 **THIẾU** | 74 / 5 ĐẠT | 36 / 4 **THIẾU** | — | — |
| vị trí | hai chỗ cách xa (≥ 3 s) | 144 / 10 ĐẠT | 106 / 14 ĐẠT | 204 / 14 ĐẠT | 68 / 8 ĐẠT | 207 / 16 ĐẠT | 95 / 15 ĐẠT | — | — |
| vị trí | ≥ 2 đoạn trong cùng tệp | 297 / 20 ĐẠT | 225 / 28 ĐẠT | 384 / 25 ĐẠT | 138 / 16 ĐẠT | 451 / 26 ĐẠT | 202 / 27 ĐẠT | — | — |
| vị trí | 3 chỗ sửa trong 1 khúc 16 s | 0 / 0 **THIẾU** | 4 / 3 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 3 / 3 **THIẾU** | — | — |
| vị trí | vắt qua chỗ chuyển khúc 16 s | 94 / 30 ĐẠT | 108 / 29 ĐẠT | 133 / 34 ĐẠT | 107 / 35 ĐẠT | 56 / 15 ĐẠT | 38 / 10 ĐẠT | — | — |

**Mục 1.5**

| trục | giá trị | thay vi | thay en | chèn vi | chèn en | xoá vi | xoá en | thật vi | thật en |
|---|---|---|---|---|---|---|---|---|---|
| điều kiện ghi | bản gốc (không điều kiện ghi) | 5275 / 128 ĐẠT | 5908 / 264 ĐẠT | 4957 / 132 ĐẠT | 5619 / 252 ĐẠT | 5958 / 188 ĐẠT | 5527 / 264 ĐẠT | 8507 / 2174 | 6485 / 1353 |
| điều kiện ghi | ồn 10–25 dB | 383 / 57 ĐẠT | 365 / 88 ĐẠT | 404 / 78 ĐẠT | 390 / 105 ĐẠT | 441 / 115 ĐẠT | 405 / 114 ĐẠT | 360 / 48 | 354 / 80 |
| điều kiện ghi | ồn có quãng 10–15 dB | 143 / 57 ĐẠT | 135 / 88 ĐẠT | 164 / 78 ĐẠT | 150 / 105 ĐẠT | 201 / 115 ĐẠT | 167 / 114 ĐẠT | 120 / 48 | 118 / 80 |
| điều kiện ghi | nhạc / TV nền 5–10 % | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 | 0 / 0 |
| điều kiện ghi | vang sau sửa ≤ 1 s | 1389 / 103 ĐẠT | 1093 / 208 ĐẠT | 1238 / 113 ĐẠT | 984 / 189 ĐẠT | 1529 / 158 ĐẠT | 1161 / 226 ĐẠT | 1419 / 105 | 1151 / 259 |
| điều kiện ghi | mức −40…−26 dBFS (chủ đích) | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 | 0 / 0 |
| điều kiện ghi | cắt đỉnh ≤ 1 % (chủ đích) | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 | 0 / 0 |
| điều kiện ghi | lọc băng / dải tần (hpf, bp, lp) | 798 / 70 ĐẠT | 641 / 167 ĐẠT | 709 / 69 ĐẠT | 577 / 140 ĐẠT | 811 / 81 ĐẠT | 665 / 168 ĐẠT | 836 / 88 | 694 / 202 |
| điều kiện ghi | tốc độ ± 5 % | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 | 0 / 0 |
| điều kiện ghi | chồng điều kiện | 120 / 38 ĐẠT | 115 / 79 ĐẠT | 120 / 41 ĐẠT | 120 / 87 ĐẠT | 120 / 41 ĐẠT | 119 / 87 ĐẠT | 120 / 48 | 118 / 80 |
| truyền tải | WAV (gốc) | 4418 / 136 ĐẠT | 5156 / 264 ĐẠT | 4123 / 149 ĐẠT | 4896 / 254 ĐẠT | 4617 / 211 ĐẠT | 4514 / 273 ĐẠT | 6591 / 2174 | 5199 / 1353 |
| truyền tải | nén lặp | 159 / 46 ĐẠT | 102 / 75 ĐẠT | 155 / 42 ĐẠT | 83 / 65 ĐẠT | 170 / 49 ĐẠT | 106 / 82 ĐẠT | 159 / 47 | 128 / 97 |
| truyền tải | ứng dụng (app_*) | 2088 / 80 ĐẠT | 1762 / 188 ĐẠT | 1944 / 75 ĐẠT | 1672 / 173 ĐẠT | 2251 / 89 ĐẠT | 1728 / 196 ĐẠT | 2638 / 103 | 1899 / 240 |
| truyền tải | rớt gói | 500 / 70 ĐẠT | 430 / 163 ĐẠT | 470 / 63 ĐẠT | 413 / 148 ĐẠT | 551 / 77 ĐẠT | 421 / 166 ĐẠT | 642 / 95 | 466 / 208 |
| truyền tải | DTX | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 120 / 41 ĐẠT | 119 / 87 ĐẠT | 120 / 48 | 118 / 80 |

**Mục 1.6**

| trục | giá trị | thay vi | thay en | chèn vi | chèn en | xoá vi | xoá en | thật vi | thật en |
|---|---|---|---|---|---|---|---|---|---|
| hai kênh | hai micro — sửa một kênh | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | — | — |
| hai kênh | hai micro — sửa cả hai kênh | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | — | — |
| hai kênh | giống hệt | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | — | — |

**Mục 7**

| trục | giá trị | thay vi | thay en | chèn vi | chèn en | xoá vi | xoá en | thật vi | thật en |
|---|---|---|---|---|---|---|---|---|---|
| nguồn lời ghép | cùng bản ghi | 5467 / 129 ĐẠT | 4959 / 217 ĐẠT | 4863 / 135 ĐẠT | 4478 / 191 ĐẠT | — | — | — | — |
| nguồn lời ghép | khác bản ghi, cùng người | 1420 / 18 ĐẠT | 461 / 36 ĐẠT | 1411 / 24 ĐẠT | 491 / 47 ĐẠT | — | — | — | — |
| nguồn lời ghép | khác người | 183 / 55 ĐẠT | 660 / 188 ĐẠT | 216 / 56 ĐẠT | 628 / 191 ĐẠT | — | — | — | — |
| nguồn lời ghép | khác thiết bị (MÔ PHỎNG) | 92 / 45 ĐẠT | 197 / 116 ĐẠT | 90 / 47 ĐẠT | 231 / 130 ĐẠT | — | — | — | — |
| nguồn lời ghép | khác thiết bị THẬT (tự ghi 2 thiết bị) | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | — | — | — | — |
| lời chèn | trùng lời gốc | 5 / 1 **THIẾU** | 42 / 3 **THIẾU** | — | — | — | — | — | — |
| lời chèn | khác lời gốc | 6487 / 85 ĐẠT | 5169 / 204 ĐẠT | — | — | — | — | — | — |
| kiểu xoá | cắt ở khoảng lặng | — | — | — | — | 2966 / 200 ĐẠT | 2949 / 212 ĐẠT | — | — |
| kiểu xoá | cắt lẹm vào từ | — | — | — | — | 1733 / 54 ĐẠT | 1110 / 60 ĐẠT | — | — |
| kiểu xoá | hai chỗ xoá cách < 1 s | — | — | — | — | 14 / 3 **THIẾU** | 16 / 2 **THIẾU** | — | — |
| sửa tay | người ngoài nhóm | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | — | — |
| sửa tay | Claude (quy trình tay) | 26 / 19 ĐẠT | 26 / 26 ĐẠT | 21 / 16 ĐẠT | 27 / 27 ĐẠT | 26 / 20 ĐẠT | 27 / 27 ĐẠT | — | — |
| hội thoại 2–4 người | ghép lời người khác vào lượt nói | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | — | — | — | — |
| hội thoại 2–4 người | xoá trọn một lượt nói ngắn | — | — | — | — | 0 / 0 **THIẾU** | 0 / 0 **THIẾU** | — | — |


**Bảng 1b — các dòng mục 1.5 không có trường trong manifest** (đếm theo kênh giả lập hoặc nguồn; không có `thiet_bi`, `ung_dung`)

| trục | giá trị | thay vi | thay en | chèn vi | chèn en | xoá vi | xoá en |
|---|---|---|---|---|---|---|---|
| nguồn tệp | điện thoại (thật) | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** |
| nguồn tệp | máy ghi âm (thật) | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** |
| nguồn tệp | họp trực tuyến (giả lập `app_zoom_ghi_hinh`, chỉ `p4_hoc_bien`) | 42 / 17 ĐẠT | 17 / 16 ĐẠT | 30 / 18 ĐẠT | 24 / 24 ĐẠT | 37 / 20 ĐẠT | 20 / 18 ĐẠT |
| nguồn tệp | tin nhắn thoại (giả lập Zalo / Messenger) | 538 / 71 ĐẠT | 448 / 163 ĐẠT | 500 / 66 ĐẠT | 422 / 147 ĐẠT | 575 / 80 ĐẠT | 439 / 165 ĐẠT |
| số người nói | có nói chồng (≤ 10 %) | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** | 0 **THIẾU** |

**Ghi chú cho từng ô quan trọng:**
- **Độ dài tệp:**
  - Không có tệp nào ≥ 5 phút. `hosts_long_*` dài tối đa 120 s (1 680 đoạn, 0 đoạn ≥ 300 s). Cửa sổ `amilong` dài ≈ 64 s.
  - Tiếng Anh 1–10 phút chỉ có `p4_tepdai_dev_en` (19 đoạn, 3 kênh) và `amilong` (sau khi bỏ 30 bản ghi khoá). Vì vậy chèn và xoá chỉ có **2 người**.
- **Độ dài chỗ sửa:** khoảng 25 % số dòng ước theo giây (bộ mô phỏng không ghi chữ). Sau khi gộp, mọi ô vẫn ĐẠT.
- **Số người nói 2–4, tiếng Việt:** ĐẠT nhưng hoàn toàn là **ước lượng k1** (đếm giọng tự động trên clip kho nghiên cứu / VSS). P4 không có hội thoại 2–4 người tiếng Việt nào được sửa.
- **Riêng VSS:** `person` của VSS là kênh YouTube (`vss:<kênh>`), chỉ có **2 nhóm**. Ô này không thể đạt ≥ 5 người với cách gom hiện tại; cần P0 quyết (xem mục 6).
- **Mức che giấu:**
  - «vừa» là các bản ghi để trống `meta.muc_che_giau`, gồm cả bộ mô phỏng nối khớp dạng sóng (`mo_phong_sox_splice`: crossfade 5–20 ms, khớp RMS) và `p4_suatay_claude`;
  - có 2 837 tệp ghi `hon_hop` (đa thao tác), không thuộc ba mức của mục 1.4.
- **Đoạn chèn / thay ngoài 0,1–5 s:** 409 dòng, đều **< 0,1 s**, đều từ bộ sinh natvi / naten và các bản chép của nó (natvi 87, naten 50, `p4_dieukien*` 112, `p4_hoc_bien` 110, `p4_hoc_kenh` 50). Theo mục 1.4, loại này thuộc phần của P1. Chưa có cờ đánh dấu.
- **Chồng điều kiện:** chỉ có một tổ hợp, vang 0,6 s + ồn 25 dB + Opus 24.
- **Truyền tải:** mọi kênh ứng dụng là **giả lập** (`v6.phone.channels`), không có tệp qua ứng dụng thật. DTX chỉ có ở `p4_tachkenh`, và bộ này chỉ có xoá.

## 2. Mẫu số chỉ tiêu (mục 3)

### 2.1 Số tệp / đoạn dương mỗi thao tác

| thao tác | natvi / naten `cfg = goc`: tệp (người) · đoạn | natvi / naten qua kênh app | gộp mọi bộ P4: tệp (người) · đoạn | ≥ 100 tệp / đoạn |
|---|---|---|---|---|
| ghép thay vi | 863 (85) · 866 | 1 126 | 7 739 (136) · 7 760 | ĐẠT |
| ghép thay en | 593 (205) · 598 | 783 | 7 901 (264) · 7 957 | ĐẠT |
| ghép chèn vi | 670 (77) · 680 | 1 159 | 7 193 (149) · 7 250 | ĐẠT |
| ghép chèn en | 444 (179) · 448 | 760 | 7 478 (254) · 7 509 | ĐẠT |
| xoá vi | 887 (89) · 904 | 1 219 | 8 642 (211) · 8 750 | ĐẠT |
| xoá en | 589 (208) · 594 | 760 | 7 688 (273) · 7 743 | ĐẠT |

Số gộp tính cả các bản chép cùng một chỗ sửa qua điều kiện (vang, ồn, kênh, lọc). Số **chỗ sửa khác nhau** gần với cột `cfg = goc` cộng các bộ mô phỏng riêng của P4.

**Độ rộng KTC 95 % Wilson khi n đủ.** Ở `cfg = goc`, n ≥ 444 cho mọi ô:
- quanh 90 % (bỏ sót): ± 2,0–2,8 điểm;
- quanh 78 % (mốc ≤ 500 ms): ± 2,8–3,8 điểm.

Mức khuyến nghị ≥ 100 / thao tác **ĐẠT** cho cả sáu ô.

### 2.2 Các mẫu số khác

| chỉ tiêu | cần | đang có | trạng thái |
|---|---|---|---|
| Sửa tay người ngoài nhóm | ≥ 150 ca, đủ thay / chèn / xoá, ngắn + dài, vi + en | **0**. Có 153 ca Claude làm theo quy trình tay (`p4_suatay_claude`: vi 26 / 21 / 26, en 26 / 27 / 27), chỉ tệp 4–20 s. P0 chưa quyết có tính hay không | **THIẾU 150** |
| Tệp ghép lời thật đưa P5 (Req 6) | ≥ 300 / ngôn ngữ | natvi `goc` ghép vi 1 533, naten ghép en 1 037; P4 gộp vi 14 932 / en 15 379 | ĐẠT về số. Chưa có bộ «gửi P5» riêng |
| Tệp thật đối chứng (P4 góp cho Req 4) | P2 cần ≥ 800 | vi: `p4_that_ngoai_*` ≈ 909 tệp khác nhau (CV 150, FOSD 150 + 97, VLSP 150 + 110, DataHive 117, YODAS2 135) + natvi `goc` 939; en: CV 150 + ICSI 100 + naten `goc` 679 | vi ĐẠT; en ngoài natvi / naten chỉ 250 |
| Tệp lành tính / chỉ 02 | có | lành tính: `rut_lang` 105, `that_vang` 90, `that_ns2agc` 243, `that_vang` (ft3) 243, `that_vang_on` 195; chỉ 02: vi 8 213 / en 6 578 tệp (natvi / naten, `p4_hoc_bien`) | ĐẠT |
| Tệp dài, mỗi thao tác ≥ 100 | ≥ 100 dương / thao tác | dev vi `p4_tepdai_dev_vi`: ghép 102, xoá 50; dev en: ghép 38, xoá 19; `amilong` (80 bản ghi không khoá): ghép 54, xoá 53 | **THIẾU** (trừ ghép vi) |
| Bằng chứng dễ hiểu | 8 hồ sơ / loại thao tác | đây là việc chọn hồ sơ, không cần thêm dữ liệu | — |
| Tốc độ: có tệp 300 s | P0 | **0 tệp ≥ 300 s** | **THIẾU** |

### 2.3 Số chỉ tiêu đã đo, kèm KTC 95 % Wilson

Lấy từ `BAO_CAO_0711.md`. Khi báo cáo chỉ ghi %, k được suy lại từ %.

| bộ · thao tác | `verify_v1` | KTC 95 % |
|---|---|---|
| `p4_suatay_claude` vi chung | 12/73 = 16 % | [9,7; 26,6] |
| `p4_suatay_claude` en chung | 34/80 = 42 % | [32,3; 53,4] |
| `p4_suatay_claude` vi thay / chèn / xoá | 4/26 · 6/21 · 2/26 | [6,1; 33,5] · [13,8; 50,0] · [2,1; 24,1] |
| `p4_suatay_claude` en thay / chèn / xoá | 10/26 · 16/27 · 8/27 | [22,4; 57,5] · [40,7; 75,5] · [15,9; 48,5] |
| `p4_tepdai_dev_vi` ghép / xoá | ≈ 13/102 · 0/50 | [7,6; 20,6] · [0,0; 7,1] |
| `p4_tepdai_dev_en` ghép / xoá | ≈ 27/38 · 2/19 | [55,2; 83,0] · [2,9; 31,4] |
| `amilong` ghép / xoá | ≈ 24/54 · 13/53 | [32,0; 57,6] · [14,9; 37,6] |
| vu oan `p4_that_ngoai` vi (CV, FOSD, VLSP) | 0/450 | [0,0; 0,8] |
| vu oan CV en | 2/150 | [0,4; 4,7] |

KTC của tệp dài và sửa tay rộng 20–40 điểm, **chưa đủ để kết luận** chỉ tiêu nào. Muốn KTC ± 8 điểm thì cần ≥ 100 tệp mỗi ô.

## 3. Trường manifest còn thiếu (mục 1.7)

Đếm số bản ghi thiếu trường, trên toàn bộ bản ghi của bộ. «dòng» là số dòng `edits` của P4 thiếu trường đó. Các trường `lang`, `person`, `speaker`, `source` **có đủ ở mọi bộ**. `op`, `donor_file`, `joint` có đủ, trừ ở `amilong`.

| bộ | bản ghi | `kenh` | `thiet_bi` / `ung_dung` / `so_nguoi_noi` / `hai_kenh` / `giu_kin` / `cho_noi` | `muc_che_giau` (tệp sửa) | `edits.ben` (dòng) | `edits.tool` (dòng) | phiên bản / tham số công cụ (dòng) | khác |
|---|---|---|---|---|---|---|---|---|
| natvi | 13 864 | 0 | thiếu cả 13 864 | 2 630 / 6 020 | 6 020 | **6 020** | 6 020 | — |
| naten | 9 064 | 0 | 9 064 | 2 630 / 3 970 | 3 970 | **3 970** | 3 970 | — |
| amilong | 110 | 0 | 110 | 77 / 77 | 148 | 66 | 148 | **82 dòng thiếu `op` và `donor_file`** (chỉ có `donor_start` / `donor_end`) |
| `p4_dieukien` | 7 616 | 0 | 7 616 | 1 920 / 5 712 | 5 712 | **5 712** | 5 712 | — |
| `p4_dieukien_kenh` | 4 760 | 0 | 4 760 | 1 200 / 3 570 | 3 570 | 3 570 | 3 570 | kênh ở `cond`, còn `kenh = goc` |
| `p4_dieukien_loc` | 2 856 | 0 | 2 856 | 720 / 2 142 | 2 142 | 2 142 | 2 142 | — |
| `p4_hoc_bien` | 18 468 | 0 | 18 468 | 4 400 / 8 180 | 8 180 | 8 180 | 8 180 | — |
| `p4_hoc_bien_csm` | 1 917 | 0 | 1 917 | 1 917 | 1 917 | 1 917 | 1 917 | `op = noi`, `sub = noi_csm` ngoài bảng mã; `start = end` → **`kiem_bo` LỖI** |
| `p4_hoc_kenh` | 5 960 | 0 | 5 960 | 3 530 / 4 520 | 4 520 | 4 520 | 4 520 | — |
| `p4_tachkenh` | 1 908 | **1 908** | 1 908 | 956 | 956 | **956** | 956 | thiếu `level1`, `kind` / `cfg` có, cấu hình ở `kenh_tach` |
| `p4_catlang_A` / `_B` | 276 / 249 | 276 / 249 | 525 | 420 | 420 | 0 | 420 | — |
| `p4_hoc_ft3`, `p4_hoc_vangsau`, `p4_vangtruoc` | 1 260 / 687 / 206 | 2 153 | 2 153 | 1 382 | 1 382 | 0 | 1 382 | — |
| bộ mô phỏng (`*_mophong`, `p4_hoc_giongnguoi`, `p4_hoc_xoakhop`, `p4_hoc_khacnguoi`, `p4_hoc_khop`) | 13 460 | 13 460 | 13 460 | 13 460 | 13 460 | 0 | 13 460 | `muc_che_giau` trống → bị đếm là «vừa» |
| `p4_suatay_claude` | 153 | 153 | 153 | 153 | 153 | 0 | 153 | **không có thẻ bộ README** |
| `p4_tepdai_dev_*`, `p4_hoc_tdvi_*`, `p4_hoc_tepdai_vi` | 1 458 | 1 458 | 1 458 | 1 267 | 1 267 | 0 | 1 267 | `cho_noi` không cần (cắt một khúc liền) |
| `p4_that_ngoai_*` (9 bộ) | 1 252 | 1 252 | 1 252 | — | — | — | — | — |
| `p4_hoc_am_*` | 3 551 | 3 551 | 3 551 | — | — | — | — | — |

**Thiếu nhiều nhất:**
- `thiet_bi`, `ung_dung`, `so_nguoi_noi`, `hai_kenh`, `giu_kin`, `cho_noi`: thiếu ở **100 %** bản ghi (89 075).
- `edits.ben`: thiếu ở 100 % dòng sửa.
- Tên công cụ (`edits.tool`) thiếu ở mọi dòng do bộ sinh natvi / naten làm, kể cả các bản chép: ≈ 35 000 dòng.
- Không dòng nào ghi phiên bản / tham số theo khoá chuẩn. Tham số nằm rải rác: `fade_ms`, `gain_db`, `noi`.
- `muc_che_giau` để trống ở mọi bộ mô phỏng. Theo quy ước, trống là «vừa».

## 4. Chính sách (mục 1.8, phụ lục A)

- **Kênh phụ lục A:** so `meta.person` và `edits.donor_person` của mọi bản ghi với 49 kênh (11 `longvi`, 36 `longen`, 8 tập khoá; có kênh nằm ở cả hai danh sách). **0 bản ghi trùng.** `p4_tepdai_dev_*` và `p4_hoc_tdvi_*` đã loại kênh `longvi` / `longen` từ lúc dựng (thẻ bộ).
- **4 công cụ để dành** (`vieneu`, `styletts2`, `knnvc`, `resenh`): tìm chuỗi trong toàn bộ manifest, **0 kết quả**. P4 không sinh giọng máy hay chuyển giọng. Các dòng `may_*` / `doi_giong_ai` trong `p4_hoc_bien` là bản chép từ natvi (P5 / P3).
- **`fosd`** là FPT Open Speech Dataset (`doof-ferb/fpt_fosd`, CC BY 4.0, tiếng Việt), không phải FOSDEM. Không trùng kênh `fosdem:` nào.
- **Giấy phép nguồn cào / kho** (theo thẻ bộ):
  - Common Voice 17: CC0;
  - FPT FOSD, VLSP2020 VinAI, DataHive sample, ICSI: CC BY 4.0;
  - YODAS2: CC BY 3.0, đã lọc 9 video có nội dung tôn giáo / trẻ em / trường học;
  - YouTube tệp dài: «Creative Commons Attribution», kiểm từng video (`meta.license`, `meta.url`).

  Không có nguồn NC. VIVOS đã không dùng vì NC.
- **Tập khoá:**
  - 30 bản ghi `amilong` có `meta.lockbox`: chỉ đếm, đã loại khỏi mọi ô;
  - các bộ đã chuyển bản ghi `voxp:None` vào `_quarantine/` từ 23–25/10 (theo thẻ bộ, không mở thư mục).
- **Tập chấm:** không bộ P4 nào lấy tệp từ `longvi`, `longen`, `scrapevi`, `scrapeen`.
- **Chưa kiểm được bằng manifest:**
  - «YouTube chỉ lấy kênh không chuyên»: 8 + 8 kênh tệp dài được chọn theo whitelist. Lý do chọn ở `CONTEXT.md` §15.A, chưa đối chiếu lại;
  - «mỗi người ≤ 6 % số tệp của một bộ» chỉ áp cho nhái giọng, P4 không làm.
- **Kiểm máy** (`kiem_bo --moi` và `lockbox check`, chạy 12/11 bằng job chỉ đọc): xem mục 4b.

### 4b. `kiem_bo --moi` và `lockbox check`

Log: `experts/P4/cache/phu_1211/kiem_bo.log` và `lockbox.log`, chạy 12/11 lúc 21:29–21:58. Có 42 manifest, tính cả `p4_dieukien_smoke`.

**`lockbox check`: 42 / 42 ok, không bản ghi nào thuộc tập khoá v2.**

Với `amilong`, cờ `meta.lockbox` cũ (30 bản ghi) không bị `lockbox check` báo. Có thể đây là cờ của bản v1. P4 vẫn bỏ 30 bản ghi này theo mục 7.

**`kiem_bo --moi`: 32 ĐẠT, 10 CHƯA ĐẠT.**

| bộ | lỗi | ghi chú |
|---|---|---|
| `p4_hoc_bien_csm` | 1 917 × `edit segment can 0 <= start < end` | dòng nối csm có `start = end = joint`; `op = noi` ngoài bảng mã. Tập học |
| `p4_hoc_xoakhop` 2 972, `p4_hoc_khacnguoi` 1 389, `p4_hoc_khop` 4 361 | id trùng với bộ khác | `p4_hoc_khop` là bản gộp của hai bộ kia, cùng id. Đúng như thiết kế nhưng phạm luật id riêng |
| `p4_hoc_tdvi_s1` 237, `_s2` 176, `_s3` 176 | id trùng với bộ khác | trùng với bản gộp `p4_hoc_tepdai_vi` |
| `p4_tachkenh` | 956 + 952 × thiếu `level1` | manifest thiếu hẳn `level1` |
| natvi 209, naten 154 | WebRTC NS thiếu `ns_level` | dòng 02 (P3 / P0), các bản ghi này đã mang `tam_loai`. Không phải dòng của P4 |

Các bộ khác ĐẠT. `p4_dieukien` còn 72 cảnh báo tệp < 3 s (sẽ ra 04).

**Gỡ:**
- trùng id: cách dễ nhất là đánh dấu bản gộp hoặc bản thành phần là bản sao, hoặc chuyển chúng vào `_quarantine`;
- `p4_tachkenh`: thêm `level1`;
- csm: đặt `start < end` quanh mối nối, hoặc chuyển `noi_csm` sang nhãn hợp lệ.

Theo luật của đợt này, **P4 chưa sửa gì**. Long quyết.

## 5. Công cụ đã thấy / giữ kín (mục 1.1)

Không bản ghi nào có `meta.giu_kin`. Bảng dưới ghi số dòng theo công cụ (đã bỏ trùng wav và bản ghi khoá / có cờ), kèm việc công cụ đó đã vào tập học nào (theo thẻ bộ).

| công cụ (`edits.tool`) | thay vi / en | chèn vi / en | xoá vi / en | có trong tập HỌC? |
|---|---|---|---|---|
| bộ sinh natvi / naten (không ghi tên) | 6 466 / 5 185 | 5 776 / 4 678 | 7 318 / 5 700 | **có**: natvi / naten, `p4_hoc_bien`, `p4_hoc_kenh` |
| `mo_phong_sox_splice` | 482 / 1 501 | 534 / 1 446 | 342 / 799 | **có**: `p4_hoc_khop` |
| `p4_e2_sua_thuoc` | 183 / 153 | 263 / 266 | 522 / 415 | **có**: `p4_hoc_ft3`, `p4_hoc_vangsau` |
| `p4_sinh_tep_dai` | 230 / 19 | 229 / 19 | 222 / 19 | có ở `p4_hoc_tepdai_vi` (mô hình `tvcombo`, đã đóng). `verify_v1` chưa học |
| `mo_phong_audacity` | 373 / 1 019 | 427 / 1 073 | 320 / 783 | thẻ bộ ghi «CHỈ chấm» (`p4_hoc_giongnguoi`, `*_mophong`), nhưng có bộ mang tên `hoc_` |
| Claude theo quy trình tay | 26 / 26 | 21 / 27 | 26 / 27 | **không** (chỉ chấm) |
| `copy-move cung micro` (`amilong`, của P0) | 0 / 54 (không tính 28 dòng khoá) | — | (xoá không ghi tên) | không rõ |

**Kết luận:** mỗi thao tác đều có ít nhất một công cụ **chưa vào tập học của gói `verify_v1`** (Claude quy trình tay; `mo_phong_audacity` nếu xác nhận chỉ chấm). Nhưng **chưa có công cụ nào được khai báo giữ kín** bằng `meta.giu_kin = true`. Cột «công cụ: đã thấy / giữ kín» của mục 1.2 vì vậy chưa chia được, ở cả sáu ô. Long cần chọn công cụ giữ kín cho từng thao tác và ghi trường này.

## 6. Danh sách ô THIẾU, xếp theo ưu tiên

**Mức A — chặn đo chỉ tiêu P0**

| # | ô | thiếu | nguồn khả dĩ | công ước |
|---|---|---|---|---|
| A1 | Sửa tay người ngoài nhóm (thay / chèn / xoá × vi / en, ngắn + dài) | 150 ca (0 / 150); tệp dài sửa tay 0 | **người ngoài**. Gói giao việc đã sẵn ở `VoiceAudit_dl/goi_sua_tay/` (8 người × 20 tệp), cần thêm phần tệp dài. P4 nghe lại mốc | 8 người × ≈ 2 h; P4 ≈ 1 ngày nhập mốc + nghe |
| A2 | Tệp ≥ 5 phút, chỗ sửa cách đầu > 5 phút (3 thao tác × 2 ngôn ngữ + tệp thật; tốc độ cần tệp 300 s) | 6 ô × ≥ 10 tệp / ≥ 5 người; tệp thật ≥ 5 phút cũng 0 | en: **tự sinh** từ AMI đầy đủ (`data/ami`, CC BY 4.0) hoặc ICSI. Lấy khúc liền 5–10 phút, bỏ người nói / buổi họp thuộc tập khoá. vi: **tự thu** (ghi dài liền mạch ≥ 5 người); kho cào không có đoạn > 120 s | en ≈ 0,5 ngày; vi ≈ 2 ngày ghi + 0,5 ngày dựng |
| A3 | Tệp 1–10 phút tiếng Anh: chèn, xoá; vị trí đầu / giữa / cuối en | chèn 8 tệp / 2 người, xoá 8 / 2 (cần ≥ 5 người); vị trí: 7 ô en thiếu | **tự sinh**: AMI / ICSI (như A2), cộng 19 đoạn `hosts_long_en` còn dùng được (chỉ 3 kênh, không đủ người) | ≈ 0,5 ngày (chung việc với A2) |
| A4 | Tệp dài, mỗi thao tác ≥ 100 dương (T4.6) | xoá vi 50, ghép en 38 / xoá en 19 (+ `amilong` 54 / 53) | tự sinh như A2–A3. vi cần thêm nguồn dài ngoài tập chấm: tự thu | gộp với A2 |
| A5 | Khai báo công cụ giữ kín (`meta.giu_kin`), 6 ô | 6 ô (không thiếu tệp, thiếu khai báo) | **Long quyết**: ứng viên là Claude quy trình tay và `mo_phong_audacity`. Sau đó ghi trường (sửa manifest, việc của Long) | < 0,5 ngày |
| A6 | Ghép khác thiết bị **thật** (tự ghi 1 người × 2 thiết bị) | 4 ô (0); hiện chỉ có mô phỏng | **tự thu**, mỗi ngôn ngữ ≥ 5 người | ≈ 1 ngày ghi + 0,5 dựng |

**Mức B — thiếu phủ, không chặn chỉ tiêu**

| # | ô | thiếu | nguồn khả dĩ | công ước |
|---|---|---|---|---|
| B1 | Hai kênh: sửa một kênh / cả hai kênh của «hai micro», sửa trên «giống hệt» | 18 ô (0) | «giống hệt»: **tự sinh** từ bản mono có sẵn. «Hai micro» en: **tự sinh** từ AMI (headset + array cùng cảnh, tránh tập khoá). vi: **tự thu** (2 điện thoại cùng phòng) | 0,5 + 1 ngày; vi gộp với A6 |
| B2 | 3 chỗ sửa trong một khúc 16 s | 6 ô (en 4 / 3 và 3 / 3; vi 0) | **tự sinh** từ natvi / naten hoặc tệp dài (dàn 3 chỗ trong 14 s) | ≈ 0,5 ngày |
| B3 | Hai chỗ sửa cách < 1 s (thay / chèn vi + en, xoá en); hai chỗ xoá < 1 s | 5 + 2 ô (đủ tệp, thiếu người: 2–5) | **tự sinh**, trải trên ≥ 5 người | < 0,5 ngày (chung B2) |
| B4 | Nhạc / TV nền 5–10 % (TV 8 %) | 6 ô | **tự sinh**: MUSAN music / speech (CC BY 4.0) trộn sau khi sửa | ≈ 0,5 ngày |
| B5 | Mức −40…−26 dBFS, cắt đỉnh ≤ 1 %, tốc độ ± 5 % (áp có chủ đích sau khi sửa) | 18 ô | **tự sinh** (đổi mức, cắt đỉnh, đổi tốc độ). Đổi tốc độ phải co giãn `start` / `end` / `joint` | ≈ 0,5 ngày |
| B6 | DTX cho ghép thay / chèn | 4 ô | **tự sinh** bằng bước `amrwb_dtx` của `p4_tachkenh` | < 0,5 ngày |
| B7 | Hội thoại 2–4 người: ghép lời người khác vào lượt nói; xoá trọn một lượt nói ngắn; có nói chồng | 6 + 6 ô | en: **tự sinh** từ AMI (mốc từ + người nói), tránh tập khoá. vi: DataHive (CC BY, 12 bản ghi cuộc gọi, nhưng thiếu người) hoặc **tự thu** nhóm 2–4 người | en ≈ 1 ngày; vi gộp tự thu |
| B8 | Nguồn tệp thật: điện thoại / máy ghi âm | 12 ô | **tự thu** có ghi `thiet_bi`, `ung_dung` (gộp A2 / A6) | gộp |
| B9 | Lời chèn trùng lời gốc (ghép thay) | 2 ô (vi 5 tệp / 1 người, en 42 / 3) | **tự sinh**: thay một từ bằng cùng từ lấy ở chỗ khác | < 0,5 ngày |
| B10 | Riêng VSS ≥ 5 người | 3 ô (2 nhóm kênh) | **không lấp được** khi VSS gom theo kênh. Đề nghị P0: dòng VSS báo theo số tệp, ghi rõ chỉ có 2 nhóm | — |

**Mức C — không thiếu tệp, thiếu ghi chép:**
- trường manifest ở mục 3;
- `kiem_bo --moi` chưa đạt ở 8 bộ P4 (mục 4b: trùng id do bộ gộp, `p4_tachkenh` thiếu `level1`, csm `start = end`);
- nghe tay ≥ 20 tệp mỗi bộ: **không thẻ bộ nào ghi tỉ lệ sai khi nghe tay** (mục 7);
- thiếu thẻ bộ ở `p4_suatay_claude`;
- 409 đoạn < 0,1 s chưa gắn cờ.

**Tổng công ước:**
- tự sinh từ dữ liệu có sẵn: ≈ 4–5 ngày;
- tự thu: vi tệp dài, 2 thiết bị, hai micro, hội thoại; ≈ 3–4 ngày, cần người tham gia đồng ý;
- người ngoài: 150 ca sửa tay.

## 7. Quy trình dữ liệu (mục 2.2–2.5)

Nhãn đến từ cách tạo ra tệp (mục 2.2, loại 1: «tự sửa bằng mã») ở mọi bộ có thao tác, trừ chỗ ghi khác.

| bộ | nhãn từ đâu (2.2) | bản gốc · nguồn · giấy phép | nghe tay (2.5.6) |
|---|---|---|---|
| natvi / naten (bộ sinh của nhóm, P0) | loại 1. Mã của P0 ghi `edits` | bản gốc kho nghiên cứu / cào: vi `celeb`, `vox`, `vss`, `vsasv`; en `voxp`, `edacc`, `ami`. Giấy phép theo bộ gốc, chỉ dùng nội bộ. P4 không có thẻ bộ (không có README trong `data_labels/v6/natvi`, `naten`) | không ghi |
| `amilong` (P0) | loại 1 (copy-move cùng micro, `afftdn`) | AMI, CC BY 4.0; 30 bản ghi khoá | không ghi |
| `p4_dieukien`, `_kenh`, `_loc`, `p4_tachkenh` | loại 1. Giữ nguyên mốc của natvi / naten, áp điều kiện sau khi sửa (pyroomacoustics, MUSAN, ffmpeg, `v6.phone.channels`) | như natvi / naten | không ghi. Kiểm bằng mã: đo lại RT60, căn lệch mẫu |
| `p4_hoc_bien`, `p4_hoc_kenh`, `p4_hoc_bien_csm` | loại 1. csm là nối 2 tệp thật ở khoảng lặng | như natvi / naten; RIR ngẫu nhiên | không ghi |
| `p4_catlang_A/B`, `p4_vangtruoc`, `p4_hoc_ft3`, `p4_hoc_vangsau` (E2) | loại 1 (`p4_e2_sua_thuoc`) | natvi / naten `nguyen_ban` (nhóm H ngoài bộ chấm); `rir_bank` | không ghi |
| bộ mô phỏng (`*_mophong`, `p4_hoc_giongnguoi`, `p4_hoc_xoakhop`, `p4_hoc_khacnguoi`, `p4_hoc_khop`) | loại 1, mô phỏng thao tác Audacity / sox. `source_edit = mo_phong_*`. **Không phải sửa tay thật** | natvi / naten `nguyen_ban` không VSS | không ghi |
| `p4_suatay_claude` | lai loại 1–2: Claude chọn chỗ sửa theo nghĩa (lời ASR VietASR / whisper-small), cắt bằng mã theo thao tác Audacity, mốc xuất ra nhãn. **Không phải người ngoài nhóm** | natvi / naten `nguyen_ban` không VSS, 4–20 s | không nghe tay. Có kiểm chéo bằng mã: mốc lệch 0,0 ms, ngoài vùng sửa trùng từng mẫu |
| `p4_tepdai_dev_vi/en`, `p4_hoc_tdvi_s1..3` (`p4_hoc_tepdai_vi`) | loại 1 (`p4_sinh_tep_dai`, cắt tại ranh giới từ ASR). Bản gốc là «01 có khả năng» (loại 3) | tự cào bằng chuỗi `v6/scrape` ngày 24–25/10: YouTube CC BY (kiểm từng video), 8 + 8 kênh, đã loại 47 kênh tập chấm. en: `hosts_long_en` (3 kênh còn dùng được) | không ghi. Có bước lọc vết cắt (filter, qc env8) |
| `p4_that_ngoai_cvvi`, `cven`, `fosd`, `fosd2`, `vlsp`, `vlsp2` | loại 5 (kho, bản gốc tính 01) | CV 17 CC0; FPT FOSD CC BY 4.0; VLSP2020 VinAI CC BY 4.0. `fosd2` / `vlsp2` lọc giọng trùng tập học (ECAPA, ≤ 2 tệp / cụm giọng) | không ghi |
| `p4_that_ngoai_datahive`, `icsi`, `yodas2` | DataHive, ICSI: loại 5; YODAS2: loại 3 (YouTube **đã biên tập**, chỉ «01 có khả năng») | DataHive CC BY 4.0; ICSI CC BY 4.0; YODAS2 CC BY 3.0 (đã lọc nội dung loại trừ) | không ghi |
| `p4_hoc_am_mien`, `p4_hoc_am_ngoai` | loại 5 (âm cứng) | EdAcc, VoxPopuli, CV vi / en, FOSD, VLSP. Người nói rời bộ chấm | không ghi |

**Theo metric (mục 2.5):**
- Kế hoạch theo ô có ở `p4_dieukien` (bảng `kind` × `cond` trong thẻ bộ). Các bộ khác chỉ ghi tổng, **không có số tệp / người theo ô** như mục 2.5.9 yêu cầu.
- Kiểm thao tác có tác dụng thật (2.5.4): có cắt tại ranh giới từ ASR (tệp dài, Claude) và đo RT60 (`p4_dieukien`). Không có cờ kiểu `strength_ok` cho ghép / xoá.
- Cờ `tam_loai` / `chinh_sach` chỉ có ở natvi / naten / `p4_hoc_bien` (do P0).
