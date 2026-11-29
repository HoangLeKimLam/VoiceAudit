# Báo cáo P1 sáng 28/11/2026: đêm thử K1 trên máy P1 (ưu tiên GPU)

**Người viết:** P1 (Huấn), Claude soạn trong đêm 27→28/11 theo lệnh «toàn quyền quyết định quá trình nghiên cứu phát triển».
**Ai đọc:** Huấn trước; sau đó nhóm trưởng / P0 nếu Huấn chuyển.
**Nhánh:** `lane/p1-bao-cao-2611`. **Chưa commit.** `vaudit/k1.py` **chưa sửa**: mọi ứng viên là bản vá lúc chạy, chờ Huấn duyệt cài.
**Chi tiết từng bước:** `lanes/P1/NHAT_KY/NHAT_KY_P1.md` mục 2.41–2.45 (luật chọn ghi trước khi chạy).

---

## 0. Tóm tắt

| chỉ số (cùng thước, dev) | goc (K1 hiện tại) | **F′ đề xuất cài** | đích |
|---|---|---|---|
| T1.x nhóm (chấm chung, 2 300 tệp) đúng | 2 226 | **2 235** | — |
| T1.x của P1 (2 856 tệp) đúng | 2 743 | **2 763** | — |
| Chặn oan tệp thật v1 dev, cách nhóm | 19/657 = 2,9 % (1,9–4,5) | **16/657 = 2,4 %** (1,5–3,9) | ≤ 2 % |
| Chặn oan tệp thật v1 dev, cách P1 | 7/657 = 1,1 % (0,5–2,2) | **4/657 = 0,6 %** (0,2–1,6) | ≤ 2 % |
| e2e natvi / naten: Req 9 | 13/752 = 1,7 % | **13/756 = 1,7 %** (không tăng) | ≤ 8 % |
| e2e: Req 12 / Req 14 | 100 % / 100 % | **490/490 / 911/911** | 100 % |
| Hàng ồn SNR < 10 dB, test v5 (mở một lần) | E0 nhóm: bắt 10,2 %, chặn oan 0,8 % | E2 đồng thuận: **bắt 67,2 %**, bắt rõ ≤ 5 dB **86,4 %**, chặn oan 2,5 % (a* 0,6 %) | bắt rõ ≥ 80 %, chặn oan ≤ 2 % |

**F′ = `C12+V4+S1b+B2+B3`** (định nghĩa ở §1). Một tệp còn tụt so với goc: `tiengnoi_1.4s__p1k1vi_09` (do V4, §4).

Hàng Constraint có bài kiểm chủ động và đạt: **11/24, không đổi** (đêm nay sửa cách đo trong các hàng đã có bài kiểm, không thêm hàng mới).

---

## 1. Giả thuyết và ứng viên

Mỗi ứng viên là bản vá lúc chạy (`experts/P1/coverage/ung_vien_k1.py`, `ung_vien_m12.py`, `chay_uv.py`). Không đổi ngưỡng hàng cứng nào; chỉ đổi cách đo.

| mã | giả thuyết | sửa cách đo |
|---|---|---|
| C12 | Đo cắt đỉnh tệp nén (opus) lệch | Ước lượng đuôi biên độ theo codec |
| V4 | Chặn oan «quá ít tiếng nói» tiếng Việt do mặt nạ lời quá chặt | Khi sắp chặn, số giây lời = CTC ∪ VAD pyannote |
| S1 | Cắt đỉnh làm lệch vector giọng → báo thừa «nhiều người nói» | Bỏ cửa sổ 1,6 s có mẫu cắt đỉnh khi đếm người |
| **S1b** | Như S1, nhưng S1 bắt nhầm bản trộn chuẩn hoá đỉnh 1,0 | S1 chỉ bật khi mặt nạ cắt đỉnh > 1 % số mẫu (ngưỡng cảnh báo «cắt đỉnh» có sẵn của K1, không dò) |
| B2 | Mẫu đơn chạm toàn thang rải nhiễu lên 4,5–8 kHz → G.711 / AMR nâng 16 kHz bị đo «rộng» | Đo dải tần bỏ khung có mẫu cắt đỉnh |
| B3 | Tệp hai micro: một kênh hẹp làm cả tệp bị chặn «băng hẹp» | Chỉ chặn khi kênh tốt nhất vẫn hẹp |
| M12 | Opus / mp3 làm nhoè mép đoạn mất tín hiệu | Tệp nén: thêm bộ dò mép rơi đột ngột |

---

## 2. Đã làm gì (theo thứ tự)

1. **Chấm chung (T1.x nhóm + tệp thật v1 dev, GPU):** S1 qua (+7 cắt đỉnh), B3 qua (+2 kênh), B2 không đổi gì trên bộ này. Bản ghép `C12+V4+S1+B2+B3` = 2 237.
2. **T1.x của P1 làm thước thứ hai (GPU):** phát hiện **S1 làm tụt «Số người nói» 47 → 42** (4 tệp «quá 4 người» bị thả thành cảnh báo = thả sai hàng cứng). Quy lỗi từng bản vá trên 8 tệp tụt: S1 gây 7, V4 gây 1. Nguyên nhân S1: bản trộn chuẩn hoá đỉnh 1,0 có 22–41 mẫu |y| ≥ 0,999, mặt nạ bỏ cửa sổ chứa chúng.
3. **S1b** (chốt luật trước, NHAT_KY 2.45): qua trên **cả hai thước**, 0 tệp đúng → sai, tệp thật trùng hệt bản nền. **B2 qua** trên T1.x của P1 (+7, 0 tệp đúng → sai).
4. **M12** (thiết kế trên T1.x của P1, chọn trên chấm chung, NHAT_KY 2.44): +12 / +15 tệp (ròng) ở hàng mất tín hiệu; trên chấm chung 17 tệp sai → đúng, nhưng 2 tệp matTH (gốc `v6naten_0015`) mốc cuối kéo dài và 2 tệp cắt đỉnh opus bị báo thừa «có đoạn mất tín hiệu», làm hàng cắt đỉnh tụt → **không qua**.
5. **e2e sản phẩm trên CPU** với F (S1) rồi với F′ (S1b) — §3.
6. **So khớp CPU với GPU** trên tệp thật — §3.
7. **Bài kiểm sản phẩm trên mã hiện tại:** `ghep_thu` selftest đạt, `kiem_bo` selftest đạt, `test_pipeline_modes` 15/15, `test_ticket` 39/39; chạy lại 04:57 ngày 28/11, đầu ra lưu `.tmp_v6/logs/kiem_sp_2811.log` (sau khi tạo thư mục trống `D:\tmp_va` mà test ghi cứng; lỗi có sẵn, không do bản vá).

---

## 3. Số trước / sau (cùng thước)

### 3.1 Chấm chung: T1.x nhóm (`k1axes/v2`) + tệp thật `p1_tunhien_v1` dev

| hàng | n | goc | C12+V4+B2+B3 | **F′** |
|---|---|---|---|---|
| Cắt đỉnh | 420 | 401 | 403 | **408** |
| Số kênh / hai kênh | 300 | 296 | 298 | 298 |
| các hàng khác (10 hàng) | 1 580 | 1 529 | 1 529 | 1 529 |
| **tổng** | 2 300 | 2 226 | 2 230 | **2 235** |

Tệp thật (đáp án nhận), F′: vi 9/427 = 2,1 % (cách P1 3/427 = 0,7 %), en 7/230 = 3,0 % (cách P1 1/230 = 0,4 %). goc: vi 12/427, en 7/230.

### 3.2 T1.x của P1 (`k1axes/p1_v1`)

| hàng | n | goc | F (S1) | **F′ (S1b)** |
|---|---|---|---|---|
| Cắt đỉnh | 504 | 482 | 496 | **496** |
| Dải tần thực ≥ 6 kHz | 216 | 201 | 201 → 208 với B2 | **208** |
| Lượng tiếng nói | 144 | 136 | 135 | **135** |
| Số người nói ≤ 4 | 72 | 47 | **42** | **47** |
| các hàng khác | 1 920 | 1 877 | 1 877 | 1 877 |
| **tổng** | 2 856 | 2 743 | 2 751 (F+B2: 2 758) | **2 763** |

### 3.3 e2e natvi / naten (CPU như sản phẩm; `--n 60 --n-real 60`)

| | `e2e_v9F_p1_2611` (goc) | `_p1_2811_F` (S1) | `_p1_2811_F2` (**F′**) |
|---|---|---|---|
| Req 9 tầng gốc | 13/752 = 1,7 % (1,0–2,9) | 13/756 = 1,7 % | **13/756 = 1,7 % (1,0–2,9)** |
| Req 9 kênh ứng dụng | 7/120 = 5,8 % | 7/121 = 5,8 % | **7/121 = 5,8 %** |
| Req 12 | 487/487 | 490/490 | **490/490** |
| Req 14 | 911/911 | 911/911 | **911/911** |
| K1 chặn tầng gốc (cách nhóm) | 36 (vi 19, en 17) | 32 (vi 16, en 16) | **32 (vi 16, en 16)** |
| trong đó «quá ít tiếng nói» | 8 | 3 | **3** |

Cách đếm P1 không tính được trên natvi / naten: bộ này chưa có phép đo độc lập (Brouhaha).

### 3.4 So khớp CPU / GPU (luật 3.8)

Tệp thật v1 dev (675), CPU `.venv` như sản phẩm so với GPU `venv_k1gpu`; đích: quyết định khớp ≥ 99 %, liệt kê mọi tệp lệch.

- `C12+V4+S1+B2+B3`: **675/675 = 100 % khớp quyết định**, 0 tệp khác lý do 04 (`.tmp_v6/results/cpu_2811/`).
- **F′** `C12+V4+S1b+B2+B3`: **675/675 = 100 % khớp quyết định**, 0 tệp khác lý do 04. Chạy riêng vì trên GPU, S1 và S1b cùng lý do 04 trên cả 675 tệp, nhưng 9 tệp khác nhau ở «nhận» / «cảnh báo» (cảnh báo «nhiều người nói»).

### 3.5 Hàng ồn: test `p1_dieukien_v5` (mở một lần 28/11, cấu hình đóng băng trước)

| cấu hình | chặn oan ≥ 10 dB | (a*) theo phân bố thật | bắt < 10 dB | bắt rõ ≤ 5 dB |
|---|---|---|---|---|
| E0 `cond.py` nhóm | 5/603 = 0,8 % | 0,2 % | 41/402 = 10,2 % | 22/140 = 15,7 % |
| E1 | 1/603 = 0,2 % | 0,0 % | 34/402 = 8,5 % | 15,7 % |
| **E2 đồng thuận** | 15/603 = 2,5 % (1,5–4,1) | **0,6 %** | 270/402 = **67,2 %** (62,4–71,6) | 121/140 = **86,4 %** (79,8–91,1) |
| mlp_F1 | 50/603 = 8,3 % | 2,6 % | 75,4 % | 88,6 % |

Chặn oan của E2 dồn ở dải 10–12 dB (13/153). Số test khớp dev (E2 bắt 69 % dev / 67 % test). Hai cách đếm trùng nhau trên bộ này, vì đáp án đã đo lại trên tệp đầu ra.

---

## 4. Ô bị tụt và rủi ro

- **V4 thả sai 1 ca hàng cứng** trên T1.x của P1: `tiengnoi_1.4s__p1k1vi_09` (1,4 s lời thật → VAD nâng lên ≥ 2 s → nhận). V4 đổi lại giảm 3 chặn oan tệp thật vi (v1 dev) và 5 chặn «quá ít tiếng nói» ở tầng gốc natvi / naten (8 → 3). Claude không tự gỡ V4; cần Huấn quyết (§6).
- **S1 (bản cũ) không được cài**: thả sai 4 ca «quá 4 người». Đã thay bằng S1b.
- **M12 không qua**, chưa cài. Opus 24k vẫn sót mất tín hiệu (chấm chung 1/20).
- Chặn oan tệp thật cách nhóm vẫn **2,4 % > 2 %** (cách P1 0,6 %). 16 tệp bị chặn: «quá ít tiếng nói» 6, «quá nhỏ» 5, «cắt đỉnh nặng» 2, «băng hẹp» 2, «quá 4 người» 1.
  - Đo độc lập xác nhận 12/16 (luật 2.31).
  - 4 tệp tính chặn oan theo cách P1: `vi/p1n_vi_uxeZ61LWPU4_2`, `_3` («cắt đỉnh nặng» 6,5 % / 9,7 %; hàng này chưa có phép đo độc lập), `vi/p1n_vi_5HMZp_nW1uo_1` («quá 4 người», như trên), `en/p1n_en_OIaUlNlVa-s_4` («quá ít tiếng nói» 1,7 s / 4,0 s, Brouhaha không xác nhận).
- Bài học đêm nay: chấm chung một mình không thấy lỗi S1. Từ nay ứng viên đổi số người / tiếng nói phải qua **cả hai thước**.

---

## 5. Bước tiếp (Claude đề xuất)

1. Sau khi Huấn duyệt: cài F′ vào `vaudit/k1.py`, chạy lại mã thật và so khớp với bản vá (luật 3.8), rồi chạy `test_ticket`, `selftest`, `test_pipeline_modes` và bảng T1.x trước / sau (lanes/P1/CLAUDE.md dòng 61).
2. **V4b:** chỉ cộng khung VAD khi khung đó cũng đủ to theo mặt nạ năng lượng, để không thả sai ca 1,4 s; thiết kế trên T1.x của P1, chọn trên chấm chung.
3. **M12b:** đòi đoạn > 0,15 s hoặc mép rơi cả hai đầu; cần bộ chọn mới vì chấm chung đã dùng để chọn M12.
4. Hàng ồn: Huấn / P0 chọn cách đếm (Claude nghiêng về E2 đồng thuận).

---

## 6. Cần Huấn quyết

- Có cài F′ vào `vaudit/k1.py` không; giữ hay bỏ V4 (đổi 1 ca thả sai lấy 3 + 5 ca chặn oan ít hơn).
- Cách đếm hàng ồn (E2?).
- Việc tồn từ trước: thử bộ khảo sát Req 13, tuyển người nói cho «Kiểu nói», tải thêm AVID, gửi tệp MD cho server, cấu hình đóng băng của Antigravity.
- Commit / push: chưa làm, chờ lệnh.
