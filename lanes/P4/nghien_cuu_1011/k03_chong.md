# k03_chong — T4.5 «chong» (10/11 22:00)

Kết luận ngắn: **chong ≈ vang06.** Ở mọi tầng của vft4v, phần ồn 25 dB + Opus 24k chỉ cộng thêm một lượng nhỏ. Không có phần nào sửa riêng được cho chong trong khung hiện tại, nên **không xếp job GPU (0/8 GPU-giờ)**. Muốn nâng chong thì phải nâng vang06 (RT60 đo lại 0,81 s), tức là việc của k02.

## 0. Định nghĩa (bằng chứng: mã)
- `experts/P4/sinh_dieu_kien.py`: `"chong": ("chong", "vang0.6+on25+opus24")`.
  - Thứ tự áp: `nen(them_on(vang(x, rirs[0.6][0]), nz, 25), "opus_24k")`.
  - Dùng **đúng RIR của vang06**: ShoeBox cố định 6×5×3 m, RT60 yêu cầu 0,6 s, đo lại **0,807 s**.
  - Tài liệu gọi là «chồng điều kiện»: `lanes/P4/DU_LIEU.md`, `BAO_CAO_2110.md`.
- Bảng BRIEF §1 ghi «chồng tiếng» là **nhãn sai**.
  - «Nói chồng» trong `VoiceAudit_6Muc.html` thuộc Constraint (≤ 10 % thời lượng, chỉ phát cảnh báo), không phải một điều kiện của T4.5 P4.
  - `p4_dieukien` **không** có tệp nói chồng.
- Mỗi ô có 120 tệp (40 × 3 mức). Ngưỡng 0,5 %/kênh lấy từ tệp thật natvi / naten **khô**, ở fold khác (`do_dieu_kien.nguong`).

## 1. Chẩn đoán (số tái tạo: `experts/P4/dem/N1011_K03_CHONG.md`, job `00_k03_chong_chandoan`)

### 1a. Có phải là tích không? Gần đúng, và vang chiếm gần hết phần mất
Ghi chú: tỉ lệ en xoá không tính được vì mức gốc ≈ 0.

| vft4v, × so với gốc | vi thay | vi chèn | en thay | en chèn |
|---|---|---|---|---|
| on25 | 0,94 | 0,96 | 0,98 | 0,92 |
| opus24 | 0,95 | 0,97 | 1,02 | 0,94 |
| vang06 | 0,05 | 0,04 | 0,18 | 0,10 |
| tích vang06 × on25 × opus24 | 0,045 | 0,037 | 0,18 | 0,087 |
| **chong (đo)** | **0,00** | **0,03** | **0,10** | **0,07** |
| chong seed 1 (`FT4VS1.md`) | 0,00 | 0,03 | 0,13 | 0,06 |

Ồn và nén tự chúng gần như vô hại (×0,92–1,02). Chong chỉ thấp hơn tích khoảng ×0,5–0,9, chủ yếu ở en thay (17 → 9 tệp).

### 1b. Chết ở tầng nào

**Từng tầng dùng riêng, ngưỡng khô 0,5 %.** Ô ghi `% bắt · p`, với p là trung vị phân vị của điểm tại mốc so với max tệp thật khô.

| tầng | goc vi thay / en thay | chong vi thay / en thay |
|---|---|---|
| FT-4v riêng | 60 % · p0,98 / 75 % · p0,996 | 1 % · p0,66 / 8 % · p0,89 |
| TCN (2 lg fuse1 − lg ft2) | 27 % · p0,73 / 55 % · p0,93 | 0 % · **p0,015** / 0 % · **p0,018** |
| fu = p6 (0,5 FT-4v + 0,5 TCN theo logit) | 52 % · p0,97 / 83 % · p0,999 | 1 % · p0,40 / 6 % · p0,68 |
| vft4v (verify) | 52 % / 81 % | 0 % / 8 % |

- **TCN chết hẳn dưới vang.** Điểm tại mốc thấp hơn 98 % số tệp thật khô. Trong fu nó kéo FT-4v xuống: p0,89 → p0,68 ở en.
- **Đề cử** (mốc nằm trong top-8 đỉnh fu, ≤ 0,1 s):
  - ghép: 82–87 % → **48–54 %** (vang06: 53–57 %)
  - xoá: 68–78 % → **12–13 %**
- **Điểm verify** tại mốc đã được đề cử (trung vị): 0,95–0,97 → **0,05–0,07**.
  - HGB học trên dữ liệu khô, nên mốc nào được đề cử cũng bị bác.
  - Khớp với S3 (học thêm ứng viên vang) = null.

⇒ Mất ở **cả hai** chỗ: đề cử mất một nửa (do TCN), và verify bác phần còn lại. Ngưỡng không phải nguyên nhân chính (xem 1c).

### 1c. Đổi ngưỡng có cứu được không? Không, kể cả khi lạc quan
Cận trên **in-sample**: ngưỡng lấy từ tệp thật **cùng điều kiện**, gộp mọi fold. Số này lạc quan hơn mọi hệ thống thật.

| tầng | chong vi thay / chèn | chong en thay / chèn | vang06 en thay / chèn | goc en thay / chèn |
|---|---|---|---|---|
| FT-4v riêng, q 0,5 % | 8 % / 11 % | **35 % / 33 %** | 35 % / 34 % | 76 % / 78 % |
| FT-4v riêng, q 2 % | 15 % / 25 % | 38 % / 36 % | 38 % / 44 % | 85 % / 90 % |
| vft4v, q 0,5 % | 6 % / 5 % | 7 % / 8 % | 17 % / 21 % | 81 % / 90 % |

- Trần tốt nhất là FT-4v riêng cộng ngưỡng theo vang. So với vft4v gốc, mức đó là **en ×0,43 / 0,36, vi ×0,15 / 0,18**: vẫn dưới ×0,6, dù đã dùng ngưỡng oracle.
- Đo theo cận trên này, chong **≡ vang06** (en 35/33 so với 35/34; vi 8/11 so với 10/13).
  - Ồn + Opus không làm mất thêm **thông tin**; chúng chỉ dịch phân bố điểm đi.
  - Vậy phần mất thêm ở 1a là do ngưỡng, và không có phần biểu diễn nào riêng cho chong để sửa.

### 1d. Đã loại trừ
- **Độ phủ RT60 lúc học:** `rir_bank_day` có RT60 p10 / p50 / p90 = 0,27 / 0,66 / 1,09 s, tức là phủ 0,8 s.
- **Lệch mốc RIR lúc học:** `ft4.vang` cắt RIR tại argmax, còn bộ chấm cắt tại đường trực tiếp. Độ lệch p90 = 0,1 ms, tối đa 26 ms (0,1 % số RIR) ⇒ không phải lỗi.
- **Pha trộn lúc học:** FT-4 đã có `vang_on` 15 % (vang + ồn 10–25 dB). Chỉ thiếu codec sau vang, mà Opus riêng thì vô hại.

## 2. Ý tưởng, xếp hạng

| # | ý tưởng | trần (số ở trên) | vì sao không chạy ở k03 |
|---|---|---|---|
| 1 | **Bộ định tuyến theo vang** (giao k02): ước lượng vang mù → nếu vang thì bỏ TCN khỏi fu và bỏ verify, dùng FT-4v riêng với ngưỡng hiệu chuẩn trên tệp thật natvi / naten fold học + `rir_bank_day` (KHÔNG hiệu chuẩn trên `p4_dieukien`) | chong en ≈ ×0,4, vi ≈ ×0,15–0,2 (oracle); vang03 en: FT-4v riêng 53 / 59 % so với vft4v 36 / 42 % | không tới ×0,6; trùng phạm vi vang; còn rủi ro vu oan trên tệp thật vang (ngưỡng cùng điều kiện lấy từ fold khác cho vu oan 3–5 % trên tệp thật chong — đo trong phiên, chưa lưu bảng) |
| 2 | Thêm codec (Opus / AMR) sau `vang_on` trong `FT4_KIEU` | ≤ khoảng cách chong / vang06 ở ngưỡng khô (vi 0 so với 3, en 9 so với 17 tệp) | chỉ có nghĩa khi vang06 đã lên; 1 lượt FT-4 5 fold ≈ 15 GPU-giờ > ngân sách |
| 3 | Thêm cột chong vào mọi cổng của k02 | 0 GPU | đề xuất, không cần mã |

Khác các hướng đã đóng:
- S1 (hiệu chuẩn theo tầng meta K1) hiệu chuẩn trên nat khô. Ý 1 hiệu chuẩn theo **điều kiện ước lượng được**, và bỏ hẳn TCN / verify.
- S3 và «khử vang trước» không đụng tầng đề cử TCN.

## 3. Kế hoạch / job

| job | GPU | ETA | nội dung |
|---|---|---|---|
| `00_k03_chong_chandoan` | 0 (CPU 1 luồng) | 3 phút | `experts/P4/n1011/k03_chong/chan_doan.py` → `experts/P4/dem/N1011_K03_CHONG.md` + tự ghi CONTEXT «§32 k03_chong» |

Không xếp job cổng / 5 fold. Lý do: trần oracle của mọi biến thể ngưỡng / định tuyến trên mô hình hiện có là ≤ ×0,46 en / ×0,25 vi. Mọi phần mất còn lại là vang06, thuộc k02.

## 4. Ước lượng, rủi ro
- **Nếu k02 đưa vang06 lên ×0,6:** dự kiến chong ≈ ×0,3–0,55 (suy từ 1a, tức chong ≈ vang06 × 0,5–0,9 ở ngưỡng khô). Đây là **suy đoán**. Khi đó ý 2 mới đáng một cổng.
- **Rủi ro đo:** n = 120 mỗi ô, nên 1 tệp = 0,8 điểm. Ở mức gốc 52–90 %, ×0,6 cần khoảng 37–65 tệp bắt được, so với 0–9 tệp hiện nay.

## 5. Ghi chú phối hợp cho k02 (chỉ ghi ở đây)
- chong dùng **đúng RIR vang06** (RT60 0,807 s). Mọi cổng vang của k02 nên báo kèm cột chong; cột này có sẵn trong `do_dieu_kien`.
- **Hai điểm sập đo được**, đều không thuộc FT-4v:
  - TCN trong fu: p0,015 tại mốc.
  - verify HGB khô: điểm 0,05 tại mốc đã được đề cử.
  - FT-4v riêng giữ được p0,66–0,91.
- Nếu k02 làm đặc trưng bền vang cho verify hoặc học lại trọng số fu, nên đo theo đúng bảng 1b / 1c (`chan_doan.py` dùng lại được, chỉ cần đổi tên pkl).
