# Hướng nâng các chỉ tiêu chưa đạt + rà các chỉ tiêu lạc quan / không ổn định (26/11/2026)

Long 26/11: «cấm spawn agents, tìm hướng nâng cho toàn req chưa đạt» + «check lại những req quá lạc quan và không ổn định, tìm hướng ổn định lại». **Chỉ đề xuất — chưa chạy job nào.** Phép đo duy nhất chạy hôm nay cho tài liệu này: `experts/P4/n1126/kiem/vss_co.py` (CPU, đọc bound có sẵn).

Nền: ứng viên FBGME3_W6B2M3 (`experts/P4/dem/UNG_VIEN_2211.md`). Hướng đã đóng không nhắc lại: DAY_TB, LOAI, RT, G6 / G6N, C2, DM3L, KC, LS, HM, dải 8 kHz, B4V, GMH (CONTEXT #392–#420).

---

## Phần A — Chỉ tiêu đang «đạt» nhưng lạc quan hoặc không ổn định

### A1. Mọi số tiếng Việt phụ thuộc việc bỏ tệp thật VSS khỏi thước (rủi ro lớn nhất)

Thước cuối đặt ngưỡng trên 570 tệp thật vi **không VSS**; 354 tệp thật VSS bị bỏ. P0 chưa kết luận (đang chờ hai phiếu nghe mù). Đo 26/11 (`cache/n1126_kiem/vss_co.json`, TB 3 nền) nếu P0 phán VSS là sạch và phải tính:

| Chỉ tiêu vi | Thước hiện tại (bỏ VSS) | Tính cả VSS | Cần |
|---|---|---|---|
| 7a F1 ghép | 0,817 ✅ | **0,797 ❌** | 0,80 |
| 7b F1 xoá | 0,469 | 0,357 | 0,65 |
| 10 mốc ghép | 0,713 | 0,698 | 0,78 |
| 10 mốc xoá | 0,342 | 0,257 | 0,78 |
| 11 IoU ghép | 0,810 ✅ | 0,824 ✅ | 0,80 |
| Req 4 | 5,56 % | 8,5 % (riêng tệp VSS 13,6–15,3 %) | 3 % |

⇒ 7a vi «đạt» chỉ đúng khi P0 chấp nhận loại VSS. Đây là quyết định của P0, không phải của mô hình.

### A2. Biên mỏng trên chính natvi / naten

| Ô đang đạt | TB | Theo nền | Biên | P(đạt) bootstrap | Ghi chú |
|---|---|---|---|---|---|
| 7a vi | 0,817 | 0,817 / 0,809 / 0,825 | +0,017 | 0,96 | nền yếu nhất chỉ dư 0,009 |
| 11g vi | 0,810 | — | +0,010 | 0,88 | chỉ tính trên dòng đã trùng |
| 7b en | 0,678 | 0,674 / 0,701 / 0,660 | +0,028 | 0,95 | sàn nhiễu thước cột xoá en ±0,05–0,09; ngưỡng do 2–3 tệp thật quyết định |
| 10g en, 7a en, 11g en | 0,831 / 0,860 / 0,852 | — | ≥ +0,05 | 1,00 | chắc |
| Req 4 en | 3,03 % | — | thừa 1 tệp | 0,50 | chưa đạt, đồng xu |

Thêm: chưa quyết **nền nào được giao**. Giao một nền thì số của nền đó mới là số thật (7b en 0,660 nếu là `vft4vs2`).

### A3. Lạc quan do chọn trên cùng một bộ đo

- Từ 21/10 natvi / naten đã dùng cho hơn 100 quyết định cổng. Không còn bộ nào chưa đụng tới để xác nhận.
- Bằng chứng không chuyển giao (ứng viên, bộ thực tế nền vft4v):
  - bắt xoá vi: natvi 34 % → tệp dài vi 8/50 = 16 %, kênh gốc 12/40 = 30 %, tách kênh 27 %;
  - **báo nhầm tệp thật vi**: natvi 1,2 % (phần P4) → tệp dài vi 6/52 = 11,5 %, bộ kênh (tệp gốc) 5/43 = 11,6 %, YODAS2 7/135 = 5,2 %; en ICSI 5/100.
  ⇒ ngân sách 0,5 % / kênh chỉ đúng trên clip ngắn natvi. Ngoài miền, báo nhầm thật cao gấp 4–10 lần.
- Tập sửa tay: mỗi ô 14–24 ca, ngưỡng 60 % lệch nhau 1–2 ca (vi thay 14/21). Khoảng Wilson rộng ±20 điểm ⇒ không kết luận được đạt hay trượt. Bộ mô phỏng sửa tay chỉ 15–40 % ⇒ bộ do Claude sửa có thể dễ hơn tay người thật.

### A4. Bộ đo báo nhầm vi ngoài miền đã bị nhiễm

Bước TR (trong cột ghép ứng viên) học trên `p4_hn_vi` = gộp mọi `p4_that_ngoai_*` vi (kể cả `vlsp2`, `fosd2`). README bộ đó ghi không được dùng lại để đo báo nhầm, nhưng bảng thực tế vẫn dùng. Số báo nhầm vi ngoài miền của cột ghép vì thế thấp hơn thực tế.

### Hướng ổn định (xếp theo lợi ích / chi phí)

| # | Việc | Tác dụng | Chi phí |
|---|---|---|---|
| S1 | **Nhận A1R** (bộ chọn mép học lại, #419) sau khi qua bộ thực tế | 11g vi 0,810 → 0,833 (biên +0,010 → +0,033), 11g en +0,015, 10g en +0,008, 7a +0,001 / +0,003; không thêm / bỏ dòng | CPU ≈ 1 h |
| S2 | **Giao bản gộp 3 nền** (TB cột của vft4v / s1 / s2 trước giải mã) thay vì một nền | bỏ rủi ro «nền yếu»; phương sai ngưỡng giảm như bước gộp 3 seed LoRA đã làm cho 7b en | CPU: `ghep_thu` 1 bound + thước cuối + bootstrap; phải đo trước, chưa có số |
| S3 | **Bộ xác nhận chưa đụng tới**: dựng `p4_xacnhan_{vi,en}` bằng đúng bộ sinh của P0 trên người nói mới (tệp thật `p4_hoc_am_ngoai` vi 1 636 tệp chưa vào ứng viên; en lấy phần chưa dùng), chấm ứng viên ĐÚNG MỘT LẦN | cho con số không bị chọn; từ đó mọi cổng nhận phải qua cả bộ này | CPU dựng bộ + GPU chấm ≈ nửa ngày |
| S4 | **Bộ báo nhầm vi sạch**: dùng 1 636 tệp vi `p4_hoc_am_ngoai` làm bộ đo báo nhầm ngoài miền (B4V không được nhận nên ứng viên chưa học chúng); từ nay cấm học trên bộ này | sửa A4; số Req 4 ngoài miền đáng tin | GPU chấm ≈ 1–2 h |
| S5 | **Báo cáo kèm khoảng tin cậy**: mỗi ô ghi TB, nền thấp nhất, khoảng bootstrap 90 %, P(đạt); xếp «chắc / mỏng / đồng xu»; ô sửa tay ghi khoảng Wilson | P0 thấy đúng độ chắc; tránh báo «đạt» rồi rớt khi đo lại | CPU, mã bootstrap có sẵn (`n1122/bs_ghep`) |
| S6 | **Xin P0 chốt 3 điều**: (i) VSS tính hay bỏ; (ii) nền nào / bản gộp được giao; (iii) cỡ tập sửa tay ≥ 140 ca / ô nếu muốn phân giải 60 % | gỡ các chỗ số đổi theo quyết định chứ không theo mô hình | Long quyết việc gửi |

---

## Phần B — Hướng nâng cho từng chỉ tiêu chưa đạt

### B1. Dữ liệu dương «xoá trong lời, fade 20–50 ms» sinh trực tuyến (7b vi, 10x vi / en, sửa tay xoá)

- **Cơ chế lỗi (đo 18/11):** fade là trục mạnh nhất. Mối xoá vi fade 0 ms bắt 49 %, fade 30–50 ms bắt 13 %. Nhóm fade ≥ 20 ms = 40 % số mối, 49 % số trượt, 60–66 % nhóm «không ứng viên». Bắt hết nhóm này ⇒ 7b vi 0,743, en 0,790. Gần như mọi mối vi nằm trong lời (chỉ 2 / 502 ở khoảng lặng).
- **Chỗ chưa ai làm:** bảng học chỉ có ≈ 340 mối vi thuộc nhóm này. Mọi lần học trước thêm mẫu ÂM (B2, B4V, H1 sinh đôi, HN) hoặc tăng cường kênh (C2); chưa lần nào thêm mẫu DƯƠNG đúng nhóm khó. `FT8_ONLINE` là trích đặc trưng trực tuyến, không phải sinh sửa trực tuyến.
- **Việc:** mỗi bước học tự sinh mối xoá mới bằng đúng bộ sinh của P0 (`v6/natural`, cắt ở ranh giới từ, crossfade 20–50 ms, trong lời) trên tệp thật của fold học + bản sinh đôi chưa cắt làm âm (khuôn H1) để mô hình không học «có chỗ ngắt ⇒ xoá». 3 seed, cùng cấu hình W6B2.
- **Kỳ vọng:** nhóm fade ≥ 20 ms từ 0,13–0,22 lên 0,30–0,35 ⇒ 7b vi ≈ 0,54–0,57, 10x vi ≈ 0,42–0,46. Chưa tới 0,65 một mình.
- **Rủi ro:** (i) học trùng bộ sinh của bộ đo ⇒ số natvi lạc quan — bắt buộc đo thêm trên S3 và tập sửa tay; (ii) 25/10 học thêm mối nối khớp từng làm cột ghép tụt — lần này chỉ đụng cột xoá.
- **Chi phí:** viết bộ sinh trực tuyến ≈ 1 ngày; học 15 lượt ≈ 22 GPU-h trên 2 card.

### B2. Thành viên phân giải thời gian cao cho vùng crossfade (bổ trợ B1)

- w2v-BERT ra khung 20 ms; crossfade 20–50 ms chỉ chiếm 1–2 khung. Trong vùng fade có hai tín hiệu lời chồng nhau (hai đường cao độ cùng lúc), dấu này nằm dưới độ phân giải của mọi thành viên hiện có.
- **Việc:** mạng nhỏ trên dạng sóng / mel bước 5 ms, học trên dữ liệu B1, vào chồng H6 như một thành viên mới. Chỉ làm khi B1 có bộ sinh.
- **Kỳ vọng:** chưa có số; cổng bước 0 = AUC riêng trên nhóm fade ≥ 20 ms > thành viên ft (0,931 vi) hoặc tương quan thấp với ft.

### B3. Cột chấm dày từ mô hình B4V, chỉ tiếng Việt (7b vi, 10x vi — rẻ nhất)

- DAY_TB (+0,055) và DM3L (+0,042) qua natvi nhưng trượt bộ thực tế vì báo nhầm tệp thật vi ngoài miền. B4V học đúng loại mẫu đó (báo nhầm vi 29 → 27) nhưng chỉ được đo trên cột neo ứng viên, nơi nó vô ích. **Chưa ai đo cột chấm dày dựng từ B4V.**
- **Việc:** chấm dày `_w6b4v` (seed 0, mô hình đã có) trên natvi + 18 bộ thực tế, dựng cột dày vi (en giữ ứng viên vì B4V làm tụt en), chạy cổng natvi + thực tế. Qua thì mới học seed 1, 2.
- **Kỳ vọng:** 7b vi ≈ 0,51–0,52, 10x vi ≈ 0,44. Rủi ro: ô kênh vi xoá (lỗi riêng của cột dày, n = 40).
- **Chi phí:** GPU ≈ 3 h cho sàng lọc.

### B4. 10 mốc ghép vi: gói G6NT + A1R + loại tệp thật có vết (cần Long nghe 24 tệp)

- 60 % phần thiếu là dưới ngưỡng; cột ghép 6 s (G6NT) là thứ duy nhất nâng được nhóm này (+0,032) nhưng báo nhầm +12, dồn vào các tệp thật có vết gián đoạn thấy trên phổ.
- Giả định loại 24 tệp đầu bảng (#413): G6NT 0,770. Cộng A1R (+0,006 đo trên ứng viên; chưa đo trên G6NT) ⇒ **≈ 0,776**, sát 0,78. Thêm phần «ra nhầm dòng xoá» (≈ 25 thao tác / nền, chưa định giá) thì có cửa chạm 0,78.
- **Điều kiện:** P0 phải đồng ý loại các tệp đó (nhãn «thật» sai). Danh sách nghe đã có: `experts/P4/dem/N1124_DANH_SACH_NGHE.md`. Số là lạc quan (tệp được chọn vì mô hình chấm cao). Đính chính #413: «không việc nghe nào làm req đổi trạng thái» đúng khi chưa có A1R; nay 10g vi là ô duy nhất có thể đổi, ở mức sát ngưỡng.
- **Việc trước tiên (CPU):** đo A1R trên bound G6NT + giả định T5D; định giá bể «nhầm loại».

### B5. Req 4 en: trả lại 1 tệp bằng cách chạy dưới ngân sách ở en

- Req 4 en 20/660, thừa đúng 1 tệp; phần P4 là 7–9 tệp. Hạ ngân sách kênh xoá hoặc ghép en từ 0,5 % xuống ≈ 0,35 % trả được 1–2 tệp.
- **Đổi lại:** 7b en đang dư 0,028 và nhiễu ±0,05 ⇒ có thể đổi một ô đạt lấy một ô đạt khác. Phải định giá trước (CPU, quét ngân sách en trên bound có sẵn).
- Req 4 vi (5,56 %): phần P4 chỉ 1,1–1,2 %; P4 về 0 cũng còn ≈ 4,4 %. **Không có hướng trong lane**; cần P0 xem các kênh khác.

### B6. Nhóm điều kiện: không còn hướng trong lane cho «xoá qua kênh ứng dụng»

- Qua codec ứng dụng, điểm mối xoá vi tụt từ 0,84 xuống 0,01–0,03 lần ngưỡng. C2 (học có tăng cường kênh) không đổi một ca nào (5/40 → 5/40). Dấu vết của mối xoá bị codec xoá mất; học thêm không lấy lại được.
- Ô vi chỉ có 40 mối, mức gốc bắt 12: ngưỡng ×0,6 là 8 ca, hiện 5–6 ca ⇒ thiếu 2–3 ca, nằm trong nhiễu.
- **Đề nghị:** báo P0 hai việc — (i) xác nhận bộ nào tính vào chỉ tiêu; (ii) ô xoá-qua-codec cần mẫu lớn hơn hoặc mục tiêu riêng. Phần ghép qua kênh đã đạt (×0,6–0,8).

### B7. Tập sửa tay: đi theo B1 và B4, không có hướng riêng

- Ca trượt nằm sát ngưỡng (z trung vị 0,98–1,0). «Sát ngưỡng thành bắt» ⇒ vi 73 / 67 / 54 %, en 58 / 67 / 56 %. Tức là cùng đòn bẩy với 7b / 10g, cộng việc P0 loại tệp thật có vết.
- Không được học trên tập này. Việc cần làm là S6 (iii): cỡ mẫu.

---

## Thứ tự đề nghị

1. **S1 + S5** (CPU, trong ngày): nhận A1R nếu bộ thực tế không tụt; bảng chỉ tiêu có khoảng tin cậy.
2. **B3** (GPU ≈ 3 h): rẻ, dùng lại mô hình hôm nay.
3. **B4 bước CPU** + Long nghe 24 tệp (nếu Long muốn theo 10g vi).
4. **S2, S3, S4** (ổn định thước): nên xong trước khi mở B1.
5. **B1 (+ B2)**: hướng lớn duy nhất còn lại cho 7b / 10x; 2–3 ngày.
6. **S6 / B5 / B6**: các điểm cần P0, Long quyết gửi hay không.

Không hướng nào ở trên, kể cả cộng lạc quan, đưa 7b vi tới 0,65 hay 10x tới 0,78: B1 + B3 cộng lại ≈ 0,57–0,60 cho 7b vi.
