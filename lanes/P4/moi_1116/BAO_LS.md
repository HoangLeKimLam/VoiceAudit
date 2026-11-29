# LS — không tính điểm cột xoá ở cạnh «đoạn lặng số» (và ghép với cột chấm dày DM3)

Viết 24/11 ~11:05, **TRƯỚC khi có số thước cuối** của các bản dưới. Long 24/11: «tìm cách can thiệp sâu vào kiến trúc có sẵn hoặc tự sáng tạo kỹ thuật mới để kéo các req vượt cổng; không spawn agents».

## Vì sao (đo 24/11, chỉ CPU; mã ở `experts/P4/n1124/day_a1/`)

1. Điểm chấm dày TB 3 lần học LoRA (`_w6b2`, `_w6b2_s1`, `_w6b2_s2`), phép đo thô (đỉnh ±0,5 s > ngưỡng, ngưỡng gộp mọi fold): tệp thật vi có max logit trung vị −5,1; chỉ 7 / 581 tệp vượt +0,6; mối xoá vi trung vị +0,55. Tỉ lệ bắt theo số tệp thật được phép vượt k: k = 3 (ngân sách 0,5 %) 0,42 · k = 5: 0,49 · k = 8: 0,54 · k = 20: 0,65. ⇒ khoảng cách tới chỉ tiêu nằm ở **chưa tới 10 tệp thật**.
2. Xem phổ 7 tệp vi đầu bảng của cột chấm dày (`experts/P4/dem/a1_pho_day/`): `nguyen_ban_0412` (lặng số ~60 ms giữa lời), `nen_cuc_bo_ky_0006` (lặng số 32 ms cắt giữa chu kỳ), `nguyen_ban_0064` (cắt cứng), `nguyen_ban_0247` (lời đang to tắt trong 1 mẫu) — thấy rõ; `vsasv_0017 / 0076 / 0105` (nhạc nền / tiếng tông bật tắt đột ngột) — chưa rõ. en: `nguyen_ban_0125` (đầu bảng) = lời tắt thẳng xuống lặng số.
3. «Đoạn lặng số» = chuỗi mẫu int16 không đổi ≥ 5 ms nằm giữa tệp (`lang_so.py`, 9 010 tệp gốc). Có lời kề bên: tệp thật vi 2 / 581 (đúng 2 tệp ở mục 2), tệp thật en 44 / 679 (43 là EdAcc). Mối xoá có đoạn lặng số trong ±0,15 s: **vi 0 / 502, en 9 / 541** (2 trong 9 đang bắt được).
4. Phép đo «dải sát 8 kHz» (ý tưởng năng lượng tức thời ở dải trống của bản ghi): bắt 0 % ở 0,5 % — tệp vi không có dải trống (chỉ −10 dB so với 5–7 kHz), âm xát tự nhiên lấn át. **Đóng.**

**Số đã thấy trước khi đặt cổng:** đúng 4 mục trên + DM3 thước cuối cũ (#396: 7b vi +0,055, en −0,0165). Chưa thấy số thước cuối nào của LS1 / DL.

## Bản (khai trước, không quét)

Luật LS: với mỗi tệp, mọi đoạn lặng số [t0, t1] (≥ 5 ms, cách đầu / cuối tệp ≥ 50 ms) ⇒ cột xoá = 0 trong [t0 − 0,15 s, t1 + 0,15 s]. Không dùng nhãn, không học, không đổi cột ghép.

- **LS1:** cột xoá ứng viên `h6w6b2m3_<s>` + luật LS.
- **DL:** cột xoá chấm dày `dm3` (dựng lại 24/11 đúng như `9c_10`) + luật LS.

`ghep_thu --col ghep=oof/fbgme3_<s>.pkl:0 --col xoa=oof/{h6w6b2m3ls_<s>,dm3ls}.pkl:1`, thước `tc.py --thuoc cuoi`.

## Cổng natvi (so ứng viên `gt_p4_w6b2m3_{s}_ns005`, TB 3 nền)

1. 7b vi ≥ +0,02 **hoặc** 7b en ≥ +0,02; ngôn ngữ còn lại ≥ −0,01.
2. 7a, 10g, 11g (vi và en) ≥ −0,005.
3. Vu oan vi, en (vg + v03, tổng 3 nền) ≤ +1.
4. Bootstrap gộp 3 nền (lấy lại tệp thật) cột xoá của ngôn ngữ đạt mục 1: P(Δ > 0) ≥ 0,90 (`dm.py boot`).

Cả hai qua ⇒ chọn bản có (7b vi + 7b en) cao hơn. Trượt ⇒ ghi lại, không chỉnh cổng.
Bộ thực tế (mục 5–7 của `BAO_DAY_TB.md`, áp nguyên văn) chỉ chạy cho bản qua natvi; cần quét lặng số và điểm dày trên các bộ đó — việc sau, chưa làm ở đây.

## Ghi chú luật
- Luật LS đổi câu trả lời của cột xoá trên tệp có đoạn bị tắt tiếng hẳn (lặng số): cột P4 sẽ không báo «xoá lời» ở đó. Đây là thay đổi hành vi sản phẩm ⇒ ghi một dòng trong báo cáo lane cho P0 (đoạn lặng số nên là một dấu hiệu riêng, bắt bằng luật chắc chắn 100 %, không cần mô hình).
- Không đụng tập chỉ chấm, không học gì mới.

## Kết quả LS1 / DL — natvi (24/11 11:02, `experts/P4/dem/N1124_LS_TC.md`): **TRƯỢT (không có hiệu lực)**

LS1: 7b vi +0,0000, en −0,0018. DL = DM3 + LS: vi +0,0548 (y như DM3), en −0,0177. Lý do: các khe «lặng» thấy trên ảnh phổ KHÔNG phải lặng số — mẫu vẫn dao động (0412: |x| tới 2 113; `nen_cuc_bo_ky_0006`: |x| ≤ 64 trong khi 1 % khung êm nhất của tệp là 209; en 0125: |x| ≤ 32). Luật «chuỗi mẫu không đổi» không chạm tệp nào trong nhóm đặt ngưỡng. Đọc ảnh 70 dpi là sai; đo mẫu mới đúng. **LS đóng.** Họ «khe dưới sàn nhiễu» là họ lỗ chữ V đã đóng (`LO_CHU_V.md`), không mở lại.

## Phép đo tiếp (24/11 11:20, CPU): cái chặn F1 không phải tệp thật

Giả định loại tệp thật trên cột chấm dày, thước cuối (`experts/P4/dem/N1124_DM3_GIA_DINH.md`): loại 7 tệp vi + 4 tệp en đầu bảng ⇒ **10x vi 0,444 → 0,556, 10x en 0,672 → 0,754 nhưng 7b vi chỉ 0,524 → 0,534, 7b en 0,662 → 0,643.** Bắt thêm được mối mà F1 không lên ⇒ dòng xoá sai tăng theo.
Giải phẫu dòng (`cache/n1118_giai_phau/nat_gt_p4_dm3_vft4v_ns005.pkl`, nền vft4v): dòng xoá của DM3 vi = 223 đúng + 125 sai, trong đó **103 nằm ở mép đoạn ghép** (en: 364 đúng + 196 sai, 170 ở mép đoạn ghép). Ứng viên: vi 48 / 53 dòng sai, en 97 / 105.
Trong các dòng sai ở mép đoạn ghép, thao tác ghép gần nhất đã được báo ĐÚNG (nhóm `ok`): DM3 vi 63 / 103, en 110 / 170; ứng viên vi 23 / 48, en 55 / 97 ⇒ hệ thống báo đoạn ghép rồi báo thêm một dòng «xoá» ngay trên chính đoạn đó. Nguồn: thước cuối bật `TACH_XOA` (dòng xoá và dòng ghép không loại nhau).
Nếu không còn dòng sai ở mép ghép (trần lý thuyết, số nền vft4v): DM3 vi 2·223 / (223 + 22 + 502) = 0,597; en 0,782; ứng viên vi 0,513.

**Số đã thấy trước khi đặt cổng HM:** đúng đoạn trên. Chưa thấy số nào của HM.

## Bản HM (khai 24/11 11:25, trước khi có số) — «hấp thụ dòng xoá vào đoạn ghép đã báo»

Luật giải mã, áp sau A2X, không đổi cột, không đổi ngưỡng: trong một tệp, dòng xoá (via `ranh_gioi_xoa`) có tâm nằm trong [start − 0,3 s, end + 0,3 s] của một dòng ghép (via khác `ranh_gioi_xoa`, level2 `03_ghep_giong_that`) đã được giải mã ra ⇒ bỏ dòng xoá đó. Một giá trị 0,3 s, không quét.

- **HM-UV:** ứng viên `gt_p4_w6b2m3_{s}_ns005` + HM.
- **HM-DM3:** `gt_p4_dm3_{s}_ns005` + HM.

Cổng natvi (so ứng viên, A2X không HM, TB 3 nền): mục 1–3 như trên; mục 4 đổi thành «Δ 7b của ngôn ngữ đạt mục 1 > 0 ở cả 3 nền» (luật giải mã không đổi ngưỡng nên bootstrap tệp thật không phải nguồn nhiễu chính). Báo kèm: số dòng xoá bị hấp thụ, chia đúng / sai.
Lưu ý phạm vi: giải mã A2X là mô-đun của P4 (`experts/P4/n1111/q02_req10_en/wx.py`) nhưng thước cuối là của P0 ⇒ nếu HM qua, phải báo P0 vì đây là đổi cách giải mã lúc ghép cuối (thứ cố định), không tự áp.

## Kết quả HM — natvi (24/11 11:35, `experts/P4/dem/N1124_HM_TC.md`): **TRƯỢT**

UV + HM: 7b vi −0,019, en **−0,093**; DM3 + HM: vi −0,0015, en −0,069 (so DM3). Luật hấp thụ bỏ cả dòng xoá ĐÚNG: tổng 3 nền UV vi 56 đúng / 78 sai, en 286 / 214; DM3 vi 78 / 205, en 365 / 466.
Đọc: hệ thống cũng hay ra một dòng «ghép» phủ lên mối xoá THẬT (en: ~95 trong ~330 mối bắt được mỗi nền) ⇒ nhầm loại xảy ra theo cả hai chiều; «có dòng ghép ở đó» không nói được dòng xoá là sai. Muốn tách loại phải có thông tin riêng cho từng mối (như đầu LOAI), không tách được bằng hình học dòng. **HM đóng.**

## Bản DM3L (khai 24/11 11:45, trước khi có số) — cột chấm dày × đầu phân loại LOAI đã học 22/11

Vì sao khác bước 2 của `BAO_LOAI.md` (đã trượt trên cột ứng viên): hoà vốn F1 phụ thuộc khối lượng dòng sai. Cột ứng viên có 51 (vi) / 101 (en) dòng xoá sai ở mép ghép mỗi nền; cột chấm dày có 103 / 170. LOAI trên cột ứng viên bỏ 35 sai / mất 28 đúng (vi), 58 / 34 (en). Hoà vốn trên DM3: vi (125 + 502) / 223 = 2,8 dòng sai cho mỗi dòng đúng mất; en (196 + 541) / 364 = 2,0. Nếu tỉ lệ bỏ-sai / mất-đúng giữ như cũ và khối lượng sai gấp đôi ⇒ dự đoán: **en có lãi, vi hoà hoặc lỗ nhẹ**. Không GPU: điểm dày `_loai` đã có cho 9 010 tệp.
**Số đã thấy trước khi đặt cổng:** các số trên + kết quả LOAI cũ. Chưa thấy số nào của DM3L.

- **DM3L:** cột xoá `dm3` × min(1, 2r) trong ±7 khung quanh mỗi đỉnh (đúng hàm `ap_dung` của `experts/P4/n1122/loai/ap.py`, không đổi tham số).
- **DM3L-en (phụ, khai trước):** tệp vi = cột `dm3`, tệp en = cột DM3L. Ngưỡng và giải mã theo ngôn ngữ ⇒ số = vi của DM3 + en của DM3L.

Cổng natvi (so ứng viên `gt_p4_w6b2m3`): mục 1–3 như đầu tệp; mục 4 = lãi 7b cùng dấu ở cả 3 nền cho ngôn ngữ đạt mục 1. Qua ⇒ còn phải qua bộ thực tế (mục 5–7 `BAO_DAY_TB.md`; DM3V đã trượt ở đó vì vu oan tệp thật vi ngoài miền) trước khi đề nghị nhận.

## Kết quả DM3L — natvi (24/11 11:50, `experts/P4/dem/N1124_DM3L_TC.md`): **QUA**

| so ứng viên W6B2M3 (TB 3 nền) | vi | en |
|---|---|---|
| 7b | **+0,0419** (0,4695 → 0,5114; theo nền +0,032 / +0,047 / +0,046) | +0,0020 (0,6783 → 0,6803; theo nền 0,681 / 0,679 / 0,681, cả 3 ≥ 0,65) |
| 10x (báo thêm) | +0,0385 (0,342 → 0,381) | −0,0049 |
| 7a / 10g / 11g | +0,0005 / +0,0026 / +0,0021 | −0,0035 / −0,0026 / +0,0007 |
| vu oan vg + v03 (tổng 3 nền) | 29 → 27 | 40 → 40 |
| Req 4 | 5,56 % → 5,44 % | 3,03 % → 2,98 % |

Cổng: 1 ✅ (vi +0,0419; en ≥ −0,01) · 2 ✅ (thấp nhất −0,0035) · 3 ✅ · 4 ✅ (vi dương ở cả 3 nền).
Giải phẫu (TB 3 nền, `cache/n1118_giai_phau/nat_gt_p4_dm3l_*`), DM3 → DM3L: dòng xoá sai ở mép ghép vi 103 → 39, en 168 → 86; dòng đúng vi 223 → 191, en 364 → 332. Tỉ lệ bỏ-sai / mất-đúng: vi 2,0 (dưới hoà vốn 2,8 ⇒ vi thua DM3 0,013), en 3,0 (trên hoà vốn 2,0 ⇒ en hơn DM3 0,0185) — đúng dự đoán khai trước.
Bản phụ DM3L-en (vi = DM3, en = DM3L; số ghép từ hai bảng, chưa chạy riêng): 7b vi 0,5243 (+0,0548), en 0,6803 (+0,0020) ⇒ cũng qua mục 1–3; tổng 7b cao hơn DM3L. Theo luật chọn đầu tệp thì bản phụ đứng trước, nhưng DM3 chỉ-vi đã trượt bộ thực tế (DM3V) ⇒ bộ thực tế chạy cho **DM3L** trước.

Bộ thực tế (mục 5–7 `BAO_DAY_TB.md`, ngôn ngữ đạt mục 1 = vi): job `9i_10_loai_ttday` (GPU, chấm dày `_loai` trên 18 bộ) → `9i_20_dm3l_tt` (CPU; `experts/P4/n1124/day_a1/dm3l_tt.py` + `dm_tt.py cong --ra dm3l`) → `experts/P4/dem/N1124_DM3L_THUC_TE.md`. Báo thêm ngoài cổng: tệp dài vi (vu oan, xoá).
Chưa đạt chỉ tiêu nào mới: 7b vi 0,511 < 0,65; 10x vi 0,381, en 0,613 < 0,78.

## Kết quả DM3L — bộ thực tế (24/11 12:24, `experts/P4/dem/N1124_DM3L_THUC_TE.md`): **TRƯỢT**

Mục 5 ❌ (ICSI en vu oan 5 → 7 / 100; catlang_B 2 → 1 / 23) · 6a ❌ (xoá vi gộp 122 → 139 / 553 nhưng ô tăng / giảm 4 / 9, p 0,95) · 6b ✅ (vu oan vi 43 → 47 / 1 590, en 24 → 29 / 1 078) · 7 ❌ (6 ô tụt).
Ô đổi (vi): lãi tệp dài xoá 8 → 19 / 50, tách kênh xoá 49 → 67 / 184, sửa tay mô phỏng 0 → 3 / 7; lỗ ở kênh: amrwb xoá 11 → 7, zalo 5 → 2, app gọi 5 → 3, catlang_B 6 → 4 / 20, vang trước en 8 → 5 / 33. Vu oan tệp thật ngoài miền vi y hệt DM3V: vlsp2 2 → 6 / 150, fosd 0 → 3 / 150, datahive 0 → 1 ⇒ đầu LOAI không chạm loại lỗi này (nó chưa từng thấy tệp thật) — đúng chỗ KC (`BAO_KC.md`, đang học) nhắm tới. Lỗ ở ô kênh là của chính cột chấm dày (DM3V có cùng ô tụt), KC không được thiết kế cho nó.
**DM3L không được đề nghị nhận.** Ứng viên vẫn FBGME3_W6B2M3.
