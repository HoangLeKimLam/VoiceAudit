# GMH — học lại bộ chọn mép dòng ghép trên nền hiện tại (26/11/2026)

Long 26/11: «2 cái req còn cột vi chưa đạt, làm luôn đi». Hướng này nhắm **10 mốc ghép vi** (0,713 → cần 0,78). Chỉ CPU.

## Vì sao

- Giải phẫu ứng viên W6B2M3 (`cache/n1118_giai_phau/nat_gt_p4_w6b2m3_*`): mỗi nền 885 thao tác ghép vi, đạt 623–643. Cần thêm ≈ 59 / nền. Bể «đã vượt ngưỡng mà vẫn trượt»: lệch mép 50–65 (gần như luôn chỉ sai MỘT mép), nhầm loại 23–27, không ra dòng 16–20.
- Bộ giải mã A2X chọn mép bằng HGB (A1, `giai_ma_hoc`) học **10/11 trên `gt_p4_vft4v_ns004`** — cột ghép cũ ở ngân sách 0,4 %. Cột ghép hiện tại (fbgme3 = TR3 + bg + MEPD) khác hẳn, mà đặc trưng của A1 lấy chính từ cột này ⇒ mô hình chọn mép đang lệch miền.
- Trần tập đề cử A1 đo 10/11 (`dem/N1011_K07_REQ10.md`): CÓ đề cử đạt cả hai mép ≤ 0,5 s ở 99 % dòng vi, bộ chọn mới đạt 91–93 %.

## Nhánh (định trước)

- **A1R**: `giai_ma_hoc.hoc` (HGB hồi quy IoU, cấu hình khoá 09/11) học lại trên `gt_p4_w6b2m3_<s>_ns005` @ 0,5 %, mỗi nền một mô hình, OOF theo fold người.
- **A1R10**: A1R + đầu P(Req 10) của k07 (`req10.hoc`, cùng nền), điểm = P(Req 10) + IoU dự đoán (`diem = pi`, như k07 10/11).
- **GOC**: dựng lại ứng viên bằng cùng mã — phải khớp `cuoi_gt_p4_w6b2m3_*` tuyệt đối, nếu không thì không dùng số nào.
- Không thêm / bỏ dòng ⇒ tệp bị báo và vu oan không đổi theo cấu tạo.

## Cổng (viết 26/11 TRƯỚC khi có số; mã `experts/P4/n1126/gmh/gmh.py cong`)

So ứng viên W6B2M3, thước cuối 3 nền, từng nhánh:
1. 10g vi TB ≥ +0,02 và dương ở cả 3 nền.
2. 7a vi / en, 11g vi / en, 10g en, 7b vi / en ≥ −0,005.
3. Vu oan vi / en (vg + v03, tổng 3 nền) không tăng.

Qua natvi ⇒ chạy bộ thực tế (ô bắt không tụt > 2 điểm % và > 1 tệp) rồi mới đề nghị Long nhận. Hai nhánh cùng qua ⇒ chọn nhánh 10g vi TB cao hơn.

## Chuỗi job (`experts/P4/dem/hang/cho/9g4_*`, CPU)

`9g4_1{0,1,2}_hoc_<s>` → `9g4_2{0,1,2}_do_<s>` → `9g4_30_cong` → `dem/N1126_GMH_TC.md`.

## Kết quả (26/11 09:52, `dem/N1126_GMH_TC.md`)

- GOC khớp ứng viên tuyệt đối.
- **A1R TRƯỢT mục 1**: 10g vi 0,7130 → 0,7186 (+0,003 / +0,002 / +0,011). Mọi chỉ số khác không giảm: 11g vi +0,023, 11g en +0,015, 10g en +0,008, 7a +0,001 / +0,003, vu oan y nguyên ⇒ cải thiện thuần, có thể nhận riêng nếu bộ thực tế không tụt (chưa chạy).
- **A1R10 TRƯỢT**: 10g vi +0,003.
- Kết luận: bộ chọn mép không phải đòn bẩy cho 10g vi (trần đề cử 0,99 nhưng HGB không chọn ra được).
