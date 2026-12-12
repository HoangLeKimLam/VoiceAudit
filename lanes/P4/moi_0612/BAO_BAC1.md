# BAO BAC1 — bảng 7b / 7a / Req 10–11 THEO BẬC sửa (vụng / trung bình / kỹ), công cụ P0

Luồng ĐO + VIẾT BẢNG. Không dựng bản mới, không có cổng qua / trượt. Ghi 06/12 21:50, TRƯỚC khi đo.

## Định nghĩa bậc (đúng `v6/natural/report_natural.py` `by_concealment`)
- Bậc theo KIỂU TỆP: hậu tố `_ky` = kỹ, `_vung` = vụng, kiểu sửa cục bộ còn lại (`ghep_thay`, `ghep_chen`, `xoa_loi`, …) = trung bình.
- Nhóm đa thao tác `da_*` (`meta.muc_che_giau = hon_hop`) báo riêng thành cột «đa».
- Tệp thật (`expected 01`) không có bậc.

## Cách tính (mọi hàm lấy nguyên từ `v6/natural/req_check.py`)
- Bản ghi: `on_dinh.ghi_rec(b, on_dinh.za1(b))` (thước cuối A2X + A1R, higher, tách xoá, 0,5 %), như `build.py so`. vi = natvi (b) không VSS, en = naten. Chạy trong cây `VA_i8du` qua `mt.sh`.
- Tệp bị Constraint chuyển 04: loại như `req_check.evaluate`.
- 7b / 7a theo bậc: `RC.contrib` → `hr`, `nr`, `tp` cộng theo bậc của tệp chứa mối. Dòng sai `fp` không thuộc bậc nào. Báo HAI cách:
  - (i) «chia FP»: FP_bậc = FP_tổng × nr_bậc / nr_tổng; P = tp / (tp + FP_bậc), R = hr / nr, F1.
  - (ii) **«7b không kỹ»** (số chính để đọc) = `RC.metrics` trên tập bỏ mọi tệp kiểu `*_ky`, ngưỡng giữ nguyên. Kèm biến thể chỉ bỏ `xoa_loi_ky` (độ nhạy).
- Req 10 / 11 phần P4 theo bậc: đúng `s5b.p4` (10P4 = ghép + xoá; 11P4 = ghép), chạy riêng trên tệp mỗi bậc; tách thêm 10 ghép / 10 xoá. Bảng «không kỹ» = `s5b.chi` trên tập bỏ `*_ky`.
- Bắt mối xoá theo bậc × fade (`edits[].fade_ms`: 0 / ≤ 5 / ≤ 20 / 30–50) × nguồn (`meta.source` celeb / vox): bắt = có dòng xoá cùng loại trùng `seg_match`.
- Bootstrap «7b không kỹ» vi: 500 lần, tệp thật / tệp sửa lấy riêng, cùng chỉ mục cho 3 nền và cho cả 2 bound (cặp), ngưỡng giữ nguyên ⇒ KTC 90 %, P(≥ 0,65). Như `build.py so`.

## Bound
- nền DU `gt_p4_w6b2m3_<s>_ns005`;
- lưới MULCQG DU `gt_p4_w6b2m3mulcqg_<s>_ns005`;
- nếu đủ 3 nền lúc chạy: A3K vi `gt_p4_w6b2m3mulcqk_<s>_ns005`, LUC `gt_p4_w6b2m3luc_<s>_ns005`. **22:25: phiên chính bỏ hai bound này** vì cả hai trượt cổng nhận; job 02 / 03 đã được rút sang `dem/hang/hoan_0612uu/`.

## Kiểm chéo bắt buộc (lệch thì dừng tìm lỗi)
- Gộp mọi bậc, nền: 7a / 7b / 10 / 11 / 10P4 / 11P4 / 4 phải trùng `dem/N1205_SO_CHI_TIEU_DU.md` (vi 7b 0,4739; 10P4 0,5914 …).
- Gộp mọi bậc, MULCQG: 7a / 7b / 10g / 10x / 11g phải trùng `cache/n1126_gmh/mulcqg/cuoi_A1R_<s>.json` (7b vi TB 0,534).
- Tổng 4 bậc (cách i) phải ra đúng 7b gộp.

## Số đã thấy trước khi đặt
- Chỉ các số gộp ở trên (N1205_SO_CHI_TIEU_DU, N1205_LUOI_DU) và «109 / 502 mối kỹ, bắt 11 %» trong phần giao việc. Chưa thấy số theo bậc nào.

## Ghi chú
- `report_natural.py` của P0 đọc `.tmp_v6/results/engine_<tag>.json` của `v6.engine`; lane không sinh tệp này (bound OOF → `fuse9` → records). Chỉ chạy được nếu dựng engine json giả, nên không chạy; dùng phép tính trên với đúng định nghĩa bậc của nó.
