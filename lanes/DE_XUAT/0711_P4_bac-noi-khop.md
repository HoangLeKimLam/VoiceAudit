# Đề xuất: thêm bậc «nối khớp dạng sóng» vào bộ chấm, báo 7b theo bậc, và học lại tầng SSL cho mối nối — 07/11/2026

- **Lane / người đề xuất:** P4 (Long).
- **Muốn đổi gì:** (1) thêm vào bộ chấm chung một bậc sửa «nối khớp dạng sóng» (cách trình biên tập thật nối: điểm cắt ở điểm qua 0, crossfade chồng lấn 5–20 ms, khớp RMS) và báo Req 7a / 7b **theo bậc** (thường · kỹ · vụng · nối khớp); (2) đặt chỉ tiêu 7b riêng cho bậc «kỹ» và «nối khớp», hoặc ghi chúng là bậc khó báo riêng; (3) P0 cân nhắc học lại tầng SSL (FT-2) cho kênh `ghep` / `xoa` có tăng cường mối nối khớp, vang và băng hẹp.
- **Vì sao:** số OOF hiện tại của kênh 03 lời thật **lạc quan**, vì bộ sinh của nhóm chỉ có cắt cứng, fade-out–fade-in hoặc crossfade không khớp dạng sóng.

## Số đo (OOF theo fold người nói, ngân sách 0,5 %/kênh, tệp nguồn natvi / naten thật không VSS)

| bộ chấm | arm | vi thay | vi chèn | vi xoá | en thay | en chèn | en xoá |
|---|---|---|---|---|---|---|---|
| natvi / naten (bộ sinh nhóm) | verify_v1 | 62 % | 57 % | 31 % | 85 % | 87 % | 42 % |
| **nối khớp dạng sóng** (`p4_xoakhop_mophong`, 445 ca) | fuse1 | 11 % | 21 % | **2 %** | 26 % | 26 % | **0 %** |
| | verify_v1 | 14 % | 21 % | **7 %** | 30 % | 29 % | **4 %** |
| ghép khác người, nối khớp (`p4_khacnguoi_mophong`, 298 ca) | verify_v1 | 19 % | 17 % | – | 47 % | 54 % | – |

Bảng gốc: `experts/P4/dem/MOPHONG_fcombo_p4_{xoakhop,khacnguoi}_mophong.md`; mã sinh `experts/P4/mo_phong_tay.py --kieu sox|khacnguoi`; chi tiết `CONTEXT.md` §19.D.

**Trong tầm P4 đã thử và không cứu được bậc này** (CONTEXT §19–§20, `lanes/P4/NGHIEN_CUU_2510.md` §8):
- học kiểm chứng viên thêm 4 361 ca nối khớp (`kpcombo`): xoá nối khớp vẫn 7 % / 3 %, ghép sạch vi 7a tụt 0,648 → 0,536;
- detector chỉ biên trên khung XLS-R L12 đóng băng, có / không tăng cường (`bien_v2a`, `bien_v2k`): xoá nối khớp 2–7 %;
- đặc trưng ngôn điệu, đề cử tương đối, chọn tầng SSL khác: đều kém `verify_v1`.

Kết luận: với đặc trưng hiện có (44 số đo tay, khung L12 đóng băng, điểm fuse1), mối xoá nối khớp **không tách được** khỏi tệp thật. Mô hình đang bắt bất liên tục băng rộng tại seam (nhiều ở > 3,4 kHz; lọc 100–200 Hz không hại, băng 300–3 400 Hz hại ×0,4–0,5 — `DIEU_KIEN_*_loc.md`); nối khớp, vang và codec băng hẹp xoá đúng tín hiệu đó. Tài liệu ngành cùng chiều: chưa có benchmark nào chấm xoá lời người thật; hệ thắng ADD 2023 track 2 chỉ đạt F1 đoạn 0,61–0,74 trong miền (`lanes/P4/nghien_cuu_2510/`).

**Đo thêm 08/11 — bộ sinh của nhóm không cắt ở khoảng lặng:** mức năng lượng ±40 ms quanh mối xoá so với phân vị 95 % mức khung của tệp (natvi / naten, cfg goc): chỉ **1,0 % (xoá thường vi) – 16,2 % (xoá kỹ en)** mối nằm ở mức < −30 dB (lặng); trung vị chỉ −7 … −13 dB (giữa dòng lời). Mô tả «thường = cắt giữa khoảng lặng» trong `lanes/P4/CLAUDE.md` §4 / `BAT_DAU.md` §8 vì vậy **không khớp dữ liệu** (P4 không sửa tệp đó — đề nghị P0 sửa câu chữ). Người sửa thật cắt ở khoảng lặng (bộ kiểu người của P4: 84–97 % mối trong lặng, `lanes/P4/NGHIEN_CUU_0711.md` §3) → bậc «cắt giữa lặng» là bậc còn thiếu trong bộ chấm, không chỉ là bậc khó thêm.

## Ghép thử

Đề xuất không đổi cột điểm nào, nên `ghep_thu` không đổi. Thêm bậc vào bộ chấm làm **giảm** số 7a / 7b báo ra (bậc mới khó hơn), không ảnh hưởng vu oan.

## Ảnh hưởng tới lane khác

- P0: thêm một kiểu sinh vào `v6/natural/build_natural.py` (có thể chép từ `mo_phong_tay.py --kieu sox`), chấm lại; nếu học lại FT-2 thì mọi lane dùng khung chung phải chấm lại.
- P5: mối nối của đoạn chèn giọng máy cũng có thể nối khớp — cùng bậc khó, nên báo theo bậc giống P4.
- P1: hồ sơ không đổi.

## Cách quay lại nếu không ổn

Bậc mới chỉ là thêm một nhóm trong bảng báo; bỏ nhóm đó là về như cũ. Học lại FT-2 giữ checkpoint cũ.

## P0 duyệt

09/11/2026 · **ĐỒNG Ý (1)** báo 7a / 7b theo bậc (thường · kỹ · vụng · nối khớp · cắt giữa lặng — `p4_xoakhop_mophong`, `p4_catlang_B`) trong báo cáo P4; **(2)** chỉ tiêu 7b chính thức tính trên bộ sinh chung, bậc nối khớp / cắt giữa lặng báo riêng là bậc khó (mốc nội bộ `lanes/P4/MOC_TRUNG_GIAN.md`), không gộp; **(3)** chưa đổi `build_natural.py` của P0 (học lại FT-2 cho mọi lane để sau). Nhãn «rút lặng» (chỉ rút ngắn khoảng lặng, không mất tiếng nào) chốt = **01** (không phải xoá lời), dùng làm âm cứng. Long (P4) duyệt thay P0 — P0 đã uỷ quyền toàn quyền cho Long (Long báo Claude 09/11/2026).
