# BAO ssl_ghep — w2v-BERT 2.0 đóng băng cho CỘT GHÉP (cột 0): 10g / 7a

Agent `ssl_ghep`, 16/11. Mã: `experts/P4/n1116/ssl_ghep/`. Cache: `experts/P4/cache/n1116_ssl_ghep/`.

## 0. Cổng — đặt TRƯỚC khi xem số probe (ghi 16/11, trước job GPU đầu tiên)

**Bảng tâm**: (a) ứng viên cột ghép của TR3 = `cache/n1115_tr_zip/zc/h32_bag3/ung.pkl` (bảng mà `day.py day` dùng cho `h32tr3_<s>`; nhãn `y` = cách mốc ghép ≤ 0,1 s); (b) mốc ghép thật (`C.joints2(meta)[0]`) mọi tệp nat gốc vi / en; (r) âm ngẫu nhiên = hàng `nhom b, y 0` của `n1116_ssl_lon/tam.pkl` (chỉ ĐỌC đặc trưng `f_w2vbert.npy` của họ, không ghi). Đặc trưng / đầu nhỏ = y hệt `ssl_lon` (w2v-BERT 2.0 tầng {6, 10, 14, 18}, ±25 khung, `dau()`), OOF 5 fold theo người (`it["fold"]`), 1 seed, 6 epoch.

**G1 (probe, trên (a) vi, bỏ tệp thật VSS, chỉ ứng viên có p nền `vft4vh` > 2e-4 — đúng tập `thanh_vien.gop` dùng)**:
- S0 = logit nền + `he_so`(wh, zf) (đúng công thức gộp muộn của TR3, λ 0,5); S1 = S0 + số hạng của w2b (cùng công thức, thêm 1 thành viên).
- **Qua G1 nếu AUC(S1) − AUC(S0) ≥ +0,01 (vi) và AUC(probe một mình) vi ≥ 0,80.** Báo kèm AUC wh, zf, nền; Pearson(probe, zf); en báo riêng (không vào cổng).
- Không qua → dừng (không chạy ghep_thu). Không chọn siêu tham số sau khi xem số; nếu thử biến thể thì ghi rõ «chọn sau».

**Cổng nhận (bước 3, so TR3, thước cuối `tc.py --thuoc cuoi`, 3 seed)**: cột ghép vi = gộp muộn (wh, zf, **w2b**) trên nền `vft4vh`, còn lại y hệt `day.py day` (en cột 0 = W giữ nguyên); cột xoá giữ `oof/h6i8f_<s>.pkl:1`.
- 10g vi TB ≥ +0,02 và không seed nào giảm > 0,01;
- 7a vi không giảm > 0,005 (TB);
- vg vi (tổng 3 seed) ≤ +1;
- en báo riêng.

**Bản phụ đặt trước (ghi trước khi xem số probe, sau giải phẫu §1)**: **W2G0** = như W2G nhưng cổng `g = 0` (thành viên chạy trên MỌI đỉnh > 2e-4, không chỉ đỉnh có p nền ≥ 0,1), kèm đối chứng **G0** = TR3 với `g = 0` (không w2b) để tách hiệu ứng cổng khỏi hiệu ứng w2b. Lý do: §1 cho thấy 40–46 % thao tác vi trượt vì dưới ngưỡng có p nền < 0,1 quanh mép → cổng g 0,1 chặn mọi thành viên. Cùng cổng nhận như W2G (so TR3). Bản chính vẫn là **W2G** (g 0,1, y hệt TR3 + w2b).

## 1. Giải phẫu 10g (TR3, thước cuối, A2X @ 0,5 %) — CPU

Mã `experts/P4/n1116/ssl_ghep/giai_phau.py` (nhóm của `k07_req10.loai`, chạy lại Ctx9 thước cuối + A2X; 10g tái lập đúng `tc.py`: 0,6972 / 0,6870 / 0,6655). vi = (b) không VSS, 885 thao tác ghép không Constraint 04; τ ghép vi ≈ 0,975–0,992.

| nhóm (vi, % 885 thao tác) | vft4v | vft4vs1 | vft4vs2 |
|---|---|---|---|
| **đạt 10g** | 69,7 | 68,7 | 66,6 |
| **không dòng, max cột 0 quanh mép < τ** (z < 1) | **18,8** | **19,0** | **20,9** |
| — trong đó 0,5–1 × τ | 8,4 | 9,3 | 11,5 |
| — < 0,25 × τ | 9,2 | 8,6 | 8,7 |
| không dòng dù đỉnh ≥ τ (mat_dong) | 2,5 | 3,2 | 1,8 |
| nhầm loại (dòng xoá trên chỗ ghép) | 2,4 | 3,1 | 3,4 |
| **có dòng giao nhưng lệch mép > 0,5 s** (lech_*) | **6,7** | 6,1 | 7,3 |

- Lệch: 93–97 % chỉ MỘT mép sai; |sai| trung vị 1,25–1,46 s, chỉ 33–38 % ≤ 1 s; 37–48 % mép sai có đỉnh ≥ τ trong ±0,5 s quanh mép thật (đỉnh có nhưng giải mã ghép cặp đỉnh khác).
- Dưới ngưỡng: 40–46 % có p nền `vft4vh` < 0,1 quanh cả hai mép (cổng g 0,1 của gộp muộn ⇒ không thành viên nào chạm tới), 18–22 % p nền < 0,02.
- Theo loại vi (seed vft4v): ghép kỹ thấp nhất (ghep_thay_ky 0,48, ghep_chen_ky 0,58, da_ghep_giong 0,47); vùng 0,89–0,92. Theo độ dài đoạn: 1–2 s 0,57, > 2 s 0,61, 0,3–0,6 s 0,81.
- en 10g 0,820: dưới ngưỡng 9,1 %, lệch 5,9 %.

**Kết luận bước 1**: tổn thất 10g vi ≈ 2/3 là **phát hiện** (mép thật không có đỉnh vượt τ), chỉ ≈ 1/5 là **định vị** (lệch, và một nửa trong số đó đỉnh đúng đã có). ⇒ làm **bộ chấm lại ứng viên** (tăng phân biệt ở đỉnh cột 0), không làm bộ định vị. Trần hướng chấm lại với cổng g 0,1: ≈ 10–11 % thao tác (phần dưới ngưỡng có p nền ≥ 0,1).

Kiểm công cụ: `ssl_ghep.py day --bo` (không thêm thành viên, nền bí danh `vft4vh_sgw` để không ghi đè `q06i8d_zw_vft4vh`) tái lập `h32tr3_vft4v` **max|Δ| 0,0**.

## 2. Bước 2 — probe w2v-BERT 2.0 đóng băng (OOF 5 fold theo người, 1 seed)

Tâm: (a) 26 395 ứng viên `h32_bag3/ung.pkl` (dương 6 612, vi 3 870) + (b) 5 246 mốc ghép thật (vi 3 154) + (r) 22 624 âm ngẫu nhiên của `ssl_lon` (đọc). Học trên 54 265 tâm. Đầu = `ssl_lon.dau`, 6 epoch, bs 256. Trộn tầng học được ≈ [0,12 0,13 0,24 0,51] (tầng 18 nặng nhất). Job `9g_02_hoc` (rc 1 chỉ vì lỗi chỉ số ở dòng in AUC (b) sau khi OOF đã lưu; sửa dòng in, chạy lại `bao` trên CPU; chuyển `.job` từ `loi/` sang `xong/` cho DEP).

AUC trên ứng viên (a), bỏ tệp thật VSS, chỉ ứng viên p nền `vft4vh` > 2e-4 (tập mà `thanh_vien.gop` dùng). S0 / S1 = công thức `he_so` thật (λ 0,5, z theo fold).

| tập | n+ / n− | nền vft4vh | wh | zf (TR3) | **w2b** | S0 = nền + wh + zf | **S1 = S0 + w2b** | Δ | Pearson(w2b, zf) |
|---|---|---|---|---|---|---|---|---|---|
| vi tất cả | 3 407 / 9 392 | 0,919 | 0,858 | 0,869 | **0,926** | 0,942 | **0,953** | **+0,0111** | 0,606 |
| vi p nền ≥ 0,1 | 3 102 / 2 246 | 0,827 | 0,776 | 0,815 | 0,863 | 0,878 | 0,899 | +0,0217 | 0,532 |
| vi p nền < 0,1 | 305 / 7 146 | 0,675 | 0,757 | 0,787 | 0,873 | 0,826 | 0,881 | +0,0546 | 0,333 |
| en tất cả | 2 420 / 3 644 | 0,947 | 0,860 | 0,801 | 0,917 | 0,941 | 0,950 | +0,0090 | 0,579 |
| en p nền ≥ 0,1 | 2 258 / 766 | 0,872 | 0,725 | 0,682 | 0,824 | 0,858 | 0,877 | +0,0187 | 0,422 |
| en p nền < 0,1 | 162 / 2 878 | 0,731 | 0,645 | 0,613 | 0,813 | 0,725 | 0,790 | +0,0644 | 0,250 |

(b) mốc ghép thật vs âm ngẫu nhiên: vi 0,994, en 0,993 (bị thổi phồng như ở `ssl_lon` — chỉ để tham khảo).

**G1: QUA, sát nút** (Δ vi +0,0111 ≥ +0,01; probe vi 0,926 ≥ 0,80). w2b một mình mạnh hơn mọi thành viên cũ và cả nền; tương quan với zf 0,61 (không quá độc lập). Phần lợi lớn nhất nằm ở ứng viên p nền < 0,1 (+0,055) — đúng phần mà cổng g 0,1 chặn ⇒ bản phụ W2G0 có lý do.

VRAM / thời gian: trích 6 252 tệp (17,97 h âm) 1 730 s, RTF 0,027, allocated 1 755 / reserved 1 890 MiB; học 5 fold 1 478 s (nạp 22 GB vào RAM 706 s), VRAM đỉnh 939 MiB. Cache 13,2 GB. w2v-BERT 2.0 580 M tham số, giấy phép MIT.

## 3. Bước 3 — w2b làm thành viên cột ghép vi, `ghep_thu` 3 seed + `tc.py --thuoc cuoi`

Job `9g_03_bao` (CPU, 10 phút). `ssl_ghep.py day` = `day.py day` nguyên bản, chỉ thêm `w2b` vào `thanh_vien.gop` (vi cột 0); en cột 0 = W giữ nguyên; cột xoá `h6i8f_<s>:1`. Bảng gộp: `experts/P4/dem/N1116_SSL_GHEP.md` (tiêu đề in sẵn «N1113» là của `tc.py`).

| bản | 7a vi | 7b vi | **10g vi** | 10x vi | **vg vi** | v03 vi | 7a en | 7b en | 10g en | 10x en | 7a vi theo seed | 10g vi theo seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TR3 | 0,8029 | 0,4245 | 0,6832 | 0,2988 | 10 | 18 | 0,8587 | 0,5091 | 0,8060 | 0,3869 | 0,805 / 0,798 / 0,806 | 0,697 / 0,687 / 0,666 |
| **W2G** (chính, g 0,1) | **0,8121** | 0,4252 | **0,7002** | 0,2995 | **12** | 22 | 0,8587 | 0,5091 | 0,8060 | 0,3869 | 0,810 / 0,807 / 0,819 | 0,718 / 0,694 / 0,689 |
| W2G0 (phụ, g 0) | 0,8147 | 0,4254 | 0,7009 | 0,2995 | 12 | 22 | 0,8589 | 0,5091 | 0,8083 | 0,3869 | 0,815 / 0,810 / 0,819 | 0,718 / 0,693 / 0,693 |
| G0 (đối chứng g 0, không w2b) | 0,8062 | 0,4247 | 0,6847 | 0,2988 | 10 | 18 | 0,8589 | 0,5091 | 0,8083 | 0,3869 | 0,807 / 0,805 / 0,807 | 0,696 / 0,692 / 0,667 |

vg / v03 = tổng 3 seed tệp thật (b) có dòng ghép / dòng 03 bất kỳ (mẫu số 570 tệp / seed).

**Cổng nhận — W2G: BẠI** ở 2 trên 4 điều kiện:
- 10g vi TB **+0,0170** (< +0,02); theo seed +0,020 / +0,007 / +0,024; không seed nào giảm → đạt điều kiện «không giảm > 0,01».
- 7a vi **+0,0092** (đạt; 3/3 seed ≥ 0,80, TR3 2/3).
- **vg vi 10 → 12 (+2 > +1)**: theo seed 3/4/3 → 5/3/4.
- en: cột ghép en không đổi (đúng thiết kế) ⇒ en trùng TR3.

**W2G0: BẠI** (10g +0,0177, vg +2). Đối chứng G0 cho thấy riêng việc bỏ cổng g chỉ +0,0015 10g, +0,003 7a, vg +0; mở cổng thêm cho w2b chỉ +0,0007 10g so W2G ⇒ phần ứng viên p nền < 0,1 (AUC +0,055) gần như không chuyển thành mốc đúng: các ứng viên đó vẫn nằm xa dưới τ ≈ 0,98.

Theo cổng đặt trước: **dừng, không nhận**.

### Giải phẫu lại W2G so TR3 (vi, chuyển nhóm từng thao tác)
- vft4v: dưới ngưỡng → đạt 10, mat_dong → đạt 6, lệch → đạt 8; mất: đạt → lệch 5, đạt → khác 2; **dưới ngưỡng → mat_dong 9**.
- vft4vs1: dưới ngưỡng → đạt chỉ 2, mat_dong → đạt 7, lệch → đạt 7, nhầm loại → đạt 4; mất: đạt → mat_dong 6, đạt → lệch 5; dưới ngưỡng → mat_dong 8.
- vft4vs2: dưới ngưỡng → đạt 12, mat_dong → đạt 8, lệch → đạt 5; mất ít (đạt → khác 7).
- Thao tác cứu được nhiều nhất là ghép **kỹ** (ghep_thay_ky 4/7/6, ghep_chen_ky 5/2/4).

## 4. Chỗ yếu, chưa đo
- 1 seed probe; G1 qua sát nút (+0,0111 so ngưỡng +0,01).
- **8–9 thao tác / seed chuyển từ «dưới ngưỡng» sang «mat_dong»** (đỉnh đã ≥ τ nhưng không thành dòng giao chỗ sửa: giải mã A1 / trần 2 dòng mỗi khúc 14 s). Đây là phần của giải mã, thuộc P0, không phải của cột. Nếu giải mã giữ được các đỉnh này thì 10g vi của W2G có thể vượt +0,02 — **chưa đo, không tự sửa giải mã**.
- Cột ghép en chưa thử w2b (AUC en S0 0,941 → S1 0,950, +0,009; en 10g đã 0,806 ≥ 0,78).
- vg +2 trên 1 710 tệp-seed ≈ +0,12 điểm % — nhỏ, nhưng là vu oan thật ở kênh ghép, cổng cấm.
- Trọng số w2b = λ 0,5 như các thành viên cũ, không tinh chỉnh (tinh chỉnh sẽ là chọn sau).
- Tệp OOF tạo ra (giữ lại, không xoá): `experts/P4/oof/{sgw,sgw0,sg0}_<s>.pkl`, `sgwkiem_vft4v.pkl` (kiểm tái lập), `q06i8d_zw_<s>h_sgw.pkl`, symlink `<s>h_sgw.pkl → <s>h.pkl`; `.tmp_v6/cache/boundary_oof_gt_p4_{sgw,sgw0,sg0}_<s>_ns005.pkl`.

## 5. Gợi ý cho P0 (không tự làm)
- W2G **tăng 7a vi +0,009** (3/3 seed ≥ 0,80, biên an toàn cho 7a vốn chỉ 0,8029) và 10g vi +0,017. Đổi lại vg +2. Nhận hay không theo ngân sách vu oan là quyết định của P0.
