# BAO A4L — đầu LOAI làm bộ ĐỊNH TUYẾN cho bằng chứng lưới codec (06/12 tối)

Luồng A4L. Mã: `experts/P4/n1206/a4l/a4l.py`. Báo cáo: `experts/P4/dem/N1206_A4L.md`. Ghi lúc 22:50, TRƯỚC mọi phép đo của luồng (kể cả định giá).

## 0. Điều kiện sạch (đã kiểm, 22:45, chỉ đọc cache)

- LOAI = LoRA w2v-BERT (tầng 13–18) + đầu 4 tầng, cửa sổ 6 s (`ssl_ft8.py hoc --tag _loai`, job `9d_1x_loai_hoc_f*`). Khởi tạo từ w2v-BERT công khai, LoRA và đầu mới. Mô hình fold k học trên hàng `fold != k` của `cache/n1122_loai/tam_loai.pkl` (mốc sửa thật của tệp gốc natvi / naten, fold theo người = fold của `items_nat`).
- Điểm dày `cache/n1118_vong/ft8/day_ft_loai_tatca.pkl` (job `9d_20_loai_day`, `dn.py --tatca`): mỗi tệp chấm bằng `m_loai_f{fold của tệp}`. Phủ toàn bộ tệp gốc natvi / naten, nên phủ mọi đỉnh d.
- Kiểm: 1 305 / 1 305 tệp vi có lưới và ứng viên H6 có điểm LOAI. Fold `items_nat` = fold `ung.pkl` của cây DU ở 1 305 / 1 305 tệp. Fold trong `tam_loai.pkl` = fold `items_nat` ở 3 981 / 3 981 tệp. Độ dài điểm LOAI = độ dài OOF hoặc +1 khung.
- ⇒ Điều kiện ngoài-fold được bảo đảm. Không cần chấm lại, không cần GPU.

## 1. Bản chính MULCQL2 (khoá)

Chỉ tệp có z lưới (`cache/n1205_luoimu`) và ứng viên H6 (`cache/n1113_h6i8/ung.pkl` của cây); cả 1 305 tệp này là vi. Từng nền s ∈ {vft4v, vft4vs1, vft4vs2}, trong cây VA_i8du.

1. Giữ NGUYÊN MULCQG_DU (`luoi_du.py dung` = `cuc_bo.dung --mu --z0q 0.99 --bo_ghep --lam 1`, bound nền DU `gt_p4_w6b2m3_<s>_ns005` cho cột ghép + b0): với mỗi ứng viên t, d = argmax `h6w6b2m3_<s>`[:, 1] trong t ± 2 khung; z = max z lưới 4 giả thuyết trong d·DT ± 0,5 s; add = max(0, z − Z0) với Z0 theo fold (p99 z cục bộ tại ứng viên tệp thật fold khác); cột ghép bound nền DU ± 0,5 s ≥ b0 ⇒ bỏ (`bo_ghep`); không thì `cuc_bo.cong` (logit cột xoá tại d + add, 2 khung kề nhân tỉ lệ).
2. **Thêm duy nhất:** ngay trước `cuc_bo.cong`, r = sigmoid(L[d]) với L = điểm dày LOAI của tệp (`day_ft_loai_tatca.pkl`, chỉ số min(d, len(L) − 1), đúng cách `ap.py` chấm đỉnh). **r < 0,5 ⇒ không cộng tại d** (điểm gốc giữ nguyên). r ≥ 0,5 ⇒ cộng như MULCQG.
3. Ngưỡng 0,5 đặt trước, không quét, không bản phụ.

Ra: `oof/h6w6b2m3mulcql2_<s>.pkl` (cột xoá), cột ghép giữ `fbgme3_<s>`, bound `gt_p4_w6b2m3mulcql2_<s>_ns005` (`gt p4_w6b2m3mulcql2_<s>_ns005 fbgme3_<s>:0 h6w6b2m3mulcql2_<s>:1`). A1R học lại trên bound mới (`giai_ma_hoc.hoc` + `gmh.do GOC A1R` → `cache/n1126_gmh/mulcql2/`). Kiểm tái lập: cùng vòng lặp bỏ điều kiện r phải ra đúng `h6w6b2m3mulcqg_<s>` (max |Δ| = 0).

## 2. Cổng định giá (đặt sẵn trong phần giao việc, không đổi)

Sự kiện = mỗi d (một lần / tệp) mà MULCQG_DU thực sự cộng (z > Z0, qua `bo_ghep`, c0[d] > 0). vi (b) không VSS. «Sót / bắt» = thao tác ghép không / có dòng ghép `seg_match` trên MULCQG_DU (thước cuối, A2X + A1R), như A4N. «Gần» = (d + 0,5)·DT cách mép / mối ≤ 0,5 s. Nhóm: (a) mép ghép đang SÓT, (b) mối xoá thật, (c) mép ghép đã bắt, (d) tệp thật, (e) còn lại (không thuộc (a)–(d)).

Báo theo nền: tỉ lệ r < 0,5 từng nhóm; AUC của r giữa (b) (dương) và (a).

- **QUA khi:** TB 3 nền (a) có ≥ 80 % sự kiện r < 0,5 VÀ TB 3 nền (b) có ≥ 90 % sự kiện r ≥ 0,5. Trượt ⇒ đóng luồng, không chạy thước cuối.

## 3. Cổng nhận (đặt sẵn, A2X + A1R, thước cuối, TB 3 nền)

- G1: tệp thật vi bị báo (vg + v03, tổng 3 nền) ≤ nền DU + 1 (nền 31 ⇒ ≤ 32).
- G2: 7b vi ≥ MULCQG_DU + 0,010 (0,5340 ⇒ ≥ 0,5440).
- G3: 7a vi ≥ 0,8188 VÀ 10g vi ≥ 0,7261.
- en không đổi (không áp cho en; chỉ kiểm bằng nền).
- Trượt G2 nhưng 7b vi ≥ MULCQG_DU VÀ dòng xoá sai (giải phẫu, vi (b)) giảm ≥ 30 / nền so với MULCQG_DU ⇒ ghi «ngang, sạch hơn», không tự nhận.

Báo thêm (không phải cổng): chi phí chạy LOAI trong sản phẩm = một cửa sổ 6 s / sự kiện lưới; RTF ước = (số sự kiện × RTF chấm dày LOAI 0,0219 × bước 2 s) / thời lượng âm tập lưới.

## 4. Số đã thấy trước khi đặt cổng

Chỉ các số trong N1206_A4T / A4N / D1S, N1205_LUOI_DU, LUAT_AGENT §4 (MULCQG_DU +67,7 dòng xoá sai / nền, +34,7 ở mép ghép sót; sự kiện A4N 573 / 571 / 570, bo_ghep chặn 184 / 161 / 163), báo cáo LOAI 22/11 (AUC OOF vi 0,935 / en 0,950 trên mốc sửa thật; LOAI làm bộ lọc 7b vi −0,040), và kiểm phủ / fold ở mục 0. Chưa thấy giá trị r nào trên sự kiện lưới.
