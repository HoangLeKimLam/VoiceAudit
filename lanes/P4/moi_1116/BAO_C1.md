# C1 — G6N: LoRA 6 s cột ghép (G6) + âm khó tự khai thác trên tệp thật ngoài miền (công thức B2)

Viết 22/11 ~21:55, **TRƯỚC mọi số** của G6N. Việc #2 trong phân việc 22/11; Long 22/11 tối: «xếp hết job lên cuda0 chạy qua đêm».

## Vì sao
G6 (`BAO_G6.md`) tách tốt hơn bg (AUC vi 0,970 vs 0,955) và cho 10g vi +0,025, 7a vi +0,0125 cùng dấu 3 nền, nhưng TRƯỢT vì vu oan: thêm ~1,7 tệp thật vi / nền có dòng ghép (vg 9 → 14). Với cột xoá, B2 đã sửa đúng loại lỗi này bằng âm khó tự khai thác trên `p4_hoc_am_mien` (đỉnh cao nhất của chính mô hình trên tệp thật được phép học) — 7b en 0,617 → 0,678, vu oan giữ mức cũ (#385).

## Bản (khai trước, không quét)
- Chấm dày `_g6` (mô hình fold theo người) trên `p4_hoc_am_mien` (không thuộc tập chỉ chấm; `b2.py` CHI_CHAM).
- Bảng `cache/n1122_c1/tam_g6n.pkl` = `tam_g6.pkl` + nhóm «d2» (y 0): ≤ 3 đỉnh cao nhất / tệp của điểm dày G6, cách nhau ≥ 0,3 s (đúng luật N2 của B2); fold = `b2.fold_nguoi(person)`.
- Học `_g6n`: y nguyên G6 (cấu hình W6, 2 epoch, seed 0, 5 fold theo người), chỉ đổi bảng.
- Vào cột 0: hai bản như G6 — **G6NT** (thay bg) và **G6NG** (½ z(bg_s) + ½ z(G6N)), cùng mã `experts/P4/n1122/g6/g6.py` (tham số nguồn OOF), cột xoá giữ `h6w6b2m3_<s>`.

## Cổng natvi (thước cuối, TB 3 nền, so ứng viên `gt_p4_w6b2m3_{s}_ns005`) — y nguyên cổng G6
1. Cải thiện: 10g vi ≥ +0,015 (≥ 2/3 nền > 0) HOẶC 7a vi ≥ +0,01 (≥ 2/3 nền > 0).
2. 7a / 10g / 11g vi, en ≥ −0,005; 7b vi, en ≥ −0,01.
3. Vu oan (vg + v03, tổng 3 nền) ≤ +1 mỗi ngôn ngữ; Req 4 en không tăng.
Chọn: cả hai qua ⇒ 10g vi cao hơn; chênh < 0,005 ⇒ G6NT. Qua ⇒ bộ thực tế (cần harness cột 0, viết sau; không ô bắt tụt > 2 điểm % và > 1 tệp; vu oan gộp tăng ≤ 1 điểm % và ≤ 3 %; yodas2 vi, ICSI en không tăng). Trượt ⇒ ghi lại, không chỉnh cổng.
Chẩn đoán (không phải cổng): AUC OOF hàng nhóm a vi so G6 / bg; vg từng nền.

**Sửa 22/11 22:20, vẫn TRƯỚC mọi số của G6N:** `p4_hoc_am_mien` hoá ra toàn tệp EN (1 215 tệp voxp / edacc) trong khi lỗi của G6 là vu oan VI (+10 so với en +2). Thêm nguồn âm kho thứ hai: tệp VI của `p4_hoc_am_ngoai` (1 636 tệp vlsp / fosd / cvvi, loại «âm cứng», người nói rời bộ chấm — `PHU_DU_LIEU_P4_1211.md`), cùng luật ≤ 3 đỉnh / tệp. Hai fold đã khởi động trên bảng cũ bị dừng sau 2 phút, xoá checkpoint, học lại trên bảng mới.
Lưu ý trung thực: `p4_hoc_am_ngoai` cùng KHO (khác người) với tập chấm `p4_that_ngoai_{vlsp,fosd,cvvi}` ⇒ ô vu oan của các bộ này trong cổng bộ thực tế sẽ lạc quan; ô độc lập là natvi, yodas2, datahive, tệp dài vi.

## Kết quả natvi (23/11 15:04, `experts/P4/dem/N1123_C1_TC.md`): **CẢ HAI TRƯỢT** (mục vu oan vi)

| − ứng viên (TB 3 nền) | G6T (cũ) | **G6NT** | G6NG |
|---|---|---|---|
| 10g vi | +0,025 | **+0,032** (+0,029 / +0,044 / +0,023) | +0,018 |
| 7a vi | +0,0125 | +0,0104 | +0,0071 |
| 10g en / 7a en | +0,007 / +0,011 | +0,015 / +0,005 | +0,012 / +0,003 |
| 11g vi / en | −0,001 / 0 | +0,005 / 0 | +0,004 / −0,003 |
| vu oan vi / en (vg + v03, tổng 3 nền) | +10 / +2 | **+12** / +1 | +10 / 0 |

Âm khó tệp thật ngoài miền không kéo được vu oan natvi vi. **Chẩn đoán (sau khi xem số):** mọi tệp thật vi có dòng ghép đều thuộc fold 4 (+1 tệp fold 3), và fold 4 gom các tệp thật điểm cao nhất (vox:id00037 ×2, vsasv, celeb) ⇒ ngưỡng fold 4 đặt từ fold khác thấp hơn ⇒ vu oan dồn ở đó. Ba tệp trong số này nằm trong danh sách A1 (`v6nat_nguyen_ban_0114` có vết cắt cứng thấy rõ trên phổ).
**Giả định A1 (KHÔNG phải cổng, `cache/n1122_bs/a1_g6nt.json`):** loại 6 tệp có vết rõ ⇒ vu oan vi G6NT − ứng viên chỉ còn +2 (36 vs 34), 10g vi 0,7495 vs 0,7273, Req 4 en 2,98 % vs 3,09 %. ⇒ Lãi của họ G6 phụ thuộc quyết định A1 của P0.
