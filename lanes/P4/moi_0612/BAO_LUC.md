# BAO_LUC — luồng LUC «lưới codec tự đề cử đỉnh cho cột xoá» (đặt trước, 06/12 21:33)

Ghi TRƯỚC khi có bất kỳ số định giá hay thước cuối nào của LUC. Mã: `experts/P4/n1206/luc/luc.py`. Job: `9f_luc_*`.

## Số đã thấy trước khi đặt cổng

- Smoke 1 nền (vft4v, chỉ đọc cache, CHƯA lọc bỏ_ghép, chưa có thước): tập lưới 1 932 tệp natvi gốc không VSS, 521 tệp thật; Z0 theo fold 4,25 / 4,25 / 4,29 / 4,25 / 3,94 (= MULCQG); 432 bước nhảy mồ côi (cửa sổ cực đại ±2 s), 714 nếu cửa sổ ±0,5 s; 22 tệp thật có mồ côi; z mồ côi p10 / p50 / p90 / p99 = 4,6 / 8,9 / 20,5 / 36,2.
- Không có số thước cuối nào của LUC.

## Bản chính LUC_DU (luật chính xác)

Chỉ vi, tệp có z lưới (`cache/n1205_luoimu`, 4 giả thuyết), từng nền s ∈ {vft4v, vft4vs1, vft4vs2}. Cột xoá gốc = `h6w6b2m3mulcqg_<s>` (MULCQG_DU), cột ghép giữ `fbgme3_<s>`. Ra `oof/h6w6b2m3luc_<s>`, bound `gt_p4_w6b2m3luc_<s>_ns005`.

1. **Bước nhảy mồ côi.** zg[d] = max z của 4 giả thuyết trên lưới khung cột (DT = 0,02 s); khung z thứ j của giả thuyết bước hop đặt ở thời điểm (j + 1)·hop (như `a2s2.dinh_vi`), khung cột d = ⌊(j + 1)·hop / DT⌋. Một khung d là bước nhảy nếu:
   - zg[d] ≥ Z0 của fold tệp (Z0 = phân vị 0,99 z cục bộ tại ứng viên tệp thật fold khác, đúng MULCQG);
   - d là cực đại của zg trong ±2 s (= cửa sổ `a2s2.WS`; hoà thì lấy khung đầu). Chỉnh kỹ thuật so với mô tả gốc «cực đại cục bộ»: z_cat không khu trú (cao 1–2 s quanh chỗ cắt, N1205 mục 1 ý 3) nên cửa sổ ±0,5 s đẻ đỉnh vai giả; chọn ±2 s TRƯỚC khi có số định giá;
   - không có ứng viên H6 (`cache/n1113_h6i8/ung.pkl` của cây DU) nào trong ±0,5 s (|t − d| ≤ 25 khung);
   - không bị bỏ_ghép: max cột ghép nền DU (`gt_p4_w6b2m3_<s>_ns005`) trong ±0,5 s < ngưỡng kênh ghép b0 của fold (`luoi_du.nguong_ghep`).
2. **Ánh xạ khớp hạng, lồng theo fold.** Với fold k: tệp THẬT của tập lưới (vi, không VSS) ở các fold khác. a_r = max logit cột xoá MULCQG_DU của tệp r (logit của xác suất fp16, kẹp [1e-6, 1 − 1e-6]); o_r = z mồ côi lớn nhất của tệp r theo luật 1 (0 nếu không có). g_k(z) = `np.quantile({a_r}, F_k(z))` (nội suy tuyến tính, mặc định numpy), F_k(z) = #{o_r ≤ z} / n. Với z > max o_r: g_k(z) = max a_r + (z − max o_r).
3. **Ghi.** Tại mỗi bước nhảy d của tệp fold k: p = σ(max(logit c0[d], g_k(z))); nếu p > c[d] thì c[d] = p và 2 khung kề d ± 1: c = max(c, min(c0 · p / max(c0[d], 1e-6), p)) (như `cuc_bo.cong`). Không đổi gì khác. Lưu fp16.

## Bản phụ LUCK_DU (ghi rõ là PHỤ, không dùng để chọn)

Cùng luật, nguồn z = `cache/n1206_luoimuk` (thêm cửa sổ KBD của A3K), Z0 tính lại theo cùng luật trên chính nguồn đó, cột gốc `h6w6b2m3mulcqk_<s>` → `oof/h6w6b2m3luck_<s>`, bound `gt_p4_w6b2m3luck_<s>_ns005`. Chỉ báo, không chọn.

## Cổng định giá (đặt sẵn, không đổi) — tự áp trong job `9f_luc_01`

Thước cuối A2X + A1R của MULCQG_DU (`a4t.recs` + A1R pkl có sẵn), vi (b) không VSS, tập lưới, bỏ tệp có `constraint_reasons`. (a) số mối xoá vi đang SÓT có bước nhảy mồ côi (luật 1) trong ±0,5 s quanh `joint_of(mối)`: **TB 3 nền ≥ 20**. Dưới 20 ⇒ đóng luồng, không dựng cột, không chạy thước cuối (job ghi `cache/n1206_luc/TRUOT_DINH_GIA`, chuỗi sau không phát). Báo kèm (b) tệp thật có mồ côi + phân phối z, (c) mồ côi trên tệp sửa: gần mối xoá / gần mép ghép / không gần thao tác.

## Cổng nhận (đặt sẵn, không đổi; A2X + A1R học lại trên bound LUC, TB 3 nền)

- G1: tệp thật vi bị báo (vg + v03, tổng 3 nền) ≤ nền DU + 1 (nền DU 31).
- G2: 7b vi ≥ MULCQG_DU + 0,015 (MULCQG_DU 0,5340).
- G3: 7a vi ≥ 0,8188 và 10g vi ≥ 0,7261 (nền DU − 0,005).
- en không đổi (lưới không áp cho en): kiểm |Δ| ≤ 0,005 mọi chỉ số en (7a, 7b, 10g, 10x, 11g) so MULCQG_DU (A1R học chung vi + en nên có thể nhích) và tệp thật en không tăng.
- Trượt G2 nhưng 7b vi ≥ MULCQG_DU + 0,005 và G1, G3 qua ⇒ «có lãi nhỏ, chưa đủ cổng», không tự nhận.

Giải mã A1R: `giai_ma_hoc.hoc` trên bound LUC rồi `gmh.do` nhánh A1R (như `luoi_du.py a1r`, bỏ nhánh GOC vì không dùng cho cổng). Số nền DU / MULCQG_DU lấy từ `cache/n1126_gmh/cuoi_A1R_<s>.json` và `.../mulcqg/cuoi_A1R_<s>.json` của cây DU.
