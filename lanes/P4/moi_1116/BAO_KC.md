# KC — tầng kiểm chứng thứ hai trên các đỉnh của cột xoá chấm dày

Viết 24/11 ~11:45, **TRƯỚC khi học / trước mọi số của KC**. Long 24/11 (Opus): «chạy luôn tầng kiểm chứng thứ hai đi».

## Vì sao (đo 24/11, `BAO_LS.md`, CONTEXT #408)
- Cột chấm dày (DM3 = TB logit 3 LoRA `_w6b2*`) bắt nhiều mối xoá hơn cột ứng viên, nhưng F1 bị chặn bởi dòng xoá sai: DM3 vi 125 / nền (103 ở mép đoạn ghép), en 196 (168 ở mép ghép). Đầu LOAI (chỉ học mối xoá vs mép ghép, không có tệp thật) đưa DM3 → DM3L: 7b vi 0,511, en 0,680.
- Bản chỉ-vi của cột dày (DM3V) trượt bộ thực tế vì đỉnh trên **tệp thật ngoài miền** (vlsp2 2 → 6 / 150, fosd 0 → 3 / 150); LOAI chưa từng thấy tệp thật.
- Đỉnh tệp thật đầu bảng trùng vị trí ở cả 3 seed (53 / 60) ⇒ trung bình thêm seed không xoá được; cần một mô hình học RIÊNG câu «đỉnh này có phải mối xoá không», trên đúng phân bố đỉnh mà cột dày sinh ra.

## Bảng học `cache/n1124_kc/tam_kc.pkl` (`experts/P4/n1124/kc/bang.py`)
- **Nhóm a (natvi / naten gốc, bỏ VSS):** mọi đỉnh của L = TB logit `_w6b2`, `_w6b2_s1`, `_w6b2_s2` (cực đại cục bộ cách ≥ 0,3 s) có L ≥ min_f Q75(ngôn ngữ) − 1,0 (Q75 lấy từ `oof/dm3_q75.json`). y = 1 nếu đỉnh cách một mối xoá thật ≤ 0,5 s, ngược lại y = 0 (gồm đỉnh trên tệp thật, mép ghép, sửa khác). Đếm trước: ≈ 14 000 hàng, dương vi 725 / en 861. fold = fold người của tệp.
- **Nhóm d2 (tệp thật ngoài miền, chỉ y = 0):** chấm dày 3 LoRA `_w6b2*` trên `p4_hoc_am_mien` (en) và tệp VI của `p4_hoc_am_ngoai` (đều là tập được học, không thuộc tập chỉ chấm; cùng nguồn đã dùng cho B2 / C1). ≤ 3 đỉnh / tệp, cách ≥ 0,3 s, L ≥ cùng ngưỡng như nhóm a. fold = `b2.fold_nguoi(person)`.
- Mỗi điểm dày dùng mô hình fold của chính tệp ⇒ L là OOF.

## Học
`ssl_ft8.py hoc --tag _kc --ep 4`, cấu hình W6 (`FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1`), 1 seed, 5 fold theo người, `FT8_BANG=tam_kc.pkl`. 4 epoch như LOAI (bảng nhỏ). Không quét.

## Áp (không dùng nhãn)
Chấm dày `_kc` trên 9 010 tệp gốc (`dn.py --tag _kc --tatca`). r = σ(logit KC) tại khung đỉnh; hàm `ap_dung` của `experts/P4/n1122/loai/ap.py` (cột × min(1, 2r) trong ±7 khung quanh mỗi đỉnh), không đổi tham số.
- **KC:** cột `dm3` × KC (KC thay LOAI).
- **KCL:** cột `dm3l` × KC (chồng lên LOAI).

## Cổng natvi (thước cuối, TB 3 nền)
So **DM3L** (bản mới nhất qua natvi, `gt_p4_dm3l_{s}_ns005`) cho mục lãi, so **ứng viên** `gt_p4_w6b2m3_{s}_ns005` cho mục giữ:
1. 7b vi ≥ 0,5314 (DM3L + 0,02) **hoặc** 7b en ≥ 0,7003; ngôn ngữ còn lại ≥ DM3L − 0,01 (vi ≥ 0,5014, en ≥ 0,6703).
2. 7a, 10g, 11g (vi và en) ≥ ứng viên − 0,005.
3. Vu oan vi, en (vg + v03, tổng 3 nền) ≤ ứng viên + 1.
4. Lãi 7b so DM3L của ngôn ngữ đạt mục 1 dương ở cả 3 nền.
Cả hai qua ⇒ bản có (7b vi + 7b en) cao hơn; chênh < 0,005 ⇒ KC (một đầu lọc thay vì hai). Trượt ⇒ ghi lại, không chỉnh cổng.
Chẩn đoán (không phải cổng): AUC OOF theo loại âm (tệp thật natvi / mép ghép / tệp thật ngoài miền), giải phẫu dòng.

## Cổng bộ thực tế (chỉ cho bản qua natvi; nền vft4v, `bao_kv`, τ vi bỏ VSS, so ứng viên)
Mục 5–7 của `BAO_DAY_TB.md` nguyên văn (ngôn ngữ đạt mục 1), thêm: **8.** vu oan vi trên `p4_that_ngoai_vlsp2` và `p4_that_ngoai_fosd` mỗi bộ ≤ ứng viên + 1.
Lưu ý trung thực: `p4_hoc_am_ngoai` cùng KHO (khác người) với `p4_that_ngoai_{vlsp,vlsp2,fosd,fosd2,cvvi}` ⇒ các ô vu oan đó sẽ lạc quan; ô độc lập: natvi, yodas2, datahive, tệp dài vi, ICSI, catlang_B.

## Chuỗi job (runner 2311b, job GPU chỉ cuda0, ≤ 2 job GPU)
`9j_01..03` chấm dày `_w6b2*` trên 2 bộ học âm → `9j_10` bảng → `9j_20..24` học 5 fold → `9j_30` chấm dày `_kc` natvi → `9j_40` KC / KCL + thước cuối + cổng (`QUA_NAT` / `TRUOT_NAT` ở `cache/n1124_kc/`) → (nếu qua) `9j_50` chấm dày `_kc` 18 bộ thực tế → `9j_60` bộ thực tế + cổng.

## Kết quả natvi (24/11, `experts/P4/dem/N1124_KC_TC.md`): **CẢ HAI TRƯỢT**

| TB 3 nền | ứng viên | DM3 | DM3L | **KC** | **KCL** |
|---|---|---|---|---|---|
| 7b vi | 0,4695 | 0,5243 | 0,5114 | 0,4853 | 0,4585 |
| 7b en | 0,6783 | 0,6618 | 0,6803 | 0,6515 | 0,6287 |
| 10x vi / en | 0,342 / 0,618 | 0,444 / 0,672 | 0,381 / 0,613 | 0,363 / 0,566 | 0,325 / 0,518 |

KC: 7b thua DM3L −0,026 (vi) / −0,029 (en) ở cả 3 nền ❌ mục 1, 4; giữ 7a / 10g / 11g và vu oan ✅. KCL: thua thêm, vu oan en +5 ❌.
AUC OOF đủ 5 fold: vi 0,873 (tệp thật natvi 0,857, mép ghép 0,867, tệp thật ngoài miền 0,909), en 0,934. Tách được, nhưng ở cách áp min(1, 2r) đầu KC hạ một phần lớn đỉnh tại mối xoá thật (r < 0,5: 46 % vi / 34 % en trên mọi đỉnh) ⇒ mất mối đúng nhiều hơn số dòng sai bỏ được, dưới hoà vốn F1 — cùng cơ chế LOAI trên cột ứng viên. Nhãn y (đỉnh ≤ 0,5 s quanh mối xoá) lẫn cả đỉnh trên tệp có xoá + ghép nên đầu học «có sửa gần đây» chứ không chỉ «mối xoá». Không chỉnh cách áp sau khi thấy số. Job bộ thực tế `9j_50 / 60` huỷ (đưa sang `loi/`). **KC đóng.**
