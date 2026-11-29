# N1118 H2 — bước 0 (cổng 0): H2 tại mốc xoá vs chỗ ngắt tự nhiên cùng tệp (seed 0_smoke)

Điểm H2 = logit «không liền mạch» (cửa trái 1,5 s kết thúc t − 50 ms, cửa phải 1,5 s bắt đầu t + 50 ms). Âm = tâm khoảng lặng ≥ 0,1 s (VAD năng lượng, ngưỡng `e2_sua_thuoc.nguong_lang`) cùng tệp, cách mọi biên sửa ≥ 1 s. ft = LoRA FTBE seed 0 (n1116_ssl_ft, 5 fold theo người), max ±2 khung tại điểm; ρ = Spearman(H2, ft) trên mốc xoá. natvi / naten: OOF hợp lệ (H2 không học trên natvi / naten, người không trùng — `ds_kiem.md`).

| bộ | ngôn ngữ | mốc / ngắt | tệp | NaN | AUC H2 | AUC ft (tham khảo) | ρ(H2, ft) mốc |
|---|---|---|---|---|---|---|---|
| natvi_naten | vi | 3 / 4 | 3 | 0 | **0.333** | 1.000 | nan |
| natvi_naten | vi khong VSS | 1 / 1 | 1 | 0 | **0.000** | 1.000 | nan |
| p4_catlang_A | vi | 3 / 48 | 3 | 0 | **0.854** | 1.000 | nan |
| p4_catlang_A | vi khong VSS | 3 / 48 | 3 | 0 | **0.854** | 1.000 | nan |
| p4_suatay_claude | vi | 3 / 22 | 3 | 0 | **0.545** | 1.000 | nan |
| p4_suatay_claude | vi khong VSS | 3 / 22 | 3 | 0 | **0.545** | 1.000 | nan |
| p4_suatay_mophong | vi | 2 / 3 | 2 | 0 | **0.333** | 1.000 | nan |
| p4_suatay_mophong | vi khong VSS | 2 / 3 | 2 | 0 | **0.333** | 1.000 | nan |
| p4_suatay_mophong | en | 1 / 3 | 1 | 0 | **1.000** | 1.000 | nan |
| p4_suatay_mp | vi | 3 / 16 | 3 | 0 | **0.479** | 0.979 | nan |
| p4_suatay_mp | vi khong VSS | 3 / 16 | 3 | 0 | **0.479** | 0.979 | nan |

**Cổng 0 (đặt trước, BAO_h2_lien_mach §2):** qua nếu ở ÍT NHẤT một bộ vi {catlang_A vi, natvi vi không VSS}: AUC H2 ≥ 0,75 VÀ ρ < 0,6 (cùng bộ).

- catlang_A vi: AUC 0.854, ρ nan ❌
- natvi vi không VSS: AUC 0.000, ρ nan ❌
- suatay_*: chỉ báo (ngoài cổng).

⇒ **Cổng 0: TRƯỢT**

