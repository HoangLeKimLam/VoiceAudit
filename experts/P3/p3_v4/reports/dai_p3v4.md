# Kiểm định tệp dài 1–10 phút (`p3dai`) & tốc độ CPU RTF (`p3_v4`)

Dùng ngưỡng điểm vận hành `B_can_bang` (đúng ngân sách `0,005 / 0,0025`).

| ngôn ngữ | kiểu | n tệp | bắt đúng tệp (hoặc FA nếu 01) | đoạn trúng / tổng | đoạn > 5 phút trúng / tổng |
|---|---|---:|---:|---:|---:|
| en | giong_cuc_bo | 12 | 10/12 (0.83) | 27/36 (0.75) | 4/6 (0.67) |
| en | giong_toan_cuc | 12 | 8/12 (0.67) | - | - |
| en | nen_cuc_bo | 12 | 11/12 (0.92) | 24/36 (0.67) | 2/6 (0.33) |
| en | nen_toan_cuc | 12 | 6/12 (0.50) | - | - |
| en | nguyen_ban_dai | 12 | 1/12 (0.08) | - | - |
| vi | giong_cuc_bo | 12 | 10/12 (0.83) | 20/36 (0.56) | 2/6 (0.33) |
| vi | giong_toan_cuc | 12 | 10/12 (0.83) | - | - |
| vi | nen_cuc_bo | 12 | 2/12 (0.17) | 3/36 (0.08) | 0/6 (0.00) |
| vi | nen_toan_cuc | 12 | 1/12 (0.08) | - | - |
| vi | nguyen_ban_dai | 12 | 0/12 (0.00) | - | - |

## Tốc độ 300 s (warm)

- **CPU int8-dong (P3-only, co ctx P0):** `8.76 s / 300 s` → **RTF = `0.0292`** (feats_2d=1.83s, s2df_r18=0.74s, xlsr_lora=3.75s, lgb_stack=0.13s, spec2d_r34=0.04s, wavlm_heads=1.38s, v3_and_post=0.88s)
- **CPU fp32 (P3-only, co ctx P0):** `12.35 s / 300 s` → **RTF = `0.0412`** (feats_2d=1.85s, s2df_r18=0.79s, xlsr_lora=7.18s, lgb_stack=0.13s, spec2d_r34=0.05s, wavlm_heads=1.42s, v3_and_post=0.93s)
- **GPU RTX 5070 (P3-only, co ctx P0):** `2.96 s / 300 s` → **RTF = `0.0099`** (feats_2d=1.72s, s2df_r18=0.05s, xlsr_lora=0.17s, lgb_stack=0.06s, spec2d_r34=0.01s, wavlm_heads=0.07s, v3_and_post=0.88s)
