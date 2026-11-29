# N1120 — kiểm GỐC trên kho local sau khi xoá nhóm B (20/11)

## 1. Checkpoint mô hình đọc được

| thư mục cache | .pt | .npz / .npy | .joblib | lỗi |
|---|---|---|---|---|
| n1116_ssl_ft | 31 | 21 | 0 | 0 |
| n1116_ft_ben | 11 | 20 | 0 | 0 |
| n1117_ket_hop | 15 | 12 | 0 | 0 |
| n1115_tr_zip | 18 | 38 | 0 | 0 |
| n1111_m01_nen_vi | 67 | 116 | 0 | 0 |
| n1111_q03_xoa_tvien | 7 | 12 | 0 | 0 |
| n1113_h6i8 | 0 | 9 | 0 | 0 |
| n1118_vong | 42 | 19 | 0 | 0 |
| n1116_mep_ghep | 0 | 2 | 0 | 0 |
| n1116_ssl_lon | 15 | 5 | 0 | 0 |
| n1111_q06_i8d | 0 | 0 | 0 | 0 |
| n1113_f3_h32_bag3 | 0 | 10 | 0 | 0 |
| n1112_h32 | 0 | 0 | 0 | 0 |
| n1113_x1_cao | 5 | 13 | 0 | 0 |
| n1116_thuc_te | 30 | 0 | 0 | 0 |

## 2. Tệp âm thanh mà dữ liệu trỏ tới

| bộ | tệp | có trên local | thiếu | trỏ NAS |
|---|---|---|---|---|
| natvi + naten (items_nat) | 19495 | 19495 | 0 | 0 |
| p4_tepdai_dev_vi | 204 | 204 | 0 | 0 |
| p4_tepdai_dev_en | 76 | 76 | 0 | 0 |
| p4_vangtruoc | 206 | 206 | 0 | 0 |
| p4_that_ngoai_icsi | 100 | 100 | 0 | 0 |
| p4_that_ngoai_cven | 150 | 150 | 0 | 0 |
| p4_that_ngoai_vlsp | 150 | 150 | 0 | 0 |
| p4_that_ngoai_vlsp2 | 150 | 150 | 0 | 0 |
| p4_that_ngoai_fosd | 150 | 150 | 0 | 0 |
| p4_that_ngoai_fosd2 | 150 | 150 | 0 | 0 |
| p4_that_ngoai_yodas2 | 135 | 135 | 0 | 0 |
| p4_that_ngoai_cvvi | 150 | 150 | 0 | 0 |
| p4_that_ngoai_datahive | 117 | 117 | 0 | 0 |
| p4_suatay_claude | 153 | 153 | 0 | 0 |
| p4_suatay_mophong | 428 | 428 | 0 | 0 |
| p4_dieukien_kenh | 4760 | 4760 | 0 | 0 |
| p4_catlang_B | 249 | 249 | 0 | 0 |
| p4_xoakhop_mophong | 445 | 445 | 0 | 0 |
| p4_tachkenh | 1908 | 1908 | 0 | 0 |
| p4_catlang_A | 276 | 276 | 0 | 0 |
| p4_suatay_mp | 192 | 192 | 0 | 0 |
| p4_cao_vi_dai | 376 | 376 | 0 | 0 |
| p4_cao_vi_hoithoai | 137 | 137 | 0 | 0 |
| p4_cao_vi_hoithoai_dz | 149 | 149 | 0 | 0 |
| p4_cao_en_dai_d5 | 378 | 378 | 0 | 0 |
| p4_cao_en_dai | 4242 | 4242 | 0 | 0 |
| p4_hoc_bien | 18468 | 18468 | 0 | 0 |
| p4_dd_tepdai_vi | 856 | 856 | 0 | 0 |
| p4_dd_tepdai_en | 1064 | 1064 | 0 | 0 |

## 3. Cache mô hình HF

- `/data/work/longvnm/local/VoiceAudit_dl/.cache/hf`: 46859 tệp, symlink gãy 0
- `/data/work/longvnm/local/VoiceAudit_longvnm/.hf_cache`: 77 tệp, symlink gãy 0
- models--facebook--w2v-bert-2.0: có (4 tệp snapshot)
- models--facebook--wav2vec2-xls-r-1b: có (4 tệp snapshot)
- models--openai--whisper-small: có (13 tệp snapshot)
- models--Gustking--wav2vec2-large-xlsr-deepfake-audio-classification: có (5 tệp snapshot)

**Tổng lỗi: 0** ✅
