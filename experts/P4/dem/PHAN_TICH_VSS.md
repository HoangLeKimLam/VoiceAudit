# Phan tich so do tay bo nghe mu VSS — 31 doan bi bao vs 31 doi chung (Mann-Whitney)

Cot 1-10 phu thuoc fuse1 (mo hinh bi nghi); cot >= 14 la so do tay doc lap. AUC = P(bao > doi chung).

| # | dau hieu | trung vi bao | trung vi doi chung | AUC | p | doc lap fuse1? |
|---|---|---|---|---|---|---|
| 5 | p/max | 1.000 | 0.001 | 1.00 | 1e-11 | KHONG |
| 1 | p_fuse1 | 0.947 | 0.000 | 1.00 | 1.18e-11 | KHONG |
| 2 | logit_fuse1 | 2.879 | -8.646 | 1.00 | 1.18e-11 | KHONG |
| 3 | zscore_fuse1 | 4.772 | -0.335 | 1.00 | 1.4e-11 | KHONG |
| 10 | fuse1_spl | 0.000 | 0.001 | 0.03 | 1.48e-11 | KHONG |
| 7 | fuse1_xoa | 0.928 | 0.000 | 0.98 | 3.39e-11 | KHONG |
| 4 | max_tep | 0.947 | 0.195 | 0.98 | 7.06e-11 | KHONG |
| 6 | fuse1_ghep | 0.011 | 0.000 | 0.96 | 6.06e-10 | KHONG |
| 9 | fuse1_voi | 0.000 | 0.000 | 0.16 | 2.15e-06 | KHONG |
| 36 | xlsr_dist | 68.199 | 55.699 | 0.75 | 0.000938 | co |
| 8 | fuse1_den | 0.000 | 0.000 | 0.29 | 0.00357 | KHONG |
| 19 | |san_nhieu_L-R| | 1.492 | 1.109 | 0.67 | 0.0243 | co |
| 16 | rms_L-R | -1.912 | 0.239 | 0.33 | 0.0252 | co |
| 23 | mfcc_dist | 120.459 | 81.987 | 0.65 | 0.0441 | co |
| 21 | san_L | -20.558 | -19.698 | 0.35 | 0.0456 | co |
| 14 | rms_L | -22.239 | -19.993 | 0.36 | 0.052 | co |
| 32 | vad_L | 1.000 | 1.000 | 0.41 | 0.104 | co |
| 35 | dist_transition | 0.630 | 0.900 | 0.38 | 0.106 | co |
| 20 | san_nhieu_L-R | -1.071 | -0.474 | 0.39 | 0.139 | co |
| 34 | vad_L-R | 0.000 | 0.000 | 0.42 | 0.162 | co |
| 31 | flux | 23.535 | 22.051 | 0.59 | 0.248 | co |
| 24 | mfcc_dist_no0 | 65.819 | 58.931 | 0.58 | 0.266 | co |
| 37 | xlsr_logstd | -0.011 | 0.074 | 0.42 | 0.291 | co |
| 17 | zcr_L | 0.080 | 0.079 | 0.57 | 0.368 | co |
| 42 | voiced_LR | 1.000 | 1.000 | 0.45 | 0.383 | co |
| 18 | zcr_R | 0.094 | 0.101 | 0.44 | 0.418 | co |
| 15 | rms_R | -19.932 | -21.287 | 0.56 | 0.456 | co |
| 30 | gian_doan_mau | 4.196 | 6.341 | 0.45 | 0.464 | co |
| 33 | vad_R | 1.000 | 1.000 | 0.47 | 0.545 | co |
| 29 | voiced_R | 1.000 | 1.000 | 0.47 | 0.56 | co |
| 43 | lech>6dB | 0.000 | 0.000 | 0.53 | 0.571 | co |
| 25 | f0_L | 177.760 | 159.843 | 0.54 | 0.632 | co |
| 27 | f0_semitone | 0.051 | -0.781 | 0.53 | 0.663 | co |
| 22 | san_R | -19.469 | -19.174 | 0.48 | 0.789 | co |
| 26 | f0_R | 178.862 | 163.747 | 0.52 | 0.844 | co |
| 28 | voiced_L | 1.000 | 1.000 | 0.50 | 0.978 | co |

**Dau hieu doc lap fuse1 lech co y nghia (p < 0,05): 5** — xlsr_dist (AUC 0.75), |san_nhieu_L-R| (AUC 0.67), rms_L-R (AUC 0.33), mfcc_dist (AUC 0.65), san_L (AUC 0.35)

Doc: nhieu dau hieu doc lap lech (san nhieu / MFCC / gian doan mau / F0) -> nghi VSS co vet cat that -> phuong an C; chi lech o cot fuse1 -> vu oan la cua mo hinh + lech fold -> phuong an A/B. Day la goi y bang so, chua thay tai nguoi.
