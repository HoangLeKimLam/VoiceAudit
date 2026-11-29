| tap | n+ / n- | ft | w2vbert_m | w2vbert_hn | H6 |
|---|---|---|---|---|---|
| vi (a) tat ca | 962 / 531 | 0.932 | 0.905 | 0.912 | 0.812 |
| vi (a) xoa_loi_ky | 158 / 531 | 0.916 | 0.861 | 0.860 | 0.785 |
| vi (a) fade >= 20 ms | 337 / 531 | 0.912 | 0.886 | 0.877 | 0.788 |
| vi (b) tat ca | 904 / 2905 | 0.963 | 0.978 | 0.958 | 0.848 |
| vi (b) khong ung vien | 295 / 2905 | 0.920 | 0.956 | 0.910 | 0.546 |
| vi (b) duong vs am kho (c) | 904 / 1743 | 0.907 | nan | 0.844 | nan |
| en (a) tat ca | 769 / 339 | 0.961 | 0.948 | 0.953 | 0.813 |
| en (a) xoa_loi_ky | 84 / 339 | 0.948 | 0.923 | 0.937 | 0.780 |
| en (a) fade >= 20 ms | 299 / 339 | 0.956 | 0.945 | 0.953 | 0.793 |
| en (b) tat ca | 594 / 3395 | 0.990 | 0.992 | 0.987 | 0.916 |
| en (b) khong ung vien | 107 / 3395 | 0.957 | 0.969 | 0.949 | 0.546 |
| en (b) duong vs am kho (c) | 594 / 2037 | 0.965 | nan | 0.939 | nan |
- vi: Pearson(ft, logit H6) tren (a) 0.465; Pearson(ft, w2vbert_m) 0.767
- en: Pearson(ft, logit H6) tren (a) 0.458; Pearson(ft, w2vbert_m) 0.809
