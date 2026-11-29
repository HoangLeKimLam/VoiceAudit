## AUC OOF — ssl_ft seed 0 (FTBE) vs dd

| tap | n+ / n- | ssl_ft | dd |
|---|---|---|---|
| vi tam_hn (a) | 962 / 531 | 0.936 | 0.926 |
| vi tam_hn (b) | 904 / 2905 | 0.963 | 0.961 |
| vi tam_hn (b) duong vs am kho (c) | 904 / 1743 | 0.910 | 0.910 |
| en tam_hn (a) | 769 / 339 | 0.964 | 0.961 |
| en tam_hn (b) | 594 / 3395 | 0.988 | 0.989 |
| en tam_hn (b) duong vs am kho (c) | 594 / 2037 | 0.964 | 0.964 |

## Hang moi (dev = phan cao, OOF fold khac; fold 0 khong co hang moi)

| bo | duong / am ngau nhien / am cung | ssl_ft: AUC vs (r) / vs (c) | dd: AUC vs (r) / vs (c) |
|---|---|---|---|
| p4_dd_tepdai_vi | 642 / 1853 / 1853 | 0.984 / 0.818 | 0.985 / 0.939 |
| p4_dd_tepdai_en | 798 / 2574 / 2574 | 0.985 / 0.834 | 0.991 / 0.936 |
| p4_dd_tepdai_en_earn | 126 / 462 / 462 | 0.975 / 0.719 | 0.984 / 0.919 |
| p4_dd_dk_vi | 642 / 1853 / 1853 | 0.797 / 0.402 | 0.917 / 0.858 |
| p4_dd_dk_en | 798 / 2574 / 2574 | 0.829 / 0.442 | 0.911 / 0.828 |
| p4_dd_dk_en_earn | 126 / 462 / 462 | 0.890 / 0.442 | 0.946 / 0.832 |
| p4_dd_voices | 950 / 2833 / 2833 | 0.969 / 0.476 | 0.986 / 0.983 |
| TAT CA vi | 1284 / 3706 / 3706 | 0.884 / 0.611 | 0.959 / 0.904 |
| TAT CA en | 2798 / 8905 / 8905 | 0.926 / 0.596 | 0.969 / 0.931 |
