# Đánh giá OOF 5-fold theo người nói — `p3_v5` (`V5+GM2`, luật 01/12)

Ngân sách chuẩn hệ thống: `--f03 0.005 --freg 0.005 --fh 0.0025` (ngưỡng OOF tệp thật cùng ngôn ngữ ở 4 fold khác).

```
=== P3 v5 (V5+GM2, luat 01/12) ===
  EN: R1=0.732 R2=0.715 R3=0.991 R4=0.030 R5=0.981 | F1_nen=0.645 (R=0.495) | TPR den=0.794 voi=0.910 nen=0.493 gio=0.958 | AUC n=0.918 g=0.999 | R10_02=0.817 R11_02=0.883 | FA d=0.0032 v=0.0016 n=0.0032 g=0.0032
  VI: R1=0.581 R2=0.529 R3=0.979 R4=0.058 R5=0.955 | F1_nen=0.487 (R=0.331) | TPR den=0.766 voi=0.631 nen=0.332 gio=0.814 | AUC n=0.921 g=0.996 | R10_02=0.630 R11_02=0.850 | FA d=0.0036 v=0.0061 n=0.0036 g=0.0061
```

## Chỉ số chi tiết theo thao tác (kèm KTC 95 % bootstrap 400 lần theo cụm người nói)

| bộ | thao tác | TPR | KTC 95 % |
|---|---|---:|---|
| v6naten | 02_nen_cuc_bo | 0.794 | [0.741, 0.838] |
| v6naten | 02_giong_cuc_bo | 0.912 | [0.884, 0.938] |
| v6naten | 02_nen_toan_cuc | 0.495 | [0.436, 0.546] |
| v6naten | 02_giong_toan_cuc | 0.958 | [0.936, 0.978] |
| v6natvi | 02_nen_cuc_bo | 0.766 | [0.706, 0.880] |
| v6natvi | 02_giong_cuc_bo | 0.613 | [0.566, 0.639] |
| v6natvi | 02_nen_toan_cuc | 0.324 | [0.288, 0.403] |
| v6natvi | 02_giong_toan_cuc | 0.824 | [0.648, 0.907] |

## Định vị đoạn `02` (Req 10 & Req 11) và F1 `02_nen_toan_cuc`

| bộ | F1 `02_nen_toan_cuc` | Prec / Rec | Req 10 (tất cả 02) | Req 10 `den` / `voi` | Req 11 IoU (tất cả 02) | Req 11 `den` / `voi` |
|---|---:|---|---:|---|---:|---|
| v6naten | **0.645** | 0.925 / 0.495 | **0.817** | 0.738 / 0.878 | **0.883** | 0.873 / 0.890 |
| v6natvi | **0.487** | 0.924 / 0.331 | **0.630** | 0.734 / 0.558 | **0.850** | 0.876 / 0.828 |
