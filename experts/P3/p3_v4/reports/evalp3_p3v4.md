# Đánh giá OOF 5-fold theo người nói — `p3_v4` (`V4+N2+GM2`)

Ngân sách chuẩn hệ thống: `--f03 0.005 --freg 0.005 --fh 0.0025` (ngưỡng OOF tệp thật cùng ngôn ngữ ở 4 fold khác).

```
=== P3 v4 (V4+N2+GM2) ===
  EN: R1=0.730 R2=0.704 R3=0.989 R4=0.036 R5=0.971 | F1_nen=0.647 (R=0.497) | TPR den=0.637 voi=0.923 nen=0.493 gio=0.958 | AUC n=0.920 g=0.999 | R10_02=0.731 R11_02=0.843 | FA d=0.0061 v=0.0061 n=0.0030 g=0.0030
  VI: R1=0.576 R2=0.504 R3=0.971 R4=0.066 R5=0.934 | F1_nen=0.477 (R=0.322) | TPR den=0.432 voi=0.639 nen=0.330 gio=0.822 | AUC n=0.923 g=0.996 | R10_02=0.505 R11_02=0.833 | FA d=0.0076 v=0.0097 n=0.0043 g=0.0054
```

## Chỉ số chi tiết theo thao tác (kèm KTC 95 % bootstrap 400 lần theo cụm người nói)

| bộ | thao tác | TPR | KTC 95 % |
|---|---|---:|---|
| v6naten | 02_nen_cuc_bo | 0.637 | [0.575, 0.695] |
| v6naten | 02_giong_cuc_bo | 0.927 | [0.905, 0.950] |
| v6naten | 02_nen_toan_cuc | 0.495 | [0.444, 0.548] |
| v6naten | 02_giong_toan_cuc | 0.958 | [0.937, 0.977] |
| v6natvi | 02_nen_cuc_bo | 0.432 | [0.388, 0.519] |
| v6natvi | 02_giong_cuc_bo | 0.615 | [0.505, 0.671] |
| v6natvi | 02_nen_toan_cuc | 0.313 | [0.276, 0.387] |
| v6natvi | 02_giong_toan_cuc | 0.829 | [0.648, 0.917] |

## Định vị đoạn `02` (Req 10 & Req 11) và F1 `02_nen_toan_cuc`

| bộ | F1 `02_nen_toan_cuc` | Prec / Rec | Req 10 (tất cả 02) | Req 10 `den` / `voi` | Req 11 IoU (tất cả 02) | Req 11 `den` / `voi` |
|---|---:|---|---:|---|---:|---|
| v6naten | **0.647** | 0.926 / 0.497 | **0.731** | 0.556 / 0.852 | **0.843** | 0.858 / 0.836 |
| v6natvi | **0.477** | 0.922 / 0.322 | **0.505** | 0.413 / 0.553 | **0.833** | 0.874 / 0.818 |
