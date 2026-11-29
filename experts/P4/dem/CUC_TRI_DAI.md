# Nguong theo do dai tep (EVT) — bo dev tep dai, KHONG lencal (CONTEXT §19.2)

(s) nguong chuan tep ngan · (c1) GPD dinh tep that ngan, nguong theo so dinh cua tep · (c2) p-value theo duoi cua chinh tep (DSPOT).

## fuse1

Kiem (c1) tren tep NGAN that (OOF fold khac, muc tieu 0,5 %/cot): en ghep 1/679 = 0.15%, en xoa 1/679 = 0.15%, vi ghep 2/939 = 0.21%, vi xoa 16/939 = 1.70%

| bo | cach | ghep bat dung | xoa bat dung | vu oan tep that dai | nguong logit TB (ghep / xoa) |
|---|---|---|---|---|---|
| amilong | s | 18/54 = 33% | 13/53 = 25% | 2/25 = 8% | 2.30 / 2.64 |
| amilong | c1 | 10/54 = 19% | 3/53 = 6% | 0/25 = 0% | 3.98 / 4.74 |
| amilong | c2 | 10/54 = 19% | 3/53 = 6% | 0/25 = 0% | 3.98 / 4.74 |
| p4_tepdai_dev_en | s | 8/38 = 21% | 2/19 = 11% | 2/19 = 11% | 2.80 / 3.25 |
| p4_tepdai_dev_en | c1 | 4/38 = 11% | 0/19 = 0% | 0/19 = 0% | 4.58 / 4.54 |
| p4_tepdai_dev_en | c2 | 5/38 = 13% | 1/19 = 5% | 2/19 = 11% | 4.36 / 4.82 |
| p4_tepdai_dev_vi | s | 8/102 = 8% | 0/50 = 0% | 0/52 = 0% | 4.80 / 4.79 |
| p4_tepdai_dev_vi | c1 | 6/102 = 6% | 0/50 = 0% | 0/52 = 0% | 5.61 / 7.88 |
| p4_tepdai_dev_vi | c2 | 21/102 = 21% | 6/50 = 12% | 21/52 = 40% | 4.53 / 5.87 |

## verify_v1

Kiem (c1) tren tep NGAN that (OOF fold khac, muc tieu 0,5 %/cot): en ghep 3/679 = 0.44%, en xoa 0/679 = 0.00%, vi ghep 2/939 = 0.21%, vi xoa 14/939 = 1.49%

| bo | cach | ghep bat dung | xoa bat dung | vu oan tep that dai | nguong logit TB (ghep / xoa) |
|---|---|---|---|---|---|
| amilong | s | 24/54 = 44% | 2/53 = 4% | 7/25 = 28% | -0.08 / 1.81 |
| amilong | c1 | 20/54 = 37% | 0/53 = 0% | 3/25 = 12% | 1.06 / 3.42 |
| amilong | c2 | 20/54 = 37% | 0/53 = 0% | 3/25 = 12% | 1.06 / 3.42 |
| p4_tepdai_dev_en | s | 27/38 = 71% | 2/19 = 11% | 2/19 = 11% | 0.39 / 2.11 |
| p4_tepdai_dev_en | c1 | 6/38 = 16% | 0/19 = 0% | 0/19 = 0% | 2.14 / 3.50 |
| p4_tepdai_dev_en | c2 | 6/38 = 16% | 0/19 = 0% | 0/19 = 0% | 2.14 / 3.50 |
| p4_tepdai_dev_vi | s | 13/102 = 13% | 0/50 = 0% | 1/52 = 2% | 2.08 / 3.04 |
| p4_tepdai_dev_vi | c1 | 5/102 = 5% | 0/50 = 0% | 0/52 = 0% | 3.28 / 5.94 |
| p4_tepdai_dev_vi | c2 | 5/102 = 5% | 0/50 = 0% | 0/52 = 0% | 3.28 / 5.94 |

