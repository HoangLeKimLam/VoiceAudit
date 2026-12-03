# P2 · So theo cặp nhãn e2e int8 (CPU, lượt chính thức 19/10) và fp32 (GPU, lượt P2) trên bộ cào

Cùng id: 1326 (int8 1347 dòng sau khi P0 bỏ tập khoá; fp32 2142). Hai lượt cùng `thresholds_v9F.json` + lencal, cùng định tuyến fold.

| Bộ | Loại | n | đổi nhãn | Req 4 int8 | Req 4 fp32 | Req 2 int8 | Req 2 fp32 |
|---|---|---|---|---|---|---|---|
| scrapevi | tất cả | 663 | 53 (8.0 %) | 36/305 = 11.8 % | 39/305 = 12.8 % | 193/356 = 54.2 % | 202/356 = 56.7 % |

scrapevi: cặp (int8 → fp32) đổi nhãn: {('01', '04'): 22, ('04', '02'): 11, ('04', '01'): 5, ('01', '02'): 4, ('02', '04'): 4, ('01', '03'): 3, ('02', '01'): 3, ('04', '03'): 1}

scrapevi, tệp thật: vu oan chỉ ở int8 4, chỉ ở fp32 7, cả hai 32.

| scrapeen | tất cả | 663 | 42 (6.3 %) | 44/317 = 13.9 % | 43/317 = 13.6 % | 251/345 = 72.8 % | 252/345 = 73.0 % |

scrapeen: cặp (int8 → fp32) đổi nhãn: {('01', '04'): 14, ('01', '03'): 6, ('03', '01'): 5, ('02', '01'): 4, ('01', '02'): 3, ('04', '02'): 3, ('02', '04'): 2, ('03', '02'): 2, ('03', '04'): 1, ('02', '03'): 1, ('04', '01'): 1}

scrapeen, tệp thật: vu oan chỉ ở int8 6, chỉ ở fp32 5, cả hai 38.

