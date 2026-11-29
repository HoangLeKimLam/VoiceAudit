# N1112 r5_vuoan — vu oan 03 và phần của P4 trong Req 4 (12/11 17:37)

REF = bound `gt_p4_q02_zwxx0_<s>_ns005`, giải mã A2X (như q14 REF), @ 0,5 %/kênh. Mã `experts/P4/n1112/r5_vuoan/`. Báo cáo `lanes/P4/nghien_cuu_1112/r5_vuoan.md`.

## 1. Tách Req 4 theo kênh (records thật, bật / tắt hẳn kênh 03)

| dòng | seed | n tệp thật | Req 4 (bị báo) | chỉ 03 (P4) | 03 + kênh khác | chỉ kênh khác | chỉ xoá / chỉ ghép / cả hai | Req 4 khi TẮT 03 |
|---|---|---|---|---|---|---|---|---|
| vi (b) | vft4v | 570 | 34 = 6.0% | 9 = 1.6% | 0 | 25 | 4 / 5 / 0 | 25 = 4.4% |
| vi (b) | vft4vs1 | 570 | 33 = 5.8% | 8 = 1.4% | 0 | 25 | 4 / 4 / 0 | 25 = 4.4% |
| vi (b) | vft4vs2 | 570 | 34 = 6.0% | 9 = 1.6% | 0 | 25 | 4 / 5 / 0 | 25 = 4.4% |
| **vi (b)** | **TB** | 570 | 5.91% | 1.52% | 0.0 | 25.0 | 4.0 / 4.7 / 0.0 | 4.39% |
| vi (a) | vft4v | 924 | 71 = 7.7% | 43 = 4.7% | 0 | 28 | 28 / 13 / 2 | 28 = 3.0% |
| vi (a) | vft4vs1 | 924 | 64 = 6.9% | 36 = 3.9% | 0 | 28 | 22 / 14 / 0 | 28 = 3.0% |
| vi (a) | vft4vs2 | 924 | 72 = 7.8% | 44 = 4.8% | 0 | 28 | 31 / 12 / 1 | 28 = 3.0% |
| **vi (a)** | **TB** | 924 | 7.47% | 4.44% | 0.0 | 28.0 | 27.0 / 13.0 / 1.0 | 3.03% |
| vi (c) VSS @ ngưỡng (b) | vft4v | 354 | 46 = 13.0% | 42 = 11.9% | 0 | 4 | 27 / 13 / 2 | 4 = 1.1% |
| vi (c) VSS @ ngưỡng (b) | vft4vs1 | 354 | 39 = 11.0% | 35 = 9.9% | 0 | 4 | 21 / 14 / 0 | 4 = 1.1% |
| vi (c) VSS @ ngưỡng (b) | vft4vs2 | 354 | 47 = 13.3% | 43 = 12.1% | 0 | 4 | 30 / 12 / 1 | 4 = 1.1% |
| **vi (c) VSS @ ngưỡng (b)** | **TB** | 354 | 12.43% | 11.30% | 0.0 | 4.0 | 26.0 / 13.0 / 1.0 | 1.13% |
| en (a) | vft4v | 660 | 23 = 3.5% | 10 = 1.5% | 0 | 13 | 4 / 6 / 0 | 13 = 2.0% |
| en (a) | vft4vs1 | 660 | 21 = 3.2% | 8 = 1.2% | 1 | 12 | 4 / 4 / 0 | 13 = 2.0% |
| en (a) | vft4vs2 | 660 | 21 = 3.2% | 8 = 1.2% | 1 | 12 | 4 / 4 / 0 | 13 = 2.0% |
| **en (a)** | **TB** | 660 | 3.28% | 1.31% | 0.7 | 12.3 | 4.0 / 4.7 / 0.0 | 1.97% |

Kênh khác trong các tệp bị báo (TB 3 seed, dòng vi (b) / en (a)):

- vi (b): 02_giong_cuc_bo 2.0, 02_giong_toan_cuc 4.0, 02_nen_cuc_bo 16.0, 02_nen_toan_cuc 3.0
- en (a): 02_giong_cuc_bo 1.0, 02_giong_toan_cuc 3.0, 02_nen_cuc_bo 7.0, 02_nen_toan_cuc 3.0

## 2. B0-3: chạy kênh 03 chặt hơn ngân sách / phân vị higher (câu A4)

| arm | Req 4 en (3 seed) | v03 en | 7a en TB | R10 ghép en (3 seed) | 7b en TB | Req 4 vi (b) TB | v03 vi tổng | 7a vi TB | 7b vi TB | R10 ghép vi TB |
|---|---|---|---|---|---|---|---|---|---|---|
| f0.5 | 3.48 / 3.18 / 3.18 % | 28 | 0.865 | 0.813 / 0.800 / 0.784 | 0.524 | 5.91 % | 26 | 0.798 | 0.375 | 0.676 |
| f0.4 | 3.33 / 3.03 / 3.18 % | 26 | 0.868 | 0.810 / 0.794 / 0.789 | 0.494 | 5.73 % | 23 | 0.794 | 0.360 | 0.666 |
| f0.3 | 3.33 / 2.88 / 3.03 % | 24 | 0.869 | 0.807 / 0.790 / 0.786 | 0.474 | 5.56 % | 20 | 0.786 | 0.347 | 0.653 |
| f0.25 | 3.33 / 2.88 / 2.88 % | 24 | 0.868 | 0.802 / 0.786 / 0.779 | 0.454 | 5.50 % | 19 | 0.782 | 0.339 | 0.647 |
| cao0.5 | 3.33 / 3.03 / 3.18 % | 26 | 0.868 | 0.815 / 0.800 / 0.787 | 0.488 | 5.73 % | 23 | 0.792 | 0.363 | 0.663 |

## 3. Đặc trưng «ngắt» tại đỉnh xoá (lặng = p95 − 30 dB, cửa sổ ±60 ms; nhảy = |TB dB 200 ms trước − sau|)

```
FA: n 12 | lang>=0,1s 0.00 >=0,3s 0.00 lang TB 0.00s | nhay TB 4.1 dB | muc tai dinh - p95 TB -9.7 dB | dur TB 5.8s
GAN: n 42 | lang>=0,1s 0.00 >=0,3s 0.00 lang TB 0.00s | nhay TB 5.5 dB | muc tai dinh - p95 TB -13.1 dB | dur TB 9.2s
VSS: n 83 | lang>=0,1s 0.24 >=0,3s 0.04 lang TB 0.06s | nhay TB 11.7 dB | muc tai dinh - p95 TB -18.6 dB | dur TB 12.3s
TP: n 240 | lang>=0,1s 0.00 >=0,3s 0.00 lang TB 0.00s | nhay TB 4.8 dB | muc tai dinh - p95 TB -9.4 dB | dur TB 7.1s
p4_that_ngoai_vlsp2 vuot: n 12 (3 seed) | lang>=0,1s 0.08 >=0,3s 0.00 | nhay TB 7.2 dB | muc-p95 TB -13.6 dB | t/dur TB 0.38 | dur TB 7.5s
p4_that_ngoai_vlsp2 tat ca: n 450 (3 seed) | lang>=0,1s 0.13 >=0,3s 0.04 | nhay TB 8.7 dB | muc-p95 TB -17.4 dB | t/dur TB 0.23 | dur TB 7.3s
p4_that_ngoai_fosd2 vuot: n 1 (3 seed) | lang>=0,1s 0.00 >=0,3s 0.00 | nhay TB 0.9 dB | muc-p95 TB -1.9 dB | t/dur TB 0.31 | dur TB 4.5s
p4_that_ngoai_fosd2 tat ca: n 450 (3 seed) | lang>=0,1s 0.56 >=0,3s 0.30 | nhay TB 15.0 dB | muc-p95 TB -64.8 dB | t/dur TB 0.12 | dur TB 4.8s
```

## 4. Phân bố vu oan theo fold / nguồn / độ dài (cột REF, max điểm tệp so ngưỡng (b) fold khác; `phan_ra.py`)

- **Fold 4 gom vu oan:** vi (b) 14/25 lượt vượt (3 seed, ghép + xoá) nằm ở fold 4 (fold 4 = 25 % tệp); en ghép **16/17** ở fold 4. Ngưỡng ghép en của fold 4 (tính trên fold 0–3) = 0,455 / 0,483 / 0,618 so với 0,66–0,86 ở fold khác, vì 3 tệp thật en cao nhất (0,81–0,95) đều ở fold 4.
- **Nguồn:** en ghép = EDACC 13/17 (EDACC 28 % tệp); en xoá = VoxPopuli 9/12; vi xoá (b) = VSASV 7/12, phần lớn tệp 0–5 s.
- **Độ dài (vi (b), % tệp vượt ghép + xoá):** 0–5 s 1,8 % · 5–8 s 1,1 % · 8–12 s 0,8 % · 12–16 s 3,0 % · > 16 s 1,1 % (n tệp × 3 seed 444 / 525 / 399 / 198 / 177; số đếm 1–8 ⇒ không thấy xu hướng đơn điệu).
- **Chuẩn hoá hạng theo fold, không dùng nhãn** (thử, chỉ để kiểm cơ chế): tổng vu oan không đổi (vi ghép 5 / 6 / 3 so với 5 / 4 / 4; en ghép 7 / 4 / 8 so với 6 / 5 / 6), en vẫn dồn ở fold 4 ⇒ đây là **tệp cụ thể** (EDACC fold 4), không phải mô hình fold 4 «nóng» hơn.

## 5. H1 bước 0 — dấu vỡ gói / PLC tại đỉnh ghép en (fold 4), `plc.py` — BẠI
```
doi chung: 600 vi tri / 120 tep | (i) 0.030 (ii) 0.855 (iii) 0.000 | bat ky 0.877
vft4v: 6/6 tep co dau | 0023.x.(edacc) 0056.x.(voxp) 0061.x.(edacc) 0125.x.(edacc) 0292.x.(voxp) 0223x..(edacc)
vft4vs1: 4/5 tep co dau | 0023.x.(edacc) 0092...(edacc) 0125.x.(edacc) 0130.x.(edacc) 0292.x.(voxp)
vft4vs2: 5/6 tep co dau | 0580.x.(edacc) 0023.x.(edacc) 0092...(edacc) 0125.x.(edacc) 0130.x.(edacc) 0292.x.(voxp)
```
