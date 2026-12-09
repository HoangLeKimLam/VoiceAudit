# Bo ngoai — thanh phan P3 cua p3_v3 (22/11)

Nguon: do_ngoai.py, nguong he thong (phan vi diem tep that natvi / naten o fold khac, cung ngon ngu; den / voi 0,5 %, nen / giong 0,25 %).
Khung: OOF TCN s4tb cho p3nen / p3giong; TCN cuoi cua p3_v3 cho p3vc (chua tung hoc p3vc). Dau: nen = h1 OOF; giong = tron 50/50 (p3_v2-proxy, h1).
Khong gom LightGBM khung p3_v2 va dau en dung h2 — can fuse1 / h2 cua P0 cho tep moi (xem lanes/DE_XUAT/2211_P3_fuse1-cho-bo-moi.md).

## Tom tat theo nhom (doan -> kenh dung loai; ca tep / 01 -> co dong 02 bat ky)

| bo | ngon ngu | nhan | kieu | nhom | n | ti le |
|---|---|---|---|---|---|---|
| p3giong | en | 01 | doi_toc_do |  | 135 | 0.07 |
| p3giong | en | 01 | giong_cuc_bo | <2nc | 50 | 0.44 |
| p3giong | en | 01 | giong_toan_cuc | <2nc | 53 | 0.55 |
| p3giong | en | 02 | giong_cuc_bo |  | 313 | 0.80 |
| p3giong | en | 02 | giong_cuc_bo | giu kin | 37 | 0.54 |
| p3giong | en | 02 | giong_toan_cuc |  | 308 | 0.77 |
| p3giong | en | 02 | giong_toan_cuc | giu kin | 39 | 0.49 |
| p3giong | vi | 01 | doi_toc_do |  | 128 | 0.06 |
| p3giong | vi | 01 | giong_cuc_bo | <2nc | 46 | 0.07 |
| p3giong | vi | 01 | giong_toan_cuc | <2nc | 50 | 0.26 |
| p3giong | vi | 02 | giong_cuc_bo |  | 311 | 0.31 |
| p3giong | vi | 02 | giong_cuc_bo | giu kin | 43 | 0.44 |
| p3giong | vi | 02 | giong_toan_cuc |  | 310 | 0.41 |
| p3giong | vi | 02 | giong_toan_cuc | giu kin | 40 | 0.28 |
| p3nen | en | 01 | nen_cuc_bo |  | 200 | 0.08 |
| p3nen | en | 01 | nen_toan_cuc |  | 600 | 0.03 |
| p3nen | en | 01 | nguyen_ban_dk |  | 200 | 0.05 |
| p3nen | en | 02 | khu_vang |  | 70 | 0.10 |
| p3nen | en | 02 | nen_cuc_bo |  | 361 | 0.38 |
| p3nen | en | 02 | nen_cuc_bo | giu kin | 36 | 0.89 |
| p3nen | en | 02 | nen_toan_cuc |  | 549 | 0.29 |
| p3nen | en | 02 | nen_toan_cuc | giu kin | 47 | 0.28 |
| p3nen | vi | 01 | nen_cuc_bo |  | 200 | 0.04 |
| p3nen | vi | 01 | nen_toan_cuc |  | 600 | 0.02 |
| p3nen | vi | 01 | nguyen_ban_dk |  | 200 | 0.01 |
| p3nen | vi | 02 | khu_vang |  | 53 | 0.02 |
| p3nen | vi | 02 | nen_cuc_bo |  | 359 | 0.35 |
| p3nen | vi | 02 | nen_cuc_bo | giu kin | 41 | 0.68 |
| p3nen | vi | 02 | nen_toan_cuc |  | 542 | 0.22 |
| p3nen | vi | 02 | nen_toan_cuc | giu kin | 55 | 0.17 |
| p3vc | en | 02 | giong_cuc_bo |  | 118 | 0.52 |
| p3vc | en | 02 | giong_cuc_bo | giu kin | 32 | 0.53 |
| p3vc | en | 02 | giong_toan_cuc |  | 117 | 0.56 |
| p3vc | en | 02 | giong_toan_cuc | giu kin | 33 | 0.85 |
| p3vc | vi | 02 | giong_cuc_bo |  | 110 | 0.06 |
| p3vc | vi | 02 | giong_cuc_bo | giu kin | 32 | 0.09 |
| p3vc | vi | 02 | giong_toan_cuc |  | 121 | 0.42 |
| p3vc | vi | 02 | giong_toan_cuc | giu kin | 21 | 0.71 |

## Chi tiet


| bo | ngon ngu | nhan | kieu | cong cu | tham so | giu kin | n | den | voi | nen | giong | bat ky 02 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p3giong | en | 01 | doi_toc_do | ffmpeg asetrate | toc do 10% |  | 20 | 0.05 | 0.05 | 0.00 | 0.00 | 0.10 |
| p3giong | en | 01 | doi_toc_do | ffmpeg asetrate | toc do 11% |  | 22 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | en | 01 | doi_toc_do | ffmpeg asetrate | toc do 12% |  | 10 | 0.00 | 0.10 | 0.00 | 0.00 | 0.10 |
| p3giong | en | 01 | doi_toc_do | ffmpeg asetrate | toc do 5% |  | 8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | en | 01 | doi_toc_do | ffmpeg asetrate | toc do 6% |  | 19 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | en | 01 | doi_toc_do | ffmpeg asetrate | toc do 7% |  | 14 | 0.00 | 0.07 | 0.00 | 0.07 | 0.14 |
| p3giong | en | 01 | doi_toc_do | ffmpeg asetrate | toc do 8% |  | 23 | 0.00 | 0.04 | 0.00 | 0.09 | 0.13 |
| p3giong | en | 01 | doi_toc_do | ffmpeg asetrate | toc do 9% |  | 19 | 0.00 | 0.05 | 0.00 | 0.00 | 0.05 |
| p3giong | en | 01 | giong_cuc_bo | pedalboard | 1.0 |  | 10 | 0.00 | 0.40 | 0.00 | 0.00 | 0.40 |
| p3giong | en | 01 | giong_cuc_bo | pedalboard | 1.5 |  | 3 | 0.00 | 0.67 | 0.00 | 0.00 | 0.67 |
| p3giong | en | 01 | giong_cuc_bo | psola | 1.0 |  | 7 | 0.00 | 0.00 | 0.14 | 0.14 | 0.29 |
| p3giong | en | 01 | giong_cuc_bo | psola | 1.5 |  | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | en | 01 | giong_cuc_bo | rubberband | 1.0 |  | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | en | 01 | giong_cuc_bo | rubberband | 1.5 |  | 5 | 0.00 | 0.20 | 0.00 | 0.20 | 0.40 |
| p3giong | en | 01 | giong_cuc_bo | signalsmith | 1.0 |  | 5 | 0.00 | 0.80 | 0.00 | 0.00 | 0.80 |
| p3giong | en | 01 | giong_cuc_bo | signalsmith | 1.5 |  | 6 | 0.00 | 0.67 | 0.00 | 0.00 | 0.67 |
| p3giong | en | 01 | giong_cuc_bo | world | 1.0 |  | 3 | 0.00 | 0.67 | 0.00 | 0.00 | 0.67 |
| p3giong | en | 01 | giong_cuc_bo | world | 1.5 |  | 3 | 0.00 | 0.67 | 0.00 | 0.00 | 0.67 |
| p3giong | en | 01 | giong_toan_cuc | pedalboard | 1.0 |  | 2 | 0.00 | 0.50 | 0.00 | 0.00 | 0.50 |
| p3giong | en | 01 | giong_toan_cuc | pedalboard | 1.5 |  | 7 | 0.00 | 0.14 | 0.00 | 0.43 | 0.57 |
| p3giong | en | 01 | giong_toan_cuc | psola | 1.0 |  | 8 | 0.00 | 0.12 | 0.00 | 0.25 | 0.25 |
| p3giong | en | 01 | giong_toan_cuc | psola | 1.5 |  | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | en | 01 | giong_toan_cuc | rubberband | 1.0 |  | 6 | 0.00 | 0.17 | 0.00 | 0.33 | 0.33 |
| p3giong | en | 01 | giong_toan_cuc | rubberband | 1.5 |  | 10 | 0.00 | 0.40 | 0.00 | 0.50 | 0.50 |
| p3giong | en | 01 | giong_toan_cuc | signalsmith | 1.0 |  | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | en | 01 | giong_toan_cuc | signalsmith | 1.5 |  | 6 | 0.00 | 0.00 | 0.00 | 0.50 | 0.50 |
| p3giong | en | 01 | giong_toan_cuc | world | 1.0 |  | 6 | 0.00 | 0.17 | 0.00 | 1.00 | 1.00 |
| p3giong | en | 01 | giong_toan_cuc | world | 1.5 |  | 6 | 0.00 | 0.17 | 0.00 | 1.00 | 1.00 |
| p3giong | en | 02 | giong_cuc_bo | asetrate | 2.0 | co | 9 | 0.00 | 0.11 | 0.00 | 0.00 | 0.11 |
| p3giong | en | 02 | giong_cuc_bo | asetrate | 2.5 | co | 6 | 0.00 | 0.33 | 0.00 | 0.00 | 0.33 |
| p3giong | en | 02 | giong_cuc_bo | asetrate | 3.0 | co | 4 | 0.00 | 0.50 | 0.00 | 0.00 | 0.50 |
| p3giong | en | 02 | giong_cuc_bo | asetrate | 4.0 | co | 2 | 0.00 | 0.50 | 0.00 | 0.00 | 0.50 |
| p3giong | en | 02 | giong_cuc_bo | pedalboard | 2.0 |  | 7 | 0.00 | 0.86 | 0.14 | 0.00 | 0.86 |
| p3giong | en | 02 | giong_cuc_bo | pedalboard | 2.5 |  | 10 | 0.00 | 1.00 | 0.00 | 0.10 | 1.00 |
| p3giong | en | 02 | giong_cuc_bo | pedalboard | 3.0 |  | 19 | 0.00 | 0.95 | 0.00 | 0.05 | 0.95 |
| p3giong | en | 02 | giong_cuc_bo | pedalboard | 4.0 |  | 14 | 0.00 | 1.00 | 0.00 | 0.14 | 1.00 |
| p3giong | en | 02 | giong_cuc_bo | psola | 2.0 |  | 25 | 0.00 | 0.36 | 0.00 | 0.08 | 0.40 |
| p3giong | en | 02 | giong_cuc_bo | psola | 2.5 |  | 11 | 0.00 | 0.36 | 0.00 | 0.09 | 0.45 |
| p3giong | en | 02 | giong_cuc_bo | psola | 3.0 |  | 13 | 0.00 | 0.62 | 0.08 | 0.08 | 0.62 |
| p3giong | en | 02 | giong_cuc_bo | psola | 4.0 |  | 14 | 0.00 | 0.50 | 0.00 | 0.00 | 0.50 |
| p3giong | en | 02 | giong_cuc_bo | pv | 2.0 | co | 5 | 0.00 | 0.80 | 0.00 | 0.20 | 0.80 |
| p3giong | en | 02 | giong_cuc_bo | pv | 2.5 | co | 4 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 |
| p3giong | en | 02 | giong_cuc_bo | pv | 3.0 | co | 5 | 0.00 | 1.00 | 0.00 | 0.20 | 1.00 |
| p3giong | en | 02 | giong_cuc_bo | pv | 4.0 | co | 2 | 0.00 | 0.50 | 0.50 | 0.50 | 1.00 |
| p3giong | en | 02 | giong_cuc_bo | rubberband | 2.0 |  | 22 | 0.00 | 0.86 | 0.00 | 0.18 | 0.91 |
| p3giong | en | 02 | giong_cuc_bo | rubberband | 2.5 |  | 13 | 0.00 | 0.92 | 0.08 | 0.08 | 1.00 |
| p3giong | en | 02 | giong_cuc_bo | rubberband | 3.0 |  | 20 | 0.00 | 0.90 | 0.00 | 0.10 | 0.90 |
| p3giong | en | 02 | giong_cuc_bo | rubberband | 4.0 |  | 17 | 0.00 | 1.00 | 0.00 | 0.12 | 1.00 |
| p3giong | en | 02 | giong_cuc_bo | signalsmith | 2.0 |  | 20 | 0.00 | 0.85 | 0.05 | 0.00 | 0.85 |
| p3giong | en | 02 | giong_cuc_bo | signalsmith | 2.5 |  | 17 | 0.00 | 0.82 | 0.00 | 0.00 | 0.82 |
| p3giong | en | 02 | giong_cuc_bo | signalsmith | 3.0 |  | 10 | 0.00 | 0.80 | 0.00 | 0.00 | 0.80 |
| p3giong | en | 02 | giong_cuc_bo | signalsmith | 4.0 |  | 13 | 0.00 | 0.92 | 0.00 | 0.08 | 0.92 |
| p3giong | en | 02 | giong_cuc_bo | world | 2.0 |  | 20 | 0.00 | 0.85 | 0.00 | 0.10 | 0.90 |
| p3giong | en | 02 | giong_cuc_bo | world | 2.5 |  | 26 | 0.00 | 0.85 | 0.04 | 0.08 | 0.92 |
| p3giong | en | 02 | giong_cuc_bo | world | 3.0 |  | 13 | 0.00 | 0.92 | 0.00 | 0.08 | 0.92 |
| p3giong | en | 02 | giong_cuc_bo | world | 4.0 |  | 9 | 0.00 | 0.89 | 0.00 | 0.11 | 0.89 |
| p3giong | en | 02 | giong_toan_cuc | asetrate | 2.0 | co | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | en | 02 | giong_toan_cuc | asetrate | 2.5 | co | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | en | 02 | giong_toan_cuc | asetrate | 3.0 | co | 4 | 0.00 | 0.25 | 0.00 | 0.25 | 0.25 |
| p3giong | en | 02 | giong_toan_cuc | asetrate | 4.0 | co | 9 | 0.00 | 0.11 | 0.00 | 0.11 | 0.22 |
| p3giong | en | 02 | giong_toan_cuc | pedalboard | 2.0 |  | 15 | 0.00 | 0.20 | 0.00 | 0.73 | 0.80 |
| p3giong | en | 02 | giong_toan_cuc | pedalboard | 2.5 |  | 9 | 0.00 | 0.44 | 0.00 | 0.78 | 0.78 |
| p3giong | en | 02 | giong_toan_cuc | pedalboard | 3.0 |  | 10 | 0.00 | 0.30 | 0.00 | 0.70 | 0.70 |
| p3giong | en | 02 | giong_toan_cuc | pedalboard | 4.0 |  | 15 | 0.00 | 0.47 | 0.00 | 1.00 | 1.00 |
| p3giong | en | 02 | giong_toan_cuc | psola | 2.0 |  | 17 | 0.00 | 0.18 | 0.00 | 0.76 | 0.76 |
| p3giong | en | 02 | giong_toan_cuc | psola | 2.5 |  | 18 | 0.00 | 0.17 | 0.00 | 0.94 | 0.94 |
| p3giong | en | 02 | giong_toan_cuc | psola | 3.0 |  | 10 | 0.00 | 0.30 | 0.00 | 0.50 | 0.50 |
| p3giong | en | 02 | giong_toan_cuc | psola | 4.0 |  | 17 | 0.06 | 0.29 | 0.00 | 0.53 | 0.71 |
| p3giong | en | 02 | giong_toan_cuc | pv | 2.0 | co | 5 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| p3giong | en | 02 | giong_toan_cuc | pv | 2.5 | co | 2 | 0.00 | 0.00 | 0.00 | 0.50 | 0.50 |
| p3giong | en | 02 | giong_toan_cuc | pv | 3.0 | co | 5 | 0.00 | 0.20 | 0.00 | 1.00 | 1.00 |
| p3giong | en | 02 | giong_toan_cuc | pv | 4.0 | co | 5 | 0.00 | 0.60 | 0.20 | 1.00 | 1.00 |
| p3giong | en | 02 | giong_toan_cuc | rubberband | 2.0 |  | 10 | 0.00 | 0.30 | 0.00 | 0.70 | 0.80 |
| p3giong | en | 02 | giong_toan_cuc | rubberband | 2.5 |  | 19 | 0.00 | 0.32 | 0.00 | 0.63 | 0.63 |
| p3giong | en | 02 | giong_toan_cuc | rubberband | 3.0 |  | 16 | 0.00 | 0.50 | 0.00 | 0.88 | 0.88 |
| p3giong | en | 02 | giong_toan_cuc | rubberband | 4.0 |  | 18 | 0.06 | 0.39 | 0.00 | 0.78 | 0.78 |
| p3giong | en | 02 | giong_toan_cuc | signalsmith | 2.0 |  | 18 | 0.00 | 0.00 | 0.00 | 0.39 | 0.39 |
| p3giong | en | 02 | giong_toan_cuc | signalsmith | 2.5 |  | 18 | 0.00 | 0.06 | 0.00 | 0.44 | 0.44 |
| p3giong | en | 02 | giong_toan_cuc | signalsmith | 3.0 |  | 20 | 0.00 | 0.10 | 0.00 | 0.75 | 0.75 |
| p3giong | en | 02 | giong_toan_cuc | signalsmith | 4.0 |  | 14 | 0.00 | 0.21 | 0.00 | 0.71 | 0.71 |
| p3giong | en | 02 | giong_toan_cuc | world | 2.0 |  | 19 | 0.00 | 0.21 | 0.00 | 0.89 | 0.89 |
| p3giong | en | 02 | giong_toan_cuc | world | 2.5 |  | 18 | 0.00 | 0.22 | 0.00 | 0.94 | 0.94 |
| p3giong | en | 02 | giong_toan_cuc | world | 3.0 |  | 16 | 0.06 | 0.06 | 0.00 | 0.94 | 1.00 |
| p3giong | en | 02 | giong_toan_cuc | world | 4.0 |  | 11 | 0.00 | 0.18 | 0.00 | 0.91 | 0.91 |
| p3giong | vi | 01 | doi_toc_do | ffmpeg asetrate | toc do 10% |  | 16 | 0.00 | 0.12 | 0.00 | 0.00 | 0.12 |
| p3giong | vi | 01 | doi_toc_do | ffmpeg asetrate | toc do 11% |  | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | doi_toc_do | ffmpeg asetrate | toc do 12% |  | 8 | 0.00 | 0.00 | 0.00 | 0.12 | 0.12 |
| p3giong | vi | 01 | doi_toc_do | ffmpeg asetrate | toc do 5% |  | 7 | 0.00 | 0.14 | 0.14 | 0.00 | 0.29 |
| p3giong | vi | 01 | doi_toc_do | ffmpeg asetrate | toc do 6% |  | 23 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | doi_toc_do | ffmpeg asetrate | toc do 7% |  | 20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | doi_toc_do | ffmpeg asetrate | toc do 8% |  | 21 | 0.00 | 0.05 | 0.00 | 0.05 | 0.10 |
| p3giong | vi | 01 | doi_toc_do | ffmpeg asetrate | toc do 9% |  | 23 | 0.00 | 0.00 | 0.00 | 0.04 | 0.04 |
| p3giong | vi | 01 | giong_cuc_bo | pedalboard | 1.0 |  | 5 | 0.00 | 0.20 | 0.00 | 0.00 | 0.20 |
| p3giong | vi | 01 | giong_cuc_bo | pedalboard | 1.5 |  | 4 | 0.00 | 0.00 | 0.00 | 0.25 | 0.25 |
| p3giong | vi | 01 | giong_cuc_bo | psola | 1.0 |  | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_cuc_bo | psola | 1.5 |  | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_cuc_bo | rubberband | 1.0 |  | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_cuc_bo | rubberband | 1.5 |  | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_cuc_bo | signalsmith | 1.0 |  | 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_cuc_bo | signalsmith | 1.5 |  | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_cuc_bo | world | 1.0 |  | 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_cuc_bo | world | 1.5 |  | 3 | 0.00 | 0.00 | 0.00 | 0.33 | 0.33 |
| p3giong | vi | 01 | giong_toan_cuc | pedalboard | 1.0 |  | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_toan_cuc | pedalboard | 1.5 |  | 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_toan_cuc | psola | 1.0 |  | 6 | 0.00 | 0.00 | 0.00 | 0.17 | 0.17 |
| p3giong | vi | 01 | giong_toan_cuc | psola | 1.5 |  | 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_toan_cuc | rubberband | 1.0 |  | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_toan_cuc | rubberband | 1.5 |  | 6 | 0.00 | 0.00 | 0.00 | 0.33 | 0.33 |
| p3giong | vi | 01 | giong_toan_cuc | signalsmith | 1.0 |  | 8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 01 | giong_toan_cuc | signalsmith | 1.5 |  | 5 | 0.00 | 0.00 | 0.00 | 0.20 | 0.20 |
| p3giong | vi | 01 | giong_toan_cuc | world | 1.0 |  | 5 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| p3giong | vi | 01 | giong_toan_cuc | world | 1.5 |  | 6 | 0.00 | 0.00 | 0.00 | 0.67 | 0.67 |
| p3giong | vi | 02 | giong_cuc_bo | asetrate | 2.0 | co | 3 | 0.00 | 0.33 | 0.00 | 0.00 | 0.33 |
| p3giong | vi | 02 | giong_cuc_bo | asetrate | 2.5 | co | 6 | 0.00 | 0.33 | 0.00 | 0.00 | 0.33 |
| p3giong | vi | 02 | giong_cuc_bo | asetrate | 3.0 | co | 7 | 0.00 | 0.43 | 0.00 | 0.00 | 0.43 |
| p3giong | vi | 02 | giong_cuc_bo | asetrate | 4.0 | co | 6 | 0.00 | 0.67 | 0.00 | 0.00 | 0.67 |
| p3giong | vi | 02 | giong_cuc_bo | pedalboard | 2.0 |  | 27 | 0.00 | 0.44 | 0.00 | 0.07 | 0.48 |
| p3giong | vi | 02 | giong_cuc_bo | pedalboard | 2.5 |  | 21 | 0.00 | 0.48 | 0.00 | 0.05 | 0.52 |
| p3giong | vi | 02 | giong_cuc_bo | pedalboard | 3.0 |  | 16 | 0.00 | 0.38 | 0.00 | 0.06 | 0.44 |
| p3giong | vi | 02 | giong_cuc_bo | pedalboard | 4.0 |  | 14 | 0.00 | 0.43 | 0.00 | 0.00 | 0.43 |
| p3giong | vi | 02 | giong_cuc_bo | psola | 2.0 |  | 17 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 02 | giong_cuc_bo | psola | 2.5 |  | 16 | 0.00 | 0.12 | 0.00 | 0.00 | 0.12 |
| p3giong | vi | 02 | giong_cuc_bo | psola | 3.0 |  | 16 | 0.00 | 0.06 | 0.00 | 0.00 | 0.06 |
| p3giong | vi | 02 | giong_cuc_bo | psola | 4.0 |  | 14 | 0.00 | 0.14 | 0.00 | 0.00 | 0.14 |
| p3giong | vi | 02 | giong_cuc_bo | pv | 2.0 | co | 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 02 | giong_cuc_bo | pv | 2.5 | co | 9 | 0.00 | 0.56 | 0.00 | 0.00 | 0.56 |
| p3giong | vi | 02 | giong_cuc_bo | pv | 3.0 | co | 4 | 0.00 | 0.50 | 0.00 | 0.00 | 0.50 |
| p3giong | vi | 02 | giong_cuc_bo | pv | 4.0 | co | 4 | 0.00 | 0.50 | 0.00 | 0.00 | 0.50 |
| p3giong | vi | 02 | giong_cuc_bo | rubberband | 2.0 |  | 15 | 0.00 | 0.33 | 0.00 | 0.07 | 0.33 |
| p3giong | vi | 02 | giong_cuc_bo | rubberband | 2.5 |  | 10 | 0.00 | 0.50 | 0.00 | 0.10 | 0.50 |
| p3giong | vi | 02 | giong_cuc_bo | rubberband | 3.0 |  | 23 | 0.00 | 0.65 | 0.00 | 0.00 | 0.65 |
| p3giong | vi | 02 | giong_cuc_bo | rubberband | 4.0 |  | 11 | 0.00 | 0.64 | 0.00 | 0.09 | 0.64 |
| p3giong | vi | 02 | giong_cuc_bo | signalsmith | 2.0 |  | 7 | 0.00 | 0.14 | 0.00 | 0.00 | 0.14 |
| p3giong | vi | 02 | giong_cuc_bo | signalsmith | 2.5 |  | 9 | 0.00 | 0.22 | 0.00 | 0.00 | 0.22 |
| p3giong | vi | 02 | giong_cuc_bo | signalsmith | 3.0 |  | 17 | 0.00 | 0.47 | 0.00 | 0.00 | 0.47 |
| p3giong | vi | 02 | giong_cuc_bo | signalsmith | 4.0 |  | 15 | 0.00 | 0.33 | 0.00 | 0.07 | 0.40 |
| p3giong | vi | 02 | giong_cuc_bo | world | 2.0 |  | 20 | 0.00 | 0.20 | 0.00 | 0.15 | 0.35 |
| p3giong | vi | 02 | giong_cuc_bo | world | 2.5 |  | 15 | 0.00 | 0.20 | 0.00 | 0.07 | 0.27 |
| p3giong | vi | 02 | giong_cuc_bo | world | 3.0 |  | 9 | 0.00 | 0.22 | 0.00 | 0.00 | 0.22 |
| p3giong | vi | 02 | giong_cuc_bo | world | 4.0 |  | 19 | 0.00 | 0.11 | 0.00 | 0.00 | 0.11 |
| p3giong | vi | 02 | giong_toan_cuc | asetrate | 2.0 | co | 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 02 | giong_toan_cuc | asetrate | 2.5 | co | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 02 | giong_toan_cuc | asetrate | 3.0 | co | 9 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 02 | giong_toan_cuc | asetrate | 4.0 | co | 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| p3giong | vi | 02 | giong_toan_cuc | pedalboard | 2.0 |  | 14 | 0.00 | 0.00 | 0.00 | 0.07 | 0.07 |
| p3giong | vi | 02 | giong_toan_cuc | pedalboard | 2.5 |  | 17 | 0.00 | 0.00 | 0.06 | 0.35 | 0.41 |
| p3giong | vi | 02 | giong_toan_cuc | pedalboard | 3.0 |  | 20 | 0.00 | 0.05 | 0.00 | 0.50 | 0.55 |
| p3giong | vi | 02 | giong_toan_cuc | pedalboard | 4.0 |  | 21 | 0.00 | 0.00 | 0.00 | 0.67 | 0.67 |
| p3giong | vi | 02 | giong_toan_cuc | psola | 2.0 |  | 13 | 0.00 | 0.08 | 0.00 | 0.08 | 0.15 |
| p3giong | vi | 02 | giong_toan_cuc | psola | 2.5 |  | 15 | 0.00 | 0.00 | 0.00 | 0.20 | 0.20 |
| p3giong | vi | 02 | giong_toan_cuc | psola | 3.0 |  | 11 | 0.00 | 0.18 | 0.00 | 0.27 | 0.45 |
| p3giong | vi | 02 | giong_toan_cuc | psola | 4.0 |  | 18 | 0.00 | 0.00 | 0.00 | 0.17 | 0.17 |
| p3giong | vi | 02 | giong_toan_cuc | pv | 2.0 | co | 5 | 0.00 | 0.00 | 0.20 | 0.60 | 0.60 |
| p3giong | vi | 02 | giong_toan_cuc | pv | 2.5 | co | 3 | 0.00 | 0.00 | 0.33 | 0.33 | 0.67 |
| p3giong | vi | 02 | giong_toan_cuc | pv | 3.0 | co | 4 | 0.00 | 0.25 | 0.00 | 0.75 | 0.75 |
| p3giong | vi | 02 | giong_toan_cuc | pv | 4.0 | co | 6 | 0.00 | 0.00 | 0.00 | 0.50 | 0.50 |
| p3giong | vi | 02 | giong_toan_cuc | rubberband | 2.0 |  | 12 | 0.00 | 0.00 | 0.00 | 0.17 | 0.17 |
| p3giong | vi | 02 | giong_toan_cuc | rubberband | 2.5 |  | 21 | 0.00 | 0.05 | 0.00 | 0.38 | 0.38 |
| p3giong | vi | 02 | giong_toan_cuc | rubberband | 3.0 |  | 18 | 0.00 | 0.00 | 0.00 | 0.33 | 0.33 |
| p3giong | vi | 02 | giong_toan_cuc | rubberband | 4.0 |  | 16 | 0.00 | 0.00 | 0.00 | 0.56 | 0.56 |
| p3giong | vi | 02 | giong_toan_cuc | signalsmith | 2.0 |  | 11 | 0.00 | 0.00 | 0.00 | 0.18 | 0.18 |
| p3giong | vi | 02 | giong_toan_cuc | signalsmith | 2.5 |  | 13 | 0.00 | 0.00 | 0.00 | 0.08 | 0.08 |
| p3giong | vi | 02 | giong_toan_cuc | signalsmith | 3.0 |  | 18 | 0.00 | 0.00 | 0.00 | 0.22 | 0.22 |
| p3giong | vi | 02 | giong_toan_cuc | signalsmith | 4.0 |  | 16 | 0.00 | 0.00 | 0.00 | 0.44 | 0.44 |
| p3giong | vi | 02 | giong_toan_cuc | world | 2.0 |  | 12 | 0.00 | 0.00 | 0.00 | 0.58 | 0.58 |
| p3giong | vi | 02 | giong_toan_cuc | world | 2.5 |  | 14 | 0.00 | 0.00 | 0.00 | 0.71 | 0.71 |
| p3giong | vi | 02 | giong_toan_cuc | world | 3.0 |  | 11 | 0.00 | 0.00 | 0.00 | 0.82 | 0.82 |
| p3giong | vi | 02 | giong_toan_cuc | world | 4.0 |  | 19 | 0.00 | 0.00 | 0.00 | 0.84 | 0.84 |
| p3nen | en | 01 | nen_cuc_bo | webrtc | 1 |  | 98 | 0.03 | 0.00 | 0.00 | 0.02 | 0.05 |
| p3nen | en | 01 | nen_cuc_bo | webrtc | 2 |  | 102 | 0.08 | 0.00 | 0.01 | 0.01 | 0.10 |
| p3nen | en | 01 | nen_toan_cuc | webrtc | 0 |  | 200 | 0.00 | 0.01 | 0.00 | 0.01 | 0.01 |
| p3nen | en | 01 | nen_toan_cuc | webrtc | 1 |  | 200 | 0.01 | 0.01 | 0.00 | 0.01 | 0.03 |
| p3nen | en | 01 | nen_toan_cuc | webrtc | 2 |  | 200 | 0.01 | 0.02 | 0.01 | 0.00 | 0.04 |
| p3nen | en | 01 | nguyen_ban_dk | - | - |  | 200 | 0.00 | 0.01 | 0.01 | 0.04 | 0.05 |
| p3nen | en | 02 | khu_vang | wpe | - |  | 70 | 0.00 | 0.00 | 0.00 | 0.10 | 0.10 |
| p3nen | en | 02 | nen_cuc_bo | afftdn | - |  | 40 | 0.72 | 0.00 | 0.00 | 0.03 | 0.75 |
| p3nen | en | 02 | nen_cuc_bo | afwtdn | - | co | 16 | 0.81 | 0.19 | 0.00 | 0.00 | 0.88 |
| p3nen | en | 02 | nen_cuc_bo | anlmdn | - | co | 20 | 0.95 | 0.00 | 0.00 | 0.10 | 0.95 |
| p3nen | en | 02 | nen_cuc_bo | noisereduce | - |  | 88 | 0.51 | 0.00 | 0.02 | 0.02 | 0.55 |
| p3nen | en | 02 | nen_cuc_bo | rnnoise | - |  | 33 | 0.85 | 0.00 | 0.00 | 0.00 | 0.85 |
| p3nen | en | 02 | nen_cuc_bo | webrtc | 3 |  | 200 | 0.17 | 0.01 | 0.01 | 0.02 | 0.20 |
| p3nen | en | 02 | nen_toan_cuc | afftdn | - |  | 82 | 0.13 | 0.01 | 0.30 | 0.04 | 0.41 |
| p3nen | en | 02 | nen_toan_cuc | afwtdn | - | co | 31 | 0.03 | 0.19 | 0.00 | 0.19 | 0.26 |
| p3nen | en | 02 | nen_toan_cuc | anlmdn | - | co | 16 | 0.00 | 0.19 | 0.12 | 0.06 | 0.31 |
| p3nen | en | 02 | nen_toan_cuc | noisereduce | - |  | 176 | 0.01 | 0.00 | 0.40 | 0.00 | 0.41 |
| p3nen | en | 02 | nen_toan_cuc | rnnoise | - |  | 91 | 0.01 | 0.02 | 0.32 | 0.13 | 0.43 |
| p3nen | en | 02 | nen_toan_cuc | webrtc | 3 |  | 200 | 0.01 | 0.02 | 0.04 | 0.00 | 0.07 |
| p3nen | vi | 01 | nen_cuc_bo | webrtc | 1 |  | 92 | 0.00 | 0.00 | 0.01 | 0.00 | 0.01 |
| p3nen | vi | 01 | nen_cuc_bo | webrtc | 2 |  | 108 | 0.06 | 0.00 | 0.00 | 0.01 | 0.07 |
| p3nen | vi | 01 | nen_toan_cuc | webrtc | 0 |  | 200 | 0.00 | 0.01 | 0.01 | 0.01 | 0.03 |
| p3nen | vi | 01 | nen_toan_cuc | webrtc | 1 |  | 200 | 0.00 | 0.01 | 0.01 | 0.01 | 0.01 |
| p3nen | vi | 01 | nen_toan_cuc | webrtc | 2 |  | 200 | 0.00 | 0.01 | 0.01 | 0.01 | 0.03 |
| p3nen | vi | 01 | nguyen_ban_dk | - | - |  | 200 | 0.00 | 0.00 | 0.01 | 0.01 | 0.01 |
| p3nen | vi | 02 | khu_vang | wpe | - |  | 53 | 0.00 | 0.00 | 0.02 | 0.00 | 0.02 |
| p3nen | vi | 02 | nen_cuc_bo | afftdn | - |  | 35 | 0.97 | 0.00 | 0.00 | 0.00 | 0.97 |
| p3nen | vi | 02 | nen_cuc_bo | afwtdn | - | co | 18 | 0.56 | 0.00 | 0.06 | 0.00 | 0.56 |
| p3nen | vi | 02 | nen_cuc_bo | anlmdn | - | co | 23 | 0.78 | 0.00 | 0.00 | 0.00 | 0.78 |
| p3nen | vi | 02 | nen_cuc_bo | noisereduce | - |  | 81 | 0.37 | 0.00 | 0.00 | 0.00 | 0.37 |
| p3nen | vi | 02 | nen_cuc_bo | rnnoise | - |  | 43 | 0.77 | 0.02 | 0.00 | 0.02 | 0.77 |
| p3nen | vi | 02 | nen_cuc_bo | webrtc | 3 |  | 200 | 0.15 | 0.00 | 0.00 | 0.01 | 0.17 |
| p3nen | vi | 02 | nen_toan_cuc | afftdn | - |  | 84 | 0.14 | 0.00 | 0.38 | 0.01 | 0.45 |
| p3nen | vi | 02 | nen_toan_cuc | afwtdn | - | co | 26 | 0.00 | 0.00 | 0.00 | 0.12 | 0.12 |
| p3nen | vi | 02 | nen_toan_cuc | anlmdn | - | co | 29 | 0.07 | 0.00 | 0.17 | 0.03 | 0.21 |
| p3nen | vi | 02 | nen_toan_cuc | noisereduce | - |  | 158 | 0.01 | 0.01 | 0.25 | 0.01 | 0.27 |
| p3nen | vi | 02 | nen_toan_cuc | rnnoise | - |  | 100 | 0.03 | 0.00 | 0.29 | 0.08 | 0.33 |
| p3nen | vi | 02 | nen_toan_cuc | webrtc | 3 |  | 200 | 0.00 | 0.01 | 0.04 | 0.00 | 0.04 |
| p3vc | en | 02 | giong_cuc_bo | freevc24 | - |  | 56 | 0.05 | 0.27 | 0.00 | 0.00 | 0.30 |
| p3vc | en | 02 | giong_cuc_bo | openvoice_v1 | - | co | 32 | 0.00 | 0.53 | 0.00 | 0.00 | 0.53 |
| p3vc | en | 02 | giong_cuc_bo | openvoice_v2 | - |  | 62 | 0.00 | 0.74 | 0.05 | 0.00 | 0.77 |
| p3vc | en | 02 | giong_toan_cuc | freevc24 | - |  | 59 | 0.03 | 0.15 | 0.00 | 0.17 | 0.29 |
| p3vc | en | 02 | giong_toan_cuc | openvoice_v1 | - | co | 33 | 0.00 | 0.27 | 0.03 | 0.85 | 0.85 |
| p3vc | en | 02 | giong_toan_cuc | openvoice_v2 | - |  | 58 | 0.00 | 0.29 | 0.00 | 0.79 | 0.83 |
| p3vc | vi | 02 | giong_cuc_bo | freevc24 | - |  | 57 | 0.39 | 0.04 | 0.00 | 0.00 | 0.42 |
| p3vc | vi | 02 | giong_cuc_bo | openvoice_v1 | - | co | 32 | 0.19 | 0.09 | 0.00 | 0.00 | 0.28 |
| p3vc | vi | 02 | giong_cuc_bo | openvoice_v2 | - |  | 53 | 0.04 | 0.09 | 0.00 | 0.00 | 0.13 |
| p3vc | vi | 02 | giong_toan_cuc | freevc24 | - |  | 60 | 0.02 | 0.00 | 0.00 | 0.05 | 0.07 |
| p3vc | vi | 02 | giong_toan_cuc | openvoice_v1 | - | co | 21 | 0.00 | 0.00 | 0.00 | 0.71 | 0.71 |
| p3vc | vi | 02 | giong_toan_cuc | openvoice_v2 | - |  | 61 | 0.00 | 0.00 | 0.00 | 0.77 | 0.77 |
