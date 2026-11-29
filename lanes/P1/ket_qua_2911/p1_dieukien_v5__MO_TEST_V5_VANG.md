# Mở test hàng vang (RT60) trên `p1_dieukien_v5` (NHAT_KY 2.48; chạy một lần)

- 200 tệp (120 vang RIR thật BUT ReverbDB + 80 goc).
- Cấu hình đóng băng gbm_F1, khớp trên v4 dev; cảnh báo khi đoán > 1,0 s. Đáp án = T20 Schroeder trên RIR (đo độc lập với bộ đoán) → cách đếm P1 trùng cách đếm nhóm.

| nhóm | bắt RT60 > 1,0 s | cảnh báo oan: vang ≤ 1,0 s | cảnh báo oan: goc | ca biên: có cảnh báo | MAE vang (s) |
|---|---|---|---|---|---|
| gộp | 49/55 = 89.1 % (78.2–94.9) | 2/54 = 3.7 % (1.0–12.5) | 0/80 = 0.0 % (0.0–4.6) | 8/11 | 0.226 |
| vi | 26/28 = 92.9 % (77.4–98.0) | 0/28 = 0.0 % (0.0–12.1) | 0/40 = 0.0 % (0.0–8.8) | 4/4 | 0.207 |
| en | 23/27 = 85.2 % (67.5–94.1) | 2/26 = 7.7 % (2.1–24.1) | 0/40 = 0.0 % (0.0–8.8) | 4/7 | 0.246 |
