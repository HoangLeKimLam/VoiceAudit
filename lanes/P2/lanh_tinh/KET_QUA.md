# P2 — Vu oan theo cơ chế lành tính (ghép cặp) · e2e `e2e_v9F_p2_lanh_gpu`

Điểm vận hành F có ngưỡng theo độ dài, định tuyến fold. 1860 tệp đã chạy / 1860 trong manifest. «Vu oan» = tệp nhãn 01 bị gán 02 hoặc 03, trên các tệp được chấm (không tính tệp K1 chuyển 04 / từ chối). Mỗi điều kiện so với bản `goc` của cùng tệp gốc. Nguồn: bản cào («01 có khả năng»); biến đổi giả lập bằng ffmpeg / numpy.

**Thiết bị chấm: GPU fp32 (lanes/P2/lanh_tinh/chay_gpu.py), khác cấu hình phát hành int8 trên CPU.** Số tuyệt đối không so thẳng được với các báo cáo chạy int8 trên CPU; so sánh từng cặp trong bảng thì cùng một cấu hình.

Cột p là McNemar chính xác hai phía, **chưa hiệu chỉnh cho 30 phép so**: chỉ p < 0,002 mới còn ý nghĩa sau hiệu chỉnh Bonferroni.

### Tiếng Việt

| Hàng | Điều kiện | Mô tả | Chấm | Vu oan | Khoảng 95 % | 01→vu oan / vu oan→01 so với gốc | p McNemar | Ra 04 | Nhãn gán | ≤ 8 % |
|---|---|---|---|---|---|---|---|---|---|---|
| goc | `goc` | ban goc, khong bien doi | 30/30 | 8 = 26.7% | 14.2%–44.4% | — | — | 1 | {'02': 8} | — |
| 1_nen_khi_ghi | `aac_32` | AAC-LC 32 kbps | 30/30 | 3 = 10.0% | 3.5%–25.6% | 0 / 5 (30 cặp) | 0.062 | 4 | {'02': 3} | **vượt** |
| 1_nen_khi_ghi | `aac_64` | AAC-LC 64 kbps | 30/30 | 5 = 16.7% | 7.3%–33.6% | 0 / 3 (30 cặp) | 0.250 | 3 | {'02': 5} | **vượt** |
| 1_nen_khi_ghi | `amrnb_12` * | AMR-NB 12,2 kbps, 8 kHz | 6/30 | 0 = 0.0% | 0.0%–39.0% | 0 / 3 (6 cặp) | 0.250 | 1 |  | đạt |
| 1_nen_khi_ghi | `amrwb_23` * | AMR-WB 23,85 kbps | 30/30 | 3 = 10.0% | 3.5%–25.6% | 0 / 5 (30 cặp) | 0.062 | 1 | {'02': 3} | **vượt** |
| 1_nen_khi_ghi | `g711_8k` | G.711 mu-law 8 kHz (64 kbps) | 6/30 | 0 = 0.0% | 0.0%–39.0% | 0 / 3 (6 cặp) | 0.250 | 0 |  | đạt |
| 1_nen_khi_ghi | `mp3_32` | MP3 32 kbps | 30/30 | 4 = 13.3% | 5.3%–29.7% | 0 / 4 (30 cặp) | 0.125 | 3 | {'02': 4} | **vượt** |
| 1_nen_khi_ghi | `mp3_64` | MP3 64 kbps | 30/30 | 4 = 13.3% | 5.3%–29.7% | 0 / 4 (30 cặp) | 0.125 | 3 | {'02': 4} | **vượt** |
| 1_nen_khi_ghi | `opus_12` * | Opus 12 kbps (voip) | 30/30 | 7 = 23.3% | 11.8%–40.9% | 5 / 6 (30 cặp) | 1.000 | 2 | {'02': 7} | **vượt** |
| 1_nen_khi_ghi | `opus_24` | Opus 24 kbps (voip) | 30/30 | 3 = 10.0% | 3.5%–25.6% | 1 / 6 (30 cặp) | 0.125 | 4 | {'02': 3} | **vượt** |
| 1_nen_khi_ghi | `opus_48` | Opus 48 kbps | 30/30 | 4 = 13.3% | 5.3%–29.7% | 0 / 4 (30 cặp) | 0.125 | 2 | {'02': 4} | **vượt** |
| 2_nen_lai | `lap_aac64_opus24` | ghi AAC 64 kbps roi nen tang nen lai Opus 24 kbps | 30/30 | 3 = 10.0% | 3.5%–25.6% | 0 / 5 (30 cặp) | 0.062 | 3 | {'02': 3} | **vượt** |
| 2_nen_lai | `lap_mp3_64_x3` | MP3 64 kbps ba lan | 30/30 | 3 = 10.0% | 3.5%–25.6% | 0 / 5 (30 cặp) | 0.062 | 3 | {'02': 3} | **vượt** |
| 2_nen_lai | `lap_opus24_x2` | Opus 24 kbps hai lan | 30/30 | 4 = 13.3% | 5.3%–29.7% | 2 / 6 (30 cặp) | 0.289 | 4 | {'02': 4} | **vượt** |
| 3_thiet_bi | `agc` | tu chinh muc (dynaudnorm) | 30/30 | 11 = 36.7% | 21.9%–54.5% | 3 / 0 (30 cặp) | 0.250 | 1 | {'02': 11} | **vượt** |
| 3_thiet_bi | `eq` | EQ kieu dien thoai (+4 dB quanh 3 kHz) | 30/30 | 6 = 20.0% | 9.5%–37.3% | 1 / 3 (30 cặp) | 0.625 | 2 | {'02': 6} | **vượt** |
| 3_thiet_bi | `hpf_100` | loc thong cao 100 Hz | 30/30 | 7 = 23.3% | 11.8%–40.9% | 1 / 2 (30 cặp) | 1.000 | 2 | {'02': 7} | **vượt** |
| 3_thiet_bi | `hpf_300` | loc thong cao 300 Hz | 30/30 | 5 = 16.7% | 7.3%–33.6% | 2 / 5 (30 cặp) | 0.453 | 2 | {'02': 5} | **vượt** |
| 3_thiet_bi | `loudnorm` | chuan hoa do lon -16 LUFS | 30/30 | 6 = 20.0% | 9.5%–37.3% | 1 / 3 (30 cặp) | 0.625 | 2 | {'02': 6} | **vượt** |
| 4_tan_so | `rs_44k` | len 44,1 kHz roi ve 16 kHz | 30/30 | 6 = 20.0% | 9.5%–37.3% | 1 / 3 (30 cặp) | 0.625 | 2 | {'02': 6} | **vượt** |
| 4_tan_so | `rs_8k` | ha 8 kHz roi len lai 16 kHz | 6/30 | 0 = 0.0% | 0.0%–39.0% | 0 / 3 (6 cặp) | 0.250 | 0 |  | đạt |
| 5_cat_muc_toc_do | `cat_dau_cuoi` | cat 0,5 s dau va cuoi | 30/30 | 8 = 26.7% | 14.2%–44.4% | 0 / 0 (30 cặp) | 1.000 | 4 | {'02': 8} | **vượt** |
| 5_cat_muc_toc_do | `toc_m5` | toc do -5 % (giu cao do) | 30/30 | 7 = 23.3% | 11.8%–40.9% | 1 / 2 (30 cặp) | 1.000 | 3 | {'02': 7} | **vượt** |
| 5_cat_muc_toc_do | `toc_p5` | toc do +5 % (giu cao do) | 30/30 | 6 = 20.0% | 9.5%–37.3% | 1 / 3 (30 cặp) | 0.625 | 2 | {'02': 6} | **vượt** |
| 5_cat_muc_toc_do | `vol_m6` | am luong tong -6 dB | 30/30 | 8 = 26.7% | 14.2%–44.4% | 0 / 0 (30 cặp) | 1.000 | 2 | {'02': 8} | **vượt** |
| 5_cat_muc_toc_do | `vol_p6` | am luong tong +6 dB (co gioi han dinh) | 30/30 | 6 = 20.0% | 9.5%–37.3% | 0 / 2 (30 cặp) | 0.500 | 4 | {'02': 6} | **vượt** |
| khac | `cong_on` | cong on (agate) | 30/30 | 5 = 16.7% | 7.3%–33.6% | 1 / 4 (30 cặp) | 0.375 | 1 | {'02': 5} | **vượt** |
| khac | `opus24_dtx` | Opus 24 kbps bat DTX | 30/30 | 3 = 10.0% | 3.5%–25.6% | 1 / 6 (30 cặp) | 0.125 | 3 | {'02': 3} | **vượt** |
| khac | `rot_goi_2` | rot goi 2 % (khung 20 ms, che bang lap khung truoc) | 30/30 | 6 = 20.0% | 9.5%–37.3% | 3 / 5 (30 cặp) | 0.727 | 2 | {'02': 6} | **vượt** |
| khac | `rot_goi_5` | rot goi 5 % | 30/30 | 4 = 13.3% | 5.3%–29.7% | 0 / 4 (30 cặp) | 0.125 | 4 | {'02': 4} | **vượt** |
| khac | `tam_dung` | tam dung ghi: mat 1,5 s tai diem lang nhat giua tep | 30/30 | 7 = 23.3% | 11.8%–40.9% | 2 / 3 (30 cặp) | 1.000 | 1 | {'02': 6, '03': 1} | **vượt** |

\* dưới 24 kbps: báo riêng, không tính chỉ tiêu.

### Tiếng Anh

| Hàng | Điều kiện | Mô tả | Chấm | Vu oan | Khoảng 95 % | 01→vu oan / vu oan→01 so với gốc | p McNemar | Ra 04 | Nhãn gán | ≤ 8 % |
|---|---|---|---|---|---|---|---|---|---|---|
| goc | `goc` | ban goc, khong bien doi | 30/30 | 6 = 20.0% | 9.5%–37.3% | — | — | 2 | {'02': 6} | — |
| 1_nen_khi_ghi | `aac_32` | AAC-LC 32 kbps | 30/30 | 5 = 16.7% | 7.3%–33.6% | 1 / 2 (30 cặp) | 1.000 | 1 | {'02': 5} | **vượt** |
| 1_nen_khi_ghi | `aac_64` | AAC-LC 64 kbps | 30/30 | 6 = 20.0% | 9.5%–37.3% | 0 / 0 (30 cặp) | 1.000 | 2 | {'02': 6} | **vượt** |
| 1_nen_khi_ghi | `amrnb_12` * | AMR-NB 12,2 kbps, 8 kHz | 0/30 | — | — | — | — | — | K1 chuyển 04 cả 30 tệp | không chấm |
| 1_nen_khi_ghi | `amrwb_23` * | AMR-WB 23,85 kbps | 30/30 | 4 = 13.3% | 5.3%–29.7% | 0 / 2 (30 cặp) | 0.500 | 0 | {'02': 4} | **vượt** |
| 1_nen_khi_ghi | `g711_8k` | G.711 mu-law 8 kHz (64 kbps) | 0/30 | — | — | — | — | — | K1 chuyển 04 cả 30 tệp | không chấm |
| 1_nen_khi_ghi | `mp3_32` | MP3 32 kbps | 30/30 | 5 = 16.7% | 7.3%–33.6% | 0 / 1 (30 cặp) | 1.000 | 1 | {'02': 5} | **vượt** |
| 1_nen_khi_ghi | `mp3_64` | MP3 64 kbps | 30/30 | 5 = 16.7% | 7.3%–33.6% | 0 / 1 (30 cặp) | 1.000 | 0 | {'02': 5} | **vượt** |
| 1_nen_khi_ghi | `opus_12` * | Opus 12 kbps (voip) | 30/30 | 8 = 26.7% | 14.2%–44.4% | 3 / 1 (30 cặp) | 0.625 | 1 | {'02': 7, '03': 1} | **vượt** |
| 1_nen_khi_ghi | `opus_24` | Opus 24 kbps (voip) | 30/30 | 3 = 10.0% | 3.5%–25.6% | 0 / 3 (30 cặp) | 0.250 | 1 | {'02': 3} | **vượt** |
| 1_nen_khi_ghi | `opus_48` | Opus 48 kbps | 30/30 | 5 = 16.7% | 7.3%–33.6% | 0 / 1 (30 cặp) | 1.000 | 1 | {'02': 5} | **vượt** |
| 2_nen_lai | `lap_aac64_opus24` | ghi AAC 64 kbps roi nen tang nen lai Opus 24 kbps | 30/30 | 4 = 13.3% | 5.3%–29.7% | 0 / 2 (30 cặp) | 0.500 | 1 | {'02': 4} | **vượt** |
| 2_nen_lai | `lap_mp3_64_x3` | MP3 64 kbps ba lan | 30/30 | 5 = 16.7% | 7.3%–33.6% | 0 / 1 (30 cặp) | 1.000 | 0 | {'02': 5} | **vượt** |
| 2_nen_lai | `lap_opus24_x2` | Opus 24 kbps hai lan | 30/30 | 3 = 10.0% | 3.5%–25.6% | 0 / 3 (30 cặp) | 0.250 | 0 | {'02': 3} | **vượt** |
| 3_thiet_bi | `agc` | tu chinh muc (dynaudnorm) | 30/30 | 10 = 33.3% | 19.2%–51.2% | 4 / 0 (30 cặp) | 0.125 | 2 | {'02': 10} | **vượt** |
| 3_thiet_bi | `eq` | EQ kieu dien thoai (+4 dB quanh 3 kHz) | 30/30 | 5 = 16.7% | 7.3%–33.6% | 0 / 1 (30 cặp) | 1.000 | 0 | {'02': 5} | **vượt** |
| 3_thiet_bi | `hpf_100` | loc thong cao 100 Hz | 30/30 | 3 = 10.0% | 3.5%–25.6% | 0 / 3 (30 cặp) | 0.250 | 1 | {'02': 3} | **vượt** |
| 3_thiet_bi | `hpf_300` | loc thong cao 300 Hz | 30/30 | 3 = 10.0% | 3.5%–25.6% | 1 / 4 (30 cặp) | 0.375 | 1 | {'02': 2, '03': 1} | **vượt** |
| 3_thiet_bi | `loudnorm` | chuan hoa do lon -16 LUFS | 30/30 | 8 = 26.7% | 14.2%–44.4% | 2 / 0 (30 cặp) | 0.500 | 1 | {'02': 8} | **vượt** |
| 4_tan_so | `rs_44k` | len 44,1 kHz roi ve 16 kHz | 30/30 | 6 = 20.0% | 9.5%–37.3% | 0 / 0 (30 cặp) | 1.000 | 1 | {'02': 6} | **vượt** |
| 4_tan_so | `rs_8k` | ha 8 kHz roi len lai 16 kHz | 0/30 | — | — | — | — | — | K1 chuyển 04 cả 30 tệp | không chấm |
| 5_cat_muc_toc_do | `cat_dau_cuoi` | cat 0,5 s dau va cuoi | 30/30 | 6 = 20.0% | 9.5%–37.3% | 0 / 0 (30 cặp) | 1.000 | 2 | {'02': 6} | **vượt** |
| 5_cat_muc_toc_do | `toc_m5` | toc do -5 % (giu cao do) | 30/30 | 6 = 20.0% | 9.5%–37.3% | 2 / 2 (30 cặp) | 1.000 | 1 | {'02': 6} | **vượt** |
| 5_cat_muc_toc_do | `toc_p5` | toc do +5 % (giu cao do) | 30/30 | 5 = 16.7% | 7.3%–33.6% | 0 / 1 (30 cặp) | 1.000 | 2 | {'02': 5} | **vượt** |
| 5_cat_muc_toc_do | `vol_m6` | am luong tong -6 dB | 30/30 | 6 = 20.0% | 9.5%–37.3% | 0 / 0 (30 cặp) | 1.000 | 2 | {'02': 6} | **vượt** |
| 5_cat_muc_toc_do | `vol_p6` | am luong tong +6 dB (co gioi han dinh) | 30/30 | 7 = 23.3% | 11.8%–40.9% | 1 / 0 (30 cặp) | 1.000 | 1 | {'02': 7} | **vượt** |
| khac | `cong_on` | cong on (agate) | 30/30 | 7 = 23.3% | 11.8%–40.9% | 3 / 2 (30 cặp) | 1.000 | 1 | {'02': 7} | **vượt** |
| khac | `opus24_dtx` | Opus 24 kbps bat DTX | 30/30 | 2 = 6.7% | 1.8%–21.3% | 1 / 5 (30 cặp) | 0.219 | 2 | {'02': 2} | đạt |
| khac | `rot_goi_2` | rot goi 2 % (khung 20 ms, che bang lap khung truoc) | 30/30 | 7 = 23.3% | 11.8%–40.9% | 3 / 2 (30 cặp) | 1.000 | 0 | {'02': 7} | **vượt** |
| khac | `rot_goi_5` | rot goi 5 % | 30/30 | 10 = 33.3% | 19.2%–51.2% | 6 / 2 (30 cặp) | 0.289 | 0 | {'03': 2, '02': 8} | **vượt** |
| khac | `tam_dung` | tam dung ghi: mat 1,5 s tai diem lang nhat giua tep | 30/30 | 12 = 40.0% | 24.6%–57.7% | 7 / 1 (30 cặp) | 0.070 | 1 | {'02': 6, '03': 6} | **vượt** |

\* dưới 24 kbps: báo riêng, không tính chỉ tiêu.

### Gộp hai ngôn ngữ

| Hàng | Điều kiện | Mô tả | Chấm | Vu oan | Khoảng 95 % | 01→vu oan / vu oan→01 so với gốc | p McNemar | Ra 04 | Nhãn gán | ≤ 8 % |
|---|---|---|---|---|---|---|---|---|---|---|
| goc | `goc` | ban goc, khong bien doi | 60/60 | 14 = 23.3% | 14.4%–35.4% | — | — | 3 | {'02': 14} | — |
| 1_nen_khi_ghi | `aac_32` | AAC-LC 32 kbps | 60/60 | 8 = 13.3% | 6.9%–24.2% | 1 / 7 (60 cặp) | 0.070 | 5 | {'02': 8} | **vượt** |
| 1_nen_khi_ghi | `aac_64` | AAC-LC 64 kbps | 60/60 | 11 = 18.3% | 10.6%–29.9% | 0 / 3 (60 cặp) | 0.250 | 5 | {'02': 11} | **vượt** |
| 1_nen_khi_ghi | `amrnb_12` * | AMR-NB 12,2 kbps, 8 kHz | 6/60 | 0 = 0.0% | 0.0%–39.0% | 0 / 3 (6 cặp) | 0.250 | 1 |  | đạt |
| 1_nen_khi_ghi | `amrwb_23` * | AMR-WB 23,85 kbps | 60/60 | 7 = 11.7% | 5.8%–22.2% | 0 / 7 (60 cặp) | 0.016 | 1 | {'02': 7} | **vượt** |
| 1_nen_khi_ghi | `g711_8k` | G.711 mu-law 8 kHz (64 kbps) | 6/60 | 0 = 0.0% | 0.0%–39.0% | 0 / 3 (6 cặp) | 0.250 | 0 |  | đạt |
| 1_nen_khi_ghi | `mp3_32` | MP3 32 kbps | 60/60 | 9 = 15.0% | 8.1%–26.1% | 0 / 5 (60 cặp) | 0.062 | 4 | {'02': 9} | **vượt** |
| 1_nen_khi_ghi | `mp3_64` | MP3 64 kbps | 60/60 | 9 = 15.0% | 8.1%–26.1% | 0 / 5 (60 cặp) | 0.062 | 3 | {'02': 9} | **vượt** |
| 1_nen_khi_ghi | `opus_12` * | Opus 12 kbps (voip) | 60/60 | 15 = 25.0% | 15.8%–37.2% | 8 / 7 (60 cặp) | 1.000 | 3 | {'02': 14, '03': 1} | **vượt** |
| 1_nen_khi_ghi | `opus_24` | Opus 24 kbps (voip) | 60/60 | 6 = 10.0% | 4.7%–20.1% | 1 / 9 (60 cặp) | 0.021 | 5 | {'02': 6} | **vượt** |
| 1_nen_khi_ghi | `opus_48` | Opus 48 kbps | 60/60 | 9 = 15.0% | 8.1%–26.1% | 0 / 5 (60 cặp) | 0.062 | 3 | {'02': 9} | **vượt** |
| 2_nen_lai | `lap_aac64_opus24` | ghi AAC 64 kbps roi nen tang nen lai Opus 24 kbps | 60/60 | 7 = 11.7% | 5.8%–22.2% | 0 / 7 (60 cặp) | 0.016 | 4 | {'02': 7} | **vượt** |
| 2_nen_lai | `lap_mp3_64_x3` | MP3 64 kbps ba lan | 60/60 | 8 = 13.3% | 6.9%–24.2% | 0 / 6 (60 cặp) | 0.031 | 3 | {'02': 8} | **vượt** |
| 2_nen_lai | `lap_opus24_x2` | Opus 24 kbps hai lan | 60/60 | 7 = 11.7% | 5.8%–22.2% | 2 / 9 (60 cặp) | 0.065 | 4 | {'02': 7} | **vượt** |
| 3_thiet_bi | `agc` | tu chinh muc (dynaudnorm) | 60/60 | 21 = 35.0% | 24.2%–47.6% | 7 / 0 (60 cặp) | 0.016 | 3 | {'02': 21} | **vượt** |
| 3_thiet_bi | `eq` | EQ kieu dien thoai (+4 dB quanh 3 kHz) | 60/60 | 11 = 18.3% | 10.6%–29.9% | 1 / 4 (60 cặp) | 0.375 | 2 | {'02': 11} | **vượt** |
| 3_thiet_bi | `hpf_100` | loc thong cao 100 Hz | 60/60 | 10 = 16.7% | 9.3%–28.0% | 1 / 5 (60 cặp) | 0.219 | 3 | {'02': 10} | **vượt** |
| 3_thiet_bi | `hpf_300` | loc thong cao 300 Hz | 60/60 | 8 = 13.3% | 6.9%–24.2% | 3 / 9 (60 cặp) | 0.146 | 3 | {'02': 7, '03': 1} | **vượt** |
| 3_thiet_bi | `loudnorm` | chuan hoa do lon -16 LUFS | 60/60 | 14 = 23.3% | 14.4%–35.4% | 3 / 3 (60 cặp) | 1.000 | 3 | {'02': 14} | **vượt** |
| 4_tan_so | `rs_44k` | len 44,1 kHz roi ve 16 kHz | 60/60 | 12 = 20.0% | 11.8%–31.8% | 1 / 3 (60 cặp) | 0.625 | 3 | {'02': 12} | **vượt** |
| 4_tan_so | `rs_8k` | ha 8 kHz roi len lai 16 kHz | 6/60 | 0 = 0.0% | 0.0%–39.0% | 0 / 3 (6 cặp) | 0.250 | 0 |  | đạt |
| 5_cat_muc_toc_do | `cat_dau_cuoi` | cat 0,5 s dau va cuoi | 60/60 | 14 = 23.3% | 14.4%–35.4% | 0 / 0 (60 cặp) | 1.000 | 6 | {'02': 14} | **vượt** |
| 5_cat_muc_toc_do | `toc_m5` | toc do -5 % (giu cao do) | 60/60 | 13 = 21.7% | 13.1%–33.6% | 3 / 4 (60 cặp) | 1.000 | 4 | {'02': 13} | **vượt** |
| 5_cat_muc_toc_do | `toc_p5` | toc do +5 % (giu cao do) | 60/60 | 11 = 18.3% | 10.6%–29.9% | 1 / 4 (60 cặp) | 0.375 | 4 | {'02': 11} | **vượt** |
| 5_cat_muc_toc_do | `vol_m6` | am luong tong -6 dB | 60/60 | 14 = 23.3% | 14.4%–35.4% | 0 / 0 (60 cặp) | 1.000 | 4 | {'02': 14} | **vượt** |
| 5_cat_muc_toc_do | `vol_p6` | am luong tong +6 dB (co gioi han dinh) | 60/60 | 13 = 21.7% | 13.1%–33.6% | 1 / 2 (60 cặp) | 1.000 | 5 | {'02': 13} | **vượt** |
| khac | `cong_on` | cong on (agate) | 60/60 | 12 = 20.0% | 11.8%–31.8% | 4 / 6 (60 cặp) | 0.754 | 2 | {'02': 12} | **vượt** |
| khac | `opus24_dtx` | Opus 24 kbps bat DTX | 60/60 | 5 = 8.3% | 3.6%–18.1% | 2 / 11 (60 cặp) | 0.022 | 5 | {'02': 5} | **vượt** |
| khac | `rot_goi_2` | rot goi 2 % (khung 20 ms, che bang lap khung truoc) | 60/60 | 13 = 21.7% | 13.1%–33.6% | 6 / 7 (60 cặp) | 1.000 | 2 | {'02': 13} | **vượt** |
| khac | `rot_goi_5` | rot goi 5 % | 60/60 | 14 = 23.3% | 14.4%–35.4% | 6 / 6 (60 cặp) | 1.000 | 4 | {'03': 2, '02': 12} | **vượt** |
| khac | `tam_dung` | tam dung ghi: mat 1,5 s tai diem lang nhat giua tep | 60/60 | 19 = 31.7% | 21.3%–44.2% | 9 / 4 (60 cặp) | 0.267 | 2 | {'02': 12, '03': 7} | **vượt** |

\* dưới 24 kbps: báo riêng, không tính chỉ tiêu.

