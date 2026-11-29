# Kiem thu dau-cuoi v9 - diem van hanh F (dinh tuyen fold (ngoai mau)), 911 tep tu nhien (natvi, naten), 2026-11-26 20:33

- Cau hinh: k1x BAT · ngon ngu LID (khong bao truoc) · PDF bat · bound/reg/heads = fuse1/fuse1/h2 · tep nguong thresholds_v9F.json (sha1 3cf1466784) · kiem sha1 checkpoint: verified · strict BAT · hieu chinh: verified
- Mau: toi da 60 tep / kieu co thao tac, 60 tep / kieu tep that (goc), 20 tep that / (bo, kenh ung dung); KHONG loc theo K1 da luu: K1x chay that quyet dinh
- Loai khoi MAU khi lap mau (khong phai Constraint): {'natvi': {'goc': {'thieu_wav': 4821, 'ngoai_pham_vi': 200}, 'app_that': {'thieu_wav': 1316}}, 'naten': {'goc': {'lockbox': 1637, 'thieu_wav': 1984, 'ngoai_pham_vi': 24}, 'app_that': {'lockbox': 323, 'thieu_wav': 390}}}
- **Req 14 (ho so khong tu mau thuan)**: 911/911
- **Req 12 (moi thao tac co anh + >= 2 dau hieu + giai thich)**: 480/480 thao tac
- PDF: 911/911 tep co bao_cao.pdf
- Ngon ngu dung: 817/865 tep duoc cham (nguon: {'lid': 865})
- Xac suat ca tep: co hieu chinh (OOF 5 fold; dinh tuyen fold: mo hinh ngoai mau, buoc hieu chinh TRONG MAU cho fold cua tung tep (bo hieu chinh hoc ca fold do))
- Dau ca tep theo fold: heads_final_h2_f{k} hoc lai 10/10, khong trung het OOF (xem heads2_h2_perfold.md)
- 04 do phan tich (luat 5) theo duong: {'K3_vung_xam': 19, 'K5_khong_con_dong': 19}
- K1 da luu vs K1x that: luu 04 41 tep -> that 04 39; luu khong 04 841 tep -> that 04 7

**CHI TIEU CHINH - tang goc (tep goc)**: chay 788 tep, bi loai (Constraint 04 / tu choi) 42, DUOC CHAM 746

- **Req 1 macro-F1 01/02/03** (04 = bo sot nhan dung) = 0.531 [bootstrap theo nguoi noi 0.502-0.570] (01 0.256 · 02 0.699 · 03 0.638) · chi tieu >= 0,86
- **Req 2 khong bo sot** (tep sua -> 02/03; ra 04 = khong bat) = 0.559 [0.521-0.596] (373/667) · >= 0,90
- **Req 3 dang tin** (02/03 ma that bi sua) = 0.937 [0.909-0.957] (373/398) · >= 0,97
- **Req 4 vu oan** (tep that -> 02/03; tep that ra 04 van o mau so) = 0.316 [0.224-0.425] (25/79) · <= 0,03
- **Req 9 tu choi dung muc** (04 phan tich / tep duoc cham) = 0.017 [0.010-0.030] (13/746) · <= 0,08
- tep that ra 01 = 0.671 [0.561-0.764] (53/79) · tep co thao tac 03 gan dung 03 = 0.473 [0.429-0.519] (222/469)

**Theo ngon ngu (tang goc)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| en | 259 | 19 | 240 | 0.597 | 0.659 [0.594-0.719] (143/217) | 0.261 [0.125-0.465] (6/23) | 0.008 [0.002-0.030] (2/240) |
| vi | 529 | 23 | 506 | 0.498 | 0.511 [0.465-0.557] (230/450) | 0.339 [0.229-0.470] (19/56) | 0.022 [0.012-0.039] (11/506) |

**Theo fold nguoi noi (tang goc; fold 0 chua ~56 % natvi -> mo hinh / nguong fold 0 hoc tren it du lieu Viet)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| fold 0 | 333 | 9 | 324 | 0.532 | 0.564 [0.506-0.620] (163/289) | 0.343 [0.208-0.508] (12/35) | 0.006 [0.002-0.022] (2/324) |
| fold 1 | 103 | 8 | 95 | 0.543 | 0.614 [0.509-0.709] (54/88) | 0.286 [0.082-0.641] (2/7) | 0.032 [0.011-0.089] (3/95) |
| fold 2 | 126 | 13 | 113 | 0.515 | 0.539 [0.443-0.633] (55/102) | 0.364 [0.152-0.646] (4/11) | 0.018 [0.005-0.062] (2/113) |
| fold 3 | 118 | 7 | 111 | 0.533 | 0.569 [0.472-0.661] (58/102) | 0.222 [0.063-0.547] (2/9) | 0.018 [0.005-0.063] (2/111) |
| fold 4 | 108 | 5 | 103 | 0.512 | 0.500 [0.397-0.603] (43/86) | 0.294 [0.133-0.531] (5/17) | 0.039 [0.015-0.096] (4/103) |

**Theo do dai tep (tang goc)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| <= 20 s | 785 | 42 | 743 | 0.530 | 0.557 [0.519-0.595] (370/664) | 0.316 [0.224-0.425] (25/79) | 0.017 [0.010-0.030] (13/743) |
| > 20 s | 3 | 0 | 3 | 1.000 | 1.000 [0.438-1.000] (3/3) | - (n=0) | 0.000 [0.000-0.562] (0/3) |

**BAO RIENG - tep THAT qua kenh ung dung (khu on mac dinh = 01, quyet dinh 4)**: chay 123 tep, bi loai (Constraint 04 / tu choi) 4, DUOC CHAM 119

- **Req 1 macro-F1 01/02/03** (04 = bo sot nhan dung) = 0.670 [bootstrap theo nguoi noi 0.531-0.761] (01 0.670) · chi tieu >= 0,86
- **Req 2 khong bo sot** (tep sua -> 02/03; ra 04 = khong bat) = - (n=0) · >= 0,90
- **Req 3 dang tin** (02/03 ma that bi sua) = 0.000 [0.000-0.068] (0/53) · >= 0,97
- **Req 4 vu oan** (tep that -> 02/03; tep that ra 04 van o mau so) = 0.445 [0.359-0.535] (53/119) · <= 0,03
- **Req 9 tu choi dung muc** (04 phan tich / tep duoc cham) = 0.050 [0.023-0.106] (6/119) · <= 0,08
- tep that ra 01 = 0.504 [0.416-0.592] (60/119) · tep co thao tac 03 gan dung 03 = - (n=0)

**Tep that qua kenh ung dung, theo (bo, kenh)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| naten · app_goi_ghi_lai | 10 | 0 | 10 | 0.182 | - (n=0) | 0.900 [0.596-0.982] (9/10) | 0.000 [0.000-0.278] (0/10) |
| naten · app_volte_ghi_cuoc_goi | 13 | 2 | 11 | 0.706 | - (n=0) | 0.364 [0.152-0.646] (4/11) | 0.091 [0.016-0.377] (1/11) |
| naten · app_whatsapp_telegram | 11 | 0 | 11 | 0.429 | - (n=0) | 0.727 [0.434-0.903] (8/11) | 0.000 [0.000-0.259] (0/11) |
| naten · app_zalo_tin_nhan | 9 | 0 | 9 | 0.615 | - (n=0) | 0.444 [0.189-0.733] (4/9) | 0.111 [0.020-0.435] (1/9) |
| natvi · app_goi_ghi_lai | 20 | 1 | 19 | 0.733 | - (n=0) | 0.368 [0.191-0.590] (7/19) | 0.053 [0.009-0.246] (1/19) |
| natvi · app_volte_ghi_cuoc_goi | 20 | 0 | 20 | 0.750 | - (n=0) | 0.300 [0.145-0.519] (6/20) | 0.100 [0.028-0.301] (2/20) |
| natvi · app_whatsapp_telegram | 20 | 1 | 19 | 0.733 | - (n=0) | 0.368 [0.191-0.590] (7/19) | 0.053 [0.009-0.246] (1/19) |
| natvi · app_zalo_tin_nhan | 20 | 0 | 20 | 0.750 | - (n=0) | 0.400 [0.219-0.613] (8/20) | 0.000 [0.000-0.161] (0/20) |

**Tep bi loai theo ly do** (Constraint 04 / tu choi cua K1x chay that; dieu kien hoc 04 cua Product tinh nhu K1)

| Tang | Bo | chay | bi loai (K1 04 / tu choi) | ly do | so tep | ti le / tep chay |
|---|---|---|---|---|---|---|
| app_that | naten | 43 | 2 | quá nhỏ | 2 | 0.047 |
| app_that | natvi | 80 | 2 | quá ít tiếng nói | 2 | 0.025 |
| goc | naten | 259 | 19 | quá nhỏ | 12 | 0.046 |
| goc | naten | 259 | 19 | quá ít tiếng nói | 4 | 0.015 |
| goc | naten | 259 | 19 | độ dài ngoài 3 giây – 10 phút | 3 | 0.012 |
| goc | naten | 259 | 19 | băng hẹp | 1 | 0.004 |
| goc | natvi | 529 | 23 | quá ít tiếng nói | 10 | 0.019 |
| goc | natvi | 529 | 23 | độ dài ngoài 3 giây – 10 phút | 6 | 0.011 |
| goc | natvi | 529 | 23 | ồn quá | 6 | 0.011 |
| goc | natvi | 529 | 23 | băng hẹp | 1 | 0.002 |

**Ma tran nham lan - tang goc** (hang: nhan dung, cot: nhan he thong; 'K1 04' = bi loai, khong cham)

| | 01 | 02 | 03 | 04 | K1 04 |
|---|---|---|---|---|---|
| **01** | 53 | 23 | 2 | 1 | 1 |
| **02** | 60 | 129 | 3 | 6 | 15 |
| **03** | 222 | 19 | 222 | 6 | 26 |

**Dung nhan theo (tang, bo, kieu)** - tep duoc cham, Wilson 95 %

| Tang | Bo | Kieu | chay | K1 04 | cham | dung | khoang 95 % | ra 01 | ra 04 | nguon |
|---|---|---|---|---|---|---|---|---|---|---|
| app_that | naten | nen_cuc_bo_ky | 27 | 0 | 27 | 11% | 4%-28% | 3 | 0 | {'voxp': 20, 'edacc': 6, 'ami': 1} |
| app_that | naten | nguyen_ban | 16 | 2 | 14 | 79% | 52%-92% | 11 | 2 | {'voxp': 6, 'edacc': 5, 'ami': 5} |
| app_that | natvi | nen_cuc_bo_ky | 32 | 0 | 32 | 25% | 13%-42% | 8 | 0 | {'vss': 14, 'vox': 10, 'celeb': 8} |
| app_that | natvi | nen_toan_cuc | 5 | 0 | 5 | 100% | 57%-100% | 5 | 0 | {'vss': 3, 'celeb': 1, 'vox': 1} |
| app_that | natvi | nguyen_ban | 17 | 0 | 17 | 65% | 41%-83% | 11 | 4 | {'celeb': 10, 'vss': 7} |
| app_that | natvi | nguyen_ban_vsasv | 26 | 2 | 24 | 92% | 74%-98% | 22 | 0 | {'vsasv': 26} |
| goc | naten | da_ghep_giong | 12 | 0 | 12 | 50% | 25%-75% | 1 | 0 | {'voxp': 3, 'edacc': 7, 'ami': 2} |
| goc | naten | da_ghep_nen | 14 | 0 | 14 | 71% | 45%-88% | 3 | 0 | {'voxp': 8, 'edacc': 2, 'ami': 4} |
| goc | naten | da_hai_cho | 13 | 3 | 10 | 80% | 49%-94% | 2 | 0 | {'voxp': 2, 'edacc': 5, 'ami': 6} |
| goc | naten | ghep_chen | 11 | 1 | 10 | 80% | 49%-94% | 2 | 0 | {'edacc': 5, 'ami': 3, 'voxp': 3} |
| goc | naten | ghep_chen_ky | 14 | 1 | 13 | 69% | 42%-87% | 4 | 0 | {'voxp': 5, 'edacc': 5, 'ami': 4} |
| goc | naten | ghep_chen_vung | 11 | 1 | 10 | 80% | 49%-94% | 2 | 0 | {'voxp': 4, 'edacc': 5, 'ami': 2} |
| goc | naten | ghep_thay | 15 | 1 | 14 | 79% | 52%-92% | 2 | 1 | {'edacc': 7, 'voxp': 6, 'ami': 2} |
| goc | naten | ghep_thay_ky | 15 | 0 | 15 | 40% | 20%-64% | 9 | 0 | {'voxp': 4, 'edacc': 7, 'ami': 4} |
| goc | naten | ghep_thay_vung | 14 | 1 | 13 | 77% | 50%-92% | 3 | 0 | {'voxp': 4, 'edacc': 7, 'ami': 3} |
| goc | naten | giong_cuc_bo | 13 | 0 | 13 | 100% | 77%-100% | 0 | 0 | {'voxp': 8, 'ami': 4, 'edacc': 1} |
| goc | naten | giong_cuc_bo_ky | 10 | 0 | 10 | 100% | 72%-100% | 0 | 0 | {'voxp': 5, 'edacc': 3, 'ami': 2} |
| goc | naten | giong_toan_cuc | 12 | 2 | 10 | 60% | 31%-83% | 3 | 1 | {'edacc': 5, 'ami': 3, 'voxp': 4} |
| goc | naten | nen_cuc_bo | 16 | 1 | 15 | 73% | 48%-89% | 4 | 0 | {'voxp': 8, 'edacc': 5, 'ami': 3} |
| goc | naten | nen_cuc_bo_ky | 6 | 0 | 6 | 0% | 0%-39% | 0 | 0 | {'voxp': 4, 'ami': 1, 'edacc': 1} |
| goc | naten | nen_toan_cuc | 17 | 1 | 16 | 31% | 14%-56% | 14 | 0 | {'edacc': 6, 'voxp': 8, 'ami': 3} |
| goc | naten | nguyen_ban | 14 | 0 | 14 | 100% | 78%-100% | 14 | 0 | {'voxp': 8, 'edacc': 4, 'ami': 2} |
| goc | naten | xoa_loi | 16 | 2 | 14 | 50% | 27%-73% | 7 | 0 | {'edacc': 7, 'voxp': 6, 'ami': 3} |
| goc | naten | xoa_loi_ky | 15 | 2 | 13 | 15% | 4%-42% | 11 | 0 | {'edacc': 9, 'ami': 3, 'voxp': 3} |
| goc | naten | xoa_loi_vung | 21 | 3 | 18 | 56% | 34%-75% | 8 | 0 | {'edacc': 5, 'voxp': 9, 'ami': 7} |
| goc | natvi | da_ghep_giong | 21 | 0 | 21 | 38% | 21%-59% | 5 | 0 | {'vss': 8, 'vox': 6, 'celeb': 7} |
| goc | natvi | da_ghep_nen | 24 | 1 | 23 | 17% | 7%-37% | 16 | 2 | {'vss': 4, 'celeb': 13, 'vox': 7} |
| goc | natvi | da_hai_cho | 17 | 1 | 16 | 56% | 33%-77% | 7 | 0 | {'vox': 3, 'vss': 8, 'celeb': 6} |
| goc | natvi | doi_giong_ai | 21 | 7 | 14 | 86% | 60%-96% | 2 | 0 | {'vsasv': 21} |
| goc | natvi | ghep_chen | 22 | 1 | 21 | 52% | 32%-72% | 10 | 0 | {'vss': 10, 'celeb': 6, 'vox': 6} |
| goc | natvi | ghep_chen_ky | 27 | 1 | 26 | 54% | 35%-71% | 12 | 0 | {'vss': 12, 'celeb': 11, 'vox': 4} |
| goc | natvi | ghep_chen_vung | 20 | 0 | 20 | 80% | 58%-92% | 4 | 0 | {'vss': 7, 'vox': 5, 'celeb': 8} |
| goc | natvi | ghep_thay | 32 | 1 | 31 | 55% | 38%-71% | 14 | 0 | {'vox': 9, 'vss': 10, 'celeb': 13} |
| goc | natvi | ghep_thay_ky | 29 | 1 | 28 | 29% | 15%-47% | 18 | 1 | {'vox': 9, 'vss': 10, 'celeb': 10} |
| goc | natvi | ghep_thay_vung | 27 | 0 | 27 | 41% | 25%-59% | 16 | 0 | {'vss': 12, 'vox': 7, 'celeb': 8} |
| goc | natvi | giong_cuc_bo | 28 | 1 | 27 | 85% | 68%-94% | 3 | 0 | {'vox': 7, 'vss': 11, 'celeb': 10} |
| goc | natvi | giong_cuc_bo_ky | 22 | 0 | 22 | 73% | 52%-87% | 6 | 0 | {'vss': 8, 'celeb': 10, 'vox': 4} |
| goc | natvi | giong_toan_cuc | 23 | 1 | 22 | 41% | 23%-61% | 13 | 0 | {'vss': 7, 'celeb': 14, 'vox': 2} |
| goc | natvi | may_ca_file | 7 | 0 | 7 | 0% | 0%-35% | 3 | 1 | {'vox': 7} |
| goc | natvi | may_chen | 6 | 0 | 6 | 83% | 44%-97% | 1 | 0 | {'vox': 6} |
| goc | natvi | may_thay | 16 | 0 | 16 | 62% | 39%-82% | 6 | 0 | {'vox': 16} |
| goc | natvi | nen_cuc_bo | 34 | 2 | 32 | 75% | 58%-87% | 6 | 0 | {'vox': 5, 'vss': 15, 'celeb': 14} |
| goc | natvi | nen_cuc_bo_ky | 15 | 0 | 15 | 7% | 1%-30% | 1 | 0 | {'vox': 6, 'vss': 6, 'celeb': 3} |
| goc | natvi | nen_toan_cuc | 23 | 0 | 23 | 26% | 13%-46% | 15 | 5 | {'vss': 10, 'celeb': 11, 'vox': 2} |
| goc | natvi | nguyen_ban | 27 | 0 | 27 | 81% | 63%-92% | 22 | 1 | {'vss': 11, 'celeb': 12, 'vox': 4} |
| goc | natvi | nguyen_ban_vsasv | 12 | 1 | 11 | 91% | 62%-98% | 10 | 0 | {'vsasv': 12} |
| goc | natvi | xoa_loi | 27 | 2 | 25 | 24% | 11%-43% | 19 | 0 | {'celeb': 9, 'vss': 14, 'vox': 4} |
| goc | natvi | xoa_loi_ky | 28 | 2 | 26 | 8% | 2%-24% | 24 | 0 | {'celeb': 10, 'vox': 6, 'vss': 12} |
| goc | natvi | xoa_loi_vung | 21 | 1 | 20 | 30% | 15%-52% | 13 | 1 | {'vss': 13, 'celeb': 7, 'vox': 1} |

**Theo nguon - tang goc** (tep duoc cham; tep that: vu oan; tep sua: dung nhan)

| Bo | Nguon | that n | vu oan | sua n | dung |
|---|---|---|---|---|---|
| naten | ami | 3 | 0.33 | 42 | 0.60 |
| naten | edacc | 6 | 0.17 | 88 | 0.58 |
| naten | voxp | 14 | 0.29 | 87 | 0.70 |
| natvi | celeb | 16 | 0.25 | 156 | 0.44 |
| natvi | vox | 10 | 0.50 | 113 | 0.45 |
| natvi | vsasv | 11 | 0.09 | 14 | 0.86 |
| natvi | vss | 19 | 0.47 | 167 | 0.50 |

**Thoi gian** (CPU, int8; RTF = giay xu ly / giay am thanh; tep ngan -> RTF cao vi chi phi co dinh)

| Tang | giay trung vi | RTF trung vi |
|---|---|---|
| k1 | 2.87 | 0.34 |
| xlsr | 1.15 | 0.12 |
| tcn | 0.02 | 0.00 |
| decode | 0.01 | 0.00 |
| total | 4.08 | 0.50 |
| tong_s | 4.55 | 0.54 |
| K1 + XLS-R + TCN + dau ca file | 3.97 | 0.49 |
| K9 phiếu + giải thích | 0.00 | 0.00 |
| K9 ảnh | 0.36 | 0.05 |
| K9 báo cáo HTML | 0.00 | 0.00 |
| K9 PDF (Chrome) | 0.73 | 0.09 |

Fold nguoi noi cua mau: {0: 387, 1: 109, 2: 157, 3: 135, 4: 123} · loi chay (khong co ho so, khong tinh): 0
