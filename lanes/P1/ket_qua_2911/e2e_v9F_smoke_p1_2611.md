# Kiem thu dau-cuoi v9 - diem van hanh F (dinh tuyen fold (ngoai mau)), 30 tep tu nhien (natvi, naten), 2026-11-26 18:47

- Cau hinh: k1x BAT · ngon ngu LID (khong bao truoc) · PDF bat · bound/reg/heads = fuse1/fuse1/h2 · tep nguong thresholds_v9F.json (sha1 3cf1466784) · kiem sha1 checkpoint: verified · strict BAT · hieu chinh: verified
- Mau: toi da 60 tep / kieu co thao tac, 60 tep / kieu tep that (goc), 20 tep that / (bo, kenh ung dung); KHONG loc theo K1 da luu: K1x chay that quyet dinh
- Loai khoi MAU khi lap mau (khong phai Constraint): {'natvi': {'goc': {'thieu_wav': 4821, 'ngoai_pham_vi': 200}, 'app_that': {'thieu_wav': 1316}}, 'naten': {'goc': {'lockbox': 1637, 'thieu_wav': 1984, 'ngoai_pham_vi': 24}, 'app_that': {'lockbox': 323, 'thieu_wav': 390}}}
- **Req 14 (ho so khong tu mau thuan)**: 30/30
- **Req 12 (moi thao tac co anh + >= 2 dau hieu + giai thich)**: 19/19 thao tac
- PDF: 30/30 tep co bao_cao.pdf
- Ngon ngu dung: 29/29 tep duoc cham (nguon: {'lid': 29})
- Xac suat ca tep: co hieu chinh (OOF 5 fold; dinh tuyen fold: mo hinh ngoai mau, buoc hieu chinh TRONG MAU cho fold cua tung tep (bo hieu chinh hoc ca fold do))
- Dau ca tep theo fold: heads_final_h2_f{k} hoc lai 10/10, khong trung het OOF (xem heads2_h2_perfold.md)
- 04 do phan tich (luat 5) theo duong: {}
- K1 da luu vs K1x that: luu 04 1 tep -> that 04 1; luu khong 04 28 tep -> that 04 0

**CHI TIEU CHINH - tang goc (tep goc)**: chay 26 tep, bi loai (Constraint 04 / tu choi) 1, DUOC CHAM 25

- **Req 1 macro-F1 01/02/03** (04 = bo sot nhan dung) = 0.616 [bootstrap theo nguoi noi 0.409-0.835] (01 0.333 · 02 0.800 · 03 0.714) · chi tieu >= 0,86
- **Req 2 khong bo sot** (tep sua -> 02/03; ra 04 = khong bat) = 0.652 [0.449-0.812] (15/23) · >= 0,90
- **Req 3 dang tin** (02/03 ma that bi sua) = 1.000 [0.796-1.000] (15/15) · >= 0,97
- **Req 4 vu oan** (tep that -> 02/03; tep that ra 04 van o mau so) = 0.000 [0.000-0.658] (0/2) · <= 0,03
- **Req 9 tu choi dung muc** (04 phan tich / tep duoc cham) = 0.000 [0.000-0.133] (0/25) · <= 0,08
- tep that ra 01 = 1.000 [0.342-1.000] (2/2) · tep co thao tac 03 gan dung 03 = 0.556 [0.337-0.754] (10/18)

**Theo ngon ngu (tang goc)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| en | 7 | 0 | 7 | 0.944 | 0.857 [0.487-0.974] (6/7) | - (n=0) | 0.000 [0.000-0.354] (0/7) |
| vi | 19 | 1 | 18 | 0.554 | 0.562 [0.332-0.769] (9/16) | 0.000 [0.000-0.658] (0/2) | 0.000 [0.000-0.176] (0/18) |

**Theo fold nguoi noi (tang goc; fold 0 chua ~56 % natvi -> mo hinh / nguong fold 0 hoc tren it du lieu Viet)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| fold 0 | 11 | 0 | 11 | 0.610 | 0.500 [0.237-0.763] (5/10) | 0.000 [0.000-0.793] (0/1) | 0.000 [0.000-0.259] (0/11) |
| fold 1 | 4 | 0 | 4 | 0.583 | 0.750 [0.301-0.954] (3/4) | - (n=0) | 0.000 [0.000-0.490] (0/4) |
| fold 2 | 3 | 0 | 3 | 1.000 | 1.000 [0.438-1.000] (3/3) | - (n=0) | 0.000 [0.000-0.562] (0/3) |
| fold 3 | 5 | 0 | 5 | 0.833 | 0.800 [0.376-0.964] (4/5) | - (n=0) | 0.000 [0.000-0.434] (0/5) |
| fold 4 | 3 | 1 | 2 | 0.333 | 0.000 [0.000-0.793] (0/1) | 0.000 [0.000-0.793] (0/1) | 0.000 [0.000-0.658] (0/2) |

**Theo do dai tep (tang goc)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| <= 20 s | 26 | 1 | 25 | 0.616 | 0.652 [0.449-0.812] (15/23) | 0.000 [0.000-0.658] (0/2) | 0.000 [0.000-0.133] (0/25) |

**BAO RIENG - tep THAT qua kenh ung dung (khu on mac dinh = 01, quyet dinh 4)**: chay 4 tep, bi loai (Constraint 04 / tu choi) 0, DUOC CHAM 4

- **Req 1 macro-F1 01/02/03** (04 = bo sot nhan dung) = 0.400 [bootstrap theo nguoi noi 0.000-0.857] (01 0.400) · chi tieu >= 0,86
- **Req 2 khong bo sot** (tep sua -> 02/03; ra 04 = khong bat) = - (n=0) · >= 0,90
- **Req 3 dang tin** (02/03 ma that bi sua) = 0.000 [0.000-0.562] (0/3) · >= 0,97
- **Req 4 vu oan** (tep that -> 02/03; tep that ra 04 van o mau so) = 0.750 [0.301-0.954] (3/4) · <= 0,03
- **Req 9 tu choi dung muc** (04 phan tich / tep duoc cham) = 0.000 [0.000-0.490] (0/4) · <= 0,08
- tep that ra 01 = 0.250 [0.046-0.699] (1/4) · tep co thao tac 03 gan dung 03 = - (n=0)

**Tep that qua kenh ung dung, theo (bo, kenh)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| naten · app_goi_ghi_lai | 1 | 0 | 1 | 0.000 | - (n=0) | 1.000 [0.207-1.000] (1/1) | 0.000 [0.000-0.793] (0/1) |
| naten · app_whatsapp_telegram | 1 | 0 | 1 | 0.000 | - (n=0) | 1.000 [0.207-1.000] (1/1) | 0.000 [0.000-0.793] (0/1) |
| natvi · app_zalo_tin_nhan | 2 | 0 | 2 | 0.667 | - (n=0) | 0.500 [0.095-0.905] (1/2) | 0.000 [0.000-0.658] (0/2) |

**Tep bi loai theo ly do** (Constraint 04 / tu choi cua K1x chay that; dieu kien hoc 04 cua Product tinh nhu K1)

| Tang | Bo | chay | bi loai (K1 04 / tu choi) | ly do | so tep | ti le / tep chay |
|---|---|---|---|---|---|---|
| app_that | naten | 2 | 0 | - | 0 | 0.000 |
| app_that | natvi | 2 | 0 | - | 0 | 0.000 |
| goc | naten | 7 | 0 | - | 0 | 0.000 |
| goc | natvi | 19 | 1 | quá ít tiếng nói | 1 | 0.053 |

**Ma tran nham lan - tang goc** (hang: nhan dung, cot: nhan he thong; 'K1 04' = bi loai, khong cham)

| | 01 | 02 | 03 | 04 | K1 04 |
|---|---|---|---|---|---|
| **01** | 2 | 0 | 0 | 0 | 0 |
| **02** | 1 | 4 | 0 | 0 | 1 |
| **03** | 7 | 1 | 10 | 0 | 0 |

**Dung nhan theo (tang, bo, kieu)** - tep duoc cham, Wilson 95 %

| Tang | Bo | Kieu | chay | K1 04 | cham | dung | khoang 95 % | ra 01 | ra 04 | nguon |
|---|---|---|---|---|---|---|---|---|---|---|
| app_that | naten | nen_cuc_bo_ky | 2 | 0 | 2 | 0% | 0%-66% | 0 | 0 | {'voxp': 2} |
| app_that | natvi | nen_cuc_bo_ky | 1 | 0 | 1 | 100% | 21%-100% | 1 | 0 | {'vss': 1} |
| app_that | natvi | nguyen_ban_vsasv | 1 | 0 | 1 | 0% | 0%-79% | 0 | 0 | {'vsasv': 1} |
| goc | naten | da_hai_cho | 1 | 0 | 1 | 100% | 21%-100% | 0 | 0 | {'edacc': 1} |
| goc | naten | ghep_chen | 1 | 0 | 1 | 100% | 21%-100% | 0 | 0 | {'voxp': 1} |
| goc | naten | ghep_chen_ky | 1 | 0 | 1 | 100% | 21%-100% | 0 | 0 | {'edacc': 1} |
| goc | naten | ghep_thay | 1 | 0 | 1 | 0% | 0%-79% | 1 | 0 | {'edacc': 1} |
| goc | naten | giong_toan_cuc | 2 | 0 | 2 | 100% | 34%-100% | 0 | 0 | {'edacc': 1, 'ami': 1} |
| goc | naten | xoa_loi | 1 | 0 | 1 | 100% | 21%-100% | 0 | 0 | {'edacc': 1} |
| goc | natvi | da_ghep_giong | 2 | 0 | 2 | 0% | 0%-66% | 1 | 0 | {'vss': 1, 'vox': 1} |
| goc | natvi | da_ghep_nen | 1 | 0 | 1 | 100% | 21%-100% | 0 | 0 | {'celeb': 1} |
| goc | natvi | da_hai_cho | 1 | 0 | 1 | 0% | 0%-79% | 1 | 0 | {'vss': 1} |
| goc | natvi | ghep_chen_ky | 1 | 0 | 1 | 100% | 21%-100% | 0 | 0 | {'vss': 1} |
| goc | natvi | ghep_chen_vung | 1 | 0 | 1 | 100% | 21%-100% | 0 | 0 | {'celeb': 1} |
| goc | natvi | ghep_thay | 1 | 0 | 1 | 100% | 21%-100% | 0 | 0 | {'vss': 1} |
| goc | natvi | ghep_thay_vung | 2 | 0 | 2 | 50% | 9%-91% | 1 | 0 | {'vss': 1, 'vox': 1} |
| goc | natvi | giong_cuc_bo | 1 | 1 | 0 | nan% | nan%-nan% | 0 | 0 | {'vox': 1} |
| goc | natvi | giong_toan_cuc | 2 | 0 | 2 | 50% | 9%-91% | 1 | 0 | {'vss': 1, 'celeb': 1} |
| goc | natvi | may_thay | 1 | 0 | 1 | 100% | 21%-100% | 0 | 0 | {'vox': 1} |
| goc | natvi | nen_cuc_bo | 1 | 0 | 1 | 100% | 21%-100% | 0 | 0 | {'vss': 1} |
| goc | natvi | nguyen_ban | 2 | 0 | 2 | 100% | 34%-100% | 2 | 0 | {'vss': 1, 'vox': 1} |
| goc | natvi | xoa_loi | 1 | 0 | 1 | 0% | 0%-79% | 1 | 0 | {'celeb': 1} |
| goc | natvi | xoa_loi_ky | 2 | 0 | 2 | 0% | 0%-66% | 2 | 0 | {'vss': 1, 'celeb': 1} |

**Theo nguon - tang goc** (tep duoc cham; tep that: vu oan; tep sua: dung nhan)

| Bo | Nguon | that n | vu oan | sua n | dung |
|---|---|---|---|---|---|
| naten | ami | 0 | nan | 1 | 1.00 |
| naten | edacc | 0 | nan | 5 | 0.80 |
| naten | voxp | 0 | nan | 1 | 1.00 |
| natvi | celeb | 0 | nan | 5 | 0.40 |
| natvi | vox | 1 | 0.00 | 3 | 0.67 |
| natvi | vss | 1 | 0.00 | 8 | 0.50 |

**Thoi gian** (CPU, int8; RTF = giay xu ly / giay am thanh; tep ngan -> RTF cao vi chi phi co dinh)

| Tang | giay trung vi | RTF trung vi |
|---|---|---|
| k1 | 1.97 | 0.21 |
| xlsr | 0.95 | 0.08 |
| tcn | 0.01 | 0.00 |
| decode | 0.01 | 0.00 |
| total | 2.85 | 0.30 |
| tong_s | 3.23 | 0.36 |
| K1 + XLS-R + TCN + dau ca file | 2.90 | 0.32 |
| K9 phiếu + giải thích | 0.00 | 0.00 |
| K9 ảnh | 0.33 | 0.03 |
| K9 báo cáo HTML | 0.00 | 0.00 |
| K9 PDF (Chrome) | 0.55 | 0.07 |

Fold nguoi noi cua mau: {0: 13, 1: 4, 2: 5, 3: 5, 4: 3} · loi chay (khong co ho so, khong tinh): 0
