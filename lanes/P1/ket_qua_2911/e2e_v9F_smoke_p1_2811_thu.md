# Kiem thu dau-cuoi v9 - diem van hanh F (dinh tuyen fold (ngoai mau)), 2 tep tu nhien (natvi, naten), 2026-11-28 01:37

- Cau hinh: k1x BAT · ngon ngu LID (khong bao truoc) · PDF bat · bound/reg/heads = fuse1/fuse1/h2 · tep nguong thresholds_v9F.json (sha1 3cf1466784) · kiem sha1 checkpoint: verified · strict BAT · hieu chinh: verified
- Mau: toi da 60 tep / kieu co thao tac, 60 tep / kieu tep that (goc), 20 tep that / (bo, kenh ung dung); KHONG loc theo K1 da luu: K1x chay that quyet dinh
- Loai khoi MAU khi lap mau (khong phai Constraint): {'natvi': {'goc': {'thieu_wav': 4821, 'ngoai_pham_vi': 200}, 'app_that': {'thieu_wav': 1316}}, 'naten': {'goc': {'lockbox': 1637, 'thieu_wav': 1984, 'ngoai_pham_vi': 24}, 'app_that': {'lockbox': 323, 'thieu_wav': 390}}}
- **Req 14 (ho so khong tu mau thuan)**: 2/2
- **Req 12 (moi thao tac co anh + >= 2 dau hieu + giai thich)**: 0/0 thao tac
- PDF: 2/2 tep co bao_cao.pdf
- Ngon ngu dung: 1/1 tep duoc cham (nguon: {'lid': 1})
- Xac suat ca tep: co hieu chinh (OOF 5 fold; dinh tuyen fold: mo hinh ngoai mau, buoc hieu chinh TRONG MAU cho fold cua tung tep (bo hieu chinh hoc ca fold do))
- Dau ca tep theo fold: heads_final_h2_f{k} hoc lai 10/10, khong trung het OOF (xem heads2_h2_perfold.md)
- 04 do phan tich (luat 5) theo duong: {}
- K1 da luu vs K1x that: luu 04 1 tep -> that 04 1; luu khong 04 1 tep -> that 04 0

**CHI TIEU CHINH - tang goc (tep goc)**: chay 2 tep, bi loai (Constraint 04 / tu choi) 1, DUOC CHAM 1

- **Req 1 macro-F1 01/02/03** (04 = bo sot nhan dung) = 0.000 [bootstrap theo nguoi noi nan-nan] (03 0.000) · chi tieu >= 0,86
- **Req 2 khong bo sot** (tep sua -> 02/03; ra 04 = khong bat) = 0.000 [0.000-0.793] (0/1) · >= 0,90
- **Req 3 dang tin** (02/03 ma that bi sua) = - (n=0) · >= 0,97
- **Req 4 vu oan** (tep that -> 02/03; tep that ra 04 van o mau so) = - (n=0) · <= 0,03
- **Req 9 tu choi dung muc** (04 phan tich / tep duoc cham) = 0.000 [0.000-0.793] (0/1) · <= 0,08
- tep that ra 01 = - (n=0) · tep co thao tac 03 gan dung 03 = 0.000 [0.000-0.793] (0/1)

**Theo ngon ngu (tang goc)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| en | 1 | 1 | 0 | nan | - (n=0) | - (n=0) | - (n=0) |
| vi | 1 | 0 | 1 | 0.000 | 0.000 [0.000-0.793] (0/1) | - (n=0) | 0.000 [0.000-0.793] (0/1) |

**Theo fold nguoi noi (tang goc; fold 0 chua ~56 % natvi -> mo hinh / nguong fold 0 hoc tren it du lieu Viet)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| fold 0 | 1 | 0 | 1 | 0.000 | 0.000 [0.000-0.793] (0/1) | - (n=0) | 0.000 [0.000-0.793] (0/1) |
| fold 1 | 1 | 1 | 0 | nan | - (n=0) | - (n=0) | - (n=0) |

**Theo do dai tep (tang goc)** (tep duoc cham; Wilson 95 %)

| Nhom | chay | K1 04 | cham | Req 1 macro-F1 | Req 2 | Req 4 | Req 9 |
|---|---|---|---|---|---|---|---|
| <= 20 s | 2 | 1 | 1 | 0.000 | 0.000 [0.000-0.793] (0/1) | - (n=0) | 0.000 [0.000-0.793] (0/1) |

**Tep bi loai theo ly do** (Constraint 04 / tu choi cua K1x chay that; dieu kien hoc 04 cua Product tinh nhu K1)

| Tang | Bo | chay | bi loai (K1 04 / tu choi) | ly do | so tep | ti le / tep chay |
|---|---|---|---|---|---|---|
| goc | naten | 1 | 1 | độ dài ngoài 3 giây – 10 phút | 1 | 1.000 |
| goc | natvi | 1 | 0 | - | 0 | 0.000 |

**Ma tran nham lan - tang goc** (hang: nhan dung, cot: nhan he thong; 'K1 04' = bi loai, khong cham)

| | 01 | 02 | 03 | 04 | K1 04 |
|---|---|---|---|---|---|
| **01** | 0 | 0 | 0 | 0 | 0 |
| **02** | 0 | 0 | 0 | 0 | 0 |
| **03** | 1 | 0 | 0 | 0 | 1 |

**Dung nhan theo (tang, bo, kieu)** - tep duoc cham, Wilson 95 %

| Tang | Bo | Kieu | chay | K1 04 | cham | dung | khoang 95 % | ra 01 | ra 04 | nguon |
|---|---|---|---|---|---|---|---|---|---|---|
| goc | naten | da_hai_cho | 1 | 1 | 0 | nan% | nan%-nan% | 0 | 0 | {'ami': 1} |
| goc | natvi | da_ghep_giong | 1 | 0 | 1 | 0% | 0%-79% | 1 | 0 | {'vss': 1} |

**Theo nguon - tang goc** (tep duoc cham; tep that: vu oan; tep sua: dung nhan)

| Bo | Nguon | that n | vu oan | sua n | dung |
|---|---|---|---|---|---|
| natvi | vss | 0 | nan | 1 | 0.00 |

**Thoi gian** (CPU, int8; RTF = giay xu ly / giay am thanh; tep ngan -> RTF cao vi chi phi co dinh)

| Tang | giay trung vi | RTF trung vi |
|---|---|---|
| k1 | 8.20 | 0.72 |
| xlsr | 1.28 | 0.11 |
| tcn | 0.02 | 0.00 |
| decode | 0.05 | 0.00 |
| total | 9.55 | 0.84 |
| tong_s | 10.14 | 0.89 |
| K1 + XLS-R + TCN + dau ca file | 4.85 | 0.43 |
| K9 phiếu + giải thích | 0.00 | 0.00 |
| K9 ảnh | 0.42 | 0.04 |
| K9 báo cáo HTML | 0.00 | 0.00 |
| K9 PDF (Chrome) | 0.88 | 0.19 |

Fold nguoi noi cua mau: {0: 1, 1: 1} · loi chay (khong co ho so, khong tinh): 0
