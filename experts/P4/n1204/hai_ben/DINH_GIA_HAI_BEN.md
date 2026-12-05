# Định giá đặc trưng nhất quán hai bên mối xoá — 04/12

Cau hoi: dac trung so hai phia (sau nen, dap ung kenh, pho tieng nen) co tach moi XOA khoi khoang giua tu / diem bat ky cua loi THAT khong,  
nhat la nhom moi «khong ung vien» (cot xoa ung vien h6w6b2m3 max +-0,5 s < 0,02)?  
  python experts/P4/n1204/hai_ben/hai_ben.py   -> experts/P4/n1204/hai_ben/DINH_GIA_HAI_BEN.md (+ cache/n1204_hai_ben/dac_trung.pkl)  
Hai cua so L = [t - 0,8, t - 0,05] s, R = [t + 0,05, t + 0,8] s; khung 25 ms buoc 10 ms; log-mel 40 dai.  
  f_san  = |p10 nang luong L - p10 nang luong R| (dB)                 — buoc nhay san nhieu  
  f_kenh = khoang cach pho TB khung CO TIENG (nang luong > trung vi) hai ben, bo muc chung (tru TB theo dai)  — dap ung kenh  
  f_nen  = nhu f_kenh tren khung LANG (nang luong < p20)                — pho tieng nen  
  f_tong = TB z-score ba dac trung (z theo am)  
Duong: moi xoa that (joints2[1]) tep goc khong VSS. Am: tam khoang giua tu (CTC, cache/n1204_khe) tren tep THAT khong VSS; khong co CTC -> 5 diem  
ngau nhien / tep that. Bo VSS (thuoc 04/12).

AUC: mối xoá (dương) so với âm (khoảng giữa từ trên tệp thật). TPR @ FPR = tỉ lệ mối vượt ngưỡng đặt ở phân vị (1 − FPR) của âm.

## vi — 467 mối xoá (142 không ứng viên), 12736 điểm âm

| đặc trưng | AUC mọi mối | AUC mối không ứng viên | TPR @ FPR 5 % (mọi / không ứng viên) | TPR @ FPR 1 % |
|---|---|---|---|---|
| f_san | 0.487 | 0.438 | 0.041 / 0.028 | 0.006 / 0.007 |
| f_kenh | 0.513 | 0.519 | 0.045 / 0.063 | 0.011 / 0.028 |
| f_nen | 0.483 | 0.420 | 0.028 / 0.049 | 0.002 / 0.000 |
| f_tong | 0.494 | 0.454 | 0.034 / 0.049 | 0.006 / 0.014 |

## en — 518 mối xoá (89 không ứng viên), 12745 điểm âm

| đặc trưng | AUC mọi mối | AUC mối không ứng viên | TPR @ FPR 5 % (mọi / không ứng viên) | TPR @ FPR 1 % |
|---|---|---|---|---|
| f_san | 0.528 | 0.570 | 0.062 / 0.135 | 0.014 / 0.011 |
| f_kenh | 0.525 | 0.560 | 0.052 / 0.067 | 0.010 / 0.011 |
| f_nen | 0.491 | 0.492 | 0.032 / 0.047 | 0.004 / 0.000 |
| f_tong | 0.515 | 0.558 | 0.048 / 0.079 | 0.019 / 0.011 |

