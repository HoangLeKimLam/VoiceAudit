# Định giá thô: điểm dày LoRA xoá W6B2 chỉ tin ở khoảng giữa từ — 05/12

o khoang giua tu CTC». Tep vi goc khong VSS co CTC. Nguong = phan vi (1 - ngan sach) «higher» cua max-theo-tep tren tep THAT (gop fold, tho).  
Bat = max L trong +-0,3 s quanh moi xoa (va trong mat na) >= nguong. «Khong ung vien» = cot xoa ung vien h6w6b2m3 max +-0,5 s < 0,02.  
CHI LA TI LE BAT THO (khong phai 7b; memory: ti le bat tho khong du bao 7b) — dung de so mat na voi nhau.  
  python experts/P4/n1205/xoa_vi/khe_day.py  -> experts/P4/n1205/xoa_vi/DINH_GIA_KHE_DAY.md

Tệp thật 521, mối xoá 537.

| mặt nạ | ngân sách | ngưỡng logit | bắt: mọi mối | bắt: mối không ứng viên | bắt: mối có ứng viên |
|---|---|---|---|---|---|
| mọi khung (= DM3) | 0.5% | 1.54 | 0.430 (231/537) | 0.163 (27/166) | 0.550 (204/371) |
| mọi khung (= DM3) | 1.0% | 0.64 | 0.503 (270/537) | 0.217 (36/166) | 0.631 (234/371) |
| mọi khung (= DM3) | 2.0% | -0.39 | 0.579 (311/537) | 0.307 (51/166) | 0.701 (260/371) |
| trong khoảng giữa từ k ≥ 2 (±1 khung) | 0.5% | 1.54 | 0.404 (217/537) | 0.157 (26/166) | 0.515 (191/371) |
| trong khoảng giữa từ k ≥ 2 (±1 khung) | 1.0% | 0.64 | 0.479 (257/537) | 0.211 (35/166) | 0.598 (222/371) |
| trong khoảng giữa từ k ≥ 2 (±1 khung) | 2.0% | -0.39 | 0.555 (298/537) | 0.295 (49/166) | 0.671 (249/371) |
| trong khoảng giữa từ k ≥ 3 (±1 khung) | 0.5% | 1.54 | 0.315 (169/537) | 0.127 (21/166) | 0.399 (148/371) |
| trong khoảng giữa từ k ≥ 3 (±1 khung) | 1.0% | 0.64 | 0.376 (202/537) | 0.163 (27/166) | 0.472 (175/371) |
| trong khoảng giữa từ k ≥ 3 (±1 khung) | 2.0% | -0.39 | 0.453 (243/537) | 0.247 (41/166) | 0.544 (202/371) |
| tâm khoảng giữa từ k ≥ 3 (±2 khung) | 0.5% | 1.25 | 0.291 (156/537) | 0.120 (20/166) | 0.367 (136/371) |
| tâm khoảng giữa từ k ≥ 3 (±2 khung) | 1.0% | 0.14 | 0.356 (191/537) | 0.175 (29/166) | 0.437 (162/371) |
| tâm khoảng giữa từ k ≥ 3 (±2 khung) | 2.0% | -0.86 | 0.413 (222/537) | 0.241 (40/166) | 0.491 (182/371) |
