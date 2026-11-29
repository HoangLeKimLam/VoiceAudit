# N1111 m01_nen_vi — A1: whisper-small 6 tầng tinh chỉnh, cửa sổ ±0,6 s quanh ứng viên ghép, gộp muộn ngoài HGB, chỉ vi (11/11 15:11, job tự ghi)
ung: 9010 tep, 26239 ung vien (vi 18365, duong 6627), 70s
fold 0: hoc 12591, du doan 13648; AUC ung vien vi 0.855, en 0.865; 4.5 phut

## Cổng A-0 (đặt trước: AUC ứng viên ≥ 0,84 · corr ≤ 0,65 · AUC đuôi ≥ 0,65)
| fold 0 vi (nền vft4v) | n 7883 (dương 1996) | AUC ứng viên 0.847 (vft4v 0.915; cổng ≥ 0.84) | corr 0.61 (≤ 0.65) | AUC đuôi p≥0,5 0.728 (vft4v 0.743; n 2094; ≥ 0.65) | ĐẠT |
⇒ ĐẠT. Đã xếp 50_m01_nen_vi_du (fold 1–4, GPU) + 30_m01_nen_vi_cham.

## Chạy đủ 5 fold (11/11 15:53)
fold 1: hoc 23267, du doan 2972; AUC ung vien vi 0.881, en 0.867; 7.8 phut
fold 2: hoc 23292, du doan 2947; AUC ung vien vi 0.862, en 0.852; 8.2 phut
fold 3: hoc 23250, du doan 2989; AUC ung vien vi 0.844, en 0.883; 7.0 phut
fold 4: hoc 22556, du doan 3683; AUC ung vien vi 0.882, en 0.840; 7.3 phut
gop vft4v: thay 10523 dinh vi, thieu du doan 0 -> /GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm/experts/P4/oof/m01_nen_vi_vft4v.pkl
gop vft4vs1: thay 10583 dinh vi, thieu du doan 0 -> /GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm/experts/P4/oof/m01_nen_vi_vft4vs1.pkl
gop vft4vs2: thay 10420 dinh vi, thieu du doan 0 -> /GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm/experts/P4/oof/m01_nen_vi_vft4vs2.pkl

## Dải đuôi FPR 0,2–2 % (proxy h10, vi, bootstrap người nói) — λ = 0,5 đặt trước
| ghep | vft4v | 0.659 | | | |
| ghep | m01_nen_vi_vft4v | 0.702 | +0.043 | 0.025 | 0.98 |
| ghep | vft4vs1 | 0.671 | | | |
| ghep | m01_nen_vi_vft4vs1 | 0.709 | +0.038 | 0.019 | 0.99 |
| ghep | vft4vs2 | 0.620 | | | |
| ghep | m01_nen_vi_vft4vs2 | 0.680 | +0.060 | 0.029 | 1.00 |

## Chính thức @ 0,5 %/kênh (--f03 0.005), so đúng seed nền

### gt_p4_vft4v_ns005 @ 0,5 %
| (b) không VSS | 6/570 = 1.1 % | 3 | 3 | 0.551 | 0.467 | 0.974 | 0.054 | 0.706 | 0.356 |
| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 10/607 = 1.6 % | 0.654 | 0.598 | 0.987 | 0.035 | 0.854 | 0.383 |

### gt_p4_m01_nen_vi_vft4v_ns005 @ 0,5 %
| (b) không VSS | 9/570 = 1.6 % | 6 | 3 | 0.565 | 0.489 | 0.973 | 0.060 | 0.743 | 0.356 |
| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 10/607 = 1.6 % | 0.654 | 0.598 | 0.987 | 0.035 | 0.854 | 0.383 |

### gt_p4_vft4vs1_ns005 @ 0,5 %
| (b) không VSS | 8/570 = 1.4 % | 4 | 4 | 0.540 | 0.449 | 0.971 | 0.058 | 0.701 | 0.310 |
| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 8/607 = 1.3 % | 0.666 | 0.614 | 0.989 | 0.030 | 0.855 | 0.467 |

### gt_p4_m01_nen_vi_vft4vs1_ns005 @ 0,5 %
| (b) không VSS | 9/570 = 1.6 % | 5 | 4 | 0.561 | 0.481 | 0.972 | 0.060 | 0.749 | 0.310 |
| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 8/607 = 1.3 % | 0.666 | 0.614 | 0.989 | 0.030 | 0.855 | 0.467 |

### gt_p4_vft4vs2_ns005 @ 0,5 %
| (b) không VSS | 8/570 = 1.4 % | 5 | 3 | 0.544 | 0.456 | 0.972 | 0.058 | 0.684 | 0.364 |
| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 14/607 = 2.3 % | 0.660 | 0.607 | 0.986 | 0.039 | 0.841 | 0.508 |

### gt_p4_m01_nen_vi_vft4vs2_ns005 @ 0,5 %
| (b) không VSS | 8/570 = 1.4 % | 5 | 3 | 0.563 | 0.484 | 0.973 | 0.058 | 0.733 | 0.364 |
| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 14/607 = 2.3 % | 0.660 | 0.607 | 0.986 | 0.039 | 0.841 | 0.508 |

## CỔNG A-2 (đặt trước, @ 0,5 %: 7a vi TB ≥ nền + 0,03, không seed nào tụt, vu oan ≤ nền + 1, en (b1) 7a không đổi, 7b vi TB không tụt > 0,01): BẠI — 7a_vi=0.743/0.749/0.733(TB_0.742)_vs_0.706/0.701/0.684(TB_0.697);vu_oan=9/9/8_vs_6/8/8;7b_vi=0.356/0.310/0.364_vs_0.356/0.310/0.364

## RTF CPU
RTF A1 3s 8 ung vien: cpu-s/s 0.3779 (1 luong, load 55)
RTF A1 3s 16 ung vien: cpu-s/s 0.7157 (1 luong, load 52)
RTF A1 10s 8 ung vien: cpu-s/s 0.1209 (1 luong, load 52)
RTF A1 10s 16 ung vien: cpu-s/s 0.2269 (1 luong, load 49)
RTF A1 60s 32 ung vien: cpu-s/s 0.0739 (1 luong, load 49)
RTF A1 60s 64 ung vien: cpu-s/s 0.1521 (1 luong, load 44)
RTF A1 300s 152 ung vien: cpu-s/s 0.0730 (1 luong, load 38)
RTF A1 300s 304 ung vien: cpu-s/s 0.1542 (1 luong, load 46)
RTF A1 theo ung vien that (natvi, 400 tep, TB 5.0 ung vien kenh ghep / tep): TB 0.0787, p90 0.1412 cpu-s/s 1 luong; /4 nhan ≈ 0.0197
