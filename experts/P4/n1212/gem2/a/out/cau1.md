# Câu hỏi 1 — chân dung top-20 file-max tệp thật vi vs mối xoá vi bị sót có đề cử (nền W45, gộp 3 nền)

Khung max của top-20 tệp thật là đề cử (khớp bảng ±2 khung): [20, 20, 20] / 20 theo nền.

| nhóm | n (3 nền) | std(s0..s2) TB / trung vị | min TB / trung vị | mean TB / trung vị | hữu thanh tại mốc | cross-fade > 5 ms |
|---|---|---|---|---|---|---|
| top-20 file-max tệp thật (có đề cử) | 60 | 0.82 / 0.67 | -5.23 / -6.19 | -4.24 / -5.38 | 0.85 | — |
| xoá bị sót có đề cử ±0,5 s | 365 | 1.11 / 0.95 | -2.51 / -2.42 | -1.24 / -1.14 | 0.96 | 0.44 |
| xoá bắt được có đề cử | 685 | 1.22 / 1.02 | 0.36 / 1.18 | 1.79 / 2.67 | 0.98 | 0.25 |

AUC tách «xoá sót» (dương) khỏi «top-20 file-max tệp thật» (âm), mô tả, không học:
- −std: 0.362
- mn: 0.699
- mean: 0.723
- xoá sót có mean ≥ trung vị mean top-20 tệp thật: 312 / 365; trong nhóm đó std TB 1.18, min TB -1.57

Nguồn top-20 tệp thật (3 nền): vsasv 21, vox 20, celeb 19
Nguồn xoá sót có đề cử: vox 185, celeb 180
Top-20 tệp thật: khung max không phải đề cử 0 / 60; khung max nằm ở hữu thanh 0.85

Danh sách top-20 nền vft4v (p, std, min, mean, nguồn, hữu thanh):
- v6nat_nguyen_ban_0126: p 0.9961, std 1.41, min -3.38, mean -1.46, vox, hữu thanh
- v6nat_nguyen_ban_vsasv_0045: p 0.9937, std 0.52, min -2.79, mean -2.06, vsasv, hữu thanh
- v6nat_nguyen_ban_0412: p 0.9814, std 0.51, min 1.20, mean 1.83, celeb, hữu thanh
- v6nat_nguyen_ban_vsasv_0144: p 0.9570, std 0.63, min -6.44, mean -5.55, vsasv, hữu thanh
- v6nat_nguyen_ban_0339: p 0.9570, std 0.26, min -8.16, mean -7.85, celeb, hữu thanh
- v6nat_nguyen_ban_0064: p 0.9224, std 0.88, min -0.81, mean 0.42, vox, hữu thanh
- v6nat_nguyen_ban_0168: p 0.9185, std 0.51, min -6.52, mean -5.81, vox, hữu thanh
- v6nat_nguyen_ban_vsasv_0031: p 0.9155, std 0.68, min -6.12, mean -5.59, vsasv, lặng
- v6nat_nguyen_ban_0247: p 0.9121, std 1.52, min -0.31, mean 1.75, celeb, lặng
- v6nat_nguyen_ban_0364: p 0.8857, std 0.47, min -1.01, mean -0.38, celeb, hữu thanh
- v6nat_nguyen_ban_0451: p 0.8828, std 0.76, min -9.06, mean -8.11, vox, hữu thanh
- v6nat_nguyen_ban_vsasv_0068: p 0.8818, std 2.42, min -6.23, mean -4.25, vsasv, hữu thanh
- v6nat_nguyen_ban_0026: p 0.8525, std 0.16, min -6.19, mean -6.03, vox, lặng
- v6nat_nguyen_ban_0530: p 0.8423, std 0.78, min -6.42, mean -5.38, vox, hữu thanh
- v6nat_nguyen_ban_0470: p 0.7871, std 0.59, min -7.34, mean -6.51, celeb, hữu thanh
- v6nat_nguyen_ban_vsasv_0040: p 0.7817, std 0.66, min -6.48, mean -5.57, vsasv, hữu thanh
- v6nat_nguyen_ban_vsasv_0111: p 0.7793, std 1.18, min -10.18, mean -8.54, vsasv, hữu thanh
- v6nat_nguyen_ban_vsasv_0004: p 0.7734, std 1.24, min -9.45, mean -8.07, vsasv, hữu thanh
- v6nat_nguyen_ban_0106: p 0.7607, std 0.89, min -10.67, mean -9.41, celeb, hữu thanh
- v6nat_nguyen_ban_0142: p 0.7554, std 0.80, min -9.03, mean -8.08, celeb, hữu thanh
