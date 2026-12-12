# Định giá: lưới khung codec nguồn đổi pha tại chỗ cắt — 05/12

tren nhan (dai 3-7,5 kHz, nguong 1e-4, m 25 khung, canh 2 khung dat truoc; chi kiem bang vet cat TU TAO tren tep that). Gia thuyet codec theo nguon  
(do o buoc quet 05/12): celeb / vsasv = MP3 48 kHz buoc 576; vox = AAC 44,1 kHz buoc 1024.  
  trich --shard j --nshard m   -> cache/n1205_luoi/s{j}of{m}.pkl {id: {"zg", "o", "z" (n,) f16, "oT", "oP", "hop" s, "rate", "N"}}  
  danh_gia                     -> experts/P4/n1205/luoi_codec/DINH_GIA_LUOI.md

## 1. Tệp thật: có lưới không, có «đổi pha giả» không

| nguồn | tệp | zg trung vị | có lưới (zg ≥ 8) | z đổi pha max: trung vị | p95 | p99 | max |
|---|---|---|---|---|---|---|---|
| celeb | 245 | 24.8 | 0.76 | 1.36 | 3.95 | 5.21 | 8.12 |
| vsasv | 200 | 21.2 | 0.65 | 0.86 | 3.50 | 5.72 | 10.05 |
| vox | 76 | 7.3 | 0.47 | 2.50 | 3.53 | 3.62 | 3.86 |
| TẤT CẢ | 521 | 21.3 | 0.67 | 1.35 | 3.67 | 5.22 | 10.05 |

Ngưỡng (phân vị «higher» của z max mỗi tệp thật, gộp fold — thô): 0.5% → 7.14, 1.0% → 5.23, 2.0% → 4.44

## 2. Mối xoá: bắt theo lưới (z ≥ ngưỡng 0,5 % trong ±0,5 s / ±1,0 s quanh mối), so với hệ thống hiện tại

| loại | nguồn | mối | hệ thống đang bắt | lưới ±0,5 s | lưới ±1,0 s | lưới bắt trong số ĐANG SÓT (±0,5 s) | hợp (hệ thống ∪ lưới ±0,5 s) |
|---|---|---|---|---|---|---|---|
| TẤT CẢ | mọi nguồn | 502 | 164 (0.33) | 157 (0.31) | 157 (0.31) | 92 / 338 | 256 (0.51) |
| TẤT CẢ không kỹ | mọi nguồn | 393 | 152 (0.39) | 157 (0.40) | 157 (0.40) | 92 / 241 | 244 (0.62) |
| da_ghep_giong | celeb | 9 | 3 (0.33) | 3 (0.33) | 3 (0.33) | 0 / 6 | 3 (0.33) |
| da_ghep_giong | mọi nguồn | 20 | 5 (0.25) | 5 (0.25) | 5 (0.25) | 2 / 15 | 7 (0.35) |
| da_ghep_giong | vox | 11 | 2 (0.18) | 2 (0.18) | 2 (0.18) | 2 / 9 | 4 (0.36) |
| da_ghep_nen | celeb | 14 | 7 (0.50) | 4 (0.29) | 4 (0.29) | 3 / 7 | 10 (0.71) |
| da_ghep_nen | mọi nguồn | 30 | 10 (0.33) | 5 (0.17) | 5 (0.17) | 4 / 20 | 14 (0.47) |
| da_ghep_nen | vox | 16 | 3 (0.19) | 1 (0.06) | 1 (0.06) | 1 / 13 | 4 (0.25) |
| da_hai_cho | celeb | 25 | 7 (0.28) | 14 (0.56) | 14 (0.56) | 8 / 18 | 15 (0.60) |
| da_hai_cho | mọi nguồn | 50 | 11 (0.22) | 14 (0.28) | 14 (0.28) | 8 / 39 | 19 (0.38) |
| da_hai_cho | vox | 25 | 4 (0.16) | 0 (0.00) | 0 (0.00) | 0 / 21 | 4 (0.16) |
| xoa_loi | celeb | 147 | 58 (0.39) | 88 (0.60) | 88 (0.60) | 57 / 89 | 115 (0.78) |
| xoa_loi | mọi nguồn | 205 | 82 (0.40) | 92 (0.45) | 92 (0.45) | 59 / 123 | 141 (0.69) |
| xoa_loi | vox | 58 | 24 (0.41) | 4 (0.07) | 4 (0.07) | 2 / 34 | 26 (0.45) |
| xoa_loi_ky | celeb | 66 | 8 (0.12) | 0 (0.00) | 0 (0.00) | 0 / 58 | 8 (0.12) |
| xoa_loi_ky | mọi nguồn | 109 | 12 (0.11) | 0 (0.00) | 0 (0.00) | 0 / 97 | 12 (0.11) |
| xoa_loi_ky | vox | 43 | 4 (0.09) | 0 (0.00) | 0 (0.00) | 0 / 39 | 4 (0.09) |
| xoa_loi_vung | celeb | 48 | 25 (0.52) | 33 (0.69) | 33 (0.69) | 14 / 23 | 39 (0.81) |
| xoa_loi_vung | mọi nguồn | 88 | 44 (0.50) | 41 (0.47) | 41 (0.47) | 19 / 44 | 63 (0.72) |
| xoa_loi_vung | vox | 40 | 19 (0.47) | 8 (0.20) | 8 (0.20) | 5 / 21 | 24 (0.60) |

## 3. Thao tác ghép: có z ≥ ngưỡng trong [đầu − 0,5 s, cuối + 0,5 s]

| loại | thao tác | lưới bắt |
|---|---|---|
| da_ghep_giong | 40 | 14 (0.35) |
| da_ghep_nen | 43 | 3 (0.07) |
| da_hai_cho | 76 | 31 (0.41) |
| ghep_chen | 153 | 74 (0.48) |
| ghep_chen_ky | 91 | 0 (0.00) |
| ghep_chen_vung | 64 | 24 (0.38) |
| ghep_thay | 212 | 105 (0.50) |
| ghep_thay_ky | 121 | 0 (0.00) |
| ghep_thay_vung | 85 | 27 (0.32) |
