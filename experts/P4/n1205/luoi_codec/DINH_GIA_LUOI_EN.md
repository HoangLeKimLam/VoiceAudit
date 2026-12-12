# Định giá: lưới khung codec nguồn đổi pha tại chỗ cắt — 05/12

tren nhan (dai 3-7,5 kHz, nguong 1e-4, m 25 khung, canh 2 khung dat truoc; chi kiem bang vet cat TU TAO tren tep that). Gia thuyet codec theo nguon  
(do o buoc quet 05/12): celeb / vsasv = MP3 48 kHz buoc 576; vox = AAC 44,1 kHz buoc 1024.  
  trich --shard j --nshard m   -> cache/n1205_luoi/s{j}of{m}.pkl {id: {"zg", "o", "z" (n,) f16, "oT", "oP", "hop" s, "rate", "N"}}  
  danh_gia                     -> experts/P4/n1205/luoi_codec/DINH_GIA_LUOI.md

## 1. Tệp thật: có lưới không, có «đổi pha giả» không

| nguồn | tệp | zg trung vị | có lưới (zg ≥ 8) | z đổi pha max: trung vị | p95 | p99 | max |
|---|---|---|---|---|---|---|---|
| voxp | 392 | 13.0 | 0.90 | 3.11 | 5.69 | 6.88 | 9.30 |
| TẤT CẢ | 392 | 13.0 | 0.90 | 3.11 | 5.69 | 6.88 | 9.30 |

Ngưỡng (phân vị «higher» của z max mỗi tệp thật, gộp fold — thô): 0.5% → 7.75, 1.0% → 7.39, 2.0% → 6.22

## 2. Mối xoá: bắt theo lưới (z ≥ ngưỡng 0,5 % trong ±0,5 s / ±1,0 s quanh mối), so với hệ thống hiện tại

| loại | nguồn | mối | hệ thống đang bắt | lưới ±0,5 s | lưới ±1,0 s | lưới bắt trong số ĐANG SÓT (±0,5 s) | hợp (hệ thống ∪ lưới ±0,5 s) |
|---|---|---|---|---|---|---|---|
| TẤT CẢ | mọi nguồn | 270 | 197 (0.73) | 27 (0.10) | 29 (0.11) | 4 / 73 | 201 (0.74) |
| TẤT CẢ không kỹ | mọi nguồn | 246 | 188 (0.76) | 27 (0.11) | 29 (0.12) | 4 / 58 | 192 (0.78) |
| da_ghep_giong | mọi nguồn | 3 | 1 (0.33) | 0 (0.00) | 0 (0.00) | 0 / 2 | 1 (0.33) |
| da_ghep_giong | voxp | 3 | 1 (0.33) | 0 (0.00) | 0 (0.00) | 0 / 2 | 1 (0.33) |
| da_ghep_nen | mọi nguồn | 6 | 6 (1.00) | 0 (0.00) | 0 (0.00) | 0 / 0 | 6 (1.00) |
| da_ghep_nen | voxp | 6 | 6 (1.00) | 0 (0.00) | 0 (0.00) | 0 / 0 | 6 (1.00) |
| da_hai_cho | mọi nguồn | 9 | 2 (0.22) | 0 (0.00) | 0 (0.00) | 0 / 7 | 2 (0.22) |
| da_hai_cho | voxp | 9 | 2 (0.22) | 0 (0.00) | 0 (0.00) | 0 / 7 | 2 (0.22) |
| xoa_loi | mọi nguồn | 206 | 164 (0.80) | 26 (0.13) | 28 (0.14) | 3 / 42 | 167 (0.81) |
| xoa_loi | voxp | 206 | 164 (0.80) | 26 (0.13) | 28 (0.14) | 3 / 42 | 167 (0.81) |
| xoa_loi_ky | mọi nguồn | 24 | 9 (0.38) | 0 (0.00) | 0 (0.00) | 0 / 15 | 9 (0.38) |
| xoa_loi_ky | voxp | 24 | 9 (0.38) | 0 (0.00) | 0 (0.00) | 0 / 15 | 9 (0.38) |
| xoa_loi_vung | mọi nguồn | 22 | 15 (0.68) | 1 (0.05) | 1 (0.05) | 1 / 7 | 16 (0.73) |
| xoa_loi_vung | voxp | 22 | 15 (0.68) | 1 (0.05) | 1 (0.05) | 1 / 7 | 16 (0.73) |

## 3. Thao tác ghép: có z ≥ ngưỡng trong [đầu − 0,5 s, cuối + 0,5 s]

| loại | thao tác | lưới bắt |
|---|---|---|
| da_ghep_giong | 9 | 0 (0.00) |
| da_ghep_nen | 14 | 0 (0.00) |
| da_hai_cho | 17 | 0 (0.00) |
| ghep_chen | 141 | 29 (0.21) |
| ghep_chen_ky | 28 | 0 (0.00) |
| ghep_chen_vung | 16 | 2 (0.12) |
| ghep_thay | 207 | 15 (0.07) |
| ghep_thay_ky | 31 | 0 (0.00) |
| ghep_thay_vung | 22 | 2 (0.09) |
