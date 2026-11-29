# N1112 r4_suatay — tập sửa tay (CHỈ BÁO), 12/11/2026

Thước q08: ngưỡng (b) 0,5 %/kênh từ nat của chính bản, giải mã v1 + A2X. Tái lập: hàm gộp trùng `q02_zwx` / `q03x0` trên 9 010 tệp dev (max|Δ| 0); vft4v ra lại số q08. Chi tiết: `lanes/P4/nghien_cuu_1112/r4_suatay.md`. Mã: `experts/P4/n1112/r4_suatay/`.

## p4_suatay_claude — NỀN ZW+X0+W+X (1 seed thành viên)

| seed | vi thay | vi chèn | vi xoá | vi | en thay | en chèn | en xoá | en |
|---|---|---|---|---|---|---|---|---|
| vft4v | 12/26 | 9/21 | 9/26 | 30/73 | 16/26 | 18/27 | 8/27 | 42/80 |
| vft4vs1 | 13/26 | 10/21 | 4/26 | 27/73 | 16/26 | 16/27 | 12/27 | 44/80 |
| vft4vs2 | 11/26 | 8/21 | 6/26 | 25/73 | 13/26 | 17/27 | 11/27 | 41/80 |
| **TB** | | | | **37,4 % [27, 49]** | | | | **52,9 % [42, 64]** |

(vft4v cũ: vi 29 %, en 48 %; chỉ tiêu 60 %: vi thiếu ≈ 17 ca/seed, en ≈ 6.)

## Proxy p4_suatay_mophong (được chọn), gộp vi + en /428

| | s0 | s1 | s2 | TB |
|---|---|---|---|---|
| NỀN | 111 | 102 | 99 | 24,3 % |
| A1-r4 (L1) | 117 | 110 | 106 | 25,9 % (+1,6; cổng +2,5 ⇒ **BẠI bước 0**) |

Bước 0 (a) AUC ứng viên dev gốc: vi 0,8522 → 0,8573, en 0,8601 → 0,8577 (đạt). Không chạy ghep_thu; số sửa tay của A1-r4 không đo.
