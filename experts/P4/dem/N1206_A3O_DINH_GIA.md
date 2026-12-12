# A3O định giá — bộ bổ sung S = 48000/960/celt120/p85 (chạy đúng một lần, 06/12 21:17)

Tệp thật vi không lưới dưới 4 cũ + sk: 81 / 521 (celeb 25 / 245, vsasv 32 / 200, vox 24 / 76)
S cho có lưới: 9 / 81 = 0.111 (celeb 5, vsasv 4, vox 0); z đổi pha giả p99 (521 tệp thật, max qua S) 4.13
**O1:** TRƯỢT (cần ≥ 0,40 và p99 < 5)

Ngưỡng 0,5 % (higher, 521 tệp thật, max z qua bộ): U0 = 4 cũ + sk 7.14; U1 = U0 + S 7.14

| loại | nguồn | mối | hệ thống bắt | U0 bắt | U1 bắt | U0 bắt trong số sót | U1 bắt trong số sót | U1 mới (U0 không) |
|---|---|---|---|---|---|---|---|---|
| TẤT CẢ | mọi nguồn | 502 | 164 | 202 | 204 | 123 | 124 | 1 |
| TẤT CẢ không kỹ | mọi nguồn | 393 | 152 | 201 | 203 | 122 | 123 | 1 |
| da_ghep_giong | celeb | 9 | 3 | 6 | 6 | 3 | 3 | 0 |
| da_ghep_giong | vox | 11 | 2 | 5 | 5 | 4 | 4 | 0 |
| da_ghep_nen | celeb | 14 | 7 | 5 | 5 | 4 | 4 | 0 |
| da_ghep_nen | vox | 16 | 3 | 2 | 2 | 2 | 2 | 0 |
| da_hai_cho | celeb | 25 | 7 | 17 | 17 | 10 | 10 | 0 |
| da_hai_cho | vox | 25 | 4 | 1 | 1 | 1 | 1 | 0 |
| không kỹ | celeb | 243 | 100 | 165 | 167 | 97 | 98 | 1 |
| không kỹ | vox | 150 | 52 | 36 | 36 | 25 | 25 | 0 |
| xoa_loi | celeb | 147 | 58 | 100 | 102 | 64 | 65 | 1 |
| xoa_loi | vox | 58 | 24 | 13 | 13 | 9 | 9 | 0 |
| xoa_loi_ky | celeb | 66 | 8 | 1 | 1 | 1 | 1 | 0 |
| xoa_loi_ky | vox | 43 | 4 | 0 | 0 | 0 | 0 | 0 |
| xoa_loi_vung | celeb | 48 | 25 | 37 | 37 | 16 | 16 | 0 |
| xoa_loi_vung | vox | 40 | 19 | 15 | 15 | 9 | 9 | 0 |

**O2:** U1 bắt 123 − U0 bắt 122 = +1 mối xoá vi không kỹ đang sót (gộp: U1 mới 1, mất 0) — cần ≥ 20 ⇒ TRƯỢT

⇒ **TRƯỢT ⇒ đóng**
