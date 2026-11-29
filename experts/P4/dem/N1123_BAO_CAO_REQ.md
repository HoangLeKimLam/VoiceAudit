# P4 — Requirement: bản gốc repo → hiện tại (23/11/2026)

Thước: thước ghép cuối của P0 (phân vị «higher», tách dòng xoá, 0,5 % mỗi kênh); vi = natvi không VSS (570 tệp thật), en = naten (660 tệp thật).
- **Bản gốc repo** = OOF `fuse1` của hệ thống trước khi lane P4 sửa, chấm lại 23/11 bằng đúng thước này (`experts/P4/cache/n1122_bs/goc_repo_thuoc_cuoi.json`). Cột chính dùng bộ giải mã gốc; trong ngoặc là bộ giải mã A2X mà bản hiện tại đang dùng.
- **Hiện tại** = ứng viên FBGME3_W6B2M3, trung bình 3 nền.
- Số báo cáo 21/10 (7a vi 0,598 / en 0,784; 7b vi 0,197 / en 0,348) đo bằng thước cũ (phân vị linear, gộp dòng) nên không so thẳng được.

## Chỉ tiêu P0 trên natvi / naten

| Req | Ngưỡng | vi: gốc (A2X) | vi: hiện tại | en: gốc (A2X) | en: hiện tại | P(đạt), bootstrap |
|---|---|---|---|---|---|---|
| 7a F1 ghép | ≥ 0,80 | 0,562 (0,607) | **0,817 ✅** | 0,782 (0,800) | **0,860 ✅** | vi 0,96 · en 1,00 |
| 7b F1 xoá | ≥ 0,65 | 0,307 | **0,469 ❌** | 0,276 | **0,678 ✅** | vi 0,00 · en 0,95 |
| 10 mốc ghép ≤ 500 ms | ≥ 0,78 | 0,325 (0,438) | **0,713 ❌** | 0,548 (0,673) | **0,831 ✅** | vi 0,00 · en 1,00 |
| 10 mốc xoá ≤ 500 ms | ≥ 0,78 | 0,199 | **0,342 ❌** | 0,170 | **0,618 ❌** | — |
| 11 IoU ghép | ≥ 0,80 | 0,502 (0,849) | **0,810 ✅** | 0,595 (0,860) | **0,852 ✅** | vi 0,88 · en 1,00 |
| 4 vu oan tệp thật (cả hệ thống) | ≤ 3 % | 5,61 % | **5,56 % ❌** | 3,18 % | **3,03 % ❌** (20/660, thừa 1 tệp) | vi 0,00 · en 0,50 |

- Req 11 chỉ tính trên các mối ghép có dòng trùng. Bản gốc + A2X bắt ít mối hơn hẳn (10g 0,44) nên IoU trung bình cao hơn bản hiện tại. Đó không phải là bản gốc khoanh tốt hơn.
- Req 4 là số cả hệ thống; phần của P4 chỉ 1,1–1,2 % vi (C3, `N1122_C3_REQ4.md`). P4 không làm tăng Req 4 so với bản gốc.

## Nhóm điều kiện (≥ 0,6 × mức gốc) — bộ thực tế, nền vft4v

Mức gốc = cùng tệp nguồn không áp điều kiện. Ô dưới 0,6 của bản hiện tại:

| Bộ | vi | en |
|---|---|---|
| Kênh ứng dụng (`p4_dieukien_kenh`) | xoá: app gọi ×0,42, VoLTE ×0,50, Zalo ×0,42 | xoá: app gọi ×0,60, Zalo ×0,60 (đúng bằng ngưỡng) |
| Vang trước (`p4_vangtruoc`) | — | xoá ×0,46 |
| Cắt lặng (`p4_catlang_B`) | chèn ×0,47 | thay ×0,12, chèn ×0,38, xoá ×0,15 |
| Tệp dài (`p4_tepdai_dev_vi`) | xoá ×0,41 | — |
| Xoá khớp mô phỏng (`p4_xoakhop_mophong`) | thay ×0,45, chèn ×0,47, xoá ×0,17 | thay ×0,56, chèn ×0,46, xoá ×0,17 |

Các ô kênh vi xoá chỉ có 40 mối (mức gốc bắt 12), nên ô lẻ rất nhiễu. Bản gốc repo chưa được chấm trên cùng bộ này.
Cần P0 xác nhận: những bộ nào tính vào chỉ tiêu «nhóm điều kiện» (kênh / vang chắc chắn; cắt lặng, tệp dài, xoá khớp mô phỏng thì chưa rõ).

## Tập sửa tay (≥ 60 %) — `p4_suatay_claude` (P0 chấp nhận 12/11, chỉ chấm, không học)

| | thay | chèn | xoá |
|---|---|---|---|
| vi | 15/26 = 58 % ❌ | 10/21 = 48 % ❌ | 12/26 = 46 % ❌ |
| en | 15/26 = 58 % ❌ | 19/27 = 70 % ✅ | 13/27 = 48 % ❌ |

Tham chiếu 12/11 (ứng viên lúc đó): gộp vi 37,4 %, en 52,9 %.

## Tóm tắt

- Đạt cả vi và en: **7a, Req 11**. Đạt riêng en: **7b, 10 mốc ghép**.
- Chưa đạt: **7b vi, 10 mốc ghép vi, 10 mốc xoá (cả hai), Req 4 (vi; en thừa 1 tệp), nhóm điều kiện, tập sửa tay**.
- Đang chạy: C2 (tăng cường kênh cho cột xoá) — natvi trượt sát (7b en −0,0109 so với cổng −0,01); bộ thực tế xong trong sáng nay để chẩn đoán. C1 (cột ghép + mẫu âm tệp thật, nhắm 10 mốc ghép vi) — có số tối 23/11.
