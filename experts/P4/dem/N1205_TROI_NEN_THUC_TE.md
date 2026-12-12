# N1205 — Vì sao nền W6B2M3 báo nhầm nhiều hơn trên bộ thực tế (vi 43 → 51 / 1590)

05/12, CONTEXT #474 (i). Mã: `experts/P4/n1205/troi_nen/tn.py`, job `99_dr_10_troi_nen`, log ở `experts/P4/cache/n1205_troi_nen/`.

## Kết luận

**Toàn bộ +8 tệp là do manifest natvi / naten mới (bản 01/12 của P0, chép vào ngày 04/12), không do mã hay mô hình.**

- Mã harness (`v18.tt_bang`, `bao_kv`, `ft8_tt`, `tt`, `kh`, `do_dieu_kien`, `common`) và mọi tệp điểm mà harness đọc đều cũ hơn 22/11. Dữ liệu đầu vào duy nhất đổi sau 22/11 là hai manifest natvi / naten.
- Phép thử: giữ nguyên mã và điểm, chỉ đổi hai manifest.
  - Manifest 20/10 (bản sao lưu `VoiceAudit_dl/nhan_0412_toi/sao_luu_manifest_2010/`): khớp tuyệt đối số lưu ngày 22/11, 24/24 bộ, vu oan vi 43/1590.
  - Manifest hiện tại: khớp tuyệt đối lần chạy lại hôm nay, 24/24 bộ, vu oan vi 51/1590.
  - Tiếng Anh không đổi: 24/1078 ở cả hai.

## Cơ chế

1. Manifest 01/12 chuyển 60 tệp vi và 40 tệp en `nen_cuc_bo_ky_*` từ «tệp thật» sang tệp sửa (khử ồn một đoạn). Số tệp thật dùng đặt ngưỡng giảm: vi 581 → 521, en 679 → 639. Không có tệp nào được thêm vào.
2. Ngưỡng của harness là phân vị 99,5 % điểm max của tệp thật ở các fold khác, tức khoảng tệp thật cao thứ 3. Trước đây hai tệp cao nhất cả tập thật vi lại là tệp `nen_cuc_bo_ky`:
   - cột xoá: `nen_cuc_bo_ky_0021` = 0,9961;
   - cột ghép: `nen_cuc_bo_ky_0097` = 0,9995.
   Khi chúng ra khỏi tập thật, ngưỡng tụt xuống tệp kế tiếp.
3. Ngưỡng vi thay đổi như sau:

| fold | ghép | xoá |
|---|---|---|
| 0 | 0,9950 → 0,9947 | **0,9569 → 0,9101** |
| 1 | 0,9920 → 0,9873 | 0,9709 → 0,9739 |
| 2 | 0,9950 → 0,9947 | 0,9780 → 0,9780 |
| 3 | 0,9922 → 0,9881 | 0,9780 → 0,9752 |
| 4 | 0,9740 → 0,9764 | 0,9759 → 0,9666 |

## Từng tệp

Có 11 tệp thật vi bị báo thêm và không tệp nào hết bị báo. Tiếng Anh không có tệp nào đổi.

| tệp | fold | kênh vượt | điểm max | ngưỡng cũ → mới |
|---|---|---|---|---|
| `p4dk_app_goi_ghi_lai_…nguyen_ban_0006` | 0 | xoá | 0,9562 | 0,9569 → 0,9101 |
| `p4dk_app_goi_ghi_lai_…nguyen_ban_0269` | 0 | xoá | 0,9169 | 0,9569 → 0,9101 |
| `p4dk_amrwb_12_…nguyen_ban_0589` | 0 | xoá | 0,9551 | 0,9569 → 0,9101 |
| `p4tk_ns1_only_…nguyen_ban_0144` | 0 | xoá | 0,9465 | 0,9569 → 0,9101 |
| `p4tk_amrwb_dtx_…nguyen_ban_0201` | 0 | xoá | 0,9131 | 0,9569 → 0,9101 |
| `p4tk_amrwb_dtx_…nguyen_ban_0589` | 0 | xoá | 0,9396 | 0,9569 → 0,9101 |
| `p4tk_aac32_only_…nguyen_ban_0011` | 0 | ghép | 0,9950 | 0,9950 → 0,9947 |
| `p4tn2_vlsp_a23773c2af04` | 4 | xoá | 0,9695 | 0,9759 → 0,9666 |
| `p4td_that_yt_5qFQWWeMMUI_l02` | 1 | ghép | 0,9911 | 0,9920 → 0,9873 |
| `p4tn_yodas2_Y_B6CX8zVuo_043300` | 1 | ghép | 0,9884 | 0,9920 → 0,9873 |
| `p4tn_yodas2_Yx2RDXUHR_0_000100` | 3 | ghép | 0,9891 | 0,9922 → 0,9881 |

- Tổng: 7 tệp vượt ở cột xoá, 6 trong số đó do ngưỡng fold 0 tụt mạnh; 4 tệp vượt ở cột ghép.
- **Đối chiếu với con số +8 của cổng:** amrwb_12 +1, goi_ghi_lai +2, dieukien_kenh:goc +1 (tệp nguồn natvi `nguyen_ban_0589`), tệp dài +1, vlsp2 +1, yodas2 +2.
- **Ba tệp `p4tk_*` không được cổng tính:** cả ba thuộc fold 0, mà `tt_rows_*.json` của harness chỉ giữ dòng fold 1–4 cho các bộ thường; bộ `p4_dieukien_kenh` thì tính đủ fold. Đây là đặc điểm có sẵn của harness, DM3L và ứng viên đều bị chấm như vậy.

## Bộ nào vượt 3 %

Tính theo vu oan vi ở dòng cổng (FBGE_FTBE); dấu `*` là bộ có đổi.

| bộ | 22/11 | nay |
|---|---|---|
| dieukien_kenh: amrwb_12 * | 3/43 = 7,0 % | 4/43 = 9,3 % |
| dieukien_kenh: app_goi_ghi_lai * | 2/43 = 4,7 % | 4/43 = 9,3 % |
| dieukien_kenh: goc * | 5/43 = 11,6 % | 6/43 = 14,0 % |
| tệp dài vi * | 6/52 = 11,5 % | 7/52 = 13,5 % |
| that_ngoai_yodas2 * | 7/135 = 5,2 % | 9/135 = 6,7 % |
| that_ngoai_vlsp2 * | 2/150 = 1,3 % | 3/150 = 2,0 % |
| dieukien_kenh: whatsapp / volte / zalo | 14,0 / 7,0 / 4,7 % | không đổi |
| tachkenh (dòng fold 1–4) | 2,8 % | 2,8 % |
| 7 bộ thật ngoài còn lại, catlang_B, vangtruoc | 0 % | 0 % |

- Các bộ vượt 3 % thì đã vượt từ trước: các điều kiện kênh, tệp dài, yodas2. Thay đổi lần này chỉ nâng thêm; không có bộ nào lần đầu vượt 3 %, vlsp2 lên 2,0 % vẫn dưới mốc.
- Gộp tất cả các bộ: 2,7 % → 3,2 %, tức tổng từ dưới chuyển lên trên mốc 3 % của cổng 6b.

## Nghĩa là gì

- Ngưỡng mới là ngưỡng đúng theo nhãn P0 hiện hành: 60 tệp vi kia thực ra là tệp đã sửa nên không được tính vào tập thật. Con số 3,2 % là mức báo nhầm thật của ứng viên trên bộ thực tế theo nhãn 01/12. Mức 2,7 % trước đây thấp giả, vì các tệp sửa bị gán nhãn thật đã đẩy đuôi phân phối của tập thật lên.
- Riêng fold 0 cột xoá tụt nhiều (0,957 → 0,910). Nguyên nhân là ngưỡng phân vị trên khoảng 460 tệp thật bám vào vài tệp đứng đầu (xem `voiceaudit-p4-ruler-noise-floor`).
- Báo cáo bộ thực tế của bản 1.1 cần dùng manifest hiện tại và ghi rõ: nền dời 43 → 51 / 1590 vì nhãn, không vì mô hình.
