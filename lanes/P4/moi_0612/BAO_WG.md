# BAO WG — chấm W3V và W45 (CONTEXT #589 mục b; khoá 11/12 ≈ 20:30)

**CỔNG ĐẶT SAU KHI ĐÃ THẤY SỐ natvi (#583, `dem/N1211_W.md`) — HẬU NGHIỆM.** Cổng lấy nguyên văn từ #589 (b), không đổi. Tham số giữ đúng như luồng W đã chốt, không dò lại.
Mã: `experts/P4/n1211/wg/{wg.py, w4tt.py, tt_wg.py}`. Báo cáo: `experts/P4/dem/N1211_WG.md`. Job: `9i_w_NN_…`.

## Bản
- **W3V** = W3 (NMS có điều kiện LOAI): bỏ dòng `ranh_gioi_xoa` (đoạn) tâm ≤ 0,5 s mép một dòng `ranh_gioi_ghep` (đoạn) cùng tệp nếu sigmoid(L_LOAI tại tâm) < θ(fold); θ vi theo fold {0: 0,2, 1: 0,1, 2: 0,2, 3: 0,2, 4: 0,2} (đã chọn lồng fold ở `n1211/w/out/w3_cham.md`). Chỉ tệp vi; en = nền. Đứng sau LEN.
- **W45** = W4 G0 (cổng gộp muộn cột ghép vi g = 0; bound `gt_p4_w6b2m3mulcqgw4_<s>_ns005`, A1R học lại, LEN) + W5 MK1 (dời tối đa một mép dòng ghép tới đỉnh G6 mạnh hơn; (W, m) theo fold {0: (2, 4), 1: (3, 2), 2: (2, 2), 3: (2, 4), 4: (2, 4)} từ `w5b.md`) áp trên records W4 sau LEN; en = records W4 (A1R học lại).

## Vế (i) + (ii) — natvi, thước cuối, TB 3 nền (đo 11/12 20:03, job `9i_w_01_wg_g14`, `n1211/wg/out/wg.md`)
(i) G1–G4 (#581, `HUONG_NGOAI_1112.md` §2; G2 nhánh xoá cho W3V = 7b vi ≥ 0,5788, nhánh ghép cho W45 = 10P4 vi ≥ 0,6709). (ii) chỉ tiêu nhắm (W3V 7b vi; W45 10P4 vi) ≥ nền ở CẢ 3 nền.
Kết quả: W3V QUA (i) + (ii); W45 QUA (i) + (ii). Số ở báo cáo.

## Vế (iii) — bộ thực tế, định nghĩa khoá TRƯỚC số bộ thực tế
**Đường chấm:** `n1210/chac/tt_cur.py` (nền hiện hành MULCQG + A2X + A1R `giai_ma_hoc_w6b2m3mulcqg_vft4v_ns005` + LEN vi R1 / en R0, nền vft4v), bọc bằng `tt_wg.py`, chạy trong cây VA_i8du. Nền so = chạy lại `tt_cur` cùng mã + cùng manifest trong cùng đợt (`--ten wgnen`), kiểm trùng `tt_rows_ttcur.json` 10/12.
- W3V: luật W3V trên dòng A2X + LEN của mọi tệp vi (bộ thực tế + natvi cho ô `:goc`), điểm dày LOAI = `day_ft_loai_tatca` (natvi) + `n1116_thuc_te/ft/day_ft_loai_<bộ>.pkl` (đã có cho cả 18 bộ). θ theo fold người nói của tệp.
- W45: (1) natvi: oof `fbg_vft4v` mà harness đọc cho cột ghép thay bằng `wgfbg0_vft4v` (cùng gộp wh + zf + w2b = bg, g = 0; kiểm g = 0,1 tái lập `fbg_vft4v` 0 / 5 200 tệp lệch, max |Δ| 0); (2) bộ thực tế, tệp vi: cột 0 của `tr3_h` dựng lại từ v = P[:, 2] với thành viên wh + zf tại MỌI đỉnh, g = 0 (`w4tt.py cot`, kiểm g = 0,1 vs P[:, 0]); `kh.cot0_moi` (thành viên bg) chạy với G_CONG = 0; (3) A1R `giai_ma_hoc_w6b2m3mulcqgw4_vft4v_ns005`; (4) MK1 sau LEN trên mọi tệp vi, G6 dày = `day_ft_g6_tatca` + `day_ft_g6_<bộ>` (job GPU `9i_w_02_g6_ttday`, chỉ suy luận, LoRA G6 5 fold theo fold người nói). Không MEPD (nền tt cũng không MEPD).
**Cổng (nguyên văn #430 / #480, so nền `wgnen`, dùng `du.py bang`):**
- (a) #480: vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest + cùng đường chấm;
- (b) #480: không bộ thực tế nào có ≥ 3 tệp thật bị báo THÊM so nền;
- (c) #430: ô điều kiện kênh (bắt / ô `goc` cùng ngôn ngữ + loại thao tác) đang ≥ ×0,6 ở nền vẫn ≥ ×0,6.
Báo kèm (KHÔNG phải cổng của #589, ghi để phiên chính đối chiếu): cách đọc trong `HUONG_NGOAI_1112.md` dòng 36 — không bộ nào tăng tệp thật > 1, không ô bắt nào tụt > 1 tệp.
Trượt bất kỳ vế nào ⇒ đóng ứng viên đó, không chỉnh rồi chạy lại.

## Kết quả (ghi sau số, cổng không đổi) — chi tiết `experts/P4/dem/N1211_WG.md`
- W3V: (i) QUA · (ii) QUA · (iii) QUA (vu oan vi / en +0 / +0; 0 bộ đổi; không ô rơi ×0,6). Kèm: theo HUONG_NGOAI dòng 36 trượt (`dieukien_kenh:goc` vi xoá 18 → 16 / 40).
- W45: (i) QUA · (ii) QUA · (iii) QUA (vu oan vi +1 / 1 590, en +0; app_zalo vi +1; không ô rơi). Kèm HUONG_NGOAI dòng 36: qua.
