# q06_i8_day — chồng ĐẦY ĐỦ ở int8, 3 seed @ 0,5 %/kênh · 12/11/2026 (Long duyệt)

**Câu hỏi.** Ở seed 0, nền FT-4v int8 kéo Req 10 ghép en 0,810 → 0,794 (`N1111_Q06_INT8.md`). Trên chồng đầy đủ (ZW + X0 + W + X, giải mã A2X) int8, Req 10 ghép en còn ≥ 0,78 (TB và ≥ 2/3 seed) không; 7a vi, 7b, vu oan đổi bao nhiêu so với bản fp cùng seed.

## 1. Cổng ĐẶT TRƯỚC (ghi 12/11 trước khi có số; mã `experts/P4/n1111/q06_i8_day/day.py: CONG`)

So arm int8 với arm fp `gt_p4_q02_zwxx0_<s>_ns005` (giải mã A1 + A2X) **cùng seed**, @ 0,5 %/kênh:

| | ngưỡng mỗi seed |
|---|---|
| Δ 7a vi (b) | ≥ −0,01 |
| Δ Req 10 ghép en, Δ Req 10 ghép vi | ≥ −0,01 |
| Δ 7b vi (b), Δ 7b en | ≥ −0,02 |
| Δ vu oan (b) vi (ghép + xoá, tệp thật không VSS) | ≤ +1 |

Kết luận riêng: **Req 10 ghép en int8 TB 3 seed ≥ 0,78 VÀ ≥ 2/3 seed ≥ 0,78** — có / không.

Số fp tham chiếu (`N1111_CHONG_DAYDU.md`): 7a vi 0,803 / 0,799 / 0,793; Req 10 ghép en 0,813 / 0,800 / 0,784; 7b vi / en TB 0,375 / 0,524; vu oan (b) 5/9, 4/8, 5/9 trên 570.

## 2. Cấu hình int8 (theo q06, CONTEXT #203)

- Thân XLS-R int8 động → `hs[0]` → FT-4v 12 tầng int8 (`ft_ft4v{,s1,s2}_f{k}.pt`), khúc 32 s chồng 2 s; tệp natvi / naten, tệp khác giữ fp (như q06).
  Seed 1, 2 chạy chung một lượt thân (2 đầu trên cùng `hs[0]`), 5 fold × 8 phần trên CPU.
- `ft3_ghep --tag ft4vs{1,2}q` → `cham_bo_moi --ban vft4vs{1,2}q --p6-tron ft4vs{1,2}q --cham-nat` (verify_v1 học lại trên p6 int8, như `vft4vq`).
- Thành viên giữ nguyên mô hình + điểm ứng viên (không học lại, không đổi λ = 0,5), chỉ đổi nền; đỉnh nền int8 khớp bảng ứng viên ±1 / ±2 khung như `thanh_vien.gop`; whisper **fp32**; **cổng G1 p nền ≥ 0,1** cho cả 3 thành viên:
  - vi cột ghép: whisper A1 + Zipformer A2Z (`thanh_vien.gop --mem wh zf --g 0.1`, ≡ zipwh);
  - en cột ghép: W (whisper A1, hằng số z từ ứng viên tệp thật en fold khác, như `wx.gop`);
  - cột xoá: X0 (vi z(A2Z), en (z(A1) + z(A2Z)) / 2, như `x0.gop`).
- `ghep_thu` @ 0,5 % → `gt_p4_q06i8d_<s>_ns005`; báo cáo như `zw.py bao` (arm fp vs int8, giải mã A2X, Δ Req 10 kèm SE bootstrap 2 000, dải đuôi 0,2 / 1 / 2 %).
- Kiểm trước: `day.py kiem` = cùng mã, nền fp `vft4v`, g = 0, không khớp lệch → phải trùng `q02_zwx_vft4v` (cột 0) và `q03x0_vft4v` (cột 1), max |Δ| ≤ 1e-3.

Giới hạn: cổng G1 chỉ được kiểm (q06 §2, G1 ĐẠT) cho cột ghép vi; áp cho W (en) và X0 (xoá) là cấu hình sản phẩm, chưa có phép đo riêng — job in «logit gộp lớn nhất bị cổng bỏ» theo thành viên để soi.

## 3. Kết quả (12/11 11:48; bảng đầy đủ `experts/P4/dem/N1111_Q06_I8_DAY.md`)

**Kiểm mã:** `kiem` trùng bit `q02_zwx_vft4v` / `q03x0_vft4v` (max |Δ| 0, 9 010 tệp). Đầu ft4v qua thân dùng chung trùng bit `ft4vq` của q06. Lệch int8 so với fp của FT-4v s1 / s2 cùng cỡ seed 0: max|Δp| p99 0,46–0,68 theo fold.

| seed | Req 10 ghép en fp → int8 (Δ, SE) | Req 10 ghép vi Δ (SE) | 7a vi | 7b vi | 7b en | vu oan (b) ghép/03 | vu oan en ghép/03 (660) | cổng |
|---|---|---|---|---|---|---|---|---|
| s0 | 0,813 → **0,799** (−0,014, 0,005) | −0,007 (0,007) | 0,803 → 0,799 | 0,361 → 0,375 | 0,486 → 0,527 | 5/9 → 7/10 | 6/10 → 8/12 | BẠI (R10 en) |
| s1 | 0,800 → **0,789** (−0,011, 0,005) | −0,012 (0,007) | 0,799 → **0,786** | 0,348 → 0,373 | 0,525 → 0,546 | 4/8 → 4/9 | 5/9 → 7/12 | BẠI (7a vi, R10 en, R10 vi) |
| s2 | 0,784 → **0,789** (+0,005, 0,005) | −0,017 (0,008) | 0,793 → **0,780** | 0,417 → 0,402 | 0,561 → 0,558 | 5/9 → 4/7 | 5/9 → 5/9 | BẠI (7a vi, R10 vi) |
| TB | 0,799 → **0,792** | −0,012 | 0,798 → 0,788 | 0,375 → 0,383 | 0,524 → 0,544 | 26 → 26 (03) | 28 → 33 (03) | 0/3 |

Đuôi en, Δ Req 10 ghép TB 3 seed @ 0,2 / 1 / 2 %: −0,006 / −0,008 / −0,001.

**Kết luận:**
1. **Req 10 ghép en int8 vẫn đạt mức đề ra:** 0,799 / 0,789 / 0,789, TB 0,792, 3/3 seed ≥ 0,78. Lý do: 2 seed tụt (−0,014 / −0,011, khoảng −2…−2,7 SE), seed 2 lại tăng +0,005. Biên trên 0,78 chỉ còn 0,009–0,019.
2. **Cổng đặt trước bại ở cả 3 seed.** Phần mất nằm ở **vi**:
   - 7a vi giảm 0,004 / 0,013 / 0,013, TB 0,798 → 0,788, xa dần mốc 0,80.
   - Req 10 ghép vi giảm 0,007 / 0,012 / 0,017.
   - 7b tăng: vi +0,008, en +0,020.
   - Vu oan (b) vi tổng không đổi (26 → 26). Vu oan en 03 tăng 28 → 33 (+2 / +3 / 0), nằm ngoài cổng.
3. Cổng G1 không phải nguyên nhân. Logit gộp lớn nhất mà cổng bỏ là W ≤ 0,89 và X0 ≤ 1,76, thấp hơn nhiều so với ngưỡng FPR 2 % (≈ 2,5). Số đỉnh không khớp bảng ứng viên mà có p ≥ 0,1 chỉ là 7–15 mỗi thành viên, mỗi seed. Ở vi: 294–335 đỉnh nền không khớp bảng (ứng viên dựng trên nền fp), trong khi số đỉnh được thay là 4 015–4 122. Còn mở: phần 7a vi mất là do nền int8 hay do thành viên lệch nền. Muốn tách cần suy luận lại thành viên trên các đỉnh int8 (A1 / A2Z, CPU), chưa làm.

**Đề xuất cho Long / P0:** nếu nộp int8, số vi phải lấy theo int8: 7a vi ≈ 0,788 chứ không phải 0,798. Hai đòn bẩy có thể thử: (a) suy luận lại thành viên trên đỉnh int8 để khử 3 % đỉnh không khớp; (b) chỉ giữ nhánh FT-4v ở fp32 (RTF +0,26 cpu-s/s so với int8, q06 §1) nếu P0 cho ngân sách.

**Thời gian chạy:** 07:46 → 11:48 (≈ 4 h). Trích int8 2 seed mất 40 job × 10–21 phút trên CPU, thân dùng chung nên chỉ 0,58 cpu-s/s cho 2 đầu, so với 0,47 cho 1 đầu.
