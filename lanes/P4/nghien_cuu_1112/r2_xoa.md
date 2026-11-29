# r2_xoa — kênh XOÁ (7b ≥ 0,65; Req 10 xoá ≥ 0,78), đợt n1112

Agent P4 khoá r2_xoa, 12/11/2026 tối. Nền = ZW+X0+W+X 1 seed G1 (BRIEF §2): 7b vi 0,375 / en 0,524; Req 10 xoá vi 0,249 / en 0,394.
Mã: `experts/P4/n1112/r2_xoa/`. Bảng chấm: `experts/P4/dem/N1112_R2_XOA.md`.

## Cổng (ĐẶT TRƯỚC, ghi 12/11 17:20, trước mọi số của phép đo B2 trở đi)

Thước: lớp `Danh` (k10) = đường `bao_3_dong` (b) vi / (b1) en @ 0,5 %, cột ghép = `q02_zwx_<s>`, cột xoá thay theo đề xuất; 3 seed nền vft4v / vft4vs1 / vft4vs2, so NỀN cùng seed (dòng «NỀN q03x0» của `tran.py`). SE 7b vi ở ≈ 500 mốc ≈ 0,015.

**Bước 0 (0 GPU) cho mọi họ thành viên xoá mới (kể cả bản proxy từ OOF có sẵn), λ = 0,5 cố định như X0:**
1. Δ 7b vi TB 3 seed ≥ +0,03 và > 0 ở 3/3 seed;
2. vu oan vi (b) mỗi seed ≤ NỀN + 1;
3. 7b en TB Δ ≥ −0,01; Req 10 xoá vi / en TB không tụt > 0,005.
Chỉ khi ĐẠT mới tốn GPU (fold 0 rồi 5 fold). Ghi chú: muốn có đường tới 0,65 thì q04 §8 đòi Δ ≥ +0,08; +0,03 là ngưỡng «lãi thật» (2 SE), không phải ngưỡng đạt P0.

**Cổng nhận (5 fold, `ghep_thu` 3 seed @ 0,5 %, so NỀN §2 cùng seed):** 7b vi TB Δ ≥ +0,02 và không seed nào tụt; vu oan (b) ghép / xoá tổng 3 seed ≤ nền + 1; 7a vi / Req 10 ghép vi–en TB không tụt quá 0,005; 7b en không tụt quá 0,01; Req 10 xoá vi–en TB không tụt quá 0,005; RTF tổng ≤ 0,060 (phương pháp q12).

**Các phép đo «trần» (λ / tổ hợp chọn SAU khi xem số) chỉ để báo trần, không dùng để nhận.**

## 0. Kết luận (12/11 ≈ 17:50)
**Không có đường tới 7b ≥ 0,65 hay Req 10 xoá ≥ 0,78 trong khung (RTF còn 0,012, OOF natvi / naten).** Bằng số MỚI (bảng `experts/P4/dem/N1112_R2_XOA.md`):

| chỉ tiêu | nền | trần đo được hôm nay (cách đo) | thiếu |
|---|---|---|---|
| 7b vi | 0,377 | **0,438** (mọi thành viên đã học, λ chọn sau, 3 seed) | 0,21 |
| 7b en | 0,521 | **0,544** (cùng cấu hình; 0,540 với X0 λ 1) | 0,11 |
| Req 10 xoá vi | 0,251 | **0,324**; trần CẤU TRÚC: X0 / X1 (sàn 0,02) 0,71–0,74, mọi họ chấm lại đỉnh 0,755–0,784 (O1, verify hoàn hảo) | 0,46 |
| Req 10 xoá en | 0,396 | **0,438** | 0,34 |

Bước 0 đặt trước (λ 0,5) của hai họ proxy 0 GPU: **BẠI** (+0,017 / +0,023 7b vi; en −0,04 / −0,03). Không đốt GPU; không job nào còn trong hàng.

## 1. Kiểm lại các «không có đường» cũ — giả định nào sai?
| giả định cũ | kiểm | kết quả |
|---|---|---|
| Nhãn xoá đúng vị trí (chưa từng kiểm) | B1: so 327 tệp xoá với `nguyen_ban` cùng host, khớp mẫu | **đúng**: sai ≤ fade / 2 (≤ 25 ms) ở 228 cặp thường / vụng; «kỹ» khớp trong sai số phương pháp. Không có lỗ nhãn. |
| q04 §2: Gauss + độc lập có điều kiện ⇒ cần AUC riêng 0,94–0,95 | B5: đặt thành viên THẬT (X0, X0 + X1) lên cùng trục ΔAUC ứng viên | giả định **lạc quan 1,7–3×**: X0 nâng AUC ứng viên +0,052 (0,852–0,861 → 0,906–0,914) nhưng 7b vi chỉ +0,034, trong khi đường Gauss hứa ≈ +0,11. Thành viên nâng THÂN phân bố, không nâng đuôi max-tệp. Với tỉ giá thật (≤ 1,4 × ΔAUC), +0,27 cần AUC ứng viên > 1. Kết luận cũ **mạnh hơn**, không yếu đi. |
| «Mối xoá kỹ cắt trong lặng ⇒ vô hình về âm học» (giả thuyết của khoá này) | B3: năng lượng ±60 ms quanh 1 498 mối | **sai**: 91 % mốc vi / 76 % en nằm sát lời (≥ −10 dB). Lỗ là mô hình, không phải vật lý. |
| m10 / q05: Req 10 xoá ≤ 0,78 kể cả verify hoàn hảo | B3: O1 vs O3 theo mốc nhìn thấy | đúng cho mọi họ **chấm lại đỉnh có sẵn** (O1 0,755–0,773). O3 (đề cử mới + hoàn hảo) cho 0,98 ⇒ trần chỉ mở bằng NGUỒN ĐỀ CỬ dày trên toàn tệp. |

## 2. Hướng thật sự khác đã thử
1. **«Thiếu nội dung» (ASR + mô hình ngôn ngữ)** — B4, cận trên với transcript HOÀN HẢO, xlm-roberta-base MLM: AUC khe 0,65–0,70, TPR mức tệp @ 0,5 % ≈ **0**, khe thật đứng hạng 1 trong tệp chỉ 8–10 %. Lời nói tự nhiên có quá nhiều khe «thiếu chữ» thật. Thêm RTF ASR ≫ 0,012. **Đóng.**
2. **Thành viên khác kiến trúc trên cửa sổ ứng viên** — B2: mọi thành viên đã học (A2Z, A1, X1 đầu xoá, X1 đầu ghép = proxy «nhãn mối bất kể loại») gộp muộn. λ 0,5 đặt trước: bước 0 BẠI. Trần chọn sau 0,438 vi. Họ này bị chặn cấu trúc ở O1 cho Req 10.
3. **Đề cử dày (dense) bằng thành viên** — cách DUY NHẤT mở trần Req 10 (O3 0,98). Chi phí: Zipformer quét cả tệp ≈ 0,23 cpu-s / 2 s ⇒ RTF ≈ 0,03–0,04 (4 nhân, ×1,2–1,3 thật) > 0,012 còn trống. Kể cả khi có RTF, phần chấm vẫn phải đạt verify ~97–100 % (q05 §3), hiện ~30 %. **Không khả thi trong ngân sách.**
4. Dữ liệu xoá mới (m04: ô yếu dưới sàn nhiễu) và nhịp / ngữ cảnh tệp (q04 §3) đã đóng; không lặp.

## 3. Trần đạt được (để Long trình P0)
- 7b vi tối đa đo được **≈ 0,44** (in-sample, λ chọn sau), en **≈ 0,54–0,56**. Theo m10 lift, 0,65 cần cứu 46–50 % mốc chấm thấp; mức đạt tương đương lift ≈ 0,08–0,1.
- Req 10 xoá vi tối đa **0,32** đo được; mọi họ chấm lại đỉnh bị chặn ở **0,76–0,77** kể cả hoàn hảo; chỉ đề cử dày + verify gần hoàn hảo mới qua 0,78.
- Ứng viên cho đợt sau (KHÔNG nhận, vì λ chọn sau): A2Z + X1x + X1g, λ 1–1,5: +0,043…+0,061 7b vi, cả 3 seed dương, vu oan 25–26 / 25, 7a vi −0,001…−0,006, RTF thêm ≈ 0,005–0,006 (một lượt Zipformer X1 trên đỉnh cột 1). Muốn nhận phải thẩm định λ trên tập độc lập (vd. `p4_xoakhop_mophong`) trước khi chấm `ghep_thu`.
- Vu oan VLSP sạch: không đề xuất nào được bật ⇒ không đổi 2,4 %.

## 4. Câu hỏi cho P0
- **Q-r2-1:** Req 10 xoá ≡ R(7b) (q05 Q2) và trần cấu trúc của họ chấm lại đỉnh là 0,76–0,77 < 0,78. P0 có chấp nhận báo Req 10 xoá như chỉ tiêu «không khả thi trong ngân sách RTF 0,06» kèm bằng chứng O1 / O3 ở đây không? (Không đề xuất hạ chỉ tiêu.)
- **Q-r2-2:** Nếu P0 nới RTF cho kênh xoá (≈ +0,03 cho đề cử dày), O3 nói trần mở tới 0,98, nhưng phần verify vẫn là nút thắt (7b vi trần đo được 0,44). Có đáng đổi RTF không?
- Không có thay đổi nào ở đây đụng tới độ rộng dòng / định nghĩa mốc (giữ Q1 của q05).

## 5. Chi phí
GPU: 5,4 phút (B4, lần 2; lần 1 OOM do logits đầy đủ B×T×250k — đã sửa, bản lỗi `hang/loi/00_0uutien_r2_xoa_noidung.job.oom`). CPU: job `20_r2_xoa_ngucanh` + các thăm dò Danh < 3 phút / seed. Không job nào còn trong hàng.

## 6. Cổng L2 «A2Z + X1, chỉ vi, λ lồng theo fold» (ĐẶT TRƯỚC, ghi 12/11 17:56, trước khi chạy chọn λ và trước mọi số chấm)
Theo coordinator (CONTEXT #227). Cấu hình CỐ ĐỊNH:
- Chỉ tệp **vi**: cột xoá = `s + λ_f · TB(z(A2Z), z(X1 đầu xoá), z(X1 đầu ghép))` (z theo fold như `x0.gop`). Tệp en giữ nguyên cột xoá X0 (`q03x0_<s>`). Cột ghép = `q02_zwx_<s>` (bản nộp).
- **λ lồng:** với mỗi seed nền và mỗi fold f, λ_f = argmax 7b vi (thước Danh @ 0,5 %) trên lưới {0,5; 0,75; 1; 1,25; 1,5}, đo CHỈ trên 4 fold ≠ f (tệp thật đặt ngưỡng = tệp thật của 4 fold đó, tệp chấm = 4 fold đó); hoà → λ nhỏ hơn. Tệp fold f dùng λ_f. Không xem số chấm cuối trước khi khoá λ.
- Chấm: `ghep_thu` 3 seed (run_serial), `--f03 0.005 --freg 0.005 --fh 0.0025`, so NỀN `gt_p4_q02_zwxx0_<s>_ns005` cùng seed.

**Nhận khi ĐỦ:**
1. 7b vi TB Δ ≥ +0,03 và không seed nào Δ < 0;
2. Req 10 xoá vi TB Δ ≥ −0,005;
3. vu oan (b) xoá tổng 3 seed ≤ nền + 1; vu oan (b) ghép tổng ≤ nền + 1;
4. 7a vi / Req 10 ghép vi–en TB không tụt quá 0,005; 7b en và Req 10 xoá en TB không tụt quá 0,005 (en không đổi theo thiết kế); Req 11 ≥ 0,80 nếu nền đạt;
5. RTF tổng ≤ 0,060 (phương pháp q12: số đỉnh X0 theo tệp × chi phí Zipformer theo lô 4 luồng thật; X1 = thêm một lượt Zipformer trên đúng đỉnh X0 của tệp vi). Báo RTF riêng của r2 để cộng với r3.

## 7. Kết quả cổng L2 (ghi 12/11 18:27) — **BẠI**
λ lồng (`experts/P4/n1112/r2_xoa/l2_<s>.json`): vft4v 1,5 / 1,25 / 1,5 / 1,5 / 1,5; vft4vs1 1,25 / 1,5 / 1,5 / 1,5 / 1,5; vft4vs2 0,5 / 1,25 / 1,5 / 1,0 / 1,5 (fold 0–4). Chấm `ghep_thu` 3 seed: `experts/P4/dem/N1112_R2_XOA_L2.md` (dòng «BẠI» trong tệp đó là cổng en của `wx.bao`, không phải cổng này).

| mục cổng | NỀN s0 / s1 / s2 | L2 s0 / s1 / s2 | Δ TB | đạt? |
|---|---|---|---|---|
| 1. 7b vi (b) | 0,361 / 0,348 / 0,417 | 0,450 / 0,409 / 0,359 | **+0,031**, s2 **−0,058** | ❌ (seed âm) |
| 2. Req 10 xoá vi | 0,235 / 0,223 / 0,289 | 0,335 / 0,297 / 0,247 | +0,044 | ✅ |
| 3. vu oan (b) xoá (tệp có dòng xoá) | 4 / 4 / 4 = 12 | 4 / 7 / 5 = 16 | +4 | ❌ |
| 3. vu oan (b) ghép | 5 / 4 / 5 = 14 | 5 / 4 / 5 = 14 | 0 | ✅ |
| 4. 7a vi | 0,803 / 0,799 / 0,793 | 0,799 / 0,789 / 0,793 | −0,0047 | ✅ (sát) |
| 4. Req 10 ghép vi | 0,696 / 0,681 / 0,650 | 0,680 / 0,663 / 0,649 | **−0,0117** (SE 0,004; fold 0/4, 0/5) | ❌ |
| 4. en (7b, Req 10 ghép / xoá, 7a) | | không đổi (bit) | 0 | ✅ |
| 4. Req 11 ghép vi | 0,804 / 0,811 / 0,803 | 0,807 / 0,814 / 0,805 | +0,003 | ✅ |
| 5. RTF riêng r2 (X1 thêm, quần thể vi mọi tệp, q12) | | +0,0079 (p90 0,0267) ⇒ S-b 0,0479 → **0,0558** | | ✅ một mình; + r3 0,007 ⇒ 0,063 ❌ |

**Đọc:**
- Lãi xoá có thật ở 2/3 seed, nhưng s2 tụt −0,058: λ lồng ở s2 dao động 0,5–1,5 giữa các fold, trong khi ngưỡng tệp thật đặt CHUNG cho mọi fold ⇒ trộn thang điểm. Đây là phương sai thật của λ, không phải nhiễu chấm.
- **Req 10 ghép vi tụt −0,012 ở 2/3 seed**: dòng xoá mạnh lên nuốt dòng ghép trong `cap_rows` (cùng `level2 = 03_ghep_giong_that`, xếp theo `nm` thô). Rủi ro q05 Q3 nay đã hiện ra bằng số. Mọi đề xuất nâng kênh xoá đều sẽ đụng chỗ này cho tới khi P0 trả lời Q3.
- Không nhận. Không còn job nào trong hàng.
