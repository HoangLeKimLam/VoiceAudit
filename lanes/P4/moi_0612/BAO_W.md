# BAO W — định giá CPU năm hướng của bản phân tích ngoài (luồng W, khoá 11/12 ≈ 10:00, TRƯỚC mọi số của W)

Mã: `experts/P4/n1211/w/`. Báo cáo: `experts/P4/dem/N1211_W.md`. Job (nếu cần): `9h_w_NN_…`. 0 GPU.
Nền hiện hành = MULCQG + LEN (vi LEN7V-R1, en LEN2-R0), A2X + A1R, f03 0,5 %: records `experts/P4/cache/n1210_chac/rec_{vi_f5_R1|en_f5_R0}_<s>.pkl`, 3 nền vft4v / vft4vs1 / vft4vs2. Cổng chung G1–G4: `HUONG_NGOAI_1112.md` §2, không đổi.

**Số đã thấy trước khi khoá (không phải số của W):** nền §2 HUONG_NGOAI (7b vi 0,5688, 10P4 vi 0,6609, en 7b 0,709 / 10P4 0,815); #338 hạ cổng g gộp bg 0,1 → 0,02 / 0 trên nền cũ FBGME3: 10g vi +0,0079 / +0,0075; #446(b) trên DU: 509 bỏ sót vs 47 lệch mép; HAP2 #577 (bỏ mù dòng xoá ≤ 0,25 / 0,5 / 1,0 s mép ghép: 7b vi 0,5644 / 0,5696 / 0,5726); A4L #522 (AUC r LOAI giữa mối xoá thật và mép ghép sót tại sự kiện lưới 0,828); CFAR1D #510 (nền chấm dày cùng chiều tệp sửa); DM3 / DM3L / KC #396 #408 #411; BAC2 #530. Kiểm phủ dữ liệu (không phải kết quả): điểm dày `_w6b2`, `_w6b2_s1`, `_w6b2_s2`, `_kc`, `_loai` (`cache/n1118_vong/ft8/day_ft*_tatca.pkl`, 50 khung/s) có cho 9 010 / 9 010 tệp, phủ 3 180 / 3 180 tệp vi và 3 810 / 3 810 tệp en của records nền.

## Thước bước 0 dùng chung cho W1, W2 (mức CỘT, không giải mã)

- Tệp: đúng tập id của records nền (vi 3 180, en 3 810). Mối xoá thật = `joint_of(e)` của thao tác `edit_type == "xoa"` dạng đoạn trong `_m.edits`. Fold = `items_nat()[id]["fold"]`.
- Đỉnh = `find_peaks(cột, distance=15)`; tâm đỉnh (k + 0,5) · 0,02 s.
- Ngưỡng (ngôn ngữ, fold k) = phân vị 0,995 (`method="higher"`) của max-theo-tệp của cột trên tệp THẬT cùng ngôn ngữ thuộc fold ≠ k (≈ tệp thật hạng 3, đúng ngân sách 0,5 %).
- Trên tệp fold k: đỉnh ≥ ngưỡng là «dòng». R = số mối xoá có dòng cách ≤ 0,5 s / số mối; P = số dòng cách ≤ 0,5 s một mối của tệp / số dòng (mọi tệp, kể cả tệp thật và tệp ghép); F1 = 2PR / (P + R). Kèm: số tệp thật có dòng.
- Cột nền: cột 1 của `VA_i8du/experts/P4/oof/h6w6b2m3mulcqg_<s>.pkl` (vi và en), TB 3 nền. Cột dày: L_dày = TB logit 3 seed `_w6b2`, `_w6b2_s1`, `_w6b2_s2` (= logit của DM3), một số duy nhất (không phụ thuộc nền).

## W1 — gộp CỘNG log-odds trước khi đặt ngưỡng

**Bản:** S(t) = L_dày(t) + α · L_KC(t) + β · L_LOAI(t) (logit thô `_kc`, `_loai`). α, β học LỒNG fold, riêng vi / en: với fold k, bảng = mọi đỉnh `find_peaks(L_dày, distance=15)` của tệp fold ≠ k, y = đỉnh cách ≤ 0,5 s một mối xoá thật, đặc trưng (L_dày, L_KC, L_LOAI) tại khung đỉnh; `LogisticRegression(C=1.0, max_iter=2000)` (sklearn, không chuẩn hoá); α = w_KC / w_dày, β = w_LOAI / w_dày. w_dày ≤ 0 ở fold nào ⇒ W1 TRƯỢT. Ngưỡng τ đặt lại theo thước bước 0 (tệp thật hạng 3) — τ được phép hạ.
**Cổng bước 0 W1-0:** F1 vi(S) ≥ max(F1 vi(nền TB 3), F1 vi(L_dày)) + 0,020 **VÀ** F1 en(S) ≥ F1 en(nền TB 3) − 0,010 **VÀ** tệp thật có dòng vi / en ≤ nền TB + 1. Qua ⇒ dựng cột (thay cột xoá trong bound MULCQG), A1R + LEN, chấm G1–G4.

## W2 — chuẩn hoá nội tệp trên đường cong dày

**Bản:** L_cal(t) = L_dày(t) − λ · Q90({L_dày(u) : |u − t| > 1 s}), λ = 1,0 cố định. Phần bù < 25 khung ⇒ Q90 của cả tệp. Tính tại các đỉnh `find_peaks(L_dày, distance=15)` (ponytail: không tìm lại đỉnh trên L_cal; Q90 phần bù đổi chậm). Không học gì.
**Khác E1 (§5.4) và CFAR1D (#510):** E1 chuẩn hoá điểm fuse1 cũ theo nền cả tệp; CFAR1D trừ max(0, b − c) vào đỉnh H6 với b = trung vị cực đại địa phương của logit dày sau khi bỏ đỉnh cao nhất ± 1 s. W2 trừ thẳng vào CHÍNH đường cong dày, dùng Q90 mọi khung ngoài ± 1 s quanh từng đỉnh, không cắt max(0, ·), không hằng số c.
**Cổng bước 0 W2-0:** F1 vi(L_cal) ≥ max(F1 vi(nền TB 3), F1 vi(L_dày)) + 0,020 **VÀ** F1 en(L_cal) ≥ F1 en(nền TB 3) − 0,010 **VÀ** tệp thật có dòng ≤ nền TB + 1. Qua ⇒ dựng như W1.

## W3 — NMS có điều kiện LOAI

**Tập ứng viên C (= tập HAP2 d 0,5):** dòng `ranh_gioi_xoa` có tâm cách ≤ 0,5 s một mép (start / end) của một dòng `ranh_gioi_ghep` cùng tệp, trên records nền (vi R1, en R0, từng nền). r = sigmoid(L_LOAI) tại khung round(tâm / 0,02). Nhãn mô tả: dòng «đúng» nếu cách ≤ 0,5 s một mối xoá thật của tệp (`joint_dist`), «sai» nếu không. Khoảng cách embedding hai bên mối: KHÔNG có sẵn ⇒ chỉ dùng LOAI.
**Bản:** bỏ dòng thuộc C nếu r < θ; θ chọn LỒNG fold, riêng vi / en: θ_k = argmax trên lưới {0 (không bỏ), 0,05, 0,1, 0,2, 0,3, 0,4, 0,5} của 7b TB 3 nền tính trên tệp fold ≠ k (hoà ⇒ θ nhỏ hơn); áp cho tệp fold k. `final` không đổi (như HAP2).
**Cổng bước 0 W3-0:** (a) trần — bỏ ĐÚNG mọi dòng «sai» của C (oracle): 7b vi TB 3 nền ≥ 0,5688 + 0,020; **VÀ** (b) AUC của r (dòng đúng cao, dòng sai thấp) trên C, vi, TB 3 nền ≥ 0,75. Qua ⇒ chấm bản θ lồng fold bằng G1–G4 trực tiếp trên records (luật hậu xử lý dòng, đứng sau LEN như HAP2).

## W4 — cổng gộp muộn g = 0,1 của cột ghép vi

**Đo:** cột 0 của `VA_i8du/…/oof/h6w6b2m3mulcqg_<s>.pkl` (sau gộp). Đỉnh = cực đại địa phương > 2e-4 (`a1.dinh`). Đỉnh «bị cổng chặn» = đỉnh có giá trị < 0,1 (gộp chỉ chạy khi c0 ≥ g; đỉnh c0 ≥ 0,1 bị cộng âm xuống dưới 0,1 cũng bị đếm ⇒ đếm thừa, vẫn là cận trên). Thao tác ghép vi (`edit_type == "ghep"`, đoạn) CHƯA đạt edge_ok trên records nền vi R1 mà có đỉnh bị chặn cách ≤ 0,5 s một mép ⇒ «thao tác bị cổng chặn».
**Cận trên:** mở cổng hoàn hảo sửa ĐỦ mọi thao tác bị chặn, không thêm dòng sai ⇒ ΔReq 10 P4 vi ≤ (#thao tác bị chặn) / n10 P4 vi (ghép + xoá), TB 3 nền. Báo kèm bản chặt (cả hai mép đều có đỉnh trong 0,5 s, ít nhất một đỉnh bị chặn) và Δ10g vi (mẫu số chỉ thao tác ghép).
**Cổng bước 0 W4-0:** cận trên (bản lỏng) ≥ +0,020 Req 10 P4 vi. Trượt ⇒ đóng, không dựng.

## W5 — phân rã Req 10 P4 vi trên nền hiện hành

**Đo (records nền vi R1, từng nền, TB):** mỗi thao tác P4 (ghép / xoá, đoạn) chưa edge_ok xếp vào đúng một nhóm theo thứ tự: (1) **lệch mép** — ghép: có dòng ghép giao vùng (IoU > 0) mà hai mép không cùng ≤ 0,5 s; xoá: có dòng xoá cách mối trong (0,5; 1,0] s; (2) **sai loại** — có dòng loại kia: ghép: dòng xoá có vùng khoanh trong [start − 0,5; end + 0,5] của thao tác; xoá: dòng ghép cách mối ≤ 0,5 s; (3) **bỏ sót** — còn lại.
**Cận trên «mép kia GLR / CUSUM»:** thao tác ghép có dòng ghép mà ÍT NHẤT một mép lệch ≤ 0,5 s nhưng chưa edge_ok ⇒ coi như sửa được hết ⇒ ΔReq 10 P4 vi ≤ số đó / n10. Báo kèm cận lỏng = mọi «lệch mép».
**Cổng bước 0 W5-0:** cận trên «mép kia» ≥ +0,020 Req 10 P4 vi ⇒ dựng bộ dò mép kia; trượt ⇒ xác nhận đóng B2. Xác nhận #446(b) nếu bỏ sót ≥ 5 × lệch mép trên nền mới; bác nếu không.

## Cổng nhận (cho hướng qua bước 0) = G1–G4 của `HUONG_NGOAI_1112.md` §2, bootstrap tệp 500 lần, rồi bộ thực tế `n1210/chac/tt_cur.py` một lần (cổng #430 / #480).

---
## Kết quả bước 0 (ghi 11/12 ≈ 11:50; số chi tiết `experts/P4/n1211/w/out/w{12,3,4,5}.md`)
- W1-0 **TRƯỢT** (F1 vi 0,4784 vs nền 0,5343 / L_dày 0,5304; en 0,6736 vs 0,6866). W2-0 **TRƯỢT** (vi 0,5302; en 0,6552; tệp thật vi 4 > 3,7). Đóng, không dựng.
- W3-0 **QUA** (oracle 7b vi 0,6026 ≥ 0,5888; AUC r 0,804 ≥ 0,75) ⇒ chấm bản θ lồng fold đã khoá ở trên, G2 = nhánh xoá (7b vi ≥ 0,5788).
- W4-0 **QUA** (cận lỏng +0,0839) ⇒ dựng bản dưới.
- W5-0 **QUA** (cận «mép kia» +0,0387); #446(b) XÁC NHẬN (bỏ sót 330,3 vs lệch mép 60,0 = 5,5×) ⇒ dựng bản dưới.

## Bản dựng W4 và W5 (khoá 11/12 ≈ 11:55, TRƯỚC mọi số của hai bản này)
**W4 = G0:** cột 0 vi natvi gốc dựng lại như `kh.py fbg` (thành viên wh + zf + w2b, tag bg / bg_s1 / bg_s2 theo nền) nhưng cổng g = 0 (mở hết) thay 0,1, rồi MEPD (`kh.mep`); mọi tệp khác lấy cột 0 từ `fbgme3_<s>`. Kiểm trước: g = 0,1 phải tái lập cột 0 vi của `fbgme3_<s>` (max |Δ| < 1e-3). Bound `gt_p4_w6b2m3mulcqgw4_<s>_ns005` = cột 0 mới + cột 1 `h6w6b2m3mulcqg_<s>`; A1R học lại (`on_dinh.py a1`); records f03 0,5 % (`on_dinh.ghi_rec`); LEN như `chac.py cham` (vi R1 QTH 1,0, en R0 QTH 0,995). Cổng: G1–G4, G2 nhánh ghép (10P4 vi ≥ 0,6709).
**W5 = MK1 (mép kia, trên records nền sau LEN, chỉ vi; en giữ nguyên):** tín hiệu g(t) = logit chấm dày G6 (`day_ft_g6_tatca`, LoRA ghép 5 fold). Mỗi dòng `ranh_gioi_ghep` đoạn: với mép E ∈ {start, end}: s_E = max g trong ± 0,1 s quanh E; ứng viên = đỉnh `find_peaks(g, distance=15)` có 0,5 s < |t − E| ≤ W và giữ dòng hợp lệ (start mới < end − 0,2 s; end mới > start + 0,2 s); lợi_E = max g(ứng viên) − s_E. Chọn mép có lợi lớn hơn; lợi ≥ m ⇒ dời đúng mép đó tới tâm đỉnh ứng viên. Tối đa một mép / dòng. (W, m) ∈ {1, 2, 3 s} × {0, 1, 2, 4} ∪ {tắt}, chọn LỒNG fold theo 10P4 vi TB 3 nền trên tệp fold ≠ k (hoà ⇒ tắt, rồi m lớn, rồi W nhỏ). Cổng: G1–G4, G2 nhánh ghép (10P4 vi ≥ 0,6709).

## Kết quả cổng nhận (ghi sau số, cổng không đổi)
- **W3 (θ lồng fold, vi θ 0,1–0,2, en θ 0,05–0,1): TRƯỢT ở G4.** 7b vi 0,5688 → 0,5843 (+0,0154, cả 3 nền); 10P4 vi −0,0036; 7a / 11P4 không đổi; tệp thật = nền. en: 7b 0,7094 → 0,7590 (+0,050) nhưng **10P4 en 0,8152 → 0,8064 (−0,0088 < −0,005)** ⇒ G4 ✗. Ghi chú KHÔNG đặt trước, KHÔNG được chọn: bản chỉ áp vi (en giữ nguyên) sẽ qua G1–G4 về số học; muốn dùng thì phiên chính phải khai cổng mới.
- **W5 MK1 ((W, m) lồng fold: (2, 4) ×3, (3, 2), (2, 2)): TRƯỢT ở G2.** 10P4 vi 0,6609 → 0,6669 (+0,0060; cần ≥ 0,6709); 11P4 vi +0,0094; 7a vi +0,0003; 7b vi =; en không đổi.
- **W4 G0 (g = 0; kiểm g = 0,1 tái lập fbgme3 max |Δ| 0): TRƯỢT ở G2.** 10P4 vi 0,6609 → 0,6696 (+0,0087; cần ≥ 0,6709); 7a vi +0,0048; 7b vi +0,0002; 11P4 vi +0,0012; tệp thật = nền; en 10P4 −0,0017, 11P4 −0,0016 (≥ −0,005). Không chạy bộ thực tế.
- Không hướng nào qua cả bốn cổng ⇒ không chạy `tt_cur.py`.
