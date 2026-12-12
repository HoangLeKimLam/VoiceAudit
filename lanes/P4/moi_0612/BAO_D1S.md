# BAO D1S — chồng H6 học thêm z lưới và cột ghép lân cận (06/12 tối)

Luồng D1S (HUONG_FABLE_0612 mục D1). Mã: `experts/P4/n1206/d1s/d1s.py`. Báo cáo: `experts/P4/dem/N1206_D1S.md`. Ghi lúc 06/12 19:44, TRƯỚC khi xếp job thước cuối nào của luồng.

## 1. Chồng H6 hiện hành là gì (đọc mã, không đoán)

`h6w6b2m3_<s>` = `experts/P4/n1116/vong_1118/h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft --ra h6w6b2m3` (job `90_i8_52_h6ft8`, `FT_TAG=_w6b2m3`).

- Bảng đỉnh ứng viên: `cache/n1113_h6i8/ung.pkl` của cây DU = hợp các đỉnh cột xoá ≥ 0,02 của nền `q06i8d_zw_<s>q` (3 nền), natvi + naten gốc. 8 116 ứng viên / 4 319 tệp (vi 5 387).
- Thành viên (đã học từ trước, OOF 5 fold theo người nói): A2Z Zipformer (`pred.npz`), X1 hai đầu (x1x, x1g), FT w2v-BERT LoRA (`oof_ft_w6b2m3.npy`). Nhãn của thành viên X1: `lab_x.npz` `yx` = đỉnh cách mốc xoá thật ≤ 0,1 s (`C.joints2`, `C.TOL`).
- **Bộ gộp KHÔNG học.** Mỗi thành viên m được chuẩn hoá theo fold: z = k·(m − trung vị), k = (p99 − tv) logit nền / (p99 − tv) m, tính trên ứng viên tệp THẬT (không VSS, đỉnh ≥ 0,02) các fold khác (`x0.z_theo_fold`). vi: Z = TB z của 4 thành viên; en: Z = z(ft). Logit mới tại đỉnh = logit nền + 1·Z (λ = 1 CỐ ĐỊNH). 2 khung kề nhân tỉ lệ (`cot1`). Cột ghép = `h32f3b_<s>` (cột 0 của OOF; bound dùng `fbgme3_<s>` làm cột ghép).
- Mọi đỉnh của 3 nền đều khớp đúng một ứng viên (thieu 0).

Vì bộ gộp là công thức cố định (tương đương mô hình tuyến tính trên logit với hệ số cố định), «giữ họ bộ học, chỉ mở rộng ma trận đặc trưng» được hiểu là: **giữ nguyên công thức H6 làm OFFSET (hệ số 1 cố định), thêm một số hạng hồi quy logistic HỌC trên các đặc trưng mới.** Không đặc trưng mới ⇒ số hạng = 0 ⇒ đúng `h6w6b2m3_<s>`.

## 2. Bản chính D1S (một bản, không quét)

Cột xoá `h6w6b2m3d1_<s>`; cột ghép giữ `fbgme3_<s>`; bound `gt_p4_w6b2m3d1_<s>_ns005`.

1. Tính lại H6 bằng mã của luồng (bản sao vòng lặp `h6ft8.main`, gọi `h6ft8.cot1`, `h6ft8.nguon`). Kiểm tái lập: max |Δ| với `h6w6b2m3_<s>` phải = 0, không thì dừng (đã thử trên vft4v lúc 19:42: max |Δ| = 0).
2. Đặc trưng mới cho mỗi ứng viên k (thời điểm t của bảng), 9 cột:
   - z lưới cục bộ ±0,5 s quanh t (`cuc_bo.zloc`, cache `n1205_luoimu`): 4 giá trị theo giả thuyết (MP3 48k/576, MP3 44,1k/576, AAC 44,1k/1024, AAC 48k/1024) + max của 4; = 0 nếu tệp không có z; cờ «có z» (0/1).
   - cột ghép `fbgme3_<s>` cột 0: max logit trong ±0,5 s (±25 khung) quanh t; và hiệu của nó với logit ngưỡng kênh ghép b0 của (ngôn ngữ, fold) tệp — ngưỡng thước cuối @ 0,5 % tính từ tệp thật cùng ngôn ngữ các fold khác trên bound nền `gt_p4_w6b2m3_<s>_ns005` (như `--bo_ghep` / `luoi_du.nguong_ghep`).
   - khoảng cách (s) tới ứng viên KHÁC cùng tệp có zmax > Z0 của fold tệp, chặn trên 5 s (không có ⇒ 5). «Khác» = cách > 2 khung (dung sai khớp đỉnh của `cot1`), vì bảng là hợp 3 nền nên cùng một đỉnh có thể có bản sao lệch 1–2 khung. Z0 theo fold = MULCQG (`cuc_bo.z0_fold` q 0,99): 4,25 / 4,25 / 4,29 / 4,25 / 3,94.
3. Học: logistic, logit = offset_H6(k) + b + w·x̃(k); x̃ = chuẩn hoá theo trung bình / độ lệch của tập học; phạt L2 λ = 1 trên w (không trên b), đặt trước, không quét. offset_H6 = logit nền tại t + Z (như H6). Nhãn = `lab_x.npz` `yx` (nhãn của thành viên X1). Riêng vi và riêng en (như H6). Tập học của fold f: ứng viên cùng ngôn ngữ, fold ≠ f, đỉnh của nền đó (p ≥ 0,02), không VSS, Z hữu hạn. Theo từng nền s (vì offset và cột ghép theo nền).
4. Áp: cho mọi ứng viên fold f cùng ngôn ngữ, số hạng F = b + w·x̃ − c, với c = trung vị của (b + w·x̃) trên ứng viên tệp THẬT trong tập học (quy ước định tâm của `z_theo_fold` — để số hạng = 0 ở ứng viên tệp thật điển hình, không đẩy cả loạt đỉnh lệch so với khung không phải đỉnh). F cộng vào add của H6: p = sigmoid(logit nền + Z + F); 2 khung kề nhân tỉ lệ như cũ.
5. en: z = 0, cờ = 0, khoảng cách = 5 cho mọi ứng viên ⇒ chỉ hai đặc trưng cột ghép có tác dụng. Vẫn áp (theo giao việc: mọi đỉnh ứng viên).

Không thêm gì khác. Không bản phụ D1P trừ khi còn giờ sau khi bản chính xong (nếu có: ghi rõ «phụ, không dùng để chọn»).

## 3. Cổng nhận (đặt sẵn trong giao việc, không đổi). Thước cuối, giải mã A2X + A1R (A1R học lại trên bound D1S), TB 3 nền, vi = natvi (b) không VSS, en = naten

- G1: tệp thật vi bị báo (vg + v03, tổng 3 nền) ≤ DU + 1; tệp thật en bị báo (vg + v03, tổng 3 nền) ≤ DU + 1.
- G2: 7b vi ≥ MULCQG_DU + 0,010 (MULCQG_DU = 0,5340 ⇒ ≥ 0,5440).
- G3: 7a vi ≥ DU − 0,005 và 10g vi ≥ DU − 0,005.
- G4: en 7a, 7b, 10g, 10x đều ≥ DU − 0,005.
- Qua cả bốn ⇒ D1S thay MULCQG làm cách đưa lưới vào sản phẩm.
- Trượt G2 nhưng 7b vi ≥ MULCQG_DU − 0,005 (≥ 0,5290) VÀ số dòng xoá sai (giải phẫu, TB / nền) giảm ≥ 30 so MULCQG_DU ⇒ ghi «ngang, sạch hơn», không tự nhận.

## 4. Số đã thấy trước khi đặt cổng

- Nền (đo rồi): W6B2M3_DU + A1R: vi 7a 0,8238 / 7b 0,4739 / 10g 0,7311 / 10x 0,3453; en 7a 0,8714 / 7b 0,6773 / 10g 0,8332 / 10x 0,6124. MULCQG_DU: 7b vi 0,5340, 7a vi −0,0009, 10g vi −0,0019 so DU.
- A4T: dòng xoá sai / nền DU 54,0 → MULCQG 121,7 (mép ghép sót 22,3 → 57,0).
- Của D1S, chỉ thấy (smoke vft4v, không thước): tái lập H6 max |Δ| = 0; phân bố đặc trưng; hệ số LR fold 0 vi (b −2,71; zmax −0,96; z theo giả thuyết +1,12 / +0,28 / +0,72 / −0,02; có z +1,44; ghép max −0,32; ghép − ngưỡng −0,83; khoảng cách +0,35). Chưa có số AUC / thước cuối / đếm dòng nào của D1S.
- Sau khi thấy hệ số smoke (b −2,71), tôi thêm bước định tâm c (mục 2.4) TRƯỚC mọi phép đo. Lý do là cơ học (b dịch cả loạt đỉnh so với khung lân cận), không dựa trên số đo nào.

## 5. Bản phụ D1P (ghi 19:46, trước khi xếp job; PHỤ — không dùng để chọn, không áp cổng để nhận)

Mã `experts/P4/n1206/d1s/d1p.py` (nhập d1s.py, chỉ thay hàm học). Giống hệt D1S: đặc trưng, offset H6, riêng vi / en, lồng fold, định tâm c. Chỉ đổi mất mát:

- s(k) = offset_H6(k) + w·x̃(k) (không hệ số tự do — không đổi thứ hạng).
- Âm = với mỗi tệp THẬT trong tập học (cùng ngôn ngữ, không VSS), ứng viên có s cao nhất (tính lại theo w hiện tại). Lấy K = ⌈β·số tệp thật⌉ tệp có điểm cao nhất, β = 0,05 (đặt trước).
- Mất mát = Σ_{ứng viên dương p} TB_{n ∈ top K} softplus(−(s_p − s_n)) + λ/2·|w|², λ = 1; L-BFGS từ w = 0.
- Tên: `h6w6b2m3d1p_<s>`, `gt_p4_w6b2m3d1p_<s>_ns005`, `cache/n1206_d1p`, `cache/n1126_gmh/d1p`. Job `9f_d1s_1x_…` (sau job 01 của bản chính).
- Số đã thấy trước khi xếp (smoke, vft4v, fold 0 vi, mức ỨNG VIÊN, không phải thước): AUC offset H6 0,890; offset + số hạng D1P 0,846. Số này của D1P, không của D1S.
