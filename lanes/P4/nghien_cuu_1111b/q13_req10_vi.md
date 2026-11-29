# q13_req10_vi — Req 10 ghép vi (b): 0,685 → 0,78? Phân rã, trần, đòn bẩy (12/11/2026)

Agent P4 (V3 của #215). Nền: **ZW(bag2)+X0+W+X** = bound `gt_p4_q02_zwxx0_bag2_<s>_ns005` + giải mã A1 + A2X, @ 0,5 %/kênh, vi = natvi không VSS, mẫu số req_check (bỏ tệp Constraint 04).
- Khung đo = đúng `wx.do_bound` (cách `N1112_BAG_bag2.md` ra số). **Tái lập khớp từng số:** Req 10 ghép vi 0,7119 / 0,6904 / 0,6520, 7a 0,812 / 0,799 / 0,791, vu oan (b) ghép / 03 5/9 · 4/8 · 4/8 trên 570.
- Mã (tệp mới): `experts/P4/n1111/q13_req10_vi/{q13.py, ana.py, ana2.py, don.py, auc_sim.py}`. Số thô: `…/q13_req10_vi/out/{ana1,ana2,auc_sim}.txt`, `do_*.pkl`, `don_*.pkl`. Log job: `experts/P4/dem/hang/log/00_0uutien_q13_{do,don}_*.log` (rc 0 cả 6).
- Cổng ghi trước: `experts/P4/n1111/q13_req10_vi/CONG_DAT_TRUOC.txt` (12:10, bổ sung đòn bẩy 12:13 — trước mọi số đòn bẩy).
- Không dùng bộ nghe, lockbox, `p4_suatay_claude`. 0 GPU.

## 0. Kết luận
1. **Req 10 ghép vi ≈ κ · R(7a)**, κ = 0,916 / 0,930 / 0,922; R (thao tác có dòng ghép giao) = 0,777 / 0,742 / 0,707. Muốn 0,78 cần R ≈ 0,85, tức **7a vi ≈ 0,86–0,87** (hiện 0,80). Req 10 vi thấp hơn 7a vì (i) R thấp hơn F1 (P ≈ 0,86 kéo F1 lên) và (ii) 7–8 % thao tác bắt được nhưng lệch mép.
2. **Phân rã 885 thao tác (TB 3 seed):** đạt 68,5 %; **dưới ngưỡng 21,7 %** (riêng 0,5–1× ngưỡng 14,2 %); lệch mép 6,0 %; nhầm loại (dòng xoá) 2,9 %; đỉnh ≥ ngưỡng mất dòng 0,9 %.
3. **Trần giải mã + phân loại hoàn hảo** (giữ mọi dòng trên tệp thật ⇒ vu oan y nguyên): **0,815 / 0,781 / 0,751, TB 0,782** — bằng ngưỡng, không lề, 1/3 seed dưới. Thực tế giải mã chỉ lấy được một phần nhỏ trần này (k07: bộ chọn mép +0,002; m05: đổi loại chỉ qua mốc ~1/3).
4. **Hai đòn bẩy 0 GPU khoá trước đều BẠI:** L1 «X cho vi» +0,001 / +0,001 / +0,001; L2 «q2 0,2 %» +0,001 / **−0,011** / +0,002.
5. **Đường duy nhất là tín hiệu.** Mô phỏng tín hiệu độc lập lý tưởng: cần d ≈ 1,7 / 1,8 / 2,2 (TB 3 seed chạm 0,78 ở d ≈ 1,9), tức thành viên mới có **AUC riêng ≈ 0,91, độc lập có điều kiện hoàn toàn** với chồng hiện có, ΔAUC ứng viên gộp ≈ **+0,03**. Họ thật tốt nhất đo được trên chồng đầy đủ tương đương d ≤ 0,5 (M2 BAM 7a +0,002, bag3 Req 10 −0,003) ⇒ có ≤ ~8 % lượng thông tin cần (d² 0,25 / 3,6).
6. **P(Req 10 ghép vi ≥ 0,78) trong khung hiện tại: < 5 %.** Không có job nào của q13 còn trong hàng đợi; không xếp job GPU (không đòn bẩy GPU nào qua bước 0, §6.3).

## 1. Định nghĩa (đúng mã)
- `v6/natural/req_check.contrib`, vòng Req 10 / 11: với mỗi thao tác thật dạng đoạn `e` (tệp không bị Constraint 04), `n10 += 1`; `k10 += any(edge_ok(e, x, typ))` trên các dòng `x` **cùng loại** (`row_type`).
- **Ghép:** `edge_ok` = `max(|x.start − e.start|, |x.end − e.end|) ≤ 0,5 s (+1e-9)` — **cả hai mép**. Mép thao tác ghép là hai mối nối (`detect.joints`: start và end đều là nhãn mối 1). 7a chỉ cần IoU > 0 ⇒ Req 10 ghép ≤ R(7a).
- Dòng là «ghép» khi `level2` bắt đầu `03` và `via != ranh_gioi_xoa`; dòng xoá phủ thao tác ghép không tính (nhầm loại). Tệp ra 04 không có dòng (`live_rows`).
- Req 10 chung trong `req_check` gộp mọi loại; số tách ghép vi là `do_dinh_vi.contrib1011` cột 0/1 trên đúng tập tệp của req_check (`kenh_cap_dai._chi`), như `bao_3_dong` (b).
- Hệ quả hình học (`detect.decode_file`): dòng đơn đỉnh = đỉnh ± 0,25 s ⇒ chỉ đạt khi đoạn ≤ ~0,75 s; đoạn dài phải có **dòng cặp** (hai đỉnh ghép ≤ 5 s, A1 chọn mép, hoặc kênh cặp A2).

## 2. Phân rã mốc trượt (885 thao tác ghép vi (b) / seed)
Nhóm loại trừ nhau, theo thứ tự ưu tiên của `k07 R10.loai`, chia nhỏ phần «lệch». «Dưới ngưỡng» so max cột 0 trong ±0,5 s quanh hai mép với **ngưỡng đơn đỉnh thật dùng cho tệp đó** (f03 − q2 với tệp ≤ 20 s).

| nhóm | s0 | s1 | s2 | TB % | trần sửa riêng nhóm (s0 / s1 / s2) |
|---|---|---|---|---|---|
| **đạt** | 630 | 611 | 577 | 68,5 | |
| lệch: dòng đơn đỉnh, thiếu mép thứ hai | 17 | 17 | 17 | 1,9 | 0,731 / 0,710 / 0,671 |
| lệch: dòng cặp A2 | 1 | 1 | 3 | 0,2 | 0,713 / 0,692 / 0,655 |
| lệch: dòng cặp / A1 sai một mép | 35 | 23 | 19 | 2,9 | 0,751 / 0,716 / 0,673 |
| lệch: một dòng phủ hai thao tác | 8 | 7 | 12 | 1,0 | 0,721 / 0,698 / 0,666 |
| nhầm loại (dòng xoá, không dòng ghép) | 21 | 22 | 33 | 2,9 | 0,736 / 0,715 / 0,689 |
| đỉnh ≥ ngưỡng nhưng mất dòng (trần 2 dòng / 14 s) | 9 | 10 | 4 | 0,9 | 0,722 / 0,702 / 0,656 |
| **dưới ngưỡng 0,5–1×** | **94** | **127** | **156** | **14,2** | **0,818 / 0,834 / 0,828** |
| dưới ngưỡng 0,25–0,5× | 24 | 23 | 23 | 2,6 | 0,739 / 0,716 / 0,678 |
| dưới ngưỡng < 0,25× | 46 | 44 | 41 | 4,9 | 0,764 / 0,740 / 0,698 |

**Trần gộp** (oracle chỉ đổi dòng trên tệp đã sửa ⇒ vu oan (b) giữ 5/4/4):

| sửa hoàn hảo | s0 | s1 | s2 | TB |
|---|---|---|---|---|
| giải mã (mọi «lệch» + mất dòng) | 0,791 | 0,756 | 0,714 | 0,754 |
| giải mã + loại ghép ↔ xoá | **0,815** | **0,781** | **0,751** | **0,782** |
| chỉ tín hiệu (mọi «dưới ngưỡng») | 0,897 | 0,910 | 0,901 | 0,903 |
| tập ứng viên: có đỉnh cột 0 ≥ 0,02 trong 0,5 s ở CẢ HAI mép | 0,928 | 0,932 | 0,925 | 0,928 |

Đọc:
- **Khác seed gần như chỉ ở «dưới ngưỡng 0,5–1×»** (94 → 156): seed nền FT-4v quyết định Req 10 vi, giống q02 cho en (ở en là nhầm loại).
- Tập ứng viên **không** phải nút thắt (khác xoá ở q05: trần O1 0,77): 93 % thao tác có đỉnh gần cả hai mép, 97,5 % có ở ít nhất một mép.
- Nhóm «0,5–1×» nằm **sát ngưỡng**: max mép / ngưỡng trung vị 0,89–0,96, p90 0,99–1,00; 71–74 % có cả hai mép ≥ 0,5×; 51–55 % là đoạn < 0,5 s (một dòng đơn đỉnh là đủ nếu qua ngưỡng). Ở 42 / 49 / 63 thao tác, **cặp tốt nhất của tệp mà A2 xét chính là cặp đúng**, nhưng điểm cặp B dưới ngưỡng cặp (chỉ 1–2 thao tác có điểm cặp ≥ ngưỡng). Nhưng nới ngân sách không ăn được nhóm này: bag2 @ 1 % / 2 % chỉ 0,729 / 0,745 (s0, log `00_0uutien_bag2_bao`), vì đuôi tệp thật dày ngay trên ngưỡng ⇒ đây là **thứ hạng**, không phải ngưỡng.
- «Lệch: dòng cặp / A1 sai một mép» phần lớn là **đoạn rất ngắn (0,1–0,3 s) bị ghép cặp với đỉnh khác cách 1–5 s** (`decode_file` cặp mọi hai đỉnh ghép ≤ 5 s), hoặc đoạn 2–3 s mà A1 lấy mép sai ~2 s. Là bộ chọn mép — k07 đã đóng (+0,002, xáo nhãn không tách).
- «Nhầm loại»: 0 / 1 / 0 thao tác thuộc tệp có xoá thật ⇒ toàn là kênh xoá (X0) lấn mép ghép; 16 / 19 / 32 có đỉnh max(c0, c1) ở cả hai mép (cơ sở của L1).

### 2.1 Phân tầng (Req 10 s0 / s1 / s2; «% trượt» = phần của tổng số trượt, TB seed)
| tầng | n | Req 10 | % trượt |
|---|---|---|---|
| tệp < 8 s / 8–16 s / 16–20 s / > 20 s | 395 / 376 / 105 / 9 | 0,75/0,74/0,69 · 0,69/0,65/0,62 · 0,66/0,66/0,66 · 0,67/0,67/0,44 | 39 / 47 / 13 / 1 |
| đoạn < 0,5 s / 0,5–1 / 1–2 / 2–4 s | 476 / 178 / 174 / 55 | 0,75/0,71/0,67 · 0,75/0,76/0,73 · 0,63/0,62/0,57 · 0,55/0,56/0,53 | 50 / 16 / 24 / 9 |
| fade 0 / 5 / 20 / 30 / 50 ms | 350 / 142 / 224 / 74 / 95 | 0,83/0,81/0,79 · 0,72/0,69/0,66 · 0,68/0,66/0,61 · **0,49/0,50/0,42** · **0,54/0,46/0,40** | 24 / 16 / 28 / 14 / 18 |
| kiểu: thay / chèn / thay_kỹ / chèn_kỹ | 212 / 153 / 121 / 91 | 0,76/0,73/0,71 · 0,77/0,76/0,71 · **0,51/0,50/0,43** · 0,63/0,60/0,54 | 20 / 14 / 22 / 13 |
| kiểu: _vùng (thay / chèn) | 85 / 64 | 0,86/0,85/0,84 · 0,95/0,95/0,97 | 5 / 1 |
| da_ghep_giong / da_ghep_nen / da_hai_cho | 40 / 43 / 76 | 0,45/0,45/0,43 · 0,63/0,65/0,56 · 0,68/0,61/0,55 | 8 / 6 / 11 |
| 1 / 2 thao tác ghép trong tệp | 841 / 44 | 0,72/0,70/0,66 · 0,66/0,57/0,50 | 93 / 7 |

- Lỗ nằm ở **mức kỹ + crossfade ≥ 30 ms + ghép giọng** — đúng chỗ q01 §2 chỉ ra cho 7a. Đây là tín hiệu, không phải giải mã.
- Tệp 2 thao tác (R giao 0,81 nhưng Req 10 0,50–0,66) chỉ 7 % số trượt ⇒ trần ≤ +0,02.
- Tệp > 20 s (không A2) chỉ 9 thao tác: không phải lỗ.

## 3. Hướng đã đóng (đã đọc) — không đề xuất lại
| hướng | nguồn | số |
|---|---|---|
| bộ chọn mép học (P10 + IoU, gc + capP0) | k07 §4 | vi +0,002 / +0,005, xáo nhãn không tách |
| đổi loại xoá → ghép | m05 §4.3 | chỉ 12/42–15/47 qua mốc (dòng xoá ±0,25 s hẹp) |
| kênh cặp học (HGB thay điểm B) | m05 §4.3 | vi −0,011…−0,022 |
| kênh vùng cột 4 (fspl) | m05 §2 | âm |
| nới ngân sách | m05 §1.3, bag2 log | 2 % → 0,745, vu oan ×4–5 |
| bagging seed thành viên | bag2 / bag3 | bag2 +0,009 TB; bag3 0,704/0,692/0,650 = −0,003 so bag2 |
| M1 phổ đa thang (STFT) | q10_sota §9 | bước 0 bại, lãi mất trên chồng có Zipformer + whisper |
| M2 đầu BAM | q10_m2, #214 | 7a vi +0,002 (< +0,005) |
| tăng cường điều kiện A1/A2 | q07, #211 | 7a vi −0,012 |
| thành viên thứ 3 «như Z» | q01 §4 | −0,005…+0,001 7a |
| q02 (Req 10 en) | q02 §2 | W (whisper sang en) + X; với vi, W đã có (A1), X chưa đo ⇒ L1 |

## 4. Đòn bẩy 0 GPU, khoá trước, đo thẳng (cùng seed nền, @ 0,5 %)
Cổng (CONG_DAT_TRUOC.txt): (1) Req 10 ghép vi TB Δ ≥ +0,01, không seed Δ < 0; (2) 7a vi TB ≥ bag2 − 0,002; (3) vu oan (b) ghép tổng ≤ bag2 + 1 (13 → ≤ 14); (4) 7b vi TB ≥ bag2 − 0,01; (5) Req 10 ghép en TB ≥ bag2 − 0,005.

| arm | Req 10 ghép vi s0 / s1 / s2 (Δ) | 7a vi TB | vu oan ghép (b) | 7b vi TB | Req 10 en TB | cổng |
|---|---|---|---|---|---|---|
| bag2 (nền) | 0,7119 / 0,6904 / 0,6520 · TB 0,6848 | 0,8009 | 5 + 4 + 4 = 13 | 0,3707 | 0,7990 | |
| **L1 X cho vi** (cặp A2 trên max(c0, c1) cả vi) | 0,7130 / 0,6915 / 0,6531 (+0,001 ×3) | 0,8009 | 13 | 0,3704 | 0,7990 | (1) ❌ ⇒ **BẠI** |
| **L2 q2 0,2 %** (cả hai ngôn ngữ) | 0,7130 / **0,6791** / 0,6542 (+0,001 / **−0,011** / +0,002) | 0,7994 | 6 + 3 + 4 = 13 | 0,3710 | 0,8020 | (1) ❌ ⇒ **BẠI** |
| L1 + L2 (chỉ báo kèm) | 0,7153 / 0,6802 / 0,6554 | 0,7996 | 13 | 0,3708 | 0,8020 | — |

- L1: nhầm loại có trần +0,024…+0,037 nhưng X chỉ đổi **cặp tốt nhất của tệp** và cặp đó phải qua ngưỡng cặp tính trên tệp thật cũng lấy max(c0, c1) ⇒ ngưỡng lên theo, chỉ cứu 1 thao tác / seed.
- L2: chuyển 0,1 % ngân sách từ đơn đỉnh sang cặp — mất ở đơn đỉnh bằng được ở cặp; đổi dấu theo seed như m05 đã thấy (+0,001 ở s1 trên nền cũ). Không chỉnh tiếp (sẽ là chọn trên nhiễu dev).

## 5. Có đường tới 0,78 không? — chứng minh bằng số
### 5.1 Giải mã / hậu xử lý: không
- Trần giải mã + loại **hoàn hảo** TB 0,782, s2 0,751 (§2). Thực tế bộ chọn mép lấy ~5 % trần của nó (k07), đổi loại ~1/3 (m05), L1/L2 ≤ +0,002 ⇒ kỳ vọng ≤ +0,01 ⇒ TB ≤ 0,70.
- Ngân sách: 2 % chỉ 0,745 (s0) và trái hợp đồng vu oan.

### 5.2 Tín hiệu: cần một thành viên mạnh và độc lập cỡ chưa từng có
Mô phỏng (khoá trước, như q04 §2): mọi đỉnh cột 0 (`a1.dinh`) của tệp vi nhận z ~ N(d·y, 1), y = đỉnh cách mép ghép thật ≤ 0,1 s; logit′ = logit + d·z − d²/2, hai khung kề cùng tỉ lệ; ngưỡng tính lại @ 0,5 % trên tệp thật vi (b) fold khác. Đây là **trần lạc quan**: độc lập có điều kiện hoàn toàn, mạnh đều ở mọi ô (kể cả crossfade 50 ms, mức kỹ).

| d (AUC riêng) | ΔAUC ứng viên gộp (nền 0,949–0,950) | Req 10 ghép vi s0 / s1 / s2 · TB | 7a vi s0 / s1 / s2 | vu oan (b) ghép |
|---|---|---|---|---|
| 0 (bag2) | — | 0,712 / 0,690 / 0,652 · 0,685 | 0,812 / 0,799 / 0,791 | 5 / 4 / 4 |
| 0,5 (0,63) | +0,003…+0,004 | 0,713 / 0,688 / 0,649 · 0,683 | 0,817 / 0,801 / 0,788 | 4 / 3 / 5 |
| 1,0 (0,75) | +0,010…+0,013 | 0,737 / 0,710 / 0,669 · 0,705 | 0,825 / 0,814 / 0,807 | 4 / 3 / 5 |
| 1,5 (0,85) | +0,021…+0,023 | 0,765 / 0,761 / 0,720 · 0,748 | 0,845 / 0,840 / 0,844 | 4 / 5 / 6 |
| **2,0 (0,92)** | **+0,031…+0,033** | 0,789 / 0,807 / 0,764 · **0,786** | 0,869 / 0,868 / 0,868 | 4 / 6 / 4 |
| 2,5 (0,96) | +0,039…+0,041 | 0,825 / 0,831 / 0,812 · 0,823 | 0,890 / 0,882 / 0,893 | 4 / 7 / 4 |

- **Nội suy:** Req 10 vi = 0,78 tại d\* = 1,82 / 1,71 / 2,17 (AUC riêng 0,90 / 0,89 / 0,94); TB chạm 0,78 ở d ≈ 1,9 (AUC riêng ≈ 0,91, ΔAUC gộp ≈ +0,03). Cả 3 seed ≥ 0,78 cần d ≈ 2,2. Lúc đó 7a vi ≈ 0,86–0,87 (khớp §0.1 và hồi quy m05: 7a vi ≈ 0,88).
- **Họ thật trên chồng đầy đủ:** M2 BAM (7a +0,002) và bag3 (Req 10 −0,003) nằm ở d ≈ 0–0,5; Zipformer — thành viên độc lập nhất từng có — có AUC riêng 0,855 nhưng corr 0,57 với vft và 0,38–0,59 với whisper, tức xa «độc lập hoàn toàn». Một thành viên thật phải có AUC riêng **> 0,91** để bù tương quan. Thành viên mạnh nhất hiện có (vft4v) AUC ứng viên 0,92.
- ⇒ Muốn 0,78 cần **một thành viên thứ 4 mạnh ngang FT-4v nhưng độc lập với cả ba** — mức chưa họ nào trong §3 / q10_sota tiến gần (họ tốt nhất ≈ 8 % lượng thông tin cần, tính theo d²).
- Mô phỏng không thêm vu oan đáng kể (≤ +2 / seed) vì ngưỡng tính lại; trần thật còn thấp hơn vì tín hiệu thật yếu đúng ở crossfade / mức kỹ (§2.1).

## 6. Đề xuất (≤ 2) và cổng
### 6.1 Không nhận L1, L2 (đã đo, BẠI)
Không còn đòn bẩy giải mã / hậu xử lý hợp lệ cho Req 10 ghép vi ngoài các hướng đã đóng (§3). Số: §4, §5.1.

### 6.2 Báo P0 / Long: Req 10 ghép vi 0,78 ≡ 7a vi ≈ 0,86–0,87
Không đề xuất hạ chỉ tiêu. Đây là số để trình: với κ ≈ 0,92, Req 10 ghép vi 0,78 đòi R(giao) ≈ 0,85, cao hơn hẳn mức 7a ≥ 0,80 cùng đề xuất; trần giải mã + loại hoàn hảo trên chồng hiện tại là 0,782 TB (0,751 ở s2).

### 6.3 Đòn bẩy GPU duy nhất còn ý nghĩa: thành viên ghép thứ 4, khác nền, có tinh chỉnh, nhắm crossfade ≥ 20 ms / mức kỹ — CHƯA xếp
Chưa có ứng viên cụ thể đáng một ngân sách RTF (S-b đã ≈ 0,048–0,060 theo #215). **Bước 0 đặt trước cho bất kỳ ứng viên nào** (CPU, fold 0, mức ứng viên, đúng định nghĩa `auc_sim.py`: đỉnh `a1.dinh` cột 0 bag2 trên tệp vi (b), y ≤ 0,1 s):
- ΔAUC ứng viên của LR(logit bag2 + z thành viên) ≥ **+0,020** (≈ d 1,5, mức Req 10 vi TB 0,75);
- **và** AUC đuôi (p bag2 ≥ 0,5) ≥ 0,91 (nền 0,84; d 1,5 cho 0,91);
- **và** ở hai tầng fade ≥ 30 ms và *_ky, AUC thành viên ≥ AUC bag2 trên cùng tầng.
Qua bước 0 mới xếp 5 fold GPU; cổng nhận = cổng §4 (CONG_DAT_TRUOC.txt). Theo §5.2, P(qua bước 0) với mọi họ đã biết < 10 %; P(Req 10 vi ≥ 0,78 kể cả khi qua) ≈ 30–40 % (cần ≥ d 1,9).

## 7. Rủi ro / giới hạn
- OOF dev; SE của Req 10 ở n 885 ≈ 0,015, chênh seed 0,06 lớn hơn mọi Δ đòn bẩy.
- Nhóm «dưới ngưỡng» dùng max cột 0 ±0,5 s / ngưỡng đơn đỉnh; không tách ảnh hưởng của A1 (A1 không thêm dòng nên không đổi nhóm này).
- Mô phỏng dùng nhãn ≤ 0,1 s như bảng ứng viên A1/A2; tín hiệu giả không biết về crossfade nên lạc quan.
- Thăm dò không qua `ghep_thu`; L1 / L2 chỉ đổi giải mã trên cùng bound nên khung `wx.do_bound` là đúng thước (đã khớp từng số bag2).
