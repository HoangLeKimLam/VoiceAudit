# N1211 GEM_C — bước 0 PP5 (thác RTF) và PP7 (VoIP) của bản phân tích Gemini (11–12/12)

Cổng: CONTEXT #593 nguyên văn; cách đo khoá trước số ở `lanes/P4/moi_0612/BAO_GEM_C.md` (hai lần sửa cách đo PP7, đều trước số, ghi trong tệp đó).
Mã: `experts/P4/n1211/gem/c/` (`pp5_bound.py`, `h6ft8_gem.py`, `pp5_gz.py`, `pp5_rtf.py`, `pp7.py`, `goi/` = bản chụp `score.py` + `luoi.py` + weights/*.json của gói 11/12 23:20).
Số thô: `experts/P4/cache/n1211_gem_c/` (`gz_*.log`, `rtf_w.log`, `cham_*.log`, `<tag>/`, `pp7/`); bảng thước: `experts/P4/n1211/gem/c/out/chac_<tag>.md`.
Job (rc 0): `9j_c_01_gz`, `02_cham6`, `03_cham28`, `04_rtf_w`, `10_bound_g3`, `11_bound_g1`, `12_bound_gsp`, `13_bound_gsc`, `20_chac`, `30_p7_voip`, `32_p7_cham0`, `33_p7_cham1`, `34_p7_bao`.

## Kết luận

| phần | vế | số | kết quả |
|---|---|---|---|
| PP5 | (b) Goertzel trùng MULCQG | ngưỡng oracle khớp 63 / 79 ứng viên (16 cộng), AUC 0,581 | **KHÔNG TRÙNG** |
| PP5 | (b) Goertzel trùng LEN | vi 26 / 40 (AUC 0,607), en 20 / 40 (AUC 0,300) | **KHÔNG TRÙNG** ⇒ lưới giữ nguyên |
| PP5 | RTF cụm ≥ 6× | 1,228 → 0,803 = **×1,53** (trần nếu bỏ hẳn LoRA xoá: ×2,0) | **TRƯỢT** |
| PP5 | 7b vi lệch ≤ 0,004 | 0,5691 vs 0,5688 (+0,0003) | qua |
| PP5 | tệp 01 +0 | vi 13,3 vs 13,7; en 17,0 vs 17,3 | qua |
| PP5 | tổng | | **TRƯỢT ⇒ ĐÓNG** (ladder side-adapter không làm) |
| PP7 | nền tỉ số giữ vết (vi + en gộp) | thay **1,020** (151 → 154 mốc), xoá **0,796** (54 → 43) | đo xong |
| PP7 | cổng cần | thay ≥ 1,100, xoá ≥ 0,916 | thay ≈ trần (≥ 1 đã có) |
| PP7 | học bất biến | KHÔNG chạy: ước ≈ 13–15 GPU-giờ (LoRA xoá) + ≈ 30 CPU-giờ (đặc trưng ghép trên bản VoIP của tập học) mà vế thay gần như không thể đạt | **DỪNG, hỏi phiên chính** |

## 1. PP5

### 1.1 (a) LoRA-soup
- Kiểm trước (`pp5_bound.py kiem_ck`): 5 fold × 3 seed cùng 205 khoá, cùng hình (96 LoRA hạng 16, đầu 13 tensor), cùng cấu hình học (K 6, DOAN 6, TAM 0,75). |B_1 − B_0| / |B_0| ≈ 1,41 = √2 ⇒ ba seed độc lập (khởi tạo LoRA không chung).
- Cách gộp: LoRA hạng 48 = [A_1; A_2; A_3], [B_1, B_2, B_3] / 3 ⇒ đúng ΔW = TB_s (α/r) B_s A_s. Đầu mỗi seed học từ đầu ⇒ bản = thân soup + TB logit 3 đầu.
- Khung chấm tái lập đúng 3 seed cũ: corr 1,0000, max|Δ| 0,000 cả 3 seed (hàng (a) tam_b2, cây DU).
- Tương quan với TB logit 3 seed (m3), hàng (a): soup 6 s 0,988 · seed 0 0,972 · soup đầu seed 0 0,980 · soup đầu trộn trọng số **0,375** (hỏng, như dự đoán: đầu không chung gốc).

### 1.2 (c) cửa sổ 2,8 s + lọc sớm p85
- Soup 2,8 s (mô hình học ở 6 s): corr với m3 0,896 (đầu seed 0: 0,890).
- Lọc sớm p85 (θ theo fold, từ max-tệp tầng 1 của tệp thật fold khác): giữ 33–37 % đỉnh vi, 37–39 % đỉnh en (theo nền).
- Thời gian 1 đoạn (`pp5_rtf.py`, CPU 4 luồng, máy load 92): 6 s 37,4 s tường, 2,8 s 33,0 s ⇒ tỉ lệ **0,882** (CPU 0,865). Máy rất tải, số tuyệt đối vô nghĩa; tỉ lệ đo cùng tiến trình, xen kẽ. Ngay cả tỉ lệ lý thuyết 2,8 / 6 = 0,47 cũng không cứu được vế RTF (§1.4).

### 1.3 (b) Goertzel 16 kHz (`pp5_gz.py`, hàm Gemini nguyên bản)
- RTF CPU 0,006–0,007 trên tệp vi 302 s (rẻ đúng như Gemini nói).
- Nhưng không mang thông tin lưới: MULCQG 63 / 79 với ngưỡng tốt nhất (= đoán «không cộng» cho mọi ứng viên), AUC 0,58; LEN có / không sự kiện vi 26 / 40, en 20 / 40 (AUC 0,30: ngược chiều). Đỉnh Goertzel cách sự kiện LEN trung vị 1,35 s (vi) / 2,13 s (en).
- Lý do khả dĩ: lưới MDCT 44,1 / 48 kHz đã qua đổi tần số về 16 kHz không còn để lại chu kỳ pha trên sai phân bậc 2 của âm 16 kHz; MULCQG / LEN phải đổi tần số lên lại rồi lượng tử hoá đúng khung mới thấy.
- ⇒ Goertzel là bộ dò mới và yếu; không thay lưới. Không đề nghị qua cổng chất lượng.

### 1.4 Vế RTF (tường, tệp vi 302 s, số N1211_R §1.1)
- Nền bản 1.2.0: bg 0,057 + LoRA xoá 1 seed 0,614 + MULCQG 0,164 + LEN7V 0,393 = **1,228**.
- Ứng viên: 0,057 + 0,614 × 0,882 × 0,35 + 0,557 (lưới giữ) = **0,803** ⇒ **×1,53**.
- Dù tỉ lệ cửa sổ lý thuyết 0,47 thì vẫn ≈ 0,71 ⇒ ×1,7. Bỏ hẳn LoRA xoá: 0,614 ⇒ ×2,0. Lưới (0,557) một mình đã vượt mức cần (≤ 0,205). Cổng ×6 không thể qua khi lưới còn.
- So với 3 seed (LoRA xoá ≈ 1,84): soup cho ×3 riêng phần LoRA xoá, nhưng gói đã bỏ seed 1–2 từ 05/12 nên phần này không còn là lãi so với bản đang nộp.

### 1.5 Thước cuối (TB 3 nền, A1R học lại, LEN7V-R1 / LEN2)

Đối chứng `g3` (m3 đi lại cả chuỗi của tôi) trùng nền chac.json tới 4 chữ số ở mọi chỉ tiêu vi (7a 0,8301, 7b 0,5688, 10P4 0,6609) ⇒ chuỗi đúng.

| tag | bản | vi 7a | vi 7b | vi 10P4 | vi 11P4 | en 7a | en 7b | en 10P4 | en 11P4 | tệp thật vi / en |
|---|---|---|---|---|---|---|---|---|---|---|
| nền (m3) | TB logit 3 seed, 6 s | 0,8301 | 0,5688 | 0,6609 | 0,8273 | 0,8807 | 0,7094 | 0,8152 | 0,8692 | 13,7 / 17,3 |
| g1 | 1 seed (như gói) | 0,8293 | 0,5681 | 0,6628 | 0,8284 | 0,8803 | 0,7030 | 0,8122 | 0,8681 | 14,0 / 17,3 |
| gsp | soup 6 s (báo kèm) | 0,8295 | 0,5706 | 0,6631 | 0,8273 | 0,8799 | 0,7006 | 0,8098 | 0,8675 | 13,7 / 17,3 |
| **gsc** | **soup 2,8 s + lọc p85 (ứng viên)** | 0,8302 | **0,5691** | 0,6635 | 0,8260 | 0,8796 | **0,6932** | 0,8193 | 0,8690 | **13,3 / 17,0** |

- Vế 7b vi và tệp 01 qua. Nhưng **en 7b tụt −0,0162** (không phải vế cổng #593, ghi để phiên chính biết: soup + 2,8 s làm hỏng en).
- Soup không hơn 1 seed rõ ràng: vi 7b +0,0025 so g1 (trong nhiễu), en 7b −0,0024. Không đề nghị thay 1 seed bằng soup.

## 2. PP7 — nền

### 2.1 Cách đo (BAO_GEM_C.md, kể cả 2 lần sửa trước số)
- 458 tệp OOF (`pp7/ds.json`): mỗi ngôn ngữ 50 thay (`ghep_thay*`, mốc ghép), 50 xoá (`xoa_loi*`), 150 thật (en chỉ có 108) để đặt τ; 50 thật đầu có thêm bản VoIP. natvi không VSS, cfg goc, không host chỉ chấm.
- T_VoIP = `simulate_voip_chain_numpy` của Gemini (HPF 100 Hz → cổng lặng + CNG → PLC 2 % → libopus voip 14 kbps). Máy không có bộ mã AMR-WB. Opus trả thêm 69 mẫu ở đầu ⇒ cắt; kiểm xcorr 40 tệp: trễ 0.
- Hệ thống = bản chụp gói 1.2.0 (`bo = mep, w6_1, w4, g6`), `score_file(fold người nói)`, LoRA trên GPU fp16 (như OOF).
- **fuse1 của P0 = OOF bản SẠCH cho cả hai bản**: FT-2 theo fold của P0 đã xoá 18/11, không tái lập được P0 cho âm VoIP. ⇒ tỉ số là CẬN TRÊN của hệ thống.
- τ (ngôn ngữ, cột) = phân vị 98 % max-tệp của tệp thật SẠCH cùng đường chấm. OOF gói (30/11, chưa lưới) lệch thang: |Δ max-tệp| p90 0,17 (ghép) / 0,42 (xoá).

### 2.2 Số (`pp7/bao.md`)

| lg | loại | mốc | τ | bắt sạch | bắt VoIP | tỉ số |
|---|---|---|---|---|---|---|
| vi | thay | 100 | 0,994 | 64 (0,64) | 71 (0,71) | 1,109 |
| vi | xoá | 50 | 0,981 | 20 (0,40) | 9 (0,18) | 0,450 |
| en | thay | 100 | 0,854 | 87 (0,87) | 83 (0,83) | 0,954 |
| en | xoá | 50 | 0,982 | 34 (0,68) | 34 (0,68) | 1,000 |
| vi + en | thay | 200 | | 151 | 154 | **1,020** |
| vi + en | xoá | 100 | | 54 | 43 | **0,796** |

Tệp thật bị báo (50 / ngôn ngữ, ghép / xoá): vi sạch 2 / 1, VoIP 1 / 0; en sạch 2 / 2, VoIP 1 / 2.

### 2.3 Đọc số
- Chuỗi mô phỏng nhẹ hơn kênh app thật nhiều: thay giữ ≥ 1 (vi còn bắt NHIỀU hơn qua VoIP: 64 → 71), xoá en giữ 1,00. Chỉ xoá vi tụt (0,45), gần vùng #430 đo trên bộ điều kiện thật (xoá app vi ×0,17–0,33). Cận trên do P0 giữ sạch góp phần.
- Mẫu nhỏ: 50 mốc xoá / ngôn ngữ ⇒ SE tỉ số xoá vi ≈ ±0,15.
- Cổng thay +0,08 nghĩa là bắt qua VoIP phải hơn bản sạch 10 %. Mục tiêu bất biến chỉ kéo tỉ số về 1, nên vế này gần như không thể đạt trên chuỗi này. Vế xoá (0,796 → ≥ 0,916) có thể đạt về số học (chỉ dựa vào xoá vi).

### 2.4 Ước chi phí học (chưa chạy)
- LoRA xoá W6B2 + mất mát nhất quán + mẫu âm PLC (theo PHAN_TICH): 1 seed × 5 fold × 1 500 bước, mỗi bước 2 lượt (sạch + VoIP). Học tiếp 600 bước ≈ 30 phút (job Y) ⇒ ≈ 2,5 giờ / fold ⇒ **≈ 12,5 GPU-giờ**. Thêm chấm lại hàng (a) + thước ≈ 0,5 GPU-giờ, chấm lại 458 tệp × 2 ≈ 3,5 giờ (CPU nặng, GPU nhẹ).
- Phía thay (8 đặc trưng hữu thanh vào bộ HGB ghép): cần đặc trưng verify trên bản VoIP của ~9 000 tệp học ⇒ `dau_khung` CPU int8 ≈ 30 CPU-giờ; fuse1 P0 của bản VoIP lại không tái lập được.
- Tổng GPU ≈ 13–15 giờ (< 20) nhưng vế thay gần như không thể qua ⇒ cổng #593 (cần CẢ thay lẫn xoá) gần chắc trượt. **Dừng ở nền, chờ phiên chính quyết**: (i) đóng PP7, hoặc (ii) chỉ làm phía xoá như thí nghiệm (không thể qua #593 nguyên văn), hoặc (iii) đổi cổng.

## 3. Việc dang dở / tệp mới
- Không còn job nào trong hàng. Không đụng gói `p4_ghep_xoa_v1`, không sinh OOF / bound vào kho gốc ngoài cache `n1211_gem_c/` và oof cây DU (`h6w6b2m3{g3,g1,gsp,gsc}[mulcqg]_<s>`, bound `gt_p4_w6b2m3mulcqg_{g3,g1,gsp,gsc}_<s>_ns005`), cột `cache/n1118_vong/ft8/oof_ft_w6b2{gsp,g28}{,_h0,_hm,_seed*}.npy` trong cây DU.
