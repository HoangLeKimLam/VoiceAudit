# G6 — LoRA w2v-BERT đoạn 6 s cho CỘT GHÉP (C1 của TRANG_THAI_2211 §6), nhắm 10g vi 0,713 → 0,78

Viết 22/11 ~09:45, **TRƯỚC khi học**.

## Vì sao
- 10g vi (ứng viên, 885 thao tác ghép / nền): đạt 71,3 %; **không phát hiện 17,5 %** (z 0,5–1: 9,0 %; không có đỉnh nền z < 0,025: 8,2 %); lệch mép 6,4 %; nhầm loại 2,8 %; mất dòng 2,1 %. Nhóm kỹ tệ nhất: `ghep_thay_ky` đạt 50 %, `ghep_chen_ky` 60 %, `da_ghep_giong` 53 %.
- Cột xoá: đổi LoRA 3 s (tầng 13–18, hs[12] cache) sang 6 s (tầng 7–18, trực tuyến) đưa tỉ lệ bắt của điểm dày một mình vi 0,23 → 0,33, en 0,32 → 0,54 (22/11, `BAO_DAY_TB.md`). Cột ghép chưa từng có LoRA đoạn dài: `bg` vẫn là 3 s tầng 13–18. Đoạn 6 s thấy cả đoạn ghép lẫn hai phía ⇒ đúng thông tin «trong / ngoài đoạn» mà ghép kỹ cần.
- Khác H3 SAL (#362, đóng): H3 đổi NHÃN / loss trên khung 3 s của bg; ở đây đổi ngữ cảnh và số tầng học, nhãn giữ nguyên.

## Học
- Bảng `cache/n1122_g6/tam_g6.pkl` (`experts/P4/n1122/g6/bang.py`): `ssl_ghep/tam.pkl` (31 641: ứng viên cột 0 + mốc ghép thật) + tâm ngẫu nhiên y = 0 của bảng xoá (22 624, như bg) + âm khó B2 (5 386). 59 651 hàng, dương 11 858.
- `ssl_ft8.py hoc --tag _g6` cấu hình W6 (`FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1`), 2 epoch, 1 seed, 5 fold theo người. Không tăng cường kênh (bản đầu; `bg` có tăng cường — G6 là thành viên THÊM, không thay bg).

## Cổng
Bước 1 (dừng sớm, OOF bảng): AUC trên hàng nhóm a vi (bỏ VSS) của G6 ≥ AUC của `bg` trên cùng hàng + 0,01 **hoặc** tương quan Pearson logit với bg ≤ 0,8 (thành viên khác biệt). Trượt cả hai ⇒ dừng.
Bước 2: cách đưa vào cột 0 (thành viên gộp muộn cạnh bg, hoặc cột dày như DAY_TB) sẽ khai trong tệp này **trước khi có bất kỳ số thước cuối nào** của G6.
Cổng natvi (thước cuối, TB 3 nền, so ứng viên): 10g vi ≥ +0,015 **hoặc** 7a vi ≥ +0,01; 7a / 10g / 11g vi và en ≥ −0,005; 7b ≥ −0,01; vu oan ≤ +1 / ngôn ngữ. Bộ thực tế: không ô bắt nào tụt > 2 điểm % và > 1 tệp; vu oan gộp mỗi ngôn ngữ tăng ≤ 1 điểm % và ≤ 3 %; yodas2 vi, ICSI en vu oan không tăng.

## Kết quả bước 1 (22/11 ~18:55, OOF 5 fold, hàng `ssl_ghep/tam.pkl`): **QUA**

| hàng nhóm a | G6 | bg (`oof_ft_bg`) | Pearson |
|---|---|---|---|
| vi bỏ VSS (8 934, dương 2 274) | **0,9703** (từng fold 0,964–0,980) | 0,9550 (0,942–0,968) | 0,840 |
| en (7 895) | 0,9697 | 0,9420 | 0,838 |
| vi VSS | 0,9714 | 0,9604 | 0,807 |

Mục AUC qua (+0,015 ≥ +0,01; G6 hơn bg ở cả 5 fold); mục Pearson trượt (0,84 > 0,8), chỉ cần một trong hai. TB z hai cột cho AUC vi 0,9745 (chỉ để biết, không phải cổng).
Bước tiếp: chấm dày `_g6` trên 9 010 tệp (`9e_20_g6_day`). Cách vào cột 0 sẽ khai ở đây trước khi có số thước cuối.

## Bước 2 — khai 22/11 ~19:15, **TRƯỚC mọi số thước cuối của G6**

Đọc mã: trong cột 0, `bg` vào ĐÚNG như một điểm theo hàng ứng viên (`kh.py fbg`: thành viên «w2b» của `TV.gop` cho vi; `ge.py nat`: W + 0,5·z(bg) tại đỉnh cho en), lấy từ `oof_ft_bg*.npy` trên hàng nhóm a của `ssl_ghep/tam.pkl`. G6 có OOF trên đúng các hàng đó ⇒ không cần điểm dày cho natvi (điểm dày `9e_20` chỉ dùng cho bộ thực tế). Nền s ghép với bg seed s như ứng viên (vft4v ↔ bg, vft4vs1 ↔ bg_s1, vft4vs2 ↔ bg_s2).

Hai bản (không quét gì khác):
- **G6T (thay):** w = logit G6 thay bg ở cả 3 nền (vi và en).
- **G6G (gộp):** w_s = ½ (z(bg_s) + z(G6)), z = (x − trung vị) / (p99 − trung vị) tính trên hàng ứng viên tệp THẬT (vi bỏ VSS / en) theo từng ngôn ngữ, toàn cục, không nhãn (hằng số theo fold vẫn do `hang_so` / `hs_en` tính lại như cũ).

Dựng: `experts/P4/n1122/g6/g6.py nat --ban g6t|g6g` = bản sao logic `kh.fbg` → `ge.nat` → `kh.mep`, chỉ đổi vector w → `oof/fbgme3_<ban>_<s>.pkl`; selftest: với w = bg_s phải tái lập `fbgme3_<s>` (max|Δ| < 1e-3). Cột xoá giữ `h6w6b2m3_<s>`.

Cổng natvi: như mục «Cổng» trên, thêm (đặt trước): chỉ số đạt mục cải thiện phải tăng ở ≥ 2 / 3 nền; 11g vi ≥ −0,005 (biên sát 0,810); Req 4 en không tăng. Chọn: cả hai qua ⇒ bản có 10g vi cao hơn; chênh < 0,005 ⇒ G6T (RTF bằng ứng viên). Qua ⇒ bộ thực tế (cần điểm dày G6 trên tệp của bộ thực tế, job sau).

## Kết quả bước 2 — natvi (22/11 ~20:30, `experts/P4/dem/N1122_G6_TC.md`): **CẢ HAI TRƯỢT** (mục vu oan)

| − ứng viên (TB 3 nền) | G6T | G6G |
|---|---|---|
| 10g vi | **+0,025** (0,713 → 0,738; +0,023 / +0,040 / +0,014) | +0,019 |
| 7a vi | **+0,0125** (0,817 → 0,830) | +0,007 |
| 7a / 10g en | +0,011 / +0,007 | +0,004 / +0,010 |
| 11g vi / en | −0,001 / −0,000 | +0,002 / −0,001 |
| 7b, 10x | không đổi | không đổi |
| vu oan vi vg / v03 (tổng 3 nền) | 9 → 14 / 20 → 25 (**+10**) | 9 → 14 / 20 → 25 (+10) |
| vu oan en vg / v03 | 15 → 16 / 25 → 26 (+2) | +2 |
| Req 4 vi / en (số tệp / nền) | 32 → 33,3 / 570 · 20 → 20,3 / 660 | 33,3 · 20,3 |

Lãi phát hiện đúng hướng và cùng dấu cả 3 nền, nhưng mỗi nền thêm ≈ 1,7 tệp thật vi có dòng ghép (3 → 5 / 570, ngân sách 0,5 % = 2,85 tệp). Cùng cơ chế DM3V: ngưỡng từ tệp thật fold khác không giữ được ngân sách khi đuôi điểm tệp thật dày hơn. Theo luật: ghi lại, không chỉnh cổng; không chạy bộ thực tế (`9e_22` chờ QUA_NAT, sẽ huỷ).
