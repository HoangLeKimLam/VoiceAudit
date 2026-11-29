# q01_7a_vi — 7a ghép vi chặng cuối: 0,758 (STACK) → ≥ 0,80 (11/11/2026, ≈ 22:50)

> Agent q01. Chỉ nghiên cứu + thăm dò CPU, không học, không GPU, không `ghep_thu` / `run_serial`, không sửa tệp có sẵn.
> **Thước:** dựng lại ĐÚNG khung STACK trong bộ nhớ — `F9.Ctx9(gt_p4_<seed>_ns005, drop VSS)` + giải mã học A1 (`kenh_cap_dai.patch_a1`) + A2 ≤ 20 s (`kenh_cap_dai.patch`, q2 0,1 %) — rồi thay cột ghép vi bằng đúng công thức gộp của `a1.gop` / `a2z.gop` (s = logit(vft) + Σ λ·sv·z_m, z theo fold, tệp thật vi không VSS fold khác). 7a / P / R lấy từ `RC.metrics` trên natvi (b), vu oan (b) đếm như `bao_3_dong`.
> **Tái lập:** smoke seed 0 cho STACK 7a **0,760**, vu oan (b) **9/570** — trùng `N1111_M01_A2_CHONG.md` (0,760, 9/570). Mỗi lần chấm ≈ 6 s.
> Mã + số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111b/q01_7a_vi/` (`q01.py` chế độ smoke / A / B / C / D / E, `p0–p2.py` proxy mức ứng viên; `*.out`, `q01_*.json`). Job `00_q01_7a_vi_*` (rc 0 cả 11).
> Mọi số là OOF dev 5 fold theo người nói, @ 0,5 %/kênh, dòng (b), **chưa** qua `ghep_thu` chính thức.

## 0. Kết luận ngắn
1. **Gộp Zipformer-vi (Z, đã học xong 5 fold) với whisper A1 (W0), λ 0,5 / 0,5 đặt trước, trong khung STACK: 7a vi 0,805 / 0,798 / 0,794 (TB 0,799)** so với STACK 0,760 / 0,756 / 0,757. Vu oan (b) 8 / 8 / 8 = 24, so với STACK 26.
   - Δ +0,045 / +0,042 / +0,038. SE bootstrap cụm người 0,008–0,013, P(Δ > 0) = 1,000 cả 3 seed. **15/15 fold dương**; fold 4 gần 0 (+0,001…+0,011).
   - Ở CÙNG số vu oan với STACK, mỗi seed ≤ số của STACK: 0,805 (8 ≤ 9) / 0,798 (8 ≤ 10) / 0,787 (7 ≤ 7). TB **0,797**, Δ **+0,039**.
   - Ngưỡng 0,80 ở **sát mép**: 1/3 seed ≥ 0,80 ở 0,5 %. Chưa có lề.
2. **Phân rã 0,04 còn thiếu (trên STACK).** Phần lớn KHÔNG nằm ở đuôi tệp thật, cũng KHÔNG ở mốc chưa đề cử.
   - Mốc chưa đề cử (không có ứng viên dương nào): 13/885 = **1,5 %**, nên trần chỉ ≤ +0,01 F1.
   - Đuôi tệp thật (mốc thật chỉ cần nới ngưỡng tới 1 %): 24/885 = 2,7 %. Nới tới 2 % thêm 48 nữa, nhưng vu oan ×2,5–4 ⇒ không hợp lệ.
   - **Thứ hạng tín hiệu** (q\* 2–20 %): 169/885 = **19 %**. Đây là thứ Z cứu được.
   - **Precision**: P chỉ 0,88. 76/81 dòng ghép sai nằm trên **tệp đã sửa**, không phải tệp thật nên không tốn ngân sách: gần mối xoá ≈ 18, trên tệp chèn giọng máy (P5) ≈ 25–30, ghép sai chỗ ≈ 12.
3. **Gộp W0 + Z kéo P xuống** (0,879 → 0,849 / 0,869 / 0,895), vì dòng ghép mọc ở mối xoá: 20 → **55** ở seed 0. Vì vậy **7b vi tụt** 0,358 / 0,310 / 0,365 → 0,327 / 0,300 / 0,366 (TB −0,013).
   - Luật «chặn tăng ở đỉnh có cột xoá mạnh hơn» giữ nguyên 7b, nhưng 7a còn 0,802 / 0,792 / 0,790 (−0,004).
   - ⇒ Đòn bẩy rẻ tiếp theo là **phân loại ghép ↔ xoá** của thành viên, không phải thêm ngưỡng.
4. **Thành viên thứ 3 (mô phỏng trong khung STACK + Z).**
   - Muốn thêm ≥ +0,02, nó phải có AUC ứng viên ≥ 0,85 **và gần như độc lập** (corr âm với tổ hợp ≈ 0), hoặc AUC ≈ 0,93 nếu corr 0,43.
   - Một thành viên «như Z» (corr 0,43–0,57, AUC 0,78–0,86) chỉ cho −0,005…+0,001. **Không đáng một ngân sách RTF.**
5. **Không có lãi:**
   - bagging seed whisper W0 + W1 (corr 0,93): +0,012 TB nhưng đổi dấu theo seed;
   - λ W0 0,75;
   - Z một mình (TB 0,767 < W0 + Z);
   - chọn λ_Z 0,75 hậu nghiệm (0,818 / 0,794 / 0,799: lệch theo seed, là thiên lệch chọn).
6. **P(7a vi ≥ 0,80):**
   - trên dev với luật «TB ≥ 0,80 và ≥ 2/3 seed»: **≈ 35 %** cho W0 + Z thuần;
   - **≈ 50–55 %** nếu thêm sửa nhầm loại ghép ↔ xoá (§5 ý 2);
   - trên tập khoá: trừ thêm ~10 điểm (lệch fold 4, n nhỏ).

## 1. Đường 7a theo vu oan, khung STACK (chọn ở CÙNG số vu oan)
Mỗi ô: 7a vi (b) · P / R · vu oan (b) 03. 7b vi trong ngoặc khi khác STACK.

| f03 | nền (vft4v + giải mã A1 + A2) | **STACK** (+ W0 λ 0,5) | W0 λ 0,75 | W0 + W1 (0,5 / 0,5) | **W0 + Z (0,5 / 0,5)** | W0 + Z chặn xoá (w = 5 khung) |
|---|---|---|---|---|---|---|
| **seed 0** 0,3 % | 0,711 · 6 | 0,745 · 6 | 0,745 · 6 | 0,756 · 5 | 0,798 · 7 | 0,795 · 7 |
| 0,4 % | 0,725 · 6 | 0,756 · 8 | 0,762 · 9 | 0,764 · 9 | 0,803 · 8 | 0,800 · 8 |
| **0,5 %** | 0,728 · 6 (P 0,90 / R 0,61) | **0,760 · 9** (0,88 / 0,67) | 0,766 · 11 | 0,768 · 10 | **0,805 · 8** (0,85 / 0,77; 7b 0,327) | 0,802 · 8 (0,87 / 0,74; 7b 0,357) |
| 0,75 % | 0,744 · 9 | 0,774 · 10 | | | 0,805 · 10 | 0,803 · 10 |
| 1 % / 2 % | 0,754 · 15 / 0,757 · 28 | 0,776 · 16 / 0,791 · 24 | | | | |
| **seed 1** 0,3 % | 0,723 · 7 | 0,747 · 5 | 0,743 · 5 | 0,755 · 5 | 0,782 · 5 | 0,777 · 5 |
| 0,4 % | 0,725 · 10 | 0,756 · 8 | 0,750 · 9 | 0,758 · 8 | 0,795 · 7 | 0,788 · 7 |
| **0,5 %** | 0,728 · 10 | **0,756 · 10** (0,88 / 0,66) | 0,754 · 10 | 0,761 · 9 | **0,798 · 8** (0,87 / 0,74; 7b 0,300) | 0,792 · 8 (7b 0,310) |
| 0,75 % | 0,726 · 11 | 0,765 · 12 | | | 0,798 · 10 | 0,795 · 10 |
| 1 % / 2 % | 0,739 · 13 / 0,767 · 21 | 0,772 · 14 / 0,786 · 24 | | | | |
| **seed 2** 0,3 % | 0,673 · 6 | 0,744 · 7 | 0,763 · 6 | 0,777 · 6 | 0,779 · 6 | 0,774 · 6 |
| 0,4 % | 0,702 · 6 | 0,755 · 7 | 0,775 · 6 | 0,782 · 7 | 0,787 · 7 | 0,781 · 7 |
| **0,5 %** | 0,719 · 8 | **0,757 · 7** (0,91 / 0,65) | 0,779 · 7 | 0,784 · 7 | **0,794 · 8** (0,90 / 0,71; 7b 0,366) | 0,790 · 8 (7b 0,364) |
| 0,75 % | 0,744 · 10 | 0,773 · 11 | | | 0,803 · 10 | 0,799 · 10 |
| 1 % / 2 % | 0,756 · 15 / 0,779 · 25 | 0,781 · 15 / 0,802 · 25 | | | | |

**Đọc bảng.**
- **m01 A1 (W0) ở cùng số vu oan** (luật #174 (i), khung A1 + A2):

  | seed | nền | STACK | Δ |
  |---|---|---|---|
  | 0 | 0,728 @ 6 | 0,745 @ 6 | +0,017 |
  | 1 | 0,728 @ 10 | 0,756 @ 10 | +0,028 |
  | 2 | 0,719 @ 8 | 0,757 @ 7 | +0,038 |

  TB **+0,028** (so với +0,045 khi để vu oan tự trôi). ⇒ (i) **ĐẠT** trong khung STACK: 3/3 seed, TB ≥ +0,02. Khoảng 40 % lãi danh nghĩa của A1 là mua bằng vu oan.
- **Nới ngân sách không phải đường đi.** STACK ở 2 % (vu oan ×2,5–3,6) mới được 0,791 / 0,786 / 0,802. W0 + Z ở 0,5 % đã bằng mức đó với vu oan **ít hơn**.
- **W0 + W1** (hai seed whisper, corr dự đoán 0,93):
  - ở cùng vu oan: seed 0 0,764 @ 9 so với 0,760 @ 9; seed 1 0,761 @ 9 so với 0,756 @ 8–10; seed 2 0,784 @ 7 so với 0,757 @ 7;
  - lãi dồn vào seed 2 ⇒ là nhiễu ghép seed, không phải tín hiệu. RTF ×2.
  - **Không đề xuất.**

## 2. Phân rã 0,04 còn thiếu (STACK @ 0,5 %, 885 thao tác ghép vi (b), TB 3 seed)
Mỗi thao tác bị sót: lấy điểm cột ghép lớn nhất trong [đầu − 0,1 s, cuối + 0,1 s], rồi q\* = tỉ lệ tệp thật vi (b) fold khác có max ≥ điểm đó, tức ngân sách cần để vượt.

| nhóm | seed 0 / 1 / 2 | TB % 885 | đòn bẩy |
|---|---|---|---|
| bắt được | 592 / 586 / 574 | 66 % | |
| vượt ngưỡng nhưng không thành dòng ghép (giải mã: trần 2 dòng / 14 s, ghép cặp) | 17 / 21 / 13 | 1,9 % | giải mã, P0 sở hữu |
| q\* ≤ 1 % (**đuôi tệp thật**) | 16 / 20 / 36 | 2,7 % | ngưỡng: ×2 ngân sách |
| 1 % < q\* ≤ 2 % | 50 / 46 / 48 | 5,4 % | ngưỡng ×4 (vu oan 24–28, không hợp lệ) |
| 2 % < q\* ≤ 5 % | 86 / 87 / 99 | 10,1 % | **tín hiệu (thứ hạng)** |
| 5 % < q\* ≤ 20 % | 75 / 88 / 72 | 8,9 % | tín hiệu |
| q\* > 20 % | 49 / 37 / 43 | 4,9 % | trong đó **13 / 12 / 13 không có ứng viên dương = mốc chưa đề cử (1,5 %)** |

- **Theo mức làm mượt**, tỉ lệ bắt TB 3 seed:
  - fade 0 ms: thay 0,79, chèn 0,85;
  - fade 5 ms: 0,65;
  - fade 20 ms: 0,58–0,64;
  - fade 30–50 ms: **0,36–0,58**.
  
  ⇒ Phần sót tập trung ở mối crossfade ≥ 20 ms: 393 / 885 thao tác, bắt 0,36–0,64. Riêng ≥ 30 ms: 169 thao tác, bắt 0,36–0,58.
- **Dòng ghép sai** TB ≈ 81 / seed:
  - tệp thật 5,3 (tốn ngân sách);
  - mối xoá ≤ 0,5 s: 17,7;
  - ghép sai chỗ: 11,7;
  - tệp chèn **giọng máy** (P5) ≤ 2 s từ đoạn máy: 25–30;
  - tệp 02 cục bộ: 4–6.
  
  ⇒ **94 % dòng sai nằm trên tệp đã sửa**, không bị ngân sách vu oan giới hạn.

**Quy ra F1** (P 0,879, R 0,669 → 0,760):
- Giữ P, cần R 0,733, tức **+57 thao tác**. Đuôi ≤ 1 % cộng lỗ giải mã chỉ có ≈ 41. Mốc chưa đề cử ≈ 13.
  - ⇒ Gỡ cả đuôi lẫn mốc chưa đề cử vẫn **chưa đủ**. Phải cứu ở dải q\* 2–20 % (169 thao tác), tức **tín hiệu**.
  - Đúng chỗ Z cứu: dải 2–5 % giảm 86 → 57 ở seed 0.
- Giữ R, cần P 0,995: không thực tế. Nhưng bỏ ≈ 25 dòng trên tệp giọng máy thì P +0,03 ⇒ 7a +0,012…+0,015.
- **Kết luận phân rã:** ≈ 0,03 của khoảng 0,04 là thứ hạng tín hiệu tại mối crossfade; ≈ 0,01 là precision trên tệp sửa. Đuôi tệp thật ≤ 0,01, mốc chưa đề cử ≤ 0,01.

## 3. Gộp nhiều thành viên — số mức ứng viên (vi không VSS, 3 seed nền)
| thành viên | AUC ứng viên | AUC đuôi (vft p ≥ 0,5) | corr logit với vft | corr với W0 (mọi ứng viên / chỉ âm) | corr âm trên tệp thật với vft |
|---|---|---|---|---|---|
| vft4v (nền) | 0,919–0,925 | 0,73–0,75 | 1 | | |
| W0 whisper A1 | 0,844–0,848 | 0,72–0,73 | 0,58–0,60 | 1 | 0,14–0,22 |
| W1 whisper seed 2 | 0,845–0,849 | 0,71–0,74 | 0,60–0,62 | **0,93 / 0,90** | 0,13–0,24 |
| **Z Zipformer-vi** | **0,854–0,857** | **0,78–0,79** | 0,56–0,57 | **0,59 / 0,38** | **0,04–0,06** |

Z là thành viên **độc lập nhất** với cả nền lẫn W0: corr âm trên tệp thật với vft chỉ 0,04–0,06. Nó cũng **mạnh nhất ở vùng đuôi**: AUC 0,79 so với 0,73 của vft. Đây đúng là điều kiện m01 §6 đặt ra (độc lập đuôi + AUC ≈ 0,85), nên lãi lớn hơn mô phỏng trung tâm của m01.

**W0 + Z, @ 0,5 %, khung STACK** (`q01.py E`):

| seed | 7a STACK → W0 + Z | Δ | SE (bootstrap 121 cụm người) | P(Δ > 0) | Δ theo fold 0…4 |
|---|---|---|---|---|---|
| 0 | 0,760 → 0,805 | +0,045 | 0,0125 | 1,00 | +0,049 / +0,065 / +0,058 / +0,052 / +0,001 |
| 1 | 0,756 → 0,798 | +0,042 | 0,0094 | 1,00 | +0,043 / +0,100 / +0,017 / +0,039 / +0,011 |
| 2 | 0,757 → 0,794 | +0,038 | 0,0077 | 1,00 | +0,034 / +0,079 / +0,017 / +0,051 / +0,010 |

- Fold 4 (chứa 8/15 tệp đuôi YouTube, k10) gần như không lãi. Đuôi thật của fold đó **không** bị Z hạ.
- Proxy mức tệp (`p1.out`, fold 0–3, cùng số vu oan, nên lạc quan hơn): TPR @ 6 vu oan +0,05…+0,09 so với STACK. Cùng chiều.
- **λ:** dùng 0,5 / 0,5, đặt trước trong `a2z.py` (LAM = 0,5) trước khi có số.
  - λ_Z 0,75 cho TB 0,804 nhưng lệch dấu theo seed: +0,013 / −0,004 / +0,005.
  - λ_Z 0,25 (proxy) kém hơn.
  - **Không chọn lại λ.** Nếu muốn thì chọn lồng theo fold, chưa làm.

## 4. Mô phỏng thành viên thứ 3 (khung STACK + Z thật, `q01.py B`)
- **Dựng thành viên giả X:** Z bị **hoán vị trong từng nhóm** (fold, nhãn, thật / sửa). Cách này giữ đúng phân bố điểm theo nhãn của Z, nhưng làm lỗi độc lập với mọi thành viên.
- Rồi X = (1 − w)·z(Z hoán vị) + w·z(Z thật) + d·y. Trong đó w chỉnh độ chung với tổ hợp, d chỉnh độ mạnh.
- Gộp vào W0 + Z với λ 0,5.

7a @ 0,5 %, seed 0 / 1 / 2 (nền W0 + Z: 0,805 / 0,798 / 0,794):

| X: AUC ứng viên · corr âm với W0+Z | 7a | Δ TB | vu oan (b) |
|---|---|---|---|
| 0,68–0,70 · 0,01 (độc lập, yếu) | 0,802 / 0,811 / 0,807 | +0,008 | 9 / 8 / 7 |
| **0,84–0,85 · 0,01 (độc lập, mạnh như Z)** | 0,819 / 0,826 / 0,825 | **+0,024** | 9 / 8 / 7 |
| 0,78–0,79 · 0,43 | 0,797 / 0,796 / 0,790 | −0,005 | 7 / 8 / 7 |
| 0,93 · 0,43 | 0,824 / 0,816 / 0,822 | +0,022 | 7 / 8 / 7 |
| 0,86 · 0,57 (= nhân đôi Z) | 0,808 / 0,797 / 0,796 | +0,001 | 8 / 8 / 7 |

**⇒ Thành viên 3 đáng giá khi** (AUC ≥ 0,85, corr âm ≤ 0,1) hoặc (AUC ≥ 0,93, corr ≤ 0,45).
- Thực tế:
  - Z và W0 cùng học trên một bộ sinh, corr âm 0,38;
  - thêm seed cùng kiến trúc cho corr 0,90.
  - ⇒ Một nền thứ ba học cùng dữ liệu dự kiến có corr ≈ 0,4–0,6, cho **0…+0,01**.
- RTF: A1 ≈ 0,020 (đo) + Z ≈ 0,02–0,03 (ước từ encoder cả tệp 0,079 cpu-s/s, m01 P3; q06 đo). Phần thêm P4 còn ≈ 0,01, **không đủ cho thành viên 3**.
- Thăm dò mức tệp (`p2.out`, `p2b.out`) cho cùng thứ tự.

## 5. Đề xuất (xếp hạng)
| # | đề xuất | cơ chế | ước lượng 7a vi @ 0,5 % (TB 3 seed) | P(≥ 0,80, luật TB + ≥ 2/3 seed) | chi phí | khác hướng đã đóng |
|---|---|---|---|---|---|---|
| **1** | **Nhận STACK + Z**: gộp muộn W0 + Z, λ 0,5 / 0,5 đặt trước, cùng giải mã A1 + A2 ≤ 20 s | thành viên khác nền có tinh chỉnh, đuôi độc lập (corr âm tệp thật 0,05) | **0,799** (0,805 / 0,798 / 0,794), vu oan 24 so với 26 | ≈ 35 % | 0 GPU (Z đã học), CPU chấm ≈ 1,5 h; RTF +0,02–0,03 | k10 gộp cùng nền (đóng): Z khác nền, khác kiến trúc |
| **2** | **Sửa nhầm loại ghép ↔ xoá** của thành viên. Học lại đầu W0 / Z 3 lớp (ghép / xoá / nền; nhãn `yx` đã có trong `ung.pkl`), rồi gộp bằng z(p_ghép) − z(p_xoá). Hoặc thêm âm khó tại mối xoá | dòng ghép mọc ở mối xoá: 20 → 55 (seed 0), P −0,03, 7b −0,013 | trần (dòng sai ở mối xoá về mức STACK): 0,818 / 0,802 / 0,801 (TB 0,807), giữ 7b. Luật chặn thô chỉ được 0,795 nên phải học | ≈ 50–55 % | đầu nhỏ trên encoder đã tinh chỉnh: ≈ 0,5 GPU-giờ / thành viên / 5 fold; RTF +0 | mới: chưa có thành viên nào học phân loại tại ứng viên |
| 3 | Z seed 2 (`40_m01_a2z_s1` đang học) gộp trung bình với Z | giảm phương sai thành viên | 0…+0,01 (W1 cho whisper: +0,012, đổi dấu theo seed) | +5 điểm | 0 thêm (đang chạy); RTF ×2 phần Z ⇒ **vượt 0,06** nếu chạy cả hai | S6 / S9 (soup FT-4v) đóng: ở đây là ensemble đầu ra, nhưng RTF cấm |
| 4 | **Câu hỏi P0** (không lách thước): dòng ghép chồng đoạn **giọng máy** (25–30 dòng / seed) — khi kênh P5 bật, `typed` merge đổi loại thành «máy»? | precision | nếu P0 nói có: +0,012…+0,015 | — | 0 | thước do P0 quyết, ghi `lanes/DE_XUAT/` |
| — | thành viên thứ 3 khác nền | | 0…+0,01 (§4) | | 3–5 GPU-giờ + RTF không còn chỗ | **thấp** |
| — | λ chọn lại, W0 + W1, W0 λ 0,75, nới ngân sách | | ≤ 0 ở cùng vu oan, hoặc thiên lệch chọn | | | **không đề xuất** |

## 6. Cổng đặt trước (ghi TRƯỚC khi có số chính thức)
**Đo:**
- `a2z.py gop --ban zipwh` (job `30_m01_a2z_cham` đã có) → `ghep_thu` @ 0,5 %.
- Rồi `python -m experts.P4.n1111.m05_req10.kenh_cap_dai bao --seeds m01_a2z_zipwh_vft4v m01_a2z_zipwh_vft4vs1 m01_a2z_zipwh_vft4vs2` (khung A1 + A2 như STACK).
- Thêm dải f03 0,3 / 0,4 / 0,5 / 0,75 % để so cùng số vu oan.

**Kỳ vọng tái lập** (số trong bộ nhớ của q01): 0,805 / 0,798 / 0,794, vu oan 8 / 8 / 8. Lệch > 0,003 ở bất kỳ seed nào thì dừng, kiểm lại cách gộp.

**Cổng nhận đề xuất 1 «STACK + Z thay STACK»** — ĐỦ cả 6, so đúng seed nền:
1. Ở f03 mà vu oan (b) của STACK + Z ≤ vu oan (b) của STACK @ 0,5 % (9 / 10 / 7): 7a vi > STACK ở **3/3** seed **và** TB Δ ≥ **+0,03**. Bootstrap cụm người Δ − 2SE > 0 ở ≥ 2/3 seed.
2. Dải đuôi 0,2 / 1 / 2 %: TB Δ 7a vi ≥ 0 ở cả ba mức.
3. Vu oan (b) Σ 3 seed ≤ 26; (c) VSS mỗi seed ≤ STACK + 2; en (b1) **bằng y nguyên** (chỉ vi đổi).
4. 7b vi TB không tụt quá **0,015**. Số thăm dò là −0,013, sát cổng: nếu trượt thì nhận đề xuất 2 trước rồi đo lại. Req 10 ghép vi và Req 11 ghép vi TB không giảm.
5. Tệp dài (`p4_tepdai_dev_vi`): vu oan không tăng. T4.5: không nhóm điều kiện vi nào giảm > 0,02 (TB 3 seed).
6. RTF A1 + Z (q06 đo, 1 luồng quy 4 nhân) ≤ 0,05, để còn ≥ 0,01 cho phần khác.

**Báo «7a vi ĐẠT»** chỉ khi TB 3 seed ≥ 0,80 **và** ≥ 2/3 seed ≥ 0,80, ở 0,5 % và vu oan (b) mỗi seed ≤ STACK. Với số thăm dò thì **chưa đạt** (1/3 seed), cần đề xuất 2.

**Cổng đề xuất 2** (học đầu 3 lớp; λ, cách gộp z(p_g) − z(p_x) đặt trước):
- **A-0 fold 0:** AUC ứng viên ghép ≥ 0,84; AUC «ghép vs xoá» tại ứng viên gần mối (≤ 100 ms) ≥ 0,75.
- **Chính thức:** dòng ghép sai ở mối xoá ≤ STACK + 3 mỗi seed; 7b vi TB ≥ STACK − 0,005; 7a vi TB ≥ STACK + Z (đề xuất 1) − 0,002; cộng cổng 1–6 ở trên.

## 7. Rủi ro
- **Sát mép:** TB 0,799; seed 2 0,794. Một tệp đuôi đổi chỗ cũng có thể lật kết quả. Tập khoá chưa dùng có thể lệch ±0,02–0,03 (n ghép vi 885 trên 110 người).
- **Fold 4 không lãi:** đuôi YouTube của fold 4 (k10) vẫn giữ ngưỡng. Nếu tập khoá giống fold 4 thì lãi về ≈ +0,01.
- **7b vi −0,013 và P −0,01…−0,03:** do dòng ghép ở mối xoá. Cổng 4 có thể trượt.
- **Giấy phép Z:** VietASR là Apache-2.0 theo thẻ HF; dữ liệu học có pseudo-label nguồn chưa rõ (m01 §9). P0 cần duyệt.
- **RTF:** A1 + Z ≈ 0,04–0,05, chưa đo Z cửa sổ thật. Nếu > 0,06 thì phải dùng int8 / cắt tầng (q06).
- **Số trong bộ nhớ ≠ ghep_thu:** tái lập STACK khớp tuyệt đối ở seed 0 (0,760, 9/570). «W0 không A2» 0,735 so với 0,734 chính thức (lệch 0,001).

## 8. Kết luận
- **Rất hứa hẹn:** đề xuất 1 (STACK + Z). Lãi +0,04 ở cùng số vu oan, 3/3 seed, 15/15 fold dương, 0 GPU thêm. Đưa 7a vi tới **0,80 ± 0,005**, chưa có lề.
- **Đáng thử ngay sau:** đề xuất 2, sửa nhầm loại ghép ↔ xoá. Rẻ, nhắm đúng lỗ precision lộ ra ở §2–3, và kéo 7b về. Trần +0,008.
- **Thấp:** thành viên thứ 3 (không còn RTF, corr thực tế 0,4–0,6 ⇒ ≤ +0,01); bagging seed; chọn lại λ.
- Phân rã: đuôi tệp thật và mốc chưa đề cử mỗi phần ≤ 0,01. Phần còn lại là thứ hạng tín hiệu tại mối crossfade ≥ 20 ms (≈ 0,03) và precision trên tệp sửa (≈ 0,01).
