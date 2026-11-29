# m06_vuoan: ngân sách vu oan 0,5 %/kênh và phần P4 của Req 4 (11/11/2026)

Khoá m06, đợt n1111. Chỉ nghiên cứu + thăm dò CPU trên OOF có sẵn: không học, không GPU, không chạy `ghep_thu`. Không đọc thư mục cấm, không dùng `p4_suatay_claude`.

**OOF dùng:**
- `.tmp_v6/cache/boundary_oof_gt_p4_vft4v{,s1,s2}_ns004.pkl`: cột ghép / xoá của vft4v, 3 seed, do `ghep_thu` tạo; đầu cả tệp dùng `heads2_h2`.
- Đường chấm giống `ghep_thu` / `bao_3_dong`: `Ctx9.records` với f03 = q, freg 0,005, fh 0,0025.

**Tái tạo:** seed 0 @ 0,4 %:
- vi (a) 38/924 = 4,11 %; vi (b) 6/570, 7a 0,698, 7b 0,347; en 8/660, 7a 0,853, 7b 0,368.
- Khớp `ghep_thu_p4_vft4v_ns004.md` và bảng BRIEF §1.

**Mã thăm dò:** `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/m06_vuoan/`
- `dump.py`, `phan_ra.py`, `sim.py`, `dinh.py`, `eval_thr.py`;
- job `experts/P4/dem/hang/cho/00_m06_vuoan_thr.job` → `eval_thr.out`.

---

## 1. Chẩn đoán: vì sao đo > 0,5 % mỗi kênh dù ngưỡng đặt ở 0,5 %

Ngưỡng hiện hành (`fuse9.Ctx9.th`): `np.quantile(max tệp thật cùng ngôn ngữ ở 4 fold khác, 1 − q)`. Số «vu oan dòng 03» là tệp thật (không K1-04) có ≥ 1 dòng ghép **hoặc** xoá.

Phần vượt đến từ bốn nguồn, xếp theo độ lớn trên dòng (b) / en:

### 1.1 Lệch hạng của phân vị: +0,2…+0,3 điểm mỗi kênh, kể cả khi dữ liệu hoàn toàn hoán đổi được

`np.quantile` (nội suy tuyến tính) với n_other tệp đặt ngưỡng ở hạng **1 + q(n_other − 1)** tính từ đỉnh. Mức vu oan kỳ vọng của một tệp mới (lý thuyết conformal) là **hạng / (n_other + 1)**. Muốn vu oan kỳ vọng ≤ q thì hạng phải là **q(n_other + 1)**. Cách hiện tại thừa đúng **một bậc thống kê thứ tự**, tức +1/(n+1) ≈ +0,2 điểm mỗi kênh ở n ≈ 430–560.

| bộ | n_other theo fold | hạng hiện hành @ 0,5 % | hạng conformal @ 0,5 % | kỳ vọng / kênh, hiện hành @ 0,4 % · @ 0,5 % |
|---|---|---|---|---|
| vi (b) | 431 / 518 / 440 / 499 / 436 | 3,15–3,58 | 2,16–2,60 | **0,62 % · 0,72 %** |
| en | 531 / 558 / 546 / 526 / 555 | 3,62–3,79 | 2,64–2,79 | **0,58 % · 0,68 %** |
| vi (a) | 434 (fold 0) · 794–873 | 3,17 · 4,96–5,36 | 2,18 · 3,98–4,37 | 0,58 % · 0,68 % |

**Mô phỏng khớp giải tích** (`sim.py`, điểm max thô, 200 lần chia fold ngẫu nhiên **theo tệp**, seed 0 @ 0,4 %):
- vi (b): ghép 0,68 %, xoá 0,66 %, hợp 1,34 % (p10–p90 1,05–1,58).
- en: 0,62 / 0,62 / 1,24 %.
- @ 0,5 %: vi (b) 0,72 / 0,73 / 1,45 %; en 0,73 / 0,76 / 1,49 %.
- Kết quả: **P(mỗi kênh ≤ 0,5 %) = 0,00–0,17** ngay cả khi không có cụm người hay nguồn nào.

⇒ Với cách tính hiện tại, «ngưỡng 0,5 %» **không bao giờ** cho vu oan đo được ≤ 0,5 %/kênh trên kỳ vọng.

### 1.2 Số báo là HỢP hai kênh: ×2

Tập tệp bị báo qua ghép và qua xoá **gần như rời nhau** ở cả 3 seed: vi (b) 3 + 3 = 6, en 5 + 3 = 8, vi (a) 9 + 30 = 38 (1 tệp trùng).

Vì vậy số «dòng 03» ≈ tổng hai kênh. Ngân sách CHUNG §3.1 là **mỗi kênh**, còn «≤ 1 % cộng 2 kênh» là thước P4 tự đặt (#68, #150 mục 3).

### 1.3 Cụm theo người / nguồn trong fold: lớn nhất ở vi (a), vừa ở en, ≈ 0 ở vi (b)

**vi (a), VSS:**
- 358 tệp thật, chỉ 2 «người», **355 ở fold 0**.
- Ngưỡng fold 0 tính từ fold 1–4, gần như không có VSS: ghép 0,898, xoá 0,839.
- Ngưỡng fold 1–4 bị VSS đẩy lên 0,970 / 0,995.
- Kết quả seed 0: **38/38 vu oan nằm ở fold 0, 37 tệp là VSS** (VSS 10,5 %); seed 1 / 2: 33/34 và 31/32.
- Mô phỏng xáo **người**: hợp 4,30 % (p10–p90 3,90–4,77) so với 1,08 % khi xáo **tệp**. Toàn bộ phần thừa của (a) là một người dẫn chương trình.
- Đây là chuyện đã biết (`DE_XUAT/2210`, `0811`): dòng (a) không sửa được bằng ngưỡng.

**en, fold 4:**
- Fold 4 chứa 4/5 tệp thật có điểm ghép cao nhất: voxp:96709 0,846; 3 tệp EDACC fold 4 0,75 / 0,65 / 0,59.
- Vì vậy ngưỡng ghép **fold 4 = 0,278**, trong khi fold 0–3 là 0,638–0,642.
- Seed 0: **7/8 vu oan en ở fold 4** (5 ghép). Seed 2: 9/12 ở fold 4.
- Lần chia crc32 hiện tại rơi vào phía xấu. Hợp en đo được 1,21 / 1,21 / 1,82 % (seed 0 / 1 / 2), so với kỳ vọng khi xáo người 1,18–1,24 % @ 0,4 %.

**vi (b):**
- Không có cụm: xáo người 1,27–1,33 % ≈ xáo tệp 1,30–1,34 % ≈ đo được 1,05–1,40 %.
- 6–8 tệp bị báo trải trên 6–7 người, 4–5 fold.

### 1.4 Mẫu số loại K1-04: không đáng kể

- 15 tệp vi / 19 tệp en bị loại khỏi mẫu số nhưng vẫn có trong tập đặt ngưỡng.
- Ảnh hưởng < 0,05 điểm.

### 1.5 Phân rã đầy đủ (OOF, @ 0,4 %; ghép / xoá / hợp, số tệp)

| seed | vi (a), n 924 | vi (b), n 570 | en, n 660 | en thô AMI, n 53 |
|---|---|---|---|---|
| 0 | 9 / 30 / 38 (4,1 %) | 3 / 3 / 6 (1,05 %) | 5 / 3 / 8 (1,21 %) | 0 |
| 1 | 9 / 25 / 34 (3,7 %) | 4 / 4 / 8 (1,40 %) | 5 / 3 / 8 (1,21 %) | 0 |
| 2 | 5 / 27 / 32 (3,5 %) | 5 / 3 / 8 (1,40 %) | 10 / 3 / 12 (1,82 %) | 0 |

**Theo nguồn** (vu oan / tệp, seed 0 · 1 · 2):
- vi (b): celeb 4 · 4 · 3 / 266; vox 1 · 2 · 3 / 111; vsasv 1 · 2 · 2 / 193.
- en: edacc 4 · 6 · 9 / 192; voxp 4 · 2 · 3 / 415; ami 0 / 53.
- vi (a): VSS 37 · 33 · 31 / 354.

**Loại đỉnh** (`dinh.py`):
- Mọi tệp bị báo chỉ có **1 dòng**; chỉ 1–2 tệp / bộ có ≥ 2 dòng.
- Gần như không đỉnh nào sát mép tệp: 0–4 dòng có tâm cách mép < 1 s.
- Đỉnh rất cao: chiều cao trung vị 0,90–0,97 vi, 0,78–0,90 en.
- Độ dài tệp bị báo ≈ độ dài trung bình ở vi (b) (7,8–8,6 s so với 8,6 s); dài hơn ở VSS và en seed 1 / 2 (11–12 s so với 9,6–9,8 s).
- vi (a) chủ yếu **xoá** (25–30/32–38). vi (b) chia đều hai kênh. en chủ yếu **ghép** (EDACC).

⇒ Vu oan còn lại là **đỉnh đơn, cao, giữa tệp**: đúng hình dạng một mối nối. Luật kiểu «nhiều đỉnh / sát mép / tệp dài» không cắt được (khớp k08).

**Wilson 95 %:**
- vi (b) 6/570: 0,48–2,27 %.
- en 8/660: 0,62–2,37 %.
- en thô 0/53: 0–6,8 %.
- Với n này, «≤ 0,5 %/kênh» chỉ phân biệt được khi số đếm mỗi kênh ≤ 2–3 tệp.

### 1.6 Phần P4 trong Req 4 (≤ 3 % hệ thống)

`ghep_thu_p4_vft4v_ns004.md`:
- Req 4 vi (a) 7,1 %, trong đó dòng 03 = 4,1 %. Phần còn lại chủ yếu `02_nen_cuc_bo` 2,1 % (P3).
- Req 4 en 3,2 %, trong đó dòng 03 = 1,2 %.
- Theo thước đã duyệt (vi (b), en thô), phần P4 là 1,05–1,40 % vi và 0/53 en. Ở dòng (a), P4 chiếm > ½ Req 4 vi, và phần đó là VSS.

---


### 1.7 Sàn vu oan theo fold: không q nào chạm tới

Đếm tệp thật có điểm max **vượt cả max của mọi fold khác** (= vu oan khi q → 0), ghép / xoá, seed 0 · 1 · 2:

| bộ | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| vi (b) | 1 / 1 | 2 / 1 | 1 / 1 |
| en | **3** / 1 | **3** / 1 | 1 / 1 |
| vi (a) | 5 / 14 | 8 / 10 | 5 / 18 |

- Kỳ vọng khi hoán đổi được ≈ 1 tệp / kênh.
- en ghép 3 tệp là dấu cụm: EDACC / voxp fold 4.
- Vì thế ghép en ở q = 0,2 % vẫn còn 0,86 % (§5).

---

## 2. Ý tưởng (xếp hạng sau thăm dò)

1. **Bỏ điểm vận hành tự chọn 0,4 %, về q = 0,5 % chính thức (cách tính hiện hành). Rất hứa hẹn, 0 chi phí.**
   - 3 seed cho vi (b) **cùng số tệp vu oan từng kênh** ở 0,4 % và 0,5 %.
   - 7a vi +0,013, 7b vi +0,020, 7b en +0,026.
   - Điểm 0,4 % (#68) được chọn trên t5 / verify_v1. Với vft4v nó không mua được vu oan nào trên vi (b).
2. **Phân vị conformal, hạng q(n+1), cho mọi kênh: quyết định thước của P0.** Làm «0,5 %» đúng nghĩa trên kỳ vọng.
   - Số học ≡ cách tính hiện hành ở q ≈ 0,3 %; tốn 7a vi −0,031, 7b −0,044 so với Ý 1.
   - Áp chung mọi lane thì thứ hạng giữa các lane không đổi.
   - Không mở hướng phát hiện mới. Là sửa thước, không phải cải tiến.
3. **Ngân sách kiểm theo kênh, trung bình ≥ 3 seed + CI** (P0). Bỏ «≤ 1 % hợp» tự đặt. Không tăng điểm; tránh chọn theo nhiễu ±2 tệp.
4. **Thấp / bác:**
   - **Biên cụm người (bootstrap UCB80): BÁC.** Vu oan giảm nhưng 7a vi −0,07, 7b −0,09 so với Ý 1 (§5).
   - **Âm cứng P2:** chưa có bộ (`experts/P2/` không tồn tại trên máy); E6b và k10 null.
   - **Hiệu chuẩn theo nguồn:** nguồn không có lúc chạy thật. Theo meta K1 đã đóng (S1).
   - **Luật hình dạng đỉnh:** vu oan còn lại là đỉnh đơn, cao, giữa tệp (§1.5), không có gì để cắt.

## 3. Cơ chế

**Ý 1:**
- Ở n_other ≈ 430–520 (vi (b)), hạng hiện hành là 2,7–3,1 @ 0,4 % và 3,2–3,6 @ 0,5 %.
- Bậc 3 và bậc 4 từ đỉnh của tệp thật fold khác thường nằm dưới mọi tệp đuôi của fold đang chấm, nên tập tệp bị báo không đổi. Trong khi đó, tệp sửa có đỉnh nằm giữa hai bậc ấy được bắt thêm.
- Vu oan là hàm bậc thang của q với bước 1/(n+1) ≈ 0,2 điểm, còn 7a / 7b tăng mượt.

**Ý 2:**
- Với n điểm hoán đổi được và ngưỡng = bậc k từ đỉnh, P(tệp mới vượt) = k/(n+1).
- Hiện k = 1 + q(n−1), nên vu oan = q + (1−q)/(n+1). Đặt k = q(n+1) thì vu oan = q.
- `export_thresholds` (sản phẩm, n ≈ 570–900) lệch cùng chiều: +0,11–0,17 điểm / kênh.

**Ý bác (bootstrap người):**
- Bootstrap tăng ngưỡng ở **mọi** fold vì phương sai của bậc đỉnh luôn lớn ở n ≈ 450.
- Nó không nhắm vào fold đang giữ đuôi, nên trả giá phát hiện toàn cục để chặn vài tệp.

## 4. Bằng chứng

**Tài liệu:**
- Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, arXiv:2107.07511 (2021–2023).
  - Phân vị ⌈(n+1)(1−α)⌉/n cho bảo đảm hữu hạn mẫu P(vượt) ≤ α.
  - Phương pháp thống kê; không có vấn đề giấy phép.
- Dunn, Wasserman, Ramdas, *Distribution-Free Prediction Sets for Two-Layer Hierarchical Models*, JASA 118 (2023) 2491–2502, arXiv:1809.07441.
- Lee, Barber, Willett, *Distribution-free inference with hierarchical data*, 2023, [arXiv:2306.06342](https://arxiv.org/abs/2306.06342).
- Cả hai bài cho thấy: khi dữ liệu nhiều quan sát / nhóm, phân vị gộp mức quan sát không giữ mức danh nghĩa cho **nhóm mới**. Bảo đảm chỉ còn ở cấp nhóm (người). Đây là khung lý thuyết cho §1.3.

**Thăm dò (của tôi, OOF, chỉ đọc):**
- §1: giải tích + `sim.py`, 200 lần chia ngẫu nhiên × 3 seed.
- §5: `eval_thr.py`, job `00_m06_vuoan_thr` (09:29–09:37, rc 0). Chỉ đổi ngưỡng kênh ghép / xoá (khoá `b*` của `Ctx9.th`); 02 / đầu cả tệp giữ ngansach3.
- Mỗi số tái tạo `ghep_thu` ở cur 0,4 %: 0,698 / 0,347, 0,853 / 0,368.

## 5. Kết quả thăm dò (vft4v, 3 seed; OOF 5 fold người; vu oan tính theo dòng 03)

**Trung bình 3 seed.** Vu oan vi (b) trên 570 tệp, en trên 660 tệp; định dạng ghép / xoá / hợp, %.

| cách tính · q | 7a vi (b) | 7b vi (b) | vu oan vi (b) | vu oan vi (a) hợp | 7a en | 7b en | vu oan en |
|---|---|---|---|---|---|---|---|
| cur 0,2 % | 0,644 | 0,280 | 0,47 / 0,35 / 0,82 | 2,99 | 0,820 | 0,391 | 0,86 / 0,40 / 1,26 |
| cur 0,3 % | 0,668 | 0,301 | 0,58 / 0,41 / 0,99 | 3,35 | 0,831 | 0,412 | 0,86 / 0,45 / 1,31 |
| **cur 0,4 % (đang báo)** | 0,684 | 0,323 | 0,70 / 0,58 / 1,29 | 3,75 | 0,842 | 0,427 | 0,96 / 0,45 / 1,41 |
| **cur 0,5 % (chính thức) = Ý 1** | **0,697** | **0,343** | **0,70 / 0,58 / 1,29** | 4,26 | **0,850** | **0,453** | 1,01 / 0,61 / 1,62 |
| conf 0,4 % | 0,643 | 0,270 | 0,47 / 0,35 / 0,82 | 2,92 | 0,821 | 0,395 | 0,86 / 0,45 / 1,31 |
| **conf 0,5 % = Ý 2** | 0,666 | 0,299 | 0,58 / 0,41 / 0,99 | 3,32 | 0,831 | 0,414 | 0,91 / 0,45 / 1,36 |
| conf 0,6 % | 0,682 | 0,319 | 0,70 / 0,58 / 1,29 | 3,68 | 0,844 | 0,434 | 0,96 / 0,45 / 1,41 |
| boot 0,5 % (bác) | 0,629 | 0,249 | 0,47 / 0,23 / 0,70 | 2,42 | 0,816 | 0,379 | 0,81 / 0,35 / 1,16 |

**Theo seed** (7a vi (b) / 7b vi (b) / tệp vu oan ghép + xoá vi (b) // 7a en / 7b en / ghép + xoá en):

| seed | cur 0,4 % | cur 0,5 % | conf 0,5 % |
|---|---|---|---|
| 0 | 0,698 / 0,347 / 3+3 // 0,853 / 0,368 / 5+3 | 0,706 / 0,356 / 3+3 // 0,854 / 0,383 / 6+4 | 0,691 / 0,338 / 3+2 // 0,849 / 0,359 / 6+3 |
| 1 | 0,698 / 0,285 / 4+4 // 0,836 / 0,455 / 5+3 | 0,701 / 0,310 / 4+4 // 0,855 / 0,467 / 5+3 | 0,692 / 0,239 / 4+2 // 0,817 / 0,439 / 5+3 |
| 2 | 0,655 / 0,336 / 5+3 // 0,836 / 0,458 / 9+3 | 0,684 / 0,364 / 5+3 // 0,841 / 0,508 / 9+5 | 0,615 / 0,320 / 3+3 // 0,828 / 0,444 / 7+3 |

**Đọc bảng:**
- **Ý 1, cur 0,4 → 0,5 %:**
  - vi (b): vu oan **giống hệt từng seed** (3+3, 4+4, 5+3); 7a +0,008 / +0,003 / +0,029; 7b +0,009 / +0,025 / +0,028. Cả 3 seed đều dương.
  - en: 7a +0,001 / +0,019 / +0,005; 7b +0,015 / +0,012 / +0,050; vu oan +2 / 0 / +2 tệp (thô AMI 0/53 ở mọi cấu hình).
  - vi (a): +0,5 điểm (VSS).
  - **Đây là cách duy nhất trong bảng tăng 7a / 7b mà không tăng vu oan vi (b).**
- **conf 0,5 % ≡ cur 0,3 %** (trùng từng chữ số ở seed 0). Ý 2 là định nghĩa lại thước, giá −0,031 7a vi so với Ý 1.
- **Không cấu hình ngưỡng nào đưa ghép en ≤ 0,5 %:** ngay cur 0,2 % vẫn 0,86 %, vì sàn §1.7. Muốn ghép en ≤ 0,5 % phải theo thước (b1) (en thô 0/53) hoặc sửa mô hình trên EDACC; E6b đã thử, null.
- **Ghép vi (b) ở mọi q ≥ 0,4 %** là 0,70 %: 4 tệp, celeb / vox / vsasv, 6–7 người khác nhau. Xuống ≤ 0,5 % cần cur ≤ 0,2 %, mất 7a −0,053.

## 6. Khác gì các hướng đã đóng

- **«Siết ngưỡng (chỉ đổi điểm vận hành)», 0911 §4, `NGANSACH_CHAT.md`:** Ý 1 đi chiều ngược lại, **nới về** đúng điểm chính thức. Bằng chứng mới: 3 seed vft4v cho vu oan vi (b) không đổi giữa 0,4 và 0,5 %.
- **S1 hiệu chuẩn theo tầng meta K1:** không dùng meta.
- **EVT:** Ý 2 là phi tham số; chỉ đổi chỉ số bậc, không ngoại suy đuôi.
- **k10 «bỏ N tệp đuôi khỏi ngưỡng»:** đó là chẩn đoán trần; ở đây không bỏ tệp nào.

## 7. Cách làm trong khung P4

**Ý 1:**
- `ghep_thu --f03 0.005 --freg 0.005 --fh 0.0025` cho vft4v / s1 / s2. Chính là job `25_chinhthuc_ns005` đang chạy, không cần thêm gì.
- Rồi báo 7a / 7b ở 0,5 % làm số chính thay cho 0,4 %. RTF +0, 0 GPU-giờ.

**Ý 2:**
- Sửa một hàm thuần: hạng q(n+1), nội suy giữa hai bậc kề.
- Ở `Ctx9.th` cho mọi khoá; nếu P0 duyệt thì cả `export_thresholds`.
- Có test hàm thuần: với n = 99, q = 0,02, hạng = 2 ⇒ ngưỡng = bậc 2 từ đỉnh.
- Mọi lane chấm lại baseline một lần. 0 GPU.

## 8. Cổng đo đặt trước

**Ý 1 thành khi đủ ba điều,** đối chiếu khi `CHINH_THUC_NS005.md` ra (thăm dò của tôi đã cho «thành» trên OOF):
1. Vu oan vi (b) mỗi kênh, trung bình 3 seed, ở 0,5 % ≤ ở 0,4 % + 0,5 tệp.
2. Vu oan en thô (AMI) = 0/53.
3. 7a và 7b vi (b), en tăng ở ≥ 2/3 seed.

Bại nếu `ghep_thu` chính thức lệch thăm dò > 1 tệp vu oan hoặc > 0,005 F1. Báo kèm dải 0,2–2 % (k10 đã có cho 7a vi: tăng đơn điệu).

**Ý 2:** là quyết định thước, không có cổng thành / bại về điểm. Điều kiện nhận: vu oan **trung bình mỗi kênh** trên vi (b) ≤ 0,5 % + 1/(n+1) (mức rời rạc). Hiện ghép 0,58 % / xoá 0,41 % là sát.

## 9. Rủi ro

- **Ý 1:**
  - vu oan vi (a) +0,5 điểm (VSS), en +0,2 điểm;
  - phần P4 trong Req 4 dòng (a) tăng 3,75 → 4,26 %;
  - nếu P0 không giữ dòng (b) / (b1) thì Ý 1 làm xấu số báo Req 4;
  - «hợp ≤ 1 %» (#68) vẫn vượt: 1,29 % vi (b). Nó vượt sẵn ở 0,4 % rồi.
- **Ý 2:**
  - mọi lane tụt phát hiện cùng lúc (tương đương −0,1 điểm q);
  - số rời rạc ±1 tệp ở n ≈ 450;
  - không chữa dòng (a) VSS hay en EDACC. Đó là cụm người, không phải lệch hạng.
- **Chung:** không có thay đổi nào ở đây làm vu oan **ngoài đời** giảm. Giảm thật cần mô hình hoặc cổng 01 (P2).

## 10. Việc cần P0 quyết

1. **Điểm vận hành P4:** xác nhận báo ở q = 0,5 % chính thức (Ý 1), bỏ 0,4 % tự chọn. Lý do: 3 seed vft4v có cùng vu oan vi (b).
2. **Định nghĩa phân vị ngưỡng** (Ý 2): giữ `np.quantile(1−q)` hay đổi sang hạng q(n+1) cho mọi kênh và `export_thresholds`?
   - Đổi: «0,5 %» đúng nghĩa, mọi lane −0,1 điểm q hiệu dụng.
   - Giữ: chấp nhận vu oan kỳ vọng 0,68–0,72 %/kênh ở n hiện tại.
3. **Kiểm ngân sách theo kênh hay theo hợp:** CHUNG §3.1 là mỗi kênh; «hợp ≤ 1 %» là P4 tự đặt (#68). Đề xuất chốt «mỗi kênh, trung bình ≥ 3 seed, kèm Wilson CI».
4. **VSS:**
   - xác nhận chính thức dòng (b) (Long duyệt thay 09/11) và chờ kết quả nghe mù;
   - nếu VSS là 01 thì vi (a) 3,5–4,4 % là do 1 người dẫn ở 1 fold (§1.3). Ngưỡng không sửa được. Chỉ chia lại fold (2210 phương án A) hoặc mô hình mới thay đổi được.
5. **en đã xử lý** (`0911_P4_en-nguon-da-xu-ly.md`):
   - xác nhận;
   - ghép en có sàn 1–3 tệp EDACC / voxp vượt mọi fold khác (§1.7). Không q nào đưa về 0,5 %;
   - cần thêm tệp thật en **thô** (hiện 53 AMI, Wilson tới 6,8 %).
6. **Âm cứng P2:** chưa có bộ trên máy. Nếu làm, nên có nhãn «đã biên tập hậu kỳ» riêng. Kỳ vọng thấp theo E6b / k10.

## 11. Kết luận

- **Ý 1, về q = 0,5 % chính thức: rất hứa hẹn.**
  - Thăm dò 3 seed: 7a vi (b) **+0,013** (0,684 → 0,697), 7b vi **+0,020** (0,323 → 0,343), 7a en +0,008, 7b en **+0,026**.
  - Vu oan vi (b) không đổi (0,70 / 0,58 %), en thô 0/53.
  - Chi phí 0: đã nằm trong job chính thức đang chạy.
  - Xác suất 7a vi đạt 0,80: ≈ 0. Không đóng khoảng cách, chỉ lấy lại phần đã tự bỏ.
- **Ý 2, phân vị conformal: đáng làm như sửa thước (P0), không phải cải tiến.** Giải thích được 0,2 điểm/kênh thừa. Giá −0,031 7a vi nếu áp.
- **Biên cụm người, âm cứng, hiệu chuẩn theo nguồn: thấp hoặc bác.**
- **Phần không sửa được bằng ngưỡng:**
  - VSS (1 người ở fold 0): vi (a) 3,5–4,4 %;
  - EDACC / voxp fold 4: ghép en sàn 0,45 %.
  - Hai phần này là quyết định thước của P0 hoặc việc của mô hình.
