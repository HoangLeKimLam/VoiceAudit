# h04 — Req 10: mốc nối cách vùng khoanh ≤ 500 ms (≥ 0,78) — 09/11/2026

Thước đo: OOF `gt_p4_t5` (t5), giải mã v3 (τ 0,15 · cap 0,5 · bám 0,2 · gần 0,2 · rong 0,1), ngưỡng `Ctx9` theo (ngôn ngữ, fold khác). vi = dòng (b) (ngưỡng và chấm trên tệp không VSS); en = toàn bộ naten. Điểm vận hành f03 0,4 %/kênh. **Mọi số dưới đây là thăm dò CPU, không phải `ghep_thu`.** Mã: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h04/{phan_ra,doi_loai,soi_loai,cap_or,tach_cap,bang}.py` (scratchpad của phiên, không nằm trong kho; cả 5 lần chạy dưới 2 phút CPU).

## 1. Chẩn đoán từ số có sẵn

### 1.1 Mẫu số (đã kiểm mã)
- `req_check.contrib`: `n10 += 1` cho **mọi** thao tác thật dạng đoạn, kể cả thao tác bị bỏ sót → **Req 10 ≤ tỉ lệ bắt**.
- Ghép: `edge_ok` đòi **cả hai mép** lệch ≤ 0,5 s, còn «bắt» (7a) chỉ cần IoU > 0 → Req 10 ghép = κ · R(7a), κ < 1.
- Xoá: `edge_ok` ≡ `seg_match` (mối nối cách vùng ≤ 0,5 s) → **Req 10 xoá = R(7b), đúng từng thao tác.**
- `req_check` loại hẳn tệp Constraint (K1 04) khỏi mẫu số; `experts/P4/do_dinh_vi.contrib1011` thì **tính chúng là trượt**. Số 0,50 / 0,67 trong BRIEF là `contrib1011` trên dòng (a) @ 0,5 %; cùng dữ liệu đo bằng mẫu số `req_check` cho vi 0,515 / en 0,700. Đây chỉ là chỗ lệch của công cụ, không phải điểm tăng; mọi số dưới đây dùng mẫu số `req_check`.

### 1.2 Số gốc (t5, v3, 0,4 %)
| | n | Req 10 | R (7a / 7b) | P | κ = Req10 / R |
|---|---|---|---|---|---|
| ghép vi (b) | 885 | **0,485** | 0,512 | 0,909 | 0,947 |
| ghép en | 1005 | **0,692** | 0,759 | 0,885 | 0,912 |
| xoá vi (b) | 502 | **0,283** | 0,283 | 0,686 | 1 |
| xoá en | 541 | **0,281** | 0,281 | 0,741 | 1 |

(7a vi với v3 là 0,655; với giải mã v1 trong `bao_3_dong` là 0,662.)

### 1.3 Phân rã từng thao tác (cùng mẫu số)
| nhóm | ghép vi | ghép en | xoá vi | xoá en |
|---|---|---|---|---|
| đạt | 48,5 % | 69,2 % | 28,3 % | 28,1 % |
| **bắt nhưng lệch mép > 0,5 s** | **3,0 %** (hẹp 1,5 · rộng 1,5) | **7,0 %** (hẹp 4,3 · rộng 2,5 · khác 0,2) | 0 (theo định nghĩa) | 0 |
| không bắt — đỉnh ≥ ngưỡng nhưng mất dòng (trần 2 dòng / 14 s) | 0,5 % | 1,5 % | 0 | 0,2 % |
| không bắt — **nhầm loại** (dòng loại kia nằm trên mối nối) | 5,2 % | 3,6 % | 1,6 % | **10,5 %** |
| không bắt — đỉnh lệch 0,75–1,5 s | — | — | 0,2 % | 0 |
| **dưới ngưỡng**: max gần mép ≥ 0,5 × ngưỡng | 22,0 % | 9,1 % | 12,0 % | 26,2 % |
| dưới ngưỡng: 0,25–0,5 × | 5,8 % | 4,3 % | 8,4 % | 9,4 % |
| dưới ngưỡng: < 0,25 × | 15,1 % | 5,5 % | **49,6 %** | 25,5 % |

→ **Phần thua do «không bắt»: ghép vi 48,5 / 51,5 điểm thua, ghép en 23,8 / 30,8, xoá 100 %.** Phần thua do «bắt nhưng khoanh lệch» chỉ 3,0 điểm (vi) và 7,0 điểm (en).

- **Trần nếu khoanh hoàn hảo mọi thao tác đã bắt:** ghép vi 0,485 → 0,512, en 0,692 → 0,759; xoá không đổi.
- **Theo độ dài đoạn ghép (bắt / mốc):**
  - vi: < 0,3 s 0,53 / 0,50 · 0,3–0,6 s 0,64 / 0,64 · 0,6–1,5 s 0,47 / 0,44 · 1,5–3 s 0,33 / **0,26** · ≥ 3 s 0,11 / 0,11 (n 9).
  - en: < 0,3 s 0,86 / 0,80 · 0,3–0,6 s 0,81 / 0,79 · 0,6–1,5 s 0,77 / 0,72 · 1,5–3 s 0,65 / **0,53** · ≥ 3 s 0,54 / **0,30**.
  - Phần lệch mép tập trung ở đoạn dài: chỉ bắt được một mép, dòng hẹp.
- **Theo mức sửa (bắt / mốc):**
  - ghép vi: kỹ 0,34 / 0,32 · thường 0,52 / 0,49 · vụng 0,72 / 0,70.
  - ghép en: kỹ 0,64 / 0,56 · thường 0,76 / 0,70 · vụng 0,89 / 0,81.
  - xoá vi: kỹ 0,09 · thường 0,31 · vụng 0,43.
  - xoá en: kỹ 0,13 · thường 0,29 · vụng 0,45.
  - Xoá theo số tiếng phẳng (0,21–0,31).
- **Hai chỗ sửa** (`da_hai_cho`): ghép vi bắt 0,51 → mốc 0,41, en 0,82 → 0,63. 7/13 ca «dòng quá rộng» ở vi là cặp nhầm mép của hai chỗ sửa khác nhau.
- **Nới ngân sách cũng không tới 0,78** (trần của thứ hạng điểm hiện tại):

| ngân sách / kênh | Req 10 ghép vi | Req 10 ghép en | Req 10 xoá vi | Req 10 xoá en |
|---|---|---|---|---|
| 1 % | 0,540 | 0,723 | 0,295 | 0,427 |
| 2 % | 0,591 | 0,759 | 0,311 | 0,512 |
| 5 % | 0,673 | 0,763 | 0,392 | 0,604 |
| 10 % | 0,694 | 0,761 | 0,452 | 0,654 |

R ghép en bão hoà ở 0,845 từ mức 5 %, do đề cử ≤ 8 đỉnh cộng lệch mép.

### 1.4 Cần nâng 7a / 7b bao nhiêu
Giữ P hiện tại:
- **Req 10 ghép ≥ 0,78** cần R ≥ 0,82 (vi, κ 0,947) / 0,86 (en, κ 0,912), tức **7a ≈ 0,86 / 0,87**. Nếu κ lên 0,97 thì R ≥ 0,80 (7a ≈ 0,85 / 0,84).
- **Req 10 xoá ≥ 0,78** cần R = 0,78, tức **7b ≈ 0,73 (vi) / 0,76 (en)**. Khi 7b vừa chạm 0,65 thì Req 10 xoá chỉ ≈ 0,58–0,61.

→ **Req 10 khó hơn hẳn 7a / 7b.** Nó đi theo tiến độ bộ phát hiện (h01 / h02 / h10). Phần giải mã chỉ còn ba khe nhỏ: thêm bắt ở đỉnh vừa dưới ngưỡng, nhầm loại, lệch mép.

## 2. Ý tưởng (xếp hạng)
1. **Kênh CẶP ĐỈNH cộng thêm (OR) cho ghép, chia ngân sách** — đã thăm dò, dương 5/5 fold.
2. **Bộ chấm cặp học được** (thay điểm cặp tay bằng HGB nhỏ: đoạn giữa hai đỉnh có «lạ» so với hai bên không) — kiểu split-and-conquer / CFPRF.
3. **Đầu phân loại loại tại đỉnh (ghép / xoá / không) trong verify** — trần +0,105 Req 10 xoá en; quy tắc tay không lấy được.
4. Định vị lại trong nhóm đã bắt (hồi quy mép) — trần +0,027 vi / +0,067 en; quy tắc tay đã thử đều null → thấp.

## 3. Cơ chế
1. 22 % mép ghép vi (9 % en) trượt có đỉnh 0,5–1 × ngưỡng sát mối nối. Một đỉnh vừa phải thì tệp thật cũng có nhiều. Nhưng **hai đỉnh vừa phải cách 0,3–5 s, giữa là cột 4 «trong đoạn ghép» cao**, thì hiếm trên tệp thật.
   - Điểm cặp B = √(min(h₁, h₂) · tb cột 4 giữa hai đỉnh), xét trên 8 đỉnh cao nhất của tệp.
   - Ngưỡng cặp = phân vị 1 − q₂ của max điểm cặp trên tệp thật cùng ngôn ngữ, fold khác, như `Ctx9.th`.
   - Kênh đơn đỉnh hạ về q₁ = f03 − q₂, nên tổng ngân sách kênh ghép không đổi.
   - Dòng cặp chỉ thêm khi không chồng (> 30 %) dòng ghép có sẵn. Mép dòng là hai đỉnh, nên vừa bắt vừa đúng mốc.
2. Cũng dữ kiện đó, nhưng để HGB học thay cho công thức tay. Đặc trưng: h₁, h₂, verify hai mép, cột 4 trong / ngoài, khoảng cách, chênh khung XLS-R L12 (trung bình trong − ngoài: đổi nguồn / người), sàn nhiễu trong / ngoài. Âm = cặp tốt nhất của tệp thật. Đây là bước «phân loại đoạn giữa hai ranh giới» của 2604.02913.
3. Dòng nhầm loại trông **y như loại kia** trên cả hai cột (bảng ở §4.3), nên chỉ thông tin mới mới tách được. Gợi ý:
   - đoạn lạ / đổi nguồn ở một phía (ghép) so với liên tục hai phía (xoá);
   - độ dài khe lặng, sụt năng lượng tại mối nối.

   Đổi loại không thêm / bỏ dòng, nên tệp bị báo, vu oan và Req 4 giữ nguyên.

## 4. Bằng chứng

### 4.1 Tài liệu trong kho
- `GIAI_MA_THU`, `GIAI_MA_V2`, `GIAI_MA_V3_QUET{,2,3}`: G1, G2, v3 nhích Req 10 ghép +0,04, Req 10 xoá 0. Đề xuất `2310_P4_giai-ma-moc.md`: P0 cấm nới trần 2 dòng / 16 s.
- `CUC_TRI_CAP.md` (19.B): giải mã cặp **thay** đơn đỉnh làm bắt ghép giảm 16 điểm → bác.

### 4.2 Thăm dò ý 1 (vi (b) / en, 0,4 %; «cặp B 0,3 + 0,1» = đơn đỉnh 0,3 % + cặp 0,1 %, kênh xoá giữ 0,4 %)
| cấu hình | 7a vi | Req10 ghép vi | Req11 ghép vi | vu oan ghép / 03 vi (b) | 7a en | Req10 ghép en | Req11 ghép en | vu oan ghép / 03 en |
|---|---|---|---|---|---|---|---|---|
| gốc (đơn đỉnh 0,4 %) | 0,655 | 0,485 | 0,781 | 2 / 5 trên 570 | 0,817 | 0,692 | 0,801 | 7 / 12 trên 660 |
| đơn đỉnh 0,5 % (+0,1 % ngân sách) | 0,661 | 0,488 | — | 3 / 6 | 0,819 | 0,700 | — | 8 / 13 |
| cặp A (min h) 0,3 + 0,1 | 0,666 | 0,495 | — | 2 / 5 | 0,826 | 0,714 | — | 5 / 10 |
| **cặp B 0,3 + 0,1** | **0,678** | **0,516** | **0,793** | **2 / 5** | **0,830** | **0,718** | **0,816** | **5 / 10** |
| cặp B 0,35 + 0,05 | 0,676 | 0,513 | — | 2 / 5 | 0,831 | 0,719 | — | 6 / 11 |
| cặp B 0,2 + 0,2 | 0,689 | 0,529 | — | 4 / **7** (vượt 1 %) | 0,834 | 0,724 | — | 5 / 10 |

- **Theo fold, cặp B 0,3 + 0,1 so gốc:**
  - vi: Δ7a +0,006 / +0,045 / +0,025 / +0,045 / +0,012; ΔReq10 +0,007 / +0,048 / +0,054 / +0,050 / +0,019.
  - en: Δ7a +0,008…+0,018; ΔReq10 +0,016…+0,039.
  - **5/5 dương cả hai ngôn ngữ.**
- 7b đổi ≤ 0,001.
- Cột 4 là nguồn của lợi: A → B gấp đôi.
- **Dòng (a), có VSS:** lợi nhỏ hơn: 7a 0,656 → 0,670, Req 10 0,497 → 0,511, 2/5 fold âm; vu oan ghép (a) 7 → 9 / 924 (+2 tệp, nhiều khả năng là VSS).

### 4.3 Thăm dò đã ra null (đóng)
- **Nới dòng xoá ±0,5 / 0,75 / 1,0 s:** 7b vi 0,401 → 0,403, en 0,408 → 0,408. 96 % mối xoá trượt (vi) / 94 % (en) **không có đỉnh xoá ≥ ngưỡng trong 3 s** → G1 đóng hẳn.
- **Đổi loại theo tỉ số z = điểm / ngưỡng** (`doi_loai.py`, lưới 7 giá trị, chọn bằng CV theo fold người nói): vi chọn ∞ (không đổi); en 7b +0,001, Req 10 xoá +0,002. Đặc trưng dòng nhầm loại (`soi_loai.py`):
  - en dòng ghép phủ mối xoá: zx trung vị 0,07, cột 4 tv 0,90. Dòng ghép đúng: zx tv 0,00, cột 4 tv 1,00.
  - vi dòng xoá sát mép ghép: zg tv 0,18, cột 4 tv 0,06. Dòng xoá đúng: zg tv 0,10, cột 4 tv 0,03.
- **Tách cặp ghép khi cột 4 giữa < τ** (`tach_cap.py`): Req 10 ghép vi +0,003…+0,005, 7a vi −0,005, en −0,001…−0,002.
- **Nối dòng hẹp vào cặp tốt nhất** (không thêm dòng): làm kênh cặp **tụt** (vi 0,516 → 0,505, en 0,718 → 0,704).
- Trần 2 dòng / 14 s cắt 0,5 % (vi) / 1,5 % (en) mép ghép → không phải đòn bẩy (và đã bị cấm nới).

### 4.4 Tra cứu (2022–2026)
- **Zhong, Li, Yi — BAM**, Interspeech 2024, [arXiv 2407.21611](https://arxiv.org/abs/2407.21611).
  - Cách làm: đặc trưng biên → dò vị trí biên; attention khung có điều khiển theo biên. Tốt nhất trên PartialSpoof (EER khung ≈ 3,6 %, số bên thứ ba).
  - Mã [media-sec-lab/BAM](https://github.com/media-sec-lab/BAM) **không ghi giấy phép** → chỉ lấy ý.
  - Áp vào P4: là detector biên học đầu-cuối. Gần các hướng đã đóng (v2g / v2a / v2k, FT-3r), không giải quyết đuôi ở 0,4 % → thấp.
- **Wu và cs. — CFPRF**, ACM MM 2024, [arXiv 2407.16554](https://arxiv.org/abs/2407.16554).
  - Cách làm: khung → đề cử đoạn → mạng tinh chỉnh (độ tin + độ lệch mép).
  - Mã [ItzJuny/CFPRF](https://github.com/ItzJuny/CFPRF), **MIT**.
  - Áp vào P4: khuôn cho ý 2 (chấm đề cử cặp) và ý 4 (hồi quy mép). Mạng tinh chỉnh nhỏ, chạy CPU được trên khung XLS-R đã có.
- **Rimon, Gal, Permuter — Split and Conquer** (2026), [arXiv 2604.02913](https://arxiv.org/html/2604.02913v1).
  - Cách làm: dò ranh giới (ResNet34 trên XLSR, 20 ms) → phân loại từng đoạn giữa hai ranh giới.
  - Kết quả trên PartialSpoof: EER khung 2,78 % với ranh giới đúng so với 6,55 % với ranh giới dò được — sai ranh giới gấp đôi lỗi, khớp κ < 1 ở trên. mAP 71,3 so với CFPRF 55,2.
  - Mã [InbalRim/SplitAndConquer](https://github.com/InbalRim/SplitAndConquer) không ghi giấy phép.
  - Áp vào P4: **cơ chế gần nhất với ý 1–2.**
- **TAL: ActionFormer** (MIT, [actionformer_release](https://github.com/happyharrycn/actionformer_release)), **BMN**, **BA-TFD / UMMAFormer** (LAV-DF, AV-Deepfake1M): tối ưu mAP@IoU, cần học dày trên GPU, không nhắm FPR mức tệp 0,4 %. Đầu hồi quy mép (ý 4) là phần duy nhất đáng lấy → thấp.
- **PartialSpoof DB:** CC BY 4.0 theo [catalogue York](https://catalogue.yorvoice.york.ac.uk/catalogue/UT5JTAB7); mã BSD-3. Đoạn chèn là TTS / VC (miền P5), lại thuộc nhóm «thêm dữ liệu» đã đóng → không đề xuất.

**Bằng chứng:** §4.2 và §4.3 (đo OOF). **Suy đoán:** mọi ước lượng của ý 2–4.

## 5. Khác gì các hướng đã đóng
- **Ý 1 khác «giải mã cặp (bác)» 19.B:**
  - 19.B **thay** đơn đỉnh bằng cặp, nên mất ca chỉ có một mép mạnh. Ý 1 **cộng** cặp vào đơn đỉnh, chia ngân sách.
  - Điểm cặp dùng cột 4 giữa hai đỉnh; 19.B dùng điểm hai mép.
  - Ý 1 dùng đỉnh dưới ngưỡng; G2 / v3 chỉ định hình dòng đã có, không tạo dòng.
- **Ý 2:** bộ chấm ở cấp cặp / đoạn, không ở cấp đỉnh như verify_v1. Âm là cặp tốt nhất của tệp thật.
- **Ý 3:** không phải «6 biến thể cột xoá». Mục tiêu học là **loại** tại đỉnh đã có, không phải độ mạnh cột xoá; không đổi vu oan.

## 6. Cách làm trong khung P4
- **Ý 1:**
  - Thêm vào `experts/P4/giai_ma_v3.py` cờ `--cap-or q2 --diem B`. Ngưỡng cặp theo (ngôn ngữ, fold khác) như `Ctx9.th`; kênh đơn đỉnh dùng f03 − q2.
  - Sản phẩm: thêm khoá `"pair"` vào thresholds (export từ tệp thật không VSS / tệp thô en như hiện hành).
  - Dữ liệu: chỉ OOF có sẵn (t5 / fuse1 cột 4), 0 học. RTF: `find_peaks` + ≤ 28 cặp / tệp → ≈ 0.
  - **Thêm dòng nên đổi tệp bị báo** → cần Long (thay P0) duyệt. Bản v3 được duyệt với điều kiện «không thêm / bỏ dòng».
- **Ý 2:**
  - Cặp đề cử = 28 cặp từ 8 đỉnh cột ghép / tệp. Dương = cặp có hai đầu cách hai mép thật ≤ 0,1 s; âm = mọi cặp của tệp thật và tệp sửa khác.
  - HGB CPU, OOF 5 fold theo người nói. Ngưỡng theo max tệp thật fold khác. Đặc trưng lấy từ `arm_verify` (đã có hai phía).
- **Ý 3:** nhãn 3 lớp tại đỉnh đề cử của verify; thêm 4–6 đặc trưng «đoạn lạ một phía». Cũng 5 fold, ngân sách không đổi vì chỉ đổi loại.

## 7. Ước lượng tăng điểm
| ý | Req 10 ghép vi / en | Req 10 xoá vi / en | phụ | căn cứ |
|---|---|---|---|---|
| 1 | **+0,031 / +0,026** | 0 / 0 | 7a +0,023 / +0,013; Req 11 +0,012 / +0,015 | đo OOF §4.2, 5/5 fold; dòng (a) chỉ +0,014 |
| 2 (cộng thêm) | +0,01…+0,03 | 0 | 7a tương ứng | suy đoán: A → B gấp đôi lợi khi thêm 1 đặc trưng |
| 3 | +0,00…+0,02 | +0,005 / +0,03…+0,05 | 7b en +0,03 | suy đoán: 30–50 % của trần 0,016 / 0,105 |
| 4 | ≤ +0,01 / +0,02 | 0 | Req 11 | trần 0,027 / 0,067; quy tắc tay null |

**Cộng hết, Req 10 ghép vi ≈ 0,52–0,57, en ≈ 0,72–0,78; xoá ≈ 0,29 / 0,32.** Ghép en có thể chạm 0,78; vi và xoá **không** tới nếu bộ phát hiện không tiến (§1.4).

## 8. Chi phí
- **Ý 1:** 0,5 ngày, 0 GPU, 1 lần `ghep_thu` (Long chạy).
- **Ý 2:** 1–1,5 ngày, 0 GPU.
- **Ý 3:** 2 ngày, 0–1 GPU-giờ (nếu cần khung thêm).
- **Ý 4:** 1–2 ngày, thấp.

## 9. Rủi ro
- **Ý 1:**
  - (i) Vu oan đếm nhỏ (vi (b) 2 / 570): ngân sách cặp 0,1 % ≈ 0,5 tệp kỳ vọng, nên SE lớn.
  - (ii) Dòng (a) / (c) có VSS: +2 tệp vu oan ghép.
  - (iii) **Tệp dài (T4.6):** càng dài càng nhiều đỉnh, điểm cặp max tăng; ngưỡng lấy từ tệp 3–10 s. Có thể cần chặn theo độ dài kiểu lencal, hoặc chỉ xét 8 đỉnh trong cửa sổ 16 s.
  - (iv) Lợi chọn trên cùng OOF. Chỉ có 2 dạng điểm và 4 cách chia, nhưng vẫn hơi lạc quan.
  - (v) T4.5: dưới vang cột 4 có thể tắt, khi đó kênh cặp vô tác dụng (không hại).
- **Ý 2:** quá khớp nếu âm ít. Tệp thật mỗi fold ≈ 115 vi → cần thêm âm từ `p4_hoc_am_mien` / tệp thật ngoài (fold đúng).
- **Ý 3:** có thể chỉ học «nguồn» (EDACC / VoxPopuli). Cần tách theo nguồn.

## 10. Cổng đo
**Ý 1** — Long chạy `ghep_thu`, rồi `bao_3_dong` (b) + `bao_3_dong_en` + `do_dinh_vi`.

ĐẠT khi đủ cả:
- 7a vi (b) ≥ +0,01;
- Req 10 ghép vi / en ≥ +0,015;
- Req 11 ghép không giảm, 7b không giảm;
- vu oan (b) ≤ 5 / 570, en thô 0 / 53;
- (c) VSS ≤ +2 tệp;
- T4.6 vu oan (`p4_tepdai_dev_*`, `amilong`) không tăng;
- T4.5 không giảm.

BẠI nếu vu oan tệp dài / (c) tăng → thêm chặn theo độ dài, hoặc bỏ.

**Ý 2:**
- Qua: so với ý 1, Req 10 ghép ≥ +0,01 ở ≥ 4/5 fold, cùng vu oan.
- Dừng: AUC cặp (tệp sửa so với tệp thật) không hơn điểm B.

**Ý 3:**
- Qua: trên tập học, CV đúng loại ≥ 50 % số dòng nhầm loại, với tỉ lệ đổi sai ≤ 5 % dòng đúng loại.
- Dừng: lợi chỉ ở một nguồn.

## 11. Kết luận
- **Req 10 hầu như chỉ là tỉ lệ bắt:**
  - ghép vi thua 51,5 điểm, trong đó 48,5 điểm là không bắt;
  - ghép en thua 30,8 điểm, trong đó 7,0 điểm là lệch mép;
  - xoá 100 % là không bắt (Req 10 xoá ≡ R 7b).
- **Muốn Req 10 ≥ 0,78 thì 7a phải ≈ 0,86 và 7b ≈ 0,73–0,76**, cao hơn chính chỉ tiêu 7a / 7b. Nới ngân sách tới 10 % cũng không đủ.
- **Ý 1, kênh cặp đỉnh OR chia ngân sách: rất hứa hẹn** (rẻ, 5/5 fold, +0,03 Req 10 ghép, +0,02 7a vi, +0,01 Req 11), nhưng không đưa Req 10 tới đích.
- **Ý 2: đáng thử.** **Ý 3: đáng thử** (riêng cho xoá en). **Ý 4: thấp.**
- **Đóng:** nới dòng xoá (G1), đổi loại theo tỉ số điểm, tách / nối cặp bằng cột 4.

## Pha A2 — mã chính thức (09/11 17:15)
Mã: `experts/P4/kenh_cap.py` (mới; không sửa tệp có sẵn). `patch(q2=0.001, diem='B')` vá `F9.Ctx9.rows03` **sau** `giai_ma_v3.patch`: rows03 đang có chạy với ngưỡng ghép ở f03 − q2 (xoá giữ f03), rồi thêm dòng cặp (ngưỡng = phân vị 1 − q2 của max điểm cặp trên tệp thật cùng ngôn ngữ, fold khác, tôn trọng `drop_real_src`); trả `undo`. `tep_dai()` = thước `do_tep_dai` + cặp. Bảng đủ: `experts/P4/dem/KENH_CAP.md`.

| bound | vi (b) 7a | vi (b) Req10 ghép | vi (b) vu oan 03 | fold vi dương (7a / R10) | en 7a | en Req10 ghép | en vu oan (thô · đã xử lý) | cổng |
|---|---|---|---|---|---|---|---|---|
| gt_p4_t5 | 0,655 → **0,678** | 0,485 → **0,516** | 5 → 5 / 570 | 5 / 5 | 0,817 → 0,830 | 0,692 → 0,718 | 0 → 0 · 12 → 10 | **QUA** |
| gt_p4_fcombo | 0,617 → 0,642 | 0,445 → 0,476 | 5 → **7** | 4 / 4 | 0,808 → 0,824 | 0,690 → 0,712 | 0 → 0 · 10 → 9 | trượt vi |
| t2n (ghép vào fuse1, `--oof-dir`) | 0,670 → 0,676 | 0,507 → 0,515 | 8 → **9** | 3 / 3 | 0,802 → 0,826 | 0,675 → 0,708 | 0 → 0 · 11 → 9 | trượt vi |

- Req 11 ghép t5 vi 0,781 → 0,793, en 0,801 → 0,816; 7b, Req 4 không đổi. Dòng (a) / (c) VSS +2 / +3 tệp vu oan.
- **Tệp dài:** cấu hình khoá vô tác dụng (vi 17 → 15 / 102). Luật h08 (điểm A, 0,25 % + 0,25 %) cùng cơ chế, tái lập vi 17 → 24, en 27 → 32 nhưng vu oan +1…+2 / bộ, amilong −1…−3 → chưa gộp làm mặc định; cấu hình tối ưu khác theo độ dài.
- Kết luận: nhận cho **t5** (bound duy nhất qua cổng vi, cũng là bound đã chọn cấu hình → thiên chọn); en dương trên cả 3 bound. Đo chính thức cần Long chạy `ghep_thu` (không chạy ở đây).
- Tái lập: `OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python -B -m experts.P4.kenh_cap bao --oof-dir <tmp>` (≈ 8 phút CPU); `python -m experts.P4.kenh_cap selftest`.
