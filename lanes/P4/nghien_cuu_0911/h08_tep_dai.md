# h08 — T4.6 tệp dài (1–10 phút): chẩn đoán + hướng nâng điểm

*09/11/2026 · lane P4 · đợt nghiên cứu 0911. Mọi số dưới đây là **thăm dò** (CPU, `nice 19`, 1–2 luồng, ≈ 13 phút tường tổng, trong đó ≈ 11 phút là chạy lại XLS-R trên CPU; không GPU, không `ghep_thu`), trên OOF có sẵn trừ khi ghi khác. Ngưỡng «ngắn» = đúng thước của `do_tep_dai.dem_tep`: phân vị 1 − 0,5 % của max cả tệp, tệp thật ngắn natvi / naten `goc` không VSS (dòng b), fold khác (`do_dieu_kien.nguong`, `Q = C.OP["f03"] = 0,005` — chú ý T4.6 đo ở 0,5 %, không phải điểm vận hành 0,4 % của t5). Mã + số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h08/` (`tham_do.py`, `tham_do2.py`, `cap.py`, `doi_nguoi.py`, `cua_so.py`, `*.txt`).*

**Tóm tắt:** trên thước hiện hành (ngưỡng tệp ngắn, không lencal), **độ dài tệp không làm giảm tỉ lệ bắt** — nó chỉ làm tăng vu oan. T4.6 thấp vì (1) bộ dev dài toàn **bậc khó** (fade 10–50 ms, cắt ở ranh giới từ ASR; nat cùng fade chỉ bắt được ghép vi ≈ 34 %, xoá vi ≈ 14 %), (2) **lệch miền** YouTube vi dài (34 → 17 %), và (3) số amilong bị **ngưỡng fold 4** thổi phồng. Hai hướng rẻ có bằng chứng:
- **Chấm lại tầng hai bằng cửa sổ 8 s căn giữa ứng viên.** Thăm dò n = 10 cho điểm mối +1,1 logit và hiệu mối − nền +1,5 logit. Nếu dịch này truyền sang verify thì ghép vi 17 → 26–40 %. Cần pilot ≥ 40 mối có hiệu chuẩn trước khi tin.
- **Luật «đơn HOẶC cặp» cho cột ghép tệp > 30 s.** Đo ngoài mẫu: vi 17 → 24 %, en 71 → 84 %, vu oan gần như giữ.

Không hướng nào trong tầm h08 đưa vi lên 0,60 một cách chắc chắn. Muốn tới đó phải giải bậc khó (h01 / h02 / h09) và học SSL đúng miền.

---

## 1. Chẩn đoán từ số có sẵn

### 1.1 Ngưỡng tệp dài được tính thế nào trong đo
`do_tep_dai.dem_tep` gọi `detect.decode_file(P, th[(lang, person_fold)], dur)` cho **mọi đỉnh** của tệp dài. Ngưỡng là ngưỡng **tệp ngắn**: max cả tệp thật ngắn natvi / naten (trung vị 7,2 s vi, 8,4 s en), phân vị 99,5 %, fold khác, không lencal. Giải mã giữ tối đa 2 dòng mỗi khúc 14 s. Tệp sửa tính là bắt nếu có dòng đúng loại trùng thao tác. Tệp thật dài tính là vu oan nếu có dòng 03 nào.
→ Hệ quả: **tỉ lệ bắt = P(điểm tại mối > ngưỡng ngắn)** và không phụ thuộc độ dài, trừ hai giới hạn ít khi chạm: 8 đề cử / 16 s và 2 dòng / 14 s. Độ dài chỉ tác động lên **vu oan** (nhiều cửa sổ thì nhiều đỉnh giả).

### 1.2 Lỗ nằm ở đâu: đề cử, đuôi tệp thật dài, hay mô hình (`tham_do_1.txt`, `tham_do_2b.txt`)
Bảng dưới dùng verify_v1 (fcombo) trên thước (b). Các bản ve5 / fuse1 cho cùng hình dạng.

| | dev vi ghép | dev vi xoá | dev en ghép | dev en xoá | amilong ghép | amilong xoá |
|---|---|---|---|---|---|---|
| n mối | 102 | 50 | 38 | 19 | 54 | 53 |
| **đề cử** fuse1 (8 / 16 s) phủ mối | 94 % | 92 % | 100 % | 89 % | 74 % | 68 % |
| mối là đỉnh **top-1 của chính tệp** | 73 % | 54 % | 87 % | 58 % | 44 % | 34 % |
| điểm mối, trung vị | 0,51 | 0,05 | 0,78 | 0,15 | 0,37 | 0,014 |
| ngưỡng ngắn (b), trung vị | 0,83 | 0,73 | 0,60 | 0,91 | 0,40 * | 0,83 |
| **bắt** (mối > ngưỡng) | **17 %** | **6 %** | 71 % | 11 % | 46 % * | 4 % |
| max tệp thật dài, trung vị | 0,17 | 0,06 | 0,12 | 0,015 | 0,22 | 0,015 |
| tệp thật dài vượt ngưỡng (một cột) | 4 % | 6 % | 11 % | 0 % | 28 % * | 0 % |
| cửa sổ 16 s của tệp thật dài vượt ngưỡng | 1,0 % | 1,5 % | 1,6 % | 0 % | 6,7 % * | 0 % |
| AUC mối vs max tệp thật **dài** / **ngắn** / **cửa sổ 16 s** | 0,74 / 0,91 / 0,87 | 0,49 / 0,75 / 0,73 | 0,92 / 0,99 / 0,98 | 0,73 / 0,81 / 0,86 | 0,55 / 0,72 / 0,65 | 0,48 / 0,59 / 0,59 |
| trần «chuẩn hoá theo tệp lý tưởng» = P(mối > max bản thật **cùng nguồn**) | 76 % | 52 % | 92 % | 63 % | 54 % | 47 % |

\* nhiễm ngưỡng fold 4, xem §1.4.

Trả lời ba câu hỏi:
- **Đề cử: không phải lỗ** ở dev vi / en (phủ 89–100 %, mối nằm trong top-3 đỉnh của tệp 76–100 %). Ở amilong mất 26–32 % mối ngay từ đề cử (micro xa).
- **Đuôi tệp thật dài: nhỏ ở 30–120 s, lớn ở 1–10 phút.** Ở dev vi, mỗi cửa sổ 16 s vượt ngưỡng 1,0–1,5 %, tức 0,06–0,09 %/s. Tệp ngắn: 0,5 % / 7,2 s = 0,07 %/s. Hai tỉ lệ **bằng nhau theo giây**, nên tệp vi / en dài không có thêm «đỉnh giả do miền». Vu oan chỉ tăng tuyến tính theo thời lượng: ở 10 phút ≈ 1 − e^(−600 × 0,0007) ≈ 34 %, khớp ghi chú lencal của sản phẩm (tệp thật dài 1–10 phút: vu oan 32 → 75 %). Trên thước không lencal, đuôi này **không** làm giảm tỉ lệ bắt.
- **Mô hình yếu: đây là lỗ chính.** Ghép vi: mối trung vị 0,51 (logit +0,03) so với ngưỡng 0,83 (logit +1,59), **thiếu ≈ 1,6 logit**, dù mối vẫn đứng đầu tệp của nó 73 % lần. Xoá vi: mối 0,05 so với ngưỡng 0,73, **thiếu ≈ 3,9 logit**. Max tệp thật dài cũng ≈ 0,06 (AUC 0,49), tức **không có tín hiệu**.

### 1.3 Vì sao mô hình yếu: tách «bậc khó» khỏi «miền»
Bộ sinh `sinh_tep_dai` dùng `mo_phong_tay.ghep / xoa`: cắt ở **điểm giữa khe giữa hai từ ASR**, fade-out rồi fade-in **10–50 ms** (đều), donor lấy từ **chính tệp đó**. amilong: fade 10 ms cố định. So với natvi / naten **cùng fade**, OOF fcombo (b) cho:

| fcombo, bắt ở ngưỡng (b) | fade 0 | fade 10–30 | fade 30–60 | ≈ bậc của bộ dài (10–50) | **bộ dài thật** |
|---|---|---|---|---|---|
| vi ghép | 65 % | 40 % | 28 % | **≈ 34 %** | **17 %** |
| vi xoá | 38 % | 15 % | 12 % | **≈ 14 %** | **6 %** |
| en ghép | 88 % | 73 % | 57 % | ≈ 65 % | 71 % |
| en xoá | 39 % | 21 % | 14 % | ≈ 18 % | 11 % |

Trong bộ dài, xoá phụ thuộc mạnh vào fade (vi: 10–20 ms → 15–20 %; ≥ 20 ms → 0 %, với cả fcombo lẫn ve5). Ghép vi phẳng theo fade (13–24 %). Theo kênh nguồn, ghép vi dao động 0–42 % (8 kênh, n 10–24).
→ **Phân rã khoảng cách ghép vi 60 % → 17 %:** bậc khó (fade / ranh giới từ) ≈ −26 điểm, đây là chung với 7a / 7b bậc khó, không riêng tệp dài; **lệch miền** YouTube vi dài ≈ −17 điểm; độ dài ≈ 0. Xoá vi 38 → 14 → 6 %. Tiếng Anh (bài giảng, họp hội đồng, micro gần) không mất điểm do miền (65 → 71 %).
→ **Trần thực tế với mô hình hiện tại:** dù khử hết lệch miền, bộ dev vi chỉ lên ≈ 34 % ghép / 14 % xoá. Muốn ≥ 60 % phải nâng bậc khó (fade ≥ 10 ms, cắt ở khe từ), tức lỗ của h01 / h02 / h09.

### 1.4 Số amilong bị ngưỡng fold 4 thổi phồng (lỗ đo, không phải lỗ mô hình)
46 / 80 tệp amilong rơi vào fold 4. Ngưỡng ghép en fold 4 = **0,395** (fcombo) / **0,289** (ve5), còn các fold khác là 0,59–0,61 / 0,81–0,82. Lý do: mọi tệp thật en có max cao nhất (EDACC C38-A, C41-A, C37-B, C19-A …) đều ở fold 4, nên khi bỏ fold 4, phân vị 99,5 % sụp.

| amilong | bắt ghép fold 4 / fold khác | bắt xoá fold 4 / fold khác | vu oan ghép (tệp thật) fold 4 / khác |
|---|---|---|---|
| fcombo (verify_v1) | 57 % / **26 %** | 5 % / **0 %** | 5/12 / 2/12 |
| ve5 | 71 % / **21 %** | 24 % / **0 %** | 7/12 / 0/12 |

→ Con số «amilong 0,54 / 0,17» của brief **chủ yếu đến từ ngưỡng fold 4 thấp**. Ở ngưỡng en bình thường, amilong ≈ **0,21–0,26 / 0,00**, và vu oan 28 % phần lớn cũng là ảnh của fold 4. Đề nghị báo T4.6 amilong theo từng fold, hoặc dùng ngưỡng trung vị 5 fold cho bộ ngoài (người nói amilong không có trong tập học verify). Đây là sửa **cách báo** cho đúng thước, không hạ chỉ tiêu.

### 1.5 Tóm tắt lỗ (điểm %, dev vi; fcombo; thước b)
| nguồn lỗ | ghép vi | xoá vi |
|---|---|---|
| yếu chung của kênh (nat fade 0 vẫn < 60 %) — lỗ 7b | 0 (nat fade 0: 65 %) | ≈ −22 (nat fade 0: 38 %) |
| bậc khó (fade 10–50 ms, cắt ở khe từ) — chung với 7a / 7b bậc khó | ≈ −26 | ≈ −24 |
| lệch miền YouTube vi dài | ≈ −17 | ≈ −8 |
| đề cử | ≈ −1 (94 % phủ) | ≈ −1 |
| đuôi / đa phép thử (thước không lencal) | 0 (chỉ tác động vu oan) | 0 |

---

## 2. Ý tưởng (xếp hạng)
| # | Ý tưởng | Đòn bẩy nhắm | Kết luận |
|---|---|---|---|
| **I1** | **Luật «đơn HOẶC cặp» cho cột ghép, chỉ tệp > 30 s**: ngân sách 0,5 % chia 0,25 % cho max đơn + 0,25 % cho thống kê cặp min(logit đỉnh i, đỉnh j), 0,2 ≤ \|Δt\| ≤ 4,5 s; cả hai ngưỡng đặt trên tệp thật ngắn (b), fold khác | đa phép thử + bằng chứng hai mép của ghép | **đáng thử** (0 GPU, có số) |
| **I2** | **Thành viên FT miền dài, bậc khó** (học tầng 7–12 trên cửa sổ 8–16 s cắt từ tệp vi dài kênh học + nối fade 10–50 ms ở khe từ), đưa vào `--ft-dt` như đặc trưng | lệch miền (−17 điểm) | **đáng thử** (GPU ≈ 4–5 h) |
| **I3** | **Chấm lại hai tầng theo cửa sổ 8 s căn giữa ứng viên** (top-k đỉnh của lượt một, khớp ngữ cảnh clip nat dùng đặt ngưỡng; tuỳ chọn trung bình 2 độ lệch tâm) | lệch ngữ cảnh khúc 32 s so với clip ≈ 7 s + nhiễu ngữ cảnh | **đáng thử, pilot trước** (n = 10: +1,1 logit; §4.3) — xếp **đầu** nếu pilot qua |
| I4 | Phủ quyết đổi người nói ở ứng viên ghép (họp / talk show) | vu oan tệp dài nhiều người | **thấp** (thăm dò yếu; vu oan amilong phần lớn là fold 4) |
| ✘ | Chuẩn hoá z theo nền tệp / cục bộ ±30 s; học xếp hạng trong tệp; ngưỡng theo n_eff | — | **không làm** (thăm dò âm, §4.4) |

## 3. Cơ chế
- **I1.** Ghép (thay / chèn) có **hai** mối cách nhau 0,2–4 s, xoá chỉ có một. Trên tệp thật dài, hai đỉnh **cùng** cao ở gần nhau hiếm hơn hẳn một đỉnh cao. Max cặp của tệp thật dài có trung vị −3,5 logit (fuse1) / −9 (ve5), còn max đơn là −1,6 logit. Thống kê cặp vì thế có «đa phép thử hiệu dụng» thấp hơn nhiều, và ngưỡng của nó nằm thấp trong khi vu oan vẫn được giữ. Mép yếu của mối ghép vi có trung vị −1,2 logit (ve5), còn mép mạnh là +0,35. Dùng HỢP với ngân sách chia đôi để không mất những ca chỉ một mép mạnh, đó là lý do giải mã cặp bắt buộc ở §19.B bị bác.
- **I2.** Tách được ở §1.3: ghép vi dài mất ≈ 17 điểm so với nat cùng fade, trong khi en không mất. Vậy lỗ nằm ở biểu diễn trên miền vi dài: YouTube Opus, nói tự nhiên dài hơi, có nhạc nền hoặc hậu kỳ ở vài kênh (0–42 % theo kênh). tvcombo chỉ học lại HGB trên 44 đặc trưng cố định nên không đổi được biểu diễn (vi dài 13 → 14 %). FT-3r đã cho thấy học tầng SSL có chuyển giao ra ngoài miền (amilong xoá 4 → 15–17 % với ve3 / ve5; D′ có cắt giữa lặng → catlang B xoá 14 → 17 %).
- **I3.** Điểm khung fuse1 rất nhạy với ngữ cảnh khúc. `fthead.chunk_probs` trừ trung vị theo khúc và chia bước nhảy cho trung vị khúc; `pca_z` trừ trung vị cả tệp. FT-2 học trên cửa sổ 4–8 s, OOF chấm khúc 16 s, còn sản phẩm chấm tệp dài theo khúc 32 s, nên mối có thể rơi gần mép khúc. Chấm lại cửa sổ căn giữa ứng viên và trung bình nhiều cửa sổ sẽ làm giảm phương sai «nhiễu ngữ cảnh», nếu mối nhất quán hơn đỉnh nền.
- **I4.** Theo định nghĩa bài toán, ghép là lời **của chính người nói**, nên hai phía mỗi mối là cùng một người. Ở họp hoặc talk show, đỉnh giả hay rơi vào **lượt đổi người**, nơi hai phía khác người. Một quy tắc phủ quyết «khác người hai phía» là ngược với h12 (h12 dùng nhúng để **bắt** đoạn lạ và đã chết với ca cùng người).

## 4. Bằng chứng

### 4.1 Thăm dò I1 (`cap.py`, `cap.txt`): ngưỡng đặt trên **tệp thật ngắn (b), fold khác**, tức ngoài mẫu với bộ dài, đúng thước hiện hành
| arm · bộ | bắt ghép: đơn 0,5 % → **hợp 0,25 + 0,25 %** | ca thêm / mất (cặp đôi) | vu oan tệp thật dài (cột ghép) |
|---|---|---|---|
| fcombo · dev vi | 17 % → **24 %** | +8 / −1 (McNemar p ≈ 0,04) | 4 % → 6 % (2 → 3 / 52) |
| fcombo · dev en | 71 % → **84 %** | +5 / −0 | 11 % → 11 % |
| fcombo · amilong | 46 % → 46 % | +1 / −1 | 28 % → 32 % |
| ve5 · dev vi | 16 % → **23 %** | +11 / −4 | 4 % → 4 % |
| ve5 · dev en | 45 % → **89 %** | +17 / −0 | 0 % → 16 % (+3 / 19) ✘ |
| ve5 · amilong | 54 % → 54 % | +3 / −3 | 28 % → 36 % ✘ |

Ở ROC trong mẫu (vu oan tệp thật dài cố định, chỉ để chẩn đoán), cặp cho ve5 vi 21 → 29 % @5 % và 34 → 53 % @10 %; fuse1 amilong 31 → 39 % @5 %. Không lợi trên amilong vì hai mép ghép có tương quan 0,82–0,84, nghĩa là cả hai cùng yếu.

### 4.2 Thăm dò lệch miền (I2): §1.3. Tài liệu
- **LENS-DF** (Liu et al., IJCB 2025, arXiv [2507.16220](https://arxiv.org/abs/2507.16220v2); bài CC BY-SA 4.0; mã sinh dữ liệu `github.com/nii-yamagishilab/LENS-DF-DataGen` chưa ghi giấy phép). Clip dài 15–50 s ghép từ 10 đoạn có ồn. MMS-300M học trên clip ngắn: EER 0,15 % trên ngắn → **2,90 % trên dài**. Học theo công thức dài: **1,30 %**. Định vị theo đoạn 4 s: EER 21 % → 14,6 % khi học đúng công thức. Đoạn càng ngắn càng khó. → ủng hộ I2: học trên dữ liệu dài đúng miền mới chuyển giao.
- **Long-form in-the-wild** (arXiv [2408.14066](https://arxiv.org/abs/2408.14066), 2024). AASIST học ngắn: 0,83 % → > 9 % EER trên dài; cắt khúc 4 s rồi lấy trung bình «không đổi đáng kể»; dữ liệu học dài, nhiều người nói giúp (< 6 %). → Ở đây cắt khúc là **chấm toàn tệp** (detection). I3 khác: chỉ chấm lại **ứng viên** ở đúng ngữ cảnh mà mô hình đã học. Bài này vẫn là lời cảnh báo rằng lợi từ cửa sổ có thể nhỏ, và học lại (I2) mới là gốc.
- **HQ-MPSD** (arXiv [2512.13012](https://arxiv.org/abs/2512.13012), 12/2025; 350,8 h, 8 ngôn ngữ, dữ liệu trên Zenodo 17929533, **giấy phép chưa kiểm**). Điểm nối lấy từ forced alignment cộng nền: **mọi detector tụt > 80 %**. Khớp §1.3: cắt ở ranh giới từ là bậc khó tự thân, độc lập với độ dài.
- **CFPRF** (arXiv [2407.16554](https://arxiv.org/html/2407.16554v1), 2024): khung → đề xuất → tinh chỉnh biên, nêu rõ đoạn giả nhỏ trong audio dài khó định vị. **T3-Tracer** (arXiv [2511.21237](https://arxiv.org/abs/2511.21237v1), 2025, một bản đã rút): ba mức khung / đoạn / cả tệp. → mẫu hai tầng cho I3.
- Survey định vị vùng giả ([2506.14396](https://arxiv.org/pdf/2506.14396), 2025): phương pháp dựa trên biên thất bại khi biên bị che có chủ ý.

### 4.3 Thăm dò I3 (`cua_so.py`; XLS-R + FT-2 + TCN của sản phẩm chấm lại trên CPU; dev vi ghép, mối có điểm lưu 0,05–0,95; nền = 2 đỉnh cao nhất của bản thật cùng nguồn)
n = 10 mối ghép, từ 2 lượt (seed 0: cửa sổ 8 / 32 s; seed 1: 8 / 16 s). «Lưu» = điểm khung đang có (sản phẩm, khúc 32 s chồng 2 s).
| logit fuse1 cột ghép | lưu (khúc 32 s) | cửa sổ 8 s căn giữa | cửa sổ 16 s (n 5) | cửa sổ 32 s căn giữa (n 6) |
|---|---|---|---|---|
| mối, trung bình | −0,55 | **+0,55** | +1,13 | −0,45 |
| nền (max 2 đỉnh cao nhất bản thật cùng nguồn, cũng chấm lại) | −1,46 | −1,88 | −1,08 | −2,01 |
| hiệu mối − nền | +0,91 | **+2,43** | +2,21 | +1,57 |
| mối > nền | 70 % | 80 % | 100 % | 83 % |
- Ghép cặp lưu → 8 s: điểm mối **+1,10 logit** (SE 0,61, tăng ở 8 / 10). Hiệu mối − nền **+1,52** (SE 0,88, tăng ở 7 / 10), tức ≈ 1,7σ, **chưa đủ để tin**.
- Điểm khung **rất nhạy ngữ cảnh**: \|Δlogit\| trung vị 1,6 cho cả mối lẫn đỉnh nền. Đỉnh nền bị chọn vì là max của điểm lưu, nên một phần mức giảm của nó (−0,8 logit) là hồi quy về trung bình. Đó chính là cơ chế của phép thử xác nhận hai tầng, nhưng nó buộc phải **hiệu chuẩn bằng cùng thủ tục**.
- Nếu dịch +0,5 / +1,1 logit truyền nguyên sang verify: dev vi ghép 17 → 26 / 40 %, xoá 6 → 8 / 14 % (fcombo). ve5: 16 → 17 / 34 %, 8 → 10 / 18 %. Đây là **phép tính giả định**, chưa đo.
- Gợi ý cơ chế: ngưỡng lấy từ clip nat (trung vị 7 s, chấm một khúc ≈ ngữ cảnh 8 s). Tệp dài lại chấm theo khúc 32 s, mà chính `pipeline.py` dòng 42 có ghi «tệp > 16 s lệch ngữ cảnh». Thêm một điểm: nat 16–30 s bắt ghép vi kém hơn nat 6–16 s (fcombo 29 % so với 37–38 %, fade ≥ 10 ms, n 45). en thì không có hiện tượng này.

### 4.4 Các hướng thăm dò ra âm (`tham_do_2b.txt`, `doi_nguoi.txt`)
- **Chuẩn hoá z theo nền tệp** (trung vị / MAD logit mọi đỉnh), theo đuôi (q90 / IQR), theo cục bộ ±30 s, đo bằng TPR ở vu oan tệp thật dài 5 %: fcombo vi ghép thô **28 %** → z 10 % / 18 % / 7 %; en ghép 71 % → 11–18 %; fuse1 vi ghép 17 % → 13–23 % (dao động trong nhiễu); xoá ±0. Trần lý tưởng (biết max bản thật cùng nguồn) chỉ 52–58 % ở xoá vi. → Khớp §19.C. Có thêm nền nhờ tệp dài **không** cứu được, vì nền giữa các tệp khác nhau nhiều hơn mức mối nổi lên trong tệp.
- **Học xếp hạng trong tệp:** mối đã là top-1 ở 73 % tệp ghép vi, nên xếp hạng trong tệp không phải lỗ. T4.6 cần **mức tuyệt đối** so với ngưỡng chung.
- **Ngưỡng theo n_eff / thống kê quét:** tỉ lệ vượt theo giây của tệp dài vi / en bằng tệp ngắn (0,06–0,09 so với 0,07 %/s). Mô hình ln d của lencal là đúng, và dùng n_eff theo thời gian có lời chỉ bớt được ln(0,8) ≈ 0,2 logit. Trên thước không lencal, mọi điều chỉnh n_eff chỉ **nâng** ngưỡng nên chỉ hạ tỉ lệ bắt. Cần cho T4.6 chính thức có lencal, không phải đòn bẩy điểm.
- **I4 bằng khung L12 PCA64** (cosin trung bình 2 s trái / phải): đỉnh vu oan amilong có khoảng cách cao hơn mối (trung vị 0,95–0,98 so với 0,73–0,75), nhưng chồng lấn lớn. Phủ quyết ở p95 của mối (trong mẫu) chỉ bỏ 1 / 7 vu oan và mất 5 điểm bắt. L12 không phải biểu diễn người nói. Muốn biết thật thì cần CAM++ (h12), trên tệp họp có nhãn lượt nói.

## 5. Khác gì các hướng đã đóng
| đã đóng | khác ở đâu |
|---|---|
| Giải mã cặp (§19.B: **bắt buộc** cặp, tệp ngắn, bắt ghép giảm 16 điểm) | I1 là **HỢP** đơn ∪ cặp với ngân sách chia đôi, **chỉ tệp > 30 s**, nơi đa phép thử làm max đơn đắt. Ca chỉ một mép mạnh vẫn bắt qua kênh đơn (mất 1 / 102 ca vi). OOF nat không đổi. |
| lencal (ngưỡng theo độ dài) | I1 không đổi ngưỡng theo độ dài: cả hai ngưỡng đặt trên tệp ngắn, tổng ngân sách 0,5 % giữ nguyên. Thứ thay đổi là **thống kê** được kiểm. |
| tvcombo (học thêm tệp dài vi ở tầng verify / HGB) | I2 học **tầng SSL 7–12** (FT-3r) trên cửa sổ dài đúng miền, rồi đưa vào verify **như đặc trưng** (`--ft-dt`, cách đã thắng ở vfdt5), không học lại HGB trên dữ liệu dài. |
| tự chuẩn hoá theo nền tệp, đề cử tương đối (§19.C) | Không đề xuất lại. §4.4 xác nhận âm cả trên tệp dài. |
| tự chuẩn hoá theo nền tệp / TRACE / đổi tầng SSL | I3 không biến đổi điểm đã có. Nó **chạy lại cùng mô hình** ở ngữ cảnh khớp lúc học và lúc đặt ngưỡng (≈ 8 s, mối ở giữa), để thay điểm khúc 32 s bị lệch ngữ cảnh. Không đổi mô hình, không đổi ngưỡng. |
| E6b âm đúng miền | I4 là phủ quyết theo **cơ chế** (khác người hai phía), không học âm. |

## 6. Cách làm trong khung P4

### I1 — 0,5 ngày CPU, 0 GPU
1. Chấm vfdt5 (kênh ghép của t5) trên 3 bộ dài bằng `cham_bo_moi.py --ft-dt ft2,ft3b,ft3d,ft3bs1,ft3ds1 --bo <bộ>`. Đã có sẵn `ft_<tag>_f<k>_<bộ>.pkl`; HGB suy luận trên CPU.
2. Viết `experts/P4/tep_dai_cap.py`: thống kê cặp như `cap.py::pair_stat` (đỉnh `C.peaks`, khoảng 0,2–4,5 s, min logit), ngưỡng cặp = phân vị 1 − 0,25 % trên max cặp của **tệp thật ngắn (b) fold khác**, ngưỡng đơn ở 0,25 %. Chỉ áp cho tệp > 30 s, giống luật `hx` của gói. Giải mã: dòng cặp [t₁, t₂] dùng đúng hình dòng cặp của G2 / v3.
3. Chọn duy nhất tỉ lệ chia (0,25 / 0,25 hay 0,35 / 0,15) trên **`p4_hoc_tepdai_vi`** (60 tệp thật + 529 sửa, 8 kênh **khác** dev; cần chấm fcombo / vfdt5 trên bộ này), không chọn trên dev.
4. Đo: `do_tep_dai` (3 bộ dev, thêm cột vu oan) + 3 dòng (không đổi vì ≤ 30 s) + en.
- RTF: thống kê cặp trên ≤ 200 đỉnh, O(n²) không đáng kể (< 1 ms / phút).

### I2 — 1–1,5 ngày, GPU ≈ 4–5 h
1. Tập học `p4_hoc_tepdai_vi` (đã có) cộng thêm kênh vi CC BY dài mới ngoài 8 kênh dev và 47 kênh tập chấm (danh sách 19 kênh §17), rồi cắt thành **cửa sổ 8–16 s**: mỗi mối một cửa sổ (vị trí ngẫu nhiên trong cửa sổ) và cửa sổ âm từ tệp thật dài cùng kênh học. Thêm biến thể fade 10–50 ms ở khe từ cho natvi, đúng bộ sinh của bộ dài.
2. `ft3.py` (bọc `ft.py`) với `--them` cho tập trên, 5 fold theo người nói (kênh = người nói), cùng siêu tham số D′.
3. Chấm OOF thành viên mới trên nat + 3 bộ dài, rồi chạy `vfdt6` = `--ft-dt` 5 thành viên + thành viên mới.
- RTF: thay một thành viên trong ensemble FT. Nếu thêm thành viên thì chịu thêm một lượt tầng 7–12 (đóng góp RTF như mỗi thành viên FT hiện có; cần P0 xác nhận ngân sách thành viên, vì 0,06 là cho phần thêm của P4).

### I3 — pilot CPU ≈ 1–1,5 giờ, rồi quyết định
0. **Phân tách rẻ trước (gần 0 CPU):** chỉ đổi trung vị `pca_z` sang trung vị cửa sổ 8 s rồi chạy lại TCN-reg trên khung L12 đã lưu. Nếu phần TCN đã mang phần lớn mức dịch thì tầng hai không cần chạy lại XLS-R (RTF ≈ 0). Nếu không, phần dịch nằm ở `fthead.chunk_probs` (trung vị theo khúc) và phải chạy lại XLS-R tầng 1–12 trên cửa sổ.
1. Mở rộng `cua_so.py` lên ≥ 40 mối ghép + ≥ 25 mối xoá + ≥ 40 tệp thật (dev vi / en), cửa sổ 8 s, cộng 2 độ lệch tâm (±2 s), rồi chạy lại **verify** (`cham_bo_moi`) với p6 đã chấm lại tại ứng viên. **Hiệu chuẩn** bằng đúng thủ tục đó trên top-k ứng viên của tệp thật **ngắn** (b): với tệp ≤ cửa sổ thì vẫn chấm lại cửa sổ dài nhất có thể. RTF: XLS-R + FT trên CPU ≈ 0,3 / 4 nhân (đo 0,6 ở 2 luồng). Ngân sách 0,06 × 64 s ≈ 3,8 s, đủ cho top-1–2 ứng viên × 8 s ở tệp 1 phút và top-30 ở tệp 10 phút.

## 7. Ước lượng tăng điểm (có căn cứ)
| | dev vi ghép | dev vi xoá | dev en ghép | amilong ghép / xoá | căn cứ |
|---|---|---|---|---|---|
| hiện tại (fcombo / t5 ≈) | 0,17 | 0,06 | 0,71 | 0,46 / 0,04 (fold khác: 0,26 / 0,00) | §1 |
| **I1** | **+0,05…+0,08** | 0 | +0,08…+0,13 | ≈ 0 | §4.1 (ngoài mẫu với dev; n nhỏ, CI ±0,08) |
| **I2** | +0,05…+0,12 (trần lệch miền +0,17) | +0,03…+0,08 (trần +0,08) | ≈ 0 | +0,05…+0,10 (cặp với FT-3r: ×3–4 xoá amilong) | §1.3; FT-3r ra ngoài miền |
| I3 (nếu pilot xác nhận dịch +0,5…+1,1 logit) | +0,09…+0,23 | +0,02…+0,08 | chưa đo (en dài đã khớp nat) | chưa đo | §4.3 (giả định truyền 1 : 1 sang verify; n = 10) |
| **I1 + I2** | **≈ 0,27–0,37** (M1 0,25 ✔, M2 0,40 chưa) | ≈ 0,09–0,14 (M1 0,10 ✔ biên) | ≈ 0,80–0,85 | ≈ 0,30–0,40 (fold khác) | cộng gần như độc lập (I1 tác động lên thống kê, I2 lên điểm) |
| I3 + I1 + I2 (lạc quan) | ≈ 0,40–0,50 | ≈ 0,15–0,20 | | | các phần chồng nhau một phần, nên đây là trần lạc quan |
**Không chạm 0,60 ở vi.** Trần do bậc khó: nat vi cùng fade chỉ 34 % / 14 %. Chỉ tiêu T4.6 vi ≥ 0,60 phụ thuộc lời giải bậc khó (h01 / h02 / h09).

## 8. Chi phí
I1: 0,5 ngày CPU. I2: 1–1,5 ngày công + ≈ 4–5 GPU-giờ (5 fold × ≈ 40 phút, cộng chấm). Thu thêm kênh vi CC BY nếu cần: thêm 0,5 ngày, chạy chuỗi `v6/scrape` như §15. I3: phân tách TCN rẻ 0,5 giờ; pilot 1–1,5 giờ CPU; đưa vào gói 0,5–1 ngày (P4 tự chạy tầng hai trong `score.py` cho tệp > 30 s; cần `ctx` có wav). **RTF I3:** chạy lại XLS-R + FT + TCN đo được ≈ 0,5–0,6 ở 2 luồng (≈ 0,3 ở 4 nhân), tức ≈ 2,4 s CPU cho mỗi ứng viên 8 s. Ngân sách 0,06 cho phép top-1 ứng viên mỗi kênh với tệp 64 s, top-3 với 120 s, top-15 với 10 phút. Nếu phân tách bước 0 cho thấy chỉ phần TCN mang lợi thì RTF ≈ 0.

## 9. Rủi ro
- **Thống kê nhỏ:** dev vi 102 ghép / 52 thật; en 38 / 19; amilong 54 / 25. Khoảng tin cậy ±8–10 điểm, vu oan ±1 tệp = 2–5 điểm. Vì thế I1 phải chọn tham số trên `p4_hoc_tepdai_vi`, không phải trên dev.
- **Vu oan I1:** ve5 en +3 / 19 tệp thật và amilong +2 / 25. Với tệp 10 phút, thống kê cặp cũng có đa phép thử (O(n) cặp lân cận), nên phải kiểm trên tệp thật dài nhất có (dev vi tới 122 s; tập chính thức 1–10 phút để P0 chạy). Rủi ro vu oan VSS / YODAS2: nội dung đã biên tập có **cặp** vết cắt thật (đoạn bị cắt bỏ), nên I1 có thể «bắt đúng» hậu kỳ thật. Phải báo riêng dòng (c).
- **I2:** clip sạch có thể tụt như tvcombo (7a vi 0,648 → 0,630). Đưa vào như **đặc trưng** thì HGB có thể bỏ qua, nhưng vẫn cần cổng 3 dòng. Phương sai seed FT ≈ 9 điểm (FT3_SO_5F), nên cần 2 seed.
- **I3:** n = 10, 1,7σ. Có thể hồi quy về trung bình ở đỉnh nền (chọn theo điểm lưu) cũng xảy ra ở tệp thật ngắn, khiến ngưỡng hiệu chuẩn tăng và nuốt lợi. Ngân sách RTF chỉ đủ top-1 ở tệp 1 phút, mà mối là top-1 ở 73 % (ghép vi) / 54 % (xoá vi), nên cắt trần lợi tương ứng. Nếu phải chạy lại XLS-R thì đụng mã sản phẩm của P0 (`Product.encode`): P4 chỉ gọi lại, không sửa.
- **amilong:** mọi cải thiện «nhìn thấy» ở amilong có thể chỉ là dịch theo ngưỡng fold 4. Báo theo fold.

## 10. Cổng đo
- **I1 qua nếu** trên 3 bộ dev (thước `do_tep_dai`, (b), vfdt5): bắt ghép vi tăng ≥ +5 điểm với cặp đôi «thêm − mất ≥ 5»; en không giảm; vu oan tệp thật dài (mọi cột) tăng ≤ 1 tệp **mỗi bộ**; 3 dòng / en 7a / 7b **không đổi** (luật chỉ cho tệp > 30 s; kiểm bằng `test_score` có ca 32 s). Tham số chọn trên `p4_hoc_tepdai_vi`, đo dev một lần.
- **I2 qua nếu** `vfdt6` so với vfdt5: dev vi ghép +≥ 5, xoá +≥ 3 (cặp đôi); 3 dòng (b) 7a / 7b không giảm, vu oan (b) ≤ 5 / 570 ở f03 0,4 %; en 7a ≥ 0,80; cả 2 seed cùng dấu.
- **I3 pilot qua nếu** trên ≥ 40 mối + ≥ 40 tệp thật: (i) hiệu logit (mối − max nền chấm lại) tăng ≥ +0,5, CI bootstrap 95 % > 0; (ii) ngưỡng hiệu chuẩn bằng **cùng thủ tục** trên tệp thật ngắn (b) > 8 s không tăng quá nửa mức dịch của mối; (iii) bắt ghép vi ở ngưỡng đó ≥ +8 điểm và vu oan tệp thật dài không tăng.
- **Đo lại amilong theo fold** trước mọi so sánh. Ngưỡng fold 4 en đang thấp 0,2–0,5 xác suất.

## 11. Kết luận
- **I1 «đơn ∪ cặp» cho tệp > 30 s: đáng thử.** Rẻ, có số ngoài mẫu (+7 điểm vi, +13 en), khác cơ chế giải mã cặp đã đóng. Gói thêm không đáng kể.
- **I2 thành viên FT miền dài + bậc khó: đáng thử.** Nhắm đúng phần lệch miền 17 điểm. Cần GPU, rủi ro clip sạch.
- **I3 chấm lại cửa sổ 8 s căn giữa: đáng thử, làm pilot ĐẦU TIÊN.** Rẻ (CPU). Tiềm năng lớn nhất trong ba hướng (vi ghép tới +0,09–0,23 nếu dịch truyền sang verify). Sửa một lệch ngữ cảnh mà `pipeline.py` đã tự ghi nhận. Bằng chứng mới ở n = 10 (≈ 1,7σ).
- **I4 phủ quyết đổi người: thấp.** Chuẩn hoá theo tệp, xếp hạng trong tệp, n_eff: **không làm**.
- **Thông điệp chính cho người dùng:** T4.6 vi ≥ 0,60 **không** đạt được bằng xử lý riêng cho tệp dài. Bộ dev dài là bậc khó (trần 34 % / 14 % ngay cả với clip ngắn cùng fade). Số amilong 0,54 / 0,17 chủ yếu là ngưỡng fold 4 (ngưỡng thường ≈ 0,21–0,26 / 0,00).
