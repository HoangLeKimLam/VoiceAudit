# P4 — Nghiên cứu 20/11/2026: điểm nghẽn, vì sao điểm không ổn định, và hướng đi

Long, 20/11: «research các điểm nghẽn và chưa đạt req, tìm hướng phát triển, xét mọi hướng và làm cho điểm ổn định» (cấm spawn agent).

Đợt này **đo trước, đề xuất sau**: mọi số ở mục 2 là đo hôm nay trên OOF đã ghép, chỉ CPU, không học lại gì.
Bảng gốc: `experts/P4/dem/N1120_ON_DINH.md`, `experts/P4/dem/N1120_TEP_THAT_DAU.md`. Mã: `experts/P4/n1118/on_dinh_2011/{od.py, dau.py}`.
Đọc kèm: `NGHIEN_CUU_1811.md` (3 hướng H1–H3, đã đóng cả ba), CONTEXT #354–#369.

## 0. Kết luận ngắn

1. **Điểm không ổn định là do thước, không phải do mô hình.** Ngưỡng 0,5 % của mỗi fold là **tệp thật có điểm cao thứ 3** trong ~465 (vi) / ~543 (en) tệp thật của 4 fold còn lại. Lấy lại mẫu tệp thật (bootstrap) thì tỉ lệ bắt mốc xoá dao động **±0,03–0,07 (vi)** và **±0,05–0,09 (en)**. Chênh giữa 3 nền (en 0,02–0,055) nằm gọn trong mức đó.
2. **Mọi «lãi» cột xoá đang chấp nhận / bác bỏ đều dưới sàn nhiễu này.** W6 − ứng viên trên en: +0,035…+0,085 ± 0,05–0,07, P(Δ > 0) chỉ 0,67–0,90 tuỳ nền. Cổng «+0,02 TB 3 nền» và cổng thực tế «> 1 tệp / ô» đều không phân biệt được lãi thật với nhiễu. Đây là lý do D1 co lại (#341) và lý do W6 / W8 / W12 «qua natvi, trượt thực tế sát nút».
3. **Ngưỡng do một nhóm tệp cố định quyết định.** 4 tệp thật vi và 3 tệp thật en nằm trong top-5 ở **cả 6 hệ** (ứng viên, W6 × 3 nền). Bỏ 3 tệp đầu thì tỉ lệ bắt xoá tăng **+0,08 (vi)** và **+0,11 (en)** — lớn hơn mọi cải tiến mô hình từ 16/11 tới nay.
4. **Cột xoá en bão hoà ở fp16.** 42–52 % mốc xoá en có điểm đúng bằng 1,0; ngưỡng en nằm ở hai nấc fp16 ngay dưới 1,0 (0,99951 / 0,99902); 2–6 % mốc nằm đúng trên ngưỡng (hoà, đang được tính là bắt). Điểm en vì thế nhảy theo bậc.
5. **Gộp số bộ thực tế lại thì bức tranh rõ:** họ cột xoá đoạn dài (W6 / W8 / W12 / VÀ) bắt thêm **+43…+59 / 901** mốc xoá en (10–11 / 13 ô tăng, kiểm dấu p = 0,001–0,09), đổi lấy **+5 / 1 078** tệp thật en bị báo nhầm (p = 0,25, chưa có nghĩa thống kê). Lãi xoá en là thật; «trượt 2 ô × 2 tệp» là nhiễu của cổng.
6. **7b vi 0,65 không có đường tới.** Trần đo hôm nay: kể cả bỏ 5 tệp thật đầu, tỉ lệ bắt xoá vi chỉ 0,35 → 0,44; 33 % mốc xoá vi không có ứng viên. Mọi hướng mô hình đã thử (H1, H2, de_cu_ft, DCD, X1HN, X1TR, W6…W12) cho ≤ +0,01.

**Đề nghị:** (a) Long nghe 10 tệp ở mục 3.A1 (≈ 30 phút) — đòn bẩy lớn nhất và rẻ nhất; (b) đổi cổng nhận sang so cặp + gộp (mục 3.A2), rồi quyết W6 theo cổng đó; (c) quyết có khử bão hoà fp16 hay không (mục 3.A3 — có thể làm số en **giảm**); (d) các hướng GPU ở mục 4 chỉ mở khi đã có (a)–(b).

## 1. Requirement: đạt / chưa (ứng viên FBGME3_FTBE3, thước cuối)

| Requirement | Chỉ tiêu | vi | en |
|---|---|---|---|
| 7a F1 ghép | ≥ 0,80 | 0,817 ✅ | 0,860 ✅ |
| 7b F1 xoá | ≥ 0,65 | **0,461 ❌** | **0,617 ❌** (W6: 0,680) |
| Req 10 mốc ghép ≤ 500 ms | ≥ 0,78 | **0,713 ❌** | 0,832 ✅ |
| Req 10 mốc xoá | ≥ 0,78 | 0,335 ❌ | 0,530 ❌ |
| Req 11 IoU ghép | ≥ 0,80 | 0,810 ✅ | 0,853 ✅ |
| Req 4 vu oan tệp thật natvi (mọi kênh, hệ thống; nền vft4v) | ≤ 3 % | **5,4 % ❌** | 3,0 % (sát) |
| Vu oan tệp thật ngoài (kênh P4) | ≤ 3 % | yodas2 5 %, tệp dài vi 12 % ❌ | ICSI 4 % ❌ |
| Tập sửa tay (suatay_claude) | ≥ 60 % | thay 58 / chèn 48 / xoá 46 ❌ | 58 / 70 / 44 (chèn ✅) |
| Nhóm điều kiện ≥ 0,6 × gốc | — | xoá qua app gọi / VoLTE / Zalo ×0,45–0,55 ❌ | xoá qua app gọi / VoLTE / Zalo ×0,35–0,43 ❌ |

Nguồn chỉ tiêu: P0 (`lanes/P4/CLAUDE.md` §2, `lanes/CHUNG.md`). Cột «W6» là số P4 đo, chưa được nhận.

## 2. Vì sao điểm không ổn định (đo 20/11)

Cách đo: lấy OOF đã ghép của từng bản; ngưỡng tính đúng như thước (`fuse9.Ctx9.th`); «bắt» = mốc xoá có đỉnh cột 1 trong ±0,5 s vượt ngưỡng (proxy, không qua giải mã A2X); bootstrap 2 000 lần lấy lại tệp thật, cùng chỉ số cho mọi bản để so cặp.

### 2.1 Ngưỡng là thống kê cực trị

| | vi (b) | en |
|---|---|---|
| Tệp thật | 581 | 679 |
| Tệp đặt ngưỡng mỗi fold | hạng 3 / ~465 | hạng 3 / ~543 |
| sd bootstrap tỉ lệ bắt xoá (ứng viên, 3 nền) | 0,032–0,064 | 0,045–0,091 |
| sd giữa 3 nền | 0,002 | 0,055 |
| sd bootstrap cột ghép | 0,014–0,028 | 0,016–0,033 |

Cột ghép ổn định gấp 2–3 lần cột xoá; vấn đề ổn định là của **cột xoá**.

### 2.2 Các «lãi» so với sàn nhiễu (Δ tỉ lệ bắt xoá, so cặp)

| Bản − ứng viên | vi: Δ ± sd, P(Δ > 0) | en: Δ ± sd, P(Δ > 0) |
|---|---|---|
| W6 (3 nền) | +0,009…+0,024 ± 0,02; 0,66–0,80 | +0,035…+0,085 ± 0,05–0,07; 0,67–0,90 |
| W8 | +0,004…+0,011 ± 0,01–0,02; 0,56–0,69 | +0,036…+0,079 ± 0,04–0,06; 0,80–0,93 |
| VÀ (3 s, 8 s) | ≈ 0; 0,28–0,59 | +0,017…+0,046 ± 0,03–0,04; 0,66–0,85 |
| W12 | −0,004…−0,008; 0,38–0,47 | −0,007…+0,036 ± 0,05–0,07; 0,44–0,77 |

Không bản nào đạt P(Δ > 0) ≥ 0,95 trên một nền. Dấu nhất quán trên 3 nền (W6, W8) mới là bằng chứng chính.

### 2.3 Nhóm tệp thật quyết định ngưỡng

- Top-10 tệp thật trùng 7/10 giữa hai nền bất kỳ (vi), 6–7/10 (en); ứng viên ∩ W6: 9/10 (vi), 8/10 (en). Đuôi **không ngẫu nhiên**.
- Bỏ k tệp đầu (ứng viên, nền vft4v): vi 0,349 → 0,370 / 0,406 / 0,429 (k = 1 / 2 / 3); en 0,538 → 0,574 / 0,601 / 0,645. W6 en: 0,610 → 0,681 (k = 3).
- Người lặp lại trong top-15: vsasv:id00001 ×3, celeb:id00895 ×2, vox:id00084 ×2 (vi); EDACC-C20-B ×2, EDACC-C64-B ×2 (en).
- Hai tệp «thật» trong top là loại `nen_cuc_bo_ky` (tệp có sửa nền cục bộ, nhãn 02) — vấn đề đã biết (#245).
- Thăm dò tín hiệu tại giây đỉnh (chuỗi mẫu 0, bước năng lượng, nhảy mẫu) **không** thấy rớt tín hiệu rõ so với 150 tệp đối chứng ⇒ không kết luận được bằng máy; cần nghe.
- **Trung bình điểm 3 nền thành một hệ thì hỏng:** tỉ lệ bắt xoá vi 0,35 → 0,18, en 0,54 → 0,32 (tệp thật đầu bảng giữ nguyên, mốc xoá thì dao động giữa các nền). Đóng hướng «gộp nền để ổn định».

### 2.4 Bão hoà fp16 ở cột xoá en

| | ứng viên vft4v | W6 vft4v | W6 vft4vs1 |
|---|---|---|---|
| Ngưỡng en theo fold | 0,99951 ×3, 0,99902, 0,99658 | 0,99951 ×2, 0,99902 ×2, 0,99756 | 0,99951 ×2, 0,983–0,991 |
| Mốc xoá en có đỉnh == 1,0 | 42 % | 52 % | 48 % |
| Mốc nằm đúng trên ngưỡng (hoà) | 6,1 % | 3,1 % | 2,2 % |

fp16 chỉ có bước 0,00049 trong [0,5; 1). Mọi logit > 8,3 thành 1,0. Hệ quả: (1) điểm en nhảy 2–6 điểm khi một tệp thật đổi nấc; (2) tệp thật đạt 1,0 không thể đẩy ngưỡng cao hơn ⇒ số en hiện tại **được lợi** từ bão hoà; (3) vu oan en natvi 13 / 660 tệp mỗi nền (2,0 %, ngân sách danh nghĩa hai kênh 1 %). Điểm (2) là suy luận, chưa đo; A3 sẽ đo. Lỗi này đã biết ở DCDQ (#302) và `h6ft8.py` có sẵn `--nen` (σ(logit / k)), nhưng cột ứng viên và họ W chưa bao giờ bật.

### 2.5 Bộ thực tế: gộp mọi bộ (nền vft4v, so ứng viên)

| Bản | en xoá bắt | ô tăng / giảm (p dấu) | en vu oan | vi xoá | vi vu oan |
|---|---|---|---|---|---|
| W6 | 258 → 308 / 901 (+50) | 10 / 1 (0,012) | 23 → 28 / 1 078 (+5; p 0,25) | +8 / 553 | +4 / 1 590 |
| W8 | +59 | 11 / 2 (0,022) | +9 (p 0,125) | +6 | +3 |
| W12 | +43 | 10 / 3 (0,092) | +5 | −6 | +0 |
| VÀ (3 s, 8 s) | +53 | 11 / 0 (0,001) | +5 | +1 | +1 |

(Tổng có đếm lặp các biến thể kênh của cùng tệp; dùng để xem hướng, không phải ước lượng độc lập.) Ghép và 7a không đổi ở bản nào.

## 3. Hướng làm cho điểm ổn định (0 GPU)

### A1 — Nghe 10 tệp thật quyết định ngưỡng (ưu tiên 1)
- **Việc:** `experts/P4/dem/N1120_TEP_THAT_DAU.md` liệt kê 15 tệp / ngôn ngữ / cột, kèm giây của đỉnh. Nghe 5 tệp đầu vi + 5 tệp đầu en của cột xoá tại giây đó.
- **Vì sao:** nguồn là VoxCeleb / VoxPopuli / EdAcc — video và ghi âm có thể đã bị nhà sản xuất cắt. Nếu tại đỉnh có vết cắt thật thì mô hình đúng, nhãn sai (cùng cơ chế đã loại VSS).
- **Nếu xác nhận:** viết đề xuất cho P0 (`lanes/DE_XUAT/`) loại các tệp đó khỏi tập đặt ngưỡng. Hệ quả ước theo proxy: xoá vi +0,04…+0,08, en +0,06…+0,11, và ngưỡng en rời vùng bão hoà.
- **Nếu không:** các tệp này là âm khó chính đáng ⇒ làm dữ liệu chẩn đoán cho mục 4.B2. Không được học trên chính chúng theo fold sai.

### A2 — Đổi cổng nhận (ưu tiên 2)
- **Cổng natvi mới:** so cặp bootstrap tệp thật trên từng nền; nhận khi Δ > 0 ở cả 3 nền và P(Δ > 0) gộp ≥ 0,9; báo kèm dải ngân sách 0,2–2 % (đề xuất cũ #77, sd chênh chỉ 2–3 điểm).
- **Cổng thực tế mới:** gộp mọi bộ; nhận khi phần bắt tăng có nghĩa (kiểm dấu theo ô, p ≤ 0,05) và vu oan gộp không tăng có nghĩa; giữ một chốt cứng: vu oan gộp mỗi ngôn ngữ ≤ 3 % (Req 4).
- **Áp cho W6:** en xoá +50 / 901 (p 0,012), en vu oan 2,1 → 2,6 % (p 0,25, dưới 3 %), vi không đổi ⇒ **qua**. W8 cũng qua nhưng vu oan en chạm 3,0 %. Đây là đổi luật sau khi thấy số, nên cần Long quyết, không tự áp.

### A3 — Khử bão hoà fp16 — **ĐÃ ĐO 20/11, ĐÓNG** (CONTEXT #371: ứng viên 7b en −0,009, W6 không đổi, vu oan không đổi ⇒ lãi W6 không do hoà fp16; không cần áp)
- **Việc:** dựng lại cột 1 với `--nen 3` và nén cột 0 cùng công thức, `ghep_thu` 3 nền, thước cuối. ≈ 1 giờ CPU.
- **Kỳ vọng thật:** số en **giảm 1–3 điểm** (mất phần hoà đang được tính là bắt), vu oan en về gần ngân sách, hết nhảy bậc. Thứ hạng không đổi ở chỗ fp16 còn phân giải.
- **Rủi ro:** giải mã A2X của en so `max(cột 0, cột 1)` và chọn 2 dòng / 16 s theo biên độ vượt ngưỡng ⇒ phải nén cả hai cột, và 7a / 10g en có thể xê dịch. Cổng: 7a, 10g, 11g không tụt quá 0,005.

## 4. Hướng nâng điểm (cần GPU; chỉ mở sau A1–A2)

| # | Hướng | Nhắm | Chi phí | Khả năng | Ghi chú |
|---|---|---|---|---|---|
| B1 | Nhận W6 làm cột xoá | 7b en 0,617 → 0,680 | 0 | — | chờ quyết định ở A2 |
| B2 | W6 + âm khó hội thoại en (họp nhiều người, chồng lời; nguồn CC ngoài tập chỉ chấm) | vu oan en catlang_B / ICSI | ≈ 12 GPU-giờ | ~30 % | TR (âm tiếng đột ngột) từng nâng 7a vi; X1HN / HN verify thì bại |
| B3 | W6 thêm 2 seed LoRA, gộp z ở mức thành viên (như FTBE3) | giảm dao động theo seed | ≈ 24 GPU-giờ | chắc giảm phương sai, không chắc tăng điểm | khác «seed xác nhận»: đây là thành viên của sản phẩm; gộp ở mức z, không gộp điểm đã ghép (2.3) |
| B4 | Chẩn đoán 10g vi: trượt vì không bắt hay vì lệch mốc | Req 10g vi | CPU | — | H3 (SAL) đã bại; cần biết phần nào là trần bắt trước khi thử tiếp |
| B5 | 7b vi | 0,461 → 0,65 | — | < 5 % | không có hướng nào đo được > +0,02; đề nghị báo P0 là không đạt ở ngân sách 0,5 % |

Không làm lại: gộp điểm 3 nền (2.3), H1 / H2 / H3 (#359–#362), de_cu_ft (#343), DCD (#302), W12 và VÀ-W12 (#365–#367), cắm mô hình công khai / audio-LLM (h17, h19).

## 5. Tài liệu (tìm 20/11; không có gì đổi kết luận 18/11)

- Kiểm định chuyển ngưỡng của bộ phát hiện deepfake giọng nói (preprint 06/2026): ngưỡng chuyển miền làm 78,7 % lời thật bị bác dù EER trông ổn; khuyên báo lỗi ở ngưỡng cố định thay vì EER — đúng triệu chứng ICSI / catlang_B của P4. <https://www.emergentmind.com/papers/2606.21584>
- Định vị giả một phần ngoài miền: nên dùng chỉ số phụ thuộc ngưỡng; mô hình hiện có tổng quát kém ngoài miền. <https://arxiv.org/abs/2507.03468>
- Đặt ngưỡng ở độ đặc hiệu 0,995 từ mẫu âm nhỏ: phân vị thực nghiệm lệch và nhiễu, khớp đuôi Pareto (cực trị) ít lệch hơn — gợi ý cho P0 nếu muốn ngưỡng ổn định hơn. <https://www.springermedicine.com/estimating-cutoff-values-for-diagnostic-tests-to-achieve-target-/26714770>
- PELM / AiEdit: xoá là loại sửa khó nhất vì nội dung bị sửa vắng mặt trong tín hiệu; lời giải của họ dựa nội dung (audio-LLM), trái luật dấu vết kỹ thuật của P4. <https://arxiv.org/abs/2601.21463>
- Định vị sửa mức tín hiệu bằng đặc trưng tay + SSL: xoá vẫn khó nhất. <https://www.mdpi.com/2624-6120/7/3/42>
