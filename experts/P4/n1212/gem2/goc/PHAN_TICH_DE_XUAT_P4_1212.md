# Phân tích Nguyên nhân Gốc & Đề xuất Vòng 2: Lane P4 (Sau Kết Quả Bước 0 Vòng 1)

> Dựa hoàn toàn trên số đo thực nghiệm tại `GUI_GEMINI_1212.md` (§1–§4) và tuân thủ chặt ràng buộc §5. Mọi giả thuyết vòng 1 bị bác đều được đính chính rõ; mọi mức lãi và cổng Bước 0 đều tính trực tiếp từ trần đã đo.

---

## 1. Phân tích lại nguyên nhân gốc cho từng chỉ tiêu chưa đạt (kèm đính chính vòng 1 & khả năng đạt bằng âm thanh đơn thuần)

### Tóm tắt đính chính các giả thuyết vòng 1 đã bị số đo bác

| Giả thuyết vòng 1 (SAI / LỆCH) | Sự thật đo được ở §3–§4 | Hệ quả đổi hoàn toàn hướng giải |
|---|---|---|
| Mối xoá vi bị sót phần lớn nằm trong khoảng lặng/nghỉ | Chỉ **2 / 537** nằm trọn trong lặng và **14 / 537 (2,6 %)** nằm trong nghỉ | **97,4 % mối xoá nằm trong/sát tiếng nói hữu thanh** $\implies$ bỏ hướng đối chiếu khoảng nghỉ, đánh vào chuyển tiếp trong tiếng nói |
| Mối xoá bị sót do không lọt Tầng 1 nên `w2v-BERT` chưa chấm | Chỉ **⅓ (~92 / 277)** thiếu đề cử Tầng 1; **⅔ (~185 / 277) ĐÃ CÓ đề cử** với điểm `w2v` trung vị **hạng 0,98** so với đề cử tệp thật | Nút thắt chính là **tách đuôi cực trị `[p98, p100]`** giữa ~185 mối xoá điểm cao với ~3 tệp thật mạnh nhất quyết định ngưỡng P0 |
| FP dòng xoá khoảng 200–300 | Thực đo **~153 FP / nền** (66 % = **~101 FP** cách mép ghép thật ≤ 250 ms; 29 % = ~44 FP lơ lửng trong tệp 03) | Làm sạch chính xác 101 FP ở mép ghép vẫn là nguồn lãi Precision rất lớn nếu không dập nhầm xoá thật |
| Ghép khác môi trường/kênh ($L \sim R \not\sim M$) | **100 % thao tác ghép trong OOF là copy-move cùng bản ghi** (§4.6) | Mọi đặc trưng lệch kênh/MFCC giữa $(L, M, R)$ (như PP1b) đều vô nghĩa trên OOF; phải dùng **độ dày nội miền `G6`, đối xứng 2 biên cắt và bản sao copy-move nội tệp** |
| `LEN` báo lố 4–6 tệp thật gây bất ổn Req 4 | `vi` chỉ có **1 tệp thật/nền** riêng do `LEN` (`en` là 3); lane `02` lấy cứng 6/6/6; **Seed 3 cột ghép vọt 3/3/6** | Không ép nén đuôi toàn cục (vốn đánh vào sàn clip `-13,82` như PP3); xử lý trượt phân vị cột `ghép` (`vi`) và lọc `LEN` biên yếu (`en`) |
| 1 749 tệp không lưới; VoIP đánh gục cả ghép lẫn xoá | Chỉ **404 tệp natvi (151 mối xoá)** không lưới (`max zg < 8`); trên VoIP mô phỏng, **thay giữ 1,020, xoá en giữ 1,000, chỉ xoá vi tụt còn 0,45** | Vết lưới MDCT chiếm **31–37 %** mối xoá vi bắt được (§4.2) và bị VoIP xoá sạch; ngoài ra app thật còn có khử ồn thần kinh/AEC/thu lại phòng vang mà Opus 14k chưa mô phỏng đủ |
| Đề vòng 1 cần ép RTF ≤ 0,06 | **P0 không đặt trần RTF cho lane** (§1); P0 chỉ cấp `hs[0]` (§4.7) | Tập trung 100 % nguồn lực vào chất lượng (`7b`, `Req 10`, `Req 4`, `sửa tay`, `kênh app`), không đánh đổi điểm để cắt RTF |

---

### Giải phẫu từng chỉ tiêu & Đánh giá khả năng đạt bằng âm thanh đơn thuần trong ràng buộc §5

1. **`7b F1 dòng xoá vi` (0,569 vs ≥ 0,65; `en`: 0,709 ✅) — CÓ THỂ ĐẠT BẰNG ÂM THANH ĐƠN THUẦN.**
   - *Toán học hiện trạng:* Với $N_{\text{xoa}} = 537$, bỏ sót $\text{FN} \approx 277 \implies \text{TP} \approx 260$ (Recall 48,4 %), $\text{FP} \approx 153$ $\implies F_1 \approx \frac{520}{520+277+153} = 0,547\text{–}0,569$.
   - *3 nguyên nhân gốc thực đo:*
     - **(i) Đuôi cực trị tệp thật chặn 185 mối xoá điểm cao (§4.1):** ⅔ số mối bị sót đã ở hạng `0,98` của đề cử tệp thật nhưng vẫn thua điểm max của ~3 tệp thật mạnh nhất trong fold. Hiện điểm đang cộng tuyến tính `z_tang1 + mean(s0..s2) + mulcqg`, nơi **chỉ 1 đầu phi tuyến lệch chuẩn OOD** trên 3 tệp thật đủ kéo ngưỡng vượt lên trên 185 mối xoá thật!
     - **(ii) Điểm mù Cross-Fade > 5 ms trong tiếng nói (§4.3):** Tính thẳng từ §4.3:
       - Mối xoá có cross-fade > 5 ms: $0,52 \times 277 \approx \mathbf{144}$ bị sót vs $0,28 \times 260 \approx \mathbf{73}$ bắt được $\implies$ **Recall chỉ 33,6 %** (so với **58,4 %** ở cắt cứng $\le 5\text{ ms}$!). Một cross-fade 5–50 ms xoá gai sóng/LPC cứng nên `w2v-BERT` chỉ đẩy điểm tới p98 mà không vượt nổi top-3 tệp thật, trong khi **hiện tượng chồng chập hai nguồn giọng trong 5–50 ms** lại tạo chữ ký vật lý riêng biệt chưa hề được khai thác!
     - **(iii) 101 FP xoá nằm ngay trên mép ghép thật (§3.2) + 92 mối xoá thiếu đề cử Tầng 1 (§3.1).**
   - *Chứng minh đạt được:* Chỉ cần bắt thêm **+55 đến +75 mối** trong 185 mối điểm cao (và 92 mối thiếu đề cử) + dập sạch **50–65** trong 101 FP mép ghép (mất $\le 5$ TP) $\implies$ $\text{TP} \approx 320, \text{FN} \approx 217, \text{FP} \approx 95 \implies F_1 = \frac{640}{640+217+95} = \mathbf{0,672 \ge 0,65}$ ✅.

2. **`Req 10 phần lane vi` (0,675 vs ≥ 0,78; `en`: 0,815 ✅) — CÓ THỂ ĐẠT (KHÍT: 0,76–0,79) NẾU GOM ĐỒNG THỜI CẢ 3 TRẦN.**
   - *Khoảng cách cần bù:* Từ `0,675` (~936 / 1 387) lên `0,780` (1 082) cần **+146 thao tác (+0,105)**.
   - *Trần đo được trên 3 giỏ độc lập:*
     - Giỏ 1 — 185 mối xoá điểm cao + 92 mối thiếu đề cử: trần `+0,200` (kỳ vọng thu **+0,045–0,065**, tức +62–90 thao tác);
     - Giỏ 2 — `A1R` chọn sai 32–42 dòng đã có ứng viên $\le 500\text{ ms}$ (§4.4): trần **`+0,025–0,029`** (kỳ vọng thu **+0,014–0,020**, tức +20–28 thao tác);
     - Giỏ 3 — Nhầm loại 46–50 `ghép→xoá` và 27–35 `xoá→ghép` (§4.5): trần **`+0,053–0,061`** (kỳ vọng thu **+0,015–0,025**, tức +21–35 thao tác).
   - Tổng thu kỳ vọng: **+0,075 đến +0,110** $\implies$ **`0,750 – 0,785`**. Mọi nỗ lực đơn lẻ chỉ vào 1 giỏ đều không đủ; bắt buộc cộng hưởng cả 3 giỏ.

3. **`Req 4` (`vi` 2,74 %, P ≈ 0,69; `en` 2,78 %, P = 0,64 vs ≤ 3 %) — ĐẠT TRUNG BÌNH ≤ 3 %, NHƯNG KHÔNG THỂ ĐẠT $P(\le 3\,\%) \ge 0,95$ TRONG RÀNG BUỘC §5.**
   - *Lập luận định lượng từ §3.4:*
     - Kênh `02` của lane khác (ngoài tầm P4) chiếm cố định **6 / 581 (1,03 %)** ở `vi` và **6–7 / 679 (1,03 %)** ở `en`.
     - Ngân sách P0 cố định 0,5 % cho `ghep` + 0,5 % cho `xoa` (gần như rời nhau trên tệp thật) chiếm cấu trúc **~6 tệp `vi` (1,03 %)** và **~7 tệp `en` (1,03 %)**.
     - Riêng `LEN` thêm **1 tệp `vi`** và **3 tệp `en`**.
     - Vậy sàn cấu trúc tối thiểu nếu P4 ổn định tuyệt đối (khử hoàn toàn cú vọt 6 tệp của Seed 3 cột `ghép` ở `vi` và hạ `LEN` ở `en` từ 3 về 1) là **13 / 581 = 2,24 % (`vi`)** và **15 / 679 = 2,21 % (`en`)**. Với độ lệch chuẩn bootstrap $\sigma = \sqrt{0,0224 \times 0,9776 / 581} = 0,614\,\%$, trần xác suất $P_{\text{boot}}(\le 3\,\%) = \Phi\big(\frac{3,00 - 2,24}{0,614}\big) = \mathbf{0,89}$! Muốn $P \ge 0,95$ bắt buộc phải hạ lane `02` hoặc đổi ngân sách P0 (ngoài §5).

4. **`Nhóm điều kiện kênh`: `mối xoá app` (`vi` ×0,17–0,33; `en` ×0,28–0,48) & `mối thay Zalo` (`vi` ×0,54) vs ≥ ×0,60 — `MỐI XOÁ VI QUA KÊNH APP ≥ ×0,60` KHÔNG THỂ ĐẠT BẰNG ÂM THANH ĐƠN THUẦN; `MỐI THAY ZALO` CÓ THỂ ĐẠT.**
   - *Lập luận định lượng mới từ §4.2 & §4.8:*
     - **Mối xoá `vi`:** Theo §4.2, **31–37 %** mối xoá `vi` bắt được ở kênh gốc là **nhờ lưới MDCT (`MULCQG` / `LEN`)**. Bất kỳ codec thoại VoIP nào (Opus-SILK / AMR-WB) đều giải mã và mã hoá lại theo khung thoại 20 ms, **xoá 100 % bit lưới MDCT** $\implies$ lập tức đặt trần vật lý $\le 1 - 0,34 = \mathbf{0,66}$ ngay cả khi 100 % nhánh thần kinh sống sót hoàn hảo!
     - Trên thực tế, §4.8 cho thấy ngay cả trên VoIP mô phỏng nhẹ (`Opus 14k`), `xoá vi` đã tụt còn **0,45 ± 0,15**; còn trên **app gọi thật** (có thêm khử ồn thần kinh RNNoise/WebRTC-AEC, nén động AGC và thu lại qua loa-mic ở *gọi rồi ghi lại*), ngay cả **`xoá en`** (vốn giữ **1,000** trên Opus 14k!) cũng tụt xuống **×0,28–0,48**! Nhân hai yếu tố độc lập đó cho `vi`: $(1 - 0,34) \times (0,40\text{–}0,60) \approx \mathbf{0,26\text{–}0,40} < 0,60$. Do đó chỉ tiêu **×0,60 cho mối xoá qua kênh app là bất khả thi về mặt vật lý tín hiệu** (trừ khi nâng recall nhánh không-lưới lên áp đảo khiến tỷ trọng phụ thuộc lưới giảm xuống < 15 % và nhánh thần kinh vượt qua cả khử ồn thần kinh của app, điều ngay cả `en` cũng chưa đạt).
     - **Mối thay Zalo (`vi` ×0,54 vs ≥ ×0,60):** Chỉ thiếu `0,06`. PP7 cho thấy Opus 14k đơn thuần giữ `1,020`, chứng tỏ thủ phạm kéo Zalo xuống `×0,54` là **khử ồn thần kinh / AEC / băng hẹp của Zalo** — mô phỏng đúng các khối này hoàn toàn có thể bù +0,06 để đạt ≥ ×0,60.

5. **`Bộ sửa tay` (`vi` LLM 50–53 %, mô phỏng 29–38 %; `en` 52–57 % vs ≥ 60 %) — ĐẠT ĐƯỢC Ở `en` VÀ `vi LLM`; KHÓ ĐẠT TOÀN PHẦN Ở `vi MÔ PHỎNG`.**
   - *Lập luận từ §4.3 & §4.6:* `en` (52–57 %) và `vi LLM` (50–53 %) chỉ cách 60 % từ 3–10 điểm %. Kết quả §4.3 cho thấy hệ thống hiện tại đang yếu nặng ở **cross-fade > 5 ms** (33,6 % vs 58,4 % cắt cứng) — đúng kỹ thuật mặc định của sửa tay! Bổ sung đặc trưng chồng chập cross-fade (PP3 vòng 2) và tinh chỉnh đầu đuôi ưu tiên cross-fade (PP4 vòng 2) hoàn toàn đủ bù 5–12 điểm % cho `en` và `vi LLM`. Riêng phần `vi mô phỏng` (29–38 %) nếu đa số là xoá mượt cross-fade trong cùng bản ghi không lưới, một phần sẽ chạm sàn phân biệt của âm thanh đơn thuần ở FPR 0,5 %.

---

## 2. Sáu phương pháp vòng 2 (xếp theo kỳ vọng Lãi / Chi phí từ cao xuống thấp)

---

### Phương pháp 1 (Hạng 1 ROI — Đánh thẳng Trần (a): 185 mối xoá điểm cao bị top-3 tệp thật chặn)
**Bộ Xếp Hạng Đuôi Cực Trị Trên Đề Cử Đỉnh: Phạt Bất Đồng Nhất Đầu Phi Tuyến (`LCB`) + Hình Thái Đỉnh + Học Chống Đỉnh Max Của Mọi Tệp Thật**
- **Một câu ý tưởng:** Thay tổng tuyến tính `z_tang1 + mean(s0..s2) + mulcqg` bằng một bộ định chuẩn đuôi cực trị ít tham số (12–16 đặc trưng, L2 mạnh) huấn luyện **độc quyền trên đỉnh cao nhất (`file-max`) của toàn bộ ~465 tệp thật fold train vs các đề cử `xoá 03`**, dùng độ bất đồng nhất giữa 3 đầu phi tuyến `w2v` (`min`, `mean - λ·std`), độ đồng thuận `z_tang1 ↔ w2v` và hình thái đỉnh 1D (độ nhọn, bề rộng FWHM, mật độ đỉnh nhiễu cùng tệp).
- **Cơ chế & vì sao tránh được lỗi vòng 1 (`PP3`, `L - λ Q90`, `file-max LoRA`):**
  - *Tránh lỗi `PP3` (sàn clip `-13,82`):* Tính hoàn toàn trên **bảng đề cử đỉnh** (không bao giờ lấy `p95` trên khung nền bị clip!).
  - *Tránh lỗi `L - λ Q90`:* Không trừ sàn nội tệp, nên tệp thật phòng thu sạch không bao giờ bị nâng điểm giả.
  - *Tránh lỗi `file-max LoRA` (§4.9: số hạng top về 0 sau 200 bước):* Thay vì cập nhật hàng triệu tham số LoRA trên 3 tệp thật, chỉ khớp ~14 tham số (Logistic / HGB đơn điệu `max_depth=2`) trên **tất cả ~465 đỉnh `file-max` của 465 tệp thật trong 4 fold train** (tỷ lệ mẫu/tham số > 30:1 $\implies$ về toán học không thể học thuộc lòng 3 tệp!).
  - *Vì sao hạ đuôi `01` mà KHÔNG hạ đỉnh `xoá` thật:* Ba seed LoRA xoá dùng chung thân và vị trí, **chỉ khác đầu phi tuyến** (§4.7). Khi một tệp thật gặp nhiễu ngoại lai OOD (chạm mic, ho, tiếng động lạ — đúng thủ phạm tạo top-3 tệp thật!), 3 đầu phi tuyến ngoại suy phân kỳ mạnh ($\text{std}(s_0, s_1, s_2)$ lớn, $\min$ nhỏ), còn mối xoá thật được cả 3 đầu đồng thuận ($\text{std}$ nhỏ). Hơn nữa, tệp thật nhiễu thường tạo **chùm nhiều đỉnh rộng/nham nhở**, trong khi mối xoá thật tạo **đỉnh đơn nhọn khu trú**. Phạt bất đồng nhất (`LCB`) + phạt độ rộng/chùm đỉnh kéo riêng các tệp thật top-10 xuống dưới ngưỡng mà giữ nguyên các mối xoá thật đồng thuận!
- **Chỉ tiêu nhắm tới & mức lãi kỳ vọng (tính từ §4.1):**
  - Nguồn: **185 mối xoá bị sót** đã ở trung vị hạng `0,98` của đề cử tệp thật.
  - Chỉ cần kéo 15–25 % số này (**+28 đến +46 mối xoá**) vượt lên trên tệp thật hạng 3 ở cùng ngưỡng P0 0,5 % (giá **0 tệp thật** tăng thêm sau hiệu chỉnh ngưỡng trong fold) $\implies$ **`7b vi` tăng +0,025 đến +0,042** (từ 0,569 lên ~0,595–0,611) và **`Req 10 vi` tăng +0,020 đến +0,033**.
- **Bước 0 (< 30 phút CPU, 0 GPU):** Chạy `scripts_v2/step0_v2_m1_tail_reranker.py` trên bảng đề cử đỉnh hiện có + đường điểm `.npy` (tùy chọn).
  - *Cổng qua:* Trên OOF `natvi` (trung bình 3 nền) chấm đúng bằng **ngưỡng `file-max` 0,5 % theo fold**, bắt thêm ròng **$\ge +18$ mối xoá / nền** (`7b` tăng $\ge +0,015$), tệp `01` bị báo **$\le$ nền + 1** (và không có fold nào vượt quá +1 tệp `01`).
- **Chi phí:** 0 GPU-giờ; **+0,0002 RTF**; RAM < 10 MB.
- **Rủi ro tăng báo nhầm tệp thật:** Trượt phân vị nếu dùng mô hình quá phức tạp $\implies$ khoá cứng `max_depth=2` hoặc Logistic L2 `C ≤ 0,3`, chỉ chọn siêu tham số bằng nested CV trong fold train.
- **Tài liệu tham khảo:** Lakshminarayanan, B. et al. (2017), *Deep Ensembles*, NeurIPS 2017; Boyd, K. et al. (2012), *Accuracy at the Top*, NeurIPS 2012.

---

### Phương pháp 2 (Hạng 2 ROI — Đánh thẳng Trần (b): +0,025–0,029 Req 10 vi của `A1R`)
**Bộ Xếp Hạng Nhóm `A1R` Theo Hàm Biên Xấu Nhất Trơn (`Group Pairwise/Listwise Ranker`) Kèm Ghim Mép Từ `xoa`/`mulcqg` & Độ Khớp Hộp `G6`**
- **Một câu ý tưởng:** Thu hồi 50–65 % trong số **32–42 dòng ghép/nền** mà `A1R` đang chọn sai dù trong 24 đề cử đã có đề cử trúng $\le 500\text{ ms}$ (§4.4), bằng bộ xếp hạng theo nhóm 24 ứng viên tối ưu hàm mục tiêu trơn $u(c) = \text{IoU}(c, g) \cdot e^{-\max(|\Delta s|, |\Delta e|)/0,5}$, bổ sung đặc trưng **độ khớp hộp của đầu ghép dày `G6`** và **điểm cắt `xoa`/`mulcqg` ngay tại cả hai mép `[s, e]`**.
- **Cơ chế & vì sao tránh được lỗi `PP2` vòng 1 (`Req 10 -0,003`, `Req 11 -0,020`):**
  - *Tránh bước nhảy nhị phân phá IoU của `PP2`:* `PP2` hồi quy MSE trên hàm bậc thang `0,65 * I(err <= 0,5)` gây nhiễu cực lớn quanh 500 ms và phá thứ tự IoU (`-0,020`). Hàm $u(c) = \text{IoU} \cdot e^{-\max(|\Delta s|,|\Delta e|)/0,5}$ **trơn, đơn điệu tăng theo IoU và đơn điệu giảm theo mép lệch lớn hơn**, được học bằng **Pairwise Ranking trong từng nhóm 24 ứng viên** kèm đặc trưng tương đối nội nhóm (`feat - max_24(feat)`).
  - *Bỏ SSM lệch kênh (vô dụng do §4.6 copy-move cùng bản ghi) và dùng đúng 2 laser định vị biên đã có sẵn:*
    1. **Biến lỗi 101 FP xoá ở mép ghép (§3.2) thành vũ khí ghim biên cho `A1R`:** Vì 66 % FP xoá rơi trong $\pm 250\text{ ms}$ quanh mép ghép thật, giá trị $\max_{\pm 120\text{ms}} s_{\text{xoa}}(s)$, $\max_{\pm 120\text{ms}} s_{\text{xoa}}(e)$, `min(cut_s, cut_e)` và `mulcqg(s), mulcqg(e)` định vị chính xác điểm cắt của ghép copy-move!
    2. **Độ khớp hộp đầu dày `G6`:** Chính `MK1` dùng `G6` vừa đẩy `Req 10 vi` từ `0,661 → 0,675` (§1); đo trực tiếp sai số khớp hộp `G6(t)` trên `[s, e]` và bước nhảy dốc `G6` tại `s` và `e` cho từng ứng viên trong 24 đề cử.
- **Chỉ tiêu nhắm tới & mức lãi kỳ vọng (tính từ §4.4):**
  - Trần đo được: **32–42 dòng/nền = `+0,025–0,029 Req 10 vi`**.
  - Gỡ được 50–65 % (**+18 đến +26 dòng/nền**) $\implies$ **`Req 10 vi` `+0,013 đến +0,019`**, `Req 11` tụt **$\le 0,003$** (hoặc tăng nhẹ), **giá tệp thật = +0 tuyệt đối**.
- **Bước 0 (< 30 phút CPU, 0 GPU):** Chạy `scripts_v2/step0_v2_m2_a1r_listwise_ranker.py` trên bảng 24 ứng viên `A1R` OOF + đường điểm `G6(t)` và `xoa(t)`.
  - *Cổng qua:* Gỡ ròng **$\ge +16$ dòng trúng $\le 500\text{ ms}$ / nền** (`Req 10 vi` **$\ge +0,0115$**), **`Req 11 vi` tụt $\le 0,004$**, tệp `01` bị báo **$= +0$**.
- **Chi phí:** 0 GPU-giờ; **+0,0005 RTF**; RAM < 10 MB.
- **Rủi ro tăng báo nhầm tệp thật:** **Bằng 0** (chỉ chọn lại biên của dòng ghép đã được P0 giải mã).
- **Tài liệu tham khảo:** Burges, C. (2010), *LambdaMART*, MSR-TR-2010-82; Cao, Z. et al. (2007), *ListNet*, ICML 2007.

---

### Phương pháp 3 (Hạng 3 ROI — Đánh thẳng §4.3: 52 % = 144 mối xoá bị sót là Cross-Fade > 5 ms trong tiếng nói!)
**Bộ Đặc Trưng Chồng Chập Cross-Fade Trong Tiếng Nói Hữu Thanh (`Spectral Cross-Fade Linearity + HNR V-Notch + Hõm -3 dB`) Tách Xoá Mềm Khỏi Đỉnh Nhiễu Tệp Thật**
- **Một câu ý tưởng:** Khai thác đúng bản chất vật lý của **cross-fade 5–50 ms trong tiếng nói hoạt động** (chiếm **144 / 277 mối xoá bị sót** và là đặc sản của `bộ sửa tay`!): trong vài chục ms cross-fade, hai tín hiệu tiếng nói bị **chồng lên nhau** $y(t) = w(t)x_L(t) + (1-w(t))x_R(t)$, tạo chữ ký **tổ hợp lồi phổ** ($\text{CFL}$ thấp) + **hõm V chu kỳ pitch/HNR** + **hõm năng lượng -3 dB** — mang **dấu ngược hẳn** với các đỉnh nhiễu cực trị trên tệp thật `01` (click, ho, va chạm tạo năng lượng mới băng rộng nên $\text{CFL} \gg 1$ và gai năng lượng dương!).
- **Cơ chế & vì sao tránh được lỗi `PP4` & `PP6` vòng 1:**
  - *Tránh lỗi `PP6`:* Không giả định vết cắt nằm trong khoảng nghỉ (chỉ 14/537 ở nghỉ); chạy trực tiếp trên **97,4 % mối xoá nằm trong/sát tiếng nói**!
  - *Tránh lỗi `PP4`:* `PP4` đo gai cứng LPC/đạo hàm pha (bị cross-fade xoá sạch nên AUC đối xứng chỉ 0,715 và 0,46–0,54 với `rút lặng`) và từng mắc lỗi lấy mẫu lệch 5 khung vs 1 khung. Ở đây: (i) đo **tỷ số tuyến tính phổ cross-fade** $\text{CFL}_\delta(t) = \frac{\min_{\alpha \in [0,2;0,8]} \|S(t) - (\alpha S(t-\delta)+(1-\alpha)S(t+\delta))\|_2}{\|S(t+\delta) - S(t-\delta)\|_2 + \epsilon}$ (nhỏ khi cross-fade hai âm vị khác nhau, lớn khi đồng cấu âm tự nhiên trượt formant qua tần số trung gian, và **cực lớn** khi tệp `01` có tiếng ho/click lạ!); (ii) đo hõm V tự tương quan pitch $r_{\max}(t)$ khi 2 chuỗi xung thanh môn lệch pha giao thoa triệt tiêu nhau; (iii) **lấy mẫu hoàn toàn đối xứng 1-đối-1 tại đúng mốc `t` của bảng đề cử**!
  - *Sống qua VoIP & sửa tay:* Nằm gọn trong bao hình phổ tiếng nói 150–3 800 Hz độ rộng 15–50 ms $\implies$ sống qua Opus 14 kbps và đánh trúng `bộ sửa tay`!
- **Chỉ tiêu nhắm tới & mức lãi kỳ vọng (tính từ §4.1 & §4.3):**
  - Nguồn: **144 mối xoá cross-fade > 5 ms bị sót** (trong đó phần lớn nằm trong 185 mối điểm cao).
  - Ghép 12 đặc trưng này vào bộ xếp hạng đề cử (PP1) giúp cứu **+20 đến +38 mối xoá cross-fade** $\implies$ **`7b vi` `+0,018 đến +0,034`**, **`Req 10 vi` `+0,014 đến +0,027`**, **`Bộ sửa tay` `+6 đến +12 điểm %`**.
- **Bước 0 (< 1,5 giờ CPU, 0 GPU):** Chạy `scripts_v2/step0_v2_m3_crossfade_superposition.py` trích 12 đặc trưng **đối xứng hoàn toàn** tại đúng tâm `t` của các đề cử (chỉ đọc $\pm 150\text{ ms}$ wav quanh mỗi đỉnh $\implies$ cực nhanh!).
  - *Cổng qua:* AUC **đối xứng** tách `xoá cross-fade > 5 ms` khỏi **top-5 % đề cử `01` khó nhất** đạt **$\ge 0,70$** (ngẫu nhiên = 0,50 trên tập đuôi khó nhất), và khi ghép vào `logit_w2v` tăng **`7b vi` $\ge +0,012$** ở tệp `01` $\le$ nền + 1.
- **Chi phí:** 0 GPU-giờ; **+0,004 RTF** (< 1 ms/đỉnh); RAM < 20 MB.
- **Rủi ro tăng báo nhầm tệp thật:** Nguyên âm đôi nhanh trong tiếng Việt có thể có $\text{CFL}$ thấp $\implies$ luôn ghép cặp điều kiện $\|S_+ - S_-\|$ lớn + hõm V pitch-ACF và học đối kháng trực tiếp trên đỉnh `file-max` tệp `01`.
- **Tài liệu tham khảo:** Yan, Q. et al. (2019), *IEEE TIFS*; Pan, X. et al. (2012), *ICASSP*.

---

### Phương pháp 4 (Hạng 4 ROI — Đánh thẳng Trần (a) + Cross-Fade + `vi VoIP 0,45` bằng Học Biểu Diễn Đuôi Không Học Thuộc Lòng!)
**Tinh Chỉnh Đầu Phân Loại Đuôi Cực Trị Trên Embedding `w2v-BERT` Đóng Băng Với Mixup Đuôi `01` & Tăng Trọng Số Cross-Fade / VoIP `vi`**
- **Một câu ý tưởng:** Sửa tận gốc lý do hàm mất mát `file-max / pAUC` chết sau 200 bước (§4.9) bằng cách **đóng băng toàn bộ thân + LoRA `w2v-BERT`** và chỉ huấn luyện một **đầu cổ chai nhỏ (`D → 64 → 1`, Dropout 0,4, ~65K tham số)** bằng hàm mất mát **Pairwise Top-Tail Margin** giữa toàn bộ `xoá 03` (trọng số $2\times$ cho `cross-fade > 5 ms`) với **top-15 % đỉnh `file-max` tệp thật được tăng cường bằng Embedding Mixup** (trộn lồi các cặp đỉnh đuôi `01` tạo ra miền đuôi liên tục không thể học thuộc lòng!).
- **Cơ chế & vì sao tránh được lỗi §4.9 (`file-max LoRA`) và `PP7` vòng 1:**
  - *Tránh học thuộc 3 tệp (§4.9):* Giảm tham số học từ hàng triệu xuống ~65K, mở rộng tập âm khó từ 3 tệp lên **~70–100 đỉnh `file-max` `01` mỗi fold + Mixup $\tilde{\mathbf{h}} = \lambda \mathbf{h}_{01,a} + (1-\lambda)\mathbf{h}_{01,b}$ + nhiễu Gaussian**, ghép 4 lát cắt `[trái 200ms, tâm 80ms, phải 200ms, phải − trái]` từ embedding đóng băng nên học trực tiếp tương phản biên + chồng chập cross-fade trong không gian ngữ nghĩa/âm học mà **không tốn thêm RTF thân mạng**.
  - *Tránh lỗi cổng bất khả thi của `PP7`:* Vì §4.8 chỉ ra **chỉ `xoá vi` tụt xuống `0,45 ± 0,15`** trên VoIP mô phỏng (còn `thay = 1,02`, `xoá en = 1,00`), phiên bản kèm VoIP chỉ áp cho **`xoá vi`** với cổng hoàn toàn khả thi (`0,45 → ≥ 0,55`).
- **Chỉ tiêu nhắm tới & mức lãi kỳ vọng (tính từ §4.1, §4.3, §4.8):**
  - Nguồn: 185 mối xoá điểm cao (đặc biệt 144 cross-fade) + nhánh `xoá vi` VoIP.
  - Cứu thêm **+25 đến +50 mối xoá** ở ngưỡng P0 0,5 % $\implies$ **`7b vi` `+0,022 đến +0,042`**, **`Req 10 vi` `+0,018 đến +0,034`**; trên nhánh có bổ sung embedding VoIP `vi`, tỷ số giữ vết `xoá vi` qua VoIP mô phỏng tăng từ **`0,45 → 0,56–0,64`**.
- **Bước 0 (< 1,5 giờ trên 1 GPU, ~2 GB VRAM):** Chạy `scripts_v2/step0_v2_m4_frozen_tail_head.py` trên cache embedding `[h_left, h_center, h_right]` của các đề cử OOF `natvi`.
  - *Cổng qua:* Loss đuôi trên tập train **duy trì > 0,05** lúc hội tụ (chứng minh không học thuộc lòng như §4.9!), OOF `7b vi` tăng **$\ge +0,015$** ($\ge +18$ mối xoá ròng ở 0,5 % file-FPR), tệp `01` bị báo **$\le$ nền + 1**.
- **Chi phí:** **0,5–1,5 GPU-giờ** (VRAM < 2 GB); **+0,0005 RTF** (1 lớp MLP 65K); RAM < 5 MB.
- **Rủi ro tăng báo nhầm tệp thật:** Overfit đuôi trên 465 tệp train $\implies$ kiểm soát chặt bằng early stopping theo validation Recall@0,5%FPR, Mixup $\alpha=0,4$, Dropout $0,4$, Weight Decay $10^{-2}$.
- **Tài liệu tham khảo:** Zhang, H. et al. (2018), *Mixup*, ICLR 2018; Yuan, Z. et al. (2021), *Large-scale Robust Deep AUC Maximization*, ICCV 2021.

---

### Phương pháp 5 (Hạng 5 ROI — Khai thác §4.6 [Copy-Move], §3.2 [101 FP mép ghép] & §4.5 [73–85 ca sai loại])
**Bộ Phân Định Ghép–Xoá Theo Bản Chất Copy-Move Nội Tệp, Mật Độ Nội Miền `G6` & Đối Xứng Hai Biên (Khắc Phục Lỗi `PP1b` & Cổng 2 Tệp Bộ Thực Tế)**
- **Một câu ý tưởng:** Sửa thẳng lý do `PP1b` chỉ tăng `+0,0033` (và NMS có điều kiện làm rớt 2 tệp ở bộ thực tế) bằng cách bỏ hoàn toàn đặc trưng lệch kênh MFCC (vô nghĩa do **100 % ghép OOF là copy-move cùng bản ghi**, §4.6!) và phân định dòng ghép thật vs xoá giả bằng **3 tín hiệu đúng bản chất copy-move**: **(1) độ dày nội miền `G6`**, **(2) đối xứng điểm cắt ở CẢ HAI biên `[t1, t2]`**, và **(3) độ khớp bản sao copy-move nội tệp** — kèm cổng dập bất đối xứng siêu bảo thủ ($P(\text{đảo ghép thật}) \ge 0,90$).
- **Cơ chế & vì sao tránh được lỗi `PP1` / `PP1b` / §4.9:**
  - *Tránh no-op của `PP1`:* Chạy trên dòng ghép đã giải mã `[t1, t2]` (giống `PP1b`).
  - *Tránh dập nhầm xoá thật của `PP1b` (174 dòng bị dập mà đa số là xoá đúng!):* Một đoạn ghép copy-move thật có (a) đầu ghép dày `G6` dương đều xuyên suốt nội miền `[t1, t2]`, (b) điểm cắt (`xoa`/`mulcqg`) ở **cả hai đầu** $t_1$ và $t_2$ (trừ khi sát mép tệp), và (c) bản sao âm học ở chỗ khác trong cùng tệp (nếu là copy-paste). Ngược lại, một mối `xoá` bị cột `ghép` bắn nhầm chỉ có 1 điểm cắt sắc và `G6` tắt nhanh khỏi điểm cắt.
  - *Khóa an toàn chống rớt tệp ở bộ thực tế (`ô kênh gốc`):* Chỉ dập dòng `xoá` gần biên $t_1, t_2$ khi $P(\text{ghép thật}) \ge 0,90$ (hiệu chỉnh trên fold train sao cho tỷ lệ dập nhầm trên **tệp thuần xoá $\le 1\,\%$**, tức tối đa 0–1 tệp!). Đồng thời cứu chiều ngược (`xoá→ghép` 27–35 dòng): khi dòng `ghép` có $P(\text{ghép thật}) \le 0,15$ mà nằm đè trên đỉnh `xoá` cận ngưỡng thì chuyển nhãn về `xoá`.
- **Chỉ tiêu nhắm tới & mức lãi kỳ vọng (tính từ §3.2 & §4.5):**
  - Nguồn: **101 FP xoá** nằm cách mép ghép thật $\le 250\text{ ms}$ + **27–35** `xoá→ghép` + **46–50** `ghép→xoá`.
  - Dập sạch **55–70 FP mép ghép** (mất $\le 5$ TP xoá thật) $\implies$ **`7b vi` `+0,020 đến +0,032`**; chuyển đúng 12–18 ca sai loại $\implies$ **`Req 10 vi` `+0,009 đến +0,015`**.
- **Bước 0 (< 45 phút CPU, 0 GPU):** Chạy `scripts_v2/step0_v2_m5_copymove_g6_disambiguator.py` trên bảng dòng ghép/xoá đã giải mã + `G6(t)` + `xoa(t)` + wav (tùy chọn tính `cm_twin`).
  - *Cổng qua:* **`7b vi` $\ge +0,015$**, `Req 10 vi` $\ge +0,000$, tỷ số **`FP bị dập / TP bị dập $\ge 6,0$`** (so với ~1,0 của `PP1b`!), số tệp thuần `xoá` bị rớt **$\le 1$ tệp toàn OOF**, tệp `01` **$= +0$**.
- **Chi phí:** 0 GPU-giờ; **+0,002 RTF**; RAM < 30 MB.
- **Rủi ro tăng báo nhầm tệp thật:** **Bằng 0** (nhánh dập chỉ giảm dòng trên tệp đã có ghép; nhánh chuyển loại giữ nguyên số tệp bị báo ở `Req 4`).
- **Tài liệu tham khảo:** Yan, Q., Yang, R., & Huang, J. (2019), *IEEE TIFS*; Moussa, D. et al. (2023), *SigPointer*, Interspeech.

---

### Phương pháp 6 (Hạng 6 ROI — Mở ⅓ = 92 mối xoá thiếu đề cử Tầng 1 + Chặn 3 tệp `01` của `LEN` ở `en`)
**Mở Rộng Hợp Đề Cử Tầng 1 (`z_tang1` Nới Lỏng + Đỉnh Cross-Fade) & Cổng Xác Nhận Mềm Cho Riêng Biên Yếu Của `LEN`**
- **Một câu ý tưởng:** Bơm thêm ứng viên cứu một phần trong **~92 mối xoá vi hiện hoàn toàn không có đề cử Tầng 1** (§3.1) bằng hợp của cực đại cục bộ `z_tang1` mở rộng (hạng $K+1 \dots K+8$) + top-2 đỉnh Cross-Fade (PP3), đưa qua bộ lọc đuôi cực trị PP1; đồng thời dùng cổng xác nhận mềm (`w2v > p80` chỉ cho các dòng `LEN` có biên độ `zg` sát ngưỡng) để cắt 2 trong **3 tệp thật báo nhầm riêng do `LEN` ở `en`** (§3.4) mà không đụng tới nền `z_tang1` (tránh lỗi `PP3`).
- **Cơ chế & vì sao tránh được lỗi `PP3` vòng 1 (`7b vi -0,031`, `Req 10 en -0,048`):**
  - Không bao giờ chạm hay nén `z_tang1` (vốn làm san phẳng đỉnh do sàn clip `-13,82`).
  - Giữ nguyên các dòng `LEN` mạnh (`zg` cao rõ rệt, chiếm 12–13 % recall `xoá`), **chỉ** yêu cầu `w2v` tối thiểu trên phân vị `p80` của đề cử `01` đối với **nhóm dòng `LEN` biên yếu** (nơi phát sinh 3 tệp thật báo nhầm của `LEN` ở `en` và 1 ở `vi`).
- **Chỉ tiêu nhắm tới & mức lãi kỳ vọng (tính từ §3.1 & §3.4):**
  - *Nhánh A (đề cử `vi`):* Phủ thêm 35–45 trong 92 mối thiếu đề cử, sau `w2v` + PP1 thu ròng **+15 đến +22 mối xoá** $\implies$ **`7b vi` `+0,014 đến +0,022`**, **`Req 10 vi` `+0,011 đến +0,016`**.
  - *Nhánh B (lọc biên yếu `LEN` trên `en`):* Giảm **1,5–2 tệp `01` / nền** ở `en` (`Req 4 en`: `2,78 % → ~2,45 %`, $P(\le 3\,\%)$ từ `0,64 → ~0,82`), `7b en` tụt $\le 0,004$.
- **Bước 0 (< 1 giờ CPU, 0 GPU):** Chạy `scripts_v2/step0_v2_m6_proposal_recall_and_len_gate.py`.
  - *Cổng qua:* (A) Nới đỉnh `z_tang1` + đỉnh Cross-Fade phủ thêm **$\ge 25$ trong ~92 mối thiếu đề cử** với $\le 4$ cửa sổ thêm/tệp; (B) Lọc biên yếu `LEN` giảm **$\ge 1,5$ tệp thật `en` / nền** trong khi `7b en` tụt **$\le 0,004$**.
- **Chi phí:** 0 GPU-giờ ở Bước 0 (khi chạy thực tế thêm ~3 cửa sổ `w2v`/tệp — chấp nhận được vì P0 không đặt trần RTF); RAM không đổi.
- **Rủi ro tăng báo nhầm tệp thật:** Mở thêm cửa sổ đề cử trên tệp `01` có thể làm lộ đỉnh `w2v` mới $\implies$ chỉ mở đề cử sau khi PP1 (`LCB`) đã qua cổng và đo trực tiếp ngưỡng `file-max` 0,5 % trên toàn bộ cửa sổ mới.
- **Tài liệu tham khảo:** Yang, R. et al. (2012), *ACM TOMCCAP*.

---

## 3. Danh sách 6 Script Bước 0 vòng 2 (trong `scripts_v2/`)

Tất cả script nằm tại `/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm/p4_gemini_1212/scripts_v2/`, chỉ dùng `numpy / pandas / scikit-learn / scipy / torch`, **không tự sinh dữ liệu giả**, **lấy mẫu dương/âm hoàn toàn đối xứng**, và in trực tiếp từng chỉ số trong cổng Bước 0:

1. `step0_v2_m1_tail_reranker.py` — PP1: Tail Reranker trên bảng đề cử đỉnh (`LCB` + hình thái đỉnh + học trên mọi `file-max` tệp `01`).
2. `step0_v2_m2_a1r_listwise_ranker.py` — PP2: `A1R` Group Pairwise Ranker trên $u(c) = \text{IoU} \cdot e^{-\max(|\Delta s|,|\Delta e|)/0,5}$ + ghim biên `xoa`/`mulcqg` & khớp hộp `G6`.
3. `step0_v2_m3_crossfade_superposition.py` — PP3: 12 đặc trưng chồng chập Cross-Fade (`CFL`, `HNR V-Notch`, hõm `-3 dB`, nhòe entropy) lấy mẫu đối xứng 1-1 tại mốc đề cử `t`.
4. `step0_v2_m4_frozen_tail_head.py` — PP4: Đầu cổ chai trên embedding `w2v-BERT` đóng băng với Mixup đuôi `01` & trọng số $2\times$ cho cross-fade > 5 ms.
5. `step0_v2_m5_copymove_g6_disambiguator.py` — PP5: Phân định ghép–xoá theo `G6` nội miền + đối xứng 2 biên + `cm_twin` copy-move nội tệp.
6. `step0_v2_m6_proposal_recall_and_len_gate.py` — PP6: Kiểm toán nới đề cử Tầng 1 trên ~92 mối thiếu đỉnh + cổng xác nhận mềm biên yếu `LEN`.

---

## 4. Năm câu hỏi cần đo thêm trên OOF `natvi` / `naten` (kèm quyết định phụ thuộc)

1. **Chân dung top-20 đỉnh `file-max` tệp thật `01` vs 185 mối xoá bị sót có điểm cao (trên bảng đề cử `natvi`):** Trung bình/trung vị của `std(logit_w2v_s0..s2)`, `min(s0..s2)` và nguồn gốc (hội thoại ngoài miền / `rút lặng` / tiếng động đột ngột / thoại bình thường) của **top-20 tệp thật mạnh nhất** khác gì so với **185 mối xoá điểm cao**?
   - *Đổi quyết định nào:* Nếu `std(s0..s2)` và `min` phân tách rõ $\implies$ **PP1 (`LCB`) ăn điểm ngay ở 0 GPU**. Nếu cả 3 đầu đồng thuận sai trên cùng một kiểu âm thanh `01` $\implies$ dồn ưu tiên sang **PP3 (Cross-Fade vật lý)** và **PP4 (Mixup Tail Head)**.
2. **Bản chất copy-move của `ghép` trong OOF (`natvi`): «copy-paste» (còn bản gốc trong tệp) hay «cut-move» (không còn bản sao)?** Và trên 32–42 dòng `A1R` chọn sai (§4.4), ứng viên trúng $\le 500\text{ ms}$ có độ khớp `G6` và `max(score_xoa)` tại 2 mép cao hơn ứng viên `A1R` đang chọn không?
   - *Đổi quyết định nào:* Nếu đa số là copy-paste $\implies$ bật `cm_twin` trong **PP5**; nếu là cut-move không còn bản sao $\implies$ bỏ `cm_twin`, tập trung 100 % vào **`G6` nội miền + đối xứng 2 biên cắt** ở **PP2 & PP5**.
3. **Vị trí của ~92 mối xoá chưa có đề cử Tầng 1 (§3.1) trên đường `z_tang1(t)` gốc:** Trong ~92 ca đó, bao nhiêu ca là cực đại cục bộ đứng hạng `K+1 .. K+10` (chỉ bị cắt do trần số đỉnh/ngưỡng Tầng 1) và bao nhiêu ca thực sự phẳng lì không có cực đại cục bộ trong $\pm 0,5\text{ s}$?
   - *Đổi quyết định nào:* Nếu $\ge 40/92$ nằm ở hạng `K+1..K+10` $\implies$ chạy **PP6 nhánh A** ngay; nếu đa số phẳng lì $\implies$ phải quét **PP3 (Cross-Fade)** toàn tệp để sinh đề cử mới cho `w2v-BERT`.
4. **Thủ phạm thật gây chênh lệch giữa VoIP mô phỏng (`en xoá 1,00`, `thay 1,02`) và kênh app thật (`en xoá ×0,28–0,48`, `thay Zalo ×0,54`):** Khi đưa tập val OOF qua riêng từng biến đổi: (a) khử ồn thần kinh (RNNoise / DeepFilter), (b) băng hẹp 3,4 kHz / AMR-NB, (c) thu lại qua RIR phòng vang + AGC mạnh, thành phần nào kéo `en xoá` từ `1,00` xuống `~0,40` và `thay` từ `1,02` xuống `~0,55`?
   - *Đổi quyết định nào:* Xác định đúng phép tăng cường cần đưa vào vòng học sau để kéo **`mối thay Zalo` từ ×0,54 vượt ×0,60**, đồng thời chốt dứt khoát trần vật lý cho `mối xoá app`.
5. **Giải phẫu cú vọt `3 / 3 / 6` tệp thật bị báo của Seed 3 cột `ghép` (`vi`, §3.4):** 3 tệp thật dôi thêm ở Seed 3 rơi tập trung vào 1 fold hay rải đều 5 fold, và do thành phần nào (`FT-4v`, `HGB`, `Zipformer`, `Whisper`, `w2v ghép`) bắn đỉnh trên 3 tệp đó?
   - *Đổi quyết định nào:* Biết chính xác có cần áp cùng cơ chế phạt bất đồng nhất (`LCB` / kiểm soát đuôi của PP1) sang cột **`ghép`** để kéo `Req 4 vi` từ 2,74 % (P=0,69) về sàn cấu trúc ~2,24 % (P ≈ 0,88) hay không.
