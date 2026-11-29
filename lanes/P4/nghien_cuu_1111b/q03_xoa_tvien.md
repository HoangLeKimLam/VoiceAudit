# q03_xoa_tvien — thành viên khác nền CÓ TINH CHỈNH cho KÊNH XOÁ (7b vi / en)

Khoá q03, đợt n1111b, 11/11/2026 tối. Chỉ nghiên cứu: không học, không GPU. Có một job CPU chỉ suy luận (`00_q03_xoa_tvien_p3`, 18 phút, rc 0).

**Thăm dò của khoá:**
- Mã và số thô ở scratchpad `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111b/q03_xoa_tvien/`.
- `p1.py`, `p2.py`: dùng dự đoán có sẵn của m01. Chỉ phủ ứng viên xoá trùng ứng viên ghép (33–50 %). Chỉ để tham khảo, có lệch phủ.
- `p3.py` (job): chấm **mọi** ứng viên kênh xoá bằng mô hình đã học của m01. A1 = whisper, đủ 5 fold. A2Z = Zipformer, fold 0–3 (fold 4 học xong sau khi job chạy).
- `p4.py` → `p4.out`: phân tích.
- Kiểm khớp: trên 356 / 289 ứng viên trùng, điểm p3 khớp dự đoán có sẵn của m01 với lệch logit tối đa 0,014 / 0,030.

**Không dùng:** bộ nghe, lockbox, `p4_suatay_claude`, `ghep_thu`.

## 0. Kết luận ngắn
1. **Thành viên ghép của m01 mang sẵn tín hiệu xoá.** Hai thành viên này chỉ học nhãn GHÉP (mối xoá là nhãn âm khi học). Dù vậy, trên ứng viên kênh xoá:
   - AUC 0,79–0,88;
   - corr với điểm hiện tại 0,41–0,57;
   - trong **dải cao** chúng tách tốt hơn chính điểm hiện tại: Zipformer vi 0,847 / 0,873 so với 0,800 / 0,797.
   
   Gộp muộn (λ = 0,5 đặt trước, ngoài HGB), Δ TPR mức tệp trên dải 0,2–2 %:
   - **vi:** Zipformer **+0,12 / +0,16** (P > 0 = 0,95 / 0,98);
   - **en:** A1 + A2Z +0,11 / +0,08 (P 0,97 / 0,92).
2. **Vì sao khác k05 (whisper đóng băng vào HGB, −0,012):** khác ở ba điểm cùng lúc (§3):
   - có tinh chỉnh: AUC ứng viên 0,85 so với 0,64;
   - dải cao tốt hơn nền: 0,81–0,87 so với 0,59;
   - gộp ngoài HGB.
3. **Ước lượng (sau khi co 0,5–0,8× theo kinh nghiệm chuyển probe → chính thức):**
   - 7b vi TB 0,343 → **0,40–0,47**;
   - 7b en 0,453 → **0,49–0,55**;
   - Req 10 xoá đi theo recall: vi 0,22 → 0,28–0,33.
   
   **P(7b ≥ 0,65): vi ≈ 2 %, en ≈ 5–8 %.** Thiếu bao nhiêu thì ở §6.
4. **Đề xuất xếp hạng:**
   - **X0** (0 GPU): mượn A2Z / A1 làm thành viên kênh xoá.
   - **X1** (≈ 1 GPU-giờ tới cổng): đầu xoá riêng trên encoder Zipformer (đa nhiệm ghép + xoá).
   
   Thêm RTF ≈ **+0,005–0,01** (4 nhân), nằm trong 0,04 còn lại sau A1.

## 1. Chẩn đoán từ số có sẵn

| quan sát | số | nguồn |
|---|---|---|
| 7b @ 0,5 % TB 3 seed | vi 0,343 (R 0,19–0,24, P 0,75–0,81); en 0,453 | m10 §1.1 |
| phân rã mốc xoá vi / en | bắt 22 / 32 %; **có ứng viên mà chấm thấp 55 / 55 %**; không ứng viên 23 / 13 % | m10 §1.3 |
| lượng mốc chấm thấp phải cứu để chạm 0,65 (f\*) | vi 0,46–0,50, en 0,29–0,44 | m10 §2 |
| nới ngân sách ×10 (5 %) | vi 0,47–0,50, en 0,62–0,64 | m10 §1.2 |
| crossfade ≥ 20 ms | 40 % số mốc vi, bắt 9–15 %. Bắt hết mọi mốc cắt cứng / fade 5 ms đã đề cử thì trần vẫn ≈ 0,61 | m03 §1.2 |
| dữ liệu ô yếu (m04) | pilot fold 0: ô yếu vi +1,0 điểm (dưới sàn nhiễu ±11) | #171; chấm 5 fold seed 0 đang chạy |
| whisper đóng băng → HGB xoá (k05) | AUC ứng viên 0,864 → 0,865; 7b vi −0,012 / −0,024; dải 1/10 ô dương | N1011_K05_XOA_VI.md |
| m01 A1 (ghép vi) | dải đuôi ghép +0,043 → 7a +0,045. Probe dải và 7a chính thức khớp ×1,0 | #172 / #173 |

⇒ Lỗ chính là **thứ hạng của ứng viên đã có so với đỉnh giả trên tệp thật** (55 % số mốc). Đây đúng là chỗ mà một thành viên có đuôi độc lập tác động, như m01 đã làm cho ghép.

## 2. Thăm dò mức ứng viên / tệp (p3 + p4; OOF theo fold người nói)

**Giao thức:**
- Ứng viên lấy từ bảng m03 (`bang.pkl`): đỉnh cột xoá của nền ft4v / ft4vs1, natvi / naten `goc`.
- Dương: cách mốc xoá ≤ 0,1 s. Âm: ứng viên trên tệp thật; vi bỏ VSS.
- s = logit cột xoá vft4v / vft4vs1.
- Thành viên = logit của mô hình m01, chạy trên cửa sổ quanh **ứng viên xoá**. Mô hình của fold k chấm tệp fold k, nên đây là OOF.
- Gộp: s + λ·z. z dịch / co theo trung vị và p99 của âm ở fold khác (cùng công thức `a1.gop`). λ = 0,5 đặt trước; λ = 1 chỉ báo.
- Mức tệp: tệp thật lấy max ứng viên, tệp sửa lấy max ứng viên dương. TPR lấy TB trên 6 mức FPR chia log từ 0,2 % đến 2 %.
- Bootstrap 300 lần theo người nói.
- Đây là **proxy**, không có giải mã hay verify khác. Với khoảng 200–270 tệp thật, mức 0,5 % chỉ tương ứng 1–2 tệp, nên rất nhiễu.

| nền · lang | thành viên (phủ) | AUC mới / s | corr | AUC dải cao mới / s | Δ dải λ 0,5 (SE, P > 0) | Δ dải λ 1 | Δ theo fade: f0 · f5 · f ≥ 20 (λ 0,5) |
|---|---|---|---|---|---|---|---|
| ft4v vi | A1 whisper (1,00) | 0,857 / 0,867 | 0,52 | 0,811 / 0,799 | +0,000 (0,035; 0,56) | −0,032 | +0,02 · −0,02 · −0,02 |
| ft4v vi | **A2Z Zipformer** (0,84) | 0,854 / 0,866 | 0,41 | **0,847 / 0,800** | **+0,122** (0,068; **0,95**) | +0,154 | +0,16 · +0,14 · **+0,07** |
| ft4v vi | A1 + A2Z | 0,895 / 0,866 | 0,52 | 0,869 / 0,800 | +0,054 (0,049; 0,90) | +0,069 | +0,07 · +0,07 · +0,02 |
| ft4vs1 vi | A1 | 0,863 / 0,871 | 0,52 | 0,812 / 0,792 | +0,045 (0,037; 0,91) | +0,042 | +0,07 · +0,03 · +0,01 |
| ft4vs1 vi | **A2Z** | 0,860 / 0,872 | 0,41 | **0,873 / 0,797** | **+0,180** (0,072; **0,98**) | +0,247 | +0,22 · +0,21 · **+0,11** |
| ft4vs1 vi | A1 + A2Z | 0,905 / 0,872 | 0,53 | 0,890 / 0,797 | +0,109 (0,052; 0,99) | +0,167 | +0,14 · +0,12 · +0,06 |
| ft4v en | A1 | 0,877 / 0,921 | 0,57 | 0,850 / 0,814 | +0,092 (0,072; 0,88) | +0,101 | +0,10 · +0,10 · +0,08 |
| ft4v en | A2Z | 0,800 / 0,921 | 0,44 | 0,746 / 0,823 | +0,099 (0,070; 0,88) | +0,023 | +0,09 · +0,18 · +0,06 |
| ft4v en | **A1 + A2Z** | 0,882 / 0,921 | 0,57 | 0,847 / 0,823 | **+0,115** (0,059; **0,97**) | +0,164 | +0,13 · +0,16 · +0,08 |
| ft4vs1 en | A1 | 0,864 / 0,918 | 0,57 | 0,832 / 0,822 | +0,031 (0,052; 0,77) | +0,030 | +0,04 · +0,03 · +0,02 |
| ft4vs1 en | A2Z | 0,785 / 0,910 | 0,41 | 0,726 / 0,816 | +0,027 (0,050; 0,81) | −0,001 | +0,04 · +0,06 · −0,00 |
| ft4vs1 en | **A1 + A2Z** | 0,865 / 0,910 | 0,55 | 0,819 / 0,816 | **+0,071** (0,051; 0,92) | +0,129 | +0,08 · +0,10 · +0,05 |

Nền dải: vi 0,30 / 0,21 (phủ A2Z: 0,29 / 0,19); en 0,29–0,34.

**Đọc bảng:**
- **vi: Zipformer là thành viên đúng, whisper thì không.**
  - Cùng chiều với cổng A-0 ghép của m01: AUC đuôi Zipformer 0,795 so với vft4v 0,743.
  - Cộng thêm whisper làm loãng phần lãi ở vi. Vì thế vi đặt trước = **A2Z riêng**.
- **en: hai thành viên gộp tốt nhất,** cả 2 nền đều dương. Trên en, A2Z riêng có dải cao kém nền (0,73–0,75).
- **Lần đầu có tín hiệu nâng được nhóm crossfade ≥ 20 ms:** vi +0,07 / +0,11. Nhưng nhóm này vẫn chỉ 0,22–0,27, xa nhóm cắt cứng (0,45–0,51 sau gộp). Bài học m03 vẫn đúng: crossfade là phần khó nhất.
- **Kiểm lệch phủ:** p2 chỉ dùng ứng viên có sẵn dự đoán (phủ 33–50 %) và ra cùng chiều. vi A2Z +0,14 / +0,15; en A1 +0,19 / +0,08; vi A1 ≈ 0. Kết luận không do cách phủ.

## 3. Vì sao bản có tinh chỉnh khác k05 / m03 (whisper đóng băng vào HGB xoá)

| | k05 whisper đóng băng → cột HGB | thành viên có tinh chỉnh, gộp muộn (đo ở đây) |
|---|---|---|
| AUC ứng viên xoá vi | probe 0,64–0,66 | 0,85–0,86 (A2Z, A1) |
| AUC trong dải cao (vùng quyết định ngưỡng) | ≈ 0,59 (m01 P2, cùng loại probe) | **0,81–0,87, cao hơn s (0,79–0,80)** |
| cách đưa vào | 1 cột trong 44 cột HGB. HGB học log-loss trên thân phân bố, nên AUC 0,864 → 0,865 | z cộng thẳng vào logit **sau** HGB. Đuôi tệp thật của thành viên (corr 0,41) cắt đuôi chung |
| kết quả | 7b vi −0,012 / −0,024 | dải +0,12 / +0,18 (A2Z vi) |

**Cơ chế:**
1. **Tinh chỉnh trên nhãn mối.** Encoder học đúng đại lượng cần (mối ghép / nối của bộ sinh). Probe tuyến tính trên PCA32 của biểu diễn ASR không làm được việc này.
2. **Mối xoá về vật lý là một mối nối** A|C cùng người, cùng phiên. Nó giống mối ghép «thay» nhưng không có đoạn lạ. Vì vậy thành viên học ghép vẫn bắt được, dù khi học mối xoá bị gán nhãn **âm**. Số trên vì thế là **cận dưới** của một thành viên học riêng cho xoá. Đây là suy đoán có cơ sở, chưa đo.
3. **Gộp muộn giữ được tính độc lập của đuôi;** HGB thì bỏ cột yếu. Đây cũng là bài học của m01 so với k01.

## 4. Ý tưởng (xếp hạng)

| # | ý | khác hướng đã đóng | chi phí | xếp |
|---|---|---|---|---|
| **X0** | **Mượn thành viên ghép cho kênh xoá.** Chạy A2Z (vi) / A1 + A2Z (en) đã học của m01 trên đỉnh cột xoá của vft4v / s1 / s2, rồi gộp muộn cột 1 với λ = 0,5 | k05: đóng băng, trong HGB. Ở đây có tinh chỉnh, ngoài HGB, có cả en | **0 GPU**; CPU ≈ 1–1,5 h suy luận (3 job ≤ 20 phút, chia theo fold) | **làm trước** |
| **X1** | **Đầu xoá riêng trên encoder Zipformer**, đa nhiệm: đầu ghép + đầu xoá trên cùng encoder, cửa sổ 2 s quanh ứng viên cột 0 ∪ cột 1, nhãn `yx` cho đầu xoá. Học lại 5 fold theo `a2z.py` (bản chép) | Chưa ai học encoder khác nền với nhãn xoá. RTF dùng chung với A2Z ghép | ≈ 1 GPU-giờ tới cổng (fold 0); ≈ 1,5 GPU-giờ cho 5 fold (17 phút / fold, 2,5 GB) | **làm nếu X0 qua** |
| X2 | whisper đầu xoá riêng | vi: A1 ≈ 0 ở đây ⇒ thấp | 0,6 GPU-giờ | thấp (chỉ en) |
| X3 | Thành viên thứ 3 (ViP-VL, BEST-RQ 17 k giờ vi, Apache) | m01 dự phòng; khung 80 ms thô | ≥ 1 ngày mã | thấp |

## 5. Cách làm trong khung P4

**X0:**
- **Ứng viên:** đỉnh cột 1 > sàn (giống `dinh`, kênh 1) của vft4v / vft4vs1 / vft4vs2 trên mọi tệp natvi / naten `goc`. Đây là hợp các seed, giống `a1.ung`.
- **Suy luận:** `p3.py` mở rộng với `m_f{fold}.pt` A1 / A2Z (đủ 5 fold A2Z khi `50_m01_a2z_du` xong). Mỗi tệp chỉ dùng mô hình của fold của nó.
- **Gộp:** bản chép `a1.gop` cho **cột 1**, áp cả vi và en. λ = 0,5 cố định, z theo fold. vi dùng A2Z; en dùng TB z(A1, A2Z).
- **Nền so sánh = STACK** (vft4v + m01 A1 + giải mã A1 + A2). Chỉ đổi cột 1.
- Chấm bằng `ghep_thu` @ 0,5 % + dải 0,2–2 %, 3 seed (job `30_`).

**X1:**
- Thêm `yx` vào nhãn và đầu thứ hai, loss = BCE(ghép) + BCE(xoá).
- Bảng ứng viên phải lấy hợp cột 0 ∪ cột 1. Hiện `ung.pkl` chỉ có đỉnh cột 0, nên cần thêm khoảng 1 k cửa sổ / fold.
- Nếu đầu ghép giữ AUC ứng viên ≥ 0,85 thì **thay** A2Z ghép, không tốn thêm RTF.

**RTF** (4 nhân; cpu-s / ứng viên đo trong job p3 trên máy tải ≈ 41, nên số đã bi quan):
- p3: 2 710 ứng viên × (A1 + A2Z) mất 1 107 s, trừ khoảng 60 s nạp mô hình ⇒ ≈ 0,38 cpu-s / ứng viên; ước riêng A2Z ≈ 0,23.
- Ứng viên cột xoá trên tệp thật vi: 0,084 / s (k05).

| cấu hình | RTF 1 luồng | RTF 4 nhân |
|---|---|---|
| X0 vi chỉ A2Z | 0,084 × 0,23 ≈ 0,019 | **≈ 0,005** |
| X0 en A1 + A2Z | 0,084 × 0,38 ≈ 0,032 | **≈ 0,008** |

- Ngân sách: 0,06 − 0,02 (A1) = 0,04. Nếu Zipformer ghép (`N1111_M01_A2Z`) cũng được nhận, cộng ≈ +0,02–0,03 (ước của m01, chưa đo `rtf`), tổng ≈ 0,05–0,06: **sát**.
- X1 dùng chung encoder nên cửa sổ trùng (33–50 % ứng viên xoá trùng ứng viên ghép trong ±2 khung) không phải chạy lại.
- Phải đo RTF thật trên máy rảnh trước khi nhận.

## 6. Ước lượng (có căn cứ) và xác suất đạt P0

**Quy đổi:**
- ΔR ≈ 0,85 × Δ dải: tỉ lệ R / dải của nền là 0,77–0,90.
- 7b = 2PR / (P + R), giữ P (vi 0,75–0,81, en ≈ 0,85).
- Co probe → chính thức 0,5–0,8×. Lý do: proxy không có giải mã / vu oan; mức 0,5 % chỉ ứng với 1–2 tệp; A2Z mới đủ 4 / 5 fold. m01 A1 chuyển ×1,0, nhưng ở đây SE lớn gấp 2.

| | cần ΔR để 7b = 0,65 | Δ dải đo (λ 0,5) | ΔR ước (sau co) | 7b ước TB | lift f tương đương (m10) |
|---|---|---|---|---|---|
| **vi** (A2Z) | **+0,34 / +0,35** (s0 / s1) | +0,12 / +0,18 | +0,05…+0,12 | **0,40–0,47** | 0,1–0,22 (m10: lift 0,20 → 0,46–0,50) |
| **en** (A1 + A2Z) | **+0,28 / +0,16** (s0 / s2), TB ≈ +0,21 | +0,115 / +0,071 | +0,04…+0,08 | **0,49–0,55** | 0,07–0,15 |
| + X1 (đầu xoá riêng, suy đoán) | | | thêm +0,00…+0,05 | vi ≤ 0,52, en ≤ 0,60 | |
| + m04 (nếu seed 0 dương, cộng dồn) | | | +0,00…+0,03 | | |

**Xác suất đạt P0 (7b ≥ 0,65 ở ≥ 2/3 seed trên tập khoá):**
- **vi ≈ 2 %.**
  - Để chạm cần Δ dải ≈ +0,40. Cận trên 2SE của probe tốt nhất chỉ +0,32 (A2Z s1, λ 0,5), mà cận này là của λ chọn trước, không co.
  - Phải cộng đủ ba thứ: X0 chuyển ×1,0, X1 nhân đôi phần lãi, và m04 dương. Không có tiền lệ nào cho hai bước liền nhau cỡ đó; 7b vi đứng yên từ t5.
- **en ≈ 5–8 %.**
  - Cần ΔR TB +0,21. Probe cho +0,06…+0,10; λ 1 cho +0,11…+0,14, nhưng λ 1 là chọn sau.
  - Seed 2 en (0,508) chỉ cần +0,16, nên có thể có 1 seed sát ngưỡng, nhưng ≥ 2/3 seed thì khó.
- **Req 10 xoá:** vi ≈ 0 % (trần O1 0,77–0,78, m10); en < 2 %.
- **P(X0 qua cổng §7):** vi ≈ 45 %, en ≈ 40 %. Căn cứ: P > 0 bootstrap 0,92–0,98 ở 3/4 ô; rủi ro chính là vu oan sau giải mã.

## 7. Cổng đo đặt trước (X0; X1 dùng y nguyên, so với X0)

So với **STACK cùng seed** (vft4v ↔ s0, vft4vs1 ↔ s1, vft4vs2 ↔ s2). Chỉ đổi cột 1. λ = 0,5; vi = A2Z, en = A1 + A2Z (không chọn lại sau khi xem số).
1. **7b vi (b) @ 0,5 %:** TB Δ ≥ +0,03 và Δ > 0 ở ≥ 2/3 seed.
2. **Dải f03 0,2 / 0,4 / 0,75 / 1 / 2 % (vi):** TB Δ ≥ +0,02 và ≥ 10/15 ô dương.
3. **Vu oan:** vi (b) mỗi seed ≤ STACK + 1 (ghi kèm số (b) ghép · xoá); en thô 0/53.
4. **7b en (b1):** TB Δ ≥ +0,02 thì nhận phần en; ≥ −0,01 thì giữ, nếu không thì chỉ bật vi.
5. **Không làm tụt chỉ tiêu khác:** 7a vi / en Δ ≥ −0,005; Req 10 ghép en không tụt; Req 11 ≥ 0,80.
6. **RTF:** lane đo trên máy rảnh ≤ 0,06 (A1 + X0, cùng A2Z ghép nếu đã nhận).
7. **Báo kèm:** T4.5 điều kiện (vang03, ồn 10 dB, app) và catlang B / xoakhop. Chỉ báo; tụt > 0,02 ở ô đã đạt ×0,6 thì ghi ngoại lệ cho Long quyết.

**Cổng X1 (fold 0, CPU sau học), đạt khi đủ cả ba:**
- AUC đầu xoá trên ứng viên xoá vi ≥ 0,87;
- AUC dải cao ≥ 0,85;
- corr với s ≤ 0,55.

Không đạt thì giữ X0.

## 8. Bằng chứng tài liệu (ngắn; chi tiết ở m03 §4.4, m10 §3)
- **PartialEdit** ([2506.02958](https://arxiv.org/abs/2506.02958), Interspeech 2025): tự nhận chưa định vị được xoá ⇒ không có trần SOTA cho 7b.
- **Gộp nhiều mô hình cho định vị partial-spoof:**
  - Pindrop ([2508.08141](https://arxiv.org/abs/2508.08141), 2025): gộp nhiều backbone CM để định vị.
  - Bài «split-and-conquer» (chưa kiểm được arXiv ID; [tóm tắt](https://arxivlens.com/PaperView/Details/split-and-conquer-partial-deepfake-speech-2576-3be30ee5)): EER khung 6,55 % → 2,78 % khi gộp mô hình.
  - Cả hai đều là TTS / VC, F1 khung, **không so được** với thước vu oan tệp 0,5 %. Chỉ ủng hộ định tính «gộp mô hình khác nhau có lãi».
- **BAM** ([2407.21611](https://arxiv.org/abs/2407.21611), 2024): một mô hình W2V2 / WavLM có mô-đun biên, không gộp. Cùng tinh thần «học biên trực tiếp» như X1.
- **Giấy phép:** whisper-small Apache-2.0; VietASR Zipformer-vi Apache-2.0 (thẻ HF; m01 §9: dữ liệu học có pseudo-label, cần P0 duyệt).

## 9. Rủi ro
- **Proxy nhiễu:**
  - mức 0,5 % ≈ 1–2 tệp thật;
  - SE 0,05–0,07, cỡ một nửa hiệu ứng;
  - 1/4 ô (A1 vi s0) = 0. Ba ô vi A2Z / en gộp thì dương ở cả 2 nền.
- **Vu oan sau giải mã:** thành viên nâng đỉnh xoá trên tệp sửa có thể tạo dòng xoá sai loại (ghép ↔ xoá) và nâng đỉnh giả ở tệp thật dài. Chưa đo ở đây; cổng §7.3 chặn.
- **Trùng chồng với Zipformer ghép:** nếu A2Z ghép cũng được nhận thì đuôi cột 0 và cột 1 cùng dịch theo một encoder. Phải đo X0 trên STACK + A2Z ghép, không đo trên STACK riêng.
- **A2Z mới đủ fold 0–3** khi thăm dò (phủ vi 84 %). Fold 4 đã học xong (AUC ghép vi 0,873), cần chạy lại `p3` cho fold 4 (≈ 3 phút CPU).
- **RTF** đo trên máy tải 41. Ca xấu là tệp 3 s nhiều ứng viên (k01: 0,12 trên 4 nhân với A1).

## 10. Kết luận
- **X0 — mượn Zipformer (vi) / A1 + A2Z (en) đã tinh chỉnh làm thành viên kênh xoá, gộp muộn: rất đáng thử.**
  - 0 GPU, RTF +0,005–0,01.
  - Thăm dò mức ứng viên / tệp trên mọi ứng viên xoá: dải +0,12 / +0,18 vi, +0,07 / +0,12 en (P > 0 0,92–0,98). Đây là họ đầu tiên nâng thứ hạng kênh xoá ở vùng đuôi kể từ t5.
  - Ước 7b vi 0,40–0,47, en 0,49–0,55.
- **X1 — đầu xoá riêng trên encoder Zipformer: đáng thử sau X0.** ≈ 1–1,5 GPU-giờ, dùng chung RTF.
- **7b ≥ 0,65: không có đường trong khung.**
  - vi cần ΔR +0,34, phần lãi đo được chỉ tới khoảng 1/3; en cần +0,21, đo được khoảng 1/3–1/2.
  - P ≈ 2 % (vi), 5–8 % (en). Req 10 xoá vi ≈ 0 % (trần O1).
  - Đây là bằng chứng bằng số cho P0, không phải đề xuất hạ chỉ tiêu.
