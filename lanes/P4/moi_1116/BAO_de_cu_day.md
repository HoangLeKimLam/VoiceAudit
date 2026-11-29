# BAO de_cu_day — đề cử dày đặc cho cột xoá (7b / 10x), 16/11

Agent `de_cu_day`, lane P4. Mã: `experts/P4/n1116/de_cu_day/`. Cache: `experts/P4/cache/n1116_de_cu_day/`.

## 0. Câu hỏi

Hôm nay ứng viên cột xoá chỉ là đỉnh cột 1 của nền int8 (≥ 0,02; `x0.ung` dựng lại ở `n1113/h6_i8/day_du.py`). 32,6 % mối xoá vi (18 % en) không có ứng viên nên không thành viên nào (A2Z, X1) chấm tới. Nếu cho thành viên chấm DÀY (lưới 40 ms) trên toàn tệp, chúng có tách được các mối đó khỏi tệp thật không, và có đủ để mở 7b / 10x mà không đội vu oan?

## 1. Cổng đặt TRƯỚC khi xem số (viết 16/11, trước khi chạy chẩn đoán)

**Bước chẩn đoán (rẻ, 1 lượt suy, không học):**

- Điểm dày `S` = TB z của 3 thành viên H6 (a2z, x1x = đầu xoá X1, x1g = đầu ghép X1), mỗi thành viên: z = (m − trung vị) / (p99 − trung vị), hằng số tính trên điểm lưới tệp thật (vi: bỏ VSS) của **các fold khác**.
- Điểm mối = max `S` trên các điểm lưới cách mối ≤ 0,1 s.
- Ngưỡng ngân sách = phân vị 0,995 «higher» của max trên từng tệp thật (như giải phẫu trong BRIEF).
- Cột hiện tại `h` = cột 1 của `oof/h6i8f_vft4v.pkl` (kiểm: τ_h vi phải ra ≈ 0,983).
- «Không ứng viên» = max `h` trong ±0,5 s < 0,02 (đúng định nghĩa BRIEF).

| mã | phép đo | ngưỡng qua |
|---|---|---|
| G1 | vi, mối KHÔNG ứng viên: recall của `S` đứng một mình ở ngân sách 0,5 % | ≥ 0,10 |
| G2 | vi, luật HOẶC chia đôi ngân sách (τ_h, τ_S đều ở phân vị 0,9975) so với `h` một mình ở 0,995: Δrecall mối | ≥ +0,03 |

- Dừng nếu **cả G1 và G2 đều trượt**.
- Qua G2 thì làm bước 3: đề cử mới, chấm chính xác, ghép, `ghep_thu` + `tc.py` so TR3.
- G1 qua mà G2 trượt: chỉ báo, không làm bước 3. Mối được cứu đã bị phần ngân sách mất đi của `h` ăn hết.
- en chỉ báo, không chặn.

**Cổng bản đầy đủ** (từ BRIEF, thước cuối, so TR3):
- 7b vi TB ≥ +0,02, không seed nào giảm quá 0,01;
- vu oan ≤ +1;
- 7a vi không giảm quá 0,005;
- en báo riêng.

**Ghi chú đặt sau, trước khi đọc G1 / G2** (sửa định nghĩa, không sửa ngưỡng):
- Lượt đầu lấy mẫu số ngưỡng là mọi tệp thật vi. Kết quả τ_h vi = 0,999 và recall `h` = 0,061, không khớp BRIEF (0,983 / 28,8 %). Phép kiểm định nghĩa ở trên vì thế trượt.
- Bỏ tệp thật VSS khỏi mẫu số (như `ref` của H6) thì ra đúng τ_h 0,983, recall 0,287, 32,7 % không ứng viên, khớp BRIEF.
- Mọi số dưới đây theo định nghĩa này. Lượt đầu lưu ở `chan_vft4v.txt` và cũng trượt cả hai cổng: G1 0,027, G2 +0,002.

## 2. Lưới dày: cách chấm và kiểm

`experts/P4/n1116/de_cu_day/day.py luoi` (job `90_dcd_luoi`, cuda0) chấm toàn bộ 9 010 tệp gốc natvi / naten (vi 5 200, en 3 810; khoảng 24 giờ âm thanh).
- **Mô hình:** đúng fold của tệp (`m_f{k}.pt`), gồm A2Z (`n1111_m01_nen_vi/a2z/m_f{k}.pt`) và X1 hai đầu (`n1111_q03_xoa_tvien/x1/m_f{k}.pt`).
- **Lưới:** 40 ms, đúng độ phân giải đầu ra của Zipformer.
- **Cửa sổ:** mỗi cửa sổ 2 s phục vụ 5 điểm lưới (0,2 s), đầu đọc tại 5 vị trí k, lệch tâm tối đa 80 ms.
- **Fbank:** cắt từ fbank của cả tệp.
- **Chi phí:** 2 175 s GPU cho cả bộ, khoảng 1,9 triệu điểm × 3 đầu.
- **VRAM:** torch đỉnh 1 279 MiB; nvidia-smi thấy 3 080 MiB. Header khai 2 500, **thấp hơn mức nvidia-smi thấy** — lần sau phải khai ≥ 3 400.
- **Kích thước:** mỗi Zipformer 64,4 M tham số (đo) (encoder VietASR, Apache-2.0); cache 30 MB.

**Kiểm** (`day.py kiem`, 300 ứng viên H6 fold 0, t chẵn):

| | chính xác so với đã lưu | fbank cắt so với fbank từng cửa sổ | lưới (lệch tâm ≤ 80 ms) so với chính xác |
|---|---|---|---|
| a2z (sd logit 4,68) | \|d\| 0,0000 | \|d\| 0,003, corr 1,0000 | \|d\| 0,60, corr 0,972 |
| x1x (sd logit 3,79) | \|d\| 0,0014 | \|d\| 0,003, corr 1,0000 | \|d\| 0,61, corr 0,964 |

- Nạp mô hình, fold và cửa sổ đều đúng: tái tạo được dự đoán đã lưu.
- Fbank cắt là chính xác.
- Xấp xỉ duy nhất là lệch tâm. Nó gây nhiễu khoảng 0,6 logit, tức chừng 0,1 đơn vị z mỗi thành viên.
- Khoảng cách cần vượt ở §3 là khoảng 0,5 z. Nhiễu này không thể đổi kết luận, nhưng **chưa đo lại bằng cửa sổ căn tâm**.

## 3. Chẩn đoán (OOF, nền vft4v, `chan.py`) — số thật

| | vi (904 mối, 581 tệp thật không VSS) | en (594 mối, 679 tệp thật) |
|---|---|---|
| τ_h (cột hiện tại) / τ_S | 0,983 / 1,165 | 0,956 / 0,957 |
| mối không ứng viên | 32,7 % (296) | 18,0 % (107) |
| recall `h` một mình @0,5 % | 0,287 | 0,340 |
| recall `S` một mình @0,5 % | 0,131 | 0,056 |
| **G1** `S` trên mối KHÔNG ứng viên | **0,057 (17/296) — TRƯỢT (≥ 0,10)** | 0,019 (2/107) |
| `S` trên mối CÓ ứng viên mà `h` bỏ lỡ | 0,086 (30/349) | 0,053 (15/285) |
| **G2** luật HOẶC chia đôi ngân sách: Δrecall | **+0,011 (0,298 so với 0,287) — TRƯỢT (≥ +0,03)**; vu oan 0,34 % | +0,000; vu oan 0,29 % |
| AUC điểm (mối so với điểm lưới tệp thật): tất cả / không ứng viên | 0,937 / 0,897 | 0,877 / 0,659 |
| phân vị 50 / 90 / 99 của `S`: max tệp thật | 0,61 / 0,93 / 1,13 | 0,61 / 0,81 / 0,92 |
| như trên, mối không ứng viên | 0,63 / 1,11 / 1,23 | 0,20 / 0,73 / 0,98 |

**Từng thành viên** (chỉ báo; cổng đặt trên TB cả 3), vi:

| thành viên | G1 | G2 | AUC tất cả / không ứng viên |
|---|---|---|---|
| x1x (đầu xoá X1) | 0,000 | −0,038 | 0,847 / 0,807 |
| a2z | 0,027 | −0,022 | 0,905 / 0,880 |
| a2z + x1x | 0,010 | −0,030 | 0,932 / 0,891 |
| a2z + x1x + x1g (cổng) | 0,057 | +0,011 | 0,937 / 0,897 |

en kém hơn ở mọi thành viên: AUC trên mối không ứng viên chỉ 0,56–0,66.

**Cơ chế** (đo thêm, `experts/P4/n1116/de_cu_day/co_che.py`): trên tệp thật, vị trí max `S` của tệp nằm ở chỗ KHÔNG có ứng viên cũ (`h` < 0,02 trong ±0,1 s):
- vi 96,4 % tệp (93,2 % trong top 10 % max `S`);
- en 96,5 % (92,6 %).

Thành viên chỉ được học phân biệt trên đỉnh nền (≥ 0,02). Âm của chúng là đỉnh nền, chưa bao giờ là lời nói thường. Chấm dày đưa chúng ra ngoài phân phối: mỗi tệp thật có hàng nghìn điểm lạ, nên max trên tệp thật bị đẩy lên. Điều này đúng như ghi chú cũ «thêm ứng viên = thêm vu oan trên tệp thật».

Mối không ứng viên có `S` trung vị 0,63 — **ngang** max của một tệp thật thường (0,61). AUC điểm 0,90 nghe tốt, nhưng phải thắng max của khoảng 230 điểm lưới mỗi tệp thật (TB đo trên fold 1), nên ở ngân sách 0,5 % chỉ còn 5,7 %.

## 4. Kết luận

**DỪNG theo luật đặt trước: cả G1 lẫn G2 đều trượt.** Không làm bước 3: không có `oof/<ra>_<s>.pkl` mới, không `ghep_thu`, không `tc.py`. 7b / 10x vẫn là của TR3 (vi 0,425 / 0,299; en 0,509 / 0,387).

- Với thành viên ĐÃ HỌC, đề cử dày không mở cột xoá: luật HOẶC với ngân sách chia đôi cứu thêm khoảng 1,1 điểm recall vi, en 0.
- Oracle cũ (10x khoảng 0,98) giả định verifier hoàn hảo. Verifier thật cứu được khoảng 6 % mối không ứng viên ở ngân sách.
- Câu hỏi đã được trả lời rẻ: 1 job GPU 36 phút, 0 lần học.

## 5. Chỗ yếu, chưa đo

- Lưới lệch tâm ≤ 80 ms (corr 0,96–0,97 so với chính xác). Chưa chấm lại bằng cửa sổ căn tâm các mối không ứng viên và các điểm max tệp thật. Theo §2, nhiễu khoảng 0,1 z, nhỏ hơn nhiều so với khoảng cách 0,5 z.
- `S` là TB z đơn giản, hệ số 1 cho mỗi thành viên. Chưa thử hồi quy hay luật ghép khác: cổng đặt cho một cấu hình, không chọn.
- G2 là mô phỏng luật HOẶC ở mức mối. Ngưỡng tính trong mẫu, gộp 5 fold, không qua `ghep_thu`. Số 7b thật có thể khác, nhưng Δ +0,011 recall cách xa mức cần.
- Chỉ đo nền vft4v (1 seed, đúng luật sàng lọc).
- **Ô còn mở (không làm ở đây):** học lại thành viên xoá với âm DÀY, tức điểm lưới ngẫu nhiên trên tệp thật, không chỉ đỉnh nền.
  - Cơ chế ở §3 cho thấy đây là chỗ hỏng. Lưới đã cache sẵn để chọn âm cứng.
  - Đây là việc học mới, ngoài phạm vi task này. Phải qua cổng riêng.

## 6. Tệp

- **Mã:**
  - `experts/P4/n1116/de_cu_day/day.py` (luoi / kiem / selftest);
  - `chan.py` (chẩn đoán G1 / G2);
  - `de.py`: bước 3, **viết sẵn nhưng CHƯA CHẠY, chưa kiểm**.
- **Job:** `experts/P4/dem/hang/xong/90_dcd_luoi.job`, log `experts/P4/dem/hang/log/90_dcd_luoi.log`.
- **Cache:** `experts/P4/cache/n1116_de_cu_day/`:
  - `luoi_f{0..4}.pkl` {id: (ts, logit a2z / x1x / x1g)};
  - `chan_vft4v_bovss.txt` (số §3);
  - `chan_vft4v.txt` (định nghĩa cũ, có VSS);
  - `chan_tv.txt` (từng thành viên).
- **Giấy phép:** không tải mô hình mới. Dùng lại VietASR Zipformer (Apache-2.0) đã tinh chỉnh của lane.

---

## 7. Vòng 2 (16/11, theo yêu cầu điều phối): học lại X1 với ÂM DÀY — sàng lọc 1 seed

**Ý tưởng.** §3 cho thấy chỗ hỏng: thành viên chưa từng thấy lời nói thường làm âm, nên max trên tệp thật bị đẩy lên. Vòng này thêm âm dày vào tập học của X1, giữ nguyên công thức của `x1.hoc` / `x1c.hoc`: 3 epoch, bs 32, lr 5e-5, seed 0.

**Âm dày** (`experts/P4/n1116/de_cu_day/x1d.py`, đặt trước):
- Đào từ lưới §2. Điểm là `S` cũ: OOF, mỗi tệp chấm bằng mô hình của fold tệp đó.
- Chỉ lấy tệp gốc không VSS.
- Ba nguồn âm:
  - (i) **âm cứng**: 6 đỉnh `S` cao nhất mỗi tệp thật, cách nhau ≥ 0,3 s;
  - (ii) **ngẫu nhiên**: 2 điểm lưới mỗi tệp thật;
  - (iii) **tệp sửa**: 1 điểm lưới mỗi tệp không thật, cách mọi mốc ghép / xoá ≥ 1 s.
- Kết quả: 15 805 cửa sổ (7 557 / 2 520 / 5 728), nhãn 0 cho cả hai đầu.
- **Đúng fold:** mỗi cửa sổ mang fold CỦA TỆP. Học fold f chỉ dùng cửa sổ fold ≠ f; có `assert` trong `hoc`. OOF chấm trên bảng X0 như X1 cũ.
- **Rò gián tiếp, đã biết và chấp nhận:** việc chọn điểm cứng trên tệp fold g dùng mô hình fold g, mà mô hình này đã học trên nhãn fold f. Điều phối đã đồng ý.

**Cổng đặt TRƯỚC khi xem số:**
- Chấm lại lưới dày bằng X1 mới (5 fold; A2Z giữ cũ), rồi chạy lại đúng `chan.py` của §3, cùng định nghĩa (bỏ VSS), nền vft4v.
- Hai biến thể khai trước:
  - **S3** = TB z(a2z, x1x mới, x1g mới);
  - **S2** = TB z(x1x mới, x1g mới).
- **QUA** nếu G2 vi (luật HOẶC, ngân sách chia đôi) cho Δrecall ≥ +0,03 ở ÍT NHẤT một biến thể. Có 2 phép so nên ghi nhận là lựa chọn nhẹ.
- Qua thì làm bước 3: đề cử mới, chấm chính xác, ghép kiểu H6, `ghep_thu` + `tc.py` so TR3, cổng BRIEF.
- Trượt thì DỪNG. G1 và en chỉ báo.

### 7.1 Học (5 fold, 1 seed): đã chạy

AUC đầu xoá trên bảng X0 (OOF fold, mọi ứng viên):

| fold | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| X1 cũ vi / en | 0,678 / 0,590 | 0,795 / 0,529 | 0,681 / 0,625 | 0,772 / 0,614 | 0,722 / 0,608 |
| **X1 + âm dày** vi / en | **0,772** / 0,673 | **0,824** / 0,650 | **0,734** / 0,665 | **0,835** / 0,712 | **0,770** / 0,642 |

- Âm dày làm tốt hơn cả AUC trên ứng viên cũ, ở mọi fold.
- Mỗi fold học 29–44 nghìn cửa sổ (thêm 12–13 nghìn âm dày), 24–42 phút (GPU dùng chung).
- VRAM torch đỉnh 2 525 MiB; header khai 3 400.

### 7.2 Cổng chẩn đoán, chấm lại lưới bằng X1 mới (`chan.py --tag _x1d`): QUA

| vi | S3 (a2z, x1x mới, x1g mới) | S2 (x1x mới, x1g mới) | vòng 1 (X1 cũ, S3) |
|---|---|---|---|
| G1: mối không ứng viên @0,5 % | **0,108** (32/296) | 0,074 | 0,057 |
| `S` trên mối có ứng viên mà `h` bỏ lỡ | 0,163 (57/349) | 0,129 | 0,086 |
| **G2 Δrecall (HOẶC, chia đôi)** | **+0,052** (0,338 so với 0,287) — QUA | **+0,038** — QUA | +0,011 |
| vu oan tệp thật (luật HOẶC) | 0,34 % | 0,34 % | 0,34 % |
| AUC điểm: tất cả / không ứng viên | 0,954 / 0,910 | 0,948 / 0,893 | 0,937 / 0,897 |

en không khá lên. S3: G1 0,019, G2 −0,015, AUC điểm trên mối không ứng viên 0,808 (vòng 1: 0,659).

### 7.3 Bước 3: khai trước các nhánh và nhánh chính (viết TRƯỚC khi có số `tc`)

Cổng là cổng BRIEF (thước cuối, so TR3): 7b vi TB ≥ +0,02, không seed nào giảm quá 0,01; vu oan ≤ +1; 7a vi giảm không quá 0,005. Có 4 nhánh:

- **X1D** (`oof/dcdx1_<s>`): H6 chạy lại (`h6i8.py`) với X1 mới trên ứng viên cũ, không thêm ứng viên. Nhánh này tách riêng phần lợi của thành viên.
- **DCD** (`oof/dcdn_<s>`) — **NHÁNH CHÍNH, theo kế hoạch**:
  - lấy X1D, thêm đề cử dày vi;
  - đề cử = đỉnh `S3` ≥ sàn theo fold (phân vị 0,90 của max tệp thật ở các fold khác), không trùng ứng viên cũ ±2 khung;
  - chấm chính xác bằng cửa sổ căn tâm;
  - ghép kiểu H6: p = σ(logit(max(c0; 0,02)) + TB z), với hằng số z lấy từ ứng viên cũ.
- **DCDE** (`oof/dcdne_<s>`): như DCD, thêm cả en. Chỉ báo.
- **DCDQ** (`oof/dcdq_<s>`): hiện thực thẳng luật HOẶC của G2.
  - Cột = max(X1D, g_f(`S3` lưới)) tại mọi đỉnh lưới ≥ sàn.
  - g_f là ánh xạ phân vị từ max tệp thật của `S3` sang max tệp thật của X1D, tính trên tệp thật vi không VSS của các fold khác. Không có tham số chọn.
  - Nhánh phụ. Có 4 nhánh nên nếu chỉ DCDQ qua thì ghi là manh mối cần xác nhận (seed / bản mới), chưa phải bản nhận.

### 7.4 Bước 3: kết quả trên thước cuối (`tc.py --thuoc cuoi`, so TR3, @0,5 %/kênh)

Tệp: `experts/P4/dem/N1116_DCD.md`; số theo seed lấy từ `experts/P4/cache/n1113_thuoc_cuoi/cuoi_gt_p4_<ra>_<s>_ns005.json`.

**TB 3 seed:**

| bản | 7a vi | 7b vi | 10g vi | 10x vi | vu oan ghép vi (tổng 3 seed) | 7a en | 7b en | 10g en | 10x en |
|---|---|---|---|---|---|---|---|---|---|
| TR3 | 0,8029 | 0,4245 | 0,6832 | 0,2988 | 10 | 0,8587 | 0,5091 | 0,8060 | 0,3869 |
| X1D | 0,8017 | 0,4227 | 0,6825 | **0,3088** | 10 | 0,8587 | 0,5091 | 0,8060 | 0,3869 |
| DCD (chính) | 0,8017 | 0,4221 | 0,6825 | 0,3088 | 10 | 0,8587 | 0,5091 | 0,8060 | 0,3869 |
| DCDE | 0,8017 | 0,4221 | 0,6825 | 0,3088 | 10 | 0,8584 | 0,5091 | 0,8063 | 0,3869 |
| DCDQ | 0,7924 | 0,2244 | 0,6685 | 0,2351 | 10 | 0,8587 | 0,5091 | 0,8060 | 0,3869 |

**Theo seed** (vft4v / vft4vs1 / vft4vs2):

| bản | 7b vi | 10x vi |
|---|---|---|
| TR3 | 0,417 / 0,424 / 0,432 | 0,289 / 0,299 / 0,309 |
| X1D | 0,436 / **0,387** / 0,444 | 0,325 / 0,275 / 0,327 |
| DCD | 0,436 / **0,386** / 0,444 | 0,325 / 0,275 / 0,327 |
| DCDQ | 0,220 / 0,208 / 0,245 | 0,229 / 0,215 / 0,261 |

**Cổng BRIEF:**
- 7b vi TB: DCD −0,002, X1D −0,002, DCDQ −0,200.
- Seed vft4vs1 tụt −0,037.
- **TRƯỢT ở mọi nhánh.**
- Vu oan và 7a vi giữ được (vu oan +0; 7a −0,001).

**Vì sao trượt dù cổng chẩn đoán qua:**

1. **Đề cử mới (DCD so với X1D) không đóng góp gì.**
   - 3 014 đỉnh mới vi, 1 552 en.
   - Ghép kiểu H6 cho p = σ(logit(0,02) + Z). Với điểm thấp ≈ 0,02, cần Z ≥ 8 mới tới τ ≈ 0,98, nên không đỉnh mới nào vượt τ.
   - `nhanh.py`: recall DCD = X1D ở mọi seed.
   - Lý do gốc: dạng ghép này neo vào điểm của cột cũ, mà mối không ứng viên thì theo định nghĩa có điểm cột cũ thấp.
2. **X1 mới trong H6 (X1D) dao động mạnh theo seed nền** (+0,020 / −0,037 / +0,012).
   - AUC trên ứng viên tốt hơn ở mọi fold (§7.1).
   - Nhưng ở seed vs1, τ vi (đo trên tệp thật bỏ VSS) nhảy từ 0,988 lên 0,996: X1 mới đẩy vài tệp thật lên đỉnh.
   - 10x vi TB +0,010, nhưng cũng trượt ở vs1.
3. **DCDQ (ánh xạ phân vị) hỏng do cách hiện thực, không phải do tín hiệu.**
   - `S` của tệp thật ở fold chấm vượt max của các fold học, nên bị kẹp về max của X1D (0,998).
   - τ vì thế cũng bằng 0,998 với mức tách float16. Mối phải > τ, nên gần như không mối nào qua được: recall vi 0,097 theo `nhanh.py`.
   - Luật HOẶC của G2 (+0,052) chưa được hiện thực đúng thành một cột. Sửa (ngoại suy đuôi trong không gian logit) là việc SAU khi đã xem số, nên tôi KHÔNG làm trong vòng này.

## 8. Kết luận vòng 2

**DỪNG: bước 3 trượt cổng BRIEF.** TR3 vẫn là ứng viên.

- Âm dày chữa đúng chỗ hỏng của thành viên:
  - AUC trên ứng viên vi tăng 0,03–0,10 ở mọi fold;
  - trên lưới: G1 0,057 → 0,108; G2 +0,011 → +0,052.
- Hai cách ghép đã khai trước (H6 neo cột cũ; ánh xạ phân vị) đều không chuyển được tín hiệu đó thành 7b.
- **Ô còn mở:** một cột hoặc kênh riêng cho bộ dò dày, có ngân sách riêng (đúng luật HOẶC của G2). Khi hiện thực phải tránh hai bẫy:
  - neo vào điểm cột cũ thấp;
  - bão hoà float16 gần 1.
- Hướng này có thể cần đề xuất đổi hợp đồng hoặc ngân sách với P0. Chưa làm.

**OOF để điều phối ghép thử với w2v-BERT:**
- `experts/P4/oof/dcdx1_<s>.pkl`, s ∈ {vft4v, vft4vs1, vft4vs2}.
  - Cột 1 = H6 int8 với X1 âm dày (`x1x`, `x1g` mới; a2z cũ; cùng công thức `h6i8.py`).
  - Cột 0 = h32f3b (như mọi đầu ra `h6i8.py`); `ghep_thu` lấy cột ghép từ `h32tr3_<s>`.
- Dự đoán X1 mới trên bảng ứng viên H6: `experts/P4/cache/n1116_de_cu_day/x1d/h6i8/pred_f{0..4}.npy`, dùng được làm `Q03X1_CD`.
- Mô hình X1 mới: `experts/P4/cache/n1116_de_cu_day/x1d/m_f{0..4}.pt`.

**Tệp vòng 2:**
- **Mã** (`experts/P4/n1116/de_cu_day/`):
  - `x1d.py`;
  - `de.py`, có thêm `x1suy`, `gopq`, `--tag`, `--base`;
  - `nhanh.py` (xem nhanh recall @ τ);
  - `day.py` / `chan.py` có thêm env `DCD_X1` và `--tag`.
- **Job** (`experts/P4/dem/hang/xong/`):
  - `98_dcd_x1d_fb`;
  - `99_dcd_x1d_f{0..4}`;
  - `99_dcd_x1d_luoi`;
  - `99_dcd_s3_suy`;
  - `99_dcd_s3_bao`.
- **Lưới mới:** `luoi_f*_x1d.pkl`; chẩn đoán ở `chan_x1d_S3.txt` và `chan_x1d_S2.txt`.
- **OOF:** `oof/{dcdx1, dcdn, dcdne, dcdq}_<s>.pkl`.
- **Chi phí:**
  - học 5 fold, 24–42 phút mỗi fold;
  - chấm lại lưới 35 phút;
  - bước 3 GPU 10 phút;
  - ghép thử 14 phút.
- **VRAM:**
  - học: torch đỉnh 2 525 MiB;
  - lưới: torch 1 279 MiB, nvidia-smi khoảng 3 080 MiB;
  - các job GPU đều khai 3 400.
- **Chậm do ngoài:** khoảng 20 phút chờ hàng đợi. Một tiến trình `python3 baseline.py` khác (khoảng 1 080 % CPU, dưới cùng user) làm hàng đợi chạm trần CPU 700 % và ngừng phát job.
