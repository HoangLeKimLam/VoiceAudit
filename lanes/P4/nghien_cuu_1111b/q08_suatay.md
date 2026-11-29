# q08_suatay — tập sửa tay ≥ 60 % (báo riêng) · 11/11/2026 tối

**Nguồn chỉ tiêu:** «tập sửa tay ≥ 60 % (báo riêng)» lấy từ `lanes/P4/CLAUDE.md` §2 (P0 giao). «≥ 150 ca» lấy từ `lanes/README.md` mục 4. Các cổng ở §6 do P4 tự đặt, không phải chỉ tiêu P0.

**Luật dùng bộ `p4_suatay_claude`:** CHỈ BÁO SỐ. Không chọn tham số hay phương pháp trên bộ này. Mọi phân rã dưới đây dùng để mô tả lỗ, không để chọn hướng. Hướng chỉ được chọn trên dev (`natvi`, `p4_suatay_mophong`).

**Mã thăm dò** (CPU, 1 luồng, mỗi lần < 60 s), ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111b/q08_suatay/`:
- `phan_ra.py`, `bang.py`, `bang2.py`, `duong_cong.py`: phân rã từng ca trên `p4_suatay_claude`;
- `chuyen_m01.py`, `uoc_stack.py`: bảng chuyển từ dev natvi;
- `m01_suatay.py`: đo thật m01 trên bộ sửa tay, đã xếp job `00_q08_suatay_m01`.

**Kiểm khớp:** `phan_ra.py` cho lại đúng số của m09 (vft4v s0: vi 25/73, en 36/80, ngưỡng (b) 0,5 %).

## 0. Tóm tắt

| | vi | en |
|---|---|---|
| vft4v, TB 3 seed, (b) @ 0,5 % (đo) | **27 %** (25 / 18 / 17 trên 73) | **47 %** (36 / 40 / 37 trên 80) |
| + A2 kênh cặp ≤ 20 s (đo) | 29 % (26 / 20 / 18) | **48 %** (37 / 39 / 40); STACK en ≡ dòng này |
| + m01 A1 (ước, chuyển từ dev, §1.2) | **≈ 33 %** (28,8 / 22,7 / 21,5) | (m01 chỉ vi) |
| cần để đạt | 44 / 73 | 48 / 80 |
| còn thiếu mỗi seed | ≈ 20 ca | ≈ 9 ca |
| P(đạt ≥ 60 % trên 150 ca người thật) | **< 5 %** | **≈ 10–15 %** |

**Kết luận chính:**
- Lỗ nằm hoàn toàn ở **điểm tại mốc**, không ở giải mã. Mọi ca trúng có biên ≥ 0, mọi ca trượt có biên < 0 (459 / 459 dòng).
- Bộ Claude khó hơn dev khoảng **2,7 logit**: trung vị biên mốc ghép vi là −2,1 trên bộ Claude, +0,6 trên dev.
- **vi:** dù đẩy kênh xoá lên 100 % thì vẫn chỉ được 55 %. Muốn 60 % phải nâng cả 7a lẫn 7b, khoảng +3 logit ròng. m01 ở dev chỉ tương đương +0,8 logit. Trong khung hiện tại không có đường.
- **en:** cần +3 logit chỉ cho kênh ghép, hoặc +2 logit cho cả hai kênh. Chưa có thành viên en khác nền (q02 đang làm).
- **Làm mượt làm số vi tăng gấp đôi:** 38 % khi có làm mượt, 17 % khi không. Nếu người thật ít dùng fade, số vi trên 150 ca có thể chỉ ≈ 20 %.

## 1. Ước lượng trên STACK (chỉ báo)

### 1.1 m01 chưa có dự đoán trên `p4_suatay_claude`

Bằng chứng:
- `a1.gop` chỉ thay cột 0 cho tệp thuộc `C.NAT`, cfg `goc`.
- `experts/P4/oof/` không có `m01_*_p4_suatay_claude.pkl`.

**Đã làm:** viết `m01_suatay.py`, smoke 2 tệp ĐẠT (16 s), rồi xếp `experts/P4/dem/hang/cho/00_q08_suatay_m01.job` (`# GPU: 0`, `# ETA: 10`). Job làm 5 bước:
1. Lấy ứng viên = hợp đỉnh cột 0 của `vft4v{,s1,s2}_p4_suatay_claude.pkl`.
2. Lấy mel cửa sổ ±0,6 s.
3. Chạy `m_f{k}.pt`, với k = `person_fold` của tệp, nên vẫn là OOF theo người nói.
4. Gộp muộn bằng đúng hằng số của `a1.gop`, tính trên ứng viên tệp thật vi không VSS ở fold khác.
5. Chấm v1 và v1 + A2 ở ngưỡng (b) 0,5 %, lấy từ nat của chính `m01_nen_vi_<nền>`.

Kết quả ghi vào `…/q08_suatay/m01_suatay.txt`. Chi phí CPU ≈ 3 phút, 0 GPU. Hàng đợi đang có 10 job `00_` xếp trước.

**Giải mã A1** (học mép) không được đưa vào phép đo. Lý do: `k07 req10.patch` chỉ đổi `start` / `end` của dòng ghép đã có, mà ghép được tính là bắt đúng khi IoU > 0. Ảnh hưởng ước ≤ ±1 ca mỗi seed (suy luận, chưa đo).

### 1.2 Ước lượng m01 trước khi job xong (chuyển từ dev, được phép)

Đo trên dev natvi (b), 938 mốc ghép vi × 3 seed:
- Lấy biên = logit(max cột 0 trong ±0,5 s quanh mép) − logit(ngưỡng (b) 0,5 % của chính bản đó).
- m01 dịch biên trung bình **+1,2 / +1,4 / +1,4** logit.
- Số chuyển trượt → trúng là 69 / 79 / 73; số chuyển trúng → trượt là 15 / 9 / 8.

Xác suất chuyển trượt → trúng theo khoảng biên của vft4v:

| biên vft4v | < −3 | [−3, −2) | [−2, −1) | [−1, 0) | ≥ 0 (giữ trúng) |
|---|---|---|---|---|---|
| P(trúng sau m01) | 0 % (n 513) | 3 % (210) | 25 % (262) | 63 % (235) | 98 % (1 594) |

Áp bảng này cho từng ca ghép vi của bộ Claude, trên nền A2 (xoá giữ nguyên): vi **≈ 39 / 31 / 29 %, TB ≈ 33 %**.
- Tương đương chỉ thêm ≈ 3 ca mỗi seed. Lý do: trên bộ Claude, 63 % ca ghép vi còn trượt sau A2 (94 dòng, 3 seed) có biên < −3 logit, tức nằm ở vùng mà m01 chuyển được 0 %.
- Nếu Zipformer-vi (A2Z) cho lãi tương tự và cộng được, mức lạc quan là +2–3 ca nữa, tức **vi ≈ 36–37 %**.

## 2. Phân rã lỗ (vft4v, (b) 0,5 %, cộng 3 seed: n × 3)

### 2.1 Theo loại sửa

Kênh phụ thuộc: thay và chèn ra qua cột 0 (ghép), tức **7a**; xoá ra qua cột 1, tức **7b**.

| | vi (n ca) | vi bắt | en (n ca) | en bắt |
|---|---|---|---|---|
| thay | 26 | 20/78 = **26 %** | 26 | 37/78 = 47 % |
| chèn | 21 | 23/63 = 37 % | 27 | 47/81 = 58 % |
| xoá | 26 | 17/78 = **22 %** | 27 | 29/81 = 36 % |
| A2 đổi | | thay +3, chèn +1, xoá 0 | | chèn +3, thay 0, xoá 0 |

**Oracle** (chỉ báo, không chọn gì):

| | vi | en |
|---|---|---|
| kênh ghép bắt 100 %, xoá giữ nguyên | 72 % | 78 % |
| kênh xoá bắt 100 %, ghép giữ nguyên | **55 %** | 69 % |

Vậy vi bắt buộc phải nâng kênh ghép (7a). Riêng kênh xoá (7b) không đủ.

### 2.2 Cắt trong lặng hay trong lời

Đo mức tại mép cắt: RMS 20 ms quanh mép trên tệp gốc / tệp nguồn, tính bằng dB so với p95 khung 20 ms của tệp. Mỗi ca lấy mép to nhất.

| mức mép (dB) | ≤ −40 | (−40, −30] | (−30, −20] | (−20, −12] | > −12 |
|---|---|---|---|---|---|
| en | 0/18 | **0/21** | 31/60 = 52 % | 43/84 = 51 % | 39/57 = 68 % |
| vi | — | — | 2/18 = 11 % | 15/57 = 26 % | 43/144 = 30 % |

- **en:** 13 / 80 ca (16 %) cắt trong lặng sâu (≤ −30 dB): 8 xoá, 4 chèn, 1 thay. Cả 3 seed đều **bắt 0 / 39**.
  - Đây đúng là vùng mà m09 §2.1 chứng minh: xoá trong lặng ≡ rút lặng về vật lý (AUC ≤ 0,62).
  - Vì vậy trần thực của en ≈ 84 % (67 / 80).
- **vi:** không ca nào ở mức ≤ −30 dB, vì sàn nhiễu YouTube cao (p10 mức mép −19 dB).
  - Mối vi luôn nằm trên nền nhiễu hoặc trong lời. Về nguyên tắc tín hiệu vẫn còn, nhưng điểm hiện tại thấp ở mọi bậc (11–30 %).

### 2.3 Các trục khác (cộng 3 seed)

**Làm mượt** (fade 10 ms về 0 ở hai mép):

| | có làm mượt | không | Fisher theo seed |
|---|---|---|---|
| vi | 41/108 = **38 %** | 19/111 = **17 %** | p = 0,027 / 0,032 / 0,175 |
| en | 62/123 = 50 % | 51/117 = 44 % | không ý nghĩa |

Với vi, cả 3 kiểu sửa đều lệch cùng chiều: thay 15/36 so với 5/42, chèn 15/36 so với 8/27, xoá 11/36 so với 6/42.

Cơ chế (suy luận): fade về 0 tạo ra một «hố» khoảng 20 ms trong sàn nhiễu vi vốn cao, mô hình bắt được hố này. Cắt Audacity không fade thì sàn nhiễu liền, khó bắt hơn.

**Nguồn đoạn dán (vi):**
- cùng tệp 9/42 = 21 %;
- tệp khác 34/99 = 34 %.

**Độ dài (en xoá):**
- đoạn dài > 1,29 s: 8/39 = 21 %;
- đoạn ngắn: 21/42 = 50 %.

**Biên trượt** (logit điểm tại mốc − logit ngưỡng, ca trượt, trung vị):

| | vi ghép | vi xoá | en ghép | en xoá |
|---|---|---|---|---|
| trung vị biên | −3,6 | −2,7 | −3,6 | −6,2 |
| số ca trượt có biên ≥ −1 | 12/98 | 13/61 | 12/75 | 6/52 |

## 3. Đường thực tế tới 60 %

Tỷ lệ bắt nếu biên tại mốc thật tăng thêm d logit **ròng** (sau khi đã trừ phần ngưỡng tăng theo). TB 3 seed:

| d (logit) | 0 | 0,5 | 1 | 1,5 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|---|---|
| vi, cả hai kênh | 27 % | 35 % | 39 % | 45 % | 52 % | **61 %** | 69 % | 81 % |
| vi, chỉ kênh ghép | 27 % | 32 % | 33 % | 36 % | 40 % | 45 % | 53 % | **63 %** |
| vi, chỉ kênh xoá | 27 % | 31 % | 33 % | 37 % | 39 % | 43 % | 43 % | 46 % |
| en, cả hai kênh | 47 % | 51 % | 55 % | 58 % | **62 %** | 68 % | 73 % | 79 % |
| en, chỉ kênh ghép | 47 % | 50 % | 52 % | 54 % | 56 % | **60 %** | 64 % | 68 % |
| en, chỉ kênh xoá | 47 % | 48 % | 50 % | 51 % | 53 % | 55 % | 56 % | 58 % |

**Thang so trên dev natvi ghép vi (b):**
- Tỷ lệ mốc vượt ngưỡng: 57 % với vft4v, 63 % với m01 thật. Mức này tương đương dịch đều chỉ **+0,8 logit**.
- 7a vi = 0,80 (chỉ tiêu P0) ứng với khoảng 70 % trên dev, tức ≈ +1,5 logit (suy luận theo thang 7a 0,697 → 0,758 ≈ 57 → 64 %).
- Đem +1,5 logit đó sang bộ Claude: kênh ghép vi 43 %, chung **vi ≈ 36 %**.

⇒ **Kể cả khi đạt chỉ tiêu 7a vi, sửa tay vi vẫn chỉ ≈ 36 %.**

### vi

**Cần:** +3 logit ròng ở **cả hai** kênh, hoặc +6 logit chỉ ở kênh ghép.

**Có:**
- m01 ≈ +0,8;
- Zipformer (corr 0,57 với whisper), nếu cộng được thì lạc quan tổng ≈ +1,5 ở kênh ghép;
- kênh xoá: oracle m10 cho 7b không tới 0,65 dù nới ngân sách ×10; q03 / q04 đang tìm.

**Ước tốt nhất trong khung: vi ≈ 35–40 %. P(≥ 60 %) < 5 %.**

### en

**Cần:** +3 logit ở kênh ghép, hoặc +2 ở cả hai kênh. Thiếu ≈ 9 ca mỗi seed.

**Có:** chưa có thành viên en khác nền (q02 đang làm).
- Nếu thành viên đó cho +0,8–1,2 như m01 vi: **en ≈ 52–55 %**.
- Thêm +1 logit ở kênh xoá: ≈ 56–58 %.

16 % ca en cắt trong lặng sâu thì luôn bằng 0 (§2.2).

**P(≥ 60 %) ≈ 10–15 %.**

### Không có hướng mô hình riêng cho T4.7

Lý do: luật cấm chọn trên bộ Claude. Mọi lãi phải đến từ 7a / 7b đo trên dev. Việc khả thi là **đo đúng** và **đặt cổng phụ trên dev**:

| # | đề xuất | cơ chế / bằng chứng | khác hướng đã đóng | ước lượng | chi phí | cổng |
|---|---|---|---|---|---|---|
| 1 | Đo thật m01 (và A2Z khi `N1111_M01_A2Z.md` xong) trên `p4_suatay_claude` | §1.1; bảng chuyển dev ước +3 ca / seed vi | chưa ai đo | vi 27 → ≈ 33 % (chỉ báo) | CPU 3 phút / thành viên, RTF 0 thêm | chỉ báo. Nếu số đo lệch số ước > 3 ca / seed thì bỏ bảng chuyển §1.2 |
| 2 | Cổng phụ «T4.7-proxy» trên `p4_suatay_mophong` (được phép chọn) cho q01 / q02 / q03 | bộ mophong cắt ở ranh giới từ giống kiểu người. vft4v ở đó: vi 10 %, en 19 %, cùng hướng với bộ Claude | không phải hướng mới; là thước để không chọn thành viên làm hại sửa tay | 0 | 0 GPU, ~1 phút CPU mỗi bản | thành viên mới không được làm TB 3 seed mophong vi / en tụt > 2 ca |
| 3 | Ghi `lam_muot` và `cung_tep` vào meta khi chuyển 150 ca người (`sua_tay.py` hiện không đọc cột `lam_muot` của `phan_cong.csv`) | §2.3: vi ×2 theo làm mượt | sổ sách | báo tách được | 1 dòng mã, cần Long sửa (agent không sửa tệp có sẵn) | — |
| 4 | Thu 150 ca người thật | §4 | — | dải dự đoán §4.4 | ≈ 8 người × 1,5 h, < 0,1 GPU-giờ | §4.5 |

## 4. Kế hoạch 150 ca người thật

### 4.1 Hiện trạng

**0 / 150 ca.**
- `data_labels/v6/p4_suatay/` chưa tồn tại.
- `../VoiceAudit_dl/goi_sua_tay/n01…n08/` mỗi gói có 20 tệp `goc` + 40 tệp `nguon` + `phan_cong.csv`; chưa gói nào có `da_sua/`.
- n01–n04 là vi, n05–n08 là en.
- Phân công 160 ca: xoá 53 / thay 53 / chèn 54.

**Thiết kế ghép cặp:** người sửa trên đúng 160 tệp gốc mà Claude đã sửa, nên có McNemar cặp người ↔ Claude.

### 4.2 Người và thời gian

- **8 người ngoài nhóm**, đúng HUONG_DAN «người ngoài nhóm», cộng **2 người dự phòng** (1 vi, 1 en).
- Lý do cần dự phòng:
  - Claude đã bỏ 7 / 160 ca vì đoạn dán < 0,1 s.
  - Ngưỡng «≥ 50 ca mỗi kiểu» chỉ dư 3–4 ca (`HUONG_DAN` cuối tệp).
- Mỗi người 20 tệp × 3–5 phút ≈ 1–1,7 h.
- **Long gửi gói** (tar / Drive) và nhận `da_sua/` (wav 16 kHz mono + nhãn `.txt`).
- Dặn thêm 3 điều, không đổi hướng dẫn:
  1. Ghi cột `lam_muot` (bắt buộc).
  2. Ghi «cắt bằng mắt hay bằng tai».
  3. Đặt nhãn xoá ngay tại chỗ nối. Mốc sai thì Req 10 / bắt đúng sẽ thấp giả.

### 4.3 Chuyển bộ và chấm (chỉ chấm, không học — P4 CLAUDE §6)

1. `python -m experts.P4.sua_tay <da_sua> --goc-manifest data_labels/v6/natvi/manifest.json data_labels/v6/naten/manifest.json --nguoi nXX --cong-cu Audacity`, rồi chạy `kiem_bo --moi` + `lockbox check`. **Cả hai phải ĐẠT.**
2. Long thêm `"p4_suatay"` vào `BO` của `experts/P4/ft3_ghep.py` (dòng 21; hiện chỉ có `p4_suatay_claude` / `p4_suatay_mophong`). Thêm đọc `lam_muot` vào `sua_tay.py`.
3. `trich_khung.py chay/gop --bo p4_suatay`, rồi `ft3.py chambo` cho ft2 + ft4v / s1 / s2 × 5 fold. Tổng < 0,1 GPU-giờ (≈ 10 s / 100 tệp / fold).
4. `cham_bo_moi --ban vft4v{,s1,s2} --p6-tron ft4v{,s1,s2} --bo p4_suatay` (CPU; chờ khoá `run_serial` rảnh).
5. STACK: chạy `m01_suatay.py` của q08 với `BO = "p4_suatay"`, hoặc chép sang `experts/P4/` khi Long duyệt. Báo 3 dòng: vft4v / + A2 / + A2 + m01 (+ A2Z).

### 4.4 Dải dự đoán, ghi TRƯỚC khi có số (suy đoán)

| | vi | en |
|---|---|---|
| STACK trên 150 ca người | **15–35 %** | **35–55 %** |

Căn cứ:
- Bộ Claude STACK ≈ 33 % / 48 %.
- Bộ mophong thấp hơn: vi 10 %, en 19 %.
- vi không làm mượt chỉ 17 %. Người có thể không fade, hoặc dùng crossfade (S4 xoá 0 %).
- Ngược lại, người cắt lẹm vào lời thì dễ bắt hơn (mức vụng ở `lanes/P4/CLAUDE.md` §4: ghép 56–90 %, xoá 20–42 %).

### 4.5 Cổng đặt trước

Cổng do P4 tự đặt; ngưỡng 60 % là của P0.

1. **Báo:**
   - STACK (bản ship lúc đó) và vft4v, đủ 3 seed;
   - vi dòng (b), en dòng (a) ≡ (b);
   - @ 0,5 % (thước P0), kèm 0,4 %;
   - tách theo ngôn ngữ × thao tác × làm mượt × mức mép (§2.2), kèm CI95 Wilson.
2. **«Đạt 60 %» theo từng ngôn ngữ:**
   - TB 3 seed ≥ 60 % **và** mỗi seed ≥ 55 %;
   - ghi rõ nếu cận dưới CI < 60 %.
   - Độ nhạy với n ≈ 75: nếu tỷ lệ thật 50 / 55 / 60 / 65 / 70 % thì P(quan sát ≥ 60 %) lần lượt 5 / 22 / 55 / 85 / 98 %. Muốn chắc ≥ 80 % qua được thì tỷ lệ thật cần ≳ 65 %.
3. **Đại diện:** McNemar cặp người ↔ Claude trên cùng tệp gốc, mỗi ngôn ngữ.
   - |Δ| ≤ 10 điểm và p > 0,05 ⇒ coi `p4_suatay_claude` là đại diện (vẫn chỉ báo).
   - Ngược lại ⇒ ghi rõ là số Claude không dùng làm tham chiếu.
4. **Hợp lệ:** ≥ 150 ca, ≥ 50 ca mỗi kiểu, `kiem_bo` và `lockbox` ĐẠT.
5. **Không** đổi bản / tham số sau khi xem số. Mọi thay đổi phải qua dev trước.

### 4.6 Rủi ro

- n nhỏ: CI ±11 điểm mỗi ngôn ngữ. Giữa các seed, vi xoá dao động 9 / 4 / 4 ca.
- Người thật hiếm khi fade thì vi tụt về khoảng 17–20 % (§2.3).
- Thiết kế cặp dùng chung tệp gốc với bộ Claude, nên hai bộ không độc lập về nội dung.
- Ranh giới nhãn rút lặng vẫn chờ P0 chốt (CONTEXT dòng 879).

## 5. Việc cần Long / P0 quyết

1. Duyệt và gửi gói n01–n08 cho 8 + 2 người. Sửa 2 chỗ mã ở §4.3 bước 2.
2. Đưa vào bảng requirement các số đo: vi 27 % / en 47 % (vft4v), STACK en 48 %. Số STACK vi lấy khi job `00_q08_suatay_m01` xong.
3. Bằng chứng cho P0 về sửa tay vi: thiếu ≈ 20 ca mỗi seed; cần +3 logit ròng trên cả hai kênh, gấp ≈ 4 lần lãi m01. Đạt 7a vi 0,80 cũng chỉ đưa sửa tay vi lên ≈ 36 %. Hạ chỉ tiêu hay không là quyết định của Long; q08 không đề xuất hạ.
