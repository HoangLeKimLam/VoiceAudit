# q05_xoa_giaima — Req 10 xoá + 7b: dòng xoá, giải mã, thước P0 (11/11 tối)

Khoá q05, đợt n1111b. Chỉ nghiên cứu, 0 GPU, không học, không sửa tệp có sẵn.

**Thăm dò:**
- Mã: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111b/q05_xoa_giaima/q05.py`, gồm các phần `chan`, `rong`, `or`, `or2`, `tang`. Số thô ở `*_vft4v*.txt` cùng thư mục.
- Thước là lớp `Danh` của k10, tức đúng đường `bao_3_dong` (b) vi / (b1) en. Ctx9 → `decode_file` → `merge` → `cap_rows` → `req_check.metrics`.
- Mỗi lần chạy 4–20 s, 1 luồng, `taskset 33-39 nice 19`. Có một lượt chạy 3 tiến trình 1 luồng song song (3 seed). Không dùng job, `run_serial` hay `ghep_thu`.
- Dữ liệu: OOF dev vft4v / vft4vs1 / vft4vs2 (3 seed), @ 0,5 %/kênh.
- Tái lập khớp m10: Req 10 xoá vi 0,233 / 0,191 / 0,241; en 0,248 / 0,336 / 0,381; vu oan vi 6 / 8 / 8 trên 570.
- Không dùng bộ nghe, `p4_suatay_claude` hay lockbox.

## 0. Kết luận một đoạn
- **Giải mã không còn đòn bẩy hợp lệ nào cho xoá.**
  - Mọi khe giải mã cộng lại (độ rộng, vị trí, trần 2 dòng / 14 s, gộp trùng `cap_rows`) chỉ cho **+0,000…+0,004** Req 10 xoá.
  - 72–77 % mốc xoá vi trượt vì **điểm dưới ngưỡng**.
  - Phần nhầm loại là vi 1–2 %, en 8–12 %. Hướng phân xử loại đã đóng (A3 / h04 / k06).
- **Oracle m10 đúng ở độ rộng dòng hiện tại:** verify hoàn hảo cho Req 10 xoá vi 0,769 / 0,767 / 0,783.
- **Một chỉnh sửa cho câu của m10:** đặc tả 6Muc cho vùng xoá dài tới 1 s. Ở độ rộng tối đa đó, trần verify hoàn hảo là **0,783 / 0,785 / 0,799**.
  - Vậy câu đúng là «trần ≈ ngưỡng, không có lề», thay vì «≤ 0,78».
  - Kết luận «không khả thi» vẫn giữ: muốn chạm ngưỡng thì verify phải cứu ≈ 97–100 % mốc có ứng viên, trong khi hiện cứu ≈ 30 %.
- **Không có cách lách nào đáng kể để mà phải cấm:** nới dòng xoá tới ±1,5 s chỉ thêm +0,004. P0 vẫn nên chốt 3 câu hỏi ở §5.

## 1. Định nghĩa và công cụ chấm (đã đọc mã)

**Văn bản 6Muc (mục 3):**
- 7b: «F1 của loại xoá lời (đúng khi mối nối cách vùng khoanh ≤ 500 ms) ≥ 0,65».
- Req 10: «… (xoá lời: mối nối cách vùng khoanh ≤ 500 ms) ≥ 78 %».
- Req 11 «không tính xoá lời — chỗ sửa chỉ là một điểm».
- Output: «Ảnh … xoá lời: **vùng ≤ 1 s chứa mối nối**». Bảng Scope ghi «Xoá lời … một đoạn (vùng ≤ 1 s chứa mối nối)».

**`v6/natural/req_check.py`:**
- `seg_match` (7b) và `edge_ok` (Req 10) với `typ == "xoa"` là **cùng một biểu thức**: `joint_dist(joint, dòng) ≤ 0,5 + 1e-9`. ⇒ **Req 10 xoá ≡ R(7b) đúng từng thao tác.**
- Nghĩa là Req 10 xoá ≥ 0,78 đòi R(7b) ≥ 0,78. Mức này khó hơn chính 7b: ở P 0,75–0,84, F1 0,65 chỉ cần R ≈ 0,53–0,57.
- `row_type`: dòng là xoá khi `via == "ranh_gioi_xoa"`; `level2` vẫn là `03_ghep_giong_that`.
- `live_rows`: tệp `final == 04` không có dòng nào. Tệp bị Constraint thì bị loại khỏi mẫu số.
- Tách Req 10 theo loại không có trong `req_check`: chỉ tiêu chung gộp ghép + xoá + máy. q05 tự tách như m10 / k07.

**`v6/boundary/detect.decode_file`:**
- Đỉnh cột xoá ≥ ngưỡng, các đỉnh cách nhau ≥ 0,3 s → dòng = đỉnh **± 0,25 s** (`ROW_HALF`, dùng chung cho dòng ghép lẻ).
- Mỗi khúc 14 s giữ tối đa 2 dòng, xếp theo `margin`.
- ⇒ Một mốc xoá được tính là bắt khi **đỉnh cách mối ≤ 0,75 s**.

**`v6/boundary/fusion.cap_rows`:**
- Gộp trùng dòng **cùng `level2`** chồng > 30 %, rồi giữ ≤ 2 dòng / 14 s theo `nm` (bằng chiều cao đỉnh thô).
- Vì dòng xoá và dòng ghép **cùng `level2`**, một dòng xoá trùng chỗ dòng ghép sẽ bị gộp mất (xem §5 Q3).

**`experts/P4/giai_ma_v3.py`:** chỉ sửa dòng **ghép** (`g3_ghep`, nhánh `via == ranh_gioi_ghep`). Dòng xoá đi nguyên từ `decode_file`. A1 / A2 của STACK cũng chỉ đụng ghép, nên Req 10 xoá của STACK = vft4v (khớp bảng BRIEF).

## 2. Phân tích dòng xoá (vft4v 3 seed, @ 0,5 %, tệp được chấm)

### 2.1 Độ rộng, vị trí, số dòng
| | vi s0 / s1 / s2 | en s0 / s1 / s2 |
|---|---|---|
| mốc xoá được chấm | 502 (484 tệp 1 mốc, 9 tệp 2 mốc) | 541 (535 tệp 1 mốc, 3 tệp 2 mốc) |
| số dòng xoá | 155 / 118 / 162 | 159 / 238 / 270 |
| dòng xoá / tệp | 0 hoặc 1 (không tệp nào có 2) | 0 hoặc 1 (1–2 tệp có 2) |
| độ rộng | **100 % = 0,50 s** | 100 % = 0,50 s |
| \|tâm dòng − mối\| ở dòng đúng (TP): trung vị / p90 | 0,018–0,021 / 0,032–0,033 s | 0,021–0,022 / 0,033–0,034 s |
| TP có tâm lệch > 0,25 s | 0–0,9 % (1 dòng / seed) | 0 % |

⇒ **Khi đã bắt thì mốc gần như trúng khung (20 ms).** Vị trí không phải lỗ.

### 2.2 Dòng xoá sai (FP) nằm ở đâu
| loại dòng xoá | vi s0 / s1 / s2 | en s0 / s1 / s2 |
|---|---|---|
| TP | 117 / 96 / 121 | 134 / 182 / 206 |
| FP **tại mép ghép thật** (≤ 0,75 s) | **26 / 16 / 30** | **20 / 48 / 54** |
| FP trên tệp thật | 3 / 4 / 3 | 4 / 3 / 5 |
| FP xa mọi thao tác | 7 / 1 / 8 | 1 / 4 / 5 |
| FP gần mối xoá 0,75–1,5 s | 2 / 1 / 0 | 0 / 1 / 0 |
| P(7b) | 0,755 / 0,814 / 0,747 | 0,843 / 0,765 / 0,763 |

- 68–90 % FP của 7b là **mép ghép bị gọi là xoá** (nhầm loại chiều ghép → xoá).
- Trần nếu gỡ hết loại FP này, giữ nguyên R: 7b vi s0 0,356 → ≈ 0,37 (+0,015), en +0,01…+0,03. **Req 10 xoá không đổi**, vì đó là R.

### 2.3 Quan hệ với dòng ghép
| | vi s0 / s1 / s2 | en s0 / s1 / s2 |
|---|---|---|
| mốc xoá bị **dòng GHÉP** phủ (nhầm loại xoá → ghép) | 11 / 10 / 5 (1,0–2,2 %) | **66 / 58 / 42 (7,8–12,2 %)** |
| trong đó là dòng ghép lẻ (không cặp, 0,5 s) | 8 / 6 / 4 | 57 / 51 / 39 |
| dòng ghép lẻ **bắt đúng ghép** (cùng tập) | 367 / 367 / 360 | 439 / 440 / 438 |
| dòng xoá đúng bị `cap_rows` gộp vào dòng ghép / bị trần 2 dòng | **0 / 0 / 0** | **0 / 0 / 0** |

⇒ «Dòng ghép lẻ → xoá» là luật thô, không dùng được: en được 57 thì mất 439 TP ghép.

### 2.4 Phân rã mốc xoá (% của 502 vi / 541 en)
| nhóm | vi s0 / s1 / s2 | en s0 / s1 / s2 |
|---|---|---|
| **đạt** | 23,3 / 19,1 / 24,1 | 24,8 / 33,6 / 38,1 |
| dưới ngưỡng 0,5–1 × | 20,1 / 21,9 / 18,3 | 32,3 / 22,4 / 19,8 |
| dưới ngưỡng 0,25–0,5 × | 7,4 / 10,6 / 10,2 | 6,8 / 8,5 / 10,0 |
| **dưới ngưỡng < 0,25 ×** | **46,6 / 46,2 / 46,4** | 23,8 / 24,6 / 24,4 |
| nhầm loại (dòng ghép phủ mối) | 2,2 / 2,0 / 1,0 | **12,2 / 10,7 / 7,8** |
| dòng xoá lệch 0,5–1,25 s | 0,4 / 0,2 / 0 | 0 / 0,2 / 0 |
| đỉnh ≥ ngưỡng nhưng mất dòng (trần / 0,3 s / gộp trùng) | 0 | 0 |
| tệp ra 04 (không Constraint) | 0 | 0 |

Cùng chiều với k07 trên vft4v @ 0,4 % (xoá vi 75,3 % dưới ngưỡng, en nhầm loại 11,8 %).

### 2.5 Phân tầng tỉ lệ bắt (Req 10 xoá, s0 / s1 / s2)
| tầng | vi | en |
|---|---|---|
| tệp < 8 s / 8–16 s / 16–30 s | 0,29 / 0,19 / **0,08** · 0,25 / 0,15 / **0,04** · 0,29 / 0,22 / **0,08** (n 259 / 194 / 49) | 0,30 / 0,19 / 0,19 · 0,38 / 0,30 / 0,19 · 0,42 / 0,34 / 0,26 |
| fade 0 / 5 / 20 / 30 / 50 ms | 0,35 / 0,19 / 0,16 / 0,07 / 0,14 (s0) | 0,34 / 0,24 / 0,18 / 0,13 / 0,16 (s0) |
| kiểu: thường / kỹ / vụng / hai chỗ | 0,28 / **0,08** / 0,39 / 0,12 (s0) | 0,26 / 0,14 / 0,26 / 0,25 (s0) |
| mối < 1 s đầu / giữa / < 1 s cuối | 0,30 / 0,22 / 0,30 (s0) | 0,36 / 0,24 / 0,21 (s0) |

- Mép tệp không làm hỏng giải mã.
- Lỗ nằm ở **tệp dài** (16–30 s vi chỉ 0,04–0,08), **fade ≥ 20 ms** và **mức kỹ**. Cả ba là tín hiệu / điểm, không phải giải mã. Đây là việc của q03 / q04 / m04.

## 3. Kiểm lại oracle m10 «Req 10 xoá vi ≤ 0,78 kể cả verify hoàn hảo»

**Lo ngại kỹ thuật đã kiểm và loại:**
- O1 của m10 đặt **cả khối** điểm thành 0,999. Nếu khối rộng, `find_peaks` sẽ lấy giữa vùng phẳng, có thể dời đỉnh ra xa mối.
- Đo thực tế: khối cột xoá vft4v rộng **đúng 3 khung** (trung vị = p90 = max = 3; 6 696–6 870 khối).
- Bản O1 «điểm», chỉ nâng đúng khung đỉnh và giữ vị trí, cho số **trùng từng chữ số** với O1 của m10.

| oracle (dòng xoá ±0,25 s như P0) | Req 10 xoá vi s0 / s1 / s2 | en s0 / s1 / s2 |
|---|---|---|
| nền | 0,233 / 0,191 / 0,241 | 0,248 / 0,336 / 0,381 |
| O1 (m10, khối → 0,999) | **0,769 / 0,767 / 0,783** | 0,856 / 0,872 / 0,867 |
| O1 điểm (giữ vị trí đỉnh) | 0,769 / 0,767 / 0,783 | 0,856 / 0,872 / 0,867 |
| O2 (+ loại hoàn hảo) | 0,853 / 0,857 / 0,841 | 0,917 / 0,917 / 0,919 |
| **O1 + dòng xoá 1,0 s** (trần đặc tả «vùng ≤ 1 s») | **0,783 / 0,785 / 0,799** | 0,863 / 0,876 / 0,871 |
| O2 + dòng xoá 1,0 s | 0,861 / 0,865 / 0,855 | 0,921 / 0,922 / 0,922 |

**Khoảng cách mốc xoá → đỉnh khối gần nhất ở cột xoá** (tập ứng viên hiện có, tỉ lệ mốc):

| ≤ | 0,1 s | 0,25 | 0,5 | 0,75 | 1,0 | 1,5 | 3,0 |
|---|---|---|---|---|---|---|---|
| vi s0 | 0,703 | 0,721 | 0,747 | **0,769** | 0,783 | 0,811 | 0,865 |
| vi s1 | 0,707 | 0,725 | 0,751 | 0,767 | 0,785 | 0,813 | 0,867 |
| vi s2 | 0,727 | 0,743 | 0,767 | 0,783 | 0,799 | 0,833 | 0,873 |
| en s0 | 0,843 | 0,845 | 0,852 | 0,858 | 0,865 | 0,872 | 0,900 |

- vi: chỉ cột ghép có khối trong 0,75 s ở 6,4–9,6 % số mốc; không cột nào trong 0,75 s ở 13,7–15,3 %; không cột nào trong 1,5 s ở 10,2–10,6 %.

**Kết luận kiểm lại:**
1. Phép tính m10 đúng. Trần O1 = tỉ lệ mốc có khối cột xoá trong 0,75 s (0,767–0,783), vì O1 đưa ngưỡng về nền và cap / gộp trùng không cắn.
   - Lệch 1 mốc ở s0 (0,769 so với 0,767 của m10) là trạng thái Ctx9; không ảnh hưởng.
2. Câu «≤ 0,78» chỉ đúng ở dòng ±0,25 s. Dòng 1,0 s (vẫn trong đặc tả) cho 0,783–0,799.
   - Lề so với ngưỡng là +0,003…+0,019, nhỏ hơn SE của R ở n 502 (≈ 0,018).
   - ⇒ **«trần ≈ ngưỡng, không có lề»**.
3. Đường cong lift của m10 (lift 0,5 → R10x vi 0,50–0,52) cho biết lượng phải cứu.
   - Dòng 0,5 s: f\* = (0,78 − R0) / (O1 − R0) = **1,02 / 1,02 / 0,99**.
   - Dòng 1,0 s: **0,99 / 0,99 / 0,97**.
   - Nghĩa là verify phải gần hoàn hảo **và** không thêm đỉnh giả nào trên tệp thật.
   - Thực tế đang cứu (0,233 − 0) / 0,769 ≈ 30 %, và 7b vi đứng yên từ t5 (m10 §2.1).
4. Vượt ngưỡng có lề cần thêm **phân loại hoàn hảo** (O2 0,84–0,86) hoặc **đề cử mới** cho 10 % mốc không có khối nào trong 1,5 s. h01: ở các mốc đó, 8 nguồn đều có bằng chứng ≈ 0.

## 4. Đòn bẩy giải mã HỢP LỆ — đo hết, đều ≈ 0

| khe (trong định nghĩa) | đo (Req 10 xoá, 3 seed) | 7b | kết luận |
|---|---|---|---|
| độ rộng dòng xoá ±0,10 / 0,375 / **0,5 (= vùng 1 s, max đặc tả)** | vi −0,002…0 / 0 / 0; en 0 | ±0,003 | không đòn bẩy |
| (ngoài đặc tả, chỉ để P0 biết) ±0,75 / 1,0 / 1,5 s | vi +0,000…+0,004; en +0,000…+0,004 | +0,000…+0,006 | lách mà vẫn không lời |
| trần 2 dòng / 14 s (`decode_file`, `cap_rows`) | 0 mốc mất | 0 | không đòn bẩy |
| gộp trùng `cap_rows` (dòng xoá ↔ dòng ghép cùng `level2`) | 0 mốc mất | 0 | không đòn bẩy hiện tại (rủi ro tiềm ẩn, §5 Q3) |
| vị trí đỉnh (tâm dòng lệch) | 0–0,4 % mốc lệch 0,5–1,25 s | | không đòn bẩy |
| mép tệp (< 1 s đầu / cuối) | tỉ lệ bắt ≥ giữa tệp | | không đòn bẩy |
| nhầm loại ghép ↔ xoá (phân xử) | trần +0,01…+0,02 vi, **+0,08…+0,12 en**; thực tế A3 +0,013 trượt cổng (#84), tỉ số z +0,002 (h04), HGB AUC 0,90 / 0,94 → 7b en +0,02…+0,035, vi âm (h02) | P +0,01…+0,03 | **đã đóng**; mở lại chỉ khi có tín hiệu mới tại đỉnh |
| hai dòng (ghép + xoá) cho một đỉnh mơ hồ | không đo: `cap_rows` gộp ngay vì cùng `level2`, chồng 100 % | | P0 đã chặn sẵn; trái «mỗi thao tác một dòng» |

⇒ **Trong khuôn khổ đúng định nghĩa, phần giải mã của Req 10 xoá đã ở trần (≤ +0,004).** Mọi điểm còn thiếu (vi 0,55, en 0,40–0,53) nằm ở điểm cột xoá (q03 / q04 / m04) và phân loại.

## 5. Câu hỏi cho P0 (kèm số; P4 KHÔNG tự bật)

- **Q1 — Độ rộng dòng xoá.**
  - Đặc tả: «vùng ≤ 1 s chứa mối nối». `decode_file` hiện dùng 0,5 s.
  - Nới lên 1,0 s vẫn trong đặc tả, nhưng thước «mối cách vùng ≤ 0,5 s» khi đó tương đương «đỉnh cách mối ≤ 1,0 s», tức nới dung sai từ 0,75 lên 1,0 s mà không thêm thông tin.
  - Số đo: thực tế +0,000…+0,004 Req 10 xoá; trần verify hoàn hảo +0,014…+0,018 (0,769 → 0,783 …).
  - Đề nghị: **giữ 0,5 s**. Nếu P0 muốn 1 s cho ảnh thì phải ghi rõ bản chấm nào dùng độ rộng nào.
  - Mọi độ rộng > 1 s là trái đặc tả, coi là lách. Số để biết: ±1,5 s chỉ +0,004.
- **Q2 — Req 10 xoá ≡ R(7b).**
  - Đích 78 % thực chất đòi recall xoá 0,78. Mức này cao hơn 7b ≥ 0,65 (R ≈ 0,55 ở P 0,8), và cao hơn trần verify hoàn hảo trên ứng viên hiện có (0,767–0,799).
  - Đây là định nghĩa đúng văn bản, không phải lỗi mã. Nêu để Long trình bằng chứng; **không đề xuất hạ**.
- **Q3 — `cap_rows` gộp dòng xoá với dòng ghép vì cùng `level2 = 03_ghep_giong_that`.**
  - Hiện 0 mốc mất (§2.3), và chính cơ chế này chặn việc «hai dòng cho một đỉnh».
  - Nhưng nếu kênh xoá mạnh lên, dòng xoá đúng có thể bị dòng ghép cao hơn (so `nm` thô, không chuẩn theo ngưỡng từng cột) nuốt mất.
  - Hỏi P0 có muốn tách `level2` / loại của dòng xoá (đặc tả có loại «xoá lời» riêng) không. Hành vi gộp phải giữ nguyên «mỗi thao tác một dòng».
- **Q4 — Báo Req 10 theo loại.** `req_check` chỉ có Req 10 chung. Đề nghị thêm cột ghép / xoá / máy (đúng ghi chú `lanes/P4/CLAUDE.md` §2) để số P4 báo là số của P0.

## 6. Đề xuất (xếp hạng)

| # | việc | cơ chế | ước lượng @ 0,5 % | P(đạt Req 10 xoá 0,78) | chi phí | kết luận |
|---|---|---|---|---|---|---|
| 1 | **Đưa bằng chứng §3 cho P0 / Long** (oracle đã kiểm lại, kèm độ rộng tối đa đặc tả) | — | 0 | — | 0 | **làm** |
| 2 | Q1–Q4 cho P0 | chốt thước trước khi ai bật nới dòng | 0 … +0,004 | — | 0 | **làm** |
| 3 | Thêm cột Req 10 theo loại vào báo cáo P4 (`q05.py chan` / `or`) để theo dõi mọi bản mới (STACK, Zipformer) | đo | 0 | — | CPU 15 s / seed | đáng làm |
| 4 | Phân xử loại ghép ↔ xoá (en) | cần tín hiệu mới tại đỉnh (thành viên khác nền có tinh chỉnh, q03) | trần +0,08…+0,12 Req 10 xoá en; thực tế đã đo ≤ +0,013 | en < 2 % | phụ thuộc q03 | chỉ đi kèm q03 |
| 5 | Mọi chỉnh giải mã khác cho xoá | — | ≤ +0,004 | ≈ 0 | — | **đóng** |

**P(Req 10 xoá ≥ 0,78 trên tập khoá):** vi ≈ 0 %, en < 2 %. Cùng số m10, nay có thêm căn cứ là giải mã đã ở trần.

**Đóng góp cho 7b từ giải mã:** ≤ +0,006 (độ rộng). Gỡ FP mép ghép bằng phân loại hoàn hảo cho +0,015 vi. Cả hai không đổi P(7b ≥ 0,65).

## 7. Khác gì các hướng đã đóng
- k07 / h04 đo trên vft4v / t5 @ 0,4 %, và không xét độ rộng theo đặc tả «vùng ≤ 1 s».
- q05 bổ sung:
  - @ 0,5 %, 3 seed;
  - đo độ rộng ±0,1 → ±1,5 s và trần O1 / O2 tại 1 s;
  - kiểm khả năng giả tạo vùng phẳng trong O1 của m10;
  - cơ chế gộp trùng `cap_rows` theo `level2`;
  - phân tầng theo độ dài tệp / fade / vị trí.
- Không đề xuất lại phân xử loại hay đề cử.

## 8. Cổng đặt trước (cho mọi thay đổi giải mã xoá sau này)
- **Thành:**
  - Δ Req 10 xoá ≥ +0,01 ở ≥ 2 / 3 seed so với đúng seed nền.
  - Dương trên dải f03 0,2–2 %.
  - Vu oan (b) vi không tăng (6 / 8 / 8 trên 570); 7a ±0,002.
  - **Và** P0 đã trả lời Q1 nếu thay đổi đụng độ rộng.
- Mọi bản mới phải nâng **trần O1** (`q05.py <oof> or`) lên ≥ 0,82 vi trước khi bàn tới Req 10 xoá (giữ luật m10 §10).

## 9. Rủi ro / giới hạn
- OOF dev; SE của R ở n ≈ 500 là ≈ 0,018. Ngưỡng cứng 0,5 / 0,75 s trong oracle O1 là định nghĩa chứ không phải ước lượng.
- Thước Danh bỏ dòng vùng `fspl` (tắt) và dùng `merge` thường. Chính thức dùng cùng cấu hình (`freg 0,005`, `fh 0,0025`, `ftts 0`), đã khớp m10 / k07.
- Chưa đo trên OOF STACK / Zipformer. Theo mã, A1 / A2 chỉ đụng ghép, nhưng A2 thêm dòng ghép có thể làm tăng «dòng ghép phủ mối xoá». Nên chạy `q05.py <oof_stack> chan` khi có OOF.
