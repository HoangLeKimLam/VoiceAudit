# m04_xoa_dulieu — Dữ liệu và mục tiêu học kênh xoá (7b vi / en)

Agent nghiên cứu, 11/11/2026. Chỉ nghiên cứu, không học, không GPU, không chạy `ghep_thu`.

Mã và số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/m04_xoa_dulieu/`.
- `p1_moi.py`, `p1b_that.py`: vị trí mối trên wav đã sửa.
- `p2_bat.py`: bắt / trượt từng mối.
- `p3_bang.py` → `p3.txt`.
- `p4_dinh.py` → `p4.txt`: điểm FT tại mối.
- `p5_o.py` → `p5.txt`: theo ô.
- `p6_bao_hoa.py` → `p6.txt`.
- `p7_nguon.py` → `p7.txt`.
- `p8_bd.py` → `p8.txt`: thí nghiệm tự nhiên B và D′.

Tất cả chạy CPU một luồng (`taskset 33-39`, nice 19), mỗi lần dưới 35 s. Không dùng `p4_suatay_claude`, lockbox hay bộ nghe.

**Thước thăm dò (proxy 7b).**
- Dữ liệu: OOF có sẵn `vft4v`, `vft4vs1`, `vft4vs2`. Natvi / naten lấy cfg `goc`, các bộ P4 lấy `vft4v*_<bo>.pkl`.
- Ngưỡng: `do_dieu_kien.nguong` ở q = 0,4 %, đặt trên tệp thật cùng ngôn ngữ ở fold khác. vi bỏ VSS (dòng b), en lấy toàn bộ (b1).
- Bắt: `decode_file` rồi `req_check.seg_match` (mối cách vùng ≤ 0,5 s).
- Kiểm tái lập recall xoá seed 0: vi (b) **23 %**, en **25 %**; chính thức (Req 10 xoá = recall 7b) là 22,5 % / 23,5 %. Theo seed: vi 23 / 18 / 22 %, en 25 / 34 / 35 %, cùng chiều với 7b chính thức (0,347 / 0,285 / 0,336 và 0,368 / 0,455 / 0,458). Dùng được để so chênh.
- Ở các bộ P4, MOPHONG chính thức đặt ngưỡng vi trên cả tệp VSS (dòng a), nên số vi ở đó thấp hơn số của tôi. Ví dụ catlang B xoá vi: 3 % (a) so với 27 % (b).

---

## 1. Chẩn đoán từ số có sẵn

### 1.1 Giả thuyết «dữ liệu học lệch với cách người thật cắt»: đúng về phân bố, nhưng không phải đòn bẩy của 7b

Bảng T1 (`p3.txt`). «Trong lặng» nghĩa là khung 10 ms chứa mối có năng lượng dưới `nguong_lang` (cùng định nghĩa với e2 / h09). «Chặt» là tiêu chí của h16: cả cửa ±60 ms đều thấp hơn p95 − 25 dB. Fade là thời lượng fade ghi trong meta, hoặc kiểu nối với các bộ S1–S4.

| bộ | vai trò | n vi / en | trong lặng vi / en | chặt vi / en | lặng chứa mối, trung vị (s) vi / en | mức tại mối − p95, trung vị (dB) vi / en | fade / kiểu nối | số từ xoá (trung vị) |
|---|---|---|---|---|---|---|---|---|
| natvi / naten | **bộ chấm 7b**, đồng thời là phần lớn tập học FT / verify | 537 / 594 | **33 / 20 %** | **0 / 5 %** | 0,09 / 0,12 | −11,8 / −15,3 | 0 ms 41 / 37 %; 5 ms 19 / 22 %; 20 ms 26 / 30 %; 30–50 ms 14 / 10 % | 2 / 2 |
| p4_hoc_ft3 | học thêm của FT-3r D′ / FT-4v | 276 / 165 | 93 / 84 % | 25 / 36 % | 0,20 / 0,23 | −32 / −42 | S1–S4: fade 0 / 4 ms, crossfade 10 ms; **0 mối fade ≥ 20 ms** | 0,83 / 1,26 s |
| p4_hoc_xoakhop | học (kpcombo, đã đóng) | 296 / 696 | 83 / 71 % | 7 / 31 % | 0,24 / 0,20 | −22 / −37 | khớp sóng 5–20 ms | 1,1 / 1,0 s |
| catlang A / B | dev / báo | 40+32 / 72+40 | 98–100 % | 0–15 / 54–55 % | 0,14–0,33 | −23…−43 | S1–S4 | 0,5–1,7 s |
| xoakhop_mophong | báo | 46 / 103 | 83 / 70 % | 9 / 30 % | 0,22 / 0,17 | −21 / −36 | 5–20 ms | 0,6 / 1,2 s |
| suatay_mophong | báo | 13 / 36 | 100 / 78 % | 0 / 50 % | 0,33 / 0,36 | −33 / −49 | fade 10–50 ms | 0,9 / 1,1 s |
| lặng tự nhiên, tệp thật không VSS | âm | 252 / 300 tệp | — | — | 0,13 / 0,15 (p90 0,40 / 0,47) | — | 0,96 / 0,71 chỗ ngừng mỗi giây | — |

Đọc bảng:
1. **Lệch phân bố có thật.** Bộ sinh của nhóm đặt mối xoá trong lời ở 67–80 % ca và hầu như không cắt trong lặng sâu (chặt 0–5 %). Khoảng lặng chứa mối của natvi còn **ngắn hơn** chỗ ngừng tự nhiên (0,09 so với 0,13 s). Các bộ kiểu người thì cắt trong lặng 70–100 % ca, với khoảng lặng dài 0,2–0,36 s do ghép hai nửa chỗ ngừng.
2. **Gốc của con số «84–97 %».** Số này đo trên các bộ **mô phỏng** kiểu người: xk, mt, own (h01 0711, h16) và catlang. Chưa có ca sửa tay thật nào do người ngoài nhóm làm. T4.7 cũng là bộ Claude tự sửa.
3. **Với 7b, tập học khớp bộ chấm vì cả hai do cùng một bộ sinh làm ra.** Tập học FT là natvi / naten ở fold khác (gồm cả 4 cfg app, cùng mối với `goc`) cộng p4_hoc_ft3:
   - p4_hoc_ft3 chỉ có khoảng 147 mối khác nhau (mỗi mối 3 bản: khô, vang trước, NS 2 + AGC), tức khoảng **9 %** số mối xoá khác nhau trong tập học.
   - Tỉ lệ mối trong lặng của tập học khoảng 33 %, xấp xỉ bộ chấm.
   - Verify (HGB) chỉ học trên natvi / naten `goc`.
   - Vì thế làm tập học «giống người» hơn **không** có đường cơ chế nào tới 7b, chỉ có đường tới T4.7 / catlang. h10 Ý 4 nói cùng ý; dưới đây là số đo trực tiếp.
4. **Thí nghiệm tự nhiên B và D′** (`p8.txt`). D′ = B + p4_hoc_ft3, cùng công thức, 2 seed mỗi bên. Số đo là tỉ lệ mối mà điểm FT cột xoá trong ±0,75 s vượt ngưỡng 0,4 % của **chính FT đó** trên tệp thật.

| ô natvi / naten | n vi / en | B, seed 0 / 1: vi | D′, seed 0 / 1: vi | B: en | D′: en |
|---|---|---|---|---|---|
| lặng, fade 0–5 ms (ô p4_hoc_ft3 phủ) | 72 / 49 | 4 / 8 % | **0 / 8 %** | 8 / 10 % | 12 / 10 % |
| lặng, fade ≥ 20 ms | 105 / 67 | 5 / 6 % | 3 / 6 % | 6 / 4 % | 4 / 4 % |
| lời, fade 0–5 ms | 248 / 303 | 25 / 27 % | 16 / 25 % | 25 / 25 % | 30 / 24 % |

Thêm khoảng 147 mối cắt trong lặng (S1–S4) **không** nâng được các mối trong lặng của natvi. Ở vi, trung vị điểm FT tại mối vẫn chỉ 0,02–0,08.

→ **Giả thuyết bị bác với 7b.** Nó vẫn đúng với T4.7 / catlang, nhưng đó không phải đề bài của khoá này.

### 1.2 Loại mối nào kéo 7b xuống (vft4v, 3 seed; bảng đủ ở `p3.txt` và `p5.txt`)

| nhóm | vi: n | vi: bắt % (s0 / s1 / s2 → TB) | vi: % số mối trượt | en: n | en: bắt % (TB) | en: % số mối trượt |
|---|---|---|---|---|---|---|
| **mối trong lời** | 360 | 31 / 23 / 30 → **27,8** | **61 %** | 478 | 35,1 | **76 %** |
| mối trong lặng | 177 | 7 / 7 / 7 → **7,2** | 39 % | 116 | 16,7 | 24 % |
| ↳ lặng < 0,1 s / 0,1–0,3 s / ≥ 0,3 s | 96 / 60 / 21 | 10,8 / **2,2** / 4,8 | 20 / 14 / 5 % | 47 / 51 / 18 | 20,6 / 18,3 / **1,9** | 9 / 10 / 4 % |
| fade 0 ms | 219 | 31,5 | 35 % | 222 | 40,8 | 32 % |
| fade 5 ms | 101 | 19,1 | 19 % | 130 | 33,1 | 21 % |
| **fade 20 ms** | 140 | **12,9** | **29 %** | 181 | 24,7 | **34 %** |
| fade 30 / 50 ms | 45 / 32 | 7,4 / 9,4 | 17 % | 33 / 28 | 16,2 / 13,1 | 13 % |
| mức kỹ (lặng dài + room tone + fade 30 / 50 ms) | 120 | **6,7** | **26 %** | 80 | 15,4 | 17 % |
| mức thường / vụng | 214 / 98 | 26,8 / 35,4 | 37 / 15 % | 400 / 60 | 34,3 / 41,7 | 65 / 9 % |
| số từ xoá: 1 / 2–3 / 4–8 / ≥ 9 | 163 / 177 / 152 / 45 | 21,7 / 16,0 / 24,8 / 25,2 | phẳng | 191 / 208 / 151 / 44 | 28,6 / 34,0 / 35,1 / 20,5 | phẳng |
| nguồn | celeb 334, vox 203 | 22,4 / 18,7 | — | edacc 218, voxp 281, ami 95 | **15,1** / 40,1 / 43,9 | **edacc 45 %** |

Ô ghép (mức × fade × vị trí, `p5.txt`), so với lượng dữ liệu học:

| | ô **yếu** vi: fade ≥ 20 ms hoặc mức kỹ | ô **mạnh** vi: fade 0–5 ms, trong lời |
|---|---|---|
| tỉ trọng mối chấm | 217 / 537 = **40 %** | 248 / 537 = 46 % |
| % số mối trượt | **≈ 46 %** | ≈ 40 % |
| bắt TB | **11 %** | 31 % |
| trung vị FT-4v tại mối (±0,1 s) | **0,02–0,46**; riêng thường f20 trong lời 0,97 | **0,97–0,99** |
| số mối khác nhau trong **toàn** natvi / naten (mọi nguồn, học được khoảng 4/5) | **25–60 mỗi ô** | 135–224 mỗi ô |
| p4_hoc_ft3 bổ sung | 0 (không có fade ≥ 20 ms, không room tone) | 0 (cắt trong lặng) |

Ở en, ô yếu (fade ≥ 20 ms hoặc kỹ) chiếm khoảng 40 % số mối, bắt khoảng 22 % so với 38 % ở ô mạnh.

**Hai chế độ trượt khác nhau:**
- **(R1) FT thấy nhưng thua đuôi tệp thật.**
  - vi, mối trong lời, fade 0–5 ms: FT-4v cho trung vị 0,96–0,99 tại mối nhưng chỉ bắt được 28–35 %. Ngưỡng 0,4 % của FT-4v riêng trên tệp thật là 0,999 (vi) / 0,998 (en).
  - Đây là bài toán đuôi / hiệu chuẩn, đã đóng nhiều lần (h02, E6, E6b, k10), **không phải chuyện dữ liệu xoá**.
  - Chiếm khoảng 40 % số mối trượt ở vi và khoảng 55 % ở en.
- **(R2) FT không thấy.**
  - vi, fade ≥ 20 ms, mức kỹ, mối trong lặng: FT-4v cho trung vị 0,02–0,3.
  - Chiếm khoảng 46 % số mối trượt ở vi và khoảng 35 % ở en.
  - Đây là chỗ duy nhất dữ liệu / mục tiêu có thể giúp.
  - en có cùng loại ô nhưng FT bắn mạnh hơn: kỹ f30–50 trong lặng 0,63, thường f20 trong lặng 0,94, so với vi 0,04 / 0,21. Như vậy thiếu dữ liệu **không** giải thích hết R2 ở vi.

**Trần nếu chỉ sửa phần mối trong lặng** (nâng tỉ lệ bắt mối trong lặng lên bằng mối trong lời): recall vi +6,8 điểm, tức F1 khoảng **+0,07**; en +3,6 điểm, F1 khoảng **+0,04**. Cả hai đều xa khoảng cách 0,30 / 0,22 tới đích.

### 1.3 Mục tiêu học hiện tại: ba chỗ lệch đo được

1. **FT: nhãn ±60 ms (`POS_R`) đặt ở một điểm tuỳ ý trong khoảng lặng đồng dạng.**
   - Với mối trong lặng của p4_hoc_ft3, khoảng lặng chứa mối dài trung vị 0,20 s (p90 0,69 s). Như vậy trung vị **40 %** khung của chính khoảng lặng đó (p90 **83 %**) bị gán nhãn nền, dù nghe giống hệt các khung gán nhãn xoá.
   - Trên natvi, tỉ lệ bắt giảm theo độ dài lặng:
     - vi: 10,8 → 2,2 → 4,8 %; trung vị FT-4v 0,32 → 0,035 → 0,12.
     - en: 20,6 → 18,3 → 1,9 %.
   - Ở mối trong lời, các khung ±60 ms khác nhau rõ về âm học nên không có mâu thuẫn này.
2. **TCN và phép trộn kéo điểm mối trong lặng xuống** (en, lặng ≥ 0,3 s): FT-4v 0,80 → fu_ft4v 0,12 → bắt 1,9 %. Vế TCN-reg (L12 đóng băng, chỉ học natvi) chiếm 0,5 logit. K2 (`k02_vang_a8`, nghiêng a = 0,8) đang đo đúng chỗ này, nên tôi không đề xuất trùng.
3. **Verify (HGB): nhãn dương khi đỉnh cách mối ≤ 0,1 s; thước tính trúng tới 0,75 s** (h01).
   - Trên vft4v, mối có đỉnh đề cử gần nhất lệch 0,1–0,75 s (nên bị học là âm) chiếm: vi trong lặng **12–14 %**, vi trong lời 4 %, toàn bộ vi 7 %, en 1 %.
   - Trần khoảng +1 điểm recall vi. I1 đã đóng vì vu oan +2.
   - HGB `class_weight="balanced"` thì h02 đã đóng (7 biến thể).

**Ghi chú phụ (vệ sinh số, không phải đòn bẩy chính).**
- OOF FT lưu xác suất softmax ở **float16** (`ft.py` dòng 314). Gần 1, float16 chỉ còn các mức 0,999 / 0,9995 / 1,0.
- Ngưỡng 0,4 % của FT riêng là 0,999–1,0 (ft3d vi = **1,0**, `p8.txt`). 4,7 % (vi) / 8,9 % (en) mối có FT = 1,0, so với 0,2 % tệp thật vi (`p6.txt`).
- fu_* (`ft3_ghep.py`) lấy logit của chính các giá trị float16 này với EPS 1e-4. Phần đỉnh của vế FT vì thế bị lượng tử còn khoảng 3 mức.
- fu_ft4v ở vùng ngưỡng (khoảng 0,92) vẫn còn 30 / 30 mức khác nhau trong top 5 % tệp thật, nên **tác động lên 7b có lẽ nhỏ**. Nhưng mọi phép đo «FT riêng» ở dải 0,4 % hiện đang chạm trần lượng tử.

---

## 2. Ý tưởng (xếp hạng)

| # | ý | đích | kết luận |
|---|---|---|---|
| **A** | **Tập học «ô yếu khớp bộ sinh chấm»**: nhân bản đúng công thức bộ sinh natvi / naten ở các ô fade 20–50 ms, room tone, cắt ở lặng dài; trên người nói ngoài fold; bước 0 = lấy mẫu lặp các ô yếu sẵn có (không cần dữ liệu mới) | R2, 7b vi / en | **đáng thử** |
| **B** | **Nhãn khung xoá theo khoảng lặng** ở FT: phần còn lại của khoảng lặng chứa mối gán `ignore_index`, không còn là nền | R2 lặng, 7b vi; phụ T4.7 / catlang | **đáng thử**, đi chung lượt học với A |
| C | Mở rộng dữ liệu cắt **kiểu người** (thêm p4_hoc_ft3 ×3–5) để nâng 7b | — | **thấp**: §1.1 bác bằng số; chỉ giữ cho T4.7 |
| D | Nhãn dương verify khi đỉnh nằm «cùng khoảng lặng với mối» | 7b vi | **thấp**: trần +1 điểm recall, cùng họ với I1 đã đóng |

Không ý nào đưa 7b tới 0,65 (§5).

---

## 3. Cơ chế

**A.**
- 7b đo trên bộ sinh của nhóm, và tập khoá nhiều khả năng cũng do bộ sinh đó làm ra. Khoảng 46 % số mối trượt ở vi nằm trong các ô mà toàn bộ natvi / naten chỉ có 25–60 mối khác nhau mỗi ô. Mỗi ô được nhân 5 bản kênh (goc + 4 app), nhưng **cùng một vết cắt**, nên với FT đây là cùng một ví dụ nhìn qua các kênh.
- FT-4v ở các ô này cho điểm 0,02–0,46, còn ở các ô có ≥ 135 mối là 0,97–0,99.
- p4_hoc_ft3 không thêm gì vào các ô này: không có fade ≥ 20 ms, không room tone.
- Giả định của A là R2 ở vi một phần do **thiếu mẫu theo ô**, không hoàn toàn do thiếu vết vật lý. Có ba căn cứ:
  - Fade-out / fade-in 20 ms ở giữa lời để lại lỗ năng lượng rõ: h16 S0 có AUC logistic 0,993 và TPR @ 0,5 % là 0,76. Vậy mà vft4v chỉ bắt 7–26 % ở các ô f20.
  - en có cùng loại ô và số mẫu tương tự nhưng FT bắn 0,6–0,9.
  - Tiền lệ D′: thêm một ô vốn vắng trong tập học nâng chính ô đó +15…+30 điểm (vang trước khi sửa en xoá 2 → 31 %, tệp dài vi xoá 4 → 32 %, catlang B ghép vi 10 → 25 %; `FT3_SO_5F.md`, h10).
- Thêm mẫu **cùng ô với bộ chấm**, chứ không phải ô kiểu người, là khác biệt cốt lõi so với C và so với kết luận «mở rộng dữ liệu: thấp» của h10.
- **Bước 0** (rẻ, tách được cơ chế): lặp ×3 các tệp natvi / naten thuộc ô yếu trong danh sách học. Không có dữ liệu mới, nên đây là phép thử trực tiếp giả định «thiếu mẫu». Nếu bước 0 trượt mà A đủ vẫn qua, phần lợi đến từ vết cắt mới, không đến từ trọng số.

**B.**
- Với mối nằm trong lặng, CE hiện tại ép phần lớn khoảng lặng đồng dạng thành nền, trong khi chính khoảng lặng đó chứa mối. Mô hình học được rằng «khung lặng ⇒ nền».
- Gán `ignore` (−1, `CrossEntropyLoss(ignore_index=-1)` đã có sẵn) cho các khung của khoảng lặng chứa mối, ngoài ±60 ms. Cách này bỏ mâu thuẫn nhãn mà **không thêm khung dương**, nên ít rủi ro phình đuôi tệp thật như kpcombo.
- Thước 7b tính trúng tới 0,75 s, nên đỉnh nằm bất kỳ đâu trong khoảng lặng vẫn được tính.

---

## 4. Bằng chứng

**Thăm dò (của khoá này):**
- §1.1 bảng T1 và thí nghiệm tự nhiên B / D′ (`p3.txt`, `p8.txt`).
- §1.2 tỉ lệ bắt theo ô qua 3 seed (`p3.txt`, `p5.txt`). Ô yếu và ô mạnh có cùng thứ tự ở cả 3 seed.
- §1.3 điểm FT-4v và fu_ft4v tại mối, đỉnh lệch, lượng tử float16 (`p4.txt`, `p6.txt`).
- Phân rã en theo nguồn (`p7.txt`):
  - edacc trong lời: FT trung vị 0,87, fu 0,38, bắt 17 %.
  - voxp trong lời: FT 1,00, fu 0,86, bắt 47 %.
  - Lỗ edacc là miền / đuôi, không phải phân bố mối, nên nằm ngoài A / B.

**Tài liệu** (trích lại, đã kiểm ở h16 / h10):
- Luong et al., LlamaPartialSpoof, ICASSP 2025, [arXiv 2409.14743](https://arxiv.org/abs/2409.14743): CM thiên lệch theo **kiểu nối** của bộ sinh; thêm partial-fake **cùng kiểu với bộ chấm** là cách hiệu quả. Ủng hộ A (cùng kiểu bộ chấm), chống C cho 7b.
- SAL 2026, [arXiv 2601.21925](https://arxiv.org/abs/2601.21925): dữ liệu học thiên lệch theo độ dài / vị trí / loại đoạn làm mô hình dựa vào vết biên. Đây là lý do phải cân theo ô.
- Hành vi công cụ thật (h16): Audacity Delete không fade, bám điểm qua 0; Ardour fade 64 mẫu; REAPER fade / crossfade 10 ms; Descript tự lấp room tone. Như vậy fade 20–50 ms và room tone (ô yếu của natvi) **cũng là** kiểu người dùng. A vì thế có thể có lợi phụ cho T4.7 (suy đoán).
- Wang & Yamagishi, ICASSP 2023, [arXiv 2210.10570](https://arxiv.org/abs/2210.10570): cặp bona fide ↔ bản tạo từ chính nó. Tham khảo cho rủi ro đuôi; ở đây không đề xuất.

**Phân biệt.** Mọi số ở §1 là đo được. Giả định «thiếu mẫu theo ô» ở vi chưa được chứng minh: B / D′ không kiểm được nó, vì D′ thêm ô khác. Bước 0 của A sinh ra để kiểm đúng giả định này.

---

## 5. Khác gì các hướng đã đóng

| đã đóng | khác ở đâu |
|---|---|
| h10 Ý 4 «mở rộng dữ liệu cùng kiểu» (thấp, chưa chạy); D′ / p4_hoc_ft3; kpcombo / p4_hoc_khop (nối khớp kiểu người) | Những hướng đó thêm ô **kiểu người** (cắt giữa lặng, nối khớp). Theo §1.1, các ô này không trùng ô yếu của bộ chấm và không nâng natvi. A nhân **đúng ô yếu của bộ sinh chấm** (fade 20–50 ms, room tone, lặng dài theo công thức natvi), cân theo ô, kèm bước 0 kiểm giả định |
| h10 «nhãn mềm Gaussian σ 40 ms» | Nhắm độ sắc đỉnh (Req 10 / 11). B không làm mềm quanh điểm mà bỏ mâu thuẫn trong **khoảng lặng chứa mối** (`ignore`), nhắm R2 |
| h01 I1 / A4 (bỏ ứng viên 0,1–0,75 s ở **verify**, vu oan +2) | B ở **FT**, chỉ trong khoảng lặng chứa mối, không đổi tập ứng viên hay nhãn của verify |
| h09 B (đầu MIL chỉ trên lặng; thấp, chưa chạy) | B không thêm đầu hay mục tiêu mới, chỉ đổi mặt nạ nhãn của CE hiện có |
| E6 / E6b, k10 âm khó; loss đuôi E3; 7 mục tiêu verify (h02) | A / B không động vào đuôi tệp thật (R1). R1 vẫn được coi là đóng |
| k04 chưng cất kênh, k02 vang | Trục khác (điều kiện). A / B giữ nguyên công thức FT-4v |

---

## 6. Cách làm trong khung P4

**Dữ liệu cho A (CPU, khoảng 1 ngày công).**
- **Ưu tiên xin P0 mã bộ sinh natvi / naten** và «kho gốc sinh 1,75 GB» (`lanes/P4/DU_LIEU.md` §4). Có mã gốc thì không phải đoán công thức kỹ / room tone.
- Không có thì dựng lại từ meta:
  - xoá n từ tại ranh giới từ ASR. Lấy n theo natvi: 1 từ 30 %, 2–3 từ 33 %, 4–8 từ 28 %, ≥ 9 từ 8 %;
  - fade theo `fade_ms`;
  - mức kỹ: `cat_o_khoang_lang_dai + diem_qua_0 + lam_muot_30/50ms + room_tone_ca_tep + tay_chuan_hoa`.
- Nguồn: người nói nhóm H / H2 của `e2_sua_thuoc` (đã có ASR ở `experts/P4/cache/e2/tu.json`). Đưa vào học qua `FT3_THEM` (chỉ fold ≠ k, đúng `person_fold`).
- Phân bố ô, chọn trước:
  - 60 % fade 20 ms (thường, trong lời và lặng ngắn);
  - 25 % kỹ fade 30 / 50 ms + room tone;
  - 15 % fade 0–5 ms (giữ cân).
- Khoảng 1 500 tệp xoá, tức gấp khoảng 4 lần số mối ô yếu hiện có, kèm **bản sinh đôi thật** cùng xử lý room tone / chuẩn hoá. Bản sinh đôi này để mô hình không học «có room tone = sửa».
- Kiểm bằng `kiem_bo --moi` và `lockbox check`.

**Bước 0 của A.** Danh sách học lặp ×3 các tệp natvi / naten `goc` + app thuộc ô yếu (fade ≥ 20 ms hoặc mức kỹ). Làm bằng một lớp bọc `setup()` như `ft3.py`, viết trong tệp mới, không sửa `ft.py`.

**B.** Lớp bọc `make_labels`:
- với mỗi mối xoá (và mối ghép) nằm trong lặng, tính khoảng lặng bằng `nguong_lang` trên wav lúc nạp nhãn;
- gán −1 cho các khung của khoảng lặng đó nằm ngoài ±60 ms;
- chi phí CPU khi học không đáng kể.

**Học.**
- Công thức FT-4v giữ nguyên: thầy ft3d, `rir_bank_day`, LoRA r16 12 tầng, `FT3_THEM=p4_hoc_ft3,<bộ mới>`. Tag mới, ví dụ `m04a`, `m04ab`.
- Sau đó: `ft3.py eval` / `chambo` → `ft3_ghep` → `cham_bo_moi --p6-tron <tag>` → `ghep_thu`. Đây đúng là chuỗi `run_ft4vs_fold.sh` / `run_ft4v2_cham.sh`.
- OOF theo fold người nói, như cũ.
- **RTF +0**: cùng kiến trúc, chỉ thay trọng số FT-4v.

**GPU (ước).**
- FT-3r / FT-4 mất 91–101 phút mỗi fold (CONTEXT #45). Thêm khoảng 15 % dữ liệu thì khoảng 1,9 giờ mỗi fold.

| bước | lượt | GPU-giờ |
|---|---|---|
| pilot fold 0 | 3 lượt: bước 0, A, A + B | ≈ 6 |
| đủ 5 fold × 2 seed cho biến thể qua pilot | — | ≈ 19 |
| chấm (eval + chambo) | — | ≈ 2 |
| **tổng nếu qua cổng 1** | — | **≈ 27** |
| **tổng nếu dừng ở pilot** | — | **6** |

---

## 7. Ước lượng tăng điểm (có căn cứ)

Cách tính: dùng P suy từ số chính thức seed 0 (vi P ≈ 0,76 với R 0,225; en P ≈ 0,85 với R 0,235) và giữ P không đổi.

| ý | cơ chế đẩy | vi: recall | vi: 7b | en: recall | en: 7b |
|---|---|---|---|---|---|
| A, ô yếu từ 11 % lên 20 % (bằng nửa khoảng cách tới ô mạnh) | 40 % mối × +9 điểm | +3,5 điểm | **+0,03…+0,04** | 40 % × +8 điểm | **+0,03** |
| A, ô yếu lên ngang ô mạnh (31 %): cận trên | — | +8 điểm | +0,07 | — | +0,05 |
| B, mối trong lặng +5…+10 điểm | 33 % / 20 % mối | +1,7…+3,3 điểm | **+0,02…+0,035** | +1…+2 điểm | +0,01 |
| C (kiểu người cho 7b) | §1.1: 0 | — | 0 ± 0,01 | — | 0 ± 0,01 |
| D | trần +1 điểm recall | — | ≤ +0,01 | — | 0 |

- **Kỳ vọng gộp A + B: vi 7b +0,03…+0,07 (trung tâm khoảng +0,04), en +0,02…+0,05.** Từ TB 3 seed (0,323 / 0,427) lên khoảng 0,36 / 0,46.
- **Xác suất đạt P0 (7b ≥ 0,65):** vi < 1 %, en < 2 %. R1 (mối trong lời thua đuôi) vẫn nguyên và chiếm 40–55 % số mối trượt.
- Xác suất A + B qua cổng (§8) khoảng 30 %. Rủi ro chính là đuôi tệp thật (§9).
- Req 10 xoá (= recall 7b) tăng cùng mức recall: vi +3…+6 điểm, vẫn xa 78 %.

---

## 8. Cổng đo đặt trước

1. **Cổng pilot fold 0** (chỉ FT, chưa verify). So với `ft4v` fold 0, thước «vượt ngưỡng 0,4 % riêng» của `p8_bd.py`, nhưng dùng **logit float32** nếu ghi lại được, vì float16 bão hoà (§1.3).
   - Thành khi đủ cả ba:
     - ô yếu vi (fade ≥ 20 ms hoặc kỹ, n ≈ 40 ở fold 0) tăng ≥ +8 điểm;
     - phân vị 99,6 % max FT trên tệp thật fold 0 không tăng;
     - ô mạnh không giảm quá 3 điểm.
   - Bước 0 được đo riêng để biết giả định «thiếu mẫu» đúng hay sai.
   - Không thành thì dừng. Chi phí đã tiêu: 6 GPU-giờ.
2. **Cổng 5 fold, 2 seed**, sau verify, đo bằng `ghep_thu` @ 0,4 % và dải đuôi 0,2–2 %. Nhận khi đủ cả:
   - 7b vi (b): Δ TB 2 seed ≥ +0,03 và Δ > 0 ở cả 2 seed so với vft4v / vft4vs1 cùng seed;
   - Δ TB dải đuôi 0,2–2 % ≥ +0,02;
   - 7b en (b1): Δ TB ≥ 0;
   - 7a vi: Δ ≥ −0,01;
   - vu oan vi (b) tăng ≤ +1 / 570; en thô 0 / 53;
   - catlang B và xoakhop không giảm (kiểm chéo).
3. Không chọn hay chỉnh gì trên `p4_suatay_claude`. T4.7 chỉ báo sau khi đã khoá.

---

## 9. Rủi ro

- **Phình đuôi tệp thật** (bài học kpcombo, h16 (a)): mẫu dương mà vật lý không tách được khỏi chỗ ngừng tự nhiên sẽ đẩy vu oan lên.
  - Ô kỹ + room tone trong lặng dài thuộc loại này: h16 cho S3 / S4 AUC chỉ 0,66–0,68.
  - Giảm rủi ro bằng cách: giới hạn ô này ≤ 25 %, có bản sinh đôi thật cùng room tone, và cổng 1 đo đuôi trước.
- **Không tái lập được công thức bộ sinh** nếu P0 không gửi mã: room tone / chuẩn hoá đoán sai thì ô mới lệch ô chấm. Ưu tiên xin mã.
- **Giả định «thiếu mẫu» có thể sai ở vi** (en cùng loại ô vẫn bắn được): khi đó R2 vi là thiếu tín hiệu, A ≈ 0. Bước 0 sẽ lộ ra điều này với chi phí 2 GPU-giờ.
- **Nhiễu thước:** SD giữa các seed 3–7 điểm, trong khi Δ kỳ vọng +0,03–0,04 nằm sát nhiễu. Bắt buộc 2 seed và dải đuôi.
- **Đổi chác 7a vi:** FT-4v thay đổi thì cột ghép cũng đổi (vft4v vi 7a 0,698). Cổng 2 giữ Δ ≥ −0,01.
- B có thể làm đỉnh mối trong lặng dời khỏi tâm, ảnh hưởng Req 10 xoá (dung sai 0,5 s, nên ít).

---

## 10. Kết luận

- **Giả thuyết «dữ liệu học xoá lệch cách người cắt» đúng về phân bố, nhưng bị bác như đòn bẩy cho 7b.**
  - Bộ chấm 7b và tập học cùng một bộ sinh: trong lặng 33 / 20 %, chặt 0–5 %.
  - Thêm khoảng 147 mối cắt trong lặng kiểu người (D′) không nâng mối trong lặng của natvi (vi 4–8 % → 0–8 %).
  - Con số «84–97 %» đo trên bộ mô phỏng, chưa có ca người thật.
- **Lỗ 7b vi:**
  - khoảng 40 % số mối trượt là FT thấy nhưng thua đuôi tệp thật (R1, đã đóng nhiều lần);
  - khoảng 46 % là các ô fade ≥ 20 ms / kỹ / trong lặng, nơi FT gần như im (R2). Các ô này chỉ có 25–60 mối khác nhau mỗi ô trong tập học, và p4_hoc_ft3 không phủ ô nào.
- **A (ô yếu khớp bộ sinh chấm + bước 0 lặp mẫu): đáng thử.** **B (nhãn `ignore` trong khoảng lặng chứa mối): đáng thử**, đi chung lượt với A.
  - Kỳ vọng 7b vi +0,03…+0,07, en +0,02…+0,05.
  - Pilot 6 GPU-giờ, đủ khoảng 27 GPU-giờ; RTF +0.
  - P(7b ≥ 0,65) < 1–2 %.
- **C, D: thấp.** Không có hướng dữ liệu / mục tiêu nào trong tầm tay đưa 7b tới 0,65. R1 (đuôi tệp thật) vẫn là phần lớn của lỗ.

---

## 11. Pha chạy (11/11, theo BRIEF §7 và lệnh điều phối)

- **Làm:** bước 0 (lặp ×3 tệp natvi / naten có mối xoá ô yếu: fade ≥ 20 ms | mức kỹ | mối trong lặng) + B (ignore khung nền của khoảng lặng chứa mối xoá, ngoài ±60 ms), **gộp trong một lượt** FT-4v (công thức y hệt `run_ft4vs_fold.sh`), tag `m04ab` (seed 0) / `m04abs1` (seed 1). Gộp nên **không tách được** phần của bước 0 và của B.
- **Không làm:** A «sinh dữ liệu ô yếu» — chờ mã bộ sinh natvi / naten của P0.
- Mã: `experts/P4/n1111/m04_xoa_dulieu/` (`ft4m04.py` = bản chép ft4.py + `m04_prep`; `m04lib.py`; `run_fold.sh`; `pilot.sh`; `gate_f0.py` = cổng 1; `cham.sh` + `ket.py` = cổng 2). Cache / log: `experts/P4/cache/n1111_m04_xoa_dulieu/`. Kết quả: `experts/P4/dem/N1111_M04_XOA_DULIEU.md` + CONTEXT §34 (tự ghi).
- Chuỗi: `00_m04_xoa_dulieu_smoke` (CPU) → `10_m04_xoa_dulieu_pilot` (fold 0, ≈ 4 h GPU 0) → cổng 1 đạt thì tự xếp `50_m04_xoa_dulieu_f1..f4` + `30_m04_xoa_dulieu_cham_s0` → cổng 2 seed 0 đạt thì tự xếp seed 1 (`50_…_s1_f0..f4` + `30_…_cham_s1`) → kết luận 2 seed.
- **Đổi so với §8 (theo BRIEF §7):** cổng 2 đo ở **0,5 %/kênh** (thước chính thức) thay cho 0,4 %, kèm dải 0,2–2 %; so đúng seed nền (vft4v ↔ seed 0, vft4vs1 ↔ seed 1). Seed 0 chỉ cần điều kiện «đi tiếp» (Δ7b vi > 0, TB dải ≥ +0,01, vu oan +≤ 1, Δ7a vi ≥ −0,01); điều kiện NHẬN của §8 áp trên 2 seed. Cổng 1 dùng OOF float16 (chưa ghi logit float32), ngưỡng = phân vị 99,6 % tệp thật fold 0, dung sai «không tăng» 0,0005 (một bước float16).
- **Hiệu chỉnh cổng 1 trước khi có kết quả pilot (11/11 11:55)** — smoke chạy cổng trên cặp **nhiễu thuần** (cùng công thức, khác seed: ft4vs1 / ft4vs2 so với ft4v, fold 0, `hang/log/00_m04_xoa_dulieu_null.log`): Δ «vượt» ô yếu vi −11,3 / −4,9; ô mạnh vi+en −11,5 / +9,2; tất cả vi+en −9,3 / +8,1; ngưỡng tệp thật q 99,6 % dao động 0,992–0,999. ⇒ Cổng gốc (+8 / −3 / dung sai 0,0005) **trượt cả với nhiễu**, không phân giải được hiệu ứng kỳ vọng. Cổng nay: «vượt» TB trên q 98 / 99 / 99,6 % với ngưỡng riêng từng model (đuôi phình tự bị phạt), dung sai lấy từ nhiễu seed đo ngay trong cổng: (1) ô yếu vi Δ ≥ max(+8; 2 × max|Δ nhiễu|) ≈ +22,6; (2) ô mạnh vi+en ≥ −max(3; |Δ nhiễu|) ≈ −11,5; (3) tất cả vi+en ≥ ≈ −9,3. **Hệ quả:** pilot một seed fold 0 nằm dưới sàn phân giải; khả năng qua cổng 1 thấp kể cả khi hiệu ứng thật là +3–4 điểm recall như ước ở §7. Phép thử có sức mạnh thật là 5 fold × 2 seed ở thước 0,5 % (≈ 32 GPU-giờ) — Long quyết có bỏ qua cổng 1 hay không.
