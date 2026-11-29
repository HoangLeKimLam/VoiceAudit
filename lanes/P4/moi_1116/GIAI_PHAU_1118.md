# GIẢI PHẪU 18/11 — vì sao các requirement P4 chưa đạt, trên ứng viên FBGME3_FTBE3

Agent `giai_phau_1118`, 18/11. **Chỉ chẩn đoán**: không học, không chọn tham số, không chấm lại mô hình, không mở âm thanh của tập sửa tay. Mã: `experts/P4/n1116/giai_phau_1118/`. Cache (< 50 MB): `experts/P4/cache/n1118_giai_phau/`.

## Bảng tổng

Ứng viên = FBGME3_FTBE3 (CONTEXT #335). Natvi / naten: thước cuối (higher + tách xoá, giải mã A2X @ 0,5 %/kênh), TB 3 seed, vi = (b) không VSS. Bộ thực tế: harness τ bỏ VSS (`bao_kv.py`), bản FBG_FTBE seed vft4v; cột ghép en lấy từ bảng FBGE_FTBE.
«% phần thiếu»: với 7b / 10 là % số thao tác bị trượt (hoặc % số dòng vu oan); với các ô điều kiện là % thao tác trượt.
«Trần nếu sửa»: chỉ sửa hết nhóm đó, giữ nguyên phần còn lại; đây là cận trên chẩn đoán, không phải dự báo.

| requirement | hiện tại | đích | thiếu | 2–3 nguyên nhân lớn nhất (% phần thiếu) | trần nếu sửa hết nhóm | đòn bẩy gợi ý | đã thử (CONTEXT #) |
|---|---|---|---|---|---|---|---|
| **7b vi** | 0,461 (P 0,74 · R 0,335) | 0,65 | 0,189 — giữ P 0,74 thì cần R ≈ 0,58 | trượt: **dưới τ 49 %** (z trung vị 0,73; chỉ 15 % trượt có z ≥ 0,9) · **không ứng viên 42 %** · nhầm loại 9 %. Trượt dồn vào **fade ≥ 20 ms** (49 % số trượt, 60–66 % nhóm không ứng viên) và **xoá kỹ** (R 0,11). Vu oan chỉ 59 dòng, 88 % là dòng xoá đặt trên mép GHÉP | dưới τ → 0,741 · không ứng viên → 0,711 · đúng loại (nhầm loại + dòng xoá ở mép ghép) → 0,559 · P = 1 → 0,502 · mọi trượt có fade ≥ 20 → 0,743 | tín hiệu / dữ liệu cho mối có fade ≥ 20 ms và xoá kỹ; đầu phân loại ghép ↔ xoá tại mối; đề cử ứng viên mới (FTBE gần như không chuyển ca nào từ «không ứng viên» sang «bắt», 0 / 433) | #296 X1TR, #299/#302 DCD, #300–#303 W2B/WXA, #305/#315 FTBE, #316 ba, #323 NG, #325 DD; đang chạy #334 ft8 |
| **7b en** | 0,617 (P 0,741 · R 0,530) | 0,65 | 0,033 — cần R ≈ 0,58 (+27 mối / seed) | trượt: **dưới τ 43 %**, trong đó 71 % sát τ (z ≥ 0,9) vì **τ en = 0,996–0,9995**: τ do 2–3 tệp thật ngoại lai quyết định, cùng một nhóm tệp ở cả 3 seed · **nhầm loại 28 %** (dòng ghép đặt ở mối xoá) · không ứng viên 28 %. Vu oan: 93 % là dòng xoá ở mép ghép | đúng loại → **0,790** · bỏ 2 / 3 tệp thật ngoại lai khỏi tập đặt τ → **0,656 / 0,680** · sát τ → 0,726 · P = 1 → 0,692 | (1) đầu phân loại ghép ↔ xoá; (2) kiểm nguồn / nhãn của 5 tệp thật en ngoại lai (`v6naten_nguyen_ban_0538, 0268, 0423, 0156, 0145`) rồi làm âm cứng đúng fold | như 7b vi; W2BE #300 (0,509 → 0,62) |
| **10g vi** | 0,713 | 0,78 | 0,067 (28,7 % thao tác chưa đạt) | **dưới τ (không dòng, z < 1): 17,3 % thao tác = 60 %** (z < 0,025: 8,3 %; 0,5–1: 8,8 %) · **lệch mép > 0,5 s: 6,4 % = 22 %** · đỉnh ≥ τ nhưng không có dòng ghép / nhầm loại: 5,0 % = 17 % | z 0,5–1 → 0,801 · z < 0,025 → 0,795 · lệch → 0,777 · mat_dong + nhầm loại → 0,763 | FBG đã chuyển sang «đạt» 29 ca z 0,5–1, 25 mat_dong và 28 lệch, nhưng **0 / 234 ca z < 0,025** (do cổng g 0,1 của gộp muộn) ⇒ hạ cổng g (vong_1118 đang đo); với ca lệch: ghép cặp đỉnh | #304 W2G, #312 MEPD, #321/#325 FBG, #322 KB; vong_1118 cổng g (#334) |
| **10x vi** | 0,335 | 0,78 | 0,445 | **không phát hiện 91 %** (không ứng viên 42 + dưới τ 49) · phát hiện nhưng lệch mốc hoặc nhầm loại 9 % (lệch 0,5–1,5 s chỉ 0,1 %) | nhầm loại → 0,394 (đây là trần của mọi sửa định vị) | 10x xoá ≡ recall 7b (cùng luật khớp ≤ 0,5 s) ⇒ đòn bẩy trùng 7b vi | như 7b; WXAD 10x 0,41 #303 |
| **10x en** | 0,530 | 0,78 | 0,250 | không phát hiện 72 % (dưới τ 43, không ứng viên 28) · **nhầm loại 28 %** · lệch 0,4 % | nhầm loại → 0,663 · + sát τ → ≈ 0,81 | đầu loại ghép ↔ xoá + tệp thật ngoại lai (như 7b en) | như 7b en |
| **tệp dài vi xoá ×0,37; vu oan tệp dài vi 8–12 %; yodas2 vi 4–5 %** (tóm từ `BAO_nen_cuc_bo.md`) | xoá 7 / 50 (14 %); vu oan 6 / 52; yodas2 7 / 135 | ≥ ×0,60; Req 4 ≤ 3 % | ×0,23 | 0 / 50 cũ là tạo tác τ có VSS (#327). Phần thật: đỉnh mối xoá ít lên ≥ 0,9 (24 % so với 48 % ở tệp ngắn; dưới τ 66 %, không ứng viên 20 %); gai giả cô lập trên tệp thật dài nhiều hơn ~7× và được mọi thành viên đồng ý (nền verify 0,73, X1-x z 5,3) | sát τ → 24 %; z ≥ 0,5 → 66 % (bỏ qua cái giá vu oan) | đang làm ở `9l_*`: phân loại vật lý gai giả rồi học X1 với âm cứng / âm tổng hợp | #327, #329, #330, DD #325 |
| **điều kiện < 0,60 × mức gốc** | 18 ô «!» (§5) | ≥ ×0,60 | — | mọi ô tệ: **dưới ngưỡng / mất ứng viên, không phải lệch mốc hay giải mã** (vượt τ mà không ra dòng ≈ 0 ở mọi bộ; đỉnh lệch khỏi mốc ≤ 0,03 s như tệp gốc). Kênh zalo / gọi ghi lại / VoLTE: z trung vị mối xoá vi từ 0,84 xuống 0,01–0,03; xoá khớp mô phỏng: 60 % mối không ứng viên; catlang_B en thay: z 0,06 | sát τ: catlang_B vi xoá 28 → 53 %; xoakhop vi xoá chỉ 9 → 11 % | học bền theo kênh mà không mất sạch (ba #316 đã đánh đổi); ứng viên cho mối xoá khớp (đồng bộ năng lượng / ngữ điệu, tách khỏi «mối nối tự nhiên») | #316 ba, #322 KB, #328 bg en, #323 NG |
| **tập sửa tay ≥ 60 %** | Claude vi 58 / 48 / 46 %, en 58 / 70 / 44 % · mô phỏng vi 33 / 40 / 15 %, en 31 / 34 / 17 % (thay / chèn / xoá) | ≥ 60 % | Claude: TB vi 51 %, en 57 %; mô phỏng 15–40 % | Claude: dưới τ 27–38 % với z trung vị 0,98–1,0 (sát τ); không ứng viên 11–37 % (cao nhất ở xoá en). Mô phỏng: điểm sụp hẳn (en thay z 0,09; không ứng viên 21–47 %) | Claude: sát τ → vi 73 / 67 / 54 %, en 58 / 67 / 56 % | cùng đòn bẩy «sát τ» (đuôi tệp thật, đúng loại); mô phỏng cần tín hiệu mới, không phải giải mã | #323 NG (không đổi được tập sửa tay) |
| **Req 4 phần P4** | natvi (b): vi 6–7 / 570 (1,1–1,2 %), en 7–9 / 660 (1,1–1,4 %) · natvi tệp thật VSS: **44–45 / 354 (12,6 %)** · ngoài: yodas2 vi 5,2 %, ICSI en 4 %, tệp dài vi 11,5 % · tách kênh vi 6,2 % | ≤ 1 % cho hai kênh (≤ 3 % hệ thống) | — | **vi: tệp gốc VSS**. Ở bộ điều kiện, cả 11 / 11 vu oan xoá vi nằm trên tệp nguồn VSS; còn 7 vu oan ghép là tệp không VSS. Tách kênh vi: 20 / 30 vu oan là VSS. Ngoài / tệp dài: kênh ghép (yodas2 5 / 7, ICSI 4 / 4) | — | kiểm nguồn VSS với P0 (mọi tệp thật VSS nằm ở fold 0; không được nghe ở lane này); âm cứng cột ghép cho kiểu yodas2 / ICSI | #327, #329 |

### 3 đòn bẩy lớn nhất (đánh giá của agent)

1. **Đầu phân loại ghép ↔ xoá tại mối** (khi cả hai cột cùng bắn quanh một mốc).
   - Trần 7b: vi +0,098 (lên 0,559), **en +0,173 (lên 0,790, vượt 0,65)**; 10x en lên 0,663.
   - Cũng gỡ thêm 3 % thao tác ghép vi đang bị nhầm loại (10g, 7a).
   - Rẻ: chỉ cần dữ liệu ở đỉnh đã có của hai cột và thành viên w2v-BERT. Không đụng luật giải mã của P0, vì nhãn loại đổi ngay trong cột (hạ cột kia tại chỗ đó).
2. **Đuôi tệp thật ở cột xoá en.**
   - 2–3 tệp `naten nguyen_ban` (voxp / edacc, cùng nhóm tệp ở cả 3 seed) đẩy τ en lên 0,996–0,9995.
   - 71 % số mối en «dưới τ» thật ra nằm sát τ (z ≥ 0,9).
   - Sửa riêng 2 tệp đó (kiểm nhãn / nguồn trước, rồi làm âm cứng đúng fold) ⇒ **7b en ≈ 0,656**; sửa 3 tệp ⇒ 0,680. Mỗi bước thêm chỉ 1–2 tệp thật vu oan.
   - Với vi, cùng phép này chỉ đưa 7b lên 0,48–0,53.
3. **Mối xoá có fade ≥ 20 ms và xoá kỹ ở vi.** Đây là phần recall mà không thành viên hiện có nào chạm tới.
   - Nhóm này chiếm 49 % số trượt và 60–66 % nhóm «không ứng viên».
   - R của nó 0,13–0,22, so với 0,49 khi không fade.
   - Từ TR3 sang FTBE, 0 / 433 ca «không ứng viên» chuyển sang «bắt»: gộp muộn tại đỉnh sẵn có không thể thêm ứng viên.
   - Trần nếu bắt hết nhóm fade ≥ 20 ms: 7b vi 0,743.
   - Cần bộ học nhắm đúng fade 20–50 ms và cách đề cử ứng viên không dựa vào đỉnh nền ≥ 0,02. DCD #302 thất bại ở khâu vượt τ, nên đề cử mới phải đi kèm thành viên mạnh hơn ở đúng nhóm này.

---

## 1. 7b (vi / en) — mối xoá

Mã: `gp_nat.py thu` (Ctx9 thước cuối + A2X, như `tc.py`) → `nat_<bound>.pkl`; `bang.py nat` → `cache/n1118_giai_phau/bang_nat.md`. Tái lập: 7b, 10x, 10g tính lại khớp đúng JSON thước cuối ở cả 6 bound (ứng viên + TR3, 3 seed).

**Nhóm của mỗi mối xoá** (thứ tự ưu tiên):
- `ok`: có dòng xoá cách mối ≤ 0,5 s.
- `tep_04`: tệp ra 04.
- `nham_loai`: có dòng ghép cách ≤ 0,5 s.
- `lech_xoa`: dòng xoá cách 0,5–1,5 s.
- `vuot_tau_khong_dong`.
- `duoi_tau`: max cột 1 trong ±0,5 s ≥ 0,02.
- `khong_ung_vien`.

**Dòng xoá vu oan:** trên tệp thật / ở mép ghép (≤ 0,5 s) / gần mối xoá / trên tệp 02 / trên tệp giọng máy / khác.

### 1.1 Phân rã F1 (TB 3 seed; trong ngoặc: TR3 cùng seed)

| | vi | en |
|---|---|---|
| 7b · P · R | **0,461** (0,424) · 0,740 (0,733) · 0,335 (0,299) | **0,617** (0,509) · 0,741 (0,752) · 0,530 (0,387) |
| mối · dòng xoá | 502 · 228 | 541 · 387 |
| R cần để đạt 0,65 khi giữ P | ≈ 0,58 (+124 mối / seed) | ≈ 0,58 (+27 mối / seed) |
| trượt: dưới τ | 162 = **48,7 %** (51,0 %) → trần 0,741 | 110 = **43,1 %** (54,9 %) → trần 0,765 |
| — trong đó z ≥ 0,9 / 0,5–0,9 / < 0,5 | 49 / 57 / 55 → mỗi phần +0,10–0,11 | **78** / 18 / 13 → +0,109 / +0,026 / +0,021 |
| trượt: không ứng viên | 141 = **42,4 %** (41,0 %) → 0,711 | 71 = 28,4 % (21,9 %) → 0,716 |
| trượt: nhầm loại (dòng ghép tại mối) | 30 = 8,9 % → 0,521 | 72 = **28,1 %** → 0,717 |
| trượt: lệch 0,5–1,5 s / ra 04 / vượt τ không dòng | 0,1 % / 0 / 0 | 0,4 % / 0 / 0 |
| vu oan: dòng xoá ở mép ghép | 52 = **87,7 %** số vu oan → +0,035 | 93 = **92,6 %** → +0,069 |
| vu oan: trên tệp thật / 02 / khác | 3,3 / 1,7 / 2,3 dòng | 3,7 / 0,7 / 3,0 dòng |
| **đúng loại** (nhầm loại + mép ghép) | **0,559** (+0,098) | **0,790** (+0,173) |
| P = 1 / R = 1 | 0,502 / 0,944 | 0,692 / 0,915 |

- **Giải mã không phải nút thắt:** «vượt τ mà không ra dòng» = 0 ở cả hai ngôn ngữ, cả 3 seed. Trần 2 dòng / khúc 14 s chưa bao giờ cắt mất mối xoá.
- **Nhầm loại là chuyện hai chiều.**
  - Ở vi, 22 / 48 dòng xoá đặt trên mép ghép (seed vft4v) nằm ở thao tác ghép mà chính thao tác đó trượt vì không có dòng ghép («ghép thành xoá»).
  - Ở mối xoá bị nhầm loại: en z cột 1 trung vị 0,96 và z cột 0 1,03; vi 0,33 và 1,00. Tức là cột ghép bắn mạnh hơn cột xoá ngay tại mối xoá.
- **τ cột xoá en đã chạm trần fp16.**
  - Ứng viên: τ en theo fold 0,9966–0,9995; TR3: 0,87–0,97.
  - Vì vậy nhóm «dưới τ» en đổi bản chất: TR3 có z trải đều; ứng viên có 71 % ở z ≥ 0,9, và 27–49 mối / seed có điểm thô ≥ 0,99 mà vẫn < τ.
  - `tran_tau.py` (chẩn đoán, bỏ qua A2X / trần khúc) — 7b nếu k tệp thật có max cột xoá cao nhất không tham gia đặt τ:

| k | vi (3 seed) | en (3 seed) |
|---|---|---|
| 0 | 0,470 / 0,458 / 0,456 | 0,613 / 0,653 / 0,584 |
| 1 | 0,486 / 0,467 / 0,463 | 0,635 / 0,663 / 0,635 |
| 2 | 0,513 / 0,476 / 0,477 | **0,651 / 0,666 / 0,650** |
| 3 | 0,526 / 0,484 / 0,489 | 0,670 / 0,687 / 0,683 |
| 5 | 0,535 / 0,516 / 0,512 | 0,693 / 0,713 / 0,707 |

  - Tệp thật en đứng đầu ở cả 3 seed: `v6naten_nguyen_ban_0538` (voxp, max 0,999–1,0 ở 0,7 s), `_0268` (voxp), `_0423` (edacc), `_0156`, `_0145`, `_0139`.
  - Đây là cùng một nhóm tệp, nên đáng kiểm nguồn trước khi coi là «gai giả»: VoxPopuli / EdACC có thể vốn có chỗ cắt ghép.
  - Phía vi: `v6nat_nguyen_ban_0126` (vox), `nat_nen_cuc_bo_ky_0021`, `_0339`, `_0412`.

### 1.2 Lát cắt (3 seed gộp; R ứng viên, trong ngoặc TR3)

| lát | vi R | vi: không ứng viên / dưới τ | en R | en: không ứng viên / dưới τ |
|---|---|---|---|---|
| mức thường | 0,40 (0,36) | 24 / 29 % | 0,58 (0,42) | 10 / 19 % |
| **mức kỹ** | **0,11** (0,09) | **48 / 39 %** | **0,23** (0,15) | 34 / 33 % |
| mức vụng | 0,53 (0,47) | 12 / 30 % | 0,65 (0,50) | 3 / 15 % |
| đa thao tác (da_*) | 0,28 (0,25) | 29 / 33 % | 0,44 (0,39) | 17 / 18 % (21 % lệch / nhầm loại) |
| fade 0 ms | 0,49 (0,43) | 13 / 30 % | 0,63 (0,48) | 7 / 16 % |
| fade 5 ms | 0,32 (0,27) | 27 / 34 % | 0,60 (0,43) | 8 / 18 % |
| **fade 20 ms** | **0,22** (0,20) | **44 / 32 %** | 0,45 (0,32) | 18 / 23 % |
| **fade 30–50 ms** | **0,13** (0,12) | **44 / 40 %** | **0,24** (0,18) | 33 / 33 % |
| xoá 1 từ / 2–3 / 4–6 / ≥ 7 | 0,32 / 0,30 / 0,40 / 0,37 | đều 22–33 % / 29–35 % | 0,50 / 0,54 / 0,56 / 0,55 | — |
| dB tại mối − trung vị tệp: ≥ 0 / −10…0 / −20…−10 / < −20 | 0,45 / 0,28 / 0,09 / 0,00 (n 197 / 277 / 26 / 2) | 16 / 36 / 35 / 50 % không ứng viên | 0,61 / 0,56 / 0,47 / **0,22** (n 183 / 203 / 106 / 49) | 8 / 12 / 15 / 36 % không ứng viên |
| nguồn | celeb 0,36 · vox 0,30 | — | voxp 0,63 · ami 0,62 · **edacc 0,38** | edacc: 20 / 24 % |
| fold 0 / 1 / 2 / 3 / 4 | 0,31 / 0,37 / 0,35 / 0,27 / 0,40 | fold 0: 41 % không ứng viên | 0,49 / 0,61 / 0,58 / 0,52 / 0,48 | — |

- **Fade là trục mạnh nhất:**
  - vi R giảm 0,49 → 0,13 khi fade tăng 0 → 30–50 ms;
  - nhóm fade ≥ 20 ms chiếm 40 % số mối nhưng 49 % số trượt và 60–66 % nhóm «không ứng viên»;
  - bắt hết nhóm này → 7b vi 0,743, en 0,790.
- **Số từ bị xoá không quan trọng** (R 0,30–0,40 ở mọi độ dài).
- **Vị trí mối:** gần như mọi mối vi nằm trong lời (chỉ 2 / 502 mối ở khoảng lặng < −20 dB). Mối xoá ở chỗ năng lượng giảm (−20…−10 dB, tức sắp vào lặng) khó nhất: vi R 0,09. Ở en, 49 mối nằm trong lặng chỉ bắt được 0,22.
- **Người nói:**
  - vi: phương sai R theo người / nhị thức = 1,67 (86 người); 20 % người có nhiều trượt nhất giữ 56 % số trượt nhưng cũng giữ 54 % số mối; 25 / 86 người R = 0.
  - en: tỉ lệ 1,30; 20 % người giữ 57 % trượt / 41 % số mối.
  - ⇒ có tập trung nhẹ, chủ yếu theo nguồn (edacc ở en). Không phải vài người nói gánh hết.
- **VSS** (vi_vss, chỉ báo — thước cuối bỏ VSS): 7b 0,40–0,44. Vu oan dòng xoá trên tệp thật VSS: 28 dòng / seed (so với 3,3 ở vi không VSS); xem §7.

### 1.3 So với giải phẫu cũ trên TR3 (#298) — FTBE đã gỡ gì

Ma trận chuyển nhóm (cùng mối, cộng 3 seed), TR3 → ứng viên:
- **vi:** 59 «dưới τ» và 8 «nhầm loại» chuyển sang «bắt»; 12 ca bắt bị mất. **«Không ứng viên» 420 / 433 giữ nguyên, 0 ca chuyển sang «bắt».**
- **en:** 205 «dưới τ» và 66 «nhầm loại» chuyển sang «bắt»; 40 ca bắt bị mất (28 xuống dưới τ, 12 sang nhầm loại). **«Không ứng viên» 205 / 218 giữ nguyên**, 1 ca chuyển sang «bắt».

#298 tính trên OOF thô cột 1 (gồm VSS, ±0,5 s, không giải mã): vi «không ứng viên» 32,6 %, «0,3–τ» 31,6 %, bắt 28,8 %. Thước của bảng này khác (bỏ VSS, có giải mã; tính theo % số trượt): «không ứng viên» 42 %, «dưới τ» 49 %. Cấu trúc giữ nguyên: **LoRA w2v-BERT chỉ chấm lại đỉnh sẵn có**, nên nhóm không ứng viên đứng yên.

## 2. 10g vi (0,713)

Nhóm = `k07_req10.loai` (như `ssl_ghep/giai_phau.py`, chép sang `gp_nat.py`). Thao tác ghép vi không Constraint 04.

| nhóm | TR3 (3 seed) | FBGM3 (3 seed) | % phần thiếu (FBGM3) | 10g nếu sửa hết |
|---|---|---|---|---|
| đạt | 69,7 / 68,7 / 66,6 % | 72,7 / 70,3 / 70,8 % | — | — |
| không dòng, z < 0,025 | 9,2 / 8,6 / 8,7 | 8,6 / 8,0 / 8,2 | **29 %** | 0,795 |
| không dòng, z 0,25–0,5 | 1,2 / 1,1 / 0,7 | 0,3 / 0,3 / 0,1 | 1 % | 0,715 |
| không dòng, z 0,5–1 | 8,4 / 9,3 / 11,5 | 7,9 / 10,2 / 8,4 | **31 %** | **0,801** |
| đỉnh ≥ τ nhưng không có dòng ghép (mat_dong) | 2,5 / 3,2 / 1,8 | 1,8 / 2,1 / 2,1 | 7 % | 0,733 |
| nhầm loại (dòng xoá trên chỗ ghép) | 2,4 / 3,1 / 3,4 | 2,6 / 3,4 / 2,9 | 10 % | 0,742 |
| lệch hẹp / rộng / hai chỗ | 3,2+2,3+1,2 / … | 3,4+1,8+0,9 / 3,2+1,8+0,7 / 3,7+2,6+1,0 | **22 %** | 0,777 (cả ba) |

- Tỉ lệ phát hiện : định vị : giải mã hoặc loại ≈ **60 : 22 : 17**. TR3 (BAO_ssl_ghep §1) ≈ 2/3 : 1/5 : phần còn lại ⇒ cấu trúc gần như không đổi.
- **FBG gỡ được gì** (ma trận chuyển, 3 seed):
  - sang «đạt»: z 0,5–1 → 29; mat_dong → 25; nhầm loại → 14; lệch → 28;
  - đổi lại, 25 ca z 0,5–1 thành mat_dong (đỉnh vượt τ nhưng không ghép được cặp);
  - **z < 0,025: 220 / 234 giữ nguyên, 0 ca sang «đạt»**. Gộp muộn chỉ chạy trên đỉnh có p nền ≥ 0,1 (cổng g), nên nhóm này không thành viên nào chạm tới. Đây đúng là việc 1 của `vong_1118`.
- Lệch: 93–97 % chỉ sai MỘT mép (BAO_ssl_ghep §1), chủ yếu do ghép nhầm cặp đỉnh.
- Tách theo loại / độ dài đoạn: xem BAO_ssl_ghep §1 (ghép kỹ thấp nhất). Bảng này không làm lại.

## 3. 10x vi / en

Theo `req_check`, với xoá thì `edge_ok` ≡ `seg_match` (mối cách vùng ≤ 0,5 s) ⇒ **10x xoá = recall của 7b** (khớp đúng: vi 0,3406 / 0,3327 / 0,3327; en 0,5231 / 0,5860 / 0,4806).

| | vi | en |
|---|---|---|
| 10x | 0,335 | 0,530 |
| không phát hiện (không ứng viên + dưới τ) | **91 %** số trượt (42 + 49) | **72 %** (28 + 43) |
| phát hiện nhưng lệch: dòng xoá cách 0,5–1,5 s | 0,1 % | 0,4 % |
| phát hiện nhưng nhầm loại: dòng ghép tại mối | 9 % | **28 %** |
| trần nếu sửa hết phần «lệch + nhầm loại» | 0,394 | 0,663 |

⇒ 10x vi là bài toán phát hiện. Định vị đỉnh chuẩn: ở bộ thực tế, đỉnh cột 1 lệch mốc trung vị 0,02–0,03 s. Đòn bẩy trùng với 7b; 10x en có thêm đòn bẩy «đúng loại».

## 4. Tệp dài vi xoá ×0,37 · vu oan tệp dài vi 8–12 % · yodas2 vi 4–5 % (TÓM, không làm lại)

Nguồn: `BAO_nen_cuc_bo.md` §1–§9, CONTEXT #327 / #329 / #330.

- **0 / 50 cũ là tạo tác ngưỡng** (#327). 358 tệp thật VSS đều nằm ở fold 0, đẩy τ fold 1–4 lên 0,999–1,0, trong khi bộ tệp dài không có tệp fold 0.
- **Sau khi bỏ VSS khỏi τ:** FBG_FTBE xoá 7 / 50 (×0,37), vu oan 6 / 52 (11,5 %), yodas2 vi 7 / 135 (5,2 %).
- **Giải phẫu bản này** (`gp_tt.py`, tệp dài vi xoá): bắt 14 %, dưới τ **66 %** (z trung vị 0,65), không ứng viên 20 %, vượt τ không dòng 0.
  - Sát τ (z ≥ 0,9) chỉ thêm 10 điểm; z ≥ 0,5 thì lên 66 %.
  - Ở tệp ngắn, đỉnh mối xoá lên ≥ 0,9 ở 48 % mối; ở tệp dài chỉ 24 % (AUC 0,67 so với 0,80).
- **Vu oan:**
  - Tệp dài vi 6 vu oan: 2 do ghép, 3 do xoá, 1 do cả hai.
  - yodas2 7 vu oan: **5 do ghép**, 2 do xoá.
  - Gai giả trên tệp thật dài được mọi thành viên đồng ý (nền verify 0,73, X1-x z 5,3, ft z 4,2) ⇒ vòng âm cứng ở mức LoRA không có đòn bẩy (DD = FTBE).
- Đang làm: chuỗi `9l_*` (phân loại vật lý gai giả, X1HN / X1TH). Agent này không làm trùng.

## 5. Điều kiện < 0,60 × mức gốc

Các ô «!» của ứng viên: vi từ `N1118_THUC_TE_KHONGVSS.md` (FBG_FTBE); en từ `N1118_GHEP_EN_THUC_TE.md` (FBGE_FTBE; τ en không đổi khi bỏ VSS). Ô dieukien_kenh tính × so với tệp gốc chấm lại cùng chế độ; các bộ khác × so với mức gốc natvi / naten.

| bộ | vi | en |
|---|---|---|
| tệp dài dev | xoá 14 % ×0,37 | — |
| vang trước | — | xoá 33 % ×0,59 |
| sửa tay Claude | chèn 48 % ×0,59 | — |
| sửa tay mô phỏng | thay 33 % ×0,46 · chèn 40 % ×0,50 · xoá 15 % ×0,41 | thay 31 % ×0,36 · chèn 34 % ×0,36 · xoá 17 % ×0,30 |
| kênh: gọi ghi lại | xoá 12 % ×0,45 | xoá 21 % ×0,43 |
| kênh: VoLTE | xoá 15 % ×0,55 | xoá 21 % ×0,43 |
| kênh: zalo tin nhắn | xoá 12 % ×0,45 | xoá 17 % ×0,35 |
| catlang_B (ghép khác bản ghi) | chèn 38 % ×0,47 | **thay 10 % ×0,12** · chèn 35 % ×0,38 · xoá 12 % ×0,22 |
| xoá khớp mô phỏng | thay 32 % ×0,45 · chèn 38 % ×0,47 · **xoá 9 % ×0,23** | thay 47 % ×0,56 · chèn 43 % ×0,46 · **xoá 12 % ×0,21** |
| tách kênh | — | xoá 32 % ×0,57 |

Không ô nào ở AMR-WB, WhatsApp / Telegram hay vang trước vi có «!».

**Giải phẫu** (`gp_tt.py` → `tt_<bo>.pkl`; `bang.py tt` → `cache/n1118_giai_phau/bang_tt.md`). Điểm dày đã chấm, FBG_FTBE seed vft4v, τ bỏ VSS; tái lập đúng số bắt của bảng harness. Nhóm: bắt / không ứng viên (max ±0,5 s < 0,02) / dưới τ / một mép ≥ τ / vượt τ không dòng.

| ô tệ nhất | n | bắt | không ứng viên | dưới τ | giải mã (vượt τ không dòng) | z trung vị | ghi chú |
|---|---|---|---|---|---|---|---|
| xoá khớp mô phỏng, vi xoá | 46 | 9 % | **61 %** | 30 % | 0 | 0,00 | sát τ chỉ thêm 2 điểm % |
| xoá khớp mô phỏng, en xoá | 103 | 12 % | **59 %** | 29 % | 0 | 0,00 | — |
| zalo, vi xoá (gốc cùng tệp) | 40 | 12 % (28 %) | 50 % (28 %) | 38 % (45 %) | 0 | **0,03 (0,84)** | 11 mối gốc bắt → 5 giữ, 5 xuống dưới τ, 1 mất ứng viên |
| zalo, en xoá (gốc) | 48 | 17 % (48 %) | 48 % (23 %) | 35 % (29 %) | 0 | 0,34 (1,00) | 23 mối gốc bắt → 7 giữ, 11 xuống dưới τ, 5 mất ứng viên |
| gọi ghi lại / VoLTE, vi xoá | 40 | 12–15 % | 50–52 % | 35 % | 0 | 0,01–0,03 | như zalo |
| catlang_B, en thay | 20 | 0 % | 25 % | **75 %** | 0 | **0,06** | mô hình không bắn (khớp #316: max cột 0 0,049) |
| catlang_B, en xoá | 40 | 12 % | 40 % | 48 % | 0 | 0,20 | sát τ → 40 % |

- **Không ô nào do giải mã hay do lệch mốc.**
  - Ở mọi bộ, «vượt τ không dòng» ≈ 0; chỉ có 1 thao tác ghép ở tệp dài vi là «một mép».
  - Đỉnh cột 1 lệch mốc trung vị 0,02–0,03 s, ở điều kiện cũng như ở tệp gốc ⇒ codec không làm trôi mốc.
- **Kênh zalo / gọi ghi lại / VoLTE** làm sụp điểm mối xoá: z trung vị vi từ 0,84 xuống 0,01–0,03. Phần lớn ca mất đi xuống «dưới τ», phần còn lại mất hẳn ứng viên.
  - Ghép vi qua kênh giữ z trung vị 1,0; mất do 16–37 % thao tác xuống dưới τ.
  - Ghép en zalo: thay z 1,20 → 0,89.
- **Xoá khớp mô phỏng** là dạng khác hẳn: 60 % mối không có ứng viên ngay từ đầu. Mô hình hiện tại không có tín hiệu cho mối xoá được «khớp» (đồng bộ năng lượng / nền), nên vấn đề không nằm ở ngưỡng.
- Hệ số × của dieukien_kenh tính so với «gốc chấm lại cùng chế độ»: vi xoá gốc chỉ 28 % (natvi OOF 38 %). Tức là chế độ sản phẩm int8 đã mất một phần trước khi qua kênh.

## 6. Tập sửa tay ≥ 60 % (CHỈ CHẤM — chỉ số tổng và điểm đã chấm, không nghe, không đọc âm thanh)

| bộ | lg | thay | chèn | xoá | so natvi cùng loại (thay / chèn / xoá) |
|---|---|---|---|---|---|
| sửa tay Claude | vi | 58 % (15 / 26) | **48 %** (10 / 21) | 46 % (12 / 26) | 72 / 80 / 38 % |
| sửa tay Claude | en (FBGE) | 58 % (15 / 26) | 70 % (19 / 27) | **44 %** (12 / 27) | 85 / 93 / 56 % |
| sửa tay mô phỏng | vi | 33 % | 40 % | 15 % (2 / 13) | — |
| sửa tay mô phỏng | en (FBGE) | 31 % | 34 % | 17 % | — |

Nhóm tổn thất (FBG_FTBE; cột ghép en = TR3 nên số bắt ghép en lệch 1–2 thao tác so với FBGE):

| bộ · lg · op | bắt | không ứng viên | dưới τ | z trung vị | nếu bắt thêm mọi z ≥ 0,9 |
|---|---|---|---|---|---|
| Claude vi thay / chèn / xoá | 58 / 48 / 46 % | 12 / 14 / 27 % | 31 / 38 / 27 % | 1,00 / 0,99 / 0,98 | 73 / 67 / 54 % |
| Claude en thay / chèn / xoá | 54 / 63 / 44 % | 15 / 15 / **37 %** | 31 / 22 / 19 % | 1,01 / 1,18 / 0,98 | 58 / 67 / 56 % |
| mô phỏng vi thay / chèn / xoá | 33 / 40 / 15 % | 14 / 22 / 15 % | 53 / 38 / 69 % | 0,96 / 0,97 / 0,64 | 53 / 56 / 31 % |
| mô phỏng en thay / chèn / xoá | 19 / 22 / 17 % | 32 / 23 / 47 % | 49 / 55 / 36 % | **0,09 / 0,17 / 0,10** | 22 / 24 / 28 % |

- Giải mã không tham gia: «vượt τ không dòng» = 0.
- **Sửa tay Claude:**
  - vi xoá đã ngang natvi (46 % so với 38 %);
  - ghép vi và en thiếu chủ yếu vì nằm sát dưới τ (z trung vị ≈ 1,0);
  - xoá en có 37 % mối không ứng viên;
  - **một nửa khoảng thiếu là vấn đề ngưỡng** — cùng đòn bẩy với 7b en: đuôi tệp thật, đúng loại.
  - Theo `BAO_sua_nguoi`, số trên bộ Claude có thể lạc quan.
- **Sửa tay mô phỏng en:** điểm sụp hẳn (z trung vị 0,09–0,17), nên ngưỡng không cứu được. NG (#323) đã thử bộ sinh «giống người» mà không đổi được tập này.

## 7. Req 4 — phần của P4 (vu oan tệp thật, τ đúng)

| tập | vu oan | do ghép / do xoá / cả hai | ghi chú |
|---|---|---|---|
| natvi (b) không VSS, thước cuối | vi 6 / 7 / 6 trên 570 (1,1–1,2 %) | vg 3 / 3 / 3; còn lại (≈ 3–4) do xoá | ngân sách 0,5 %/kênh ⇒ ≈ 1 % cho hai kênh: **vượt nhẹ** |
| naten, thước cuối | 8 / 9 / 7 trên 660 (1,1–1,4 %) | vg 4 / 6 / 5 | vượt nhẹ |
| **natvi tệp thật VSS** (không vào τ, báo riêng) | **45 / 44 / 45 trên 354 (12,6 %)** | vg 19 / 15 / 16; ≈ 28 dòng xoá / seed | nguồn chính của «vi vu oan có VSS» (harness: 47 / 800 = 5,9 %) |
| harness, natvi không VSS / có VSS | 8 / 504 (1,6 %) · 47 / 800 (5,9 %) | — | FBG_FTBE |
| bộ điều kiện (tệp thật vi, mọi kênh) | 18 / 258 | **11 xoá — cả 11 trên tệp nguồn VSS** · 7 ghép — cả 7 trên tệp không VSS | |
| tách kênh vi | 30 / 480 (6,2 %) | 7 / 22 / 1 | **20 / 30 là tệp nguồn VSS** (VSS 12,5 %; vox 5 %; celeb 1,3 %) |
| tách kênh en | 8 / 472 (1,7 %) | 8 / 0 / 0 | |
| tệp dài dev vi | 6 / 52 (11,5 %) | 2 / 3 / 1 | |
| tệp dài dev en | 0 / 19 (FBGE: 1 / 19) | — | |
| ngoài: yodas2 vi | 7 / 135 (5,2 %) | **5** / 2 / 0 | |
| ngoài: vlsp2 vi | 2 / 150 | 0 / 2 / 0 | |
| ngoài: ICSI en | 4 / 100 | **4** / 0 / 0 | |
| ngoài: cven, vlsp, fosd, fosd2, cvvi, datahive | 0 | — | |
| catlang_B, tệp thật | vi 1 / 18 · en 3 / 31 | en: 1 / 2 / 0 | |

- **Vi:** tệp gốc VSS là nguồn vu oan lớn nhất của kênh XOÁ, ở natvi lẫn các bộ dựng từ natvi.
  - Mọi tệp thật VSS nằm ở fold 0 (#327).
  - Cần P0 xác minh nguồn VSS (lane P4 không được nghe VSS).
  - Có thể đây là lời giải phần lớn cho bất thường «vu oan vi 4,3 %» trong `lanes/P4/CLAUDE.md` §3. Chưa kiểm trên hệ thống.
- **Tệp thật ngoài và tệp dài:** kênh GHÉP gây phần lớn (yodas2 5 / 7, ICSI 4 / 4, tách kênh en 8 / 8).
- Ở natvi không VSS, hai kênh góp gần đều nhau.

## 8. Chỗ yếu / chưa đo

- **Bộ thực tế:**
  - Giải phẫu dùng bản FBG_FTBE: seed vft4v, chế độ sản phẩm, không MEPD; cột ghép en = TR3, không phải bg.
  - Ô ghép en của ứng viên lấy số từ bảng FBGE_FTBE; nhóm nguyên nhân thì tính trên FBG_FTBE.
  - Harness giải mã bằng `decode_file`, khác A2X của thước cuối.
- **«Trần nếu sửa»:**
  - Cộng thẳng 1 dòng đúng cho mỗi mối, không thêm vu oan, không tính cái giá của việc hạ τ.
  - `tran_tau.py` bỏ qua A2X và trần 2 dòng / khúc, và giả định tệp ngoại lai «được sửa» mà không làm tệp khác cao lên.
  - Đây là cận trên chẩn đoán, không phải dự báo.
- **Năng lượng tại mối:** dB RMS 20 ms ±40 ms so với trung vị tệp, đo thô trên natvi / naten. Không có nhãn khoảng lặng thật.
- **Không đo:** 7a; 11g en (`vong_1118`); phân loại gai giả tệp dài (`9l_20`); tách nguyên nhân 10g theo loại / độ dài (đã có ở BAO_ssl_ghep §1); vang trước vi (n 12–13, quá nhỏ); natvi theo điều kiện kênh (`cfg` ≠ gốc).
- **Nghi vấn chưa kiểm:**
  - 5–6 tệp thật en ngoại lai có thật là «không sửa» không: nguồn voxp / edacc có thể đã có mối ghép từ khâu dựng.
  - Tệp thật VSS có mối cắt sẵn hay không.
  - Cả hai cần P0 / người nghe; lane này không được nghe.

## 9. Chạy lại

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
P=".venv/bin/python -X utf8 -B -W ignore"; D=experts/P4/n1116/giai_phau_1118
$P $D/gp_nat.py selftest; $P $D/gp_tt.py --selftest
$P $D/gp_nat.py thu --bound gt_p4_ge_fbgme3f3_{vft4v,vft4vs1,vft4vs2}_ns005 gt_p4_tr3_{vft4v,vft4vs1,vft4vs2}_ns005   # ≈ 20 phút (NAS stat chậm)
$P $D/gp_nat.py nang                                                                                     # năng lượng tại mối (natvi / naten)
$P $D/gp_tt.py --bo p4_xoakhop_mophong p4_dieukien_kenh p4_catlang_B p4_suatay_claude p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_that_ngoai_yodas2 p4_that_ngoai_vlsp2 p4_that_ngoai_icsi p4_tepdai_dev_vi p4_tepdai_dev_en
$P $D/bang.py nat > experts/P4/cache/n1118_giai_phau/bang_nat.md; $P $D/bang.py tt --bo <như trên> > experts/P4/cache/n1118_giai_phau/bang_tt.md
$P $D/tran_tau.py
```
