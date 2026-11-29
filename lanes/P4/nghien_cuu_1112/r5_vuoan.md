# r5_vuoan — vu oan 03 (ghép cột 0, xoá cột 1) và phần của P4 trong Req 4 (12/11/2026)

## Cổng (ĐẶT TRƯỚC — ghi 12/11 17:05, trước khi có số)

Nhận xét cấu trúc (trước số): ở ngân sách 0,5 %/kênh ngưỡng mỗi kênh là phân vị max điểm tệp thật natvi (b) fold khác,
nên vu oan TRONG MIỀN (b) mỗi kênh bị ghim ≈ 0,5–0,7 % × 570 ≈ 3–4 tệp/seed bất kể mô hình. Mọi đòn bẩy «hạ điểm tệp thật»
trong miền sẽ chỉ hạ ngưỡng theo. Phần cải thiện được thật sự là (i) trùng lặp giữa ghép và xoá (hợp 03 < tổng hai kênh),
(ii) vu oan NGOÀI miền ngưỡng (VSS dòng (c), vlsp2, fosd2, EDACC / VoxPopuli) — nơi thứ hạng tệp thật lạ so với tệp thật natvi.

**Bước 0 (CPU, chỉ đọc OOF, không học):**
- B0-1 tách Req 4: số tệp thật (b) vi / (a) en bị báo CHỈ vì 03; Req 4 khi tắt hẳn 03 (records thật, giải mã A2X như REF).
- B0-2 một đặc trưng / cổng ứng viên xoá chọn trên natvi (b) OOF (fold-khác), áp vào dòng xoá:
  đạt khi ở CÙNG 7b vi (Δ ≥ −0,01 TB 3 seed) vu oan xoá trên tập ngoài miền chọn-được (VSS (c)) giảm ≥ 30 % tương đối
  và giảm ≥ 2 SE (SE Poisson theo √k của tổng 3 seed). vlsp2 / fosd2 chỉ BÁO.
  Lý do chọn VSS (c) làm bộ CHỌN: nằm trong OOF có sẵn, không trùng vlsp2 / fosd2; tệp thật VSS là «kênh chưa gặp» đúng nghĩa.

**Cổng nhận (3 seed nền vft4v / vft4vs1 / vft4vs2 @ 0,5 %, so REF `gt_p4_q02_zwxx0_<s>_ns005` cùng seed):**
- vu oan 03 (b) vi tổng 3 seed ≤ nền (26) + 1; vu oan 03 (c) VSS tổng 3 seed giảm ≥ 30 % và ≥ 2 SE;
- 7a vi / 7b vi / Req 10 ghép vi–en / Req 10 xoá vi–en TB không tụt quá 0,005 (7b 0,01); không seed nào tụt 7b vi > 0,02;
- RTF tổng ≤ 0,060 (đặc trưng phải rẻ, tính bằng phương pháp q12);
- vlsp2 / fosd2: báo số (không chọn), kỳ vọng không tăng.

### Bổ sung cổng (ghi 12/11 17:22, SAU B0-1, TRƯỚC khi có số B0-3)
- **Sửa B0-2:** VSS là nguồn đã biên tập (CONTEXT #E4b / 0811 «vss-nguon-bien-tap»): vu oan (c) có thể là vết cắt thật ⇒ KHÔNG dùng VSS làm bộ chọn. Chỉ báo.
- **B0-3 (giá để Req 4 en ≤ 3 %):** REF A2X, kênh 03 en chạy chặt hơn ngân sách (f03 0,4 / 0,3 / 0,25 %) hoặc phân vị `higher` @ 0,5 % (câu A4).
  Đạt khi có một arm cho Req 4 en ≤ 3,0 % ở CẢ 3 seed, đồng thời 7a en ≥ 0,80 và Req 10 ghép en ≥ 0,78 ở cả 3 seed và Req 10 ghép en TB tụt ≤ 0,005
  (7b en / Req 10 xoá en đã trượt P0 nên chỉ báo Δ). Đây là chọn điểm vận hành trong ngân sách của P4 (không hạ chỉ tiêu, không đổi thước).

---

## Kết quả (12/11 ~18:00). Bảng đủ: `experts/P4/dem/N1112_R5_VUOAN.md`. Mã: `experts/P4/n1112/r5_vuoan/{tach,req4,phan_ra,nghiem,ngat,ngoai}.py` (có selftest).

### 1. Phần của P4 trong Req 4 (records thật, giải mã A2X như REF, TB 3 seed)
| dòng | Req 4 | **chỉ vì 03 (P4)** | 03 + kênh khác | Req 4 khi TẮT hẳn 03 |
|---|---|---|---|---|
| vi (b), 570 tệp | 5,91 % (34 / 33 / 34) | **1,52 %** (9 / 8 / 9; xoá 4,0 · ghép 4,7) | 0 | **4,39 %** (25 tệp, cả 3 seed) |
| vi (a), 924 tệp | 7,47 % | 4,44 % | 0 | 3,03 % |
| vi (c) VSS @ ngưỡng (b), 354 tệp | 12,4 % | **11,3 %** (xoá 26 · ghép 13) | 0 | 1,13 % |
| en (a), 660 tệp | 3,28 % (3,48 / 3,18 / 3,18) | **1,31 %** | 0,7 | **1,97 %** |

- **vi:** kể cả P4 = 0, Req 4 vi (b) còn 4,39 % > 3 %. Sàn này do P3: `02_nen_cuc_bo` 16 tệp (2,8 %), `02_giong_toan_cuc` 4, `02_nen_toan_cuc` 3, `02_giong_cuc_bo` 2. Phần P4 tối đa gỡ được là 1,5 điểm.
- **en:** P4 giữ 1,3 điểm. Để Req 4 en ≤ 3 % ở mọi seed, P4 phải bớt 4 / 2 / 2 tệp (vft4v / s1 / s2), tức còn ≤ 6 tệp.
- **Hai kênh không trùng tệp:** 03 và 02 không trùng tệp bị báo (0 tệp vi). Vì vậy vu oan của P4 cộng thẳng vào Req 4.

### 2. Phân rã vu oan
**Trong miền (b) bị ghim bởi phân vị.**
- Đếm ở mức tệp, mỗi kênh có 4–6 tệp / ~580 (0,7–1,0 %), so với danh nghĩa 0,5 %. Phần dư đến từ câu A4 cộng với n nhỏ.
- Mọi cách «hạ điểm tệp thật» trong miền chỉ kéo ngưỡng xuống theo. Đây là giới hạn cấu trúc của thước: vu oan (b) không thể giảm rõ ở cùng ngân sách.

**Gom theo fold, nguồn, độ dài.**
- Fold 4 gom 14/25 lượt vu oan vi (b), dù chỉ chiếm 25 % số tệp.
- en ghép: 16/17 lượt ở fold 4, 13/17 là EDACC. en xoá: 9/12 là VoxPopuli. vi xoá: 7/12 là VSASV, phần lớn tệp 0–5 s.
- Chuẩn hoá hạng theo fold (không dùng nhãn) giữ nguyên tổng vu oan. Vậy nguyên nhân là tệp cụ thể, không phải mô hình fold 4 lệch.
- Độ dài: không có xu hướng đơn điệu (0,8–3,0 % / nhóm, số đếm 1–8) ⇒ hiệu chuẩn theo độ dài không có chỗ bám.

**Đặc trưng «ngắt tự nhiên» tại đỉnh xoá.**
| nhóm | n | tỉ lệ có lặng ≥ 0,1 s | nhảy dB | mức so p95 |
|---|---|---|---|---|
| FA (b) | 12 | 0 % | 4,1 | −9,7 dB |
| gần ngưỡng | 42 | 0 % | 5,5 | −13,1 dB |
| **TP thật** | 240 | 0 % | 4,8 | −9,4 dB |
| VSS | 83 | 24 % | 11,7 | −18,6 dB |
| vlsp2 (chỉ báo) | 12 | 8 % | 7,2 | −13,6 dB |

- FA trong miền giống hệt TP ⇒ cổng lặng / thở / nhảy mức không tách được, và mọi cổng như vậy sẽ cắt TP.
- Chỉ VSS khác TP (lặng, nhảy mức lớn). Nhưng VSS là nguồn đã biên tập (có thể là vết cắt thật) ⇒ không dùng để chọn.
- vlsp2 nằm giữa VSS và TP, n = 12, không đủ để dựng cổng.

### 3. Bước 0 B0-3 (cổng đặt 17:22) — **BẠI**
| cách chạy kênh 03 | Req 4 en theo 3 seed | ghi chú |
|---|---|---|
| f03 0,4 % | 3,33 / 3,03 / 3,18 % | |
| f03 0,3 % | 3,33 / 2,88 / 3,03 % | |
| f03 0,25 % | 3,33 / 2,88 / 2,88 % | Req 10 ghép en vft4vs2 0,779 < 0,78 |
| phân vị `higher` @ 0,5 % | 3,33 / 3,03 / 3,18 % | |

- **vft4v kẹt ở 3,33 %:** 6 tệp EDACC / VoxPopuli ở fold 4 có điểm 0,81–0,95, trên mọi ngưỡng tính từ fold 0–3.
- **Cái giá phía vi:** đổi theo cùng cách, 7a vi TB 0,798 → 0,782–0,794, mà vu oan vi tổng chỉ giảm 26 → 19–23.
- ⇒ Chỉnh điểm vận hành không gỡ được Req 4. Không chạy cổng nhận.

### 4. Hướng còn lại (chưa chạy) và câu hỏi P0
**H1 — âm cứng en lấy từ hội thoại gọi video thật.**
- Nguồn: EDACC / ICSI, CC BY, đúng fold, kiểm ECAPA không trùng giọng bộ chấm, cho cột ghép en.
- Bước 0 (CPU, chưa làm): đo xem đỉnh ghép trên 6 tệp fold 4 có dấu vỡ gói / PLC không (chuỗi mẫu 0, gián đoạn pha).
  - Nếu < 4/6 tệp có dấu ⇒ đóng.
  - Nếu có ⇒ FT nhỏ, cổng: vft4v en v03 ≤ 6, R10 ghép en không tụt > 0,005.

**Câu hỏi cho P0:**
- (a) A4 (phân vị lệch một bậc).
- (b) Req 4 vi cần P3 gỡ ≥ 9 tệp `02_*`; P4 không đủ.
- (c) Fold 4 gom tệp thật en khó ⇒ số vu oan en dao động theo cách chia fold.

---

## H1 — âm cứng hội thoại / gọi video cho cột ghép en

### Cổng H1 (ĐẶT TRƯỚC — ghi 12/11 17:39, trước khi có số)
- **Giấy phép trước khi học:** từng nguồn phải là CC BY / BY-SA / CC0, có văn bản giấy phép kiểm được; LDC hoặc NC thì loại (chỉ đo).
- **Bước 0 H1 (CPU)** trên các tệp thật en fold 4 bị báo ghép trong vft4v (6 tệp) và cả 3 seed: đo «dấu vỡ gói / PLC» tại đỉnh ghép (±100 ms):
  - (i) chuỗi mẫu gần 0 (|x| < 1e-4) dài ≥ 5 ms;
  - (ii) gián đoạn biên độ mẫu-mẫu > 8 × trung vị |Δx| của tệp;
  - (iii) lỗ phổ: khung 20 ms có năng lượng thấp hơn 2 khung kề ≥ 20 dB.
- **ĐẠT khi cả hai:**
  - ≥ 4/6 tệp có ít nhất một dấu tại đỉnh;
  - tỉ lệ dấu tại một vị trí NGẪU NHIÊN trong tệp EDACC / VoxPopuli thật không bị báo (cùng fold 0–4, 5 vị trí / tệp) ≤ 25 %, tức dấu đặc thù cho đỉnh chứ không phổ biến khắp nơi.
- **Kiểm giọng (nếu ĐẠT, trước khi học):** loại tệp âm cứng có max cos ECAPA ≥ τN (như q09_sach) với bộ chấm naten.
- **Cổng nhận (nếu học):**
  - 3 seed, so REF cùng seed: v03 en vft4v ≤ 6;
  - Req 4 en ≤ 3,0 % cả 3 seed;
  - 7a en ≥ 0,80, Req 10 ghép en TB tụt ≤ 0,005, không seed < 0,78;
  - vi không đổi (chỉ cột en);
  - RTF +0.

### Kết quả bước 0 H1 (12/11 ~17:55) — **BẠI**
Mã: `experts/P4/n1112/r5_vuoan/plc.py`. Đối chứng: 120 tệp thật EDACC / VoxPopuli không bị báo × 5 vị trí ngẫu nhiên.

| | (i) chuỗi ≈ 0 ≥ 5 ms | (ii) Δx > 8 × trung vị | (iii) lỗ phổ 1 khung | có dấu bất kỳ |
|---|---|---|---|---|
| tệp bị báo vft4v (6) | 1/6 | 5/6 | 0/6 | **6/6** |
| đối chứng (600 vị trí) | 3,0 % | 85,5 % | 0 % | **87,7 %** (> 25 %) |

- Theo cổng đặt trước: BẠI. Vế (a) ĐẠT (6/6 tệp có dấu) nhưng vế (b) trượt: tỉ lệ dấu ở vị trí ngẫu nhiên 87,7 % > 25 %.
- Toàn bộ «có dấu» là do (ii), dấu này bắn khắp tệp lời nói, nên không đặc thù cho đỉnh.
- Hai dấu đặc thù thật sự (i) và (iii): 1/6 và 0/6 ở tệp bị báo, so với 3 % và 0 % ở đối chứng.
- Kết quả giống hệt khi xét cả 9 tệp riêng biệt của 3 seed.
- ⇒ **Không có bằng chứng** rằng các tệp này bị báo vì vỡ gói / PLC. Cơ chế của H1 không đứng, nên không học, không xếp job GPU.

Giấy phép đã kiểm (12/11), ghi lại cho lần sau:
- **EdAcc:** CC BY-SA. Bản hiện hành datashare 10283/8983 kèm `CC_BY_SA_license_text.txt`. Hai bản trước (10283/4836, 10283/8911) đã bị rút vì «đổi giấy phép».
- **ICSI:** dùng bản Edinburgh (`groups.inf.ed.ac.uk/ami/icsi`), «released under the Creative Commons Attribution 4.0». Bản LDC2004S02 thì không dùng được. Manifest `p4_that_ngoai_icsi` trỏ đúng bản Edinburgh, CC-BY-4.0.
- Chưa kiểm ECAPA, vì bước 0 đã bại trước khi tới bước dùng dữ liệu.
