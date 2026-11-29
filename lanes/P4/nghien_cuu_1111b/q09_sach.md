# q09_sach — bộ chấm vu oan SẠCH cho VLSP / FOSD (12/11/2026)

Long duyệt 12/11: «fix VLSP, FOSD». Chỉ sửa phía CHẤM, không học lại mô hình. Bộ cũ `p4_that_ngoai_{vlsp,fosd}` giữ nguyên.
- Bảng đủ: `experts/P4/dem/N1111_Q09_SACH.md`.
- Mã: `experts/P4/n1111/q09_sach/{sach,buoc}.py`.
- Job: `experts/P4/dem/hang/{xong,log}/00_q09s_*`.

## 1. Bộ sạch (đạt `kiem_bo --moi` và `lockbox check`)

Quy tắc lọc:
- **Bỏ tệp trùng giọng tệp học.** Bỏ tệp có max cos ECAPA ≥ τN với tệp học cùng nguồn (ngưỡng τN như q09).
  - Tệp học = `p4_hoc_am_ngoai`.
  - Đã kiểm `p4_hoc_ft3` (148 khoá) và `p4_hoc_vangsau` (118 khoá): host lẫn donor đều nằm trong `p4_hoc_am_ngoai`, 0 tệp ngoài.
- **Thứ tự lấy:** tệp bộ cũ trước, sau đó kho chưa dùng (`VoiceAudit_dl/e4_ngoai/raw`, xáo ngẫu nhiên với seed cố định).
- **≤ 2 tệp mỗi cụm giọng.** Cụm gom bằng average-linkage, cos ≥ τ1 = 0,474 (FAR 1 % trên CV, đặt trước).
- **Lọc tập khoá trước khi chọn.** Lần chọn đầu lọc sau nên chỉ được 123 / 126 tệp; chọn lại có `--lai`, bản mới chứa trọn bản cũ.
- **Định dạng như E4:** 3–20 s, sr gốc ≥ 16 kHz, CC BY 4.0, mỗi tệp là một «người». Tệp giữ từ bộ cũ giữ nguyên `person` nên giữ nguyên fold.
- **Kiểm embedding:** ECAPA chạy GPU khớp cache CPU của q09, cos ≥ 0,99999.

| bộ | tệp | từ bộ cũ (sạch / 150) | từ kho (sạch / đã nhúng) | τN | cụm | max cos học TB | ≥ τ01 với học (kỳ vọng giả) | cặp trong bộ ≥ τN |
|---|---|---|---|---|---|---|---|---|
| vlsp2 | 150 | 40 (54) | 110 (1 207 / 3 341) | 0,770 | 116 | 0,596 | 81 = 54 % (≈ 50 %) | 7 / 11 175 |
| fosd2 | 150 | 53 (127) | 97 (2 071 / 3 000) | 0,767 | 90 | 0,607 | 91 = 61 % (≈ 45 %) | 10 / 11 175 |

Đọc bảng:
- VLSP sạch về giọng ở mức ngẫu nhiên: 54 % tệp có cos ≥ τ01 với tệp học, so với kỳ vọng giả ≈ 50 %.
- FOSD vẫn giống tệp học hơn ngẫu nhiên: 61 % so với 45 %. Có thể là cùng kênh / phòng thu, hoặc còn người trùng dưới τN, vì TPR cùng người ở τN thấp.

Thời lượng TB: vlsp2 7,3 s, cũ 8,4 s; fosd2 4,8 s, cũ 4,9 s. Bộ sạch không dài hơn bộ cũ.

## 2. Cách chấm

**Tệp ngoài:** chấm bằng mô hình của đúng fold người nói (person_fold = crc32 % 5), giống E4 / `cham_bo_moi` / `ft3 chambo`. KHÔNG lấy TB 5 fold.

**Các bước trên tệp mới:**
1. `trich_khung` (fuse1, khung XLS-R).
2. `ft3.py chambo` cho ft2 / ft4v / ft4vs1 / ft4vs2.
3. `fu_<tag>_<bo>` bằng `ft3_ghep.ghep`.
4. `cham_bo_moi --ban vft4v* --p6-tron ft4v*` (qua run_serial).
5. whisper A1 và Zipformer A2Z (`m_f<k>`) trên ứng viên cột 0 / cột 1.
6. Gộp ZW (zipwh) và X0 bằng hằng số theo fold từ bảng natvi.

**Kiểm tái lập:**
- Hàm gộp ZW / X0 của tôi tái lập đúng `m01_a2z_zipwh_<s>` / `q03x0_<s>` trên 60 tệp natvi × 3 seed, sai lệch 0.
- Đường suy luận thành viên tái lập OOF natvi: |Δlogit| max 0,019 trên 152 dự đoán (mel cache fp16).
- Đỉnh thiếu điểm thành viên: 0.

**Ngưỡng:** `DK.nguong` = phân vị 1 − 0,5 %/kênh của max điểm tệp thật natvi ở fold khác, dòng (a) và dòng (b) không VSS, tính riêng cho từng bản. Đây là ngưỡng của E4 / `KCD.tep_dai`, không phải bound `ghep_thu`.

**Giải mã:**
- Nền: giải mã v1.
- Đầy đủ: A2 ≤ 20 s (ghép f03 − 0,1 % + cặp 0,1 %).
- A1 chỉ dời biên dòng ghép, không thêm / bớt dòng, nên không đổi vu oan cấp tệp.
- W / X chỉ đổi tệp en, không liên quan hai bộ vi này.

## 3. Kết quả — vu oan 03 (tệp bị báo / 150), dòng (b) không VSS; dòng (a) gần như toàn 0

| bản | vlsp cũ | **vlsp2 sạch** | fosd cũ | **fosd2 sạch** |
|---|---|---|---|---|
| fcombo (verify_v1, E4 cũ) | 2 (1,3 %) | **4 (2,7 %)** [1,0; 6,7] | 0 | 1 (0,7 %) |
| nền vft4v / s1 / s2 | 1 / 0 / 2 | **6 / 2 / 4** | 0 / 0 / 0 | 1 / 0 / 0 |
| đầy đủ vft4v / s1 / s2 | 0 / 0 / 1 | **4 / 2 / 5** | 0 / 0 / 0 | 0 / 0 / 1 |
| nền, cộng 3 seed | 3/450 = 0,7 % [0,2; 1,9] | **12/450 = 2,7 % [1,5; 4,6]** | 0/450 | 1/450 = 0,2 % |
| đầy đủ, cộng 3 seed | 1/450 = 0,2 % [0,0; 1,2] | **11/450 = 2,4 % [1,4; 4,3]** | 0/450 | 1/450 = 0,2 % |

Theo kênh:
- Mọi vu oan của vft4v và của chồng đầy đủ nằm ở **kênh xoá**. Kênh ghép 0 ở mọi bộ, mọi seed. Riêng fcombo có 1 tệp ghép ở vlsp2.
- Dòng (a): chỉ 1 / 150 ở vlsp2 (fcombo; vft4vs1 nền và đầy đủ), còn lại 0.

Tách bộ sạch theo nguồn tệp, dòng (b):
- 40 tệp VLSP giữ từ bộ cũ: 0–1 / 40.
- 110 tệp VLSP mới: 2–5 / 110.
- Tệp mới bị báo có cos với tệp học thấp (0,43–0,59), nên là giọng thật sự chưa gặp chứ không phải rò.
- Tệp mới bị báo rải ở cả 3 shard parquet (2 tệp ở vlsp_0, cùng shard với bộ cũ), nên không phải lệch shard.

Tệp VLSP bị báo theo hợp các seed:
- Chồng đầy đủ: 6 tệp riêng biệt / 150.
- Nền: 8 tệp.

## 4. Kết luận

1. **Bộ VLSP cũ đánh giá thấp vu oan.**
   - Trên giọng sạch, vu oan (b) tăng khoảng ×4–10: nền 0,7 % → 2,7 %, chồng đầy đủ 0,2 % → 2,4 % (cộng 3 seed).
   - Mốc natvi (b) của STACK là 9/570 = 1,6 %. VLSP sạch cao hơn mốc này nhưng CI còn chồng nhau.
   - Toàn bộ phần tăng ở kênh xoá.
2. **Chồng đầy đủ không làm vu oan xấu đi so với nền** trên bộ sạch (11 so với 12 / 450). ZW + X0 không tạo vu oan mới trên tệp thật ngoài.
3. **FOSD gần như không đổi** (0 → 1 / 450). Nhưng FOSD vẫn giống tệp học hơn ngẫu nhiên ở ngưỡng τ01, nên chưa loại trừ hết khả năng rò.
4. **Rủi ro vu oan:** lời đọc tiếng Việt ngoài miền ở mức ≈ 2–3 % tệp, toàn ở kênh xoá. Vượt dự báo đăng ký trước của E4 (≤ 1 %, cận trên ≤ 2 %), nên **không còn ủng hộ** kết luận «vu oan vi chỉ do nguồn đã biên tập». E4 / E6 cần dùng `vlsp2` / `fosd2` thay bộ cũ khi báo vu oan ngoài.
5. **Chưa làm:**
   - Chưa đo bound `ghep_thu` / Ctx9 trên tệp ngoài; ngưỡng ở đây là của E4.
   - Chưa nghe 6–8 tệp VLSP bị báo để xem có chỗ cắt / biên tập thật trong nguồn hay không.
