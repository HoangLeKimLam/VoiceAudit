# BAO vong_1118 — hạ cổng g của `bg` (vi / en), giải phẫu 11g en, bộ thực tế en 3 seed, LoRA FTBE đoạn 8 s

Agent `vong_1118`. Mã `experts/P4/n1116/vong_1118/` (`v18.py`, `ssl_ft8.py` = bản sao `ssl_ft.py` có cờ, `h6ft8.py` = bản sao `h6ft.py` có `FT_CD`). Cache `experts/P4/cache/n1118_vong/` (≤ 15 GB). Job `9v_*`.

**Mốc so (điều phối 18/11): FBGME3_FTBE3** (`oof/fbgme3_<s>` cột 0, `oof/h6ftbe3_<s>` cột 1; gt `p4_ge_fbgme3f3_<s>_ns005`). Phía vi trùng FBGM3_FTBE3.

## §0. Cổng (đặt TRƯỚC khi xem số)

### Việc 1 — g cột 0 vi = 0,02 và 0 (`v18.py gvi`)
Cách: đúng `sg_fb.py day --g` / `kh.py fbg` (thành viên wh + zf + bg cùng cổng g, như `day.py`; 3 seed LoRA bg ghép 3 seed nền như `9j_40`) → MEPD (`kh.mep`) → **mọi tệp không phải vi natvi gốc lấy y nguyên `fbgme3_<s>`** (để en = ứng viên; `day.py` đổi cả cổng W phía en nếu không tách). Phép thử trong job: g = 0,1 phải tái lập `fbgme3_vft4v` (max|Δ| < 1e-3).
Cổng natvi (so FBGME3_FTBE3, thước cuối 3 seed): 10g vi TB ≥ +0,015 và không seed nào giảm > 0,01; 7a vi TB giảm ≤ 0,005; 11g vi TB giảm ≤ 0,005; 7b vi TB giảm ≤ 0,01 (BRIEF); vg vi (tổng 3 seed) ≤ +1; v03 vi ≤ +1; en không đổi.
Luật chọn nếu cả hai qua: 10g vi TB cao hơn, hoà → g = 0,02.
Qua → bộ thực tế `bao_kv.py`: không ô tụt > 2 điểm % và > 1 tệp; vu oan tệp thật ngoài / tệp dài vi tăng ≤ 1 tệp.
Lưu ý chế độ sản phẩm: bảng bộ thực tế chỉ có wh / zf tại đỉnh nền ≥ 0,1 (`score.cot_ghep` cổng `G_CONG`) → nếu qua natvi phải chấm thêm wh / zf (whisper A1 3 seed + Zipformer TR 3 seed) tại đỉnh 0,02–0,1 (hoặc mọi đỉnh) trên tệp vi bộ thực tế.

### Việc 3b — g của bg phía en = 0,02 và 0 (`v18.py gen`)
Cách: = `ghep_en/ge.py nat`, chỉ đổi cổng của bg trên đỉnh W (W đã gộp ở 0,1 giữ nguyên) → MEPD. Phép thử: g = 0,1 tái lập `fbgme3_vft4v`.
Cổng natvi (so FBGME3_FTBE3): 10g en TB không giảm; 7a en TB giảm ≤ 0,005; 11g en TB giảm ≤ 0,005; 7b en TB giảm ≤ 0,01; vg en ≤ +1; v03 en ≤ +1; vi không đổi.
Cổng bộ thực tế (`bao_kv.py`, nền vft4v, bg seed 0, không MEPD như harness ket_hop / ghep_en; so FBGE_FTBE = phía en của FBGME3): catlang_B en thay + chèn ≥ +5 điểm %; không ô nào tụt > 2 điểm % và > 1 tệp (vu oan: tăng); vu oan en tệp thật ngoài (ICSI + cven + tệp dài en) tăng ≤ 1 tệp. Nhận khi qua cả hai. Luật chọn như việc 1 (10g en).

### Việc 3a — giải phẫu 11g en (`v18.py giai11`)
Thước cuối, 3 seed, A = FBGM3_FTBE3, B = FBGME3_FTBE3. Thao tác ghép en có giao (IoU > 0): (i) cả hai · (ii) chỉ B · (iii) chỉ A. Phần Δ do (i) = n_i·(TB_B(i) − TB_A(i)) / n_B. **Luật: |phần (i)| ≥ 50 % |Δ| → lệch mép; ngược lại → chọn mẫu.** Biến thể sửa khai sau khi có giải phẫu, trước khi chạy; cổng: 11g en ≥ FBGM3 − 0,002, các chỉ số khác không tụt so FBGME3.

### Việc 3c — bộ thực tế en FBGME3 3 seed LoRA
`bg`, `bg_s1`, `bg_s2` chấm dày trên tệp en bộ thực tế, gộp trên nền vft4v (harness chỉ có nền seed 0 ở chế độ sản phẩm; 3 nền seed thật cần chấm lại cả chuỗi FT-4v / verify s1, s2 — không làm). Hằng số z theo seed LoRA trên nền `vft4vh`. Chỉ đo, không cổng → `experts/P4/dem/N1118_GHEP_EN_THUC_TE3.md`.

### Việc 2 — LoRA FTBE đoạn 8 s, tầng 7–18, không cache (`ssl_ft8.py`, `FT8_DOAN=8 FT8_TAM=1 FT8_K=6 FT8_ONLINE=1 FT8_HOP=2`)
Đoạn 8,015 s (400 khung), tâm ngẫu nhiên trong giữa ±1 s; LoRA r16 tầng 7–18 (K = 6; về 13–18 nếu smoke VRAM không đủ); thân chạy đầy đủ mỗi bước, wav nạp RAM (~24 h âm, fp16 ≈ 2,8 GB RAM, 0 đĩa); cùng `tam_hn.pkl`, đúng fold, 1 seed; chấm dày bước 2 s (mọi khung cách tâm ≤ 1 s, khớp phân bố học).
Cổng sàng lọc: AUC (a) vi ≥ 0,951 HOẶC bắt hợp H6 ở τ mức tệp vi ≥ 0,373. Qua → `h6ft8.py` (FT_CD mới, công thức FTBE: `--vi a2z,x1x,x1g,ft --en --enm ft`, LoRA seed 0 cho cả 3 nền) → ghép với cột 0 `fbgme3_<s>` → thước cuối so FBGME3_FTBE3: 7b vi TB ≥ +0,02 HOẶC 7b en TB ≥ +0,02; 7b vi / en TB không giảm > 0,01; 7a vi / en TB giảm ≤ 0,005; vg, v03 vi / en (tổng) ≤ +1. Qua → 2 seed LoRA nữa (`FT_SEED`) + 3 seed thật + bộ thực tế.

## §1. Chuỗi job

| job | hàng | loại | việc | DEP |
|---|---|---|---|---|
| `9v_01_g_nat` | cho/ | CPU | việc 1 + 3b natvi → `experts/P4/dem/N1118_G0.md`, `N1118_G0_EN.md`, `cache/n1118_vong/CONG_{vi1,en3b}.json` | — |
| `9v_02_bg_day_s12` | cho1/ | GPU 1 850 | chấm dày bg_s1 / bg_s2 trên tệp en 11 bộ thực tế → `cache/n1118_vong/day_bg_en_bg_s{1,2}_<bo>.pkl` | — |
| `9v_03_giai11` | cho/ | CPU | việc 3a → `experts/P4/dem/N1118_GIAI11_EN.md`, `cache/n1118_vong/GIAI11.json` | — |
| `9v_04_tt_en` | cho/ | CPU | việc 3c + 3b bộ thực tế → `experts/P4/dem/N1118_GHEP_EN_THUC_TE3.md`, `cache/n1118_vong/CONG_tt_FBGEg{002,0}_FTBE.json` | 9v_02 |
| `9v_20_ft8_smoke` | cho1/ | GPU 7 000 (chưa đo) | việc 2 smoke: K 6 và K 12, 20 bước, VRAM + s/bước; chấm dày 4 tệp | 9v_02 xong / lỗi |

**Chạy tay** (từ KHO, env như job): `experts/P4/dem/hang/{cho,cho1,xong}/9v_*.job`; `v18.py {gvi|gen|bang|giai11|day|tt}`.

## §2. Kết quả

- 18/11 ~12:30: phép thử `v18.py gen --g 0.1` (tay, CPU) tái lập `fbgme3_vft4v` **trùng bit** (max|Δ| 0; bg tác động 2 257 đỉnh en, cổng 0,1 chặn 2 408). `ssl_ft8.py selftest` đạt với K = 12 (mặc định, TAKE 0/2/4/6) và K = 6 (TOP 12, TAKE 6/8/10/12, FR 400, L 128 240).
- `9v_01`: phép thử `gvi --g 0.1` tái lập `fbgme3_vft4v` **trùng bit** (max|Δ| 0; 0 tệp vi đổi) → job tiếp sang g 0,02 / 0.
- NAS rất chậm về metadata (`gen` 1 seed: 24 phút tường, 12 s CPU) ⇒ ETA job CPU có thể gấp 2–3 lần ghi trên đầu job.
- Agent dừng lúc 9v_01 / 9v_02 đang chạy; chưa có số. Các job còn lại tự chạy theo DEP. **Chưa xích**: bộ thực tế việc 1 (cần chấm wh / zf tại đỉnh < 0,1), biến thể sửa của 3a, chuỗi học đầy đủ việc 2 (5 fold → bao → day → cổng → h6ft8 → ghep_thu → tc) — làm sau khi đọc smoke / giải phẫu.
