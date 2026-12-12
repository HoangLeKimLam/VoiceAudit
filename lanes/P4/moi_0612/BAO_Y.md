# BAO Y — D1: vang TRƯỚC rồi mới xoá, mẫu học mới cho LoRA cột xoá W6B2 (11/12)

Luồng Y (HUONG_NGOAI_1112 §1, hướng D1). Mã: `experts/P4/n1211/y/`. Báo cáo: `experts/P4/dem/N1211_Y.md`. Job `9h_y_NN_…`. Cache `experts/P4/cache/n1211_y/`.
Ghi lúc 11/12 ~10:15, TRƯỚC khi sinh mẫu và trước mọi job của luồng. Chưa có số đo nào của luồng.

## 1. Bản (một bản, không quét)

**Mẫu mới** (`y.py sinh`, CPU):
- Host: tệp THẬT natvi (bỏ nguồn VSS) / naten, cfg gốc, bỏ `giu_kin`, bỏ mọi host của tập chỉ chấm (`b2.host_cam()` = catlang, xoakhop, suatay, that_ngoai, tepdai_dev, dieukien*, vangtruoc, amilong; thêm `p4_xacnhan_ngoai`), qua `lockbox.Guard`. Đếm trước: 417 host trước khi bỏ host `p4_xacnhan_ngoai` + Guard, còn 411 (đếm lúc smoke, không phải số đo). Fold = `items.fold` của host (cùng fold với các hàng `tam_b2` của host đó).
- Không dùng `p4_hoc_am_ngoai` làm host: người nói trùng `p4_xacnhan_ngoai` (1 497 người).
- RIR: `cache/rir_bank_day.npz` (2 000, nguồn C2 / ft_ben) nối `cache/n1011_k02_vang/rir_k02.npz` (800, nguồn k02). Chỉ số (sau khi nối) chia 5 = 0 → phần THỬ; còn lại → phần HỌC. Không dùng `rir_bank.npz` (nguồn của `p4_vangtruoc`).
- Vang: chập RIR (cắt từ đỉnh |h|) vào host, chuẩn đỉnh về đỉnh bản khô (đúng hàm `vang` của `e2_sua_thuoc`).
- Xoá: bộ sinh có sẵn `e2_sua_thuoc._span` + `e2_sua_thuoc.sua(op="xoa")`. Chỗ lặng tìm trên bản KHÔ (như `p4_vangtruoc`): chuỗi khung 10 ms < `nguong_lang`, dài ≥ 0,08 s, cách đầu / cuối ≥ 0,3 s; các đoạn lời giữa hai chỗ lặng đóng vai «từ» (không có ASR cho mọi host). Kiểu nối chọn đều trong S1 / S2 / S3 / S4 / F. Cắt áp lên bản ĐÃ VANG ⇒ đuôi vang bị chặt cụt.
- HỌC: 3 biến thể / host (RIR phần HỌC, span, kiểu nối ngẫu nhiên theo md5(host)). Mỗi biến thể 3 hàng: dương tại mối (`joint`); âm tại tâm 2 chỗ lặng sẽ bị cắt, trên BẢN THẬT ĐÃ VANG cùng RIR (đúng vị trí, có vang, không cắt). nhóm `y`, nối CUỐI `tam_b2` ⇒ `cache/n1211_y/tam_y.pkl` (hàng 0..63 713 trùng `tam_b2`).
- THỬ (cổng bước 0): host fold 0, 3 biến thể / host bằng RIR phần THỬ, rng riêng; thêm 1 bản thật đã vang / host (chỉ để báo). Không vào bảng học.

**Học tiếp** (`y.py hoc --fold f`, GPU, tag `_w6b2y`, seed `FT_SEED`):
- Khởi từ `cache/n1118_vong/ft8/m_w6b2{,_s1,_s2}_f{f}.pt` (LoRA + đầu của W6B2, cùng seed).
- Cấu hình W6: `FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1`, `ssl_ft8.truc_tuyen` / `mo_hinh` / `chay_tren` / `cua_so` giữ nguyên.
- 600 bước (≈ 0,5 epoch W6B2), lô 32 = **28 hàng `tam_b2` + 4 hàng `y`** (tỉ lệ CỐ ĐỊNH 12,5 %), hàng học = fold ≠ f, rút ngẫu nhiên đều (rng theo fold, seed).
- AdamW wd 0,01; lr đỉnh = 1/3 của W6B2: LoRA 1e-4, `head.w` 6,7e-3, đầu khác 3,3e-4; OneCycle pct 0,1; autocast fp16, GradScaler, cắt grad 1,0.
- Lưu `cache/n1211_y/m_w6b2y{,_s1,_s2}_f{f}.pt`. Không chấm OOF trong job học (bound dùng chấm lại hàng (a) như `w6b2_cham.py`).

## 2. Cổng bước 0 — fold 0, seed 0 (đặt trước số)

Chấm DÀY (`ssl_ft8.day`, mô hình fold của từng tệp) bằng W6B2 seed 0 (`_w6b2`) và bản học tiếp seed 0 (`_w6b2y`, đủ 5 fold để có ngưỡng ngoài fold) trên: tệp natvi / naten mặc định của `tap_day` (tệp thật + tệp có mốc xoá), và bộ THỬ ở §1. Mã `y.py cong`.
- Điểm tệp = max khung. Ngưỡng cột theo ngôn ngữ = **max-tệp hạng 3 của tệp thật fold 1–4** (vi bỏ VSS), mỗi mô hình ngưỡng riêng.
- Mối xoá bắt được nếu max trong ±25 khung (±0,5 s) quanh mốc ≥ ngưỡng (như `ssl_ft8.bao_vang`).
- Vu oan = số tệp thật fold 0 (vi bỏ VSS) có max ≥ ngưỡng.

**Cổng:**
- C0a: bắt xoá trên bộ THỬ fold 0, gộp vi + en: học tiếp − nền ≥ **+5,0 điểm %** tuyệt đối.
- C0b: vu oan tệp thật fold 0: vi học tiếp ≤ nền VÀ en học tiếp ≤ nền.
- Trượt bất kỳ ⇒ ĐÓNG luồng D1 (không học seed 1 / 2).
- Chỉ báo (không xét): bắt theo ngôn ngữ, bắt mối xoá tự nhiên natvi / naten fold 0, vu oan trên bản thật đã vang fold 0.

## 3. Nếu qua bước 0 — dựng bản đủ

- Học tiếp seed 1 / 2 × 5 fold (`m_w6b2y_s1_f*`, `m_w6b2y_s2_f*`), xích DEP.
- Trong cây `VA_i8du`: chấm lại hàng (a) `tam_b2` cây DU bằng 3 seed ⇒ `oof_ft_w6b2y{,_s1,_s2}.npy` ⇒ TB ⇒ `oof_ft_w6b2ym3.npy`; `h6ft8 FT_TAG=_w6b2ym3 --ra h6w6b2m3y`; MULCQG luật giữ nguyên ⇒ `h6w6b2m3mulcqgy_<s>`; bound `gt_p4_w6b2m3mulcqg_y_<s>_ns005` (thay ĐÚNG cột xoá, cột ghép giữ `fbgme3_<s>`).
- A1R học lại trên bound mới, records `on_dinh.ghi_rec`, thêm LEN như `n1210/chac/chac.py cham` (vi LEN7V-R1, en LEN2, f03 0,5 %), TB 3 nền, bootstrap 500.
- Cổng chung G1–G4 của HUONG_NGOAI_1112 §2, nguyên văn: G1 tệp thật vi ≤ nền + 1, en ≤ nền + 1; G2 7b vi ≥ 0,5688 + 0,010; G3 7a / 10P4 / 11P4 vi ≥ nền − 0,005; G4 en 7b ≥ 0,65 và 10P4 ≥ 0,78, mỗi số ≥ nền − 0,005.
- Qua ⇒ bộ thực tế `n1210/chac/tt_cur.py` MỘT lần (cổng #430 / #480), báo riêng ô vangtruoc. `p4_vangtruoc` chỉ chấm.

## 4. Số đã thấy trước khi đặt cổng

- Nền hiện hành (HUONG_NGOAI §2): vi 7a 0,830 / 7b 0,569 / 10P4 0,661 / 11P4 0,827 / 13,7 tệp thật; en 7a 0,881 / 7b 0,709 / 10P4 0,815 / 11P4 0,869 / 17,3.
- `p4_vangtruoc` (#250, bản REF 13/11): xoá vi ×0,66, en ×0,46 so mức gốc; E2 (b): xoá 0–14 %. B2 (#385): vangtruoc en xoá 9 → 6 / 33.
- k02 #130: học tiếp FT-4v trên RIR vọng sớm (vang SAU khi sửa) không đổi ghép vang03 (29 → 29).
- Log W6B2 fold 0 (`9b2_20_hoc_f0`): 2,7 s / bước, 1 198 bước / epoch, VRAM 4,5 GB.
- Đếm host (417; fold 0 = 95). Không số đo nào của luồng.
