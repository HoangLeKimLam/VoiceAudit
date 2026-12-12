# `p4_ghep_xoa_v1` — kênh GHÉP lời thật và XOÁ lời của lane P4 (bản 1.2.0 + W45, 12/12/2026)

Gói này nộp **điểm OOF** của hai kênh P4 (hợp đồng H3, `lanes/CHUNG.md` §4) để P0 ghép thử bằng `ghep_thu`, cùng **bộ chọn mép A1R** dùng khi giải mã, **trọng số bản học toàn bộ dữ liệu** của mọi thành phần lane tự học, và **`score.py`** chấm wav mới (§6; đã kiểm khớp OOF, nhưng RTF CPU 2,45 — gấp ≈ 40 lần ngân sách lane 0,06, §5).

Bản 1.2.0 (11/12, CONTEXT #589a): `score.py` có thêm **lưới khung codec** (`luoi.py`, không mô hình, chạy TRƯỚC khi nạp mô hình): MULCQG cộng vào cột xoá vi; sự kiện LEN (vi LEN7V-R1, en LEN2) là **dòng thêm SAU giải mã** — P0 gọi `luoi.len_dong` (§6). Cắt RAM không đổi điểm: không nạp a2z seed 1–2, bỏ XLS-R fp32 12 tầng khỏi `lru_cache` sau khi dựng đầu. Bản 1.1 giữ nguyên ở `score_v11.py`. Số kiểm: §6b.

**W45 (12/12, CONTEXT #589 b / #592, cùng số bản 1.2.0):** (1) cột ghép vi gộp muộn với cổng **g = 0** (TR3 + bg cộng ở MỌI đỉnh, en giữ 0,1; `G_VI`); (2) **MK1** sau LEN: mỗi dòng ghép vi dời tối đa một mép tới đỉnh G6 dày mạnh hơn (`luoi.mk1`, (W, m) theo fold, fold 5 = (2, 4)); `score_file` trả thêm `"g6"` (logit dày) cho bước này; (3) **A1R học lại trên bound W4** (`weights/a1r_<nen>.pkl`; bản cũ giữ `a1r_<nen>_w6b2m3.pkl`). Tắt W45: `bo` thêm `"w4"` (cột ghép = 1.2.0 lưới) và `"g6"`, giải mã bằng `a1r_<nen>_w6b2m3.pkl`, không gọi `mk1`. Kiểm và RTF: §6b, §5.

Bản 1.1.0 (30/11) thay 1.0.0 (29/11): **có lại MEPD** (đầu dò «mép kia» của dòng ghép) vì đã học được bản toàn bộ dữ liệu có lưu trọng số; cột xoá, nền, ngân sách không đổi.

## 1. Tệp

| Tệp | Trong git? | Nội dung |
|---|---|---|
| `build.py` | có | dựng / kiểm OOF từ OOF thành phần; chép A1R; gom trọng số + MANIFEST; bảng chỉ tiêu |
| `hoc_cuoi/*.job` | có | lệnh học bản toàn bộ dữ liệu đúng như đã chạy (§3) |
| `score.py` | có | wav + ctx → `{"ghep": (T,), "xoa": (T,)}` (hợp đồng §4), §6 |
| `luoi.py` | có | lưới khung codec 1.2 (MULCQG + LEN, CPU, numba + scipy); `python luoi.py selftest` |
| `score_v11.py` | có | `score.py` bản 1.1 (không lưới), giữ để so |
| `weights/luoi_hang_so.json` | có | hằng số lưới theo fold 0–4 (OOF) / 5 (bản cuối): Z0, ngưỡng ghép vi cho bỏ-ghép, θ LEN vi / en, (W, m) MK1; nguồn ghi trong tệp |
| `tests/test_build.py` | có | test hàm thuần (không cần mô hình); `python score.py selftest` cho hàm thuần của score.py |
| `tests/kiem_score.py` | có | kiểm khớp score.py với OOF trong kho (cần kho + cache) |
| `card.json` | có | thẻ gói |
| `ghep_thu_p4_ghep_xoa_v1.md` | có | kết quả `v6.product.ghep_thu` trên OOF của gói (điểm vận hành mặc định §3.1) |
| `so_chi_tieu.md` | có | chỉ tiêu theo `req_check` ở thước cuối, kèm bootstrap |
| `oof_p4_ghep_xoa_v1.pkl` | KHÔNG (zip trọng số) | OOF nền `vft4v` (nộp chính): `{id: (T, 2) float16}`, cột 0 = ghép, cột 1 = xoá; 9 010 id = mọi tệp natvi / naten gốc |
| `oof_p4_ghep_xoa_v1_vft4vs{1,2}.pkl` | KHÔNG | cùng công thức trên 2 nền còn lại (đo độ ổn định) |
| `weights/` | KHÔNG | trọng số + hằng số, liệt kê đủ (byte, sha256, nguồn, vai trò) trong `weights/MANIFEST.json` — §3 |

Cột của lane được cắm vào nền P0 bằng:
```
python -m v6.product.ghep_thu --name p4_ghep_xoa_v1 --col ghep=experts/P4/p4_ghep_xoa_v1/oof_p4_ghep_xoa_v1.pkl:0 \
       --col xoa=experts/P4/p4_ghep_xoa_v1/oof_p4_ghep_xoa_v1.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025
```

## 2. Thành phần

**Cột 0 — ghép lời thật** = cột 0 của `experts/P4/oof/fbgme3_<nen>.pkl`:
1. nền P0 `vft4v` (fuse1 với đầu FT-4v, LoRA r16 trên XLS-R) + verify_v1 (HGB 44 đặc trưng hai phía);
2. gộp muộn tại đỉnh (cổng p ≥ 0,1): tiếng Việt = Zipformer TR (3 seed, có mẫu âm «tiếng đột ngột» TR) + whisper A1; tiếng Anh = W (whisper);
3. LoRA w2v-BERT 2.0 `bg` (r16 tầng 13–18, học có tăng cường vang / ồn / codec) cộng vào tại đỉnh, cả vi và en (`0,5 · z(bg)`, hằng số `weights/hs_bg.json`);
4. MEPD `_d24` (đầu nhỏ trên 4 tầng w2v-BERT 2.0 đóng băng, đoán mép còn lại của dòng ghép; `experts/P4/n1116/ket_hop/kh.py mep`).

**Cột 1 — xoá lời** = cột 1 của `experts/P4/oof/h6w6b2m3_<nen>.pkl`:
1. H6 = z-trung bình a2z (XLS-R a1 + Zipformer), x1x, x1g (đầu xoá theo tầng);
2. cộng TB logit 3 seed LoRA w2v-BERT 2.0 đoạn 6 s `_w6b2` (âm khó B2: bản «rút lặng» lành tính + hội thoại en ngoài miền).

**Lưới khung codec (1.2, `luoi.py`; mã chép nguyên từ nguồn đã đo, kiểm §6b):**
- *Thay cột (trong `score.py`)* — **MULCQG**, chỉ vi, cột xoá: z «lưới đổi pha» (`luoi.z_cat`) của 4 giả thuyết codec (MP3 48k / 44,1k khối 576, AAC 44,1k / 48k khối 1024, cửa sổ sin; q tính bằng MDCT trượt numba fp64 của luồng R, trùng `luoi.ma_tran` từng ô). Tại mỗi đỉnh xoá `dinh_x(verify xoá)`: d = argmax cột xoá trong ±2 khung; **bỏ** nếu cột ghép P4 (trước MEPD) trong d ± 0,5 s ≥ ngưỡng ghép vi của fold; ngược lại logit cột xoá tại d + max(0, z_max(d ± 0,5 s) − Z0[fold]), 2 khung kề nhân tỷ lệ (`cuc_bo.cong`). Đây là luật bộ thực tế (`luoi_tt.tang`, TTCUR); bound natvi `gt_p4_w6b2m3mulcqg_*` dùng cột ghép của bound nền + ngưỡng b0 thước cuối cho bước bỏ (P4 không có bound lúc chấm).
- *Dòng sau giải mã (P0 gọi)* — **LEN**: vi LEN7V (3 giả thuyết, 44,1k/1024 «sk» = max(sin, KBD α 4); Viterbi có trôi ±12 mẫu / khung, giá 3) với R1; en LEN2 (16k/512 KBD gộp modulo 128, Viterbi không trôi). Tệp có zg ≥ 10 thì giải Viterbi với giá đổi lưới θ[fold] → sự kiện «ghép» (đoạn giữa ≤ 5 s có lưới riêng) / «xoá» (một lần đổi). `score.py` chỉ TÍNH sự kiện (`luoi.truoc(...)["len"]`); thêm dòng là `luoi.len_dong` (§6).
- *W45* — cột ghép vi: `tr3(..., g = G_VI = 0)` + `cot0_moi(..., g = 0)` (= `experts/P4/n1211/wg/w4tt.py cot` + `kh.cot0_moi` với `G_CONG` 0 của harness WG); ngưỡng ghép vi cho bỏ-ghép MULCQG không đổi (đo lại trên `wgfbg0_vft4v`: trùng 6 / 6 fold). **MK1** (`luoi.mk1` = `experts/P4/n1211/wg/tt_wg.py mk1`): đỉnh G6 (`find_peaks` cách 15 khung) cách mép 0,5 < |t − E| ≤ W, nằm trong dòng, lợi = g6[đỉnh] − max g6 quanh mép ± 0,1 s ≥ m; (W, m) = luật `w5b` (`experts/P4/n1211/w/w.py`): fold 0–4 (2,4) / (3,2) / (2,2) / (2,4) / (2,4), **fold 5 = (2, 4)** (cùng luật trên mọi fold, `experts/P4/n1211/sc/w5b_f5.py`; (2,2) và (2,4) hoà 0,668589281, phá hoà chọn m lớn). G6 dày = `W2B.day` (= `ssl_ft8.day`: đoạn 6 s bước 2 s, lưới 2 khung), trọng số `weights/ghep_g6_f5.pt`.
- Hằng số `weights/luoi_hang_so.json` (không đặt mới; fold 5 = cùng luật trên mọi fold): Z0 = p99 z tại ứng viên tệp thật (4,25 / 4,25 / 4,289 / 4,25 / 3,939 / **4,25**); ngưỡng ghép vi = phân vị 1 − 0,5 % max cột ghép FBG tệp thật vi không VSS, nền DU (0,9935 / 0,9907 / 0,9934 / 0,9924 / 0,9857 / **0,9920**); θ LEN vi = max λ* tệp thật (27,86 / 28,80 ×4 / **28,80**), en = phân vị 0,995 (11,74 / 17,80 / 11,74 / 17,80 / 11,74 / **11,74**). Dựng: `experts/P4/n1211/sc/hang_so.py` (trong cây VA_i8du; tự kiểm ngưỡng ghép CU = #462, θ 0–4 = cache TTCUR).

**Giải mã** (thước cuối của P0: phân vị `higher`, tách dòng xoá): A2X = `decode_file` + A1 (chọn mép dòng ghép trong ~24 đề cử bằng HGB dự đoán IoU) + kênh cặp đỉnh dài (`experts/P4/n1111/q02_req10_en/wx.py giai_ma("A2X")`). **A1R** = A1 học lại trên chính bound của gói. Đặt `experts.P4.n1111.m05_req10.kenh_cap_dai.ZA1_PKL` = `weights/a1r_<nen>.pkl` trước `giai_ma` (xem `experts/P4/n1126/kiem/on_dinh.py ghi_rec`).

Mã dựng từng thành phần: `experts/P4/dem/UNG_VIEN_2211.md` §2 (cột 0 / cột 1) và `experts/P4/dem/UNG_VIEN_2711.md` (A1R); bản học toàn bộ dữ liệu: §3.

## 3. Trọng số (bản học toàn bộ dữ liệu = «fold 5» / «cuối»)

Dựng / kiểm: `python experts/P4/p4_ghep_xoa_v1/build.py trong_so` (chép A1R, link các tệp từ `experts/P4/cache/`, xuất `hs_bg.json`, ghi `MANIFEST.json` có sha256). Lệnh học đúng như đã chạy (kể cả biến môi trường): `hoc_cuoi/*.job` — `9c1_*` (29–30/11: LoRA xoá, MEPD, bg) và `72_tr3_full_s*` (15/11: TR); mỗi tệp là một script bash chạy từ gốc kho.

| Tệp trong `weights/` | Thành phần | Mã học |
|---|---|---|
| `xoa_w6b2_s{0,1,2}_f5.pt` | LoRA w2v-BERT 2.0 cột xoá, 3 seed (23 MB / seed) | `experts/P4/n1116/vong_1118/ssl_ft8.py hoc --fold 5 --tag _w6b2` (biến `FT8_*`, `FT_SEED`: job `9c1_1{0,1,2}`) |
| `ghep_bg_f5.pt` | LoRA w2v-BERT 2.0 `bg` cột ghép (12 MB) | `experts/P4/n1129/cuoi/bg_cuoi.py hoc --cot ghep --tag bg --folds 5` |
| `ghep_mepd_d24_cuoi.pt` | MEPD `_d24` (1,2 MB; kèm `NL`, `D`, `OFF`, `ep`, `bs`) | `experts/P4/n1129/cuoi/mep_cuoi.py cuoi` (kiểm `kiem`: đặc trưng trích lại tương quan 1,0000 với bản gốc) |
| `ghep_tr_s{0,1,2}_f5.pt` | Zipformer TR cột ghép vi, 3 seed (258 MB / seed) | `experts/P4/n1113/zip_cao/zc.py hoc --fold 5 --seed s` với `HN_XC`, `HN_D` (job `72_tr3_full_s*`; mẫu âm TR: `experts/P4/n1115/hn/tr_fb.py`) |
| `a1r_<nen>.pkl` | A1R (HGB) học trên bound W4 (W45): `models["khong_ft"]["oof"][k]` cho OOF, `["full"]` cho bản nộp | `VA_i8du/experts/P4/cache/giai_ma_hoc_w6b2m3mulcqgw4_<nen>_ns005.pkl` (luồng W, `n1211/w/w4b.py` + `luoi_du.py a1r`) |
| `a1r_<nen>_w6b2m3.pkl` | A1R bản 1.1 / 1.2.0 trước W45 (giữ để so) | `experts/P4/n1126/gmh/gmh.py hoc --s <nen>` |
| `ghep_g6_f5.pt` | G6 (W45 / MK1): LoRA w2v-BERT 2.0 đoạn 6 s cột ghép (23 MB) | `experts/P4/n1116/vong_1118/ssl_ft8.py hoc --fold 5 --tag _g6` (bảng `cache/n1122_g6/tam_g6.pkl`, `FT8_K=6 DOAN=6 TAM=0,75 ONLINE HOP=2`, seed 0 — đúng job `9e_1{0..4}_g6_hoc_f*`; `hoc_cuoi/9i_sc_10_g6_hoc_f5.job`, 12/12, 3 728 bước, 59 651 hàng) |
| `hs_bg.json`, `hs_tr3.json`, `hs_ft_w6b2m3.json` | hằng số chuẩn hoá z theo fold 0–5 (5 = sản phẩm) của bg (vi / en), TR3, LoRA xoá (vi / en) | `build.py trong_so`, `n1116/thuc_te/tt.py hs` |

Dùng lại hai gói trước (zip trọng số riêng, liệt kê trong `MANIFEST.json` → `goi_cu_dung_lai`): `experts/P4/h6i8_v1/weights/` (FT-4v, FT-2, verify, A1 × 3, a2z × 3, x1, PCA, hằng số) và `experts/P4/verify_v1/weights/`.

**Mô hình nền HF — P0 tự tải đúng revision** (không có trong zip; `MANIFEST.json` → `nen_hf`):

| Repo HF | Revision | Giấy phép | Cần cho |
|---|---|---|---|
| `facebook/w2v-bert-2.0` | `da985ba0987f70aaeb84a80f2851cfac8c697a7b` | MIT | LoRA xoá × 3, LoRA `bg`, đặc trưng MEPD |
| `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | `f7050b586236dc910d1157f430def2d0647b02b4` | Apache-2.0 | `h6i8_v1/weights/xlsr12/model.pt` (12 tầng đầu): tải nền rồi chạy `python experts/P4/h6i8_v1/lay_xlsr12.py` (230 / 230 tensor trùng giá trị bản đã dùng; script tự kiểm mã tensor — sha256 của tệp sẽ khác vì `torch.save` ghi tên tệp) |
| `openai/whisper-small` | `973afd24965f72e36ca33b3055d56a652f456b4d` | Apache-2.0 | chỉ khi HỌC LẠI A1; lúc chấm chỉ cần config (đã có ở `h6i8_v1/weights/whisper_small/`) |
| `zzasdf/viet_iter3_pseudo_label` (VietASR Zipformer-vi) | — (sha256 `pretrained.pt` trong MANIFEST) | Apache-2.0 | chỉ khi HỌC LẠI Zipformer (a2z / x1 / TR) |

Mã đọc nền từ `$HF_HOME/hub` (`experts/P4/n1116/ssl_lon/ssl_lon.py`: `HUB = $HF_HOME/hub`); `experts/P4/n1111/m01_nen_vi/a1.py` (chỉ dùng khi học lại A1) ghi cứng đường cache của máy P4 — sửa `HUB` ở đầu tệp nếu học lại.

## 4. Kiểm đã chạy (30/11)

- `tests/test_build.py`: đạt.
- `build.py kiem`: 3 nền, mỗi nền đủ 9 010 / 9 010 id natvi / naten gốc, mảng (T, 2) float16 trong [0, 1] — đạt.
- OOF gói khớp tuyệt đối cột nguồn (max |Δ| = 0 cả hai cột, 3 nền); bound `ghep_thu` dựng từ OOF gói trùng bit với bound của ứng viên đã đo (`gt_p4_w6b2m3_vft4v_ns005`, max |Δ| = 0).
- Trọng số bản toàn bộ dữ liệu: bg học lại fold 0 so bản OOF gốc tương quan 0,988 / 0,983, AUC 0,955 vs 0,958 (GPU không tất định, không trùng bit); MEPD: đặc trưng trích lại tương quan 1,0000.
- `score.py` — `tests/kiem_score.py thanh_phan --fold 0 --n 16` (mô hình fold 0, đúng đoạn cắt của hàng bảng học): LoRA xoá TB 3 seed tương quan 1,0000 với OOF (max |Δ logit| 0,069), LoRA bg 0,9995 (0,445; OOF fp16 GPU vs score.py fp32 CPU); MEPD P(không) max |Δ| 0,002, quyết định và lệch chọn trùng 100 %.
- `score.py` — `tests/kiem_score.py dau_cuoi --fold 0 --n 18` (chế độ sản phẩm, đỉnh ở giữa đoạn; 9 tệp vi + 9 en có đỉnh): cột ghép trước MEPD max |Δ| ≤ 0,002 mọi tệp, cột xoá ≤ 0,041 (đa số ≤ 0,005), mọi đỉnh xoá > 0,1 trùng; sau MEPD 3 tệp lệch 0,02–0,35 vì MEPD không có mô hình theo fold (kiểm fold 0 buộc dùng bản cuối đã học chính tệp đó). Chỉ so tệp có `meta.fold` của manifest = fold theo người nói (sửa 04/12): điểm FT-4v OOF của 3 086 / 9 010 tệp gốc (tệp có `meta.fold` của manifest khác fold theo người nói) là điểm **fp32** của chính mô hình fold theo người nói (bước int8 `experts/P4/n1111/q06_rtf/int8_ft4v.py` chỉ tính lại tệp có `meta.fold` = fold, 5 924 tệp) — không lộ người nói (kiểm 04/12: OOF fold k chứa đúng và đủ tệp gốc fold theo người nói k), nhưng khác đường tính int8 của sản phẩm, nên không so trùng bit với score.py.

## 5. Chưa có / giới hạn

- **W45 (12/12)** — cùng đo `n1211/sc/ss.py` (bo `BO11`, fold 5), nhưng máy tải 35–50 và mọi khâu không đổi cũng chậm 1,1–4 × so lần đo 1.2.0 ⇒ chuẩn hoá theo hệ số tải (tổng nen_xlsr + verify + h6 + w6 hai lần đo): tệp vi 302 s RTF 3,01 → **≈ 6,4** (thô 8,18): **G6 dày ≈ 3,4** (thô 1 334 s), TR3 + bg ở mọi đỉnh 0,02 → 0,36; 10 tệp ngắn vi 1,4–3,6 → **≈ 3,2–8,6** (G6 0,8–3,7; TR3 + bg ở tệp có nhiều đỉnh thấp tới 3,0). en không đổi (trùng bit, không G6). **RAM đỉnh** +0,4 GB: vi 302 s 6,14 → **6,55 GB**, ngắn 6,14 → 6,56, en 5,71 → 5,97 (ru_maxrss). G6 trên CPU fp32 khác GPU fp16 của OOF: tương quan ≥ 0,9997 / max |Δ logit| ≤ 0,3 trên tệp > 6 s, nhưng tệp ≤ 6 s (một đoạn đệm 0) tới 0,98 / 4,0 logit — MK1 trên tệp ngắn có thể quyết khác harness.
- Lưới lạnh 1,33 của lần đo 1.2.0 **không do JIT** (`n1211/sc/tg_lanh.py`, job `9i_sc_16`): biên dịch numba 2,7–9,9 s; `luoi.truoc` tệp 302 s có torch đã nạp 0,52–0,65, sau khi nạp mô hình 0,52–0,55; cùng hàm, chỉ numpy, lại 2,0–4,3 trong lúc tải máy 57 → 103 (thời gian CPU 411–1 154 s so 137–153 s) ⇒ dao động do tranh nhân / băng thông của máy dùng chung, không sửa mã (cache=True không cần).

- **1.2 (11/12, `experts/P4/dem/N1211_SC.md`)**, `score_file` một tiến trình lạnh, bo = `BO11`, fold 5, tự chạy cả thân XLS-R (ctx chỉ fuse1 + lang), torch 4 luồng, máy tải 60–80 (cận trên): **RAM đỉnh** tệp vi 302 s 7,03 → **6,14 GB**, tệp en 119 s 6,71 → **5,71 GB**, 20 tệp ngắn 6,89 → **6,14 GB** (trần 8 GB). **RTF** (không tính nạp): tệp vi 302 s 1,88 → 3,01 (riêng lưới 1,33 lúc đo lạnh trong tiến trình; đo riêng `luoi.truoc` 0,37 tường / 4 luồng numba, 0,47 / 1 luồng: MULCQG 0,15, KBD của LEN7V 0,30–0,33), tệp en 1,79 → 1,89 (LEN2 0,14), tệp ngắn vi 2,48 → 2,38 / en 1,51 → 1,50 (lưới 0,36 / 0,15).

- **RTF quá ngân sách:** tệp 302 s (vi, `p4ddv_that_yt_Ndzg_k4nRVQ_l00`), fold 5, CPU 4 luồng: **RTF 2,45–2,60**, nạp mô hình 25 s, RAM đỉnh 11,8 GB. Ngân sách lane P4 (`lanes/CHUNG.md` §3.3) ≤ 0,06. Chia thời gian (60 s đầu tệp đó): thân XLS-R int8 của nền h6i8 54 % (phải 1 luồng: int8 động đổi kết quả theo số luồng), MEPD chạy w2v-BERT cả tệp 31 %, LoRA xoá × 3 10 %, còn lại ≈ 5 %. Hướng giảm (chưa làm): nhận `hidden_states` / FT-2 / z dùng chung từ thân P0 qua `ctx`; MEPD chỉ chạy cửa sổ quanh đỉnh đủ cao; int8 hoá w2v-BERT; bớt seed.
- LoRA bg / W6B2 chấm trên đoạn có đỉnh ở giữa; lúc học / OOF tâm đoạn lệch ngẫu nhiên theo hàng ⇒ trên tệp mới điểm hai cột LoRA không trùng bit OOF (bg nhạy vị trí: cùng đỉnh lệch tới 1–2 logit giữa hai vị trí cắt).
- Tệp dài hơn 30 s: MEPD chạy w2v-BERT theo khúc 30 s chồng 4 s (OOF chạy cả tệp — natvi / naten đều ngắn hơn).
- MEPD chưa có đường chấm trên bộ thực tế (đặc trưng chỉ trích cho đề cử natvi / naten); bảng bộ thực tế trong báo cáo đo không MEPD. MEPD chủ yếu dời mép dòng ghép (lợi ở Req 11); ở điểm vận hành mặc định `ghep_thu` cho Req 1–4 / 7a / 7b như bản không MEPD đến 3 chữ số.
- Số đo trên clip ngắn natvi / naten; tệp dài, kênh ứng dụng, hội thoại kém hơn (báo cáo `lanes/P4/BAO_CAO_3011.md` §4).

## 6. Chạy `score.py`

**1.2 — lưới và LEN cho P0:**
```python
L = score.LU.truoc(x16, lang, fold=5)                    # khong mo hinh; goi TRUOC (de dinh RAM luoi khong chong len mo hinh)
out = score.score_file(x16, {"fuse1": fu, "lang": lang, "luoi": L}, 5, bo=score.BO11)   # cot xoa vi da co MULCQG; bo "luoi" -> tat
rows = ...  # giai ma A2X + A1R nhu cu tren bound P0 -> dong cua tep
rows, k = score.LU.len_dong(rows, L["len"], P, tg, tx, lang)   # P (T, 2) cot bien fuse9 cua P0; tg / tx nguong kenh ghep / xoa (lang, fold)
rows = score.LU.mk1(rows, out.get("g6"), lang, fold=5)          # W45: SAU LEN, tep vi doi toi da 1 mep dong ghep toi dinh G6 (en / thieu g6 -> giu)
# k > 0 va ket luan 01 / 02 -> 03 (nhu experts/P4/n1210/chac/chac.py cham); dong them: via ranh_gioi_ghep / ranh_gioi_xoa, p 1,0
```
Thiếu `ctx["luoi"]` thì `score_file` tự tính (cùng kết quả). `luoi.len_dong` cần `v6.natural.req_check` của P0 (row_type, is_segment, joint_dist). Phụ thuộc thêm: `numba` (đã có trong .venv: 0.67), `scipy`.

```
HF_HOME=<cache HF có facebook/w2v-bert-2.0 @ da985ba>  python experts/P4/h6i8_v1/lay_xlsr12.py     # một lần: dựng xlsr12/model.pt
python experts/P4/p4_ghep_xoa_v1/score.py selftest
python experts/P4/p4_ghep_xoa_v1/score.py <wav> --lang vi --id <id kho>      # lấy fuse1 OOF từ kho để thử
```
Từ mã: `score.score_file(wav, {"fuse1": (T, 6), "lang": "vi" | "en"}, fold=5)` → `{"ghep": (T,), "xoa": (T,)}` float32, khung 20 ms, T = (số mẫu − 400) // 320 + 1. `fuse1` là điểm khung hệ thống P0 (bắt buộc, như gói h6i8_v1); `ctx["hidden_states"]` / `ctx["hs0_khuc"]` (hs[0] thân XLS-R int8 chung) tuỳ chọn. Giải mã: A2X với `kenh_cap_dai.ZA1_PKL = weights/a1r_vft4v.pkl` (§2). Phần nền h6i8 tự đặt 1 luồng torch trong lúc chạy rồi trả lại số luồng cũ.

## 6b. Kiểm bản 1.2 (11/12; chi tiết `experts/P4/dem/N1211_SC.md`)

- Lưới trùng đường chấm hiện hành (`experts/P4/n1211/sc/kiem_luoi.py`, job `9i_sc_01_kiem_luoi`, trong cây VA_i8du): bộ mẫu r3_kiem — 32 tệp natvi có ứng viên × 3 nền, 192 ứng viên: cộng 17 / 17, bỏ-ghép 13 / 13, **0 lật**; phát lại bằng z cache + hằng số gói trùng bit OOF `h6w6b2m3mulcqg_<s>`; cột dùng z của gói cũng trùng OOF (max |Δ| 0). 5 tệp dài `p4_tepdai_dev_vi`: 15 ứng viên, cộng 9 / 9, 0 lật. LEN: 40 / 40 tệp vi, 40 / 40 tệp en trùng sự kiện cache TTCUR.
- Cột không lưới trùng bit 1.1 (`n1211/sc/ss.py`, job `9i_sc_02_ss`): 22 / 22 tệp (vi 302 s, en 119 s, 10 vi + 10 en ngắn): ghép, ghép trước MEPD, verify xoá, xoá trùng bit `score_v11.py`.
- `python score.py selftest` (gồm `luoi.selftest`): đạt.

**W45 (12/12; `N1211_SC.md` §5, mã `experts/P4/n1211/sc/{kiem_w45,phat_lai_w4,mk1_goi,chan_w4,w5b_f5,tg_w4}.py`):**
- Cột 0 vi, mã: hàm `tr3` của gói với mô hình của harness (`du.nap(k)`) trên 15 tệp bộ thực tế (3 / fold, có tệp W4 đổi 12–30 khung): g 0 vs `w4tt` **max |Δ| 0**, g 0,1 vs `tr3_h` 0 (job `9i_sc_18`). Với mô hình tự nạp của gói: g 0 vs w4tt 3,5e-2 = đúng mức g 0,1 vs tr3_h của bản 1.2.0 (cùng tệp, cùng số) — lệch có sẵn của đường gói so harness, không do W4. Natvi 30 tệp (15 W4 đổi): gói vs `wgfbg0_vft4v` tới 0,42, tệp W4 không đổi vs `fbg` (= 1.2.0) tới 0,20: OOF natvi dùng thành viên bảng ứng viên (whisper fp32, bg OOF lệch tâm) và hằng số `he_so` khác `hs_tr3.json` của đường sản phẩm — chưa từng trùng bit (số «≤ 0,002» của 30/11 là may trên mẫu 18 tệp).
- MK1 qua hàm gói: chạy lại harness W45 (`mk1_goi.py`, job `9i_sc_15b`) gọi cả `tt_wg.mk1` lẫn `luoi.mk1` trên 5 890 lượt tệp vi: 0 tệp khác; **2 300 dòng ghép, dời 148** (mỗi lượt); `tt_rows` và `bat` trùng byte `wgw45`.
- en trùng bit bản lưới 1.2.0 (ghép, ghép trước MEPD, verify, xoá; tệp en 119 s, job `9i_sc_20`).
- Đầu-cuối `v6nat_xoa_loi_0059` (fold 3, 18 s, `score_file` đủ thành phần): lưới cộng 3 / 3, 9 khung đổi đều ±1 quanh đỉnh xoá; xoá vs OOF `h6w6b2m3mulcqg_vft4v` max |Δ| 0,0005 (tắt lưới: 0,93); trả `g6`; `luoi.mk1` chạy trên dòng giải mã (job `9i_sc_14`).
