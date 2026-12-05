# `p4_ghep_xoa_v1` — kênh GHÉP lời thật và XOÁ lời của lane P4 (bản 1.1.0, 30/11/2026)

Gói này nộp **điểm OOF** của hai kênh P4 (hợp đồng H3, `lanes/CHUNG.md` §4) để P0 ghép thử bằng `ghep_thu`, cùng **bộ chọn mép A1R** dùng khi giải mã, **trọng số bản học toàn bộ dữ liệu** của mọi thành phần lane tự học, và **`score.py`** chấm wav mới (§6; đã kiểm khớp OOF, nhưng RTF CPU 2,45 — gấp ≈ 40 lần ngân sách lane 0,06, §5).

Bản 1.1.0 (30/11) thay 1.0.0 (29/11): **có lại MEPD** (đầu dò «mép kia» của dòng ghép) vì đã học được bản toàn bộ dữ liệu có lưu trọng số; cột xoá, nền, ngân sách không đổi.

## 1. Tệp

| Tệp | Trong git? | Nội dung |
|---|---|---|
| `build.py` | có | dựng / kiểm OOF từ OOF thành phần; chép A1R; gom trọng số + MANIFEST; bảng chỉ tiêu |
| `hoc_cuoi/*.job` | có | lệnh học bản toàn bộ dữ liệu đúng như đã chạy (§3) |
| `score.py` | có | wav + ctx → `{"ghep": (T,), "xoa": (T,)}` (hợp đồng §4), §6 |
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
| `a1r_<nen>.pkl` | A1R (HGB): `models["khong_ft"]["oof"][k]` cho OOF, `["full"]` cho bản nộp | `experts/P4/n1126/gmh/gmh.py hoc --s <nen>` |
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

- **RTF quá ngân sách:** tệp 302 s (vi, `p4ddv_that_yt_Ndzg_k4nRVQ_l00`), fold 5, CPU 4 luồng: **RTF 2,45–2,60**, nạp mô hình 25 s, RAM đỉnh 11,8 GB. Ngân sách lane P4 (`lanes/CHUNG.md` §3.3) ≤ 0,06. Chia thời gian (60 s đầu tệp đó): thân XLS-R int8 của nền h6i8 54 % (phải 1 luồng: int8 động đổi kết quả theo số luồng), MEPD chạy w2v-BERT cả tệp 31 %, LoRA xoá × 3 10 %, còn lại ≈ 5 %. Hướng giảm (chưa làm): nhận `hidden_states` / FT-2 / z dùng chung từ thân P0 qua `ctx`; MEPD chỉ chạy cửa sổ quanh đỉnh đủ cao; int8 hoá w2v-BERT; bớt seed.
- LoRA bg / W6B2 chấm trên đoạn có đỉnh ở giữa; lúc học / OOF tâm đoạn lệch ngẫu nhiên theo hàng ⇒ trên tệp mới điểm hai cột LoRA không trùng bit OOF (bg nhạy vị trí: cùng đỉnh lệch tới 1–2 logit giữa hai vị trí cắt).
- Tệp dài hơn 30 s: MEPD chạy w2v-BERT theo khúc 30 s chồng 4 s (OOF chạy cả tệp — natvi / naten đều ngắn hơn).
- MEPD chưa có đường chấm trên bộ thực tế (đặc trưng chỉ trích cho đề cử natvi / naten); bảng bộ thực tế trong báo cáo đo không MEPD. MEPD chủ yếu dời mép dòng ghép (lợi ở Req 11); ở điểm vận hành mặc định `ghep_thu` cho Req 1–4 / 7a / 7b như bản không MEPD đến 3 chữ số.
- Số đo trên clip ngắn natvi / naten; tệp dài, kênh ứng dụng, hội thoại kém hơn (báo cáo `lanes/P4/BAO_CAO_3011.md` §4).

## 6. Chạy `score.py`

```
HF_HOME=<cache HF có facebook/w2v-bert-2.0 @ da985ba>  python experts/P4/h6i8_v1/lay_xlsr12.py     # một lần: dựng xlsr12/model.pt
python experts/P4/p4_ghep_xoa_v1/score.py selftest
python experts/P4/p4_ghep_xoa_v1/score.py <wav> --lang vi --id <id kho>      # lấy fuse1 OOF từ kho để thử
```
Từ mã: `score.score_file(wav, {"fuse1": (T, 6), "lang": "vi" | "en"}, fold=5)` → `{"ghep": (T,), "xoa": (T,)}` float32, khung 20 ms, T = (số mẫu − 400) // 320 + 1. `fuse1` là điểm khung hệ thống P0 (bắt buộc, như gói h6i8_v1); `ctx["hidden_states"]` / `ctx["hs0_khuc"]` (hs[0] thân XLS-R int8 chung) tuỳ chọn. Giải mã: A2X với `kenh_cap_dai.ZA1_PKL = weights/a1r_vft4v.pkl` (§2). Phần nền h6i8 tự đặt 1 luồng torch trong lúc chạy rồi trả lại số luồng cũ.
