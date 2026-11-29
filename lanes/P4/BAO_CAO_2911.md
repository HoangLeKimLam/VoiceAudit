# Báo cáo lane P4 gửi P0 — 29/11/2026: gói `p4_ghep_xoa_v1` (kênh ghép lời thật + xoá lời)

Người làm: Long (P4). Kho: nhánh `lane/p4`. Gói: `experts/P4/p4_ghep_xoa_v1/` (mã, thẻ, kết quả `ghep_thu`); OOF và mô hình A1R đi theo gói dữ liệu riêng (`.gitignore` gốc chặn *.pkl).

## 0. Tóm tắt

1. **Nộp lần này là gói OOF** của hai kênh P4 (ghép = cột 0, xoá = cột 1; hợp đồng H3, đủ 9 010 id natvi / naten gốc, 5 fold theo người nói, 3 nền) cùng bộ chọn mép A1R dùng khi giải mã. **Chưa có `score.py` chạy trên wav mới** (§6).
2. Chấm bằng `v6/natural/req_check` ở thước cuối (A2X + A1R, phân vị `higher`, tách dòng xoá, 0,5 % mỗi kênh), vi = natvi (b) không VSS: **đạt 7a vi / en, 7b en, Req 11 en**; **trượt 7b vi, Req 10 (cả hai), Req 11 hệ thống vi (0,789; phần P4 0,803), Req 4 vi**; Req 4 en sát ngưỡng (3,03 %).
3. So bản gốc repo (fuse1, cùng thước): 7a vi 0,562 → 0,816; 7b en 0,276 → 0,678; 7b vi 0,307 → 0,470.
4. **Lưu ý VSS:** ở điểm vận hành mặc định của `ghep_thu` (tính cả tệp thật VSS) kênh ghép / xoá của P4 vu oan 6,3 % tệp thật vi (nền 4,0 %); nguyên nhân là mọi tệp thật VSS nằm ở fold 0 (§3). Với thước (b) bỏ VSS, P4 không làm Req 4 tăng.
5. Mọi hướng đã biết cho chỉ tiêu xoá tiếng Việt đã thử và đóng (§7). Ba điểm cần P0 quyết ở §8.

## 1. Nộp gì

| Mục | Ở đâu |
|---|---|
| Gói | `experts/P4/p4_ghep_xoa_v1/`: `build.py` (dựng / kiểm OOF, bảng chỉ tiêu), `tests/test_build.py`, `card.json`, `README.md`, `ghep_thu_p4_ghep_xoa_v1.md`, `so_chi_tieu.md` |
| OOF (gói dữ liệu) | `oof_p4_ghep_xoa_v1.pkl` (nền `vft4v`, nộp chính) + `_vft4vs1`, `_vft4vs2` |
| Mô hình giải mã (gói dữ liệu) | `weights/a1r_<nen>.pkl` — HGB chọn mép dòng ghép; dùng `["full"]` cho bản nộp |
| Mã nghiên cứu của lane | `experts/P4/**` (mã + báo cáo; cache, OOF, nhật ký không vào git) |
| Báo cáo trung gian | `experts/P4/dem/*.md`, `lanes/P4/moi_1116/BAO_*.md` (mỗi hướng một cổng đặt trước + kết quả) |

Cắm vào hệ thống: `python -m v6.product.ghep_thu --name p4_ghep_xoa_v1 --col ghep=<oof>:0 --col xoa=<oof>:1 --f03 0.005 --freg 0.005 --fh 0.0025`.

Thành phần: README gói §2. Ngắn gọn —
- **Ghép:** nền `vft4v` (FT-4v) + verify_v1 → gộp muộn tại đỉnh: Zipformer TR 3 seed (có mẫu âm «tiếng đột ngột») + whisper (vi) / W (en) + LoRA w2v-BERT 2.0 `bg` (học có tăng cường vang / ồn / codec).
- **Xoá:** H6 (a2z, x1x, x1g) + TB logit 3 seed LoRA w2v-BERT 2.0 đoạn 6 s (âm khó: bản rút lặng lành tính + hội thoại en ngoài miền).
- **Giải mã A2X** (`experts/P4/n1111/q02_req10_en/wx.py`): `decode_file` + A1 (chọn mép trong ~24 đề cử) + kênh cặp đỉnh dài; **A1R** = A1 học lại trên chính bound này.

## 2. Chỉ tiêu (thước cuối, `req_check`)

Bảng đầy đủ kèm KTC 90 % và P(đạt) theo bootstrap tệp: `experts/P4/p4_ghep_xoa_v1/so_chi_tieu.md`.

| Chỉ tiêu (`req_check`) | cần | vi: TB 3 nền (thấp nhất) | vi P(đạt) | en: TB 3 nền (thấp nhất) | en P(đạt) | gốc repo vi / en |
|---|---|---|---|---|---|---|
| 7a F1 ghép | ≥ 0,80 | **0,816** (0,808) ✅ | 0,96 | **0,859** (0,849) ✅ | 1,00 | 0,562 / 0,782 |
| 7b F1 xoá | ≥ 0,65 | 0,470 (0,464) ❌ | 0,00 | **0,678** (0,660) ✅ | 0,95 | 0,307 / 0,276 |
| Req 10 mốc ≤ 500 ms — hệ thống | ≥ 0,78 | 0,469 ❌ | 0,00 | 0,664 ❌ | 0,00 | — |
| Req 10 — phần P4 (ghép + xoá) | ≥ 0,78 | 0,580 ❌ | 0,00 | 0,757 ❌ | 0,02 | — |
| Req 11 IoU — hệ thống | ≥ 0,80 | 0,789 ❌ | 0,09 | **0,846** ✅ | 1,00 | — |
| Req 11 — phần P4 (ghép) | ≥ 0,80 | 0,803 (0,798) | 0,65 | **0,848** ✅ | 1,00 | 0,502 / 0,595 |
| Req 4 vu oan tệp thật — hệ thống | ≤ 3 % | 5,56 % ❌ (nền 5,61 %) | 0,00 | 3,03 % | 0,50 | 5,61 % / 3,18 % |

vi = 570 tệp thật + 2 599 tệp sửa (natvi (b) không VSS; Constraint 04 bỏ theo `req_check`), en = 660 + 3 131. «Gốc repo» = OOF fuse1 trước khi P4 sửa, cùng thước (`experts/P4/dem/N1123_BAO_CAO_REQ.md`; Req 11 gốc là phần ghép).

Cách đọc (CONTEXT P4 #428): Req 10 / 11 của `req_check` là số **gộp mọi loại sửa dạng đoạn**, kể cả loại của lane khác (02_giong_cuc_bo, 02_nen_cuc_bo, may). «Phần P4» = cùng hàm P0, chỉ trên thao tác ghép + xoá (Req 10) / ghép (Req 11). Trước đây P4 tự đặt cách đọc chặt hơn (mốc ghép ≥ 0,78 và mốc xoá ≥ 0,78 riêng); để chẩn đoán: mốc ghép vi 0,715 / en 0,832, mốc xoá vi 0,342 / en 0,618.

## 3. `ghep_thu` ở điểm vận hành mặc định (công cụ P0, tính cả VSS)

`experts/P4/p4_ghep_xoa_v1/ghep_thu_p4_ghep_xoa_v1.md`:

| bộ | | Req 1 | Req 2 | Req 3 | Req 4 | 7a | 7b |
|---|---|---|---|---|---|---|---|
| naten | nền | 0,620 | 0,552 | 0,985 | 0,038 | 0,784 | 0,348 |
| naten | P4 | 0,716 | 0,693 | 0,990 | **0,030** | **0,874** | **0,694** |
| natvi | nền | 0,482 | 0,388 | 0,961 | 0,070 | 0,598 | 0,197 |
| natvi | P4 | 0,583 | 0,554 | 0,964 | **0,093** | **0,813** | 0,337 |

Vu oan tệp thật theo kênh 03 (ghép + xoá): naten 1,8 % → 1,1 %; **natvi 4,0 % → 6,3 %**. Mọi tệp thật VSS (354 / 924 tệp thật vi) nằm ở fold 0 (`lanes/DE_XUAT/2210_P4_vss-mot-fold.md`), nên ngưỡng fold 0 đặt từ các fold không có VSS và tệp VSS vượt ngưỡng hàng loạt. Ở thước (b) bỏ VSS (dòng P0 dùng cho điều kiện), Req 4 vi của P4 = 5,56 % so với nền 5,61 %. Phiếu nghe mù VSS (84 đoạn) đã nộp P0 25/11; kết luận VSS quyết định 7a vi có còn đạt hay không (tính cả VSS: 0,797, P(đạt) 0,48 — CONTEXT #433).

## 4. Bộ thực tế (nền `vft4v`, chế độ sản phẩm fold k, ngưỡng từ natvi (b))

Mã: `experts/P4/n1116/vong_1118/v18.py tt_bang` (bản FBGE_FTBE = đúng hai cột của gói, giải mã `decode_file`).

| bộ | vi thay | vi chèn | vi xoá | vi vu oan | en thay | en chèn | en xoá | en vu oan |
|---|---|---|---|---|---|---|---|---|
| tệp dài dev | 35/52 | 31/50 | **8/50** | **6/52** | 17/19 | 16/19 | 13/19 | 1/19 |
| kênh: gốc | 46/56 | 37/43 | 12/40 | 5/43 | 34/37 | 45/46 | 25/48 | 0/56 |
| kênh: app gọi ghi lại | 34/56 | 28/43 | **5/40** | 2/43 | 25/37 | 35/46 | 15/48 | 2/56 |
| kênh: VoLTE | 35/56 | 27/43 | **6/40** | 3/43 | 26/37 | 32/46 | 16/48 | 1/56 |
| kênh: Zalo | 29/56 | 30/43 | **5/40** | 2/43 | 24/37 | 34/46 | 15/48 | 0/56 |
| kênh: WhatsApp / Telegram | 44/56 | 35/43 | 9/40 | 6/43 | 33/37 | 42/46 | 21/48 | 0/56 |
| kênh: AMR-WB 12,65 | 43/56 | 32/43 | 11/40 | 3/43 | 35/37 | 42/46 | 25/48 | 2/56 |
| vang trước khi sửa | 2/9 | 4/6 | 1/3 | 0/13 | 3/3 | 19/24 | 8/33 | 1/50 |
| tách kênh | — | — | 49/184 | 7/252 | — | — | 175/392 | 10/400 |
| cắt lặng (catlang_B) | 11/24 | 7/20 | 6/20 | 0/13 | 0/12 | 13/32 | 2/36 | 2/23 |
| sửa tay (Claude, 153 ca) | 14/21 | 7/14 | 8/19 | — | 13/23 | 16/24 | 11/23 | — |
| sửa tay mô phỏng | 12/32 | 11/34 | 0/7 | — | 35/115 | 34/107 | 5/29 | — |
| xoá khớp mô phỏng | 8/25 | 12/29 | 2/30 | — | 45/99 | 33/82 | 7/81 | — |
| tệp thật ngoài: ICSI / CV en | — | — | — | — | — | — | — | 5/100 · 0/150 |
| tệp thật ngoài vi: VLSP / VLSP2 / FOSD / FOSD2 / CV / DataHive / YODAS2 | — | — | — | 0 · 2 · 0 · 0 · 0 · 0 · 7 (/150, /117, /135) | | | | |
| tệp thật ngoài sạch `p4_hoc_am_ngoai` (2 337) | — | — | — | 17/1 636 = 1,0 % | — | — | — | 5/700 = 0,7 % |

- **Nhóm điều kiện (≥ 0,6 × mức gốc):** ghép vi qua kênh ×0,63–0,96 (Zalo thay ×0,63 sát); **xoá vi qua app gọi / VoLTE / Zalo ×0,42–0,50 (trượt)**; xoá en qua app gọi / Zalo đúng ×0,60. Ô xoá vi chỉ 40 mối, mức gốc bắt 12.
- **Tập sửa tay:** mỗi ô 14–24 ca, KTC Wilson 90 % rộng ±15–20 điểm ⇒ chưa phân giải được ngưỡng 60 % (cần ≈ 140 ca / ô).
- **Lưu ý đo:** thành viên TR (cột ghép) học mẫu âm trên `p4_hn_vi` = các tệp thật vi ngoài (`p4_that_ngoai_*` vi) ⇒ số vu oan vi trên các bộ đó lạc quan; bộ `p4_hoc_am_ngoai` (chưa học) sạch.

## 5. Độ ổn định

| Ô | Số | Rủi ro |
|---|---|---|
| 7a vi | 0,816 (nền thấp nhất 0,808) | phụ thuộc VSS (§3); học lại cột ghép dao động ±0,014–0,033 |
| 7b en | 0,678 (nền 0,660 / 0,674 / 0,701) | học lại cột xoá dao động ±0,05–0,09 |
| Req 4 en | 3,03 % (20 / 660, thừa 1 tệp) | đồng xu; hạ ngân sách en 0,45 % vẫn đồng xu và làm 2 ô điều kiện en tụt dưới ×0,6 (đã thử, không dùng) |
| Req 11 vi | hệ thống 0,789, phần P4 0,803 | chịu ảnh hưởng loại sửa của lane khác |

Chưa chốt nền nào được giao (bảng là TB 3 nền); gói nộp nền `vft4v`.

## 6. Chưa có / giới hạn

- **`score.py` (wav → điểm)**: chưa viết. LoRA cột xoá (`_w6b2` × 3 seed) và LoRA `bg` mới có bản theo fold; bản học toàn bộ dữ liệu cần ≈ 12 giờ GPU, đang hoãn vì cả hai GPU bận. Đã có bản toàn bộ dữ liệu: TR (Zipformer), H6 (a2z, x1), FT-4v, verify, FT-2, A1R.
- **MEPD** (đầu dò «mép kia» cho dòng ghép) có trong ứng viên trước đó nhưng chưa từng lưu trọng số ⇒ bỏ khỏi gói; cái giá: Req 11 hệ thống vi 0,815 → 0,789 (P4 chấp nhận).
- RTF / bộ nhớ: chưa đo (cần `score.py`). Cột ghép và xoá dùng 5–6 lượt w2v-BERT 2.0 (600 M) trên cửa sổ quanh đỉnh — dự kiến nặng trên CPU.
- Mọi số đo trên clip ngắn natvi / naten; tệp dài, kênh ứng dụng, hội thoại kém hơn (§4).
- Checkpoint FT-2 fp theo fold đã xoá 18/11 ⇒ P4 không chấm OOF được bộ dữ liệu MỚI bằng `trich_khung` (pipeline P0 kiểm sha1 checkpoint ↔ `thresholds_v9F.json`).

## 7. Đã thử và đóng (22–27/11, mỗi hướng có cổng đặt trước)

Cột xoá vi: DAY_TB, LOAI, DM3L (qua natvi, trượt bộ thực tế), KC (tầng kiểm chứng thứ hai), C2 (tăng cường kênh), B4V (mẫu sạch vi ngoài miền), B3V, B1 (7 560 mẫu xoá trong lời fade 20–50 ms + sinh đôi: 7b vi +0,000), gộp 3 nền. Giải mã: GMH / A1R (chỉ +0,006 mốc ghép vi; nhận vì cải thiện thuần Req 11). Cột ghép 6 s (G6, G6N): +0,03 mốc ghép vi, chưa qua bộ thực tế. Chi tiết: `lanes/P4/moi_1116/BAO_*.md`, `lanes/P4/moi_1116/HUONG_FABLE_2611.md`.

Kết luận kỹ thuật: 7b vi / mốc xoá vi bị chặn ở **phát hiện** (điểm dưới ngưỡng do tệp thật đặt; nhóm xoá có fade ≥ 20 ms chiếm 49 % số trượt), không phải ở lọc hay giải mã.

## 8. Cần P0 quyết

1. **VSS** tính hay bỏ khỏi thước (quyết định 7a vi; §3).
2. Đọc Req 10 / 11 **gộp** (theo `req_check`) hay **tách theo lane** khi đánh giá P4.
3. Có nhận giải mã A2X + A1R (mã P4) vào sản phẩm không; nếu có, P4 viết `score.py` + học bản toàn bộ dữ liệu khi có GPU.
4. Cỡ tập sửa tay nếu muốn phân giải ngưỡng 60 %.

## 9. Tái lập

```
python experts/P4/p4_ghep_xoa_v1/tests/test_build.py
python experts/P4/p4_ghep_xoa_v1/build.py oof && python experts/P4/p4_ghep_xoa_v1/build.py kiem
python experts/P4/p4_ghep_xoa_v1/build.py so --B 500 --md experts/P4/p4_ghep_xoa_v1/so_chi_tieu.md
```
Cần OOF thành phần `experts/P4/oof/{fbge3,h6w6b2m3}_<nen>.pkl` (gói dữ liệu). Dựng thành phần từ đầu: `experts/P4/dem/UNG_VIEN_2211.md` §2, `UNG_VIEN_2711.md`.
