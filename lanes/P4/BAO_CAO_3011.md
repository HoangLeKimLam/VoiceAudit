# Báo cáo lane P4 gửi P0 — 30/11/2026: gói `p4_ghep_xoa_v1` bản 1.1.0 (kênh ghép lời thật + xoá lời)

Người làm: Long (P4). Kho: nhánh `lane/p4`. Gói: `experts/P4/p4_ghep_xoa_v1/` (mã, thẻ, lệnh học, kết quả `ghep_thu`). OOF và trọng số đi theo zip riêng (`.gitignore` gốc chặn *.pkl / *.pt); mô hình nền HF P0 tự tải theo revision ở §9. Bản này **thay báo cáo 29/11** (bản 1.0.0 không có MEPD).

## 0. Tóm tắt

1. **Nộp lần này:** gói OOF của hai kênh P4 (ghép = cột 0, xoá = cột 1; hợp đồng H3, đủ 9 010 id natvi / naten gốc, 5 fold theo người nói, 3 nền), bộ chọn mép A1R, và **trọng số bản học toàn bộ dữ liệu của mọi thành phần** (kể cả LoRA cột xoá × 3 seed, LoRA `bg`, MEPD — học xong 29–30/11), cùng **`score.py`** chấm wav mới (khớp OOF; **RTF CPU 2,45 — gấp ≈ 40 lần ngân sách lane 0,06**, §6).
2. So bản 29/11: **có lại MEPD** (đầu dò «mép kia» của dòng ghép) ⇒ Req 11 hệ thống vi 0,789 → **0,815 (đạt, P(đạt) 0,98)**; các chỉ tiêu khác gần như không đổi.
3. Chấm bằng `v6/natural/req_check` ở thước cuối (A2X + A1R, phân vị `higher`, tách dòng xoá, 0,5 % mỗi kênh), vi = natvi (b) không VSS: **đạt 7a vi / en, 7b en, Req 11 vi / en**; **trượt 7b vi, Req 10 (cả hai), Req 4 vi**; Req 4 en sát ngưỡng (3,03 %, đồng xu).
4. So bản gốc repo (fuse1, cùng thước): 7a vi 0,562 → 0,818; 7b en 0,276 → 0,678; 7b vi 0,307 → 0,469.
5. **Lưu ý VSS:** ở điểm vận hành mặc định của `ghep_thu` (tính cả tệp thật VSS) kênh ghép / xoá của P4 vu oan 6,3 % tệp thật vi (nền 4,0 %); nguyên nhân là mọi tệp thật VSS nằm ở fold 0 (§3). Với thước (b) bỏ VSS, P4 không làm Req 4 tăng.
6. Mọi hướng đã biết cho chỉ tiêu xoá tiếng Việt đã thử và đóng (§7). Năm điểm cần P0 quyết ở §8.

## 1. Nộp gì

| Mục | Ở đâu |
|---|---|
| Gói (git) | `experts/P4/p4_ghep_xoa_v1/`: `build.py` (dựng / kiểm OOF, gom trọng số + MANIFEST, bảng chỉ tiêu), `tests/test_build.py`, `card.json`, `README.md`, `hoc_cuoi/*.job` (lệnh học bản toàn bộ dữ liệu đúng như đã chạy), `ghep_thu_p4_ghep_xoa_v1.md`, `so_chi_tieu.md` |
| OOF (zip trọng số gói) | `oof_p4_ghep_xoa_v1.pkl` (nền `vft4v`, nộp chính) + `_vft4vs1`, `_vft4vs2` |
| Trọng số gói (zip trọng số gói) | `weights/`: LoRA xoá × 3, LoRA `bg`, MEPD, Zipformer TR × 3, A1R × 3, hằng số; `weights/MANIFEST.json` ghi byte + sha256 + nguồn + vai trò từng tệp |
| Trọng số gói cũ dùng lại (zip riêng) | `experts/P4/h6i8_v1/weights/` (FT-4v, FT-2, verify, A1 × 3, a2z × 3, x1, PCA, hằng số; **trừ** `xlsr12/model.pt` — P0 tự dựng từ nền HF, §9) + `experts/P4/verify_v1/weights/` |
| Mã nghiên cứu của lane | `experts/P4/**` (mã + báo cáo; cache, OOF, nhật ký không vào git) |
| Báo cáo trung gian | `experts/P4/dem/*.md`, `lanes/P4/moi_1116/BAO_*.md` (mỗi hướng một cổng đặt trước + kết quả) |

Cắm vào hệ thống: `python -m v6.product.ghep_thu --name p4_ghep_xoa_v1 --col ghep=<oof>:0 --col xoa=<oof>:1 --f03 0.005 --freg 0.005 --fh 0.0025`.

Thành phần: README gói §2. Ngắn gọn —
- **Ghép:** nền `vft4v` (FT-4v) + verify_v1 → gộp muộn tại đỉnh: Zipformer TR 3 seed (có mẫu âm «tiếng đột ngột») + whisper (vi) / W (en) + LoRA w2v-BERT 2.0 `bg` (học có tăng cường vang / ồn / codec) + MEPD `_d24`.
- **Xoá:** H6 (a2z, x1x, x1g) + TB logit 3 seed LoRA w2v-BERT 2.0 đoạn 6 s (âm khó: bản rút lặng lành tính + hội thoại en ngoài miền).
- **Giải mã A2X** (`experts/P4/n1111/q02_req10_en/wx.py`): `decode_file` + A1 (chọn mép trong ~24 đề cử) + kênh cặp đỉnh dài; **A1R** = A1 học lại trên chính bound này.

## 2. Chỉ tiêu (thước cuối, `req_check`)

Bảng đầy đủ kèm KTC 90 % và P(đạt) theo bootstrap tệp: `experts/P4/p4_ghep_xoa_v1/so_chi_tieu.md`.

| Chỉ tiêu (`req_check`) | cần | vi: TB 3 nền (thấp nhất) | vi P(đạt) | en: TB 3 nền (thấp nhất) | en P(đạt) | gốc repo vi / en |
|---|---|---|---|---|---|---|
| 7a F1 ghép | ≥ 0,80 | **0,818** (0,809) ✅ | 0,97 | **0,862** (0,855) ✅ | 1,00 | 0,562 / 0,782 |
| 7b F1 xoá | ≥ 0,65 | 0,469 (0,464) ❌ | 0,00 | **0,678** (0,660) ✅ | 0,95 | 0,307 / 0,276 |
| Req 10 mốc ≤ 500 ms — hệ thống | ≥ 0,78 | 0,471 ❌ | 0,00 | 0,666 ❌ | 0,00 | — |
| Req 10 — phần P4 (ghép + xoá) | ≥ 0,78 | 0,582 ❌ | 0,00 | 0,761 ❌ | 0,03 | — |
| Req 11 IoU — hệ thống | ≥ 0,80 | **0,815** (0,810) ✅ | 0,98 | **0,859** (0,857) ✅ | 1,00 | — |
| Req 11 — phần P4 (ghép) | ≥ 0,80 | **0,833** (0,828) ✅ | 1,00 | **0,868** (0,864) ✅ | 1,00 | 0,502 / 0,595 |
| Req 4 vu oan tệp thật — hệ thống | ≤ 3 % | 5,56 % ❌ (nền 5,61 %) | 0,00 | 3,03 % | 0,50 | 5,61 % / 3,18 % |

vi = 570 tệp thật + 2 599 tệp sửa (natvi (b) không VSS; Constraint 04 bỏ theo `req_check`), en = 660 + 3 131. «Gốc repo» = OOF fuse1 trước khi P4 sửa, cùng thước (`experts/P4/dem/N1123_BAO_CAO_REQ.md`; Req 11 gốc là phần ghép).

Cách đọc (CONTEXT P4 #428): Req 10 / 11 của `req_check` là số **gộp mọi loại sửa dạng đoạn**, kể cả loại của lane khác (02_giong_cuc_bo, 02_nen_cuc_bo, may). «Phần P4» = cùng hàm P0, chỉ trên thao tác ghép + xoá (Req 10) / ghép (Req 11). Trước đây P4 tự đặt cách đọc chặt hơn (mốc ghép ≥ 0,78 và mốc xoá ≥ 0,78 riêng); để chẩn đoán: mốc ghép vi 0,719 / en 0,839, mốc xoá vi 0,342 / en 0,618 (`experts/P4/dem/N1126_S5_DO_CHAC.md`).

## 3. `ghep_thu` ở điểm vận hành mặc định (công cụ P0, tính cả VSS)

`experts/P4/p4_ghep_xoa_v1/ghep_thu_p4_ghep_xoa_v1.md` (bound dựng từ OOF gói trùng bit với bound ứng viên đã đo):

| bộ | | Req 1 | Req 2 | Req 3 | Req 4 | 7a | 7b |
|---|---|---|---|---|---|---|---|
| naten | nền | 0,620 | 0,552 | 0,985 | 0,038 | 0,784 | 0,348 |
| naten | P4 | 0,716 | 0,693 | 0,990 | **0,030** | **0,874** | **0,694** |
| natvi | nền | 0,482 | 0,388 | 0,961 | 0,070 | 0,598 | 0,197 |
| natvi | P4 | 0,583 | 0,554 | 0,964 | **0,093** | **0,813** | 0,337 |

Các số này như bản 29/11 đến 3 chữ số: MEPD chủ yếu dời mép dòng ghép (lợi ở Req 11), không đổi phát hiện ở điểm vận hành này.

Vu oan tệp thật theo kênh 03 (ghép + xoá): naten 1,8 % → 1,1 %; **natvi 4,0 % → 6,3 %**. Mọi tệp thật VSS (354 / 924 tệp thật vi) nằm ở fold 0 (`lanes/DE_XUAT/2210_P4_vss-mot-fold.md`), nên ngưỡng fold 0 đặt từ các fold không có VSS và tệp VSS vượt ngưỡng hàng loạt. Ở thước (b) bỏ VSS (dòng P0 dùng cho điều kiện), Req 4 vi của P4 = 5,56 % so với nền 5,61 %. Phiếu nghe mù VSS (84 đoạn) đã nộp P0 25/11; kết luận VSS quyết định 7a vi có còn đạt hay không (tính cả VSS: 0,797, P(đạt) 0,48 — CONTEXT #433).

## 4. Bộ thực tế (nền `vft4v`, chế độ sản phẩm fold k, ngưỡng từ natvi (b); KHÔNG có MEPD)

Mã: `experts/P4/n1116/vong_1118/v18.py tt_bang`. MEPD chưa có đường chấm trên bộ thực tế (đặc trưng chỉ trích cho đề cử natvi / naten). Trên natvi MEPD chủ yếu dời mép (7a vi +0,002, Req 11 hệ thống vi +0,025, `ghep_thu` mặc định không đổi) nên bảng dưới dự kiến gần đúng cho gói, nhưng chưa đo trực tiếp.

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
| 7a vi | 0,818 (nền thấp nhất 0,809) | phụ thuộc VSS (§3); học lại cột ghép dao động ±0,014–0,033 |
| 7b en | 0,678 (nền 0,660 / 0,674 / 0,701) | học lại cột xoá dao động ±0,05–0,09 |
| Req 4 en | 3,03 % (20 / 660, thừa 1 tệp) | đồng xu; hạ ngân sách en 0,45 % vẫn đồng xu và làm 2 ô điều kiện en tụt dưới ×0,6 (đã thử, không dùng) |
| Req 11 vi | hệ thống 0,815 (thấp nhất 0,810), phần P4 0,833 | chịu ảnh hưởng loại sửa của lane khác; MEPD đóng góp ≈ +0,025 |

Chưa chốt nền nào được giao (bảng là TB 3 nền); gói nộp nền `vft4v`.

## 6. Chưa có / giới hạn

- **`score.py` (wav → điểm) có, khớp OOF** (`experts/P4/p4_ghep_xoa_v1/tests/kiem_score.py`, fold 0): thành phần — LoRA xoá TB 3 seed tương quan 1,0000, LoRA bg 0,9995, MEPD quyết định trùng 100 %; đầu-cuối 18 tệp (9 vi + 9 en) — cột ghép trước MEPD max |Δ| ≤ 0,002, cột xoá ≤ 0,041, mọi đỉnh xoá > 0,1 trùng; sau MEPD lệch ≤ 0,35 ở 3 tệp vì MEPD không có mô hình theo fold. Lưu ý khi tự kiểm (sửa 04/12 — bản 30/11 ghi sai là «mô hình fold khác»): điểm FT-4v OOF của 3 086 / 9 010 tệp gốc (tệp có `meta.fold` của manifest khác fold theo người nói) là điểm **fp32** của chính mô hình fold theo người nói (bước int8 `experts/P4/n1111/q06_rtf/int8_ft4v.py` chỉ tính lại tệp có `meta.fold` = fold, 5 924 tệp) — không lộ người nói (kiểm 04/12: OOF fold k chứa đúng và đủ tệp gốc fold theo người nói k), nhưng khác đường tính int8 của sản phẩm, nên không so trùng bit với score.py; kiểm khớp chỉ chọn tệp có hai fold trùng.
- Bản học toàn bộ dữ liệu của LoRA là bản học lại (GPU không tất định): `bg` học lại fold 0 so bản OOF gốc tương quan 0,988 / 0,983, AUC 0,955 vs 0,958 ⇒ điểm của `score.py` sẽ không trùng bit OOF ở hai cột LoRA; MEPD: đặc trưng trích lại tương quan 1,0000.
- **RTF quá ngân sách:** tệp 302 s, fold 5, CPU 4 luồng: **RTF 2,45–2,60**, RAM đỉnh 11,8 GB (ngân sách lane P4 ≤ 0,06, `lanes/CHUNG.md` §3.3). Thời gian: thân XLS-R int8 của nền h6i8 54 % (phải chạy 1 luồng để khớp OOF), MEPD w2v-BERT cả tệp 31 %, LoRA xoá × 3 10 %. Nếu P0 đưa `hidden_states` / FT-2 / z dùng chung qua `ctx` thì phần 54 % gần như mất; phần còn lại vẫn ≈ 15 lần ngân sách — cần P0 quyết (§8).
- Mọi số đo trên clip ngắn natvi / naten; tệp dài, kênh ứng dụng, hội thoại kém hơn (§4).
- Checkpoint FT-2 fp theo fold đã xoá 18/11 ⇒ P4 không chấm OOF được bộ dữ liệu MỚI bằng `trich_khung` (pipeline P0 kiểm sha1 checkpoint ↔ `thresholds_v9F.json`); bản sản phẩm FT-2 (`ft_ft2_cuoi.pt`) vẫn có.

## 7. Đã thử và đóng (22–27/11, mỗi hướng có cổng đặt trước)

Cột xoá vi: DAY_TB, LOAI, DM3L (qua natvi, trượt bộ thực tế), KC (tầng kiểm chứng thứ hai), C2 (tăng cường kênh), B4V (mẫu sạch vi ngoài miền), B3V, B1 (7 560 mẫu xoá trong lời fade 20–50 ms + sinh đôi: 7b vi +0,000), gộp 3 nền. Giải mã: GMH / A1R (chỉ +0,006 mốc ghép vi; nhận vì cải thiện thuần Req 11). Cột ghép 6 s (G6, G6N): +0,03 mốc ghép vi, chưa qua bộ thực tế. Chi tiết: `lanes/P4/moi_1116/BAO_*.md`, `lanes/P4/moi_1116/HUONG_FABLE_2611.md`.

Kết luận kỹ thuật: 7b vi / mốc xoá vi bị chặn ở **phát hiện** (điểm dưới ngưỡng do tệp thật đặt; nhóm xoá có fade ≥ 20 ms chiếm 49 % số trượt), không phải ở lọc hay giải mã.

## 8. Cần P0 quyết

1. **VSS** tính hay bỏ khỏi thước (quyết định 7a vi; §3).
2. Đọc Req 10 / 11 **gộp** (theo `req_check`) hay **tách theo lane** khi đánh giá P4.
3. Có nhận giải mã A2X + A1R (mã P4) vào sản phẩm không.
4. Cỡ tập sửa tay nếu muốn phân giải ngưỡng 60 %.
5. **RTF:** gói đúng như đo (RTF 2,45 CPU) vượt ngân sách 0,06. P0 chọn: (a) nới ngân sách / chạy GPU, (b) P4 cắt thành phần nặng (MEPD, LoRA xoá × 3 → 1, bg) và đo lại chỉ tiêu, (c) dùng chung thân XLS-R của P0 qua `ctx`.

## 9. Tái lập, chấm, trọng số, mô hình nền

Chấm wav mới: `score.score_file(wav, {"fuse1": (T, 6), "lang": "vi" | "en"}, fold=5)` → `{"ghep": (T,), "xoa": (T,)}` (README gói §6).

```
python experts/P4/p4_ghep_xoa_v1/tests/test_build.py
python experts/P4/p4_ghep_xoa_v1/build.py oof && python experts/P4/p4_ghep_xoa_v1/build.py kiem
python experts/P4/p4_ghep_xoa_v1/build.py so --B 500 --md experts/P4/p4_ghep_xoa_v1/so_chi_tieu.md
python experts/P4/p4_ghep_xoa_v1/build.py trong_so        # gom weights/ + MANIFEST.json (sha256)
```
`oof` cần OOF thành phần `experts/P4/oof/{fbgme3,h6w6b2m3}_<nen>.pkl`; dựng thành phần từ đầu: `experts/P4/dem/UNG_VIEN_2211.md` §2, `UNG_VIEN_2711.md`. Lệnh học bản toàn bộ dữ liệu (kể cả biến môi trường): `experts/P4/p4_ghep_xoa_v1/hoc_cuoi/*.job`.

**Trọng số trong zip** (`weights/MANIFEST.json` → `trong_goi`, `goi_cu_dung_lai`): mọi trọng số lane tự học. Giải nén vào gốc kho, đúng đường dẫn trong zip.

**Mô hình nền HF — P0 tự tải đúng revision** (đặt `HF_HOME`; mã đọc `$HF_HOME/hub`):

| Repo HF | Revision | Giấy phép | Cần cho |
|---|---|---|---|
| `facebook/w2v-bert-2.0` | `da985ba0987f70aaeb84a80f2851cfac8c697a7b` | MIT | LoRA xoá × 3, LoRA `bg`, đặc trưng MEPD — cần khi chấm |
| `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | `f7050b586236dc910d1157f430def2d0647b02b4` | Apache-2.0 | 12 tầng đầu XLS-R của nền FT-4v / FT-2 / verify / H6 — cần khi chấm: sau khi tải chạy `python experts/P4/h6i8_v1/lay_xlsr12.py` → `h6i8_v1/weights/xlsr12/model.pt` (script tự kiểm mã tensor) |
| `openai/whisper-small` | `973afd24965f72e36ca33b3055d56a652f456b4d` | Apache-2.0 | chỉ khi học lại A1 (lúc chấm chỉ cần config, đã có ở `h6i8_v1/weights/whisper_small/`) |
| `zzasdf/viet_iter3_pseudo_label` (VietASR Zipformer-vi) | sha256 `pretrained.pt` trong MANIFEST → `nen_hoc_lai` | Apache-2.0 | chỉ khi học lại Zipformer (a2z / x1 / TR) |

Lệnh tải gợi ý: `huggingface-cli download facebook/w2v-bert-2.0 --revision da985ba0987f70aaeb84a80f2851cfac8c697a7b` (bản `huggingface_hub` mới: `hf download ...`; tương tự cho repo còn lại).
