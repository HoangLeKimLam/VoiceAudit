# N1205 — RTF và RAM theo thành phần của bản 1.1 (bỏ MEPD, 1 seed LoRA xoá) — CPU 4 nhân

Thước P0: «RTF CPU 4 nhân» (`lanes/CHUNG.md` dòng 15; cả hệ thống ≤ 0,6, lane P4 ≤ 0,06 theo thư 04/12 — P0 chưa chốt), RAM cả hệ thống ≤ 8 GB.
Đo bằng `experts/P4/n1205/rtf/do_rtf.py` (gọi `p4_ghep_xoa_v1/score.py` KHÔNG sửa, `bo=("mep", "w6_1")`; thay `khung()` bằng hai đầu FT-4v đo riêng),
máy gpu156 (Xeon Silver 4210, AVX-512 VNNI), torch 4 luồng, ghim 4 nhân; thân XLS-R + hai đầu FT-4v + verify chạy 1 luồng như `score.py`
(int8 động đổi kết quả theo số luồng). Mỗi số = trung vị 3 lần; trước mỗi lần chờ máy yên (nhân < 50 %, tối đa 15 phút — RTF_CHO=900).
«P0 ·» = thân chung P0 sẽ đưa qua `ctx` (không tính vào lane); «P4 ·» = phần lane P4. RAM «thêm» = RSS đỉnh trong tầng trừ RSS lúc vào tầng.

## Tệp dài vi: `p4ddv_that_yt_Ndzg_k4nRVQ_l00` (302 s, bộ `p4_dd_tepdai_vi`)

| thành phần | giây | RTF (wall) | RTF CPU | RAM thêm (GB) |
|---|---|---|---|---|
| P0 · hs[0] thân XLS-R int8 | 100.1 | 0.3314 | 0.3305 | 0.75 |
| P0 · 12 tầng int8 động → FT-2 + z | 130.4 | 0.4318 | 0.4346 | 0.23 |
| P4 · FT-4v đầu GHÉP fp32 (12 tầng) | 168.9 | 0.5592 | 0.5606 | 0.10 |
| P4 · FT-4v đầu XOÁ int8 (12 tầng) | 87.1 | 0.2885 | 0.2920 | 0.10 |
| P4 · verify (ridge) | 4.4 | 0.0147 | 0.0246 | 0.10 |
| P4 · TR3 ghép vi (whisper A1 ×3 + Zipformer TR ×3) / W en | 83.8 | 0.2776 | 0.5592 | 0.19 |
| P4 · LoRA bg (w2v-BERT, đoạn 3 s quanh đỉnh) | 16.6 | 0.0548 | 0.1139 | 1.61 |
| P4 · H6 xoá vi (a2z s0 + X1) / X0 en | 31.0 | 0.1027 | 0.2317 | 0.13 |
| P4 · LoRA xoá W6B2 seed 0 (w2v-BERT, đoạn 6 s) | 96.7 | 0.3202 | 0.8083 | 0.32 |
| P4 · còn lại (gộp, đỉnh, chép) | 0.0 | 0.0001 | nan | nan |
| **lane P4 (P0 đưa hs0 / FT-2 / z qua ctx)** | | **1.618** | | |
| **tự chạy cả thân (không ctx)** | | **2.381** | | |

Tải trong lúc đo (CPU người khác trên 4 nhân, theo lần): [2.18, 2.46, 2.34]; máy yên trước lần đo: [False, False, False]. Đỉnh: ghép 15, xoá 9. Kiểm đường ctx = score.py tự chạy: max |Δ| {'ghep': 0.0, 'xoa': 0.0}.
Hai đầu FT-4v ở **4 luồng** (1 lần): ghép 58.7 s (1 luồng 168.9), xoá 29.8 s (1 luồng 87.1); max |Δ| so 1 luồng: ghép 1.04e-07 (khung có p > 0,05: 1.04e-07), xoá 2.98e-07 (2.98e-07).
Nạp mô hình 84 s; RSS: sau import 0.63 GB → + XLS-R fp32 1.44 → + đầu int8 1.55 → sau nạp đủ 4.92 → + LoRA 4.96 GB; **RAM đỉnh tiến trình (ru_maxrss) 7.92 GB**.

## Tệp dài en: `p4td_ghep_chen_yt_ELno9_xBLMM_l02` (119 s, bộ `p4_tepdai_dev_en`)

| thành phần | giây | RTF (wall) | RTF CPU | RAM thêm (GB) |
|---|---|---|---|---|
| P0 · hs[0] thân XLS-R int8 | 44.2 | 0.3702 | 0.3345 | 0.76 |
| P0 · 12 tầng int8 động → FT-2 + z | 52.5 | 0.4394 | 0.4333 | 0.12 |
| P4 · FT-4v đầu GHÉP fp32 (12 tầng) | 64.9 | 0.5431 | 0.5355 | 0.05 |
| P4 · FT-4v đầu XOÁ int8 (12 tầng) | 34.9 | 0.2924 | 0.2884 | 0.02 |
| P4 · verify (ridge) | 0.9 | 0.0075 | 0.0134 | 0.10 |
| P4 · TR3 ghép vi (whisper A1 ×3 + Zipformer TR ×3) / W en | 1.3 | 0.0108 | 0.0356 | 0.03 |
| P4 · LoRA bg (w2v-BERT, đoạn 3 s quanh đỉnh) | 6.2 | 0.0517 | 0.1894 | 1.68 |
| P4 · H6 xoá vi (a2z s0 + X1) / X0 en | 0.5 | 0.0039 | 0.0153 | 0.01 |
| P4 · LoRA xoá W6B2 seed 0 (w2v-BERT, đoạn 6 s) | 5.2 | 0.0436 | 0.1637 | 0.07 |
| P4 · còn lại (gộp, đỉnh, chép) | 0.0 | 0.0001 | nan | nan |
| **lane P4 (P0 đưa hs0 / FT-2 / z qua ctx)** | | **0.953** | | |
| **tự chạy cả thân (không ctx)** | | **1.763** | | |

Tải trong lúc đo (CPU người khác trên 4 nhân, theo lần): [2.32, 2.05, 1.74]; máy yên trước lần đo: [False, True, True]. Đỉnh: ghép 18, xoá 2. Kiểm đường ctx = score.py tự chạy: max |Δ| {'ghep': 0.0, 'xoa': 0.0}.
Hai đầu FT-4v ở **4 luồng** (1 lần): ghép 77.9 s (1 luồng 64.9), xoá 26.0 s (1 luồng 34.9); max |Δ| so 1 luồng: ghép 3.58e-07 (khung có p > 0,05: 3.58e-07), xoá 4.17e-07 (4.17e-07).
Nạp mô hình 123 s; RSS: sau import 0.63 GB → + XLS-R fp32 1.43 → + đầu int8 1.54 → sau nạp đủ 4.93 → + LoRA 4.96 GB; **RAM đỉnh tiến trình (ru_maxrss) 8.04 GB**.

## Tệp ngắn (5–10 s, tệp thật natvi / naten gốc, không VSS)

**vi** (10 tệp, 76 s âm): lane P4 RTF gộp 1.514; tự chạy cả thân, TB theo tệp 2.065.

| thành phần | RTF |
|---|---|
| P0 · hs[0] thân XLS-R int8 | 0.2806 |
| P0 · 12 tầng int8 động → FT-2 + z | 0.2600 |
| P4 · FT-4v đầu GHÉP fp32 (12 tầng) | 0.4494 |
| P4 · FT-4v đầu XOÁ int8 (12 tầng) | 0.1788 |
| P4 · verify (ridge) | 0.0313 |
| P4 · TR3 ghép vi (whisper A1 ×3 + Zipformer TR ×3) / W en | 0.1449 |
| P4 · LoRA bg (w2v-BERT, đoạn 3 s quanh đỉnh) | 0.0948 |
| P4 · H6 xoá vi (a2z s0 + X1) / X0 en | 0.0909 |
| P4 · LoRA xoá W6B2 seed 0 (w2v-BERT, đoạn 6 s) | 0.5341 |
| P4 · còn lại (gộp, đỉnh, chép) | 0.0005 |

**en** (10 tệp, 66 s âm): lane P4 RTF gộp 0.849; tự chạy cả thân, TB theo tệp 1.363.

| thành phần | RTF |
|---|---|
| P0 · hs[0] thân XLS-R int8 | 0.2778 |
| P0 · 12 tầng int8 động → FT-2 + z | 0.2533 |
| P4 · FT-4v đầu GHÉP fp32 (12 tầng) | 0.4374 |
| P4 · FT-4v đầu XOÁ int8 (12 tầng) | 0.1644 |
| P4 · verify (ridge) | 0.0220 |
| P4 · TR3 ghép vi (whisper A1 ×3 + Zipformer TR ×3) / W en | 0.0038 |
| P4 · LoRA bg (w2v-BERT, đoạn 3 s quanh đỉnh) | 0.0000 |
| P4 · H6 xoá vi (a2z s0 + X1) / X0 en | 0.0370 |
| P4 · LoRA xoá W6B2 seed 0 (w2v-BERT, đoạn 6 s) | 0.1421 |
| P4 · còn lại (gộp, đỉnh, chép) | 0.0004 |

Kiểm đường ctx = score.py tự chạy (lần 0, mọi tệp): max |Δ| ghép 0.00e+00, xoá 0.00e+00. RAM đỉnh tiến trình 7.66 GB.

## RAM mô hình theo thành phần (byte trong state_dict, fp32 / int8)

| thành phần | GB |
|---|---|
| P0: XLS-R 12 tang fp32 (S.xlsr, giu trong lru_cache) | 0.61 |
| P0: dau XLS-R int8 -> hs0 | 0.06 |
| P0: 12 tang int8 dong (z) | 0.14 |
| P0: FT-2 int8 | 0.07 |
| P4: FT-4v dau ghep fp32 (Hh) | 0.56 |
| P4: FT-4v dau xoa int8 (Hq) | 0.14 |
| P4: whisper A1 x3 (TR3 ghep vi) | 0.50 |
| P4: Zipformer TR x3 (TR3 ghep vi) | 0.72 |
| P4: Zipformer a2z seed 0 (H6 xoa vi) | 0.24 |
| P4: Zipformer a2z seed 1-2 (KHONG dung) | 0.48 |
| P4: X1 (H6 xoa vi) | 0.24 |
| P4: w2v-BERT 2.0 18 tang fp32 (than bg + LoRA xoa) | 1.64 |
| P4: LoRA + dau bg / W6B2 s0 | 0.04 |
| **P4 cần (bỏ a2z seed 1-2 không dùng)** | **4.09** |

## Lưới codec (MULCQG) trên CPU 4 luồng — 60 s đầu tệp vi 302 s, `ma_tran_gpu(dev="cpu")` (mã GPU chạy CPU, không sửa)

| giả thuyết | resample s | ma trận s | z_cat s | RTF |
|---|---|---|---|---|
| 48000/576 | 0.15 | 11.41 | 0.22 | 0.1964 |
| 44100/576 | 0.12 | 11.70 | 0.22 | 0.2006 |
| 44100/1024 | 0.12 | 28.16 | 0.21 | 0.4748 |
| 48000/1024 | 0.12 | 27.55 | 0.22 | 0.4649 |
| **4 giả thuyết** | | | | **1.337** |

Tải người khác: [0.41, 0.44, 0.32]. GPU (đo 05/12, `luoi_gpu.py kiem`): RTF 0,056 cho 4 giả thuyết (gồm resample + z_cat CPU).

## Số nền dùng để xếp hạng (đo 04/12, `cache/n1204/rtf_tang.json`, tệp vi 302 s, cùng máy)

Đo lúc chưa bỏ MEPD và còn 3 seed LoRA xoá. Quy về bản 1.1: bỏ MEPD, LoRA xoá còn 1/3.

| thành phần | giây / 302 s | RTF | ghi chú |
|---|---|---|---|
| P0 · hs[0] thân XLS-R int8 | 98,7 | 0,327 | P0 đưa qua `ctx` |
| P0 · 12 tầng int8 động → FT-2 + z | 145,2 | 0,481 | P0 đưa qua `ctx` |
| P4 · hai đầu FT-4v (ghép fp32 + xoá int8) | 257,1 | **0,851** | ước tách theo tỉ lệ đo trên tệp ngắn (ghép fp32 ≈ 74 %): ghép ≈ 0,63, xoá ≈ 0,22 |
| P4 · LoRA xoá W6B2 | 59,4 → 19,8 | 0,197 → **0,066** | 3 seed → 1 seed |
| P4 · TR3 ghép vi | 7,6 | 0,025 | |
| P4 · verify | 4,0 | 0,013 | |
| P4 · LoRA bg | 2,2 | 0,007 | |
| P4 · H6 xoá vi | 1,5 | 0,005 | |
| P4 · MEPD | 301,8 → 0 | 1,000 → **0** | đã bỏ (P0 đồng ý 05/12) |
| **lane P4, bản 1.1, P0 đưa hs0 / FT-2 / z** | ≈ 292 | **≈ 0,97** | |

Mức trần: lane ≤ 0,06 theo thư 04/12, P0 chưa chốt. Với tệp dài, phần mọi lane còn lại là khoảng 0,28. Hiện bản 1.1 vượt khoảng 16 lần mức 0,06, và **88 % thời gian nằm ở hai đầu FT-4v**.

## Đòn bẩy RTF, xếp theo số giây tiết kiệm trên tệp 300 s (bản 1.1, lane P4)

| # | đòn bẩy | tiết kiệm (RTF) | lane còn lại | rủi ro điểm | ai làm |
|---|---|---|---|---|---|
| 1 | **Đầu ghép dùng int8 = dùng lại đúng đầu xoá.** Hai đầu nạp CÙNG checkpoint `ft_ft4v_f5.pt`: `Hh` là fp32, `Hq` là int8 (`h6i8_v1/score.py` nap). Nếu ghép chạy int8 thì kết quả trùng bit với `Hq` đã tính, nên bỏ hẳn được một lượt 12 tầng, không cần đầu int8 riêng | **≈ 0,63** | ≈ 0,34 | 7a vi −0,01 theo đo 12/11; đang đo lại | agent int8 ghép (`94_i8g_*`) |
| 2 | **H1: FT-4v chỉ chạy cửa sổ quanh đề cử của fuse1 chung.** Ở τ 0,01, vi phải chạy 60 % thời lượng, en 45 %, tệp thật vi 52 % (N1112_H1_B0) | ≈ 0,09 vi / 0,12 en (trên đầu int8 còn lại); ≈ 0,34 nếu không làm #1 | ≈ 0,25 | lệch chuẩn hoá trung vị theo khúc; phải sửa | agent H1 (`95_h1_*`) |
| 3 | **Hai đầu FT-4v chạy 4 luồng thay vì 1.** `score.py` ép 1 luồng cho cả thân lẫn hai đầu vì int8 động đổi kết quả theo số luồng. Đo được |Δ| ≤ 1e-6, không đổi đỉnh. | tối đa ≈ 2/3 thời gian đầu **tính theo wall**; CPU-giây không đổi | — | ≈ 0 (Δ ≤ 1e-6) | chỉ có ích nếu P0 tính RTF theo wall và cho lane dùng cả 4 nhân. Lúc máy đầy (05/12), 4 luồng còn **chậm hơn** 1 luồng (5,9 s so 2,7 s), nên cần đo lúc máy yên |
| 4 | LoRA xoá W6B2 | 0,197 → 0,066 | — | không đổi (P0 đồng ý) | đã áp ở bản 1.1 |
| 5 | Phần nhỏ còn lại: TR3, verify, bg, H6 | tổng ≈ 0,05 | — | — | không đáng làm trước #1–#2 |
| 6 | **Tệp ngắn:** chi phí theo ĐỈNH chứ không theo độ dài. W6B2 cắt đoạn 6 s mỗi đỉnh, H6 cắt cửa sổ mỗi đỉnh, nên tệp 5–10 s có 1 đỉnh vẫn trả trọn một đoạn 6 s. Khoảng 2,2 s/đỉnh/seed khi máy yên (04/12), tức RTF ≈ 0,3–0,4 cho riêng W6B2 trên tệp 6 s | lớn trên tệp ngắn | — | cần cổng: chỉ chấm LoRA ở đỉnh có thể đổi quyết định (đỉnh v1 dưới ngưỡng thấp nhất mà cộng z tối đa vẫn không vượt thì bỏ). Chưa đo | việc sau #1–#2 |
| 7 | Lưới codec (MULCQG), nếu đưa vào | +0,056 GPU; CPU xem bảng lưới ở trên | — | — | nếu thêm thì gần bằng cả ngân sách 0,06. Đòn bẩy: chọn 1 trong 4 giả thuyết từ đoạn 10 s đầu (≈ /4, chưa kiểm khớp), hoặc FFT-tương quan thay khung trượt (ít phép nhân hơn ≈ 20×, cần kiểm sai số quanh ngưỡng 1e-4) |

**Sau #1 và #2:** lane ≈ 0,22 (vi), vẫn gấp khoảng 4 lần 0,06 nhưng nằm trong phần 0,28 còn lại của mọi lane. Muốn xuống 0,06 phải thay luôn đầu FT-4v còn lại, ví dụ bằng một đầu nhỏ trên hs của thân P0 đưa qua `ctx` (thân 12 tầng int8 của P0 đã chạy sẵn). Đây là đòn bẩy cấu trúc, chưa có số.

## Đòn bẩy RAM (trần cả hệ thống 8 GB)

Kích thước theo byte trong state_dict, đo ở bước nạp của `do_rtf.py`. RSS sau khi nạp đủ ≈ 4,9 GB, đỉnh tiến trình trên tệp ngắn 7,2 GB; tệp dài xem bảng trên. Ngày 04/12, lúc còn MEPD, đỉnh là 12,7 GB.

| đòn bẩy | GB | rủi ro |
|---|---|---|
| Bỏ Zipformer a2z seed 1–2: nạp mà không dùng, cột xoá chỉ gọi `tv_zf(seeds=(0,))` | −0,48 | 0 |
| Thả XLS-R 12 tầng fp32 sau khi dựng đầu: `S.xlsr()` nằm trong `lru_cache`; khi P0 đưa hs0 thì không cần nữa | −0,61 | 0 |
| Không nạp phần thân P0 (đầu int8 → hs0, 12 tầng int8, FT-2) khi P0 đưa qua `ctx` | −0,27 | 0 |
| Đòn bẩy RTF #1: bỏ `Hh` fp32 | −0,56 | như #1 |
| w2v-BERT 2.0 (1,64 GB fp32) lượng tử int8 động | ≈ −1,2 | phải đo lại LoRA bg / W6B2 |

**Bỏ ba mục rủi ro 0:** −1,36 GB, phần mô hình P4 còn ≈ 4,1 GB. **Thêm #1:** ≈ 3,5 GB.

