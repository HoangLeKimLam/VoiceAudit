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
