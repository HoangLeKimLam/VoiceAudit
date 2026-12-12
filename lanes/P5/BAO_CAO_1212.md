# P5 — Báo cáo tiến độ 12/12/2026

Người làm: Minh (P5) + Claude.

Mọi số đo trên thước hiện hành, áp dụng từ 04/12 (bỏ VSS, nhãn sau 01/12): `python -m v6.product.ghep_thu … --f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025`. Số chính lấy từ natvi, cột `goc`. Lệnh chấm: `experts/P5/tron/cham_t4.sh <tên>`.

## 1. Tóm tắt

- **Bản chính hiện tại là `h2_dCq`, đạt 8/12 mục Req.**
  - Kênh đoạn: trung bình 21 lượt học TCN (E6T).
  - Đầu cả tệp: lấy riêng từ lượt `t4wTsCq`.
- **Còn hở 4 mục:**
  - Req 4: bật kênh vẫn vu oan nhiều hơn tắt.
  - Req 10: 24/31 đoạn, cần 25.
  - Hai công cụ tiếng Anh chưa thấy, kokoro và vieneu en, tụt quá 10 điểm.
- **Lưu ý về đầu cả tệp:** đầu này được chọn vì đạt 7/7 trên natvi. Trên bộ dữ liệu của P5, nó chỉ hoà với đầu cũ (mục 3). Vì vậy 8b = 7/7 nên coi là số lạc quan.

## 2. Bảng Req (natvi, thước hiện hành)

| Req | Mục tiêu | Bản chính `h2_dCq` | Đạt? |
|---|---|---|---|
| 8a: phát hiện đoạn chèn giọng máy (F1) | ≥ 0,86 | 0,881 (P 0,833 / R 0,935) | ✓ |
| 8b: tệp máy hoàn toàn | ≥ 0,90 | 1,0 (7/7) | ✓ (đọc lưu ý ở mục 1) |
| Req 6: ghép giọng thật bị gọi là máy | ≤ 5 % | vi 0,6 % · en 1,4 % | ✓ |
| Req 4: vu oan tệp thật, bật ≤ tắt | vi ≤ 2,7 % · en ≤ 3,2 % | vi 3,5 % · en 3,5 % | ✗ (mục 4) |
| Req 10: hai mép đoạn lệch ≤ 500 ms | ≥ 0,78 | 0,774 (24/31) | ✗ (mục 5) |
| Req 11: IoU đoạn | ≥ 0,80 | 0,824 | ✓ |
| Ô đổi giọng AI | ≥ 0,71 | 0,77 | ✓ |
| Chưa thấy: vieneu vi (tụt so với TB đã học) | ≤ 10 điểm | 0,827 so với 0,879 (+5) | ✓ |
| Chưa thấy: styletts2 en | ≤ 10 điểm | 0,870 so với 0,789 (−8) | ✓ |
| Chưa thấy: kokoro en (P5 tự giữ kín) | ≤ 10 điểm | 0,656 so với 0,789 (+13) | ✗ |
| Chưa thấy: vieneu en | ≤ 10 điểm | 0,667 so với 0,789 (+12) | ✗ |

- Hai dòng "chưa thấy" đo phát hiện đoạn ở FA 0,25 %.
- Riêng đầu cả tệp: các công cụ chưa thấy đều bắt được ≥ 0,95, trừ kokoro (0,67 với n = 12).
- Đổi giọng (`vcmulti`) bị gọi là máy: 0,29. Con số này chỉ để tham khảo, không phải Req của P5.

## 3. Bản chính gồm gì, dựng lại thế nào

- **Kênh đoạn:**
  - Là trung bình xác suất khung của 21 lượt học: 14 lượt nền, 4 lượt có thêm âm bản đổi giọng (VC_KEEP 2) và câm lặng, 3 lượt có đoạn máy dài.
  - Mỗi lượt là TCN trên ba loại đặc trưng: Gustking L4 (dùng chung), L12 PCA64 (dùng chung) và whisper-base L6. Lượt học 5 fold chia theo người, có lưu trọng số từng fold.
  - Gộp lượt bằng `experts/P5/e6_l4/tron_nhieu.py`. Đánh giá cả bản bằng `experts/P5/e6_l4/danh_gia.sh <tên> <oof…>`.
- **Đầu cả tệp:**
  - Lấy q90 điểm làm mượt của lượt `t4wTsCq` (chỉ một codec).
  - Ghép vào bằng `experts/P5/tron/dau_rieng.sh h2 t4wTsCq_s4 h2_dCq`.
  - So với đầu của chính bản trộn: trên bộ P5, mức bắt tệp máy hoàn toàn ngang nhau (đã học vi 0,977 / en 0,977). Trên natvi, đầu mới bắt thêm 2 tệp (0012, 0013) mà mọi mô hình khác chỉ chấm khoảng 0,03.
- **Bộ dữ liệu học thêm** (tự sinh; đều đạt `kiem_bo` và `lockbox check`):

  | Bộ | Mục | Nội dung |
  |---|---|---|
  | `p5_codec_doan` | 3 000 | đoạn đi qua codec |
  | `vcmulti` | 220 | âm bản đổi giọng |
  | `p5_tts_truot` | 1 248 | tệp máy cả tệp, cửa sổ trượt |
  | `p5_ghep_that` | 558 | song sinh ghép giọng thật |
  | `p5_may_dai` | 435 | đoạn máy dài 1,6–4,6 s |
  | `p5_may_hoang` | 796 | đoạn máy trên nền ghi âm ngoài đời |
  | `p5_ghep_hoang` | 796 | song sinh giọng thật của bộ trên |

- **Thời gian chạy:** phần riêng của lane là whisper-base L6 (RTF CPU 4 luồng ≈ 0,049) cộng các đầu TCN, vì Gustking L4 và L12 dùng chung. Chưa đo lại RTF cho cả 21 đầu TCN.

## 4. Req 4: gần như không đạt được với ngân sách hiện hành

Đếm bằng `experts/P5/phan_tich/req4_chi_tiet.py gt_p5_<tên>_t4`. Lệnh chạy cùng bản ghi hai lần, `ftts 0.0025` so với `ftts 0`; số khi tắt khớp đúng mốc P0 gửi ngày 05/12.

| | Tệp thật | Tắt kênh | Bản chính | Bản trước (đầu cả tệp của bản trộn) |
|---|---|---|---|---|
| vi | 510 | 14 | +4 | +2 |
| en | 623 | 20 | +2 | +3 |

- **Nguồn tệp bị thêm:**
  - Phần lớn do đầu cả tệp; 1–2 tệp do dòng đoạn.
  - Không bật kênh nào làm bớt được tệp.
  - 3/4 tệp vi bị thêm thuộc nguồn celeb.
- **Tệp bị thêm không phải tệp sát ngưỡng (sửa 12/12):**
  - Hạ `ftts` xuống 0,1 % hay 0,05 %, vi vẫn bị thêm đúng 4 tệp đó; en giảm còn 1.
  - Cả 9 lượt học độc lập đều xếp 0587, 0457, 0534 (celeb) và vsasv_0113 vào top 1 % tệp thật, và 3/4 tệp thuộc fold 0. Mô hình chấm chúng là máy một cách chắc chắn.
  - Hướng xử lý: nhờ kiểm nhãn các tệp này; nếu nhãn đúng thì học âm bản khó từ nguồn celeb (ngoài natvi).
- **Đã thử cổng "VÀ"** cho đầu cả tệp: lấy min của hạng q90 và hạng đỉnh khung (`experts/P5/e3_moi/dau_va.py`).
  - Trên bộ P5: tệp thật bớt bị vu oan (vi 12,1 → 8,4 %), tệp máy vẫn bắt được như cũ.
  - Trên natvi: số tệp thêm không giảm, 8b còn 6/7.
  - Kết luận: không dùng.
- P5 sẽ trình cách xử lý Req 4 với P0 bằng một đề xuất riêng.

## 5. Req 10: thiếu 1 đoạn

Chi tiết từng đoạn: `experts/P5/phan_tich/req10_tung_doan.py gt_p5_<tên>_t4`. Bản trộn bắt được 30/31 đoạn, nhưng 7 đoạn lệch mép quá 500 ms:

- **0008, 0013:** dòng TCN cụt, trong khi kênh ranh giới đã thấy mối ghép đúng mép thật.
- **0021, 0045:** dòng `03_ghep_giong_that` (theo ranh giới) trùng khít đoạn thật, nhưng TCN ngắn (0021) hoặc trống (0045).
- **0042:** TCN gãy đôi, khe giữa 1,08 s.
- **0017:** cụt ở mép cuối, không có mối ghép để bám.
- **0027:** TCN không bắt được gì.

Hai cách đã bỏ:
- **Kéo mép dòng máy về mối ghép gần** (cứu được 3–4 đoạn). Điểm ranh giới hiện chỉ có cho natvi, nên chỉ chỉnh được bằng cách chọn trên natvi. Ngoài ra phải sửa phần gộp chung (`v6/boundary/rowmerge.py`).
- **Lấp khe trên điểm khung** (grey closing): làm hại trên bộ P5.

## 6. Đã thử, không vào bản chính

- **Thêm lượt vào bản trộn đã bão hoà:** cộng 2–5 lượt M, tcn9, hay lượt `mms_eng` thì 8a giảm (0,881 → 0,79–0,86, do độ chính xác giảm). Req 10 và khoảng tụt tiếng Anh không đổi.
- **Bộ `p5tts4_en`** (công cụ `mms_eng`, MMS-VITS tiếng Anh, 84 mục qua cổng QA):
  - Hai lượt đơn có học bộ này cho kokoro en 0,56 và 0,75.
  - Trộn vào bản trộn không đổi khoảng tụt.
- **Bộ cửa sổ trượt (`p5_tts_truot`) với VC_KEEP 2:** không còn làm hỏng ngưỡng tiếng Việt, nhưng trộn vào thì 8a giảm còn 0,856.

## 7. Khai báo và rủi ro

- **Khai báo:** ngày 07/12, P5 đã thêm `mms_eng` vào `v6/tts_multi/engines.json` với vai trò `train`.
  - Họ `vits`, cùng họ với `mms_vie` vốn đã là công cụ học.
  - Giấy phép CC-BY-NC-4.0, chỉ dùng nội bộ.
  - Bộ `p5tts4_en` chưa vào bản chính.
- **Rủi ro dữ liệu ẩn:** ở ngưỡng natvi, tệp thật đọc phòng thu của P5 bị gọi là máy 8–12 % (`p5_vivos_that`) và 3–5 % (`p5_libri_that`). Natvi không có các nguồn này.
- **Các lượt học** đều lưu trọng số từng fold. Trọng số, OOF và dữ liệu không đưa lên git.

## 8. Bước tiếp

1. Req 10: dạy TCN cắt mép chuẩn hơn, nhắm các đoạn bị cụt (0008, 0013, 0017).
2. Khoảng tụt tiếng Anh: thêm dữ liệu tiếng Anh đa dạng hơn từ các công cụ được phép.
3. Req 4: chờ P0 quyết cách xử lý (mục 4).
