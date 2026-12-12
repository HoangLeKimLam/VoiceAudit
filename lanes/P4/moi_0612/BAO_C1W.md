# C1W — thành viên dạng sóng độ phân giải cao cho mối xoá có fade (pilot fold 0)

Viết 06/12 19:40, TRƯỚC khi học / chấm. Hướng: `HUONG_FABLE_0612.md` mục C1. Mã: `experts/P4/n1206/c1w/c1w.py`. Cache: `experts/P4/cache/n1206_c1w/`. Báo cáo: `experts/P4/dem/N1206_C1W.md`.

## Số đã thấy trước khi đặt cổng

- Chỉ đếm dữ liệu, chưa có số mô hình nào: fold 0 natvi vi không VSS có 331 mối xoá (fade 0: 126 · 5: 65 · 20: 85 · 30–50: 55 · «kỹ» 67) ⇒ nhóm fade ≥ 20 ms = 140 mối.
- Bảng H6 (`VA_i8du/.../n1113_h6i8/ung.pkl`) fold 0 vi không VSS: 756 đỉnh / 431 tệp; trên tệp thật: 113 đỉnh / 64 tệp. Tệp thật vi các fold học có đỉnh: 201 tệp, 372 đỉnh.
- B1 (`cache/n1126_b1`): 7 560 mối (fold 0: 1 879), 7 560 sinh đôi. Sàng lọc B1 trượt 27/11 (7b vi +0,000).
- Chưa đọc cột `h6w6b2m3_vft4v` tại bất kỳ vị trí nào.

## Kiến trúc (chốt)

- Đầu vào: sóng thô 16 kHz, cửa sổ 4 800 mẫu (±150 ms) quanh vị trí cần chấm; chuẩn hoá theo cửa sổ (chia độ lệch chuẩn + 1e-3) ⇒ khuếch đại ngẫu nhiên vô nghĩa, thay bằng chuẩn hoá này.
- CNN 1 chiều: 7 lớp conv (1→32 k7 s1; 32→64→64→128→128→192→256, k5 s2), BatchNorm + GELU ⇒ 75 bước ≈ 4,7 ms / bước (lớp thứ 5 ≈ 1 ms / bước); 1×1 conv 256→64, làm phẳng (giữ vị trí so với tâm) → Linear 4 800→128 → GELU → Linear 128→1. ≈ 1,2 M tham số.
- Học: BCE (pos_weight = n_âm / n_dương), AdamW lr 2e-3 wd 1e-2, cosine, 12 epoch, batch 256, fp16 autocast, seed 0. Tăng cường: dịch tâm U{−160..160} mẫu (±10 ms). Một lần học, không quét, không dừng sớm, không tập chọn.

## Dữ liệu học (fold người nói ≠ k; pilot k = 0)

- Dương: (P1) mối B1 (`sinh.json`, `wav`, `tc`); (P2) mối xoá natvi + naten gốc của fold học (`C.items_nat`, `edit_type == xoa`, `joint`), bỏ VSS.
- Âm: (N1) sinh đôi B1 (`host_wav`, `tc_host`); (N2) tối đa 2 khe giữa từ TRONG LỜI (khe < 0,1 s, cách mép tệp ≥ 0,5 s) mỗi host B1, từ `hosts.jsonl`; (N3) hàng `y = 0` trên tệp THẬT không VSS của `tam_b1.pkl` (nhóm a–d).
- Loại khỏi học: mọi tệp fold k; mọi tệp VSS; mọi tập chỉ chấm (B1 đã bỏ host của chúng); và **tệp thật vi có đỉnh H6 của các fold học** (201 tệp) — giữ riêng làm tập hiệu chuẩn z (CNN chấm ngoài mẫu trên đó).

## Cách chấm (fold 0, natvi vi, không VSS)

- Điểm CNN tại một vị trí = max logit qua 9 độ dịch {−40, −30, …, +40} ms (đỉnh H6 lệch mốc thật 1–2 khung 20 ms). Cùng luật cho đỉnh ứng viên và mốc mối xoá.
- Đỉnh ứng viên: mọi hàng `ung.pkl` fold 0, vi, không VSS; thời điểm = tâm khung `(t + 0,5) × 0,02` s (sửa 19:25 trước khi học / chấm: bản đầu ghi `t × 0,02`, `h6ft8.nguon` dùng tâm khung). Cột hiện hành tại đỉnh = `h6w6b2m3_vft4v[id][t, 1]` (cây DU). Tại mốc mối xoá (chỉ để báo AUC so sánh) = max cột 1 trong ±40 ms.
- Logit cột hiện hành = `X0.lg` (kẹp 1e-4).
- **Chuẩn hoá z luôn áp dụng (chốt trước):** cả hai cột về z theo trung bình / độ lệch chuẩn trên 372 đỉnh H6 của tệp thật vi các fold HỌC (cột hiện hành: OOF; CNN: ngoài mẫu vì các tệp này bị loại khỏi học). Cột gộp = z_hiện_hành + 1,0 × z_CNN.
- Bắt mối: mối xoá được bắt nếu có đỉnh ứng viên cùng tệp, |t − mốc| ≤ 0,5 s, điểm ≥ ngưỡng. Ngưỡng mỗi cột = điểm cao thứ 3 trong các max-theo-tệp của 64 tệp thật vi fold 0 (≥ ngưỡng ⇒ 3 tệp thật bị báo).
- Tách theo fade (0 / 5 / 20 / 30–50 ms, trường `fade_ms`) và «kỹ» (`kind` kết thúc `_ky`).

## Cổng pilot (đặt trước, không đổi) — qua MỘT trong hai là qua

- (i) AUC logit CNN: 140 mối xoá vi fade ≥ 20 ms fold 0 (dương) so với 113 đỉnh ứng viên trên 64 tệp thật vi fold 0 (âm) **≥ 0,93**.
- (ii) Cột gộp bắt **≥ cột hiện hành + 8** mối xoá vi fold 0, cùng 3 tệp thật vượt ngưỡng.
- Trượt cả hai ⇒ đóng luồng, kết luận «nhóm fade không có bằng chứng âm học ở thang 1–2 ms với cách học này» + AUC theo nhóm fade.
- Qua ⇒ xếp chuỗi 5 fold `9f_c1w_…` + dựng cột `h6w6b2m3cw_<s>` (cây DU) + thước cuối, bound `gt_p4_w6b2m3cw_<s>_ns005`. Cổng thước cuối (đặt trước): 7b vi ≥ nền DU + 0,02; 7a / 10g vi ≥ nền − 0,005; tệp thật vi bị báo ≤ nền + 1; en ≥ nền − 0,005.

## Kết quả (06/12 19:42; chi tiết `experts/P4/dem/N1206_C1W.md`)

- Sửa sau lần chấm đầu (ngưỡng cổng không đổi): bộ đo natvi = bản gốc ⇒ fold 0 có 154 mối (không phải 331), fade ≥ 20 = 68 (không phải 140); 331 / 140 lẫn bản `app_*`. Lần đầu (lẫn `app_*`) cũng trượt: AUC 0,543, −45.
- (i) AUC fade ≥ 20 ms = **0,525** (< 0,93) ⇒ TRƯỢT. Theo nhóm: fade 0 0,501 · 5 0,525 · 20 0,550 · 30–50 0,484 · kỹ 0,486.
- (ii) gộp bắt 19 so với hiện hành 64 (**−45**), 3 tệp thật ⇒ TRƯỢT.
- ⇒ **Đóng luồng**: «nhóm fade không có bằng chứng âm học ở thang 1–2 ms với cách học này».
- Báo thêm (không đặt trước): B1 so với sinh đôi fold 0 ngoài mẫu 0,919. CNN ở độ dịch 0: 0,696 (fade ≥ 20), cổng (ii) 40 so với 64.
