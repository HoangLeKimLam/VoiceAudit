# BAO_Z — luồng Z (11/12): mạng chuỗi âm tiết trên ranh giới CTC (hướng A4 bản phân tích ngoài)

Ghi 11/12 khoảng 09:55, TRƯỚC mọi số của mô hình. Mã `experts/P4/n1211/z/z.py`, job `9h_z_NN_*`, báo cáo `experts/P4/dem/N1211_Z.md`, cache `experts/P4/cache/n1211_z/`.

## Số đã thấy trước khi đặt cổng
- Records nền vi `cache/n1210_chac/rec_vi_f5_R1_vft4v.pkl`: 3 180 tệp natvi gốc không VSS; 537 thao tác xoá (đoạn); 521 tệp thật; tệp thật có final 02 / 03 ở nền vft4v = 13; final 04 = 11.
- 7,64 giờ âm; khung CTC (`cache/n1204_khe/ctc_vi.pkl`) và khung z (`xlsr_frames`, PCA 64 của h12) cùng độ dài.
- Số nền (HUONG_NGOAI_1112 §2): vi 7b 0,569, tệp thật 13,7 / nền. Từ CONTEXT: #475 / #477 (khoảng giữa từ độc lập, z / h12: bắt @ 0,5 % 24 / 13 trên 537), #531 C2F (F0: −86 mối).

## Bản (cố định, không quét)
- Ranh giới: `khe(am, blank, ws, kmin=1)` của n1204 (mọi khoảng blank / `|` giữa hai khung ký tự có ít nhất một `|`) ⇒ âm tiết u_1..u_K = đoạn khung giữa hai ranh giới liên tiếp (cộng đoạn đầu / cuối).
- Đặc trưng mỗi ranh giới j (giữa u_j và u_{j+1}), không dùng chữ:
  - z (PCA 64 của h12, trừ TB z của tệp): TB z âm tiết trái, phải, |trái − phải|, TB z trong khoảng; cos(trái, phải).
  - Cấu trúc: log(độ dài khoảng / trung vị khoảng của tệp); log(độ dài âm tiết trái / trung vị âm tiết tệp), phải tương tự; tốc độ nói (âm tiết / giây lời của tệp).
  - Năng lượng: log-RMS 20 ms; TB trong khoảng − trung vị log-E các âm tiết, chia độ lệch log-E tệp; 5 khung cuối trái − 5 khung đầu phải; mỗi phía so TB âm tiết đó.
  - F0 (Praat, bước 20 ms, semitone so trung vị F0 tệp, chia độ lệch tệp): F0 hữu thanh cuối trái, đầu phải, hiệu; tỉ lệ hữu thanh trái / phải; độ dốc F0 100 ms cuối trái / đầu phải.
  - CTC: TB P(blank), TB và max P(`|`) trong khoảng.
- Mô hình: chuẩn hoá theo tập học, BiGRU 1 tầng 64 ẩn mỗi chiều trên CHUỖI ranh giới của cả tệp (đọc nhịp toàn câu) + Linear → logit mỗi ranh giới. < 200 k tham số. BCE, trọng số dương 5, Adam 1e-3, 15 vòng, lô 32 tệp, seed 0, 1 seed.
- Nhãn: ranh giới dương nếu có mối xoá (`joints2`) trong [đầu − 5 khung, cuối + 1 + 5 khung] (như #470).
- Học / chấm: 5 fold người nói `items[i]["fold"]`, tập 3 180 tệp natvi gốc không VSS (tập học), OOF. Chỉ vi (cổng chỉ vi; en không đổi).

## Cổng bước 0 (đặt trước, theo #446)
- Ngưỡng fold k = max-theo-tệp hạng 3 (cao thứ 3) của 521 tệp thật thuộc fold ≠ k.
- Dòng thêm (như dòng LEN của chac.py): mỗi ranh giới điểm > ngưỡng trên tệp final ≠ 04, tâm c = giữa khoảng, dòng xoá [c − 0,25; c + 0,25]; duyệt theo điểm giảm dần, bỏ nếu đã có dòng xoá (nền hoặc vừa thêm) cách c ≤ 0,5 s (`joint_dist`).
- Nền = records MULCQG + LEN vi R1 f03 0,5 % (`cache/n1210_chac/rec_vi_f5_R1_<s>.pkl`), TB 3 nền.
- **Z0a:** mối xoá vi nền KHÔNG bắt mà dòng thêm bắt (`seg_match`): TB 3 nền ≥ 40.
- **Z0b:** tệp thật vi đang final 01 bị dòng thêm đẩy lên 03: TB 3 nền ≤ 1.
- Trượt một trong hai ⇒ ĐÓNG, không dựng cột, không thước cuối.
- Lưu ý cấu trúc (suy từ định nghĩa, không phải số đo): ngưỡng hạng 3 trên 4/5 tệp thật ⇒ kỳ vọng ≈ 3 × 5/4 ≈ 3,75 tệp thật vượt ngưỡng trên toàn OOF; Z0b chỉ qua nếu các đỉnh đó rơi vào tệp nền đã báo.
- Phụ (không đặt trước, không được chọn): AUC ranh giới, phủ mối, 7b vi khi gộp dòng, số bắt ở ngưỡng chặt hơn.

## Nếu qua: cổng chung G1–G4 của HUONG_NGOAI_1112 §2, rồi bộ thực tế #430 / #480.

## Kết quả (11/12 11:53, job `9h_z_03_do` rc 0)
- **Z0a TRƯỢT:** 4 / 4 / 4 mối mới (TB 4,0; cần ≥ 40).
- **Z0b TRƯỢT:** 3 / 3 / 3 tệp thật mới bị đẩy lên 03 (TB 3,00; cần ≤ 1).
- ⇒ ĐÓNG hướng A4, không dựng cột, không thước cuối. Chi tiết `experts/P4/dem/N1211_Z.md`.
- Đổi hạ tầng (không đổi bản / cổng): bước học chạy CPU (`9h_z_02c_hoc`) thay job GPU `9h_z_02_hoc` vì GPU đầy 2 giờ (cuda0 9,4 / cuda1 10,0 GB lúc 11:40).
