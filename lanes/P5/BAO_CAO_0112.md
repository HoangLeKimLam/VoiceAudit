# P5 — Báo cáo tiến độ 01/12/2026

Thước: OOF natvi / naten 5 fold theo người nói, ngân sách `--f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025`, có luật đổi dòng ghép trùng vùng máy (đề xuất 24/11). Đây là báo cáo tiến độ, **chưa xin bật kênh**.

## 1. Tiến độ
**Bản hiện tại: bản lai sạch.** Đã lọc hết rò đã biết (mục 2).
- **Kênh khung `giong_may`** = trung bình hai mô hình:
  - **E6 sạch:** MLP trên đặc trưng ghép hai lõi đóng băng (Gustking lớp 4 + XLS-R-300M thuần lớp 12), trừ trung bình tệp, tăng trọng số khung thật đã bị sửa ×4;
  - **E7 sạch:** Gustking tinh chỉnh 5 lớp đầu, có tăng cường âm học.
- **Đầu cả tệp `tts_file`:** chỉ lấy từ E6 sạch, vì E6 bắt cả tệp công cụ lạ tốt hơn.

Khoảng tin cậy 95 % là bootstrap theo người: 123 người natvi, 1 000 lần.

| Chỉ tiêu | Đích | 30/11 | **01/12 (bản lai sạch)** |
|---|---|---|---|
| 8a F1 một đoạn, natvi | ≥ 0,86 | 0,729 | **0,746** (P 0,67 · R 0,84)¹ |
| 8b cả tệp, natvi | ≥ 0,90 | 0,857 (6 / 7) | **1,0** (7 / 7) |
| Req 6 ghép thật bị gọi máy, vi / en | ≤ 5 % | 0,7 % / 1,7 % | **1,0 % / 2,2 %** ✅ |
| Công cụ chưa thấy (VieNeu, StyleTTS2), bắt đoạn vi / en | tụt ≤ 10 điểm | 0,20 / 0,40 | **0,39 / 0,68** (đã học: 0,92 / 0,87) |
| Kokoro (giấu khi học), bắt đoạn en | | | 0,69 |

¹ E6 sạch một mình đạt 8a 0,814 [0,54–0,94]; ghép E6 + E7 sạch đạt 0,752 [0,50–0,89]. Chênh giữa các bản **nằm trong nhiễu** (ví dụ −0,06 [−0,19; +0,05]), vì natvi chỉ có 31 đoạn máy.

**Vì sao chọn bản lai thay cho E6 sạch một mình** (chọn trên các bộ của P5, không theo natvi):
- Bắt đoạn máy tốt hơn hẳn: công cụ đã học vi / en 0,79 / 0,56 → 0,92 / 0,87; chưa thấy en 0,49 → 0,68; Kokoro 0,50 → 0,69.
- Báo nhầm trên tệp thật che giấu vụng gần như hết: vi 28 % → 0,7 %, en 17 % → 1,3 %.
- Đổi lại, báo nhầm trên ghép thật tăng nhẹ: vi 1,5 → 2,4 %, en 2,2 → 3,3 % (đo trên bộ P5), vẫn dưới đích 5 %.

**Cái giúp nhiều nhất:**
- dữ liệu Qwen3-TTS (họ codec);
- ghép hai lõi cho E6;
- tăng trọng số khung thật đã bị sửa;
- E7 tăng cường âm học (giảm báo nhầm trên tệp che giấu).

## 2. Rò dữ liệu — đã kiểm và đã lọc
1. **Fold v4 (đã sửa).**
   - Bộ v4 (người VIVOS) không có trường `person`, nên lấy fold của kho chung, còn các bộ VIVOS của P5 chia fold theo `vivos:<mã>`. Kết quả: 54 / 65 người VIVOS vừa ở tập học vừa ở tập chấm.
   - Không chạm natvi; chỉ ảnh hưởng số tiếng Việt trên bộ của P5. Đã sửa (`P5_E6_V4_FOLD_CU=1` để tái lập bản cũ).
   - Học lại không tụt, nên số cũ không bị rò làm cao giả. Rò kiểu này dạy mô hình "giọng người X = thật", tức kéo việc bắt bản máy nhái X xuống chứ không đẩy lên.
2. **Kokoro cùng họ StyleTTS2 (đã giấu).**
   - Kokoro đã chuyển sang chỉ chấm, nên StyleTTS2 thành công cụ chưa thấy sạch.
   - Trên lõi Gustking cũ, bỏ Kokoro làm StyleTTS2 tụt 0,61 → 0,50. Trên bản ghép hai lõi thì không tụt (en 0,48 → 0,49).
3. **Trùng người giữa các kho.**
   - Đã soát bằng x-vector WavLM-base-plus-sv (`experts/P5/phan_tich/trung_nguoi.py`). Không thấy dữ liệu P5 thêm vào trùng người với natvi.
   - Các kho người nổi tiếng (celeb, VSASV, VSS) chỉ có trong natvi.
   - Công cụ có độ phân giải hạn chế; một cặp nghi nằm trong chính natvi: `vox:id00005` ~ `vsasv:id00005`.
4. **Chọn phương án trên chính natvi.** Khoảng 20 cấu hình đã được so bằng 8a natvi. Từ nay chọn theo các bộ của P5 và phép giấu từng họ; natvi chỉ dùng để báo cáo.

## 3. Vấn đề đang có
1. **natvi quá nhỏ để kết luận đạt / trượt:** khoảng tin cậy của 8a rộng khoảng ±0,2, còn 8b chỉ có 7 tệp và naten không có giọng máy. Cần bộ chấm lớn hơn; P5 sẽ đề xuất riêng.
2. **Chưa đủ điều kiện ghép (§3.3):**
   - vi `doi_giong_ai` khi bật kênh 0,81 → 0,71: đầu cả tệp gọi tệp đổi giọng AI là máy cả tệp;
   - Req 4 khi bật cao hơn khi tắt: vi 7,0 → 7,6 %, en 3,8 → 4,4 %.
3. **Công cụ chưa thấy vẫn tụt nhiều** (đích ≤ 10 điểm). Phép giấu từng họ trên E6 sạch:

   | Họ giấu | Tụt (vi) | Tụt (en) |
   |---|---|---|
   | XTTS | 41 | 15 |
   | CosyVoice | 24 | — |
   | F5 | 3 | 11 |

   - Giọng máy trong natvi là viXTTS, nên 8a natvi dựa nhiều vào việc đã học họ XTTS.
   - Cần công cụ giữ kín sạch; P5 đề xuất Zonos.

## 4. Tiếp theo
- Sửa ô đổi giọng AI bị gọi máy cả tệp: học thêm tệp đổi giọng AI làm mẫu âm cho đầu cả tệp; đo trên bộ của P5.
- Giấu nốt các họ còn lại trên bản sạch, để có thước chọn đầy đủ.

## 5. Trọng số
**https://huggingface.co/helloimgay/voiceaudit-p5** — bản lai sạch: E6 sạch 5 × 2 MB, E7 sạch 5 × 150 MB.
- Kèm `infer.py`: chạy thẳng từ âm thanh 16 kHz, ra điểm giọng máy mỗi khung 20 ms và điểm cả tệp.
  - `--ban e6` để chỉ dùng E6 sạch (nhẹ).
  - Đã kiểm khớp OOF: lệch tối đa 0,001.
- Ngưỡng độc lập ở mức báo nhầm 0,25 % trên tệp thật:
  - điểm khung: vi 0,61 / en 0,57;
  - điểm cả tệp: vi 0,36 / en 0,37.

  Trong `ghep_thu`, ngưỡng đặt theo fold.
- Chỉ dùng nghiên cứu, không thương mại: dữ liệu học có giọng sinh từ mô hình CC BY-NC.
- Trọng số không đưa vào git: kho công khai, và `.gitignore` loại sẵn `*.pt`.

Mã: `experts/P5/e6_l4/train.py`, `run_sach.sh`, `run_lofo_sach.sh`, `infer.py`, `phan_tich/bootstrap_8a.py`, `phan_tich/trung_nguoi.py`, `kaggle_ma/e7_run.py`.
