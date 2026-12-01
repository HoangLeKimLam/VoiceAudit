# P5 — Báo cáo tiến độ 01/12/2026

Thước: OOF natvi / naten 5 fold theo người nói, ngân sách `--f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025`, có luật đổi dòng ghép trùng vùng máy (đề xuất 24/11). Đây là báo cáo tiến độ, **chưa xin bật kênh**.

## 1. Tiến độ
**Bản hiện tại: E6 sạch** — MLP khung trên đặc trưng **ghép hai lõi**:
- Gustking lớp 4 và XLS-R-300M thuần lớp 12;
- trừ trung bình tệp;
- tăng trọng số khung thật đã bị sửa (×4).

Đã lọc hết rò đã biết (mục 2). Khoảng tin cậy 95 % là bootstrap theo người: 123 người natvi, 1 000 lần.

| Chỉ tiêu | Đích | 30/11 | **01/12 (E6 sạch)** |
|---|---|---|---|
| 8a F1 một đoạn, natvi | ≥ 0,86 | 0,729 | **0,814** [0,54–0,94] (P 0,77 · R 0,87) |
| 8b cả tệp, natvi | ≥ 0,90 | 0,857 (6 / 7) | **1,0** (7 / 7)¹ |
| Req 6 ghép thật bị gọi máy, vi / en | ≤ 5 % | 0,7 % / 1,7 % | **0,9 % / 1,4 %** ✅ |
| Công cụ chưa thấy, bắt đoạn vi / en | tụt ≤ 10 điểm | 0,20 / 0,40 | **0,41 / 0,49** (đã học: 0,79 / 0,56) |
| Công cụ chưa thấy, bắt cả tệp vi / en | | | 0,73 / 0,93 |

¹ Khoảng tin cậy của 8b không có nghĩa: 7 / 7 tệp đều đúng thì mọi mẫu lấy lại cũng đều 1,0.

- Các ô giọng máy trên natvi khi bật kênh: `may_thay`, `may_chen`, `may_ca_file` đều đạt 100 %.
- So với bản 30/11, cùng thước và cùng mẫu lấy lại: chênh 8a **không phân biệt được** (+0,02 [−0,09; +0,13]). natvi chỉ có 31 đoạn máy, nên chênh dưới khoảng 0,1 là nhiễu.

**Cái giúp nhiều nhất:**
- dữ liệu Qwen3-TTS (họ codec);
- ghép hai lõi;
- tăng trọng số khung thật đã bị sửa.

Ghép thêm E7 tinh chỉnh (lõi Gustking hoặc XLS-R) không giúp thêm.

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
   - vi `doi_giong_ai` khi bật kênh 0,81 → 0,72: đầu cả tệp gọi tệp đổi giọng AI là máy cả tệp;
   - Req 4 khi bật cao hơn khi tắt: vi 7,0 → 7,6 %, en 3,8 → 4,4 %;
   - báo nhầm trên tệp thật che giấu vụng (vi) 28 %, trên 150 tệp.
3. **Công cụ chưa thấy vẫn tụt nhiều:** khi giấu từng họ, trung bình tụt vi 13, en 19 điểm (đích ≤ 10). Cần công cụ giữ kín sạch, P5 đề xuất Zonos.

## 4. Đang chạy
- E7 sạch (tinh chỉnh Gustking, cùng cách chia sạch), sau đó ghép với E6 sạch.
- E7 lưu trọng số khi học lại xong; nếu ghép với E6 sạch mà tốt hơn thì bổ sung vào cùng repo trọng số.

## 5. Trọng số
**https://huggingface.co/helloimgay/voiceaudit-p5** — E6 sạch, 5 fold.
- Kèm `infer.py`: chạy thẳng từ âm thanh 16 kHz, ra điểm giọng máy mỗi khung 20 ms. Đã kiểm khớp OOF, lệch tối đa 0,0002.
- Ngưỡng độc lập ở mức báo nhầm 0,25 % trên tệp thật: vi 0,62 / en 0,58. Trong `ghep_thu`, ngưỡng đặt theo fold.
- Chỉ dùng nghiên cứu, không thương mại: dữ liệu học có giọng sinh từ mô hình CC BY-NC.
- Trọng số không đưa vào git: kho công khai, và `.gitignore` loại sẵn `*.pt`.

Mã: `experts/P5/e6_l4/train.py`, `run_sach.sh`, `phan_tich/bootstrap_8a.py`, `phan_tich/trung_nguoi.py`, `kaggle_ma/e7_run.py`.
