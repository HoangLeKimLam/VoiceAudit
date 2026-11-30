# P5 — Báo cáo tiến độ 30/11/2026

Thước: OOF natvi / naten 5 fold theo người nói, ngân sách `--f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025`. Đây là báo cáo tiến độ, **chưa xin bật kênh**.

## 1. Tiến độ
**Bản tốt nhất hiện có:** trung bình hai mô hình trên lõi Gustking — E6 (đóng băng lớp 4 + MLP) và E7 (tinh chỉnh 5 lớp đầu, có tăng cường âm học).

| Chỉ tiêu | Đích | Baseline | **Hiện tại** |
|---|---|---|---|
| 8a F1 một đoạn (natvi, `ghep_thu`) | ≥ 0,86 | 0,17 | **0,656** (0,729 nếu thêm luật đổi dòng ghép trùng vùng máy — đề xuất 24/11) |
| 8b cả tệp (natvi) | ≥ 0,90 | 0,29 | **0,857** (6 / 7 tệp) |
| Req 6 ghép thật bị gọi máy, vi / en | ≤ 5 % | 7,6 % / 1,4 % | **0,7 % / 1,7 %** ✅ |
| Công cụ chưa thấy (vieneu, styletts2), bắt đoạn vi / en | tụt ≤ 10 điểm | ~0 | **0,20 / 0,40** (công cụ đã học: 0,84 / 0,78) |

**Dữ liệu tự dựng** (đều qua `kiem_bo` + `lockbox`):
- Giọng máy từ 3 công cụ mới: VietTTS (vi), Spark-TTS (en), Qwen3-TTS (vi + en). Trong đó Qwen3 là họ codec đầu tiên cho tập vi.
- LibriSpeech thật làm mẫu âm.
- Xử lý sau sinh: nén, ứng dụng, khử ồn, vang, cho cả giọng máy và giọng thật.
- Họp AMI dài nhiều người, hai kênh: dùng để đo, không đưa vào học vì làm tụt natvi.

Nguồn nhân bản giọng chỉ lấy từ kho được phép. Không dùng âm thanh P0 gửi 26/11.

**Phát hiện chính:** lớp 4 Gustking (chọn 25/11 vì cao nhất trên công cụ đã học) tổng quát hoá kém. Lớp giữa (12) của **XLS-R-300M thuần** — Apache-2.0, chưa từng học dữ liệu giả giọng nên không thể rò — cho kết quả tốt hơn rõ trên công cụ chưa thấy. Số dưới đây là tỉ lệ bắt ở mức nhầm 1 % trong phép dò:

| | VieNeu vi | VieNeu en | Qwen3 en |
|---|---|---|---|
| Gustking lớp 4 | 0,05 | 0,19 | 0,08 |
| XLS-R-300M lớp 12 | 0,20 | 0,29 | 0,15 |

**Kết quả E6 đầu tiên trên lõi mới** (so với E6 lõi cũ, cùng dữ liệu; tỉ lệ bắt ở ngân sách 0,25 %):

| | Lõi cũ | Lõi mới | **Ghép hai lõi** |
|---|---|---|---|
| Chưa thấy, đoạn vi / en | 0,25 / 0,37 | 0,35 / 0,45 | **0,39 / 0,60** |
| Chưa thấy, cả tệp vi / en | 0,37 / 0,68 | 0,63 / 0,65 | **0,71 / 0,93** |
| Đã học, đoạn vi / en | 0,75 / 0,49 | 0,63 / 0,46 | **0,81 / 0,64** |
| Báo nhầm ghép thật vi | 2,4 % | 3,2 % | 4,1 % |
| 8a natvi (`ghep_thu`, có luật đổi dòng ghép) | **0,613** | 0,395 | 0,485 (P 0,35 · R 0,81) |

→ Lõi mới tăng rõ trên công cụ chưa thấy, nhưng **8a natvi tụt**. Ghép hai lõi bắt được nhiều nhất, nhưng độ chính xác thấp. Hướng đi: **ghép hai lõi + giảm báo nhầm trên ghép thật** (mục 2.1).

## 2. Vấn đề đang có
1. **8a bị chặn bởi báo nhầm trên ghép giọng thật.** natvi có 91 đoạn máy nhưng 5 452 tệp ghép thật, nên báo nhầm 4 % ở đó (~220 vùng) đè lên 91 vùng đúng. Bản ghép hai lõi đã bắt được 81 % đoạn máy; cần kéo độ chính xác lên khoảng 0,9 thì F1 ≈ 0,85.
   Thêm nữa: 8b natvi chỉ 7 tệp (6 / 7 = 0,857, khoảng tin cậy 95 % ≈ 0,42–0,99) và không có tệp tiếng Anh — chưa đủ để kết luận đạt / trượt.
1. **Công cụ chưa thấy còn xa đích.** Tụt 40–60 điểm so với công cụ đã học. Bỏ sót là sót xa (điểm trung vị 0,53 lần ngưỡng), nên chỉnh ngưỡng không cứu được. Cần lõi tổng quát hơn và phủ thêm họ bộ giải mã.
2. **StyleTTS2 không phải phép thử sạch.** `engines.json` xếp Kokoro vào học. Kokoro xây từ StyleTTS2 (cùng bộ giải mã iSTFTNet) nhưng ghi họ khác tên, nên điểm StyleTTS2 dễ cao giả: StyleTTS2 bắt 0,54, trong khi VieNeu en chỉ 0,36. Đề nghị P0 bổ sung một công cụ để dành sạch — P5 đề xuất tự giữ kín **Zonos** (en, bộ giải mã DAC). Chi tiết ở `lanes/DE_XUAT/3011_P5_khai-bao-va-de-xuat.md`.
3. **Chưa đủ điều kiện ghép (§3.3):**
   - Vài ô lane khác tụt > 5 điểm: en `giong_cuc_bo` 0,85 → 0,78; vi `da_ghep_giong` 0,40 → 0,32; vi `xoa_loi` 0,30 → 0,23.
   - Đầu cả tệp vượt ngân sách nhẹ (0,3–0,5 %).
   - Req 4 khi bật cao hơn khi tắt chút ít (vi 7,5 % so với 7,0 %).
   - Chưa có khoảng tin cậy, chưa đo RTF.
4. **Tệp dài báo nhầm nhiều hơn.** Tệp thật 3–10 phút bị gọi máy 6 %, tệp ngắn ~0 %. Cần cách quyết định theo độ dài.
5. **Xin P0 duyệt bù** 3 công cụ P5 đã thêm vào `engines.json` (viettts, spark, qwen3tts). P5 thêm trước khi đề xuất. Ngoài ra: audio gốc cào về đã bị xoá thay vì chuyển `_quarantine`; các đoạn đã dùng còn đủ.

## 3. Đang chạy để phát triển tiếp
1. **E7 trên lõi mới**; sau đó ghép E6 + E7 của cả hai lõi.
1. **Giảm báo nhầm trên ghép thật** cho bản ghép hai lõi — mẫu âm khó từ cặp song sinh / vùng ghép thật — để kéo độ chính xác 8a.
1. **Dò thêm lõi** chưa học dữ liệu giả giọng: XLS-R-1B / 2B, w2v-BERT 2.0, WavLM-Large, Whisper encoder.
2. **Đo chưa thấy sạch:**
   - Giấu họ Qwen3 khỏi tập học → có thêm một công cụ chưa thấy chắc chắn sạch, ngoài VieNeu.
   - Giấu từng họ đang học (8 họ) → thước tổng quát hoá trung thực, dùng để chọn phương án mà không nhìn tập chấm.
3. **Giấu Kokoro** → đo trực tiếp điểm StyleTTS2 có cao giả không.

Tiếp sau đó: sinh Zonos làm công cụ giữ kín; xử lý các ô tụt và đầu cả tệp; quyết định cho tệp dài; bootstrap CI và đo RTF.
