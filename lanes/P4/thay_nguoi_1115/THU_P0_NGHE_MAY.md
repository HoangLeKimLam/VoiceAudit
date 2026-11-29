# Thư gửi P0 (BẢN NHÁP — chưa gửi; Long gửi nếu đồng ý)

**Về:** P4 xin dùng «nghe máy» thay cho nghe tay (PHU_DU_LIEU_5_LANE §2.5 mục 6)

Chào P0,

P4 không có người để nghe tay ≥ 20 tệp mỗi bộ. Vì vậy P4 xin thay nghe tay bằng «nghe máy». Thẻ bộ sẽ ghi đúng tên cách làm: «Nghe máy — không phải tai người». Mọi mô hình chạy cục bộ, âm thanh không rời máy.

**Cách làm:**
- Mỗi câu người nghe phải trả lời được hỏi bằng một bộ đo chuyên dụng:
  - nhạc nền: AST AudioSet;
  - giọng máy: XLS-R chống giả mạo;
  - số người nói: WavLM-SV;
  - vết cắt: bộ lọc vết cắt.
- Cùng câu đó cũng được hỏi một audio-LLM (Qwen2.5-Omni-3B).
- Cửa sổ 6 s đặt quanh từng chỗ sửa, cộng vài cửa sổ ngẫu nhiên.
- Trước khi dùng, P4 hiệu chỉnh từng câu trên dữ liệu biết chắc nhãn: natvi / naten, tệp cào dài đã sửa, nhạc MUSAN trộn vào, TTS. Khoảng tin cậy 95 % tính theo người nói.
- Một câu chỉ được dùng để gắn cờ khi cận dưới AUC ≥ 0,80 và đặc hiệu giữ-ngoài ≥ 0,90, xét riêng từng ngôn ngữ.

**Kết quả hiệu chỉnh (AUC [KTC 95 %]):**

| câu người nghe trả lời | tốt nhất | vi | en | dùng được? |
|---|---|---|---|---|
| có nhạc nền | AST | 0,74 [0,65–0,83] (*) | **0,99 [0,98–1,00]** | **en: có**; vi: chỉ báo |
| giọng máy (cả tệp) | XLS-R | 0,85 [0,77–0,93] | 0,81 [0,65–0,97] | chỉ báo |
| đoạn TTS chèn trong lời thật | XLS-R | 0,54–0,61 | — | không |
| nhiều người nói | WavLM-SV | 0,80 [0,73–0,87] | 0,91 [0,87–0,95] (đặc hiệu 0,76) | chỉ báo |
| **chỗ sửa nghe ra được** (tệp dài) | audio-LLM / bộ lọc vết cắt | 0,55 / 0,52 | 0,48 / 0,51 | **không** |
| câu sau sửa còn nghĩa | audio-LLM | 0,46 | 0,60 | không |

(*) Âm tính tiếng Việt lấy từ VietCeleb / VSASV, vốn đã có nhạc thật (39 % cửa sổ VSASV «sạch» có p(Music) > 0,5), nên AUC tiếng Việt bị kéo xuống.

**Nghĩa là:**
- Máy thay được nghe tay ở câu «có nhạc nền không» với tiếng Anh, và cho tín hiệu tham khảo về giọng máy / số người.
- Máy **không** thay được câu chính của nghe tay: «chỗ sửa có lộ không, mốc có đúng chỗ không».
- Mốc sửa hiện được kiểm bằng mã: khớp mẫu và ncc đạt 100 %.
- Detector P4 phát hiện được chỗ sửa trên natvi / naten (7a ghép vi 0,79 / en 0,86), nhưng chưa chấm OOF trên các bộ cào.

**Đã áp dụng:**
- Nghe máy 364 nguồn: mọi danh sách nghe của P4, Luận Sách, `app_zoom`, nguồn đối chứng.
- **Không có cờ mới**, vì câu duy nhất đủ tin (nhạc nền tiếng Anh) không bắt được nguồn nào.
- Luận Sách: bộ chống giả mạo xếp 35 / 35 cửa sổ vào vùng «giọng máy». P4 giữ cờ loại.
- `app_zoom`: P4 đề xuất nhận 23 / 43 nguồn làm ô riêng «01 kênh ứng dụng, có khả năng», và giữ cờ 20 nguồn.

**Xin P0 trả lời:**
1. P0 có nhận «nghe máy» (đã hiệu chỉnh, chỉ gắn cờ bằng câu đạt luật) thay cho nghe tay ≥ 20 tệp / bộ không, với điều kiện thẻ bộ ghi rõ «không phải tai người» và ghi số hiệu chỉnh ở trên?
2. Với câu «chỗ sửa nghe ra được» (máy không làm được): P0 chấp nhận để trống «tỉ lệ sai khi nghe tay» và thay bằng kiểm mốc bằng mã không? Hay P0 cần người thật nghe một mẫu nhỏ, ví dụ 20 tệp, chỉ cho câu này?
3. Audio-LLM dùng giấy phép Qwen Research (chỉ nghiên cứu / đánh giá) và chỉ dùng để đo dữ liệu, không vào sản phẩm. Nếu dự án tính là thương mại, P4 sẽ đổi sang mô hình Apache-2.0.

Chi tiết: `lanes/P4/thay_nguoi_1115/BAO_nghe_may.md`.

P4 (Long) — bản nháp do agent `nghe_may` soạn ngày 15/11/2026.
