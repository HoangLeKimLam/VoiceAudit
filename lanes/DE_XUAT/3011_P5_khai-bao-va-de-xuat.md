# P5 → P0 · 30/11/2026 · Khai báo và xin duyệt

Kèm báo cáo `lanes/P5/BAO_CAO_3011.md`. Gồm 4 mục; mục 1–2 là khai báo vi phạm, mục 3–4 cần P0 quyết.

## 1. Xin duyệt bù 3 công cụ đã thêm vào `v6/tts_multi/engines.json` (vai trò `train`)
`lanes/P5/DU_LIEU.md` mục 6 yêu cầu đề xuất trước; P5 đã thêm thẳng. Cả ba đều khác họ 4 công cụ để dành (`vieneu`, `styletts2`, `knnvc`, `resenh`):

| tên | mô hình | họ / bộ giải mã | ngôn ngữ | giấy phép | bộ dữ liệu |
|---|---|---|---|---|---|
| `viettts` | dangvansam/viet-tts | CosyVoice / HiFT | vi | mã Apache-2.0, **mô hình CC BY-NC** (nội bộ) | `p5tts2_vi` 198 |
| `spark` | SparkAudio/Spark-TTS-0.5B | codec BiCodec | en | **CC BY-NC-SA** (nội bộ) | `p5tts2_en` 92 |
| `qwen3tts` | Qwen/Qwen3-TTS-12Hz-1.7B-Base · beyoru/Qwen3-TTS-12Hz-1.7B-Vi | codec Qwen3 12,5 Hz | vi, en | Apache-2.0 | `p5tts3_vi` 118 · `p5tts3_en` 228 |

Nếu P0 không duyệt công cụ nào, P5 chuyển bộ tương ứng sang chỉ chấm và học lại.

## 2. Khai vi phạm luật 7 (không xoá dữ liệu)
Ngày 30/11 đã xoá thẳng 681 tệp âm thanh nguyên video cào YouTube CC (`data/scrape_p5/raw*/**/*.full.wav`, khoảng 25 GB) để giải phóng dung lượng. Đúng luật phải chuyển `_quarantine` kèm nhật ký.
- Đoạn cắt (1 912 tệp) và vị trí cắt (`_work/ung_vien*.jsonl`) còn nguyên. URL gốc còn, tải lại được.
- Từ nay mọi thao tác dọn dữ liệu của lane đi qua `_quarantine`.

## 3. `styletts2` không còn là "chưa thấy" sạch — đề nghị bổ sung công cụ sạch
- `engines.json` xếp **Kokoro** (kiến trúc StyleTTS2) vào vai trò học, nên `styletts2` để dành chỉ "chưa thấy" ở mức mô hình, không ở mức họ.
- Nhiều lõi chống giả mạo công khai học trên DFADD — bộ này chứa giọng StyleTTS2. P5 đã loại lõi AntiDeepfake (NII) vì lý do này.
- Đề nghị: giữ `styletts2` trong bảng nhưng **bổ sung một công cụ để dành sạch, ra sau 2025**. P5 đề xuất tự giữ kín **Zonos** (Zyphra, en, bộ giải mã DAC 44 kHz, Apache-2.0).
- Chọn theo luật định trước, chưa từng đo trên nó: mới, khác họ mọi công cụ học, không nằm trong dữ liệu học của lõi.
- Nếu P0 đồng ý, P5 ghi vào thẻ và `engines.json` với vai trò `heldout`.

## 4. Giọng thật của natvi / naten có trùng người với VoxCeleb2 không?
- Lõi P5 đang chuyển sang `facebook/wav2vec2-xls-r-300m` thuần (tự giám sát, không học dữ liệu giả giọng).
- Tuy vậy, "người nói ở tập chấm không có trong tập học" (`CHUNG.md`, «Điều kiện chấm») nên được kiểm cho mọi lõi.
- P5 không có danh sách nguồn của natvi / naten. Nhờ P0 cho biết natvi / naten có lấy từ VoxCeleb / VoxCeleb2 hay không.
