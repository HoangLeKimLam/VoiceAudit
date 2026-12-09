# Thẻ bộ `p3ai_nen` — khử ồn bằng mô hình AI thần kinh (P3, 26/11/2026)

- **Ai làm / ngày:** P3 (Khôi), sinh bằng mã [sinh_ai_nen.py](file:///d:/voiceaudit/experts/P3/sinh/sinh_ai_nen.py) ngày 26/11/2026 (`--n-src 100 --seed 4`).
- **Vị trí:** `data_labels/v6/p3ai_nen/manifest.json` + `<kind>/<id>.wav` (16 kHz, 16 bit, một kênh; 1.400 bản ghi). Dữ liệu không vào git; thẻ này là bản lưu trong git của `data_labels/v6/p3ai_nen/README.md`.
- **Mục đích (PHU_DU_LIEU_5_LANE mục 6):** phủ ô còn trống lớn nhất về **khử ồn AI thần kinh** (cả tệp và một đoạn) mà hoàn toàn **không đụng `resenh`** (tập khóa).
- **Nguồn bản gốc:** 100 bản ghi thật gốc mỗi ngôn ngữ từ `natvi` (57 người) và `naten` (82 người), bỏ bản sao trùng byte `v6nat_nguyen_ban_0393`, giữ nguyên `person`/`speaker`/`source` → **cùng fold** với bản gốc. Không nhái giọng.
- **Công cụ AI (mã nguồn mở, giấy phép mở):**
  - **Đã thấy (`giu_kin = false`):**
    1. `fb_dns64`: `facebookresearch/denoiser` `dns64` (MIT, PyTorch 16 kHz).
    2. `deepfilternet3`: `soniqo/DeepFilterNet3-ONNX` v0.5.6 (MIT, ONNX 48 kHz ERB-32 + Deep Filtering bậc 5, resample 16↔48 kHz).
  - **Giữ kín (`meta.giu_kin = true`, chỉ dùng đo chéo, KHÔNG dùng khi học):**
    3. `metricgan_plus`: `codebucketsolutions/metricgan-plus-voicebank-onnx` (Apache 2.0, ONNX 16 kHz STFT mask).
- **Cách làm:** tạo bản B (`nguyen_ban_dk`, nhãn 01) từ bản gốc + vang phòng RT60 0,3–1,0 s (30 %, `pyroomacoustics`) + ồn 10–25 dB (50 % nền khoảng lặng cùng fold, 50 % ồn màu). Trên mỗi B sinh 3 công cụ AI × (cả tệp `02_nen_toan_cuc`, cường độ 0,65/0,85/1,0 + một đoạn `02_nen_cuc_bo`, 1–2 đoạn, chuyển tiếp cứng 5 ms / vừa 20–40 ms / mềm 60–120 ms, cường độ 0,75/1,0).
- **Kiểm tác dụng thật (QC):**
  - `fb_dns64`: trung vị `nf_drop_db = 13,6 dB` (cả tệp) / `11,6 dB` (một đoạn), `speech_drop_db = 0,4–0,5 dB`.
  - `deepfilternet3`: trung vị `nf_drop_db = 13,8 dB` (cả tệp) / `11,5 dB` (một đoạn), `speech_drop_db = 1,5 dB`.
  - `metricgan_plus` (giữ kín): trung vị `nf_drop_db = 13,3 dB` (cả tệp) / `11,1 dB` (một đoạn), `speech_drop_db = 1,8–2,0 dB`.
- **Kiểm máy:** `python -m v6.data.kiem_bo data_labels/v6/p3ai_nen/manifest.json --moi` → **ĐẠT** (1.400 bản ghi, 0 lỗi, 0 cảnh báo); `python -m v6.data.lockbox check` → `ok: true`.
- **Nghe tay:** bỏ qua theo yêu cầu hiện tại (chỉ kiểm máy và QC tín hiệu).

## Số tệp / số người theo ô

| nhãn | kiểu | công cụ | giữ kín | vi (tệp / người) | en (tệp / người) |
|---|---|---|---|---|---|
| 01 | nguyen_ban_dk | - |  | 100 / 57 | 100 / 82 |
| 02 | nen_toan_cuc | fb_dns64 |  | 100 / 57 | 100 / 82 |
| 02 | nen_toan_cuc | deepfilternet3 |  | 100 / 57 | 100 / 82 |
| 02 | nen_toan_cuc | metricgan_plus | giu_kin | 100 / 57 | 100 / 82 |
| 02 | nen_cuc_bo | fb_dns64 |  | 100 / 57 | 100 / 82 |
| 02 | nen_cuc_bo | deepfilternet3 |  | 100 / 57 | 100 / 82 |
| 02 | nen_cuc_bo | metricgan_plus | giu_kin | 100 / 57 | 100 / 82 |
