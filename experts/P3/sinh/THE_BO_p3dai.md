# Thẻ bộ `p3dai` — tệp dài 1–10 phút và hội thoại 2–4 người nói thật (P3, 26/11/2026)

- **Ai làm / ngày:** P3 (Khôi), sinh bằng mã [sinh_dai_nhieu_nguoi.py](file:///d:/voiceaudit/experts/P3/sinh/sinh_dai_nhieu_nguoi.py) ngày 26/11/2026 (`--n-sess 12 --seed 5`).
- **Vị trí:** `data_labels/v6/p3dai/manifest.json` + `<kind>/<id>.wav` (16 kHz, 16 bit, một kênh; 312 bản ghi). Dữ liệu không vào git; thẻ này là bản lưu trong git của `data_labels/v6/p3dai/README.md`.
- **Mục đích (PHU_DU_LIEU_5_LANE mục 1.3, 1.5, 6):** phủ hai ô quan trọng còn trống:
  1. **Hội thoại 2–4 người nói thật** (10–23 s, 120 tệp `01` nguyên bản làm âm cứng chống vu oan `voi` khi đổi lượt người nói + 72 tệp `02` sửa đổi).
  2. **Tệp dài 1–10 phút** (120 tệp: 60 vi + 60 en, trong đó **30 vi ≥ 5 phút và 30 en ≥ 5 phút**, dài tới 358 s), gồm cả `01` gốc, `02` cả tệp, và `02` cục bộ với 3 đoạn sửa ở đầu, giữa và cuối (kể cả sau mốc 300 s).
- **Nguồn dữ liệu thật (không đụng Phụ lục A và tập khóa):**
  - **vi:** `leduckhai/VietMed` (12 phiên hội thoại bác sĩ–bệnh nhân riêng biệt, tổng 80,7 phút, nối các lượt liên tiếp cùng bản ghi).
  - **en:** `edinburghcstr/ami` cấu hình `sdm` (CC BY 4.0, 12 cuộc họp 4 người, tổng 84,4 phút; đã loại 4 cuộc họp `EN2002`, `ES2004`, `IS1009`, `TS3003` đã dùng ở `naten`).
- **Công cụ sửa `02`:**
  - Khử ồn: `rnnoise`, `afftdn`, `noisereduce` (đã thấy), và `afwtdn` (**giữ kín**).
  - Đổi giọng: `pedalboard`, `signalsmith`, `rubberband` (đã thấy), và `asetrate+atempo` (**giữ kín**), dịch ±2,5..4 nửa cung.
- **Lưu ý QC:** trên bản ghi hội thoại sạch hơn `p3nen`, `afftdn` hạ sàn nhiễu rất nhẹ (trung vị `nf_drop_db = 0,2–0,9 dB`), còn `afwtdn` (`3,3–4,9 dB`), `nr_dung` (`13,7–19,1 dB`) và `rnnoise` (`47,0–58,9 dB`) hạ rõ.
- **Kiểm máy:** `python -m v6.data.kiem_bo data_labels/v6/p3dai/manifest.json --moi` → **ĐẠT** (312 bản ghi, 0 lỗi, 0 cảnh báo); `python -m v6.data.lockbox check` → `ok: true`.

## Tóm tắt phân bố

| nhóm độ dài | nhãn | kiểu | vi (tệp) | en (tệp) | ghi chú |
|---|---|---|---:|---:|---|
| 3–16 s & 16–64 s | 01 | nguyen_ban_nhieu_nguoi | 60 | 60 | Âm cứng 2–4 người nói cho `voi` |
| 3–16 s & 16–64 s | 02 | nen / giong (cục bộ & toàn cục) | 36 | 36 | Gồm `giu_kin` (`afwtdn`, `asetrate`) |
| 1–10 phút (`≥ 5 ph`: 30/ngôn ngữ) | 01 | nguyen_ban_dai | 12 | 12 | 92–358 s, đo FA tệp dài & RTF |
| 1–10 phút (`≥ 5 ph`: 30/ngôn ngữ) | 02 | nen / giong (cục bộ & toàn cục) | 48 | 48 | Cục bộ có 3 đoạn (đầu, giữa, cuối > 300 s) |
