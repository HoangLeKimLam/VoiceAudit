# Thẻ bộ `p3nen` — cặp đối chứng khử ồn trên cùng bản ghi (P3, 22/11/2026)

- **Ai làm / ngày:** P3 (Khôi), sinh bằng mã `experts/P3/sinh/sinh_doi_chung_nen.py` ngày 22/11/2026 (seed 0, 200 bản gốc mỗi ngôn ngữ).
- **Vị trí:** `data_labels/v6/p3nen/manifest.json` + `<kind>/<id>.wav` (16 kHz, 16 bit, một kênh; 1,2 GB). Dữ liệu không vào git; thẻ này là bản lưu trong git của `data_labels/v6/p3nen/README.md`.
- **Nguồn bản gốc:** tệp thật gốc (`nguyen_ban`, `nguyen_ban_vsasv`) của natvi / naten có `.wav`, tối đa 4 tệp / người (VSS 20); bỏ bản sao trùng byte `v6nat_nguyen_ban_0393`. Giữ nguyên `person` / `speaker` / `source` → **cùng fold** với bản gốc. Giấy phép theo kho gốc của natvi / naten (vox, VoxPopuli, EdAcc, AMI, VSASV, celeb, VSS — xem thẻ natvi / naten). Không nhái giọng (chỉ khử ồn).
- **Cách gán nhãn (PHU_DU_LIEU mục 2.2 loại 1):** tệp tự sửa bằng mã; dòng `edits` do chính bước sinh ghi (công cụ, phiên bản thư viện, tham số, mốc đoạn, cường độ, số đo QC). WebRTC NS mức ≤ 2 ghi trong `edits_khong_tinh` + `ns_level` (nhãn 01, quyết định 18); mức 3 là 02.
- **Cách làm:**
  - B (`nguyen_ban_dk`, 01) = bản gốc + vang RT60 0,3–1,0 s (30 %, pyroomacoustics) + ồn 10–25 dB (ồn màu 1/f^β hoặc nền khoảng lặng của tệp thật khác **cùng fold**; 12 % không thêm ồn).
  - Cả tệp (`nen_toan_cuc`): WebRTC NS 0 / 1 / 2 / 3 (`aec_audio_processing` 1.0.1 = WebRTC APM thật); 2 công cụ chuyên nghiệp × cường độ 0,5 / 0,75 / 1 (trộn với B).
  - Một đoạn (`nen_cuc_bo`): 1–2 đoạn 0,4–8 s (≤ 50 % tệp; 20 % có đoạn sát mép 0,3–0,55 s), chuyển tiếp cứng 5 ms / vừa 20–40 ms (biên ở khoảng lặng) / mềm 60–120 ms; WebRTC 1–2 (01), WebRTC 3 (02), 1 công cụ.
  - Khử vang (`khu_vang`, `02_nen_toan_cuc`, `op = khu_vang`): WPE (`nara_wpe` 0.0.11) trên B có vang.
  - Công cụ **đã thấy**: ffmpeg `afftdn` (tham số đặt theo mức nền đo được), noisereduce 3.0.3 (dừng / không dừng), RNNoise (pyrnnoise 0.4.5), WebRTC NS. **Giữ kín** (`meta.giu_kin = true`, không dùng khi học): ffmpeg `anlmdn` (non-local means), ffmpeg `afwtdn` (wavelet) — chưa có trong mọi bộ khác.
- **Kiểm tác dụng thật (không lọc ngầm):** mỗi dòng `edits` có `nf_drop_db` (sàn nhiễu B − đầu ra, phân vị 10 khung 20 ms), `speech_drop_db`, `strength_ok` (`nf_drop_db ≥ 3`). Trung vị `nf_drop_db`: WebRTC 0 / 1 / 2 / 3 ≈ 6 / 12 / 17 / 20 dB (khớp thang quyết định 18); RNNoise ≈ 33; noisereduce ≈ 14 (kèm hạ tiếng nói ≈ 7); afftdn 1–34 tuỳ tệp; WPE ≈ 1 (khử vang không hạ sàn nhiễu). 10 biến thể `anlmdn` bị bỏ vì ffmpeg 9.0 sập ở mọi cường độ thử — ghi trong `meta.bien_the_bo_qua` của bản B.
- **Kiểm máy:** `python -m v6.data.kiem_bo data_labels/v6/p3nen/manifest.json --moi` → **ĐẠT** (4.113 bản ghi, không cảnh báo); `python -m v6.data.lockbox check …` → `ok: true`.
- **Nghe tay (mục 2.5 bước 6):** **chưa làm** — cần người nghe ≥ 20 tệp ngẫu nhiên, rải đều các ô, ghi tỉ lệ sai vào đây.
- **Chưa phủ trong bộ này:** tệp 1–10 phút, 2–4 người nói, hai kênh, tự ghi trên thiết bị (iPhone Voice Isolation, Zoom «Cao», Krisp), DeepFilterNet / Demucs, ứng dụng phổ thông.

## Số tệp / số người theo ô

| nhãn | kiểu | công cụ | mức NS | giữ kín | vi (tệp / người) | en (tệp / người) |
|---|---|---|---|---|---|---|
| 01 | nen_cuc_bo | webrtc | 1 |  | 92 / 74 | 98 / 98 |
| 01 | nen_cuc_bo | webrtc | 2 |  | 108 / 78 | 102 / 102 |
| 01 | nen_toan_cuc | webrtc | 0 |  | 200 / 105 | 200 / 200 |
| 01 | nen_toan_cuc | webrtc | 1 |  | 200 / 105 | 200 / 200 |
| 01 | nen_toan_cuc | webrtc | 2 |  | 200 / 105 | 200 / 200 |
| 01 | nguyen_ban_dk | - | - |  | 200 / 105 | 200 / 200 |
| 02 | khu_vang | wpe | - |  | 53 / 45 | 70 / 70 |
| 02 | nen_cuc_bo | afftdn | - |  | 35 / 32 | 40 / 40 |
| 02 | nen_cuc_bo | afwtdn | - | giu kin | 18 / 18 | 16 / 16 |
| 02 | nen_cuc_bo | anlmdn | - | giu kin | 23 / 23 | 20 / 20 |
| 02 | nen_cuc_bo | noisereduce | - |  | 81 / 67 | 88 / 88 |
| 02 | nen_cuc_bo | rnnoise | - |  | 43 / 38 | 33 / 33 |
| 02 | nen_cuc_bo | webrtc | 3 |  | 200 / 105 | 200 / 200 |
| 02 | nen_toan_cuc | afftdn | - |  | 84 / 64 | 82 / 82 |
| 02 | nen_toan_cuc | afwtdn | - | giu kin | 26 / 23 | 31 / 31 |
| 02 | nen_toan_cuc | anlmdn | - | giu kin | 29 / 27 | 16 / 16 |
| 02 | nen_toan_cuc | noisereduce | - |  | 158 / 88 | 176 / 149 |
| 02 | nen_toan_cuc | rnnoise | - |  | 100 / 72 | 91 / 91 |
| 02 | nen_toan_cuc | webrtc | 3 |  | 200 / 105 | 200 / 200 |

| trục | giá trị | vi | en |
|---|---|---|---|
| chuyen tiep | cung 5 ms | 212 | 226 |
| chuyen tiep | mem 60-120 ms | 212 | 228 |
| chuyen tiep | vua 20-40 ms | 294 | 275 |
| cuong do | 0.5 | 69 | 68 |
| cuong do | 0.75 | 122 | 119 |
| cuong do | 1.0 | 206 | 209 |
| on | khong_them | 24 | 25 |
| on | nen_khoang_lang_tep_khac_cung_fold | 87 | 83 |
| on | on_mau | 89 | 92 |
| snr | 10.0 | 35 | 36 |
| snr | 12.5 | 40 | 30 |
| snr | 15.0 | 37 | 32 |
| snr | 20.0 | 36 | 39 |
| snr | 25.0 | 28 | 38 |
| snr | khong | 24 | 25 |
| so doan/tep | 1 | 482 | 465 |
| so doan/tep | 2 | 118 | 132 |
| vang | co | 53 | 70 |
| vang | khong | 147 | 130 |
