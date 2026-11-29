# Tách người trên DataHive — 6 cuộc (bỏ tập khoá), 200 s đầu / cuộc; nhãn thật từ 2 kênh stereo

Đúng người = tỉ lệ khung 1 người thật gán đúng người (ánh xạ nhãn → kênh theo trùng lặp lớn nhất). DER khung = (sót + thừa + nhầm) / thời lượng lời thật, không vùng dung sai.

| bộ | đúng người (toàn đoạn) | DER (toàn đoạn) | đúng người (cửa sổ 25 s) | số nhãn TB / cuộc | nói chồng ước (thật TB) |
|---|---|---|---|---|---|
| ecapa | **0.758** | 0.491 | 0.805 | 3.2 | 0.049 (0.108) |
| sf2 | **0.823** | 0.282 | 0.823 | 2.2 | 0.028 (0.108) |
| sf1 | **0.801** | 0.277 | 0.801 | 2.2 | 0.027 (0.108) |
| dz | **0.818** | 0.257 | 0.819 | 2.7 | 0.033 (0.108) |
| dz2 | **0.816** | 0.258 | 0.817 | 2.8 | 0.032 (0.108) |
| pyc1 | **0.731** | 0.397 | 0.760 | 2.3 | 0.031 (0.108) |
| py31 | **0.677** | 0.484 | 0.729 | 2.0 | 0.031 (0.108) |
| 3d | **0.878** | 0.479 | 0.885 | 2.5 | 0.000 (0.108) |
| 3dov | **0.850** | 0.508 | 0.860 | 2.5 | 0.020 (0.108) |

Bản: ecapa = cách đang dùng (gom cụm ECAPA, bộ cào hội thoại); sf2 / sf1 = NVIDIA Sortformer streaming v2 / v1 (NeMo); dz / dz2 = DiariZen WavLM-large s80 md v1 / v2 (BUT, trọng số CC BY-NC 4.0); pyc1 / py31 = pyannote community-1 / 3.1; 3d / 3dov = 3D-Speaker (CAM++, Apache-2.0) không / có phát hiện nói chồng; MOSS (cửa sổ 25 s) = 0,702 (KQ_w25.md).
Tốc độ (6 × 200 s, GPU): sf1 7 s, sf2 24 s, py31 22 s, pyc1 29 s, dz 65 s; VRAM ≤ 2 GB mọi bản. Môi trường riêng ở VoiceAudit_dl/models_ngoai/diar/{v3d,vdz,vnemo,vpy} (không đụng .venv).
Lưu ý: DataHive là cuộc gọi điện thoại; 6 cuộc × 200 s là mẫu nhỏ — chênh ≤ 0,02 coi như hoà. Mọi bản đều ước nói chồng thấp xa thật (≤ 0,033 vs 0,108).
