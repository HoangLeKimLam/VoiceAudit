# E3 bước 1 — cổng cho FT-3r: probe XLS-R đóng băng (L9 / L12) với đối chứng khớp năng lượng + độ dài ngừng

scale → PCA 32 → logistic C 0,05; GroupKFold 5 theo người nói; AUC kèm CI 95 % bootstrap 1 000 lần. Âm: tệp thật nguyen_ban natvi / naten không VSS, cùng NGUỒN (meta.source), cùng bin log-độ dài ngừng (0 = không ở chỗ lặng) và |Δ dB| ≤ 1,5. Cột «mức + độ dài» = logistic chỉ trên (độ dài ngừng, dB) — phải ≈ 0,5 nếu khớp đúng.

| bộ dương | n dương | n âm khớp | mức + độ dài | L9 AUC [CI] | L12 AUC [CI] | đạt (≥ 0,85, cận dưới ≥ 0,78, n ≥ 100) |
|---|---|---|---|---|---|---|
| xk | 145 | 145 | 0.42 | 0.879 [0.84, 0.92] | 0.892 [0.85, 0.93] | ĐẠT |
| cl_xoa | 103 | 103 | 0.39 | 0.888 [0.83, 0.93] | 0.857 [0.80, 0.91] | ĐẠT |
| cl_ghep | 198 | 198 | 0.44 | 0.934 [0.91, 0.96] | 0.940 [0.92, 0.96] | ĐẠT |

**Kết luận cổng:** 3/3 bộ đạt → **QUA — đề xuất P0 chạy FT-3r (bước 3); bước 2 (loss đuôi trên L12 đóng băng) CHƯA chạy, cần phiên sau**.

Lệch giao thức: bộ «own» của h01 không còn trên đĩa → thay bằng mối ghép cắt giữa lặng (`cl_ghep`). Probe h08 gốc (không khớp độ dài ngừng) cho 0,90–0,96 trên xk.
