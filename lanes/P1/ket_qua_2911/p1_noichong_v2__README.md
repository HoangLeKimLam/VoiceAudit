# Thẻ bộ `p1_noichong_v2`

- **Là gì:** bộ chọn cho hàng Nói chồng ≤ 10 % (hướng O1). Bộ thiết kế là `p1_k1bosung_v1` (FLEURS, cặp cùng giới).
- **Ngày dựng:** 2026-11-29 · **Ai làm:** Huấn (P1) duyệt 29/11 (NHAT_KY 2.49); mã do Claude Code (Claude Opus 5.5) viết.
- **Cách làm:** `experts/P1/coverage/bo_chon_2911.py nc build` (seed 2911): hai kênh khác nhau cùng ngôn ngữ, cùng mức RMS −23 dBFS, trộn như `bo_sung_hang.py`. Cặp theo F0 trung vị đo bằng librosa pyin: «F0 xa» (i, i + n/2) và «F0 gần» (liền nhau) trong từng ngôn ngữ.
- **Nguồn + giấy phép:** gốc `p1_tunhien_v1` fold dev (YouTube, Creative Commons Attribution; kênh không chuyên), bỏ 24 kênh đã dùng ở `k1axes/p1_v1`; mỗi kênh một tệp. Từng tệp: `provenance.jsonl`.
- **Nguồn nhãn:** tỉ lệ nói chồng là **số đo** trên từng nguồn trước khi trộn (`k1.speech_mask`, khác phương pháp với pyannote), `do_lai.noi_chong_pct_do`. Đo ≤ 7 % → không được cảnh báo · ≥ 15 % → phải cảnh báo · giữa → ca biên. ΔF0 ghi ở `tham_so`; **không gán nhãn giới tính**.
- **Cờ:** mọi bản ghi `ngoai_pham_vi` (chỉ thử K1).
- **Hạn chế:** lời nói tự nhiên nhưng hai người không thật sự hội thoại (trộn nhân tạo); nền hai bản ghi cộng lại; mỗi nguồn là đoạn giữa ≤ 12 s của gốc (`_nguon/`; gốc dài 8–560 s); chưa nghe tay.
- **Đã kiểm (29/11):**
  - `bo_chon_2911.py nc kiem` (= `bo_sung_hang.kiem`) ĐẠT: 120 tệp, 0 lỗi. Tệp khớp phép trộn ghi trong provenance; tỉ lệ chồng đo lại 0,0 / 4,8–5,1 / 19,8–20,1 / 39,8–40,3 %; không ca biên.
  - `kiem_bo --moi` ĐẠT (120); `kiem_bo --tat-ca` ĐẠT; `lockbox check` ok.
  - ΔF0 (Hz, min / trung vị / max): «F0 xa» vi 46 / 71 / 144, en 27 / 65 / 79; «F0 gần» vi 1 / 7 / 38, en 1 / 6 / 14.

| ca | đáp án | số tệp |
|---|---|---|
| noichong.0pct_f0gan | accept | 15 |
| noichong.0pct_f0xa | accept | 15 |
| noichong.20pct_f0gan | canh_bao | 15 |
| noichong.20pct_f0xa | canh_bao | 15 |
| noichong.40pct_f0gan | canh_bao | 15 |
| noichong.40pct_f0xa | canh_bao | 15 |
| noichong.5pct_f0gan | accept | 15 |
| noichong.5pct_f0xa | accept | 15 |
