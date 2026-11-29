# K1 trên p1_tunhien_v2 (tag 2611) · chỉ dev fold 0–2

265/265 tệp đã chạy · `vaudit.k1.check(extended=False, events=None)` (chưa kiểm ngôn ngữ / nói chồng) · thiếu `vaudit/cond_models.joblib` → SNR / nền / vang K1 **không tự kiểm** (not_impl)

| ca | đáp án | n | K1: nhận / cảnh báo / 04 | chấm | lý do 04 hay gặp | cảnh báo hay gặp |
|---|---|---|---|---|---|---|
| tunhien.en.1-10m | accept | 26 | 11 / 13 / 2 | cảnh báo thừa ×13, đúng ×11, chặn oan ×2 | 04 · “không phải ghi âm lời nói” ×1, 04 · “quá nhỏ” ×1 | nhiều người nói ×13 |
| tunhien.en.16-64s | accept | 29 | 20 / 7 / 2 | đúng ×20, cảnh báo thừa ×7, chặn oan ×2 | 04 · “quá nhỏ” ×2 | nhiều người nói ×7 |
| tunhien.en.3-16s | accept | 59 | 54 / 2 / 3 | đúng ×54, chặn oan ×3, cảnh báo thừa ×2 | 04 · “quá nhỏ” ×3 | nhiều người nói ×2 |
| tunhien.vi.1-10m | accept | 38 | 28 / 5 / 5 | đúng ×28, chặn oan ×5, cảnh báo thừa ×5 | 04 · “quá ít tiếng nói” ×3, 04 · “quá 4 người nói” ×1, 04 · “không phải ghi âm lời nói” ×1 | nhiều người nói ×6 |
| tunhien.vi.16-64s | accept | 40 | 30 / 5 / 5 | đúng ×30, chặn oan ×5, cảnh báo thừa ×5 | 04 · “quá ít tiếng nói” ×4, 04 · “băng hẹp” ×1 | nhiều người nói ×6 |
| tunhien.vi.3-16s | accept | 73 | 67 / 2 / 4 | đúng ×67, chặn oan ×4, cảnh báo thừa ×2 | 04 · “quá ít tiếng nói” ×3, 04 · “băng hẹp” ×1 | nhiều người nói ×2 |

**Chặn oan (tất cả):** 21/265 = 7.9 % (Wilson 95 %: 5.2–11.8 %) · đích ≤ 2 %

**Chặn oan (en):** 7/114 = 6.1 % (Wilson 95 %: 3.0–12.1 %) · đích ≤ 2 %

**Chặn oan (vi):** 14/151 = 9.3 % (Wilson 95 %: 5.6–15.0 %) · đích ≤ 2 %

Thời gian: trung bình 12.5 s / tệp (CPU), tổng 55 phút.

Chú giải: «trục chưa kiểm» = K1 không có mô hình cho trục này nên không chấm đúng / sai; «04 vì lý do khác» = K1 chặn tệp vì một dòng Constraint KHÁC trục đang thử (thường là chặn oan).
