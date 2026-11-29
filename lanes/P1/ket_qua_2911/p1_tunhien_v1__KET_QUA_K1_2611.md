# K1 trên p1_tunhien_v1 (tag 2611)

1415/1415 tệp đã chạy · `vaudit.k1.check(extended=False, events=None)` (chưa kiểm ngôn ngữ / nói chồng) · thiếu `vaudit/cond_models.joblib` → SNR / nền / vang K1 **không tự kiểm** (not_impl)

| ca | đáp án | n | K1: nhận / cảnh báo / 04 | chấm | lý do 04 hay gặp | cảnh báo hay gặp |
|---|---|---|---|---|---|---|
| tunhien.en.1-10m | accept | 103 | 50 / 51 / 2 | cảnh báo thừa ×51, đúng ×50, chặn oan ×2 | 04 · “quá nhỏ” ×2 | nhiều người nói ×51 |
| tunhien.en.16-64s | accept | 113 | 89 / 21 / 3 | đúng ×89, cảnh báo thừa ×21, chặn oan ×3 | 04 · “quá nhỏ” ×2, 04 · “băng hẹp” ×1 | nhiều người nói ×21 |
| tunhien.en.3-16s | accept | 234 | 221 / 6 / 7 | đúng ×221, chặn oan ×7, cảnh báo thừa ×6 | 04 · “quá nhỏ” ×4, 04 · “quá ít tiếng nói” ×2, 04 · “băng hẹp” ×1 | nhiều người nói ×6 |
| tunhien.en.nhac_nen | khong_chac | 27 | 25 / 2 / 0 | không chấm (K1: accept) ×25, không chấm (K1: canh_bao) ×2 | — | nhiều người nói ×2 |
| tunhien.vi.1-10m | accept | 189 | 131 / 52 / 6 | đúng ×131, cảnh báo thừa ×52, chặn oan ×6 | 04 · “quá ít tiếng nói” ×4, 04 · “quá 4 người nói” ×1, 04 · “băng hẹp” ×1 | nhiều người nói ×51, cắt đỉnh ×2 |
| tunhien.vi.16-64s | accept | 251 | 192 / 50 / 9 | đúng ×192, cảnh báo thừa ×50, chặn oan ×9 | 04 · “quá ít tiếng nói” ×6, 04 · “cắt đỉnh nặng” ×2, 04 · “băng hẹp” ×1 | nhiều người nói ×50 |
| tunhien.vi.3-16s | accept | 478 | 430 / 27 / 21 | đúng ×430, cảnh báo thừa ×27, chặn oan ×21 | 04 · “quá ít tiếng nói” ×14, 04 · “cắt đỉnh nặng” ×3, 04 · “quá nhỏ” ×2 | nhiều người nói ×25, cắt đỉnh ×2 |
| tunhien.vi.nhac_nen | khong_chac | 20 | 16 / 2 / 2 | không chấm (K1: accept) ×16, không chấm (K1: canh_bao) ×2, không chấm (K1: 04) ×2 | 04 · “quá ít tiếng nói” ×2, 04 · “cắt đỉnh nặng” ×1 | nhiều người nói ×2 |

**Chặn oan (tất cả):** 48/1368 = 3.5 % (Wilson 95 %: 2.7–4.6 %) · đích ≤ 2 %

**Chặn oan (en):** 12/450 = 2.7 % (Wilson 95 %: 1.5–4.6 %) · đích ≤ 2 %

**Chặn oan (vi):** 36/918 = 3.9 % (Wilson 95 %: 2.8–5.4 %) · đích ≤ 2 %

Thời gian: trung bình 5.9 s / tệp (CPU), tổng 140 phút.

Chú giải: «trục chưa kiểm» = K1 không có mô hình cho trục này nên không chấm đúng / sai; «04 vì lý do khác» = K1 chặn tệp vì một dòng Constraint KHÁC trục đang thử (thường là chặn oan).
