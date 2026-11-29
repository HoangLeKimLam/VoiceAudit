# Thẻ bộ `p1_loai_v1`

- **Là gì:** bộ chọn dữ liệu sạch (100 % nhãn từ nguồn, KHÔNG dùng `loai_tay`) cho **Hàng 16 (Loại âm thanh)** — phủ nhạc có hát, hát không nhạc đệm, nhạc không lời, sách nói, phát thanh/phát biểu và đối chứng lời nói tự nhiên `vi` / `en`.
- **Ngày dựng:** 2026-11-29 · **Ai làm:** Huấn (P1) duyệt 29/11; mã `experts/P1/coverage/dung_bo_loai_16.py` (Antigravity).
- **Nguồn + giấy phép:** VocalSet `excerpts` (CC BY 4.0, 20 ca sĩ); MUSAN `music` / `speech/librivox` / `speech/us-gov` (CC BY / Public Domain, tách hoàn toàn khỏi `p1_k1bosung_v1`); `p1_tunhien_v2` fold dev (`fold < 3`, YouTube CC BY, tách khỏi `p1_tunhien_v1`). Chi tiết từng tệp: `provenance.jsonl`.
- **Cách làm:** cắt đoạn giữa tối đa 20 s, chuẩn hoá WAV 16 kHz mono −23 dBFS.
- **Nguồn nhãn:** từ siêu dữ liệu nguồn gốc (`VocalSet` excerpts = hát; `MUSAN ANNOTATIONS` vocals Y/N; `librivox` = sách nói PD; `us-gov` = phát thanh/phát biểu PD; `p1_tunhien_v2` dev K1-OK = lời nói tự nhiên).
- **Cờ:** mọi bản ghi gắn `ngoai_pham_vi` (chỉ thử K1, không học/chấm pipeline).
- **Hạn chế:** chưa có podcast / sách nói **tiếng Việt** sạch giấy phép (chỉ có tiếng Anh từ MUSAN/VocalSet; muốn mở rộng tiếng Việt cần duyệt tải `VietAI/Bud500` Apache-2.0 hoặc nguồn CC BY riêng). Ô `sach_noi_en` / `phat_thanh_en` hiện AST bỏ sót gần như 100 % — dùng để thử L1 / AT-MLP.
- **Đã kiểm:** chạy `dung_bo_loai_16.py kiem`, `v6.data.kiem_bo --moi`, `v6.data.lockbox check`.

| ca | đáp án | số tệp |
|---|---|---|
| loai.doi_chung_en | accept (–) | 25 |
| loai.doi_chung_vi | accept (–) | 30 |
| loai.hat_khong_nhac | 04 (không phải ghi âm lời nói) | 40 |
| loai.nhac_co_hat | 04 (không phải ghi âm lời nói) | 40 |
| loai.nhac_khong_loi | 04 (không phải ghi âm lời nói) | 30 |
| loai.phat_thanh_en | 04 (không phải ghi âm lời nói) | 30 |
| loai.sach_noi_en | 04 (không phải ghi âm lời nói) | 30 |
