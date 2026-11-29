# Thẻ bộ `p1_b4chon_v1`

- **Là gì:** bộ chọn cho hàng Dải tần ≥ 6 kHz (ứng viên B4): băng hẹp thật (G.711 / AMR-NB nâng 16 kHz, ± ồn trắng) trên gốc có mẫu chạm toàn thang, cùng 2 ca đối chứng chặn oan. Bộ thiết kế của B4 là `k1axes/p1_v1`.
- **Ngày dựng:** 2026-11-29 · **Ai làm:** Huấn (P1) duyệt 29/11 (NHAT_KY 2.49); mã do Claude Code (Claude Opus 5.5) viết.
- **Cách làm:** `experts/P1/coverage/bo_chon_2911.py b4 build` (seed 2911) gọi `v6.coverage.k1_axes.build` với 7 ca của `k1_axes_edge`. Gốc đã có mẫu |x| ≥ 0,999 giữ nguyên (`dinh_tu_nhien`), gốc khác chuẩn hoá đỉnh về đúng 1,0 (`_nguon/`, `dinh_chuan_hoa`).
- **Nguồn + giấy phép:** gốc `p1_tunhien_v1` fold dev (YouTube, Creative Commons Attribution; kênh không chuyên), bỏ 24 kênh đã dùng ở `k1axes/p1_v1`; mỗi kênh một tệp. Từng tệp: `provenance.jsonl`.
- **Nguồn nhãn:** đáp án theo cách dựng (G.711 / AMR-NB → luôn 04 «băng hẹp»; đối chứng: `rong_on` nhận, `bangtan_7k` theo `band_ratio_db` đo độc lập). Kiểm độc lập: `_kiem/do_doc_lap.jsonl` (`k1_axes.band_ratio_db` 6–7 / 1–3 kHz, xác nhận khi < −58 dB; mức ồn đo; số mẫu chạm toàn thang). Gốc dùng 20 s đầu (`CUT_S`).
- **Cờ:** mọi bản ghi `ngoai_pham_vi` (chỉ thử K1).
- **Hạn chế:** chạm toàn thang phần lớn do chuẩn hoá đỉnh (một bước xử lý hay gặp), không phải tự nhiên; ồn trắng phẳng, không phải ồn thật; chưa nghe tay.
- **Đã kiểm (29/11):**
  - `kiem_bo --moi` ĐẠT (210 bản ghi); `kiem_bo --tat-ca` ĐẠT; `lockbox check` ok.
  - `bo_chon_2911.py b4 kiem` → `_kiem/do_doc_lap.jsonl`:
    - mức ồn đo khớp mức ghi ở mọi ca có ồn;
    - **14 cờ** `band_ratio_db` ≥ −58 dB ở tệp G.711 / AMR-NB không ồn; **cả 14** đều có mẫu chạm toàn thang, còn 39/39 tệp không có mẫu như vậy đều đạt. Năng lượng 6–7 kHz là do mẫu cắt, không phải lời thật (tín hiệu đã qua 8 kHz).
  - Nhãn giữ nguyên. Báo hai cách đếm: (A) theo cách dựng; (B) bỏ gốc bị cờ (NHAT_KY 2.49).
  - Sau codec, chỉ 10/30 (G.711) và 11/30 (AMR-NB) tệp không ồn còn mẫu chạm toàn thang.
  - Chưa nghe tay.

| ca | đáp án | số tệp |
|---|---|---|
| _goc | – | 30 |
| tinhieu.amrnb_len_16k | 04 «băng hẹp» | 30 |
| tinhieu.amrnb_on_-60dBFS | 04 «băng hẹp» | 30 |
| tinhieu.bangtan_7k | bw | 30 |
| tinhieu.g711_len_16k | 04 «băng hẹp» | 30 |
| tinhieu.g711_on_-60dBFS | 04 «băng hẹp» | 30 |
| tinhieu.g711_on_-80dBFS | 04 «băng hẹp» | 30 |
| tinhieu.rong_on_-60dBFS | accept | 30 |
