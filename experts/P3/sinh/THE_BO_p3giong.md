# Thẻ bộ `p3giong` — đổi giọng bằng dịch cao độ trên ghi âm thật (P3, 22/11/2026)

- **Ai làm / ngày:** P3 (Khôi), mã `experts/P3/sinh/sinh_doi_giong.py` (seed 1), 200 bản gốc mỗi ngôn ngữ, 2.000 bản ghi, 573 MB.
- **Nguồn:** tệp thật gốc natvi / naten có `.wav` (như `p3nen`, bỏ bản sao trùng byte), giữ `person` / `speaker` / `source` / `host_file` → cùng fold. Không nhái giọng (dịch cao độ trên chính giọng người nói).
- **Cách gán nhãn:** tệp tự sửa bằng mã (PHU_DU_LIEU mục 2.2 loại 1); `edits` ghi công cụ, tham số, `f0_shift_st`, mốc đoạn. Dịch **< 2 nửa cung** (1 / 1,5) ghi trong `edits_khong_tinh` → 01 (không phải thao tác, `lanes/P3/DU_LIEU.md` mục 2). Đổi tốc độ 5–12 % (`asetrate`, đổi cả nhịp lẫn cao độ) → 01 (PHU_DU_LIEU mục 5); 13–20 % → `tam_loai` (tài liệu chưa chốt nhãn), không dùng để học.
- **Công cụ đã thấy:** ffmpeg `rubberband` (formant giữ / đổi), `pedalboard` 0.9.25 PitchShift, PSOLA (`praat-parselmouth` 0.4.7), Signalsmith (`python-stretch` 0.3.1), WORLD (`pyworld` 0.3.5, chạy `.venv` Python 3.13). **Giữ kín** (`meta.giu_kin`): ffmpeg `asetrate + atempo`, phase vocoder tự viết (scipy).
- **Một đoạn:** 1–2 đoạn 0,4–8 s, chuyển tiếp cứng / vừa (biên ở khoảng lặng) / mềm. **Điều kiện sau khi sửa:** 35 % thêm ồn 15–25 dB, 15 % thêm vang 0,3–0,8 s (`meta.dieu_kien`).
- **Kiểm tác dụng thật:** `f0_do_st` = độ dịch đo bằng YIN trên vùng sửa; `shift_ok` = |đo − đặt| ≤ 0,5 nửa cung → 1.665 / 1.742 thao tác đạt (96 %), không lọc ngầm.
- **Sửa sau khi sinh:** thêm `host_file` / `cluster` / `recording` từ bản gốc vào manifest (bản trước: `manifest_truoc_va_host_2211.json`) để hệ thống tính đúng nhóm chống rò rỉ — trước đó `lockbox` báo nhầm 5 bản ghi người `voxp:None`.
- **Nghe tay:** chưa làm (cần người).

- **Kiểm máy (tự động, lúc tạo thẻ):** `kiem_bo --moi` → `=> DAT`; `lockbox check` → `{ "ok": true }`.

## Số tệp / số người theo ô

| nhãn | kiểu | công cụ | tham số | giữ kín | hai kênh | vi (tệp / người) | en (tệp / người) |
|---|---|---|---|---|---|---|---|
| 01 | doi_toc_do | ffmpeg asetrate | toc do <=12 % |  |  | 128 / 78 | 135 / 135 |
| 01 | giong_cuc_bo | pedalboard | 1 nc |  |  | 5 / 5 | 10 / 10 |
| 01 | giong_cuc_bo | pedalboard | 1.5 nc |  |  | 4 / 4 | 3 / 3 |
| 01 | giong_cuc_bo | psola | 1 nc |  |  | 3 / 3 | 7 / 7 |
| 01 | giong_cuc_bo | psola | 1.5 nc |  |  | 6 / 6 | 6 / 6 |
| 01 | giong_cuc_bo | rubberband | 1 nc |  |  | 6 / 6 | 2 / 2 |
| 01 | giong_cuc_bo | rubberband | 1.5 nc |  |  | 3 / 3 | 5 / 5 |
| 01 | giong_cuc_bo | signalsmith | 1 nc |  |  | 5 / 5 | 5 / 5 |
| 01 | giong_cuc_bo | signalsmith | 1.5 nc |  |  | 6 / 6 | 6 / 6 |
| 01 | giong_cuc_bo | world | 1 nc |  |  | 5 / 5 | 3 / 3 |
| 01 | giong_cuc_bo | world | 1.5 nc |  |  | 3 / 3 | 3 / 3 |
| 01 | giong_toan_cuc | pedalboard | 1 nc |  |  | 2 / 2 | 2 / 2 |
| 01 | giong_toan_cuc | pedalboard | 1.5 nc |  |  | 5 / 5 | 7 / 7 |
| 01 | giong_toan_cuc | psola | 1 nc |  |  | 6 / 6 | 8 / 8 |
| 01 | giong_toan_cuc | psola | 1.5 nc |  |  | 4 / 4 | 1 / 1 |
| 01 | giong_toan_cuc | rubberband | 1 nc |  |  | 3 / 3 | 6 / 6 |
| 01 | giong_toan_cuc | rubberband | 1.5 nc |  |  | 6 / 6 | 10 / 10 |
| 01 | giong_toan_cuc | signalsmith | 1 nc |  |  | 8 / 8 | 1 / 1 |
| 01 | giong_toan_cuc | signalsmith | 1.5 nc |  |  | 5 / 5 | 6 / 6 |
| 01 | giong_toan_cuc | world | 1 nc |  |  | 5 / 5 | 6 / 6 |
| 01 | giong_toan_cuc | world | 1.5 nc |  |  | 6 / 6 | 6 / 6 |
| 02 | giong_cuc_bo | asetrate | 2 nc | giu kin |  | 3 / 3 | 9 / 9 |
| 02 | giong_cuc_bo | asetrate | 2.5 nc | giu kin |  | 6 / 6 | 6 / 6 |
| 02 | giong_cuc_bo | asetrate | 3 nc | giu kin |  | 7 / 7 | 4 / 4 |
| 02 | giong_cuc_bo | asetrate | 4 nc | giu kin |  | 6 / 6 | 2 / 2 |
| 02 | giong_cuc_bo | pedalboard | 2 nc |  |  | 27 / 24 | 7 / 7 |
| 02 | giong_cuc_bo | pedalboard | 2.5 nc |  |  | 21 / 21 | 10 / 9 |
| 02 | giong_cuc_bo | pedalboard | 3 nc |  |  | 16 / 13 | 19 / 19 |
| 02 | giong_cuc_bo | pedalboard | 4 nc |  |  | 14 / 14 | 14 / 12 |
| 02 | giong_cuc_bo | psola | 2 nc |  |  | 17 / 16 | 25 / 24 |
| 02 | giong_cuc_bo | psola | 2.5 nc |  |  | 16 / 15 | 11 / 11 |
| 02 | giong_cuc_bo | psola | 3 nc |  |  | 16 / 16 | 13 / 13 |
| 02 | giong_cuc_bo | psola | 4 nc |  |  | 14 / 12 | 14 / 13 |
| 02 | giong_cuc_bo | pv | 2 nc | giu kin |  | 4 / 4 | 5 / 5 |
| 02 | giong_cuc_bo | pv | 2.5 nc | giu kin |  | 9 / 9 | 4 / 4 |
| 02 | giong_cuc_bo | pv | 3 nc | giu kin |  | 4 / 4 | 5 / 5 |
| 02 | giong_cuc_bo | pv | 4 nc | giu kin |  | 4 / 4 | 2 / 2 |
| 02 | giong_cuc_bo | rubberband | 2 nc |  |  | 15 / 15 | 22 / 22 |
| 02 | giong_cuc_bo | rubberband | 2.5 nc |  |  | 10 / 10 | 13 / 13 |
| 02 | giong_cuc_bo | rubberband | 3 nc |  |  | 23 / 22 | 20 / 17 |
| 02 | giong_cuc_bo | rubberband | 4 nc |  |  | 11 / 11 | 17 / 16 |
| 02 | giong_cuc_bo | signalsmith | 2 nc |  |  | 7 / 7 | 20 / 19 |
| 02 | giong_cuc_bo | signalsmith | 2.5 nc |  |  | 9 / 9 | 17 / 15 |
| 02 | giong_cuc_bo | signalsmith | 3 nc |  |  | 17 / 16 | 10 / 10 |
| 02 | giong_cuc_bo | signalsmith | 4 nc |  |  | 15 / 14 | 13 / 13 |
| 02 | giong_cuc_bo | world | 2 nc |  |  | 20 / 19 | 20 / 20 |
| 02 | giong_cuc_bo | world | 2.5 nc |  |  | 15 / 13 | 26 / 24 |
| 02 | giong_cuc_bo | world | 3 nc |  |  | 9 / 9 | 13 / 13 |
| 02 | giong_cuc_bo | world | 4 nc |  |  | 19 / 16 | 9 / 9 |
| 02 | giong_toan_cuc | asetrate | 2 nc | giu kin |  | 5 / 5 | 6 / 6 |
| 02 | giong_toan_cuc | asetrate | 2.5 nc | giu kin |  | 3 / 3 | 3 / 3 |
| 02 | giong_toan_cuc | asetrate | 3 nc | giu kin |  | 9 / 9 | 4 / 4 |
| 02 | giong_toan_cuc | asetrate | 4 nc | giu kin |  | 5 / 5 | 9 / 9 |
| 02 | giong_toan_cuc | pedalboard | 2 nc |  |  | 14 / 13 | 15 / 15 |
| 02 | giong_toan_cuc | pedalboard | 2.5 nc |  |  | 17 / 17 | 9 / 9 |
| 02 | giong_toan_cuc | pedalboard | 3 nc |  |  | 20 / 19 | 10 / 10 |
| 02 | giong_toan_cuc | pedalboard | 4 nc |  |  | 21 / 21 | 15 / 15 |
| 02 | giong_toan_cuc | psola | 2 nc |  |  | 13 / 13 | 17 / 17 |
| 02 | giong_toan_cuc | psola | 2.5 nc |  |  | 15 / 15 | 18 / 17 |
| 02 | giong_toan_cuc | psola | 3 nc |  |  | 11 / 11 | 10 / 10 |
| 02 | giong_toan_cuc | psola | 4 nc |  |  | 18 / 18 | 17 / 17 |
| 02 | giong_toan_cuc | pv | 2 nc | giu kin |  | 5 / 5 | 5 / 5 |
| 02 | giong_toan_cuc | pv | 2.5 nc | giu kin |  | 3 / 3 | 2 / 2 |
| 02 | giong_toan_cuc | pv | 3 nc | giu kin |  | 4 / 4 | 5 / 5 |
| 02 | giong_toan_cuc | pv | 4 nc | giu kin |  | 6 / 6 | 5 / 5 |
| 02 | giong_toan_cuc | rubberband | 2 nc |  |  | 12 / 10 | 10 / 10 |
| 02 | giong_toan_cuc | rubberband | 2.5 nc |  |  | 21 / 20 | 19 / 19 |
| 02 | giong_toan_cuc | rubberband | 3 nc |  |  | 18 / 18 | 16 / 16 |
| 02 | giong_toan_cuc | rubberband | 4 nc |  |  | 16 / 14 | 18 / 18 |
| 02 | giong_toan_cuc | signalsmith | 2 nc |  |  | 11 / 10 | 18 / 17 |
| 02 | giong_toan_cuc | signalsmith | 2.5 nc |  |  | 13 / 12 | 18 / 17 |
| 02 | giong_toan_cuc | signalsmith | 3 nc |  |  | 18 / 17 | 20 / 20 |
| 02 | giong_toan_cuc | signalsmith | 4 nc |  |  | 16 / 16 | 14 / 14 |
| 02 | giong_toan_cuc | world | 2 nc |  |  | 12 / 11 | 19 / 19 |
| 02 | giong_toan_cuc | world | 2.5 nc |  |  | 14 / 13 | 18 / 18 |
| 02 | giong_toan_cuc | world | 3 nc |  |  | 11 / 11 | 16 / 16 |
| 02 | giong_toan_cuc | world | 4 nc |  |  | 19 / 18 | 11 / 11 |
| tam_loai | doi_toc_do | ffmpeg asetrate | toc do >12 % |  |  | 72 / 57 | 65 / 65 |
