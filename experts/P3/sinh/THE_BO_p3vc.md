# Thẻ bộ `p3vc` — chuyển giọng AI tiếng Anh và tiếng Việt (P3, 22/11/2026)

- **Ai làm / ngày:** P3 (Khôi), mã `experts/P3/sinh/sinh_vc.py` (seed 2), GPU RTX 5070. 584 bản ghi: en 300 (150 cặp), vi 284 (142 cặp, `--ngon-ngu vi --vi-dich vivos`).
- **Mô hình (công khai, coqui-tts 0.27.5):** FreeVC24, OpenVoice v2 (**đã thấy**); OpenVoice v1 (**giữ kín**, `meta.giu_kin`). Không dùng `knnvc` (để dành tập khoá). Vá lúc chạy trong script: `transformers.pytorch_utils.isin_mps_friendly = torch.isin` (coqui-tts 0.27.5 gọi hàm đã bỏ ở transformers 5.x); không sửa thư viện.
- **Chính sách nhái giọng (PHU_DU_LIEU mục 1.8):** người nguồn và người đích đều thuộc kho nghiên cứu en (VoxPopuli, EdAcc, AMI); người đích khác người nguồn, **cùng fold**, rõ danh tính (loại `voxp:None`); giọng tham chiếu = một bản ghi khác của người đích; mỗi người đích ≤ 2 % số tệp. `edits[].target_person` / `ref_person` / `ref_file`, `meta.target.person` ghi đủ để kiểm rò rỉ.
- **Nhãn:** `02_giong_toan_cuc` (cả tệp) / `02_giong_cuc_bo` (một đoạn: ghép đoạn đã chuyển giọng vào bản gốc, 1–2 đoạn, chuyển tiếp cứng / vừa / mềm), `op = doi_giong_ai`. 30 % thêm ồn 15–25 dB sau khi sửa.
- **Kiểm tác dụng thật:** `ti_le_do_dai` (độ dài ra / vào), `vc_ok` (lệch ≤ 3 % và không câm) → 100 % đạt. Chưa đo độ giống giọng người đích.
- **Tiếng Việt:** người nguồn = `vox` vi (71 tệp, mỗi tệp dùng 2 lần với 2 người đích khác nhau); người đích = kho nghiên cứu **VIVOS** (AILAB-VNUHCM, Hugging Face, CC BY-NC-SA 4.0 — kho nghiên cứu, dùng nội bộ theo quyết định 20; PHU_DU_LIEU mục 1.8 nêu VIVOS là kho được phép nhái), 65 người, 4 câu / người giải nén vào `.tmp_v6/nguon/vivos` làm giọng tham chiếu; người đích cùng fold người nguồn (`person = vivos:<mã>`), tối đa 4,9 % số tệp vi. Các bản sinh vi trước (chỉ `vox` làm người đích — không thể giữ ≤ 6 %) ở `_quarantine/p3vc_2211c_vi`; nhật ký `data_labels/v6/_quarantine/NHAT_KY.txt`.
- **Nghe tay:** chưa làm (cần người).

- **Kiểm máy (tự động, lúc tạo thẻ):** `kiem_bo --moi` → `=> DAT`; `lockbox check` → `{ "ok": true }`.

## Số tệp / số người theo ô

| nhãn | kiểu | công cụ | tham số | giữ kín | hai kênh | vi (tệp / người) | en (tệp / người) |
|---|---|---|---|---|---|---|---|
| 02 | giong_cuc_bo | freevc24 | - |  |  | 57 / 14 | 56 / 52 |
| 02 | giong_cuc_bo | openvoice_v1 | - | giu kin |  | 32 / 13 | 32 / 31 |
| 02 | giong_cuc_bo | openvoice_v2 | - |  |  | 53 / 15 | 62 / 58 |
| 02 | giong_toan_cuc | freevc24 | - |  |  | 60 / 15 | 59 / 54 |
| 02 | giong_toan_cuc | openvoice_v1 | - | giu kin |  | 21 / 9 | 33 / 31 |
| 02 | giong_toan_cuc | openvoice_v2 | - |  |  | 61 / 16 | 58 / 54 |
