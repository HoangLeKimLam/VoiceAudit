# BAO ssl_ft — TINH CHỈNH w2v-BERT 2.0 (LoRA) cho mối XOÁ (7b / 10x)

Agent `ssl_ft`, 16/11. Mã: `experts/P4/n1116/ssl_ft/ssl_ft.py`. Cache: `experts/P4/cache/n1116_ssl_ft/`. Backbone: `facebook/w2v-bert-2.0` (MIT, 580 M, đã có trong HF_HOME).

## 0. Thiết kế (chọn trước khi chạy)

- **Dữ liệu**: đúng bảng tâm `tam_hn.pkl` của `ssl_lon` (chỉ đọc): (a) 8 107 ứng viên `ung.pkl` + (b) 24 122 (mốc xoá thật + âm ngẫu nhiên) + (c) 26 099 âm khó (đỉnh chấm dày OOF của probe đóng băng, cách mốc sửa ≥ 1 s) = 58 328 tâm, dương 3 229. Fold = `it["fold"]`; mọi điểm báo là OOF (đầu fold f chỉ học trên fold ≠ f).
- **Đầu vào**: đoạn âm 3,015 s (48 240 mẫu = đúng 150 khung 20 ms) quanh tâm; tâm đặt ngẫu nhiên (cố định theo hàng, seed 0) trong [1, 2] s của đoạn. Đầu đọc cửa sổ ±25 khung (±0,5 s) quanh tâm — đúng đầu `ssl_lon.dau` (trộn tầng → LN → Linear 128 → 2 Conv1d → attention pool ‖ TB 5 khung giữa).
  - Lý do lấy ngữ cảnh 3 s chứ không phải đúng 1 s: conformer cần ngữ cảnh hai phía; probe đóng băng được so dùng ngữ cảnh CẢ tệp. Cửa sổ chấm vẫn là ±0,5 s.
  - Lý do tâm lệch ngẫu nhiên [1, 2] s: chấm dày dùng đoạn 3 s bước 1 s, mỗi khung lấy từ đoạn có tâm gần nhất → vị trí khung trong đoạn phân bố đều trên [1, 2] s, khớp đúng phân bố lúc học.
- **Tinh chỉnh**: **LoRA** r 16, α 32, dropout 0,1 trên linear_q/k/v/out + 2 FFN (intermediate/output) của **tầng 13–18**; tầng 1–12 đóng băng; tầng 19–24 không dùng (probe `ssl_lon` cũng chỉ dùng ≤ 18). Đầu đọc {12, 14, 16, 18}. 2,8 M tham số học + đầu.
  - Lý do LoRA thay vì mở hẳn N tầng: mở 6 tầng ≈ 140 M tham số + AdamW (≈ 2,2 GB trạng thái) trên ~1 900 dương vi → dễ quá khớp và vượt 5 GB; LoRA giữ backbone nguyên (B = 0 lúc đầu ⇒ khởi đầu đúng bằng đặc trưng đóng băng).
  - Lý do cắt ở tầng 12: tầng dưới đóng băng ⇒ hs[12] của mỗi đoạn tính MỘT lần (cache 17,9 GB), dùng chung cho 5 fold; mỗi bước học chỉ chạy 6 / 24 tầng.
- **Học**: BCE thường (như probe), AdamW (LoRA 3e-4, đầu 1e-3, trọng số tầng 2e-2), OneCycle 10 %, bs 32, 2 epoch, fp16 autocast + GradScaler, clip 1. 1 seed. Không chọn siêu tham số trên fold chấm (mọi số trên cố định trước).

## 1. Cổng — đặt TRƯỚC khi xem số (ghi 16/11, trước job học đầu tiên)

Đối chứng = probe đóng băng `oof_w2vbert_m` của `ssl_lon` (cùng bảng tâm (a), cùng âm: tệp thật, bỏ VSS ở vi), tính lại bằng mã của tôi (phải ra 0,905). Báo thêm `oof_w2vbert_hn` (probe đóng băng học có âm khó) nếu có, chỉ để tham khảo.

- **GA (chấm lại ứng viên)**: AUC (a) vi của bản tinh chỉnh ≥ AUC (a) vi đóng băng + 0,02 (tức ≥ 0,925).
- **GB (đề cử dày, chỗ đóng băng yếu)**: chấm dày tệp thật + tệp có mốc xoá, τ = phân vị 0,995 «higher» của max trên tệp thật (vi bỏ VSS), đúng `ssl_lon.bao_day`: tỉ lệ bắt mối vi của «hợp» max(ECDF H6, ECDF ft) ≥ H6 một mình + 0,02 (tức ≥ 0,308; đóng băng: hợp 0,281 < H6 0,288).
- **Bước 3** (ghép + `ghep_thu` + `tc.py` 3 seed) chạy nếu **GA qua**: thay thành viên w2b bằng bản tinh chỉnh trong bản sao `h6w2b.py`. Bản chính (đặt trước): **FTBE** = công thức W2BE (vi: z-TB của a2z, x1x, x1g, ft; en: z(ft) trên đỉnh cột 1 q06i8d). Bản phụ: **FTA** = công thức W2BA (vi: z-TB(H6) + z(ft); en như FTBE). So TR3 theo cổng BRIEF (7b vi TB ≥ +0,02, không seed nào giảm > 0,01; vu oan ≤ +1; 7a vi không giảm > 0,005; en báo riêng), báo thêm so W2B / W2BE / W2BA.
- Chỉ GB qua: báo, không làm bước 3 (đường ghép hiện chỉ chấm lại ứng viên; đường đề cử dày thuộc `de_cu_day`).
- Cả hai trượt: dừng.

## 2. Smoke (đo thật, job `9f_01` → `9f_03`)

| bước | VRAM torch đỉnh (allocated / reserved) | tốc độ | khai `# GPU:` |
|---|---|---|---|
| cache hs[12] (600 đoạn 3 s, fp16) | 1 107 / 1 146 MiB | 600 đoạn / 23 s → ước 58 328 đoạn ≈ 37 phút | 1 900 |
| học, bản 1 (tầng gốc fp32, không checkpointing, bs 32) | 4 671 / 5 288 MiB | ≈ 0,35 s / bước | — (bỏ) |
| **học, bản dùng** (tầng gốc fp16 đóng băng, LoRA + đầu fp32, gradient checkpointing từng tầng, bs 32) | **1 172 / 1 674 MiB** | 0,56 s / bước → 1 450 bước / epoch / fold ≈ 14 phút; 2 epoch ≈ 28 phút / fold | 2 400 |
| chấm dày (đoạn 3 s bước 1 s, 18 tầng fp16) | 1 107 / 1 296 MiB | RTF 0,029 (20 tệp dài nhất) | 2 000 |

Khai = reserved + ngữ cảnh CUDA ~400 + lề 300. Smoke 1 lỗi ở bước chấm dày (tham số LoRA còn trên CPU) — đã sửa; smoke 2 lỗi gõ (mất biến `W`) — đã sửa; smoke 3 chạy trọn.
Chuỗi job: `9f_10_cache` → `9f_11..15_hoc_f0..4` (mỗi fold 1 job, xích `# DEP`, checkpoint mỗi epoch) → `9f_16_day` (natvi / naten + vang p4_dieukien).

## 3. Trạng thái lúc bàn giao (16/11 ~13:40) — CHƯA có số học

- `9f_10_cache` xong: 58 328 đoạn, 8 986 tệp, 48,85 h đoạn, 2 292 s, VRAM 1 107 / 1 146 MiB; `f12.npy` 17,9 GB.
- `9f_11_hoc_f0` lần 1 bị tôi dừng (rc 143): đọc memmap ngẫu nhiên trên NAS chỉ ~1 MB/s (CPU 14 %, ~6 s/bước). Đã sửa thành nạp hết `f12.npy` vào RAM (58 s, RSS ~18 GB) → **0,27 s / bước**, ~10 phút / fold 2 epoch. Log lần 1: `log/9f_11_hoc_f0.lan1_memmap.log`.
- Đang chạy / chờ trong hàng đợi: `9f_11..15_hoc_f0..4` (xích `# DEP`) → `9f_16_day` (chấm dày natvi / naten + vang03/06/10 của p4_dieukien).
- Kiểm thước: `ssl_ft.py bao` với ft = `oof_w2vbert_m` tái lập đúng AUC (a) vi 0,905 / en 0,948 của `ssl_lon`. Probe đóng băng học có âm khó (`oof_w2vbert_hn`) cho AUC (a) vi 0,912 (chỉ để tham khảo; cổng so 0,905).
- Còn phải làm khi các job xong: `ssl_ft.py bao` (AUC + tỉ lệ bắt ở τ, GA / GB) → `ssl_ft.py bao_vang` (lát vang) → nếu GA qua: `h6ft.py` (bản sao `h6w2b.py`, thêm nguồn `ft`) cho FTBE (`--vi a2z,x1x,x1g,ft --en --enm ft --ra h6ftbe`) và FTA (`--them ft --en --enm ft --ra h6fta`) → `ghep_thu` 3 seed + `tc.py --thuoc cuoi` theo mẫu `98_ssl_bao_w2b.job`.
