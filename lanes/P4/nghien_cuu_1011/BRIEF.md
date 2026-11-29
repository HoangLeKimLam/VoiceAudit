# Brief chung đợt 10 hướng P4 — 10/11/2026 22:00: nghiên cứu + VIẾT MÃ + XẾP JOB cho các chỉ tiêu chưa đạt

Đọc hết tệp này trước khi làm. Gốc kho: `/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm` (mọi đường dẫn dưới đây tính từ đây).

Tài liệu nền, theo thứ tự đọc:
1. `lanes/P4/nghien_cuu_0911/BRIEF.md` — bài toán, dữ liệu, công cụ, thước đo. **Vẫn đúng, trừ §2–§3, đã được thay bằng §1 dưới đây.**
2. `lanes/P4/NGHIEN_CUU_0911.md` — đợt 10 hướng trước.
3. `CONTEXT.md` — khối trạng thái đầu tệp, rồi các mục **#92–#120** (10/11).
4. `lanes/P4/MOC_TRUNG_GIAN.md`.
5. `lanes/P4/CLAUDE.md`.

**Mục tiêu: NÂNG ĐIỂM trên thước hiện hành.** Không đề xuất hạ chỉ tiêu.

Khác đợt trước: lần này agent **viết mã và xếp job vào hàng đợi chung** (§4) để chạy thật trên GPU. Agent **không** tự chạy job nặng.

## 1. Trạng thái 10/11 (thay §2–§3 của brief 09/11)

**Bản NỘP ĐƯỢC tốt nhất: `vft4v`** (OOF `experts/P4/oof/vft4v.pkl`).
- Cấu trúc: fuse1 dùng **FT-4v** thay FT-2 → verify_v1 (`cham_bo_moi.py --p6-tron ft4v`).
- FT-4v là chưng cất: thầy ft3d nghe khô → trò LoRA r16 12 tầng nghe vang `rir_bank_day` (`experts/P4/ft4.py`). RTF +0.
- Seed 1 (`vft4vs1`) lặp lại 7a vi.

Số tại kênh 03 0,4 %:

| chỉ tiêu | đích | vft4v (seed 0 / seed 1) | ghi chú |
|---|---|---|---|
| 7a ghép vi (b) | ≥ 0,80 | **0,698 / 0,698** | fcombo 0,622 |
| 7a ghép en (b1) | ≥ 0,80 | 0,853 / 0,836 ✅ | |
| 7b xoá vi (b) | ≥ 0,65 | 0,347 / 0,285 | fcombo 0,364 |
| 7b xoá en (b1) | ≥ 0,65 | 0,368 / 0,455 | soup ft4v+ft4w 0,465; S1-en 0,434 (thiên lệch chọn) |
| vu oan vi (b) / en thô / en đã xử lý | xem MOC | 6/570 · 0/53 · 8/607 | |
| Req 10 mốc ≤ 500 ms ghép vi / en (A1) | ≥ 0,78 | 0,514 / 0,732 | `experts/P4/dem/` A1 (#10x) |
| Req 11 IoU (A1 không FT) | ≥ 0,80 | 0,830 / 0,860 ✅ | |
| T4.5 vang03 (× gốc) vi / en | ≥ 0,6 | ×0,16–0,21 / ×0,27–0,43; vang06/10 ≈ 0 | `FT4V.md`, `FT4VS1.md` |
| T4.5 chồng tiếng | ≥ 0,6 | ×0,00–0,13 | |
| T4.5 kênh Zalo / gọi / VoLTE | ≥ 0,6 | vi ×0,33–0,49, en xoá ×0,30–0,53 | ồn 10 dB, nén opus/mp3, amrwb: đạt |
| T4.6 tệp dài, T4.7 sửa tay | ≥ 0,6 | xem `TEP_DAI_*.md`; sửa tay 0,16 / 0,43 (verify_v1) | sửa tay `p4_suatay_claude` CHỈ BÁO |

Bằng chứng mới nhất (#121): probe whisper-small L4 cửa sổ ±0,6 s quanh khớp **xoá** vi vượt XLS-R +0,09 AUC (z ≈ 3,1–3,6). Lặp lại h03b ở khớp ghép (+0,052). en: không lãi.
- Mã: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h05x/h05x.py`; h03b ở `.../nc0911/h03b/`.
- RTF L4 cand_W06: 0,035 cpu-s/s với tệp 10 s.

## 2. Đang chạy — KHÔNG làm trùng, KHÔNG đụng
- **S4 `ft4v2`:** FT-4v nhiều thầy, `--thay ft4v,ft4w`; fold 4 đang học. Chấm qua job `05_ft4v2_cham` → `FT4V2.md` (~23:15).
- **S6 `ft4vsp`:** soup 2 seed ft4v+ft4vs1 (`run_ssoup_all.sh`) → `FT4VSP.md` (~00:15).

## 3. Đã đóng 10/11 (cộng thêm danh sách đóng §4 của brief 09/11)
- **S1 hiệu chuẩn theo tầng meta K1:** vi hỏng do μ quá phân tán; en +0,07 7b nhưng thiên lệch chọn (#111, #114).
- **S3 verify học thêm ứng viên bản vang** (`p4_hoc_vangsau`): null (#117).
- **vfd4:** 2 chồng, không hơn.
- **FT-4w đứng riêng:** kém FT-4v.
- **Khử vang trước detector:** hại (tài liệu).
- **D3 vang sau khi sửa:** không nhích.
- Thước 0,4 % có SD seed 3–7 điểm: **cần ≥ 2–3 seed hoặc dải đuôi FPR 0,2–2 % trước khi nhận bản nào.**

## 4. Hàng đợi chung — CÁCH DUY NHẤT để chạy việc nặng
Luật người dùng: **tối đa 5 process VÀ tối đa 500 % CPU** cho toàn bộ việc của tài khoản. Chạm 1 trong 2 thì hàng đợi ngừng phát. Ưu tiên GPU 1, hết VRAM mới sang GPU 0. Hàng đợi: `experts/P4/dem/hang_doi_1111.sh` (đang chạy, đừng sửa).

- **Xếp việc:** tạo tệp `experts/P4/dem/hang/cho/<ưu tiên>_<khoá>_<tên>.job` (script bash, chạy từ gốc kho). Hàng đợi phát theo thứ tự tên:
  - `00_` smoke ≤ 5 phút
  - `10_` cổng / pilot
  - `30_` chấm
  - `50_` chạy đủ 5 fold
- **Đầu tệp:**
  - `# GPU: <MiB cần>` (0 hoặc bỏ dòng = chỉ CPU). Tham khảo: FT-4 học ≈ 2600 MiB; eval/chambo ≈ 2000–3000 MiB; whisper-small ≈ 1600 MiB.
  - `# DEP: <lệnh bash trả 0 khi đủ điều kiện>`, ví dụ chờ tệp `.xong` hoặc tệp kết quả của job trước.
- **Môi trường job:**
  - `taskset -c 35-39`, `OMP_NUM_THREADS=1`, `HF_HOME` đã đặt.
  - `CUDA_VISIBLE_DEVICES` = GPU được chọn; trong job dùng `cuda:0`. Biến `$G` = chỉ số GPU thật.
  - Script cũ nhận đối số GPU (vd `run_*_fold.sh <fold> <gpu>`) thì truyền `$G`.
  - **joblib / n_jobs = 1.**
- **Kết quả:**
  - log ở `experts/P4/dem/hang/log/<tên>.log` và `.rc`.
  - Job xong chuyển sang `hang/xong/`, lỗi sang `hang/loi/`.
  - Nhật ký hàng đợi: `hang/hang_doi.log`.
- **Chuỗi có cổng:** job cổng tự kiểm điều kiện thành / bại. Nếu đạt thì **tự tạo** job `50_…` tiếp theo vào `hang/cho/`; nếu không thì ghi lý do và dừng.
- **Ngoài hàng đợi** agent chỉ được chạy việc nhỏ: đọc dữ liệu, `python -c` kiểm import, thử hàm trên ≤ 20 tệp. Điều kiện: < 60 s, 1 luồng, `taskset -c 35-39 nice -n 19`, **không GPU**. Mọi thứ lớn hơn phải xếp job `00_` smoke và chờ kết quả (thăm `hang/xong`, `hang/loi`, `hang/log`).
- **Ước thời gian:** mỗi job ghi ở dòng đầu `# ETA: <phút>` để người dùng biết.

## 5. Luật bắt buộc
1. **Không** mở / đọc / phân tích:
   - `experts/P4/nghe_vss*`, `experts/P4/_quarantine/`, `data_labels/v6/_quarantine/`, `experts/P4/bo_nghe_vss.py`
   - `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`

   Không dùng bản ghi có `meta.lockbox`. Không phân tích âm thanh các đoạn trong bộ nghe.
2. **Không học, không chọn phương pháp trên `p4_suatay_claude`** (chỉ báo số).
3. **Không SỬA tệp có sẵn trong kho** (ft4.py, cham_bo_moi.py, ft3.py, ft3_ghep.py, run_*.sh, hang_doi_*.sh …). Lý do: job đang chạy và job sắp chạy import chúng.
   - Muốn biến thể thì **chép sang tệp mới** trong `experts/P4/n1011/<khoá>/` và sửa bản chép.
   - Không sửa `VoiceAudit_dl/he_thong_p1` (P0, chỉ đọc), `VoiceAudit_6Muc.html`, lockbox.
   - **Không xoá dữ liệu.**
   - Không sửa `.sh` đang chạy.
4. **Chỉ ghi vào:**
   - `experts/P4/n1011/<khoá>/` (mã)
   - `lanes/P4/nghien_cuu_1011/<khoá>.md` (ghi chép, kế hoạch)
   - `experts/P4/dem/hang/cho/` (job)
   - `experts/P4/dem/N1011_<KHOÁ>.md` (bảng kết quả do job ghi)
   - `experts/P4/oof/<khoá>_*.pkl`, `experts/P4/cache/n1011_<khoá>/` (hoặc `cache/n1011_<khoá>/`): tên mới, không trùng
   - scratchpad `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1011/<khoá>/`
   
   Mô hình FT mới: tag mới bắt đầu bằng khoá của mình, để `ft3.py` / `ft4.py` ghi vào cache theo tag, không đè tag cũ.
5. **Không sửa `CONTEXT.md` trực tiếp.** Job cuối chuỗi được phép tự ghi một mục qua `experts/P4/dem/ghi_context.py "§32 <khoá> … (tự ghi)" "<tóm tắt>" < nội dung`. Claude chính sẽ đọc lại và tổng hợp.
6. **Không:** spawn agent, `pkill` / `kill` process, commit git, đụng job của agent khác.
7. **Đo chính thức** (ghep_thu → bao_3_dong / bao_3_dong_en, `do_dieu_kien`) chỉ chạy **bên trong job**, qua `bash .tmp_v6/wf/run_serial.sh` (khoá dùng chung).
   - Mẫu chuỗi chấm: `experts/P4/dem/run_ft4v_cham.sh`, `run_soup_cham.sh`, `run_s3.sh`.
   - Nhận một bản cần ≥ 2 seed hoặc dải đuôi, theo §3.
8. Nộp chạy trên CPU 4 nhân, **RTF phần thêm ≤ 0,06**. Mô hình nền lớn phải là bản đã huấn luyện sẵn.
9. Dữ liệu mới chỉ dùng giấy phép CC BY / BY-SA / CC0. NC thì chỉ đo, và phải ghi rõ.
10. Viết tiếng Việt, ngắn, nhiều số. Phân biệt rõ bằng chứng với suy đoán.

## 6. Sản phẩm mỗi agent
1. `lanes/P4/nghien_cuu_1011/<khoá>.md` gồm các mục:
   - Chẩn đoán: lỗ ở đâu, bao nhiêu điểm.
   - Ý tưởng, xếp hạng.
   - Cơ chế và bằng chứng.
   - Khác gì các hướng đã đóng.
   - Kế hoạch: các job, cổng, ETA, VRAM.
   - Ước lượng tăng điểm và rủi ro.
2. Mã trong `experts/P4/n1011/<khoá>/`, đã smoke qua job `00_` (có log xanh).
3. Job đã xếp vào `hang/cho/` (smoke → cổng → chạy đủ → chấm → `N1011_<KHOÁ>.md` + tự ghi CONTEXT). **Tổng GPU ≤ ~8 GPU-giờ mỗi khoá cho đợt này.** Hướng mạnh nhất đi trước; hướng yếu thì chỉ cổng.
4. Tin nhắn cuối (≤ 250 từ): chẩn đoán, job đã xếp (tên, ETA, GPU), cổng thành / bại, tệp kết quả sẽ xuất hiện ở đâu.

## 7. 10 khoá
| khoá | chỉ tiêu | đề bài |
|---|---|---|
| k01_whisper | 7a / 7b vi | **S7:** đưa đặc trưng whisper-small L4 W06 (PCA thấp) quanh ứng viên đỉnh vào verify cho vi, trên nền vft4v; en giữ nguyên. Tận dụng h05x/h03b. Đo 7a/7b @ 0,4 % + dải đuôi, RTF. |
| k02_vang | T4.5 vang | Vang03 ×0,2. Tìm cơ chế mới ngoài FT-4v / ft4v2 / D3 / khử vang trước / S3, ví dụ đặc trưng bền vang cho verify, mục tiêu học khác, curriculum RT60. Có cổng rẻ. |
| k03_chong | T4.5 chồng tiếng | Chồng ×0. Chẩn đoán bộ «chong» tạo thế nào, vì sao chết (đề cử hay ngưỡng hay điểm), rồi sửa. |
| k04_kenh | T4.5 Zalo / gọi / VoLTE | Kênh ứng dụng ×0,33–0,49 (bước hại nhất là NS + AGC, #brief 09/11). Mô phỏng chuỗi kênh ở tập học / chưng cất kênh. **Không học trên `p4_dieukien_kenh`.** |
| k05_xoa_vi | 7b vi | 7b vi 0,29–0,35 so với 0,65. Lỗ ở tầng chấm lại (h01/h02). Tín hiệu mới: whisper xoá +0,09 (#120), lỗ chữ V (h09), ASR mốc từ … **Phối hợp với k01: k01 lo ghép, k05 lo kênh xoá.** |
| k06_xoa_en | 7b en | 7b en 0,37–0,47. Soup en 0,465 là điểm vào. Phân xử ghép ↔ xoá en (h02), chọn thành viên theo ngôn ngữ, giữ trong RTF. |
| k07_req10 | Req 10 mốc ≤ 500 ms | A1 ghép vi 0,514 / en 0,732; xoá thấp. Tách phần do bắt và phần do lệch mốc; tinh chỉnh mốc (bám mép, hồi quy độ lệch). |
| k08_tepdai | T4.6 tệp dài | Tệp dài dev vi / en, amilong. Chẩn đoán trên vft4v, luật đơn HOẶC cặp (h08), ngưỡng theo độ dài. |
| k09_suatay | T4.7 sửa tay + catlang | Sửa tay (`p4_suatay_mophong` để học / chọn; `p4_suatay_claude` chỉ báo) + bậc cắt giữa lặng: lỗ chữ V (h09), dấu công cụ cắt. |
| k10_nguong | 7a vi qua đuôi tệp thật + gộp 0 GPU | ~15/24 điểm recall vi mất vì ngưỡng do ~10 tệp thật YouTube giữ (NGHIEN_CUU_0911 §0.3). Âm khó đúng miền vi (như E6b cho en), gộp OOF có sẵn (vft4v / vft4vs1 / soup / t2n) theo ngôn ngữ, chọn bằng dải đuôi + seed, không vượt RTF. |
