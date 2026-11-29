# P4 — vòng 18/11 tối: chạy 3 hướng H1 / H2 / H3 (`lanes/P4/NGHIEN_CUU_1811.md`)

Long, 18/11 19:50: «Sắp xếp chạy cả 3H luôn đi».

Đọc trước: `lanes/P4/NGHIEN_CUU_1811.md` (mục 2 = hướng của bạn), `lanes/P4/moi_1116/BRIEF.md` (luật cứng), `lanes/P4/moi_1116/BRIEF_DA_DANG.md` (cổng mới + luật cào + «Bổ sung 17/11»).

## Ứng viên phải vượt: FBGME3_FTBE3

- **Cột 0 (ghép):**
  - vi: `experts/P4/oof/fbgm3_<s>.pkl` (TR3 + bg + MEPD);
  - en: `experts/P4/oof/fbgme3_<s>.pkl`.
- **Cột 1 (xoá):** `experts/P4/oof/h6ftbe3_<s>.pkl` (H6 + LoRA w2v-BERT `ssl_ft`, 3 seed LoRA).
- **3 nền:** `s ∈ {vft4v, vft4vs1, vft4vs2}`.
- **ghep_thu:** tên gt `p4_ge_fbgme3f3_<s>_ns005`.
- **Số hiện tại:**

  | | 7a | 7b | 10g | 11g |
  |---|---|---|---|---|
  | vi | 0,817 | 0,461 | 0,713 | 0,810 |
  | en | 0,860 | 0,617 | 0,832 | 0,853 |

- **Thước cuối:**
  ```
  experts/P4/n1112/thuoc_cuoi/tc.py --arms FBGME3_FTBE3=gt_p4_ge_fbgme3f3_{s}_ns005 <TEN>=gt_<ten>_{s}_ns005 --thuoc cuoi --md <bang>.md
  ```
- **Bộ thực tế:** `experts/P4/n1116/nen_cuc_bo/bao_kv.py`. τ vi phải BỎ VSS; KHÔNG dùng `thuc_te/bao.py`.
- **Khuôn mẫu đầy đủ** (học 5 fold → chấm dày → h6 → ghep_thu 3 nền → tc): chuỗi LoRA 8 s.
  - Mã: `experts/P4/n1116/vong_1118/{ssl_ft8.py, h6ft8.py}`.
  - Job: `experts/P4/dem/hang/{xong,cho,cho1}/9v_3*.job`.
  - Chép rồi sửa trong thư mục riêng của bạn. Không sửa tệp gốc.

## Luật chạy (bắt buộc)

1. **Mọi bước dài là job trong hàng đợi, xích bằng `# DEP:`, tự chạy tới bảng kết quả cuối.**
   - Bước dài gồm: học, chấm, ghep_thu, tc, bao_kv, bảng.
   - Phiên điều phối và agent có thể chết bất kỳ lúc nào; job trong hàng đợi thì sống.
   - Cổng nằm TRONG job: job cổng ghi tệp `QUA` hoặc `TRUOT` vào cache của bạn.
   - Job xác nhận có DEP `test -f .../QUA || test -f .../TRUOT`. Dòng đầu thân job: `test -f .../TRUOT && { echo bo; exit 0; }`. Mẫu: `9l_41_x1th_f0.job`.
2. **Hàng đợi:**
   - `experts/P4/dem/hang/cho/` (cuda0);
   - `experts/P4/dem/hang/cho1/` (cuda1, chỉ job GPU, `# GPU:` > 0).
   - Đầu tệp:
     ```
     # ETA: <phút>
     # GPU: <MiB>   (0 = CPU)
     # DEP: <lệnh bash>
     # <mô tả>
     ```
     Thân job giống `9v_30_w8_hoc_f0.job` (set -uo pipefail, HF_HOME, HF_HUB_OFFLINE=1, `.venv/bin/python -X utf8 -B -W ignore`).
   - **Tên job:** H1 = `9w1_*`, H2 = `9w2_*`, H3 = `9w3_*`. Bắt buộc, để chuỗi 9v đang chạy được ưu tiên.
   - Runner tự giới hạn: tổng ≤ 6 job cả 2 cuda, CPU ≤ 600 %, ghim nhân 20–26. GPU 11 GB, người khác dùng chung; khai `# GPU:` = đỉnh đo được + 300.
   - **Smoke test GPU cũng phải là job** (ETA nhỏ). KHÔNG chạy python dùng GPU ngoài hàng đợi. Thử CPU nhỏ (vài hàng, < 2 phút) thì được.
3. **Không sửa tệp `.sh` / `.job` đang chạy** (bash đọc theo offset). Muốn đổi job đang chờ: chuyển nó ra khỏi `cho/` trước, sửa, rồi chuyển lại.
4. **Đĩa:**
   - NAS còn ~820 GB, quota nhóm đã vượt.
   - Cache của bạn ≤ 15 GB, đặt ở `experts/P4/cache/n1118_<h>/`.
   - Checkpoint ghi kiểu tạm-rồi-đổi-tên.
   - Thấy `Errno 122` thì dừng, không thử lại.
5. **Seed và chọn số (SỬA 18/11 21:45, CONTEXT #352 — thay mọi dòng dưới):** chỉ 1 seed (seed 0), đủ 5 fold; cổng sàng lọc đặt trước = cổng nhận (+ bộ thực tế bao_kv). KHÔNG xác nhận seed; job seed 1 / 2 ở `hang/hoan/`. Bản cũ (bỏ):
   - Sàng lọc: 1 seed LoRA (FT_SEED=0) trên 3 nền.
   - Cổng sàng lọc qua → tự xếp FT_SEED=1, 2 để xác nhận.
   - Cổng xác nhận chấm trên trung bình 3 seed LoRA. Phần lãi phải đứng ở cả seed 1 và 2, là seed CHƯA xem; bài học D1, CONTEXT #341.
   - Không đổi cổng sau khi thấy số.
6. **Luật cứng (vi phạm = hỏng cả lane):**
   - KHÔNG mở / đọc / phân tích: `experts/P4/nghe_vss*`, `experts/P4/bo_nghe_vss.py`, mọi `*/_quarantine/`, `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`.
   - KHÔNG dùng `meta.lockbox`.
   - KHÔNG học trên tập sửa tay (`meta.giu_kin`, `p4_suatay_*`) hay tập CHỈ CHẤM (`p4_that_ngoai_*`, `p4_tepdai_dev_*`, `p4_dieukien*`, `p4_vangtruoc`, `p4_catlang_*`, `p4_xoakhop_mophong`, `amilong`). Các tập này chỉ được chấm.
   - KHÔNG sửa mã P0 / lane khác (chép sang thư mục riêng). KHÔNG commit. KHÔNG gửi gì ra ngoài. KHÔNG in HF token.
   - KHÔNG gửi âm thanh lên API ngoài. KHÔNG dùng mô hình giấy phép NC.
   - KHÔNG xoá dữ liệu.
   - `pgrep -f` / `pkill -f` khớp cả shell của chính bạn: đừng dùng để giết.
7. **Không ghi `CONTEXT.md`**: điều phối ghi. Bạn ghi báo cáo `lanes/P4/moi_1116/BAO_<h>.md`, mỗi bước gồm:
   - đã làm gì;
   - chuỗi job (tên, DEP, tệp kết quả);
   - cổng đặt trước;
   - lệnh chạy tay.

## Xong việc khi

Chuỗi job đầy đủ tới bảng cuối đã nằm trong hàng đợi, smoke đã qua (log `hang/log/<job>.log`), và BAO ghi đủ. KHÔNG cần chờ kết quả học. Báo lại điều phối 5–10 dòng:
- tên job;
- tệp bảng sẽ ra;
- cổng;
- ETA tổng.
