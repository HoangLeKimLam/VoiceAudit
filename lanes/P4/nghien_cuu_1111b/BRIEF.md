# Brief đợt 10 hướng P4 — 11/11/2026 tối (n1111b): TÌM PHƯƠNG PHÁP ĐẠT REQUIREMENT P0

Đọc hết tệp này trước khi làm. Gốc kho: `/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm`.

**Nền bắt buộc đọc, theo thứ tự:**
1. `lanes/P4/nghien_cuu_1111/BRIEF.md`: §1 requirement P0 kèm nguồn, §2 đã đóng, §4 luật, §7 pha chạy.
2. `lanes/P4/NGHIEN_CUU_1111.md`: tổng hợp đợt trước, trần m10.
3. `CONTEXT.md` mục **#150–#177**.
4. Báo cáo các agent đợt trước:
   - `lanes/P4/nghien_cuu_1111/m01…m10.md`
   - `lanes/P4/nghien_cuu_1011/k01…k10.md`
   - `lanes/P4/nghien_cuu_0911/h01…h10.md`
5. `lanes/P4/CLAUDE.md` §2; `VoiceAudit_6Muc.html` mục 3 Requirement + «Điều kiện chấm» (chỉ đọc).

**Đợt này: NGHIÊN CỨU + ĐỀ XUẤT CÓ BẰNG CHỨNG.**
- Không huấn luyện, không chấm đầy đủ, không GPU. Long chọn hướng rồi mới chạy.
- Mục tiêu: tìm đường ĐẠT ngưỡng P0, hoặc chứng minh bằng số rằng không có đường.
- Không đề xuất hạ chỉ tiêu.

## 1. Trạng thái 11/11 ≈ 21:30 (OOF dev, @ 0,5 %/kênh — thước chính thức)

**Bản tốt nhất đang xét: «STACK» = vft4v + m01 A1 + giải mã A1 + A2.**
- m01 A1: thành viên whisper-small 6 tầng **có tinh chỉnh**, cửa sổ quanh ứng viên, gộp muộn chỉ vi; RTF ≈ +0,02.
- Giải mã A1: giải mã học.
- A2: kênh cặp đỉnh, chỉ tệp ≤ 20 s.
- Kết quả: `experts/P4/dem/N1111_M01_A2_CHONG.md`.
- Việc nhận chờ phép đo «cùng số vu oan» (`N1111_M01_DONGVUOAN.md`, luật #174).

| requirement (6Muc) | ngưỡng | vft4v (TB 3 seed) | STACK (seed 0 / 1 / 2 · TB) |
|---|---|---|---|
| 7a ghép vi (b) | 0,80 | 0,697 | 0,760 / 0,756 / 0,757 · **0,758** |
| 7a ghép en | 0,80 | 0,85 ✅ | 0,861 / 0,859 / 0,854 ✅ |
| 7b xoá vi (b) / en | 0,65 | 0,34 / 0,45 | không đổi |
| Req 10 ghép vi / en | 78 % | 0,52 / 0,74 | 0,620 / **0,779** (seed 0 0,810) |
| Req 10 xoá vi / en | 78 % | 0,23 / 0,25 | không đổi |
| Req 11 ghép | 0,80 | ✅ | ✅ (0,83–0,86) |
| ngân sách vu oan 0,5 %/kênh, vi (b) tổng 3 seed | | 22 / 1 710 | 26 / 1 710 |
| điều kiện ≥ ×0,6 | | vang03 ×0,1–0,4, vang06+ ≈ 0, Zalo / gọi vi ×0,4–0,5; ồn 10 dB sát | chưa đo trên STACK; m08 đang đo lại bằng bộ mới |
| tập sửa tay ≥ 60 % | | vi 27 % (b) / en 47 % | chưa đo |
| RTF lane P4 | ≤ 0,06 | +0 | ≈ +0,02 (A1) |

**Đang chạy:**
- m01 A1 seed 2 (`40_m01_nen_vi_s1`).
- **Zipformer-vi** (thành viên khác nền thứ hai, có tinh chỉnh): đã QUA cổng A-0 (AUC ứng viên 0,858, corr 0,57, AUC đuôi 0,795 so với vft4v 0,743). 5 fold + chấm, kể cả cộng với whisper → `N1111_M01_A2Z.md` ~23:30.
- m04 (FT-4v xoá: lặp ô yếu + ignore lặng) chấm seed 0 → `N1111_M04_XOA_DULIEU.md`.
- m08 đo lại điều kiện bằng ồn không trùng tập học + 4 codec P0 → `N1111_M08_KENH.md`.

**Bài học lớn của đợt trước:**
- Đặc trưng đóng băng gộp vào HGB = 0 lãi (k01 / k05 / m03).
- Thành viên **khác nền CÓ TINH CHỈNH, gộp muộn** = lãi thật (+0,045 7a vi).
- Oracle m10:
  - 7b không tới 0,65 kể cả nới ngân sách ×10;
  - Req 10 xoá vi ≤ 0,78 kể cả verify hoàn hảo;
  - vang06+ ≤ ×0,45.

## 2. ĐÃ ĐÓNG thêm từ 11/11 trưa (cộng §2 của brief n1111)
- **m03:** entropy CTC espeak (Apache) bước 0 trượt; đầu CTC tiếng Việt học trên FOSD + CV, XLS-R đóng băng, bước 0 trượt (#176).
- **m07 K3b:** định tuyến vang (bao sóng + mức FT-4v + ánh xạ rir_k02) 0/3 seed (#170).
- **K2:** fuse1′ nghiêng FT-4v: đổi 7a vi (+0,03) lấy 7b vi (−0,06) — không nhận.
- **S6 / S9:** soup seed cùng công thức hại.
- **S8:** soup ft4v + ft4w đổi dấu theo seed.
- **S4:** ft4v2 nhiều thầy, vi tụt.
- **k06:** chọn thành viên theo ngôn ngữ cho en, không qua.
- **A2 trên nền v3:** vu oan tệp dài tăng ⇒ chỉ dùng bản ≤ 20 s trên A1.

## 3. Luật
- **Giữ nguyên** `lanes/P4/nghien_cuu_1111/BRIEF.md` §4:
  - thư mục cấm, bộ nghe, lockbox;
  - không học / chọn trên `p4_suatay_claude`;
  - không sửa tệp có sẵn, không sửa CONTEXT, không xoá, không commit, không kill, không spawn agent;
  - giấy phép CC BY / BY-SA / CC0;
  - nộp CPU 4 nhân, RTF lane ≤ 0,06, mô hình nền là bản học sẵn.
- **Thăm dò CPU:**
  - trực tiếp < 60 s, 1 luồng, `taskset -c 33-39 nice -n 19`;
  - lớn hơn thì job `experts/P4/dem/hang/cho/00_<khoá>_*.job`: `# ETA: ≤ 20`, `# GPU: 0`.
  - Hàng đợi `hang_doi_1111k.sh`; KHÔNG dùng run_serial / ghep_thu / cham_bo_moi.
  - Dùng OOF có sẵn: `experts/P4/oof/*.pkl`, gồm `m01_nen_vi_*.pkl`, `.tmp_v6/cache/boundary_oof_gt_p4_*_ns005.pkl`.
- **Chỉ ghi vào:**
  - `lanes/P4/nghien_cuu_1111b/<khoá>.md`;
  - scratchpad `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111b/<khoá>/`;
  - job `00_`.
- **Mỗi đề xuất phải có:**
  - cơ chế;
  - bằng chứng (tài liệu kèm link / năm / giấy phép, và thăm dò ở MỨC ỨNG VIÊN / TỆP, không phải tại mốc biết trước);
  - khác gì hướng đã đóng;
  - ước lượng theo thước @ 0,5 % có căn cứ, kèm xác suất đạt ngưỡng P0;
  - chi phí GPU-giờ và RTF;
  - cổng đo đặt trước (≥ 2 seed hoặc dải đuôi 0,2–2 %, so đúng seed nền, ghi kèm số vu oan (b)).
- Viết tiếng Việt, ngắn, nhiều số.
- Sản phẩm: `lanes/P4/nghien_cuu_1111b/<khoá>.md`. Tin cuối ≤ 200 từ.

## 4. 10 khoá
| khoá | requirement | đề bài |
|---|---|---|
| q01_7a_vi | 7a vi 0,758 → 0,80 | Chặng cuối: gộp nhiều thành viên (whisper, Zipformer khi có, A2, K2?), hiệu chuẩn theo ngôn ngữ, chọn λ / ngưỡng ở CÙNG số vu oan. Phân rã 0,04 còn thiếu: đuôi tệp thật hay mốc chưa đề cử. Mô phỏng thành viên thứ 3. |
| q02_req10_en | Req 10 ghép en 0,779 → 0,78 (cần ≥ 2/3 seed) và 7a en | Thành viên khác nền có tinh chỉnh cho **en** (whisper / wavlm / …), giải mã tinh, cặp mép; cần +0,005…+0,02 Req 10 en ở mọi seed. |
| q03_xoa_tvien | 7b vi / en | Áp bài học m01 cho **kênh xoá**: thành viên khác nền có tinh chỉnh, cửa sổ quanh ứng viên xoá, gộp muộn. Đo trần bằng thăm dò ứng viên có sẵn; oracle m10 nói gì. |
| q04_xoa_moi | 7b | Hướng KHÁC HẲN cho xoá (mô hình chuỗi ứng viên trong tệp, nhịp nói / độ dài âm tiết, mô hình hoá điểm đề cử…), ngoài mọi họ đã đóng (xem cả h01 / h02 / k05 / m03 / m04). Nếu không có đường thì chứng minh bằng số. |
| q05_xoa_giaima | Req 10 xoá, 7b | Định nghĩa 6Muc: xoá đúng khi mối nối cách vùng khoanh ≤ 500 ms. Phân tích dòng xoá (độ rộng, vị trí, số dòng / tệp) trong khuôn khổ ĐÚNG định nghĩa và công cụ chấm P0 — KHÔNG lách thước. Mọi thay đổi có thể bị coi là lách thì ghi thành câu hỏi cho P0. |
| q06_rtf | ngân sách RTF 0,06 | STACK đã +0,02; Zipformer +0,02–0,03. Nén / int8 / dùng chung encoder / cắt tầng / cửa sổ ít hơn để có chỗ cho thành viên 3–4. Đo RTF CPU thật (1 luồng, quy 4 nhân). |
| q07_dieukien | điều kiện ≥ ×0,6 | Đọc kết quả m08 khi có (`N1111_M08_KENH.md`): vang03, Zalo / gọi ghi lại, ồn. Thành viên khác nền có tinh chỉnh với tăng cường điều kiện có giúp không (whisper vốn học dữ liệu đa điều kiện)? Thăm dò trên OOF điều kiện có sẵn. |
| q08_suatay | tập sửa tay ≥ 60 % | Ước lượng tập sửa tay trên STACK, chỉ báo — dùng OOF có sẵn nếu có, KHÔNG chọn trên `p4_suatay_claude`. Đường thực tế tới 60 %; kế hoạch 150 ca người thật. |
| q09_dulieu_vi | 7a / 7b vi | Dữ liệu tiếng Việt mới hợp lệ (CC BY / BY-SA / CC0) cho học thành viên / FT: nguồn, giờ, người nói, điều kiện; ước lượng hiệu ứng tăng dữ liệu từ đường học có sẵn. |
| q10_sota | mọi chỉ tiêu | Phương pháp 2024–2026 về partial spoof / splice / deletion localization CHƯA thử (BAM, CFPRF, TDL, boundary-aware, multi-resolution, LLM-audio…). Chọn 2 có thể chuyển thành thành viên tinh chỉnh trong ngân sách; ước lượng lãi theo khung P4. |
