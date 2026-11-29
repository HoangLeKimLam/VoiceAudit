# Brief đợt n1112 (12/11/2026 tối): mỗi agent nhận một chỉ tiêu P0 chưa đạt, NGHIÊN CỨU rồi TỰ XẾP job lên cuda0

Gốc kho: `/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm`. Long duyệt 12/11: «chia agent theo requirement chưa đạt, research, rồi tự queue cuda0». CONTEXT #224.

## 1. Đọc trước (theo thứ tự)
1. Tệp này.
2. `lanes/P4/nghien_cuu_1111b/BRIEF.md` (§1 trạng thái 11/11, §2 đã đóng, §3 luật), rồi báo cáo của khoá bạn trong `lanes/P4/nghien_cuu_1111b/`.
3. CONTEXT.md mục **#195–#224** (chỉ đọc; tệp rất dài, đọc bằng `grep -n "^| 2[0-2][0-9] |" CONTEXT.md`).
4. `lanes/P4/CLAUDE.md` §2 và `VoiceAudit_6Muc.html` mục 3 Requirement + «Điều kiện chấm» (chỉ đọc).

## 2. Bản nộp hiện tại (NỀN để so) — OOF dev @ 0,5 %/kênh, 3 seed nền vft4v / vft4vs1 / vft4vs2
**ZW+X0+W+X, 1 seed thành viên, cổng G1 (p nền ≥ 0,1).** Bound chấm: `gt_p4_q02_zwxx0_<s>_ns005` (s = vft4v / vft4vs1 / vft4vs2); cột ghép `experts/P4/oof/q02_zwx_<s>.pkl:0`, cột xoá `experts/P4/oof/q03x0_<s>.pkl:1`. Bảng số theo seed: `experts/P4/dem/N1112_Q14_RTF_CONG.md` (dòng REF).

| chỉ tiêu P0 | vi | en | trạng thái |
|---|---|---|---|
| 7a ghép ≥ 0,80 | 0,798 (0,803 / 0,799 / 0,793) | 0,865 | vi ❌ |
| 7b xoá ≥ 0,65 | 0,375 | 0,524 | ❌ |
| Req 10 ghép ≥ 78 % | 0,676 | 0,799 | vi ❌ |
| Req 10 xoá ≥ 78 % | 0,249 | 0,394 | ❌ |
| Req 11 IoU ≥ 0,80 | ≈ 0,80 | ≥ 0,85 | sát |
| điều kiện ≥ ×0,6 mức sạch | vang03 ×0,19; Zalo / gọi ×0,67–0,72 | | ❌ |
| tập sửa tay ≥ 60 % (báo riêng) | 27 % (STACK cũ) | 47 % | ❌ |
| vu oan 03 (b) / Req 4 hệ thống ≤ 3 % | 14 tệp / 1 710 (3 seed); Req 4 vi 6,0 % | Req 4 en 3,5 % | Req 4 ❌ |
| vu oan ngoài miền (VLSP sạch) | 2,4 %, toàn kênh xoá | | rủi ro |
| RTF lane ≤ 0,06 (4 nhân thật, mọi tệp vi) | 0,048 (S-b) | 0,043 | ✅ nếu P0 chọn FT-4v thay FT-2 |

**RTF còn trống ≈ 0,012** (S-b, mọi tệp vi; bảng chi phí theo lô `experts/P4/dem/N1112_RTF_BAG2.md` §3, mã `experts/P4/n1111/q12_rtf_bag/`). Mọi đề xuất phải nêu RTF thêm, tính bằng phương pháp q12 (số ứng viên theo tệp × chi phí lô 4 luồng thật).

## 3. Đã ĐÓNG (đừng đề xuất lại dưới tên khác)
- Mọi mục ở `lanes/P4/nghien_cuu_1111b/BRIEF.md` §2 và §2 của các brief đợt trước.
- Hôm nay 12/11: M1 (phổ đa thang, bước 0 bại), M2 (đầu BAM, +0,002), q07 tăng cường điều kiện cho A1 / A2, FT-4v 6 tầng, X1 (đầu xoá Zipformer), int8 (7a vi −0,010), chưng cất bag (Req 10 vi −0,0075), bagging seed (lãi 7a vi +0,004 nhưng RTF 0,065–0,073), cổng W / X0, bag lệch kiến trúc, lập lịch song song seed, q13 L1 «X cho vi» / L2 «nới q2».
- Oracle / chứng minh đã có: 7b không tới 0,65 kể cả nới ngân sách ×10 (m10, q04 §2); Req 10 xoá vi ≤ 0,78 kể cả verify hoàn hảo (q05 §3); Req 10 ghép vi cần thành viên độc lập AUC ≈ 0,91 (q13); vang06+ ≤ ×0,45 (q07 §5).
- Bài học: đặc trưng đóng băng vào HGB = 0 lãi; thành viên **khác nền có tinh chỉnh, gộp muộn** = lãi thật; soup / nhiều thầy hại.

Bạn ĐƯỢC phép nói «không có đường» — nhưng phải bằng số mới (không lặp oracle cũ), và phải tìm hướng thật sự khác trước khi kết luận.

## 4. Quy trình bắt buộc
1. **Nghiên cứu** (CPU, OOF có sẵn trong `experts/P4/oof/*.pkl`, `.tmp_v6/cache/boundary_oof_gt_p4_*_ns005.pkl`, cache `experts/P4/cache/`). Có thể đọc bài báo / repo (WebSearch / WebFetch) nhưng không gửi dữ liệu dự án ra ngoài.
2. **Ghi cổng ĐẶT TRƯỚC** vào `lanes/P4/nghien_cuu_1112/<khoá>.md` (mục «Cổng», có giờ) TRƯỚC khi có số: bước 0 rẻ (fold 0 / mức ứng viên) và cổng nhận (3 seed nền @ 0,5 %, so NỀN §2 cùng seed). Cổng nhận tối thiểu: chỉ tiêu đích TB cải thiện rõ (bạn tự đặt, có căn cứ SE) và không seed nào tụt; vu oan (b) ghép / xoá tổng 3 seed ≤ nền + 1; 7a vi / 7b vi / Req 10 ghép vi–en / Req 10 xoá vi–en TB không tụt quá 0,005 (7b: 0,01); RTF tổng ≤ 0,060.
3. **Smoke** (1 fold, ít bước) → **bước 0** → chỉ khi bước 0 ĐẠT mới chạy 5 fold + chấm `ghep_thu` (qua `bash .tmp_v6/wf/run_serial.sh`, cờ `--f03 0.005 --freg 0.005 --fh 0.0025` như `experts/P4/n1111/bag/run_bag.sh`).
4. **Báo cáo cuối MỘT lần** (≤ 250 từ) khi có kết luận cổng nhận hoặc dừng ở bước 0. Không gửi báo cáo trung gian. Nếu phải bàn giao giữa chừng: nêu job còn trong hàng + lệnh cuối cần chạy.

## 5. Hàng đợi (dùng chung với 4 agent khác — giữ kỷ luật)
- Một hàng đợi duy nhất `experts/P4/dem/hang_doi_1111k.sh` (đang chạy; KHÔNG sửa). Job: `experts/P4/dem/hang/cho/<NN>_<khoá>_<tên>.job`. Mẫu trong `hang/xong/`. Log `hang/log/`, lỗi `hang/loi/`.
- Đầu job: `# ETA: <phút>`, `# GPU: <MiB VRAM THẬT>`, `# DEP: <lệnh test>` nếu cần. Hàng đợi tự giữ: chỉ GPU 0, ≤ 4 job GPU, ≤ 5 job CPU, tổng ≤ 9, ≤ 700 % CPU.
- VRAM thật đã đo: whisper A1 học ≈ 2 500 MiB; Zipformer học ≈ **4 000** (khai 3 113 từng gây OOM); FT-4v ≈ 4 650. Khai thấp hơn thật = làm chết job của agent khác.
- Tiền tố `00_0uutien_` CHỈ cho bước 0 / smoke ngắn (≤ 20 phút). Job dài dùng `20_`–`60_`. Mỗi agent tối đa **2 job GPU** trong hàng cùng lúc để chia đều cuda0.
- `OMP_NUM_THREADS=1`, `HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf`.
- Thăm dò trực tiếp < 60 s: `taskset -c 33-39 nice -n 19`, 1 luồng.

## 6. Luật cứng
- KHÔNG mở / đọc / phân tích: `experts/P4/nghe_vss*`, `experts/P4/_quarantine/`, `data_labels/v6/_quarantine/`, `experts/P4/bo_nghe_vss.py`, `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`. Không phân tích âm thanh các đoạn trong bộ nghe.
- Không dùng bản ghi `meta.lockbox`. `p4_suatay_claude`: CHỈ báo số, không học / chọn trên đó.
- Dữ liệu học: CC BY / BY-SA / CC0; NC chỉ để đo.
- Không sửa mã có sẵn (chỉ thêm tệp mới trong `experts/P4/n1112/<khoá>/`), không sửa mã P0 (`VoiceAudit_dl/he_thong_p1` chỉ đọc, `v6/data/groups.py`, manifest), `VoiceAudit_6Muc.html`, CONTEXT.md, lockbox.
- Không xoá dữ liệu, không commit, không spawn agent, không kill job của người khác, không sửa .sh đang chạy.
- Không đề xuất hạ chỉ tiêu (đó là quyết định của Long / P0).
- Đầu ra chỉ ở: `lanes/P4/nghien_cuu_1112/<khoá>.md`, `experts/P4/n1112/<khoá>/`, `experts/P4/dem/N1112_<KHOA>*.md`, cache mới dưới `experts/P4/cache/n1112_<khoá>/`, OOF mới `experts/P4/oof/n1112_<khoá>_*.pkl`.
