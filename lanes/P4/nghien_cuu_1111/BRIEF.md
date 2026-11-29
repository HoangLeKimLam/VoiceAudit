# Brief chung đợt 10 hướng P4 — 11/11/2026: TÌM HƯỚNG MỚI cho các requirement P0 chưa đạt

Đọc hết tệp này trước khi làm. Gốc kho: `/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm` (mọi đường dẫn tính từ đây).

Đợt này là **NGHIÊN CỨU + ĐỀ XUẤT**: tìm cơ chế mới, có bằng chứng, xếp hạng, ước lượng. **Không** huấn luyện, **không** xếp job học / chấm đầy đủ. Long sẽ chọn hướng rồi mới chạy.

Tài liệu nền, theo thứ tự đọc:
1. `lanes/P4/nghien_cuu_0911/BRIEF.md`: bài toán, dữ liệu, công cụ, §4 đã đóng đến 09/11.
2. `lanes/P4/nghien_cuu_1011/BRIEF.md`: trạng thái 10/11, §3 đã đóng 10/11.
3. `CONTEXT.md` mục **#117–#150**: kết quả đợt n1011, bảng requirement #149 và đính chính #150.
4. Các báo cáo agent đợt trước: `lanes/P4/nghien_cuu_1011/k01…k10.md` và `lanes/P4/nghien_cuu_0911/h01…h10.md`.
5. `lanes/P4/CLAUDE.md`, `lanes/CHUNG.md` §3–§4.
6. `VoiceAudit_6Muc.html`, mục 3 Requirement và «Điều kiện chấm» (chỉ đọc).

**Mục tiêu: NÂNG ĐIỂM trên thước hiện hành.** Không đề xuất hạ chỉ tiêu. Riêng khoá m10 được phép ước lượng trần / khả thi để Long tự quyết.

## 1. Requirement P0 giao và số hiện tại

Nguồn: `VoiceAudit_6Muc.html` mục 3, `lanes/P4/CLAUDE.md` §2, `lanes/CHUNG.md` §3. Không thêm chỉ tiêu tự đặt.

Bản nộp được tốt nhất là **vft4v**: fuse1 với FT-4v thay FT-2 → verify_v1; RTF +0; OOF `experts/P4/oof/vft4v.pkl`, `vft4vs1.pkl`, `vft4vs2.pkl` (3 seed).

Số @ 0,4 %/kênh. Số @ 0,5 % chính thức đang chạy → `experts/P4/dem/CHINH_THUC_NS005.md`. Với vi: (b) = ngưỡng trên tệp thật không VSS (Long duyệt thay P0 09/11); (a) = `ghep_thu` gốc.

| requirement (tên 6Muc) | ngưỡng | hiện tại (seed 0 / 1 / 2) |
|---|---|---|
| 7a Bắt được ghép lời thật — vi | F1 ≥ 0,80 | (b) 0,698 / 0,698 / 0,655 · (a) 0,675 / 0,674 / 0,623 |
| 7a — en | ≥ 0,80 | 0,853 / 0,836 / 0,836 ✅ |
| 7b Bắt được xoá lời — vi | F1 ≥ 0,65 | (b) 0,347 / 0,285 / 0,336 · (a) 0,223 / 0,179 / 0,235 |
| 7b — en | ≥ 0,65 | 0,368 / 0,455 / 0,458 |
| 10 Mốc thời gian chính xác — ghép vi / en | ≥ 78 % | 52,7 / 76,2 % (A1; mẫu số bỏ tệp 04 theo «Điều kiện chấm») |
| 10 — xoá vi / en | ≥ 78 % | 22,5 / 23,5 % (= recall 7b) |
| 11 Vùng khoanh trùng chỗ sửa | IoU ≥ 0,80 | 0,830 / 0,860 ✅ |
| ngân sách vu oan 0,5 %/kênh (CHUNG §3.1) | ≤ 0,5 % mỗi kênh | dòng 03 cả 2 kênh: vi (b) 1,1–1,4 %, (a) 3,5–4,1 %; en 1,2–1,8 % (tệp thô 0/53) |
| không nhóm điều kiện nào < 60 % mức gốc (CLAUDE §2) | ≥ ×0,6 | nén ≥ 24 kbps ghép đạt; ồn 10 dB sát; **vang ×0,00–0,43**; **Zalo / gọi / VoLTE ×0,2–0,6** |
| tập sửa tay (báo riêng) | ≥ 60 % | chưa đo trên vft4v; verify_v1 16 / 43 % |
| 4 Không vu oan tệp thật (hệ thống) | ≤ 3 % | vi 6,5–7,1 %, en 3,0–3,6 % (gồm lane khác) |
| 6 Không nhầm lời thật thành giọng máy | ≤ 5 % | 0 % ✅ |
| RTF lane P4 (CHUNG §3.3) | ≤ 0,06 | +0 ✅ |

«Điều kiện chấm» của 6Muc:
- Nén **< 24 kbps chỉ báo riêng**, không tính vào chỉ tiêu.
- Chỉ chấm tệp không bị Constraint chuyển 04.
- Chỉ tiêu chốt chấm **một lần trên tập khoá** chưa dùng khi phát triển. Mọi số trên là OOF dev.

## 2. ĐÃ ĐÓNG — không đề xuất lại y nguyên; gần giống thì phải nói rõ khác cơ chế nào

Ngoài danh sách đóng trong brief 09/11 §4 và brief 10/11 §3, đợt n1011 (10–11/11) đóng thêm:

**Hướng whisper:**
- **k01 / k05:** đặc trưng whisper-small L4 ±0,6 s vào verify, cả kênh ghép lẫn xoá. Probe +0,09 AUC tại mốc biết trước, nhưng AUC ứng viên chỉ 0,864 → 0,865. 7a / 7b @ 0,4 % không lãi ở 2 seed.
- ⇒ «tín hiệu mới tại mốc biết trước» ≠ «lãi ở mức ứng viên», vì HGB đã có phần đó.
- **k07:** bộ chọn mép cho Req 10 (wav + whisper): Δ ≤ +0,002, xáo nhãn không sập.

**Hướng vang:**
- **k02 K1:** học tiếp FT-4v trên RIR giống họ bộ chấm (vọng sớm 0,58, DRR −8,6 dB) không cải thiện: vang03 29 → 29 tệp.
- **k02 K3:** bộ định tuyến vang (FT-4v riêng khi p_vang ≥ 0,5) định tuyến nhầm ồn / nén, vi gốc tụt.
- **k03:** «chong» = vang06 + ồn 25 + opus. Vang chết ở cả đề cử, TCN (p0,015) lẫn verify (0,05). FT-4v còn tín hiệu (p0,66–0,91).

**Hướng kênh app:**
- **k04:** chưng cất kênh (thầy sạch, trò NS + AGC + codec): vi xoá gốc tụt 0,135 → 0,075.
- ~46 % tập học FT đã qua 4 cấu hình app bằng CE.

**Hướng tệp dài, sửa tay:**
- **k08:** luật tệp dài (đơn hoặc cặp, dịch ngưỡng, đề cử k8 / k16): vu oan tệp thật dài +4…+7.
- **k09 A:** dấu công cụ cắt (GLR fade, gai LPC, sàn nhiễu) gộp max vào cột xoá: dev xoá +20…+31 điểm nhưng vu oan bản rút lặng +21…+29 điểm, nat −4,9.
- **k09 B:** dấu cắt làm đặc trưng verify: trượt.

**Hướng ngưỡng vi, gộp:**
- **k10:**
  - Âm khó YODAS2 cho verify: vu oan YODAS2 không giảm.
  - Gộp OOF theo đuôi (19 cấu hình): mọi Δ âm.
  - Ngưỡng vi do ~15 tệp thật YouTube (celeb / vox / vsasv) của 10 người giữ; 4 người giữ 10 tệp; fold 4 chứa 8/15. Bỏ 10 tệp thì ngưỡng 0,86 → 0,70.
- **k06:** chọn thành viên theo ngôn ngữ, cột xoá trước verify, S1-en: không qua luật đặt trước. S1-en TB +0,008 trên 7 bản (con số +0,07 cũ là thiên lệch chọn).

**Hướng FT:**
- **S4** (FT-4v 2 thầy) và **S6** (soup 2 seed cùng công thức): vi tụt. **S3** (verify học bản vang): null.
- **FT-4v seed 2:** vi 7a 0,655 ⇒ TB 3 seed 0,684.

## 3. Đang chạy — không trùng
- **K2:** fuse1′ nghiêng FT-4v a 0,8 + verify học lại; seed 0 cho vi 7a 0,730, 7b 0,293, vu oan +2. Đang lặp seed 1 / 2: `30_k02_vang_k2s1` / `k2s2`.
- k10 FT-4v + âm vi fold 0 (`70_k10_nguong_ft0`).
- S8 soup ft4vs1 + ft4ws1.
- Chấm chính thức @ 0,5 % (`25_chinhthuc_ns005`).

## 4. Luật bắt buộc
1. **Không** mở / đọc / phân tích:
   - `experts/P4/nghe_vss*`, `experts/P4/_quarantine/`, `data_labels/v6/_quarantine/`, `experts/P4/bo_nghe_vss.py`
   - `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`
   
   Không dùng bản ghi có `meta.lockbox`. Không phân tích âm thanh các đoạn trong bộ nghe.
2. **Không học, không chọn phương pháp trên `p4_suatay_claude`.** Chỉ được báo số.
3. **Không sửa tệp có sẵn trong kho**, không sửa `CONTEXT.md`, không xoá dữ liệu, không commit, không kill process, không spawn agent.
4. **Chỉ ghi vào:**
   - `lanes/P4/nghien_cuu_1111/<khoá>.md` (sản phẩm chính);
   - scratchpad `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/<khoá>/` (mã thăm dò);
   - `experts/P4/dem/hang/cho/00_<khoá>_*.job` (thăm dò CPU, xem luật 5).
5. **Thăm dò thực nghiệm** (khuyến khích, để có bằng chứng):
   - **Chỉ CPU, không GPU, không huấn luyện mạng.**
   - Chạy trực tiếp chỉ khi < 60 s, 1 luồng: `taskset -c 33-39 nice -n 19`, `OMP_NUM_THREADS=1`.
   - Lớn hơn thì xếp job `00_<khoá>_<tên>.job` vào hàng đợi chung:
     - đầu tệp `# ETA: <phút>` (≤ 20) và `# GPU: 0`;
     - hàng đợi `experts/P4/dem/hang_doi_1111i.sh` đang chạy; luật máy: job CPU ≤ 5, tổng ≤ 9 process, CPU ≤ 700 %;
     - log ở `experts/P4/dem/hang/log/<tên>.log`.
   - **Không** chạy `ghep_thu` / `cham_bo_moi` / `run_serial.sh` (khoá dùng chung đang bận). Dùng OOF có sẵn (`experts/P4/oof/*.pkl`, `.tmp_v6/cache/boundary_oof_*.pkl`) và bảng số có sẵn (`experts/P4/dem/*.md`, `.tmp_v6/results/*.md`).
   - Ghi rõ mỗi số thăm dò: bộ nào, n, OOF hay không, ngưỡng nào.
6. **Tra cứu web** (bài báo, mã mở, dữ liệu 2023–2026):
   - ghi link, năm, kết quả chính, giấy phép;
   - nhóm chỉ dùng CC BY / BY-SA / CC0; NC thì chỉ đo và phải hỏi trước;
   - phân biệt bằng chứng với suy đoán.
7. **Ràng buộc nộp:** CPU 4 nhân, RTF phần thêm P4 ≤ 0,06 (hiện dùng +0). Mô hình nền lớn phải là bản đã huấn luyện sẵn, chỉ tinh chỉnh / học đầu nhỏ. GPU (≈ 1 card 11 GB) chỉ dùng để học.
8. Viết tiếng Việt, ngắn, nhiều số.

## 5. Sản phẩm mỗi agent: `lanes/P4/nghien_cuu_1111/<khoá>.md`

Các mục:
- **Chẩn đoán từ số có sẵn:** lỗ ở đâu, bao nhiêu điểm.
- **Ý tưởng** (2–4, xếp hạng).
- **Cơ chế.**
- **Bằng chứng:** tài liệu + thăm dò.
- **Khác gì các hướng đã đóng.**
- **Cách làm trong khung P4:** dữ liệu, OOF theo fold người nói, RTF CPU, GPU-giờ.
- **Ước lượng tăng điểm,** có căn cứ, kèm xác suất đạt ngưỡng P0.
- **Cổng đo đặt trước:** thành / bại, ≥ 2 seed hoặc dải đuôi 0,2–2 %.
- **Rủi ro.**
- **Kết luận:** rất hứa hẹn / đáng thử / thấp.

Tin nhắn cuối (≤ 250 từ): hướng tốt nhất, ước lượng, chi phí, đường dẫn tệp.

## 6. 10 khoá
| khoá | requirement | đề bài |
|---|---|---|
| m01_nen_vi | 7a vi | Biểu diễn / mô hình nền mới cho tiếng Việt trong RTF 0,06: SSL đa ngữ mới, encoder có tiếng Việt, tinh chỉnh khác LoRA hiện tại, mô hình partial-spoof / splice 2024–2026. Đối chiếu khung FT-4v. Ước lượng trần thực. |
| m02_duoi_vi | 7a vi + ngân sách vu oan vi | ~15 tệp thật YouTube giữ ngưỡng vi. Kiểm định (meta, điểm, đặc trưng tín hiệu; KHÔNG bộ nghe): các tệp này có thật sự chứa vết cắt / biên tập (jump cut, nhạc chèn) không? Nếu có thì đây là câu hỏi nhãn / nguồn cho P0 (giống VSS). Nếu không thì cơ chế nào hạ đỉnh giả mà không hạ mốc thật. |
| m03_xoa_tinhieu | 7b vi / en, Req 10 xoá | Họ tín hiệu MỚI cho mối xoá, ngoài các họ đã đóng: đồng phát âm / chuyển tiếp âm vị, liên tục F0 / năng lượng qua mối, căn chỉnh cưỡng bức rẻ (RTF), mô hình ngôn điệu học sẵn… Đo AUC ở mức ỨNG VIÊN (không phải mốc biết trước) trên OOF có sẵn. |
| m04_xoa_dulieu | 7b vi / en | Dữ liệu học xoá có khớp cách người thật cắt không: bộ sinh đặt mối trong lời, người thật cắt trong lặng 84–97 %. Phân bố mối, độ dài lặng, crossfade. Mục tiêu học (kênh xoá FT, HGB, nhãn đỉnh lệch). Đề xuất dữ liệu + mục tiêu có cơ sở định lượng. |
| m05_req10 | Req 10 ghép vi / en | Ghép en 76,2 → 78 (thiếu ~18 thao tác), vi 52,7. Tách lại tổn thất trên vft4v 3 seed và @ 0,5 % khi có. Hướng ngoài k07: mốc từ cột 4 «trong đoạn ghép», cặp mép, độ rộng dòng… Phần nào phụ thuộc 7a. |
| m06_vuoan | ngân sách 0,5 %/kênh + Req 4 phần P4 | Vu oan 03 vi (a) 3,5–4,1 %, (b) 1,1–1,4 %; en đã xử lý 1,2–1,8 %. Phân rã theo nguồn / kênh / loại đỉnh. Hiệu chuẩn theo nguồn hợp lệ? Phối hợp âm cứng P2 (`lanes/P2/CLAUDE.md`). Việc gì cần P0 quyết (VSS…). |
| m07_vang | điều kiện vang | ×0,00–0,43. Chẩn đoán k02 / k03: FT-4v còn tín hiệu, TCN và verify chết. Cơ chế MỚI ngoài các hướng đã đóng (xem §2). Tài liệu 2023–2026 về phát hiện splice / deepfake dưới vang. Ước lượng thực tế ×0,6 có khả thi không. |
| m08_kenh | điều kiện kênh app + ồn 10 dB | (1) **Kiểm bitrate** từng cấu hình app (`experts/P4/sinh_dieu_kien_kenh.py`, `v6.phone.channels` của P0, chỉ đọc), áp luật < 24 kbps chỉ báo riêng ⇒ ô nào thực sự tính. (2) Hướng mới cho phần còn tính (khác k04). (3) Ồn 10 dB sát 0,6. |
| m09_suatay | tập sửa tay ≥ 60 % | (1) Kế hoạch đo vft4v trên `p4_suatay_claude` (chỉ báo, dùng OOF có sẵn nếu có). (2) Vì sao k09 làm vu oan bản rút lặng tăng: tách dấu công cụ cắt khỏi khoảng lặng bị rút tự nhiên. (3) Đường tới 150 ca người thật (`lanes/README.md`). |
| m10_tran | mọi chỉ tiêu chưa đạt | Ước lượng TRẦN và khả thi từng chỉ tiêu bằng oracle / phân rã trên OOF có sẵn: «nếu verify hoàn hảo», «nếu ngưỡng không bị đuôi giữ», «nếu đề cử đủ»… So với kết quả công bố (PartialSpoof, HAD, ADD 2023 Track 2, LlamaPartialSpoof…). Ra bảng: chỉ tiêu · hiện tại · trần trong khung · trần SOTA · khoảng cách · xác suất đạt. |

## 7. PHA CHẠY (11/11 ≈ 11:45 — Long: «cuda0 đang trống, queue toàn bộ job gpu vào đó đi»)
Từ đây các khoá được giao (m01, m03, m04, m05, m07, m08) **viết mã + xếp job thật** cho hướng tốt nhất trong tệp .md của mình, đúng cổng đã đặt trước ở đó.

**Hàng đợi** `experts/P4/dem/hang_doi_1111i.sh` (đang chạy, đừng sửa):
- **CHỈ GPU 0**; tối đa 4 job GPU cùng lúc; job CPU ≤ 5; tổng ≤ 9 process; CPU ≤ 700 %; lề VRAM 1 200 MiB.
- Job GPU phát trước.

**Xếp việc:** `experts/P4/dem/hang/cho/<ưu tiên>_<khoá>_<tên>.job`, phát theo thứ tự tên.
- Prefix: `00_` smoke ≤ 5 phút; `10_` cổng; `30_` chấm; `50_` chạy đủ.
- Đầu tệp:
  - `# ETA: <phút>`
  - `# GPU: <MiB thật>` (FT-4 học thật ≈ 2 200 MiB; eval / chambo ≈ 2 000–3 000)
  - `# DEP: <lệnh>` nếu chờ job khác
- Trong job: GPU là `cuda:0`; biến `$G` = chỉ số thật (0); OMP = 1; joblib `--jobs 1`.
- **Cổng:** job cổng tự kiểm thành / bại. ĐẠT thì tự tạo job `50_` / `30_` tiếp; BẠI thì tự ghi CONTEXT (`experts/P4/dem/ghi_context.py "§34 <khoá> … (tự ghi)" "<tóm tắt>"`) và dừng.
- **Ngoài hàng đợi** chỉ được chạy < 60 s, 1 luồng, không GPU.

**Chỉ ghi vào:**
- `experts/P4/n1111/<khoá>/` (mã: chép tệp có sẵn rồi sửa bản chép, KHÔNG sửa tệp có sẵn);
- `experts/P4/dem/hang/cho/`;
- `experts/P4/dem/N1111_<KHOÁ>.md` (bảng kết quả do job ghi);
- `experts/P4/oof/<khoá>_*.pkl`, `experts/P4/cache/n1111_<khoá>/`;
- tag mô hình mới bắt đầu bằng khoá.

**Đo:** ghep_thu / cham_bo_moi / bao_3_dong CHỈ bên trong job qua `bash .tmp_v6/wf/run_serial.sh`.
- Báo @ 0,5 %/kênh (`--f03 0.005`, thước chính thức) kèm dải 0,2–2 %.
- So với ĐÚNG seed nền (vft4v ↔ seed 0, vft4vs1 ↔ seed 1, vft4vs2 ↔ seed 2).
- ≥ 2 seed trước khi kết luận.

**Mọi luật §4.1–§4.3, §4.6–§4.7 vẫn giữ.** Không spawn agent, không kill process, không commit, không sửa CONTEXT trực tiếp.

**Ngân sách GPU mỗi khoá** theo ước lượng trong .md (cổng trước, chạy đủ chỉ khi đạt).
