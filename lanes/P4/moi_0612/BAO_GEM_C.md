# BAO_GEM_C — cổng đặt trước PP5 / PP7 (Gemini 11/12), viết 11/12 23:10, TRƯỚC mọi phép đo của luồng

Cổng gốc = CONTEXT #593 nguyên văn (không đổi):
- PP5 thác RTF: RTF cụm w2v-BERT + lưới giảm ≥ 6×, 7b vi lệch ≤ 0,004, tệp 01 +0.
- PP7 VoIP: tỉ số giữ vết qua chuỗi VoIP mô phỏng trên OOF +0,08 (thay) / +0,12 (xoá), kênh gốc tụt ≤ 0,003, tệp 01 +0.
Trượt ⇒ đóng, không chỉnh rồi chạy lại. Mọi số ngoài phần dưới đây là «độ nhạy, không đặt trước, không được chọn».

Số đã thấy trước khi đặt cổng: bảng N1211_R §1.1 (RTF thành phần, tệp vi 302 s), N1211_WG (nền thước: vi 7b 0,5688, tệp thật vi 13,7 / en 17,3), N1211_Y. Chưa thấy số nào của soup / Goertzel / cửa sổ 2,8 s / VoIP.

## PP5 — cách đo

Bản ứng viên (một bản, khai ở đây): **soup + cửa sổ 2,8 s + lọc sớm p85** (+ Goertzel thay lưới CHỈ khi vế (b) trùng 100 %).
- (a) Soup: với mỗi fold k, 3 checkpoint `m_w6b2{,_s1,_s2}_f{k}.pt` (kiểm trước: cùng khoá, cùng hình, cùng cấu hình K 6 / DOAN 6 / r 16 / α 32). Mỗi lớp LoRA thay bằng LoRA hạng 48 = nối [A_1; A_2; A_3], [B_1, B_2, B_3] / 3 ⇒ đúng ΔW = TB_s (α/r) B_s A_s. Đầu (head) mỗi seed học riêng từ đầu ⇒ không trộn được trọng số; bản = **thân soup + TB logit 3 đầu** (đầu rẻ, thân chạy 1 lần).
- (c) Cửa sổ: chấm lại hàng (a) tam_b2 với FT8_DOAN = 2,8 (mô hình giữ nguyên, học ở 6 s). Lọc sớm: điểm tầng 1 tại đỉnh = cột không LoRA (vi: logit nền + 1,0 · nanmean z(a2z, x1x, x1g); en: logit X0); ngưỡng θ theo (ngôn ngữ, fold k) = phân vị 85 % của max-tệp tầng 1 trên tệp thật không VSS các fold ≠ k (hàng (a)). Đỉnh < θ: không chạy LoRA (z của LoRA = NaN SAU khi chuẩn hoá z trên cột đầy đủ — như hằng số cố định lúc chạy thật).
- (b) Goertzel: hàm `goertzel_grid_phase_jump_16k` của Gemini, nguyên bản. So quyết định với MULCQG (cache, 79 ứng viên bộ r3_kiem, Z0 theo fold) và sự kiện LEN (40 / 40 tệp mỗi ngôn ngữ, bộ len_kiem, cùng hạt). «Trùng» = tồn tại MỘT ngưỡng cho quyết định trùng 79 / 79 và, với LEN, có / không sự kiện trùng 40 / 40 mỗi ngôn ngữ (ngưỡng oracle — cận trên rộng rãi). Không trùng ⇒ Goertzel là bộ dò mới, KHÔNG thay lưới trong bản ứng viên (lưới giữ nguyên RTF).
- RTF cụm (tường, tệp vi 302 s, số N1211_R §1.1) nền bản 1.2.0 = bg 0,057 + LoRA xoá 1 seed 0,614 + MULCQG 0,164 + LEN7V 0,393 = **1,228**. Mới = 0,057 + 0,614 × (tỉ lệ thời gian đoạn 2,8 s / 6 s, đo cùng máy cùng tiến trình) × (tỉ lệ đỉnh vi qua lọc sớm trên OOF) + lưới (Goertzel đo nếu trùng, không thì 0,557). Cổng: 1,228 / mới ≥ 6.
- 7b vi: thước cuối (bound `gt_p4_w6b2m3mulcqg_<tag>_<s>_ns005`, cột ghép fbgme3, MULCQG luật giữ, A1R học lại, LEN7V-R1 / LEN2), TB 3 nền. Cổng: |7b vi ứng viên − 0,5688| ≤ 0,004. Báo kèm (không cổng) so 1 seed (cùng chuỗi, tag g1).
- Tệp 01: tệp thật bị báo TB 3 nền, vi và en, ≤ nền (13,7 / 17,3).
- Báo kèm, không chọn: soup 6 s (tag gsp); soup đầu seed 0; soup đầu trộn trọng số.
- Ladder side-adapter: chỉ làm nếu (a)–(c) qua.

## PP7 — cách đo

- Chuỗi T_VoIP = `simulate_voip_chain_numpy` của Gemini nguyên bản (HPF 100 Hz → cổng lặng + CNG → PLC 2 % khung 20 ms → libopus `-application voip` 14 kbps), rng hạt theo md5(id). ffmpeg máy không có bộ mã AMR-WB ⇒ chỉ Opus-SILK.
- Tập: OOF natvi (không VSS) / naten, cfg goc, KHÔNG tệp có host trong tập chỉ chấm (`b2.host_cam`); mẫu theo md5(id) cố định: tệp có mốc thay (ghép) / xoá + tệp thật.
- Hệ thống hiện tại = gói `p4_ghep_xoa_v1` (chỉ đọc, chép snapshot), `score_file(fold = fold người nói)` (mô hình fold, OOF), fuse1 / z của P0 bằng sản phẩm hệ thống `he_thong_p1` fold người nói (hàm `trich_khung`, fp32), cho bản sạch và bản qua T_VoIP.
- Bắt: mốc bắt nếu max cột (ghép cho thay, xoá cho xoá) trong ±0,5 s ≥ τ; τ theo (ngôn ngữ, cột) = phân vị 99,5 % max-tệp trên tệp thật sạch của mẫu. Tỉ số giữ vết = bắt qua T_VoIP / bắt sạch (thay, xoá riêng; vi, en riêng và gộp).
- Nền = tỉ số của hệ thống hiện tại. Cổng (bản học bất biến): tỉ số thay ≥ nền + 0,08 VÀ xoá ≥ nền + 0,12 (gộp vi + en), kênh gốc (thước cuối TB 3 nền, mọi chỉ tiêu 7a / 7b / 10P4 / 11P4 vi + en) tụt ≤ 0,003, tệp thật bị báo TB 3 nền ≤ nền.
- Trước khi học: ước GPU-giờ. > 20 ⇒ dừng, báo phiên chính.

### Sửa cách đo PP7 (11/12 23:40, TRƯỚC mọi số PP7)
- Không tái lập được fuse1 P0 theo fold cho bản VoIP: `he_thong_p1/.tmp_v6/cache/ft_ft2_f{k}.pt` không còn (FT-2 theo fold xoá 18/11). Dùng mô hình cuối sẽ lộ nhãn trên OOF.
- ⇒ fuse1 = OOF fuse1 của BẢN SẠCH cho cả hai bản. Mọi thành phần P4 (FT-4v, FT-2 của gói, verify, z, TR3, bg, H6, LoRA xoá, lưới) chạy trên âm VoIP. Tỉ số đo được là CẬN TRÊN của hệ thống (phần P0 không bị VoIP làm hỏng). Cổng giữ nguyên, áp lên cùng phép đo này.
- (11/12 23:55, trước mọi số tỉ số) τ: OOF gói (30/11) là bản chưa có lưới, thang đo cột xoá lệch đường chấm 1.2.0 (thử khói 1 tệp xoá: max 0,99 vs OOF 0,53) ⇒ τ lấy từ CHÍNH đường chấm: phân vị 98 % («higher», hạng 3 / 150) max-tệp trên 150 tệp thật SẠCH mỗi ngôn ngữ (en chỉ có 108); 50 tệp thật đầu có thêm bản VoIP (đếm tệp thật bị báo).
