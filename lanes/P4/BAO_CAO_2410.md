# P4 (Long) — Báo cáo 24/10/2026: gói `verify_v1` · độ bền · giải mã v2 · tệp dài

> Kèm gói nộp `experts/P4/verify_v1/` (mã + `card.json` theo commit; trọng số + OOF qua Drive: `VoiceAudit_dl/nop/P4_verify_v1_weights_oof_2410.tar.gz`: weights/ + oof_verify_v1.pkl + card.json + ghep_thu_p4_fcombo.md). Trả lời thư P0 24/10 (`supplement/P4.md`). Báo cáo trước: `lanes/P4/BAO_CAO_2110.md` (21–23/10).
> Mọi số ở **ngansach3** (0,5 %/kênh: `--f03 0.005 --freg 0.005 --fh 0.0025`) trừ khi ghi «F». OOF 5 fold theo người nói; ngưỡng = phân vị 99,5 % điểm max tệp thật cùng ngôn ngữ ở fold khác. Số tiếng Việt báo 3 dòng: (a) toàn bộ · (b) không VSS, ngưỡng từ tệp thật không VSS · (c) riêng VSS với ngưỡng của (b).

**Nhật ký cập nhật** (giờ máy UTC+7; mỗi lần sửa thêm một dòng):

| # | Ngày giờ | Mục | Nội dung |
|---|---|---|---|
| 1 | 24/10 18:46 | §1–§10 | bản nháp: gói verify_v1, 3 dòng, ghép thử, định vị, RTF, T4.5 cũ, mô phỏng, theo nguồn, giải mã τ 0,3 / ngân sách, T4.6 amilong; chỗ ⏳ chờ số |
| 2 | 24/10 18:48 | §10 | lệnh test đúng (`tests.test_score`, máy không có pytest) |
| 3 | 24/10 18:51 | §8 | H2 `r16saug25` T4.5 → đóng H2 |
| 4 | 24/10 19:01 | §1, §3 | T4.5 kênh ứng dụng + AMR-WB (`v6.phone.channels` của P0) |
| 5 | 24/10 19:07 | §1, §6, §7, §9, §10 | quét τ 0,1–0,5 → **τ 0,15**; T4.6 dev en; luật tệp dài `hx` đưa vào gói |
| 6 | 24/10 19:08 | đầu tệp, §2.4 | đường dẫn tar `_2410` + nội dung; trọng số 1,20 MB (sửa số cũ 1,36) |
| 7 | 24/10 19:14 | đầu tệp | thêm nhật ký này |
| 8 | 24/10 22:59 | §1, §7, §9 | **T4.6 bộ dev tiếng Việt tự cào** (52 đoạn dài, 8 kênh CC BY, chuỗi `v6/scrape` hệ thống) + chẩn đoán độ tách AUC |

## 1. Tóm tắt

| | kết quả | chỉ tiêu | đạt? |
|---|---|---|---|
| 7a ghép vi (a) / en | 0,598 → **0,648** / 0,784 → **0,828** | ≥ 0,80 | vi ✘, en ✔ |
| 7b xoá vi (a) / en | 0,197 → **0,272** / 0,348 → **0,390** | ≥ 0,65 | ✘ |
| Req 4 (a) vi / en | 7,0 → **6,6 %** / 3,8 → **3,6 %** | ≤ 3 % | ✘ (cả hệ thống) |
| vu oan kênh 03, dòng (b) | 8/570 → **6/570** (1,1 %) | không tăng | ✔ (điều kiện P0) |
| Req 10 ghép vi / en | 0,429 / 0,629 (G2 τ 0,15: 0,473 / 0,679) | ≥ 0,78 | ✘ |
| Req 11 IoU ghép vi / en | 0,596 / 0,652 (**G2 τ 0,15: 0,790 / 0,791**) | ≥ 0,80 | ✘ (sát, hụt ~0,01) |
| T4.6 tệp dài dev (amilong + 3 kênh en), ghép / xoá | 55 % / 21 % (luật tệp dài `hx`) | ≥ 60 % | ✘ (ghép sát) |
| T4.6 tệp dài dev **tiếng Việt** (8 kênh tự cào), ghép / xoá | 13 % / 0 % (xoá AUC ≈ 0,5: không có tín hiệu) | ≥ 60 % | ✘ |
| T4.5 vang / chồng điều kiện | ×0,00–0,14 | ≥ ×0,60 | ✘ (cả hệ thống: tầng đề cử fuse1 sập) |
| T4.5 ồn 25 dB / Opus / MP3 | ×0,71–1,00 | ≥ ×0,60 | ✔ |
| T4.5 WhatsApp-Telegram / AMR-WB | ×0,61–0,93 | ≥ ×0,60 | ✔ |
| T4.5 ghi cuộc gọi / VoLTE / Zalo tin nhắn | ×0,26–0,80 (hụt ở xoá, thay vi) | ≥ ×0,60 | ✘ |
| RTF gói (không tính XLS-R + fuse1) | 0,0013 | ≤ 0,06 | ✔ |

Đọc nhanh: `verify_v1` thắng nền ở mọi ô sạch với CI dương, không tăng vu oan; chưa chạm chỉ tiêu tuyệt đối nào trừ 7a en. Hai lỗ lớn nằm **ngoài tầng P4**: vang (fuse1 không còn đề cử đỉnh) và VSS (một kênh, một fold).

## 2. Gói `verify_v1` (H1 — kiểm chứng viên hai tầng)

fuse1 đề cử ≤ 8 đỉnh / kênh / tệp; HGB chấm lại từng đỉnh bằng 44 đặc trưng hai phía tính từ wav (sàn nhiễu 8 dải, MFCC, F0, gián đoạn mẫu, flux, VAD, RMS, khung XLS-R trái / phải, độ bất ngờ Ridge, điểm fuse1 quanh đỉnh). Ghép = trung bình logit 3 seed; xoá = HGB cân lớp trộn logit với cột 1 của fuse1.

**Phụ thuộc:** gói **dựng trên đề cử của fuse1** (cột `ctx.p6`) — P0 học lại fuse1 (FT-2 / TCN) thì phải học lại gói (`python -m experts.P4.verify_v1.train_final`, 88 s CPU) và chấm lại OOF. Khung XLS-R + fuse1 cho bộ mới tự trích bằng mã `lane/p1` @ `554b7a1` (chỉ đọc), checkpoint theo fold từ `du_lieu_P1.tar` / `du_lieu_P2.tar` trên HF `kimlam1410/VoiceAudit_testD` (`ft_ft2_f0…f4.pt`, `tcn_tcn_reg_f0…f4.pt`, `_pca64.npz`); kiểm 30 tệp: z tương quan 1,0000, |Δ max fuse1| trung vị 0,0002.

### 2.1 Ba dòng tiếng Việt (`experts/P4/dem/bao_3_dong_{he_thong,p4_fcombo}_{ns3,F}.md`)

| điểm | dòng | vu oan 03 tệp thật | Req 1 | Req 2 | Req 4 | 7a | 7b |
|---|---|---|---|---|---|---|---|
| ns3 | (a) nền → verify_v1 | 37/924 → **33/924** | 0,482 → 0,510 | 0,388 → 0,428 | 0,070 → **0,066** | 0,598 → 0,648 | 0,197 → 0,272 |
| ns3 | (b) | 8/570 → **6/570** | 0,509 → 0,546 | 0,411 → 0,464 | 0,058 → 0,054 | 0,568 → 0,644 | 0,320 → 0,373 |
| ns3 | (c) | 33/354 → 30/354 | 0,502 → 0,528 | 0,442 → 0,487 | 0,105 → 0,096 | 0,663 → 0,702 | 0,299 → 0,328 |
| F (tham khảo) | (a) | 43/924 → 54/924 | 0,546 → 0,580 | 0,491 → 0,545 | 0,101 → 0,113 | 0,631 → 0,681 | 0,262 → 0,322 |
| F | (b) | 12/570 → 13/570 | 0,565 → 0,607 | 0,497 → 0,559 | 0,075 → 0,079 | 0,619 → 0,686 | 0,329 → 0,401 |
| F | (c) | 38/354 → 49/354 | 0,575 → 0,600 | 0,574 → 0,627 | 0,164 → 0,195 | 0,703 → 0,723 | 0,326 → 0,355 |

Ở F vu oan tăng (a) 4,7 → 5,8 % → điểm F không dùng để chốt (ngansach3 ràng buộc, theo thư P0).

### 2.2 Ghép thử chính thức (`experts/P4/verify_v1/ghep_thu_p4_fcombo.md`) và bootstrap (`BOOT_fcombo_v_vbal.md`, 1 000 lần theo người nói, ghép cặp)

| | Req 1 | Req 2 | Req 4 | 7a | 7b | FA kênh 03 |
|---|---|---|---|---|---|---|
| vi nền → mới | 0,482 → 0,510 | 0,388 → 0,428 | 7,0 → 6,6 % | 0,598 → 0,648 | 0,197 → 0,272 | 4,0 → 3,6 % |
| en nền → mới | 0,620 → 0,657 | 0,552 → 0,606 | 3,8 → 3,6 % | 0,784 → 0,828 | 0,348 → 0,390 | 1,8 → 1,7 % |

Δ (CI 95 %): vi 7a +0,050 [+0,039, +0,072], 7b +0,075 [+0,047, +0,146], FA −0,004 [−0,007, 0,000]; en 7a +0,044 [+0,028, +0,060], 7b +0,042 [+0,012, +0,071], FA −0,002 [−0,009, +0,005]. CI chưa tính phương sai do **chọn** biến thể (~6 biến thể H1 trên cùng OOF).
**Ô tụt > 5 điểm:** `may_chen` vi 0,77 → 0,69 (n 13), `may_thay` vi 0,78 → 0,67 (n 18) — **P0 coi là nhiễu** (thư 24/10 mục 5): ~1–2 tệp mỗi ô, thuộc kênh P5.
**T4.9 đối chứng:** benign vi 7,0 % (fuse1 6,7), en 1,9 % (1,9); tệp chỉ có thao tác 02 vi 2,5 % (2,0), en 1,5 % (1,2).

### 2.3 Định vị (Req 10 / 11 tách kênh, `DINH_VI_fcombo_v_vbal.md`)
Req 10 ghép vi 0,352 → 0,429, en 0,531 → 0,629; xoá vi 0,117 → 0,170, en 0,214 → 0,247; Req 11 IoU ghép vi 0,513 → 0,596, en 0,595 → 0,652 (mọi Δ CI dương). Với xoá, «bắt đúng» đã đòi mối nối trong 0,5 s → **Req 10 xoá ≡ recall xoá**; muốn tăng Req 10 xoá phải tăng recall, không phải sửa giải mã.

### 2.4 RTF và bộ nhớ (`python -m experts.P4.verify_v1.do_rtf`)
300 s nối từ 60 wav natvi, 4 luồng, không CUDA, đã làm nóng: **0,39 s → RTF 0,0013** (không p6: 0,0011). Không tính XLS-R và fuse1 (của hệ thống). Chi phí theo số đỉnh (≤ 8 / kênh), gần như không theo độ dài. Trọng số 1,20 MB.

## 3. Độ bền T4.5 — điều kiện áp **sau khi sửa** (`DIEU_KIEN_{fuse1_H1thuoc,verify_v1,acombo}.md`)

Cùng 120 tệp nguồn / ô; tỉ lệ so mức gốc (chỉ tiêu ≥ ×0,60). Mức gốc verify_v1: vi thay / chèn / xoá 50 / 53 / 14 %, en 77 / 83 / 26 %.

| điều kiện | fuse1 | verify_v1 | acombo (H1 học có tăng cường) |
|---|---|---|---|
| vang RT60 0,3 / 0,6 / 1,0 s | ×0,00–0,10 | ×0,00–0,14 ✘ | ×0,00–0,13 ✘ |
| chồng điều kiện | ×0,00–0,03 | ×0,00–0,04 ✘ | ×0,00–0,03 ✘ |
| ồn 10 dB | ×0,38–0,70 | ×0,42–0,78 (hụt xoá vi / en, chèn vi) | ×0,41–0,80 |
| ồn 25 dB / Opus 24k / MP3 32k | ×0,62–1,04 | ×0,71–1,00 ✔ | ×0,74–1,00 ✔ |

**Kênh ứng dụng (mã gốc `v6.phone.channels` của P0, 4 kênh `MAIN_PHONE` + AMR-WB 12,65; `p4_dieukien_kenh`, 4 760 tệp, ffmpeg 7.0.2 tĩnh có `libvo_amrwbenc`; `DIEU_KIEN_{fuse1,verify_v1}_kenh.md`; cùng 120 tệp nguồn / ô, kiem_bo + lockbox ĐẠT):**

| kênh (verify_v1, × so mức gốc) | vi thay | vi chèn | vi xoá | en thay | en chèn | en xoá | vu oan vi / en |
|---|---|---|---|---|---|---|---|
| `app_whatsapp_telegram` | ×0,78 | ×0,84 | ×0,88 | ×0,90 | ×0,93 | ×0,81 | 7 / 2 % |
| `amrwb_12` | ×0,75 | ×0,86 | ×0,82 | ×0,87 | ×0,82 | ×0,61 | 5 / 3 % |
| `app_goi_ghi_lai` | ×0,52 ✘ | ×0,70 | ×0,59 ✘ | ×0,76 | ×0,80 | ×0,42 ✘ | 4 / 2 % |
| `app_volte_ghi_cuoc_goi` | ×0,58 ✘ | ×0,70 | ×0,47 ✘ | ×0,76 | ×0,76 | ×0,42 ✘ | 4 / 1 % |
| `app_zalo_tin_nhan` | ×0,47 ✘ | ×0,48 ✘ | ×0,29 ✘ | ×0,70 | ×0,70 | ×0,26 ✘ | 2 / 3 % |
| *fuse1, cùng kênh* | ×0,46–0,78 | ×0,48–0,80 | ×0,31–0,92 | ×0,70–0,96 | ×0,69–0,97 | ×0,22–0,74 | 1–5 / 0–2 % |

Số tuyệt đối của verify_v1 ≥ fuse1 ở **mọi** ô (vd zalo vi thay 23 % so với 19 %, en thay 54 % so với 47 %). Hụt nằm ở **xoá** (cả hai ngôn ngữ) và ở hai kênh ghi cuộc gọi + Zalo tin nhắn — nền fuse1 hụt cùng các ô đó với tỉ lệ tương đương (giả thuyết, chưa kiểm: băng hẹp / khử ồn của kênh làm mờ mối nối ngắn). Vu oan tệp thật không tăng rõ (n 118–120 / ô).

**Đọc:** vang giết **cả hệ thống**. Tăng cường ở tầng kiểm chứng viên không cứu được vì **fuse1 không còn đề cử đỉnh** dưới vang. Muốn bền với vang phải học lại tầng đề cử (FT-2 / TCN) có tăng cường vang — việc của chủ fuse1, P4 không sửa.

## 4. Sửa tay mô phỏng và khác thiết bị (`MOPHONG_*`, nhãn **mô phỏng**, không thay ca sửa tay thật)

| | sạch vi 7a / 7b | sạch en 7a / 7b | sửa tay mô phỏng thay / chèn (vi · en) | khác thiết bị thay / chèn (vi · en) |
|---|---|---|---|---|
| fuse1 | 0,598 / 0,197 | 0,784 / 0,348 | 6 / 15 % · 9 / 11 % | 3 / 4 % · 4 / 4 % |
| **verify_v1** | **0,648 / 0,272** | **0,828** / 0,390 | 8 / 16 % · 13 / 14 % | 4 / 6 % · 6 / 6 % |
| gcombo (+ 2 957 ca «giống người») | 0,614 / 0,247 | 0,787 / **0,415** | **14 / 18 % · 24 / 27 %** | **15 / 13 % · 11 / 12 %** |

`gcombo` 3 dòng: (a) 31/924, 0,614 / 0,247; (b) 6/570, 0,609 / 0,370 (qua điều kiện (b)); (c) 28/354, 0,666 / 0,310. Tập học và bộ chấm mô phỏng dùng cùng bộ sinh (khác người / fold) → lạc quan. **Bản nộp giữ `verify_v1`;** `gcombo` là ứng viên thay khi có số sửa tay thật.

## 5. T4.1 / T4.2 theo nguồn (`THEO_NGUON_gt_p4_fcombo.md`)
Ghép cùng bản ghi: vi 41 → 48 % (n 1 208), en 66 → 76 % (n 981); khác bản ghi: vi 55 → 59 % (n 338), en 60 → 63 % (n 65). **Lỗ phủ:** mọi ca ghép natvi / naten đều cùng người → trục «khác người» của T4.1 chưa có dữ liệu.

## 6. Giải mã v2 (thư P0 mục 3; `experts/P4/giai_ma_v2.py`, `GIAI_MA_V2_gt_p4_fcombo_*.md`)
Dòng ghép lẻ (một đỉnh, rộng ~0,5 s) được mở theo vùng cột 4 «đoạn ghép» của fuse1 vượt τ và chứa đỉnh (≤ 5 s). Không tạo dòng mới → **tệp bị báo không đổi, vu oan cả 3 dòng không đổi**. G1 (nối dòng xoá) bỏ vì Req 10 xoá ≡ recall. G3 không làm (ràng buộc ≤ 2 đoạn / 16 s). Cách chạy: patch `fuse9.Ctx9.rows03` trong tiến trình đo, không sửa mã P0.

| τ | IoU ghép vi / en | Req 10 ghép vi / en | Req 11 chung vi / en | 7a vi / en | vu oan (a) / (b) / (c) |
|---|---|---|---|---|---|
| v1 (như P0) | 0,596 / 0,652 | 0,429 / 0,629 | 0,619 / 0,723 | 0,648 / 0,828 | 33/924 · 6/570 · 30/354 |
| ngân sách 0,5 % (gợi ý P0) | 0,602 / 0,652 | 0,448 / 0,644 | 0,623 / 0,723 | 0,648 / 0,825 | = |
| 0,5 | 0,724 / 0,741 | 0,469 / 0,669 | 0,717 / 0,778 | 0,643 / 0,820 | = |
| 0,4 | 0,732 / 0,751 | 0,470 / 0,675 | 0,723 / 0,785 | 0,643 / 0,818 | = |
| 0,3 | 0,773 / 0,774 | 0,472 / 0,676 | 0,754 / 0,800 | 0,642 / 0,816 | = |
| 0,2 | 0,787 / 0,786 | 0,473 / 0,679 | 0,766 / 0,807 | 0,642 / 0,815 | = |
| **0,15** | **0,790 / 0,791** | **0,473 / 0,679** | **0,768 / 0,810** | 0,641 / 0,813 | = |
| 0,1 | 0,788 / 0,794 | 0,472 / 0,676 | 0,766 / 0,812 | 0,640 / 0,811 | = |

τ theo ngân sách 0,5 % gần bằng max cột 4 trên tệp thật → hầu như không mở dòng nào. Ngân sách vu oan **không phải** thước đúng cho τ, vì G2 chỉ nới dòng đã có, không đổi tệp bị báo. Quét τ trên OOF cho một **vùng phẳng 0,1–0,2**; chọn **τ 0,15** ở giữa vùng (một tham số, đường cong trơn → lạc quan ít).
**Đề nghị P0 đưa G2 τ 0,15 vào `decode_file`:** Req 10 / 11 tăng, Req 4 không tăng ở cả 3 dòng (đúng điều kiện thư P0). IoU ghép vẫn hụt 0,80 ~0,01. 7a giảm nhẹ (−0,007 vi, −0,015 en) vì dòng rộng hơn đổi cách khớp. Bản cắm thẳng: `experts.P4.giai_ma_v2.decode_file_v2(p, th, dur, tau=0.15)` — cùng chữ ký `detect.decode_file` (+ `tau`), gọi bản gốc rồi nới dòng ghép.

## 7. T4.6 tệp dài — bộ phát triển (thư P0 mục 4)
`sinh_tep_dai.py` loại mọi kênh tập chấm `longvi` / `longen` (`supplement/kenh_tap_cham_long.md`, 47 kênh). `hosts_long_vi` không còn kênh dùng được → **chưa có bộ dev tiếng Việt** (cần tự thu). Bộ cào trên máy chỉ có 3 / 5 kênh `hosts_long_en` ngoài `longen` mà P0 liệt kê (thiếu `k3401`, `UCnjhMYHUcZMCfGbukz05DhA` — bản cào trên máy cũ hơn của P0). Bộ smoke cũ dùng nhầm kênh tập chấm → đã cách ly (`data_labels/_quarantine/p4_tepdai_smoke`).

| bộ | arm | ghép | xoá | vu oan tệp thật dài |
|---|---|---|---|---|
| `amilong` (80 tệp họp 64 s, ngoài tập khoá) | fuse1 | 33 % | 25 % | 2 / 25 |
| | verify_v1 | 44 % | **4 %** | **7 / 25** |
| | gcombo | 39 % | 2 % | 4 / 25 |
| `p4_tepdai_dev_en` (19 tệp nguồn 37–116 s: bài giảng / họp hội đồng thành phố, 57 sửa + 19 thật) | fuse1 | 21 % | 11 % | 2 / 19 |
| | verify_v1 | **71 %** | 11 % | 2 / 19 |
| | gcombo | 66 % | 5 % | 2 / 19 |

Chẩn đoán (amilong): 17 / 53 mối xoá fuse1 không đề cử; với mối fuse1 bắt được, kiểm chứng viên **hạ điểm**. Trên dev en (một người nói, micro gần) kiểm chứng viên **thắng lớn** ở ghép (71 % so với 21 %) và hoà ở xoá → cái hỏng là **âm thanh họp micro xa** (xoá), không phải độ dài tệp. Số nhỏ (n xoá 19, tệp thật 19): chỉ đủ chọn hướng.
**Dự phòng tệp dài (`tep_dai_du_phong.py`):** tệp > 30 s (dài hơn mọi tệp học) dùng điểm fuse1 qua ánh xạ phân vị sang thang verify_v1 (từ tệp thật cùng ngôn ngữ, fold khác) → ở ngưỡng ngân sách hành vi ≡ fuse1. `hx` = ghép verify + xoá fuse1; `hf` = cả hai cột fuse1. Tệp ≤ 30 s không đổi (số OOF natvi / naten giữ nguyên).

| bộ | arm | ghép | xoá | vu oan |
|---|---|---|---|---|
| `amilong` | hx | 44 % | 25 % | 7 / 25 |
| | hf | 33 % | 25 % | 2 / 25 |
| `p4_tepdai_dev_en` | hx | 71 % | 11 % | 2 / 19 |
| | hf | 21 % | 11 % | 2 / 19 |
| **gộp hai bộ** | verify_v1 | 51 / 92 = 55 % | 4 / 72 = 6 % | 9 / 44 |
| | **hx** | **51 / 92 = 55 %** | **15 / 72 = 21 %** | 9 / 44 |
| | fuse1 (= hf) | 26 / 92 = 28 % | 15 / 72 = 21 % | 4 / 44 |

**Chốt `hx`** (chọn trên bộ dev, không chạm `longvi` / `longen`): trội hơn verify_v1 ở cả hai bộ (xoá 6 → 21 %, ghép và vu oan bằng); so với fuse1 ghép +27 điểm, vu oan +5 / 44 tệp (không lencal; vu oan dư nằm ở amilong). **Đã đưa vào gói:** `score.py` — tệp > 30 s có `ctx.p6` thì cột xoá = p6 cột 1 qua ánh xạ phân vị (`weights/xoa_dai.json`, từ 1 618 tệp thật, theo `ctx.lang` vi / en, thiếu thì dùng chung). Tệp ≤ 30 s không đổi → OOF, `ghep_thu`, 3 dòng giữ nguyên. `test_score` có thêm ca tệp 32 s (ĐẠT); RTF 300 s 0,0013.
T4.6 chính thức (`longvi` / `longen`) chưa chạy — để P0 chạy một lần cho biến thể chốt này.

### 7.1 [#8 · 24/10 22:59] Bộ dev tệp dài **tiếng Việt** tự cào (`p4_tepdai_dev_vi`)
`hosts_long_vi` của nhóm không còn kênh dùng được (11/11 là `longvi`), và 19 kênh vi khác trong whitelist nhóm đều bị loại đúng luật (tôn giáo, trẻ em, truyền hình, không CC). Tự cào bằng **đúng chuỗi `v6/scrape` của hệ thống** (mã `lane/p2` @ `d9b9065`, chỉ đọc, trạng thái riêng ở `VoiceAudit_dl/he_thong_p2/`), 13 kênh mới không chuyên (lý do chọn: CONTEXT §15.A), ngoài `longvi`, ngoài tập khoá: gate 104/256 video CC BY → tải 28 → lọc 10 → **52 đoạn 30–119 s (1,01 h), 8 kênh**, 100 % CC BY, LID ≥ 0,9 (`data/scrape/hosts_long_vi_p4/`, có README). Bộ: 52 thay + 50 chèn + 50 xoá + 52 thật; `kiem_bo` + `lockbox` ĐẠT. Lệch chuỗi gốc: thiếu resemblyzer → filter C4 dùng MFCC; bỏ bước gom cụm người nói (người nói = kênh).

| ngưỡng | arm | ghép (n 102) | xoá (n 50) | vu oan (n 52) |
|---|---|---|---|---|
| ngansach3 chuẩn | fuse1 | 8 % | 0 % | 0 / 52 |
| | **verify_v1 = `hx`** | **13 %** | 0 % | 1 / 52 |
| | gcombo | 13 % | 0 % | 2 / 52 |
| từ tệp thật không VSS | fuse1 | 9 % | 14 % | 9 / 52 |
| | verify_v1 | 17 % | 6 % | 5 / 52 |

Độ tách (AUC mối nối ±0,5 s so với max tệp thật cùng bộ — **chỉ chẩn đoán**, `experts/P4/do_tach_dai.py`): ghép vi fuse1 0,65 → verify_v1 **0,74** (en 0,72 → 0,92); **xoá vi 0,47 / 0,49 = ngang đoán mò** (en 0,74 / 0,73; amilong ≈ 0,5 cả hai cột).
**Đọc:** (1) xoá trên tệp dài tiếng Việt **không có tín hiệu** ở cả hệ thống lẫn P4 → luật `hx` trung tính với vi, vẫn có lợi ở en / amilong → giữ. (2) Ghép vi: verify_v1 hơn fuse1 nhưng xa 60 %; mối nối thường là đỉnh cao nhất trong tệp (64–71 %) mà điểm chỉ ~0,4–0,6 × ngưỡng → phần lớn là **hiệu chuẩn** (ngưỡng từ clip ngắn natvi, bị VSS đẩy lên ở fold 1–4) — hạ ngưỡng thì vu oan tăng nhanh hơn phát hiện. (3) Vu oan 0–2 % ở ngưỡng chuẩn là nhờ ngưỡng cao, không phải vì tệp dài vi sạch. (4) 52 tệp thật / 8 kênh: đủ chọn hướng, không đủ chốt số.

## 8. Đã thử và đóng
- **H2 LoRA trên XLS-R** (`r16goc`, `r16s`, `r16sall`, `r16saug` p 0,6, `r16saug25` p 0,25 / 6 epoch): mọi biến thể dưới nền trên dữ liệu sạch. `r16saug25` (a) 7a 0,108 / 7b 0,126, (b) vu oan 5/570; T4.5 (`DIEU_KIEN_lora_r16saug25.md`): mức gốc chỉ 7–19 %, vang RT60 0,3 s ×0,00–0,22, ≥ 0,6 s ×0,00 → tăng cường trong bộ nạp **không** làm XLS-R + LoRA bền vang. **Đóng H2.**
- Tăng cường vang / ồn ở tầng kiểm chứng viên (`acombo`): không bền hơn (§3).
- H1 + 35 đặc trưng thêm (Praat, WORLD, MDCT, ENF, …): không hơn `verify_v1`.
- Nâng giới hạn đỉnh theo độ dài (8 / 16 s): không đổi gì trên tệp dài.

## 9. Giới hạn và việc tiếp
1. Gói dựng trên đề cử fuse1 → học lại khi fuse1 đổi; mối fuse1 bỏ sót (max < 0,02) thì gói không cứu được.
2. 40 % tệp natvi / naten gốc không có wav trong gói → OOF của chúng = fuse1.
3. Vang: cần tầng đề cử bền vang (chủ fuse1).
4. Tệp dài tiếng Việt (§7.1): ghép 13 %, **xoá không có tín hiệu** (AUC ≈ 0,5) — cần dữ liệu học tệp dài vi có xoá + hiệu chuẩn theo độ dài; xoá trên âm thanh họp micro xa vẫn yếu (21 %, = fuse1); T4.6 chính thức (`longvi` / `longen`) chỉ chạy một lần mỗi biến thể chốt — chưa chạy.
5. Trục «ghép khác người» (T4.1) chưa có dữ liệu.
6. Bài nghe mù VSS (thư P0 mục 6): chưa dựng lại, chưa gửi — chờ Long quyết.

## 10. Chạy lại
```
python -m experts.P4.verify_v1.tests.test_score          # DAT 24/10 sau khi cập nhật card.json
python -m v6.product.ghep_thu --name p4_fcombo --col ghep=experts/P4/verify_v1/oof_verify_v1.pkl:0 --col xoa=experts/P4/verify_v1/oof_verify_v1.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025
python -X utf8 experts/P4/bao_3_dong.py --bound gt_p4_fcombo [--F]
python -m experts.P4.giai_ma_v2 --bound gt_p4_fcombo --tau 0.15
python -m experts.P4.tep_dai_du_phong xuat ; python -m experts.P4.tep_dai_du_phong --bo amilong p4_tepdai_dev_en
python experts/P4/trich_khung.py chay --bo <bộ> --gpu ; python experts/P4/trich_khung.py gop --bo <bộ> ; python -m experts.P4.cham_bo_moi --bo <bộ> --ban fcombo
python -m experts.P4.do_dieu_kien --tag <tag> --bo <bộ> --oof <oof nat> <oof bộ> --rescore none ; python -m experts.P4.do_tep_dai --bo <bộ> --arms fuse1 fcombo hx hf
```
