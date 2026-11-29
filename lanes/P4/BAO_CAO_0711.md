# P4 (Long) — Báo cáo 07/11/2026: tập học tệp dài tiếng Việt · bộ nghe mù VSS bản 2 · đề xuất bậc «nối khớp»

> Tiếp `BAO_CAO_2410.md` và `NGHIEN_CUU_2510.md` §8. Gói nộp **không đổi**: vẫn `experts/P4/verify_v1/` (tar `VoiceAudit_dl/nop/P4_verify_v1_weights_oof_2410.tar.gz`, sha `49591cf4…`).
> Mọi số ở **ngansach3** (0,5 %/kênh). OOF 5 fold theo người nói. Số tiếng Việt báo 3 dòng bằng `experts/P4/bao_3_dong.py`.

## 1. Tóm tắt

| Việc | Kết quả |
|---|---|
| Tập HỌC tệp dài tiếng Việt (`p4_hoc_tepdai_vi`, CONTEXT §17.3) → kiểm chứng viên `tvcombo` | **Không thay `verify_v1`.** Ghép tệp dài en tăng (dev 71 → 84 %, amilong 44 → 56 %) nhưng clip sạch vi tụt (7a 0,648 → 0,630, Req 4 6,6 → 7,3 %), xoá tệp dài vi vẫn 0 %. **Đóng hướng.** |
| Bộ nghe mù VSS bản 2 (thư P0 mục 6.1) | Dựng xong, mã kiểm **ĐẠT cả 7 điều kiện**: 84 đoạn (bị báo 33 · đối chứng âm khớp 33 · đối chứng dương 18). Thư mục gửi Nhật ở ngoài kho. **Chưa gửi.** |
| T4.7 sửa tay, người sửa Claude (P0 cho phép) | **153 ca** `p4_suatay_claude`; `verify_v1` bắt vi 16 % / en 43 % (chỉ tiêu ≥ 60 %) — §3b |
| Đề xuất 2210 | Đã chép nguyên văn tiêu chí nghe của P0 (điều kiện P0 đặt trước khi gửi bộ nghe). |
| Đề xuất mới `lanes/DE_XUAT/0711_P4_bac-noi-khop.md` | Thêm bậc «nối khớp dạng sóng» vào bộ chấm, báo 7b theo bậc, xin P0 cân nhắc học lại FT-2 cho mối nối. |

## 2. Tập học tệp dài tiếng Việt → `tvcombo`

**Vì sao:** xoá trên tệp dài vi không có tín hiệu (AUC ≈ 0,5 ở cả fuse1 và `verify_v1`, BAO_CAO_2410 §7); kiểm chứng viên chỉ học clip 3–28 s.

**Dữ liệu:** 60 đoạn dài mới (66,7 phút, 8 kênh CC BY), cào bằng chuỗi `v6/scrape` của hệ thống ngày 24–25/10 (CONTEXT §17.2). Loại 47 kênh tập chấm `longvi` / `longen` và 8 kênh của bộ dev `p4_tepdai_dev_vi` (`experts/P4/kenh_loai_hoc_tepdai_vi.md`). Sinh bằng `sinh_tep_dai --moi-tep 3`, 3 seed (11 / 12 / 13), mỗi seed một tiền tố id (`p4h1` … `p4h3`, cờ mới `--tien-to`, `--khong-that`), gộp thành `data_labels/v6/p4_hoc_tepdai_vi`: **589 bản ghi** (xoá 172, thay 178, chèn 179, thật 60). `kiem_bo --moi` ĐẠT, `lockbox` ok. Khung XLS-R + fuse1 tự trích (`trich_khung.py`, GPU, RTF 0,029). Học: `cham_bo_moi --ban tvcombo --them-hoc p4_hoc_tepdai_vi --cham-nat` (chuỗi `experts/P4/dem/run_tdvi.sh`).

**Clip sạch (ghép thử chính thức, `ghep_thu_p4_tvcombo.md`):**

| | nền fuse1 | `verify_v1` | `tvcombo` |
|---|---|---|---|
| vi 7a / 7b | 0,598 / 0,197 | **0,648** / 0,272 | 0,630 / **0,282** |
| en 7a / 7b | 0,784 / 0,348 | **0,828 / 0,390** | 0,828 / 0,370 |
| Req 4 vi / en | 7,0 / 3,8 % | **6,6 / 3,6 %** | 7,3 / 3,6 % |

**Tiếng Việt 3 dòng** (`bao_3_dong_p4_tvcombo_ns3.md`):

| dòng | `verify_v1` vu oan · 7a · 7b | `tvcombo` vu oan · 7a · 7b |
|---|---|---|
| (a) toàn bộ | 33/924 · 0,648 · 0,272 | 39/924 · 0,630 · 0,282 |
| (b) không VSS | 6/570 · **0,644** · 0,373 | 7/570 · 0,600 · **0,399** |
| (c) riêng VSS | 30/354 · 0,702 · 0,328 | 35/354 · 0,682 · 0,337 |

**Tệp dài (T4.6 bộ dev, không lencal; `TEP_DAI_*.md`)**, ghép / xoá / vu oan tệp thật:

| bộ | `verify_v1` + luật `hx` (gói) | `tvcombo` |
|---|---|---|
| `p4_tepdai_dev_vi` (102 / 50 / 52), ngưỡng chuẩn | 13 % / 0 % / 1 | 14 % / 0 % / 0 |
| `p4_tepdai_dev_vi`, ngưỡng không VSS | 16 % / 14 % / 11 | 17 % / 10 % / 7 |
| `p4_tepdai_dev_en` (38 / 19 / 19) | 71 % / 11 % / 2 | **84 %** / 5 % / 2 |
| `amilong` (54 / 53 / 25) | 44 % / 25 % / 7 | 56 % / 4 % / 9 |

**Đọc:**
1. Học thêm tệp dài **không tạo ra tín hiệu xoá trên tệp dài tiếng Việt** (0 % ở ngưỡng chuẩn; ở ngưỡng không VSS 10 % so với 14 % của `hx`). Cùng kết luận §19–§20 của CONTEXT: mối xoá trong âm thanh tự nhiên dài không tách được bằng đặc trưng hiện có.
2. Ghép trên tệp dài tiếng Anh tăng rõ (dev en 84 %, qua mốc 60 % trên bộ dev), nhưng bộ dev nhỏ (38 ca) và không lencal. Dev vi, chính bộ cần cứu, gần như không đổi.
3. Trên clip sạch, `tvcombo` thua `verify_v1` ở 7a vi (−0,018; dòng (b) −0,044), 7b en (−0,020) và Req 4 vi (+0,7 điểm; vu oan 03 dòng (a) 33 → 39 tệp). Không qua tiêu chí ghép (CHUNG §3.3: Req 4 không tăng).
4. **Một lựa chọn để P0 cân nhắc, P4 chưa làm:** chỉ dùng mô hình `tvcombo` cho cột ghép của tệp > 30 s (giống luật `hx` cho cột xoá). Clip sạch không đổi, ghép tệp dài en tăng 12–13 điểm, đổi lại vu oan amilong 7 → 9 / 25 và gói phải mang thêm một bộ trọng số. Lợi nhỏ, số dev ít; P4 không đưa vào gói khi chưa có T4.6 chính thức có lencal.

## 3. Bộ nghe mù VSS bản 2 (thư P0 mục 6.1)

**Mã:** `experts/P4/bo_nghe_vss.py` (viết lại). Ba nhóm, cùng một hàm cắt (cửa sổ ≤ 4 s quanh mốc, fade 30 ms, không chuẩn hoá âm lượng):
- **bị báo:** chỗ tệp thật gốc VSS bị kênh ghép / xoá báo (fuse1, ngưỡng 0,5 %). Hệ thống hiện tại cho **34 dòng trên 33 tệp** (đúng 33 tệp của danh sách P0). Bỏ chỗ trùng (cùng `host_file`, |Δt| < 0,5 s) còn **33 đoạn**. Bộ cũ ngày 22/10 có 31 đoạn; chưa rõ vì sao bộ cũ ít hơn 2.
- **đối chứng âm (33):** mỗi đoạn bị báo một đối chứng, lấy từ tệp thật VSS không bị báo, cùng kênh, ưu tiên cùng tập. Cùng độ dài đoạn, cùng vị trí mốc trong đoạn. Mốc đặt ở chỗ ngừng ≥ 0,15 s (ưu tiên) hoặc mép từ, lấy từ `vss_hosts_words.jsonl`.
- **đối chứng dương (18):** tệp sửa nền VSS có đúng một mối xoá đã biết, 9 `xoa_loi` + 9 `xoa_loi_ky`, mối xoá ở tâm đoạn. `host_file` khác mọi đoạn bị báo và đối chứng âm.
- Mỗi chỗ chỉ một lần (không hai đoạn chồng nhau trong cùng tệp); tên ẩn danh mới `N001`–`N084`, xáo thứ tự; khoá mới `experts/P4/nghe_vss_khoa.csv`; phiếu trống.

**Kiểm bằng mã** (chỉ in số đếm và đạt / không đạt, không in id hay nhóm): 7/7 ĐẠT — mỗi đoạn bị báo đúng một đối chứng âm · đối chứng âm cùng kênh, tệp không bị báo, cùng độ dài, cùng vị trí mốc · mốc ở chỗ ngừng hoặc mép từ · nhóm dương 15–20 đoạn, đủ mức thường + kỹ · mối xoá nằm trong đoạn, host khác · không chồng chỗ · tên liên tục, không trùng.

**Giữ kín:** `.git/info/exclude` có `experts/P4/nghe_vss/`, `experts/P4/nghe_vss_khoa.csv`, `experts/P4/_quarantine/` và **`experts/P4/bo_nghe_vss.py`**. Mã dựng bộ có seed cố định, ai có dữ liệu chạy lại là ra khoá, nên chỉ commit sau khi P0 nhận đủ hai phiếu. Bộ và khoá cũ chuyển vào `experts/P4/_quarantine/*_20261107_211606`, không xoá.

**Thư mục gửi Nhật (ngoài kho):** `VoiceAudit_dl/gui_nghe_vss/`, chỉ gồm `am_thanh/N001.wav` … `N084.wav` và `phieu_nghe.csv` trống. Cột phiếu: `ma`, `nghe_thay_vet_cat (co / khong / khong_chac)`, `tieng_la (nhac_hieu / cuoi_vo_tay / doi_nguoi_noi / doi_micro_nen / khac)`, `ghi_chu`.

**Lời dặn người nghe** (chép kèm khi gửi; nội dung theo thư P0 mục 6.1, không nói tỉ lệ các nhóm):
> Nghe từng tệp trong `am_thanh/` bằng tai nghe, phòng yên tĩnh, mỗi đoạn tối đa 3 lần; chỉ nghe, không dùng ảnh phổ hay công cụ phân tích. Mỗi đoạn ghi vào `phieu_nghe.csv`: có nghe thấy vết cắt / nối không (`co` / `khong` / `khong_chac`); nếu có tiếng lạ thì ghi loại (`nhac_hieu`, `cuoi_vo_tay`, `doi_nguoi_noi`, `doi_micro_nen`, `khac`). Ghi ở `ghi_chu` của dòng đầu: bạn đã từng thấy danh sách đoạn bị báo hay kết quả phân tích VSS chưa. Nộp phiếu thẳng cho P0, không gửi cho người nghe kia, không đưa lên git.

**Thứ tự P0 yêu cầu:** (1) commit + push riêng `lanes/DE_XUAT/2210_P4_vss-mot-fold.md` (đã có tiêu chí nguyên văn) lên `lane/p4`; (2) Long gửi thư mục trên cho Nhật qua Drive, Long tự nghe cùng bộ; (3) hai người nộp phiếu cho P0; (4) chỉ khi P0 báo đã nhận đủ hai phiếu: mở khoá, tính k/n từng nhóm, Newcombe, kappa, kết luận theo tiêu chí, rồi mới mở `P4_Long_33_tep_VSS_mo_sau_khi_nghe.md`.
**Lưu ý cho phiếu của Long:** Long đã thấy một phần danh sách bị báo (bảng chẩn đoán 21/10, phân tích 23/10, CONTEXT §9), nên phải ghi «có thể đã thấy một phần danh sách bị báo».

## 3b. T4.7 sửa tay — người sửa là Claude (P0 cho phép 07/11, theo lời người dùng)

**Nhãn:** bộ riêng `data_labels/v6/p4_suatay_claude` (153 ca), `meta.source_edit = "claude_quy_trinh_tay"`, `nguoi_sua = "claude"`. **Không** phải «người ngoài nhóm» như `lanes/P4/DU_LIEU.md` §1 ghi — P0 quyết có tính vào mốc 150 ca hay không. Bộ `p4_suatay` (người thật) vẫn để trống cho gói giao việc `VoiceAudit_dl/goi_sua_tay/`. Chỉ chấm, không học.

**Quy trình (giống một người sửa bằng Audacity, không phải bộ sinh ngẫu nhiên):**
1. Tệp gốc: 160 tệp thật `nguyen_ban` natvi / naten (không VSS, 4–20 s, qua Guard tập khoá), mỗi tệp gốc 2 tệp nguồn cùng người nói (`experts/P4/goi_sua_tay.py`, cùng gói giao cho người thật).
2. Lời + mốc từng từ: tiếng Việt **VietASR Zipformer** (`csukuangfj/sherpa-onnx-zipformer-vi-2025-04-20`, sherpa-onnx, CPU) — tốt hơn hẳn wav2vec2 có sẵn; tiếng Anh whisper-small.
3. Chọn chỗ sửa **theo nghĩa**: Claude đọc lời từng tệp, chọn từ / cụm để xoá, thay, chèn sao cho câu sau sửa vẫn mạch lạc và đổi nghĩa (bỏ / thêm phủ định, đổi tên, đổi số, bỏ mệnh đề…); thay / chèn lấy lời từ tệp nguồn (~70 %) hoặc chính tệp (~30 %); một nửa 1–3 từ, nửa còn lại cụm / mệnh đề. Kế hoạch từng ca có ghi ý đồ: `VoiceAudit_dl/goi_sua_tay/_claude/ke_hoach.json`.
4. Thao tác: cắt cứng tại ranh giới từ (Delete / Paste của Audacity), mép cắt đặt ở chỗ năng lượng thấp nhất ngay trước từ kế tiếp (như nhìn dạng sóng); ~50 % ca «làm mượt» fade 10 ms hai mép. Xuất wav 16 kHz + nhãn Audacity → `sua_tay.py --bo p4_suatay_claude --nguon-sua claude_quy_trinh_tay`. Mã: `experts/P4/claude_sua_tay.py`, chuỗi `experts/P4/dem/run_suatay_claude.sh`.
5. 160 → **153 ca**: bỏ 7 ca có đoạn dán < 0,1 s (một từ ngắn, đa số «không»), đúng luật ≥ 0,1 s. `kiem_bo --moi` ĐẠT, `lockbox` ok.

**Kết quả** (ngansach3, ngưỡng từ tệp thật fold khác, OOF theo fold người nói; `MOPHONG_fcombo_p4_suatay_claude.md`):

| | vi thay | vi chèn | vi xoá | en thay | en chèn | en xoá | vi chung | en chung |
|---|---|---|---|---|---|---|---|---|
| fuse1 (hệ thống) | 2/26 = 8 % | 3/21 = 14 % | 2/26 = 8 % | 8/26 = 31 % | 13/27 = 48 % | 5/27 = 19 % | 7/73 = 10 % | 26/80 = 33 % |
| **verify_v1** | 4/26 = 15 % | 6/21 = 29 % | 2/26 = 8 % | 10/26 = 38 % | 16/27 = 59 % | 8/27 = 30 % | **12/73 = 16 %** | **34/80 = 43 %** |
| *so: natvi / naten (bộ sinh nhóm), verify_v1* | 62 % | 57 % | 31 % | 85 % | 87 % | 42 % | | |

**Đọc:** T4.7 (chỉ tiêu ≥ 60 %) **không đạt** ở cả hai ngôn ngữ. `verify_v1` hơn fuse1 ở 5/6 ô. Khoảng cách với bộ sinh của nhóm lớn nhất ở **ghép tiếng Việt** (15–29 % so với 57–62 %), nhỏ nhất ở **xoá tiếng Anh** (30 % so với 42 %). Cùng chiều với các bộ mô phỏng (§19.D: nối khớp xoá 0–7 %, ghép 11–30 %): khi mối nối đặt đúng vào khoảng lặng giữa hai từ, như người sửa thật làm, phần lớn mối nối không còn tách được khỏi tệp thật. Số nhỏ (21–27 ca / ô): khoảng tin cậy 95 % mỗi ô rộng khoảng ±15–20 điểm. Đây là bằng chứng thêm cho đề xuất `0711_P4_bac-noi-khop.md`.

**Kiểm chéo dữ liệu (07/11):** ở cả 153 ca, mốc trong nhãn khớp đúng chỗ cắt (lệch 0,0 ms; ca xoá có vùng khoanh = mối nối ± 0,25 s theo quy ước chung), và âm thanh ngoài vùng sửa trùng từng mẫu với tệp gốc → số thấp là bộ phát hiện bắt trượt thật, không phải lỗi dựng bộ.

## 3c. Đợt nghiên cứu 20 hướng (07–08/11) và hai thí nghiệm E1, E4

**Nghiên cứu** (`lanes/P4/NGHIEN_CUU_0711.md`, 20 tệp `lanes/P4/nghien_cuu_0711/h*.md`): không hướng nào mở đường tới 7b ≥ 0,65 hay gỡ được vang / kênh. 1 đáng thử hẹp (h05 lưới khung AAC), 10 đóng, còn lại thấp. Hai phát hiện chung: (1) ở bộ sạch, lỗ là **đuôi điểm cấp tệp** — biết vị trí thì AUC 0,82–0,99 nhưng ở ngân sách 0,5 %/tệp chỉ bắt 0–10 %; (2) **bộ sinh của nhóm cắt giữa dòng lời**: chỉ 1,0–16,2 % mối xoá natvi / naten nằm trong lặng (đo lại 08/11) — xem đề xuất `0711_P4_bac-noi-khop.md`.

**E1 — lưới khung AAC (bước 0, cổng): KHÔNG QUA, đóng h05** (`experts/P4/dem/E1_CONG.md`). Lưới chỉ thấy ở 32 % tệp xoá vss / 28 % voxp; ở ngưỡng max-cả-tệp nó bắt **19 %** [15 %, 24 %] mốc xoá mà verify_v1 sót (cần ≥ 25 %); RTF ≈ 0,5–0,7 (cần ≤ 0,02); tự vu oan VSS thật 5,9 % vì ngưỡng fold 0.

**E4 — vu oan trên tệp thật ngoài** (`experts/P4/dem/E4_THAT_NGOAI.md`; Common Voice vi CC0, FPT FOSD CC BY, VLSP2020 VinAI CC BY, Common Voice en CC0; 150 tệp / nguồn; VIVOS không dùng vì NC):

| | dòng (a) | dòng (b) |
|---|---|---|
| verify_v1, tiếng Việt (450) | **0 / 450** | 2 / 450 (0,4 %, đều VLSP) |
| fuse1, tiếng Việt (450) | 0 / 450 | 0 / 450 |
| verify_v1, tiếng Anh CV (150) | 2 / 150 (1,3 %) | 2 / 150 |
| *so: natvi tệp thật, verify_v1* | *33 / 924 (3,6 %)* | *6 / 570 (1,1 %)* |

→ Đúng dự báo đăng ký trước: vu oan tiếng Việt cao trên natvi **gắn với nguồn VSS**, không phải vu oan chung của mô hình trên lời thật tiếng Việt. Bằng chứng này độc lập với bài nghe mù. Giới hạn: lời đọc, ngắn, sạch; chưa có nguồn hội thoại / phát thanh ngoài để đối chứng.

## 3d. E2 (sửa thước), E3 (cổng cho học lại SSL), E6 (âm cứng ngoài), E4b (vu oan hội thoại) — 08/11

| việc | kết quả | tệp |
|---|---|---|
| E2a bậc «cắt giữa lặng» (S1 tâm lặng · S2 + qua 0 · S3 điểm im nhất · S4 crossfade 10 ms; seed B chỉ báo) | verify_v1 xoá **0–12 %**, ghép **6–20 %** (bộ sinh nhóm: xoá 31 / 42 %); S3 / S4 xoá 0 % ở seed A; bản «rút lặng» (01) vu oan en 3–13 %, vi 0 % | `experts/P4/dem/E2_SUA_THUOC.md` |
| E2b vang trước khi sửa | ghép S1 RT60 ≈ 0,9 s bắt 50 % (đuôi vang cụt); xoá 0–14 %; tệp thật đã vang 0/90 vu oan | như trên |
| E2c tách bước kênh (× so mức gốc, xoá) | NS 2 + AGC en ×0,55 (hại nhất) · AAC 32 ×0,65 · AMR-WB DTX ×0,65–0,76 · NS 1 ×0,77–0,82 | `DIEU_KIEN_verify_v1_tachkenh.md` |
| E3 bước 1: probe XLS-R đóng băng, âm khớp nguồn + độ dài ngừng + mức | xk xoá 0,892 · cắt-giữa-lặng xoá 0,888 · ghép 0,940 (mức + độ dài một mình 0,39–0,44) → **QUA** | `E3_CONG.md` |
| E3 bước 2: CE vs CE + loss đuôi (3 seed) | Δ TPR @ 0,5 % trung bình −2,8 / −2,7 / −4,7 điểm → **không qua** | `E3_BUOC2.md`, `BIEN_v2c.md`, `BIEN_v2t.md` |
| E6 học thêm 2 336 tệp thật ngoài làm âm (`amcombo`) | ≈ verify_v1 (vi 7a 0,640 vs 0,648; vu oan không đổi) → **đóng** | `E6_AM_NGOAI.md` |
| E4b vu oan hội thoại (verify_v1, dòng a) | DataHive cuộc gọi vi **thô 0/117** · YODAS2 YouTube vi **đã biên tập 3,7 %** · ICSI họp en micro xa **8 %** | `E6_AM_NGOAI.md` |

**Đọc cho P0:**
1. Bộ chấm hiện tại lạc quan: kiểu cắt của người thật (giữa lặng) cho 7b gần 0 — bậc này phải vào bộ chấm (đề xuất `0711_P4_bac-noi-khop.md`). Nhãn của «rút lặng» cần P0 chốt.
2. Thông tin về mối nối **có** trong biểu diễn SSL đóng băng (E3 bước 1) nhưng hai cách học trong tầm P4 (đầu biên CE, CE + loss đuôi) đều không biến nó thành TPR ở 0,5 %/tệp → con đường còn lại là học lại / tinh chỉnh tầng SSL (FT-3r) với dữ liệu cắt giữa lặng + vang trước khi sửa + bước NS / AGC thật, **không** dùng loss đuôi.
3. Vu oan tiếng Việt gắn với **nguồn đã biên tập** (VSS ≈ YODAS2 ≫ hội thoại thô ≈ lời đọc ≈ 0): nhiều khả năng là vết cắt thật của hậu kỳ — bằng chứng độc lập với bài nghe mù. Tiếng Anh: vu oan nằm ở họp micro xa (ICSI 8 %, khớp amilong).
4. Dữ liệu ngoài (5 agent, `lanes/P4/nghien_cuu_0711/du_lieu_ngoai/`): không có talk show / podcast tiếng Việt CC sạch chưa biên tập; bộ YouTube vi lớn đều NC / chỉ nghiên cứu / truyền hình.

## 4. Việc còn lại

| Việc | Ai |
|---|---|
| Commit + push 2210 (riêng), rồi commit phần còn lại của lane | Long (cần tên tác giả git trên máy này — chưa cấu hình) |
| Gửi bộ nghe cho Nhật, tự nghe, nộp phiếu cho P0 | Long + Nhật |
| Gửi tar gói nộp + báo cáo này cho P0 qua Drive | Long |
| 150 ca sửa tay thật: **gói giao việc đã sẵn** ở `VoiceAudit_dl/goi_sua_tay/` (8 người × 20 tệp, 160 ca, n01–n04 vi, n05–n08 en; `experts/P4/goi_sua_tay.py`) — cần 8 người ngoài nhóm làm theo `HUONG_DAN_SUA_TAY.md`; ghi 1 người × 2 thiết bị | người thật (Long + P0) |
| Duyệt: gói `verify_v1`, giải mã G2 (2310), bậc nối khớp + FT-2 (0711), T4.6 chính thức `longvi` / `longen` | P0 |
| Sau phiếu: tính bảng nghe, 6.3 nếu điều kiện cho phép, 6.5 nộp lại | Claude (khi P0 báo) |

**Trong tầm P4, không còn hướng kỹ thuật nào đã đề xuất mà chưa đo.** Mọi nhánh 21/10–07/11 đều ghi trong CONTEXT §5.4, §14.5, §16, §19–§21; chỉ `verify_v1` qua tiêu chí ghép. Bước tiến tiếp theo cần dữ liệu người thật (sửa tay, nghe VSS) hoặc thay đổi ở tầng P0 (học lại FT-2, lencal, giải mã).
