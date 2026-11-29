# P4 — Tổng hợp đợt nghiên cứu 20 hướng (07/11/2026): phản biện, gộp, xếp hạng, kế hoạch thí nghiệm

**Nhật ký cập nhật** (giờ máy UTC+7; mỗi lần sửa thêm một dòng):

| # | Ngày giờ | Mục | Nội dung |
|---|---|---|---|
| 1 | 08/11 00:04 | toàn tệp | bản đầu: tổng hợp 20 tệp `nghien_cuu_0711/h01…h20`, phản biện hướng «đáng thử», gộp 6 cụm, xếp hạng, 5 thí nghiệm, tách việc P4 / P0 |

> Đây là tài liệu **đề xuất**. Bước tổng hợp không chạy job nào; chỉ đếm lại thành phần nguồn của natvi / naten từ manifest (§1.1). Mọi số trích từ `h*.md` là **số thăm dò** của agent (CPU 2 luồng, n nhỏ, ngưỡng tự tính, phần lớn biết trước vị trí), **không phải số chính thức** ngansach3. Brief chung: [`nghien_cuu_0711/BRIEF.md`](nghien_cuu_0711/BRIEF.md). Mã và số thô của thăm dò nằm trong scratchpad tạm của phiên (`/tmp/claude-2422/…/scratchpad/nc0711/<khoa>/`); thư mục này có thể bị dọn, nên các tệp `h*.md` là bản ghi bền duy nhất.
>
> Mốc so sánh (verify_v1, ngansach3): vi 7a / 7b **0,648 / 0,272** (dòng (b) không VSS 0,644 / 0,373), en **0,828 / 0,390**; xoá kỹ 6 % / 17 %; nối khớp xoá 7 % / 4 %; T4.7 `p4_suatay_claude` vi 16 %, en 43 % (chỉ trích từ `BAO_CAO_0711.md`, không dùng để chọn).

---

## 0. Kết luận ngắn (đọc 2 phút)

1. **Không hướng nào trong 20 hướng mở được đường tới 7b ≥ 0,65, và không hướng nào gỡ được lỗ vang hay lỗ kênh.** Kết luận cuối: **1 đáng thử (hẹp)**, 8 thấp (6 trong số đó có một mảnh con nên làm), 1 hoãn, 10 đóng.
2. Hướng duy nhất tự gắn «đáng thử» là **h05 lưới khung AAC**. Phản biện (§1.1) giữ nhãn đó nhưng **thu hẹp phạm vi**. Tín hiệu thật và trực giao với seam. Nhưng n mối chỉ 8–12, ngưỡng s > 0,6 đặt sau khi đã thấy dữ liệu, chưa có ngưỡng max-cả-tệp, RTF chưa chứng minh (0,4 đo thô), và phần lợi tiếng Việt dồn vào VSS, tức dòng (a) / (c) chứ không phải dòng (b). Vai trò «trọng tài VSS» **bị bác**: lưới không thấy được vết cắt làm trước khi video được đăng.
3. **Phát hiện chung quan trọng nhất (P1, §3):** ở bộ sạch, lỗ của P4 là **đuôi cấp tệp**, không phải thiếu thông tin cục bộ. Biết vị trí thì AUC 0,82–0,99, mà ở 0,5 %/tệp chỉ bắt 0–10 %. kpcombo không làm tụt điểm tại mối; nó chỉ làm phình đuôi tệp thật (TPR @ 0,5 % vi 0,51 → 0,40 trong khi AUC chỉ −0,01). Đòn bẩy còn lại nằm ở **mục tiêu học** (loss đuôi với âm khó là chỗ ngừng), không nằm ở thêm đặc trưng hay thêm ứng viên. Dưới vang / kênh thì khác: ở đó thông tin cục bộ đã hỏng thật.
4. **Phát hiện chung thứ hai (P2):** bộ sinh của nhóm đặt mối xoá **trong dòng lời**. Theo tiêu chí chặt, 0 % mối xoá natvi nằm trong lặng; người sửa thật đặt 84–97 %. natvi / naten vì thế lạc quan trên một trục thứ hai, độc lập với trục crossfade đã biết (§19.A). Mô tả «thường = cắt giữa khoảng lặng» ở `lanes/P4/CLAUDE.md` §4 không khớp số đo; cần báo P0.
5. Việc có giá trị chắc chắn nhất là **sửa thước** (E2): bậc «cắt giữa lặng» + bản sinh đôi lành tính, vang **trước** khi sửa, ô tách bước kênh (NS / AGC / AAC), kiểm rò bộ sinh (DC tệp kỹ), kiểm nhãn VSS `ban_ghi_khac`. Không cái nào là đòn bẩy điểm, nhưng mọi quyết định học lại của P0 cần chúng.
6. Thứ tự đề xuất: **E2 ∥ E1 (bước 0)** → **E3** (cổng CPU / GPU nhẹ cho FT-3r của P0) → **E4** (vu oan trên tệp thật ngoài, độc lập) → **E5** (`signs.py`). Chi tiết §5.

---

## 1. Phản biện

### 1.1 h05 — tự gắn «đáng thử»: **giữ, thu hẹp phạm vi**

| Kiểm | Bằng chứng trong [`h05`](nghien_cuu_0711/h05_luoi_nen.md) | Phán quyết |
|---|---|---|
| Cơ chế có thật không | Đối chứng tự nén: AAC-44,1k 32k → 16k thấy lưới 2/2 (z 22–64); không nén 0/4; hạ mẫu 16 kHz không làm giảm z (6,5 / 18,4 so với 6,6 / 18,6). Tệp gốc: vss 4/5, voxp 5/5; edacc + ami 0/40 báo giả | **Vững** (đối chứng dương / âm đúng thiết kế) |
| Bắt cái verify_v1 bỏ sót | vss `xoa_loi` 9/12 vs verify_v1 0/12; voxp `xoa_loi` 6/8 vs 1/8 | **Yếu về thống kê**: 9/12 có Wilson 95 % ≈ 47–91 %. Ngưỡng s > 0,6 chọn sau khi thấy max tệp thật 0,47. verify_v1 chấm bằng ngưỡng xấp xỉ gộp fold |
| Vu oan ở ngân sách | Âm là **một vị trí ngẫu nhiên / tệp** (vss 0/18; voxp **2/10** vượt, max 3,8) | **Chưa đo đúng thước.** Quét cửa 1,5 s mỗi phía, bước 0,1 s, trên tệp 10 s là ≈ 70 phép thử / tệp, nên max-cả-tệp của tệp thật sẽ cao hơn nhiều. voxp đã vượt ngay ở 1 điểm / tệp, và voxp chiếm 63 % tệp thật naten → rủi ro vu oan en là rủi ro chính |
| Phạm vi trên natvi / naten | Đếm lại manifest (cfg goc, bỏ lockbox): natvi xoá vss 42 % · celeb 38 % · vox 20 %; naten xoá voxp 49 % · edacc 36 % · ami 15 %. Nhân với tỉ lệ có lưới (n = 5 / nguồn) → ≈ 45–50 % mốc xoá có lưới, chưa trừ các ca `tay_aac` / `room_tone_ca_tep` (natvi 262 + 550 tệp) | Dòng (b) vi chỉ còn celeb + vox (lưới 1/5, 2/5) → **phần lợi vi rơi chủ yếu vào VSS**, tức dòng (a) / (c). P0 xét dòng (b), nên lợi vi được tính ít. Lợi en đến từ voxp |
| Xoá kỹ | `xoa_loi_ky` 0/8: nén lại cả tệp cho lưới mới liên tục; phủ room tone làm mất lưới | Không gỡ lỗ xoá kỹ **của bộ sinh**; chỉ gỡ kiểu «kỹ» bằng crossfade / qua 0 / cắt ở lặng |
| «Trọng tài VSS» | Lưới liên tục ở 16/18 tệp thật VSS | **Bác.** Lưới chỉ thấy cắt **sau** lần giải mã cuối. Nếu chương trình cắt hậu kỳ trước khi đăng YouTube thì lần mã hoá của YouTube phủ lên vết cắt đó, nên lưới liên tục không nói gì về câu «vết cắt thật hay mô hình sai». Nó chỉ kiểm được một giả thuyết hẹp: đường ống thu thập của nhóm có cắt / nối VSS sau khi tải hay không. Nếu P0 muốn đo, chạy **niêm phong, sau khi có đủ phiếu nghe** |
| Dùng làm phủ quyết | — | **Không được.** Với `tay_aac` (sửa rồi nén lại), lưới mới liên tục. Luật «lưới liên tục → hạ điểm» sẽ giấu đúng các ca sửa-rồi-xuất-AAC mà verify_v1 đang bắt một phần. Chỉ dùng để **cộng**: thêm ứng viên đề cử và thêm đặc trưng |
| RTF | Tìm pha đủ mọi pha, 180 bin: ≈ 0,4 (đo thô, máy tải 60). Đặt cận 6 s nghĩa là tệp 3 s phải trả trọn chi phí | **Chưa đạt ngân sách.** Cần tìm pha thô (bước pha 4 mẫu, 64 bin, 2 s) rồi mới tinh. Cổng ≤ 0,02 đo trên **cả** tệp 3 s lẫn 300 s |
| Chuyển giao | Chỉ khi tệp kiểm tra đã nén **trước** khi sửa và **không** nén lại sau đó | Kịch bản «ghi điện thoại (AAC) → sửa trên máy → xuất WAV» là hợp lý (suy đoán của tôi). Nhưng AAC 128k mono và Opus ≤ 24k không thấy lưới (đối chứng A), nên chưa biết bản ghi điện thoại thật có lưới không. Việc «ghi 1 người × 2 thiết bị» sẽ trả lời |
| Luật | Không dùng nội dung lời; CPU; không đụng `p4_suatay_claude` / bộ nghe | Hợp lệ |
| Trùng hướng đóng | Lưới MDCT đã đóng là `dac_trung_them.mdct_grid`: AMR / Opus, chu kỳ nguyên 576 / 1 152 mẫu ở 16 kHz, không KBD, đổ chung vào 35 cột | **Không trùng**: khác codec, chu kỳ 371,5 mẫu (không nguyên), cửa sổ KBD, đo độ thưa theo pha, có cổng bỏ phiếu trắng |

**Kết luận:** giữ «đáng thử», nhưng đổi phạm vi. Từ «bộ đề cử phụ cho xoá kỹ / nối khớp / kiểu người» thành **«bộ đề cử phụ cho mối sửa sau giải mã trên nguồn đã nén trước; chỉ cộng; có cổng vu oan max-cả-tệp và cổng RTF»**. Kế hoạch ở E1.

### 1.2 Các hướng «thấp» nhưng có mảnh con được chính agent đề nghị làm

| Hướng | Mảnh con | Kiểm bằng chứng | Phán quyết |
|---|---|---|---|
| [h08](nghien_cuu_0711/h08_ssl_tinh_chinh.md) | FT-3r B / C: tinh chỉnh toàn phần L7–12, lr 1e-5–3e-5, loss đuôi với âm khó là chỗ ngừng | Cơ chế «đuôi» được h16 ủng hộ **độc lập**: kpcombo mất ở FPR ≤ 2 %, không mất ở mối. **Nhưng** con số «nối khớp tách được 0,90–0,96» có thể lẫn **vết của bộ sinh xk**: bộ này làm lộ ngừng dài (h01: `dur` AUC 0,75–0,79 do «lặng chồng lặng»; h04: trung vị 0,25–0,30 s so với 0,13 s, AUC 0,72–0,78), mà probe nhìn ±10 khung (±200 ms) thấy được độ dài ngừng. Thêm vào đó n 58 / 46, SE ±0,05; pilot 1 fold có sai số ±0,04 nên nhiều khả năng ra «hoà». FT-3r cũng **không** nhắm vang / kênh (chính h08 nói vậy) | Giữ, nhưng **chỉ sau cổng E3 bước 1** (probe với âm khớp cả năng lượng **lẫn độ dài ngừng**, trên bộ cắt-giữa-lặng không có vết ngừng dài) |
| [h16](nghien_cuu_0711/h16_bo_sinh_thuc_te.md) | E0 thước `p4_catlang_mophong` + bản sinh đôi lành tính | Số vị trí và thang khó vật lý rõ (S1–S4 TPR 1–8 % @ 0,5 %); không phụ thuộc mô hình | **Làm** (E2a). E1 `kpcombo-C` để sau E3: R2 dễ «trơ», lãi ròng 0 |
| [h17](nghien_cuu_0711/h17_du_lieu_ngoai.md) | Vu oan trên tệp thật ngoài (VIVOS / FOSD / CV vi; bona fide en) | Là việc duy nhất trong đợt trả lời được «ngưỡng vi bị VSS kéo, hay mọi nguồn talk show đều thế» mà không đụng bộ nghe. Rủi ro: nguồn ngoài cũng có thể đã bị biên tập; phải kiểm tần số lấy mẫu (VietMed hoá ra toàn 8 kHz) | **Làm** (E4), chỉ chấm, không đặt ngưỡng |
| [h12](nghien_cuu_0711/h12_nhung_nguoi_noi.md) | Kiểm nhãn VSS `ban_ghi_khac`: cùng người hay khác người | 294/294 ca ghép khác bản ghi vi là VSS; `spk` AUC 0,84, gần với khác người mô phỏng (0,98) hơn là cùng người khác buổi (AMI 0,58). Nếu đúng, «ghép khác bản ghi» vi thực chất là ghép khác người | **Làm** (E2e), 0,5 ngày. Phân tích tệp nguồn VSS chứ không phải bộ nghe, nên hợp luật; không dùng 33 tệp bị báo |
| [h20](nghien_cuu_0711/h20_phap_y_co_dien.md) | Kiểm rò bộ sinh: DC, lược lượng tử, bit lẻ theo `kind` × `thu_thuat` | Tệp kỹ lệch DC so với tệp thật: AUC 0,767 vi / 0,755 en, en 28 % vượt p99,5. Đây là lối tắt mở cho mọi đặc trưng tay ở dải thấp | **Làm** (E2d), 0,5 ngày |
| [h03](nghien_cuu_0711/h03_duoi_vang.md) | Bộ chấm «vang **trước** khi sửa» | Mô phỏng 207 mốc: cắt cứng cấp tệp @5 / @1 % là 19 / 15 % (vang trước), so với 10 / 8 % (khô) và 2 / 0 % (vang sau). Bộ T4.5 hiện chỉ có vang sau, tức kịch bản rửa vết | **Làm** (E2b) và đề xuất P0 thêm thứ tự này vào T4.5 |
| [h06](nghien_cuu_0711/h06_kenh_dtx.md) | Ô tách bước kênh (`ns1_only`, `ns2_agc_only`, `aac32_only`, `amrwb_dtx`); «NS trên mọi đầu vào» | «NS là thủ phạm» dựa vào **một** cặp ghép đôi (`amrwb_12` → `volte`, n ≈ 120 / ô) và chưa tách AAC 128. FT-2 đã học trên 4 cfg kênh, trong đó có kênh có NS, mà vẫn hụt (h08). Vì vậy «thêm NS vào tăng cường» không mới; chỉ «chuẩn hoá mọi đầu vào bằng NS» là mới, và còn là suy đoán | Ô tách bước: **làm** (E2c, chẩn đoán). NS-chuẩn hoá: thấp, chỉ chạy cổng CPU 1 giờ của h06 §7.2 nếu P0 định học lại FT-2 |
| [h01](nghien_cuu_0711/h01_khoang_lang.md) / [h02](nghien_cuu_0711/h02_san_nhieu.md) / h03 | Lỗ chữ V (fade-ra / fade-vào) | Tách gần tuyệt đối trên `p4_suatay_mophong` (dip AUC 0,00–0,07), nhưng 6–36 % tệp thật có lỗ < −10 dB (h03 E); chết dưới ồn SNR 30 dB (×0,07–0,33) và vang 0,3 s (×0–0,01); bằng 0 với crossfade / nối khớp | Chỉ vào `signs.py` (E5), **không** vào cột điểm |
| [h04](nghien_cuu_0711/h04_hoi_tho.md) | Respiro-en (hơi thở bị cắt cụt) | Cần Long duyệt chạy mã ngoài; trần ≤ 11–20 % theo chính h04, vì 80–89 % điểm cắt kiểu người nằm sát sàn nhiễu | Không ưu tiên |
| [h09](nghien_cuu_0711/h09_cpu_chung_cat.md) | `ctx["hs"]`, học sinh log-mel, early exit | Hạ tầng tốt, nhưng chưa có thầy nào để chưng cất | Hoãn |

### 1.3 Kiểm luật

- **`p4_suatay_claude` / bộ nghe:** grep cả 20 tệp: không agent nào dùng `p4_suatay_claude` để thăm dò hay chọn phương pháp, không agent nào mở `nghe_vss*`, `_quarantine`, `p0_mo_sau_khi_nghe`. h14 còn loại cả 418 tệp gốc của `goi_sua_tay`.
- **Sát luật «không dùng nội dung lời»:** h14 (nhãn thanh lấy từ ASR, mà thanh điệu là thuộc tính từ vựng), h13 (tín hiệu F0 trung vị có thể chỉ là thanh của từ được dán), h19 (LLM định vị nhờ nghĩa: WordF1 83,6 % chỉ từ bản ghi lời). Cả ba đều đóng. Ghi lại ở đây để không ai mở lại dưới tên khác.
- **Vượt RTF 0,06:** h10 (XLS-R 300M thứ hai), h11 (EnCodec 0,55), h12 (CAM++ 0,07 / lượt; top-2 đỉnh 0,1–0,3), h14 (Zipformer 0,17), h19 (Whisper-small ≈ 0,6 ở 2 luồng; audio-LLM ×50–1 000), h09 (mọi SSL lần hai: riêng CNN front-end đã 0,13–0,20). h05 chưa chứng minh (§1.1).
- **Vượt trần thăm dò ~10 phút CPU:** h05 14 phút, h12 ~12 phút, h08 / h15 / h17 ~11 phút. Không ảnh hưởng kết luận.
- **Số tự mâu thuẫn bề ngoài**, thực ra là do định nghĩa «trong lặng» khác nhau: tỉ lệ mốc xoá natvi nằm trong lặng là 31–60 % (h01, ngưỡng lỏng), 22 % (h03), 0–11 % (h02), 0 % (h16: cả ±60 ms dưới −25 dB so với p95). Cả bốn cùng chiều: bộ sinh nhóm đặt ít mối vào lặng hơn hẳn người sửa.

---

## 2. Gộp hướng chồng nhau (6 cụm)

| Cụm | Hướng | Cơ chế chung | Kết cục đo được | Phần giữ lại |
|---|---|---|---|---|
| **A. Khoảng lặng và vết công cụ trong lặng** | h01, h02, h03, h04, h18 | Đề cử mọi khoảng ngừng; phân loại ngừng tự nhiên / ngừng có mối cắt bằng đặc trưng của chính vùng ngừng (độ dài, nền hai nửa, đuôi, hơi thở), hoặc so với các ngừng khác cùng tệp | Phủ mốc 85–99 % (fuse1 ~40 % trên nối khớp). Nhưng phân loại chỉ đạt AUC 0,52–0,86, bắt 0–10 % @ 0,5 %/tệp. Tự tham chiếu làm mất 30–75 % số bắt. Tín hiệu mạnh duy nhất là lỗ chữ V của fade | Bộ đề cử khoảng lặng làm **hạ tầng dùng chung**; lỗ chữ V → `signs.py` (E5); bộ chấm vang-trước-sửa (E2b) |
| **B. Vết mã hoá / lưu trữ số** | h05, h20, h06 (phần codec / DTX) | Dấu của chuỗi xử lý số: lưới khung nén, lượng tử / DC, DTX / CNG | Lưới AAC sống qua hạ mẫu và lệch tại mối (đáng thử). Lượng tử chỉ có ở bộ sinh không dither (chết khi xuất mặc định của Audacity hay qua AAC 64k). DTX không bật ở ngừng giữa từ (0/69 mối) | E1 (lưới); E2d (kiểm rò bộ sinh); E2c (ô tách bước kênh) |
| **C. Biểu diễn học sâu / mô hình nền** | h08, h09, h10, h11, h19 | Đổi hoặc học lại biểu diễn: tinh chỉnh SSL, đầu tiền huấn luyện, codec neural, Whisper, audio-LLM, chưng cất | Mọi biểu diễn đóng băng thay thế cho 0,55–0,72 tại mối, ≤ verify_v1 / fuse1, ghép vào còn hại (h09: 0,898 → 0,856; h19: TPR @5 % 0,54 → 0,39), và vượt RTF | FT-3r loss đuôi: E3 → P0; `ctx["hs"]`: hoãn |
| **D. Đoạn lạ / danh tính của đoạn** | h12, h13 | Đoạn dán mang danh tính khác (người, thiết bị, phòng, A\|B\|A) | Chỉ có tín hiệu khi khác người (0,98) hoặc khác thiết bị mô phỏng (0,96). Cùng người cùng bản ghi 0,43–0,61, mà 77–79 % donor vi là cùng bản ghi | Kiểm nhãn VSS (E2e); `spk` z → `signs.py` (E5) |
| **E. Ngữ âm và tín hiệu vi mô** | h07, h14, h15 | Pha, thanh điệu, đồng cấu âm ở hai mép | Cắt ở khe năng lượng thấp xoá cả ba: chỉ +0,004…+0,07 AUC, TPR ≈ 1–3 % ở FPR 1 % mỗi ranh giới | Đóng cả cụm |
| **F. Thước và dữ liệu** | h16, h17 (+ h03 vang trước, h06 ô kênh) | Đo đúng kiểu sửa thật và đúng vu oan ngoài đời | kpcombo hại vì đuôi; thang khó vật lý S1–S4; không bộ ngoài nào có xoá rút ngắn trên lời thật hay tiếng Việt | E2, E4. Học trên dữ liệu ngoài: đóng |

---

## 3. Phát hiện chung (cắt ngang nhiều hướng)

**P1. Ở bộ sạch, lỗ là đuôi cấp tệp, không phải thiếu thông tin cục bộ.**
- h01: AUC 0,82–0,99 mà chỉ bắt 0–10 %, vì 12–15 khoảng lặng / tệp đòi FPR mỗi khoảng lặng chỉ 0,03–0,04 %.
- h08: biết vị trí thì L12 tách 0,85–0,92, nhưng 7b chỉ 0,27. Minh hoạ binormal (suy đoán): ~500 khung / tệp cần FPR khung ≈ 1e-5; khi đó AUC 0,90 → TPR ≈ 1 %, AUC 0,99 → ≈ 17 %.
- h16: kpcombo không hạ điểm tại mối (ở cùng ngưỡng còn bắt bằng hoặc hơn), nhưng p90 max tệp thật vi tăng 0,127 → 0,292, en 0,045 → 0,240.
- h14: cần FPR 1,2e-4 mỗi ranh giới; ở đó TPR ≈ 0.
- h18: chuẩn hoá trong tệp không sửa được đuôi, vì sàn p = 1/(n+1).

Hệ quả có ba ý. (i) Mọi tín hiệu mới phải chấm ở **max-cả-tệp 0,5 %**; AUC cục bộ không dùng để chọn được. (ii) Thêm ứng viên là thêm phép thử, nên ngưỡng phải lên (bài học `fz` lặp lại ở h01, h13, h18). (iii) Đòn bẩy còn lại nằm ở **mục tiêu học**: loss đuôi với âm khó là chỗ ngừng (E3). P1 **không** áp cho vang / kênh: dưới vang03, mọi tầng XLS-R chỉ còn 0,63–0,83 (h08); dưới NS, thứ hạng hỏng (h06).

**P2. Bộ sinh của nhóm lệch vị trí so với người sửa.** Theo tiêu chí chặt (h16), mối xoá natvi thường / kỹ / vụng nằm trong lặng ở 0 / 0 / 0 % ca, naten 4 / 14 / 0 %, xk 19–26 %. Theo tiêu chí lỏng (h01), natvi 31–45 %, còn bộ kiểu người 84–97 %. fuse1 bỏ sót mốc trong lặng nhiều hơn: xoá vi thường được phủ 57 % trong lặng so với 76 % ngoài lặng; xoá vi kỹ 33 % so với 56 % (h01). Đây là lệch thứ hai, độc lập với lệch crossfade của §19.A.

**P3. Cắt ở chỗ lặng trong cùng bản ghi gần như không để lại dấu vật lý; thứ còn lại là vết của công cụ.**
- Thiếu dấu vật lý: h16 S1–S4 TPR 1–8 % @ 0,5 %; h02 so hai nửa nền 0,52–0,70; h15 đồng cấu 0,54; Moussa 2022 intersplicing 17–21 % so với ngẫu nhiên 16,7 %.
- Vết công cụ: lỗ chữ V của fade (h01 / h02 / h03), lưới codec (h05), lược lượng tử (h20). Mỗi vết gắn với **một** quy trình, và chết sau **một** thao tác rẻ (crossfade, nén lại, dither, ồn 30 dB).

Hệ quả: không chọn phương pháp theo vết công cụ trên bộ mô phỏng, vì đánh giá thành vòng tròn. 150 ca sửa tay thật là thước quyết định.

**P4. Vang trong bộ chấm là vang sau khi sửa, tức rửa vết theo cấu tạo.** Phép chập dựng lại đuôi liên tục đi qua mối nên AUC chỉ 0,47–0,53 (h03; Luong 2024). Vang **trước** khi sửa lại làm vết lộ ra: 15–28 % so với 8–10 % khi khô. Dưới vang03, thông tin hỏng ở mọi tầng, kể cả CNN (h08). Ô «vang ×0» vì thế **không gỡ được bằng đặc trưng**. P0 nên xem lại kịch bản: thêm thứ tự «vang trước khi sửa» và báo riêng.

**P5. Kênh: thủ phạm chính là WebRTC NS; DTX vô can.** Mô hình mất **thứ hạng** chứ seam không mất tin: gai HF sống qua NS (0,72 → 0,77 vi), mà AUC xoá en của verify_v1 tụt 0,82 → 0,63–0,68. Ngưỡng riêng theo kênh không cứu được (zalo en 25 % so với 60 %). NS còn đẩy vu oan en lên 5 → 12–14 % (h06).

**P6. RTF không phải ràng buộc đang chặn.** Chưa có thầy nào thắng verify_v1 ở các lỗ, kể cả chạy GPU không giới hạn. Mọi SSL lần hai trên cả tệp đều vượt 0,06 chỉ riêng vì CNN front-end (0,13–0,20) (h09).

**P7. Bộ sinh rò vết.** Các vết đã thấy:
- tệp kỹ lệch DC (AUC 0,76–0,77; en 28 % vượt p99,5) (h20);
- dải động tệp kỹ thấp hơn tệp thật (§19.A);
- xk để lộ ngừng dài (h01, h04);
- `p4_suatay_mophong` fade về 0 (`dip` 0,00–0,07);
- ghép không dither để lại lược lượng tử (0,83–0,86).

Số trên các bộ này có thể bị đặc trưng tay «ăn» vết bộ sinh; cần kiểm (E2d).

**P8. VSS.** (i) Nhãn `ban_ghi_khac` có thể lẫn ca khác người (h12). (ii) Vu oan VSS ở cột xoá là **đỉnh cục bộ**, không phải lệch mức cả tệp: ở cùng vu oan VSS, điểm thô vẫn bắt nhiều hơn mọi biến thể chuẩn hoá (h18). (iii) Lưới AAC không phân xử được vết cắt làm trước khi đăng (§1.1). Không hướng nào trong 20 hướng thay được bài nghe mù.

---

## 4. Bảng xếp hạng 20 hướng

Thứ tự theo **tiềm năng gỡ lỗ** × **độ chắc của bằng chứng** × **chi phí**. Thứ tự ưu tiên của lỗ: xoá kỹ / kiểu người / nối khớp > ghép vi > kênh > vang > tệp dài > vu oan VSS. «Lỗ chạm» chỉ ghi phần có số thăm dò ủng hộ.

| Hạng | Hướng | Cụm | Tự gắn | **Kết luận cuối** | Lỗ chạm (số thăm dò) | Độ chắc | Chi phí | Ghi chú phản biện / phần giữ lại |
|---|---|---|---|---|---|---|---|---|
| 1 | [h05 lưới khung AAC](nghien_cuu_0711/h05_luoi_nen.md) | B | đáng thử | **đáng thử (hẹp)** | xoá thường / nối khớp / kiểu người trên nguồn đã nén trước (vss 9/12 so với verify 0/12; voxp 6/8 so với 1/8) | thấp–vừa | 1,5–2 ngày CPU, 0 GPU | Trực giao với seam. Chết khi nén lại, phủ room tone, qua kênh, vang. RTF chưa chứng minh. Không làm trọng tài VSS, không phủ quyết → **E1** |
| 2 | [h16 bộ sinh thực tế](nghien_cuu_0711/h16_bo_sinh_thuc_te.md) | F | thấp | thấp (làm đòn bẩy) · **E0 thước: làm** | thước cho kiểu người / nối khớp / vu oan cắt lặng | cao (phân rã kpcombo: TPR @ 0,5 % vi 0,51 → 0,40, AUC −0,01) | 0,5 ngày + 15 phút GPU | Nhãn cắt lặng / từ đệm cần P0 quyết → **E2a** |
| 3 | [h08 FT-3r](nghien_cuu_0711/h08_ssl_tinh_chinh.md) | C | thấp | thấp, **mở có cổng** | nối khớp, xoá kỹ (vang / kênh: không) | thấp (probe nối khớp có thể lẫn vết ngừng dài; SE ±0,05) | E3: ½–1 ngày P4; P0: ≈ 10 GPU-giờ, đổi p6 thì mọi lane chấm lại | 0 RTF thêm → **E3 → P0** |
| 4 | [h17 dữ liệu ngoài](nghien_cuu_0711/h17_du_lieu_ngoai.md) | F | thấp | học: **đóng** · chấm vu oan ngoài: **làm** | vu oan VSS (quyết định ngưỡng vi) | vừa | 1 ngày + 0,5 giờ GPU | VietMed 100 % 8 kHz → bỏ khuyến nghị 25/10 → **E4** |
| 5 | [h03 đuôi vang](nghien_cuu_0711/h03_duoi_vang.md) | A | thấp | thấp · bộ chấm vang-trước-sửa: **làm** | vang chỉ khi vang trước sửa (15–28 % so với 0–4 %) | vừa (mô phỏng 207 mốc) | 0,5 ngày + vài phút GPU | Vang T4.5 (sau sửa) chết theo cấu tạo → **E2b**, P0 |
| 6 | [h12 nhúng người nói](nghien_cuu_0711/h12_nhung_nguoi_noi.md) | D | thấp | thấp · kiểm nhãn VSS + `signs.py`: **làm** | ghép khác người / khác thiết bị (0,98 / 0,96), bền ×0,84–1,05; cùng người 0,52–0,58 | vừa | 0,5 ngày | RTF 0,07 / lượt > 0,06 nên không vào cột; trần 7a vi ≈ +0,01 → **E2e, E5** |
| 7 | [h20 pháp y cổ điển](nghien_cuu_0711/h20_phap_y_co_dien.md) | B | thấp | cột: **đóng** · kiểm rò bộ sinh: **làm** | ghép thường +2,7 / +5,0 điểm, nhưng do bộ sinh không dither | vừa | 0,5 ngày | Bẫy DC tệp kỹ → **E2d** |
| 8 | [h06 kênh / DTX](nghien_cuu_0711/h06_kenh_dtx.md) | B | thấp | DTX: **đóng** · ô tách bước: **làm** · NS-chuẩn hoá: thấp | kênh ứng dụng (chẩn đoán) | vừa (một cặp ghép đôi, n ≈ 120 / ô) | 0,5 ngày + 5 phút GPU | → **E2c**, đề xuất P0 |
| 9 | [h01 khoảng lặng](nghien_cuu_0711/h01_khoang_lang.md) | A | thấp | thấp (detector đóng; giữ làm hạ tầng đề cử) | phủ mốc 85–99 % nhưng bắt 0–10 % | cao (nhiều bộ, khớp Moussa 2022) | — | Bộ đề cử dùng chung cho E5 và hướng sau |
| 10 | [h02 sàn nhiễu](nghien_cuu_0711/h02_san_nhieu.md) | A | thấp | **đóng** (gộp h01) · luật V → `signs.py` | sửa kiểu fade (+12–17 điểm mốc en trên `p4_suatay_mophong`); ồn ×0,07, vang ×0 | cao | — | → **E5** |
| 11 | [h09 CPU / chưng cất](nghien_cuu_0711/h09_cpu_chung_cat.md) | C | thấp | **hoãn** (hạ tầng) | tệp dài (gián tiếp) | cao về RTF (đo trên máy nhóm) | 0 cho tới khi có thầy | `ctx["hs"]` đề xuất P0 khi có thầy |
| 12 | [h04 hơi thở / ngừng](nghien_cuu_0711/h04_hoi_tho.md) | A | thấp | **đóng** (Respiro tuỳ chọn) | — (bắt 0–0,5 % @ 0,5 %) | vừa | — | Cần duyệt mã ngoài; trần ≤ 11–20 % |
| 13 | [h07 pha](nghien_cuu_0711/h07_pha.md) | E | thấp | **đóng** | xoá vi yếu (PA +0,07 AUC trên nền 2 đặc trưng) | vừa | — | Cùng họ đặc trưng tay đã thua 2 lần; TPE trùng kết cục ENF |
| 14 | [h13 lệch ngữ cảnh A\|B\|A](nghien_cuu_0711/h13_lech_ngu_canh.md) | D | thấp | **đóng** | ghép kỹ vi 0,63; Δ AUC +0,005 trên verify_v1 | vừa (biên cho đúng nên là cận trên) | — | F0 sát luật nội dung |
| 15 | [h18 tự tham chiếu](nghien_cuu_0711/h18_tu_tham_chieu.md) | A | đóng | **đóng** | — (z mất 30–75 % số bắt) | cao (lý thuyết sàn p = 1/(n+1) + 14 nhóm tệp) | — | VSS xoá là đỉnh cục bộ |
| 16 | [h14 thanh điệu](nghien_cuu_0711/h14_thanh_dieu_vi.md) | E | đóng | **đóng** | — (+0,004–0,007 AUC) | cao | — | Nhãn thanh từ ASR sát luật nội dung; RTF 0,17 |
| 17 | [h15 đồng cấu âm](nghien_cuu_0711/h15_dong_cau_am.md) | E | đóng | **đóng** | — (0,54; khe ≥ 150 ms về 0,50) | cao | — | Trùng formant §19.E |
| 18 | [h19 audio-LLM / mô hình nền](nghien_cuu_0711/h19_audio_llm.md) | C | thấp | **đóng** (cả A lẫn B) | — (verify + Whisper TPR @5 % 0,54 → 0,39; vang ≈ 0,5) | vừa | — | B dùng nội dung và vượt RTF ×50–1 000; A là TRACE trên encoder khác |
| 19 | [h11 codec neural](nghien_cuu_0711/h11_codec_neural.md) | C | đóng | **đóng** | — (0,55–0,64, thua flux 0,665) | vừa | — | RTF 0,55 |
| 20 | [h10 bất ngờ SSL](nghien_cuu_0711/h10_bat_ngo_ssl.md) | C | đóng | **đóng** | — (z trong tệp 0,51) | vừa (n 27) | — | Trùng TRACE / Ridge-surprise |

---

## 5. Kế hoạch thí nghiệm

### 5.0 Giao thức chung (áp cho mọi thí nghiệm dưới đây)

- **Tách bạch dữ liệu.**
  - *Học:* natvi / naten H1, đúng tập học của verify_v1 (+ `p4_hoc_khop` khi ghi rõ). Mọi đặc trưng, ngưỡng và siêu tham số chọn trên fold học.
  - *Chọn:* OOF natvi / naten + bộ mô phỏng mới **seed A**.
  - *Báo:* seed B, `p4_xoakhop_mophong`, `p4_khacnguoi_mophong`, `p4_suatay_mophong`, `p4_dieukien`, `p4_dieukien_kenh`, `p4_tepdai_dev_vi` / `_en`, `amilong`.
  - `p4_suatay_claude` chỉ chạy **một lần cuối**, chỉ để báo.
  - Bỏ `meta.lockbox`. Bộ mới phải qua `python -m v6.data.kiem_bo <manifest> --moi` và `python -m v6.data.lockbox check <manifest>`.
- **OOF:** 5 fold theo người nói (`meta.fold`). Bộ ngoài fold (dữ liệu ngoài) chấm bằng trung bình 5 mô hình fold.
- **Ngân sách:** ngansach3 (`--f03 0.005 --freg 0.005 --fh 0.0025`). Ngưỡng = phân vị 99,5 % điểm max mỗi tệp thật cùng ngôn ngữ, **fold khác**.
  - Nguồn đề cử mới được **gộp thành một điểm** (qua HGB của verifier) trước khi đặt ngưỡng; không cộng hai ngân sách.
  - So cùng thước: `python -m v6.product.ghep_thu --name p4_<ten> --col ghep=experts/P4/<ten>/oof_<ten>.pkl:0 --col xoa=experts/P4/<ten>/oof_<ten>.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025`.
- **3 dòng vi** (`experts/P4/bao_3_dong.py --bound gt_p4_<ten>`):
  - (a) toàn bộ;
  - (b) không VSS: 7a và 7b không giảm, vu oan 03 không tăng (điều kiện P0 23/10);
  - (c) riêng VSS với ngưỡng (b): vu oan không tăng.
  - Δ 7a / 7b kèm bootstrap theo người nói (1 000 lần).
- **RTF:** `do_rtf.py`, 4 luồng, đo trên tệp 3 s **và** 300 s. Phần thêm của cả gói P4 ≤ 0,06; verify_v1 hiện dùng 0,0013–0,0025.
- **VSS:** không dùng tệp VSS làm âm khó hay để đặt ngưỡng riêng cho tới khi có phiếu nghe. Không đụng 33 tệp bị báo.
- **Dừng chung:** CHUNG §3.3 + tiêu chí riêng ghi ở từng thí nghiệm. Ghi kết quả vào `CONTEXT.md` (mục mới, có số thứ tự).

### E1 — Lưới khung AAC làm bộ đề cử và đặc trưng phụ (h05) · **P4** · 1,5–2 ngày CPU, 0 GPU

**Bước 0 — cổng, ½ ngày.**
1. **Điều tra lưới:** 4 giả thuyết (AAC-16k / 44,1k / 48k KBD, Opus-CELT) trên **toàn bộ** 1 200 tệp `nguyen_ban` và mọi tệp sửa cfg goc. Bảng: tỉ lệ có lưới theo nguồn × `kind` × `thu_thuat`. Mục đích là thay cho mẫu n = 5 / nguồn.
2. **Null max-cả-tệp:** quét s(t) (cửa 1,5 s, bước 0,1 s) trên mọi tệp thật có lưới. Ngưỡng p99,5 max-tệp theo ngôn ngữ, fold khác. Báo riêng voxp (2/10 vượt ở 1 điểm / tệp).
3. **RTF:** dùng tìm pha thô → tinh; đo trên tệp 3 s và 300 s.

- **Qua cổng khi:**
  - RTF ≤ 0,02 ở cả hai độ dài;
  - ở ngưỡng max-cả-tệp, bắt ≥ 25 % mốc xoá mà verify_v1 bỏ sót, trên nguồn có lưới (vss + voxp `xoa_loi`, n ≥ 100 mốc / ô).
- **Dừng khi** không qua.

**Bước 1 — 1 ngày.**
1. Đề cử ≤ 2 ứng viên lưới / tệp, hợp với top-8 fuse1.
2. Thêm 4 cột vào HGB kiểu `fcombo` (44 + 4): z lưới của tệp, s tại ứng viên, độ sụt tương phản, cờ «không có lưới» (bỏ phiếu trắng). Chỉ cộng, **không phủ quyết**.
3. Hai ngưỡng (cổng z, ngưỡng s) chọn trên fold học. OOF 5 fold.
4. Báo:
   - `ghep_thu` ngansach3, 3 dòng vi, en;
   - tách theo **nguồn × mức × `thu_thuat`**, để thấy lợi có phải chỉ là «học nguồn»;
   - T4.5 `p4_dieukien(_kenh)` (dự kiến chết ở codec / app; báo để ghi giới hạn);
   - `p4_xoakhop_mophong` (181/445 tệp nguồn voxp), `p4_suatay_mophong`, `p4_khacnguoi_mophong`, tệp dài dev;
   - Req 10 cho các ca bắt thêm.

- **Qua khi:**
  - (a) 7b vi ≥ +0,02 **hoặc** en 7b ≥ +0,02;
  - dòng (b) 7a / 7b không giảm;
  - vu oan (a) / (b) / (c) và en không tăng;
  - phần lợi **không** đến từ ca `tay_aac` / room tone (kiểm chéo: hai thủ thuật này phải cho lưới = 0).
- **Dừng khi** chỉ dòng (c) tăng, hoặc vu oan en tăng.
- **Giao P0 kèm gói:** ghi rõ «chỉ có ích khi tệp được nén trước rồi mới sửa, và xuất không nén lại».

### E2 — Sửa thước (h16 E0 + h03 + h06 + h20 + h12) · **P4** (sinh dữ liệu, chấm), P0 duyệt đưa vào bộ chấm chung · ≈ 2 ngày, < 1 giờ GPU

Chỉ chấm verify_v1 / fuse1, **không chọn phương pháp**. Ngoại lệ là seed A của (a), được dùng cho E3.

| Việc | Cách làm | Ra |
|---|---|---|
| **(a) `p4_catlang_mophong`** (h16) | Từ `nguyen_ban` natvi / naten, không VSS, giữ fold theo người. S1 cắt cứng ở tâm lặng · S2 = S1 + bám qua 0 kiểu Audacity · S3 điểm im nhất + qua 0 · S4 crossfade công suất 10 ms; fade 64 mẫu kiểu Ardour; margin 0,2 s. Gồm xoá / thay / chèn. **Bản sinh đôi lành tính**, nhãn 01: chỉ rút lặng / khe từ, không xoá âm tiết. Hai seed A (dev) / B (báo). Mã **khác họ** với `mo_phong_tay --kieu sox` và với bộ học. Trích khung bằng GPU (~15 phút) | % bắt theo S1–S4 ở ngansach3; vu oan trên bản lành tính |
| **(b) `p4_vangtruoc_mophong`** (h03) | `nguyen_ban` → RIR trong `rir_bank` (loại 3 RIR chấm) → cắt ở lặng (cứng / crossfade chồng lấn / fade-ra–vào) → khung | So với T4.5 vang sau sửa, cùng RT60 |
| **(c) Ô tách bước kênh** (h06) | `ns1_only`, `ns2_agc_only`, `aac32_only`, `amrwb_dtx` bằng `v6.phone.channels` từ cùng nguồn `p4_dieukien_kenh` (≈ 4 × 239 xoá + 4 × 238 thật); trích khung (~5 phút GPU) | × so mức gốc từng bước; xác nhận NS ×0,4–0,6, DTX ×1,0 ở mức mô hình |
| **(d) Kiểm rò bộ sinh** (h20) | \|DC\| cả tệp, lược lượng tử, tỉ lệ bit lẻ, dải động theo `kind` × `thu_thuat`; Spearman giữa các đại lượng đó và điểm verify_v1 / fuse1 trên tệp kỹ so với tệp thật | Nếu tương quan dương: verify_v1 đang ăn vết bộ sinh → báo P0 (dither TPDF, sửa nguồn DC trong chuỗi «kỹ») |
| **(e) Kiểm nhãn VSS `ban_ghi_khac`** (h12) | Gom cụm CAM++ trong từng tập VSS (nhúng tải vào scratchpad, không ghi vào kho), gắn cùng người / khác người cho 294 ca ghép khác bản ghi vi; **không** dùng 33 tệp bị báo | Tỉ lệ khác người; 7a vi tách theo hai nhóm |

**Tiêu chí chất lượng:** `kiem_bo --moi` ĐẠT; mốc lệch 0 ms so với chỗ cắt; ngoài vùng sửa trùng từng mẫu với tệp gốc (như kiểm chéo của T4.7).

### E3 — Cổng cho FT-3r (h08) · **P4** làm bước 1–2, **P0** làm bước 3 · P4: ½–1 ngày + ≈ 1–2 GPU-giờ (ước, chưa đo)

**Bước 1 — probe có đối chứng độ dài ngừng.**
- Lặp probe của h08: L9 / L12 Gustking đóng băng; đặc trưng [5 khung phải − 5 khung trái ; 3 khung tâm − nền ±10]; PCA 32 + logistic; GroupKFold 5 theo người nói.
- Âm: chỗ ngừng tự nhiên khớp **cả** năng lượng (±1,5 dB) **lẫn độ dài ngừng** (cùng bin log-độ dài).
- Dương: xk xoá (149 mốc), `p4_catlang_mophong` seed A S1–S4 (E2a), bộ «own» kiểu h01 (cắt ở điểm lặng nhất, không có vết lặng chồng lặng).
- **Qua khi** AUC ≥ 0,85 ở ≥ 2/3 bộ, cận dưới CI ≥ 0,78, n dương ≥ 100 / bộ.
- **Không qua → đóng trục «SSL cho nối khớp»**, kể cả FT-3r, và báo P0.

**Bước 2 — tách hiệu ứng của mục tiêu học, trên biểu diễn đóng băng.**
- Cùng kiến trúc detector biên trên L12 đóng băng (`hoc_bien_v2.py`), cùng dữ liệu (natvi / naten + `p4_hoc_khop`). So **CE** (giống v2k đã đóng) với **CE + loss đuôi** của h08: λ 0,5 × softplus(m + top-k logit trên tệp thật − logit tại mốc), k = 3, m = 1; âm khó là mọi chỗ ngừng VAD của tệp thật không VSS.
- Khác v2k đã đóng **ở mục tiêu học**: v2k dùng CE thuần, và §20.A / h16 cho thấy nó hỏng đúng ở đuôi.
- OOF 5 fold; chấm ngansach3.
- **Qua khi** loss đuôi hơn CE ≥ +5 điểm TPR @ 0,5 % trên `p4_catlang_mophong` seed B **và** xk xoá, mà dòng (b) 7a không giảm quá 0,01, đồng thời p99,5 max tệp thật không tăng.

**Bước 3 (P0, chỉ khi bước 1 qua; ưu tiên khi bước 2 cũng qua):** FT-3r B / C fold 0 đúng như h08 §7 (≈ 10 GPU-giờ), cổng h08 §7.3: C hoặc D hơn A ≥ +0,04 ở 7a hoặc 7b, vu oan không tăng; nối khớp xoá ≥ 15 % hoặc dev vang03 ≥ ×0,3. **RTF thêm = 0.**

### E4 — Vu oan trên tệp thật ngoài (h17) · **P4** · 1 ngày, 0,5 giờ GPU

- **Bộ:**
  - `p4_that_ngoai_vi`: 300–500 tệp 3–20 s từ VIVOS (16 kHz, NC-SA, chỉ dùng chấm nội bộ), FOSD (kiểm tần số lấy mẫu trước), Common Voice vi (CC0, mp3; ghi codec).
  - `p4_that_ngoai_en`: bona fide của HQ-MPSD-en / LlamaPartialSpoof.
  - Loại mọi nguồn 8 kHz (bài học VietMed). Qua `kiem_bo` + `lockbox`; trích khung bằng GPU.
- **Chấm:** verify_v1, trung bình 5 fold, ở ngưỡng ngansach3 của natvi / naten (dòng (a) và (b)). Báo số tệp vượt ngưỡng / n, khoảng Wilson, tách theo nguồn (lời đọc một lượt ≠ phát thanh). **Không** dùng để đặt ngưỡng.
- **Dự báo đăng ký trước:** nếu lời đọc ngoài ≤ 1 % (cận trên Wilson ≤ 2 %) trong khi nguồn phát thanh / talk show ≥ 3 %, thì giả thuyết «vu oan vi do nguồn đã biên tập / đặc thù kênh» được ủng hộ. Đây là bằng chứng cho P0, độc lập với bài nghe. Nếu cả hai đều cao, thì mô hình có vu oan vi chung, và VSS không phải nguyên nhân duy nhất.

### E5 — Dấu hiệu hồ sơ `signs.py` (h01 / h02 / h03 + h12) · **P4** · ½ ngày CPU

- Thêm hai dấu hiệu, chỉ tính khi cột `ghep` / `xoa` đã có đỉnh vượt ngưỡng, **không** đưa vào cột điểm:
  - «lỗ trong tiếng nền tại t, sâu X dB, rộng Y ms»: luật V với lọc bề rộng < 40 ms và không có chuỗi số 0 dài > 1 ms;
  - «đoạn [a, b] khác người nói: z = …»: CAM++ z hiệu chuẩn theo độ dài, chỉ khi đoạn ≥ 1 s.
- **Báo kèm:** tỉ lệ tệp thật (fold khác) bật mỗi dấu hiệu, để P1 biết độ tin. Ví dụ: 6–36 % tệp thật có lỗ < −10 dB, nên dấu hiệu lỗ phải đi kèm mức < −20 dB (0–10 %).
- **RTF:** chỉ chạy trên tệp đã bị báo; vẫn phải đo trường hợp xấu nhất, vì CAM++ ≈ 0,07 / lượt.

### 5.6 Thứ tự và phụ thuộc

| Ngày | Việc | Phụ thuộc |
|---|---|---|
| 1 | E2 (a), (d), (e) ∥ E1 bước 0 | — |
| 2 | E2 (b), (c) (GPU < 1 giờ) ∥ E1 bước 1 (nếu qua cổng) | E1 bước 0 |
| 3 | E3 bước 1 → bước 2 | E2a seed A + trích khung |
| bất kỳ | E4 | độc lập |
| cuối | E5; chạy `p4_suatay_claude` một lần cho bản nào qua cổng (chỉ báo) | E1 / E3 |

### 5.7 Tách việc: P4 tự làm / đề xuất P0

| Việc | P4 tự làm | Đề xuất P0 (`lanes/DE_XUAT/`) |
|---|---|---|
| Lưới AAC (E1) | Mô-đun, OOF, `ghep_thu`, gói `experts/P4/luoi_nen_v1/` nếu qua | Kiểm «đường ống cắt / nối VSS sau khi tải»: niêm phong, **sau** phiếu nghe |
| Thước (E2) | Sinh, kiểm, chấm `p4_catlang_mophong`, `p4_vangtruoc_mophong`, ô tách bước kênh; kiểm rò; kiểm nhãn VSS | Đưa vào bộ chấm chung: bậc «cắt giữa lặng» + bản sinh đôi lành tính (bổ sung `0711_P4_bac-noi-khop.md`); thứ tự «vang trước khi sửa» và «kênh → sửa» trong T4.5; ô tách bước NS / AGC / AAC; sửa bộ sinh (dither TPDF, nguồn DC chuỗi «kỹ»); sửa mô tả «thường = cắt giữa lặng» ở `lanes/P4/CLAUDE.md` §4; tách 7a vi theo cùng người / khác người |
| Quy tắc nhãn | — | Cắt lặng / rút khe từ (01) so với xoá ≥ 1 âm tiết (03) có vật lý giống hệt (h16 d); từ đệm «ừm / à» là 01 hay 03 — **quyết định chính sách**, phải có trước khi học trên bậc cắt-giữa-lặng |
| Loss đuôi (E3) | Bước 1–2 (probe, head đóng băng) | Bước 3: FT-3r B / C fold 0 (≈ 10 GPU-giờ); nếu qua thì 5 fold và mọi lane chấm lại trên p6 mới |
| Kênh | Ô tách bước (E2c); cổng CPU «NS-chuẩn hoá» (h06 §7.2) chỉ khi P0 định học lại | Khi học lại FT-2: tăng cường WebRTC NS / AGC thật + cặp (gốc, NS) + ràng buộc nhất quán |
| Vu oan ngoài (E4) | Toàn bộ | Đọc kết quả cùng phiếu nghe khi quyết VSS |
| Hạ tầng (h09) | — | `ctx["hs"]` tại ≤ 16 đỉnh: chỉ khi một thầy qua `ghep_thu` |

---

## 6. Những gì đóng thêm (07/11; không đề xuất lại y nguyên)

Bổ sung cho danh sách §4 của `BRIEF.md` và §19–§21 của `CONTEXT.md`. Muốn mở lại thì phải nêu rõ khác ở **cơ chế** nào.

| Hướng đóng | Số quyết định | Nguồn |
|---|---|---|
| Phân loại khoảng ngừng bằng đặc trưng của chính vùng ngừng (độ dài, nền hai nửa, flux, gián đoạn) | AUC 0,52–0,86 → 0–10 % @ 0,5 %/tệp | h01, h02 |
| Liên tục room tone / PSD / LPC / IS giữa hai nửa khoảng lặng | 0,52–0,70; TPR @0,1 % 0–2,4 % | h02 |
| Đuôi vang cụt cho ô vang T4.5 (vang sau sửa) | 0,47–0,53; bắt 2–4 % | h03 |
| Phân bố độ dài ngừng chuẩn hoá theo tệp; proxy hơi thở theo năng lượng | 0,63; bắt 0–0,5 % | h04 |
| DTX / comfort noise (cả làm hỏng lẫn tạo dấu) | 0–2,5 % khung SID; 0/69 mối | h06 |
| Ngưỡng riêng theo kênh | zalo en 25 % so với 60 % | h06 |
| Pha: TPE, MGD, gia tốc pha | TPE 0,48–0,58; tone ổn định chỉ ở 2–16 % điểm | h07 |
| Đổi / mở băng tầng thấp XLS-R cho vang; WavLM-L / MMS / w2v-BERT 2.0 trong gói | mọi tầng 0,58–0,83 dưới vang03; RTF ×2, giấy phép NC | h08 |
| SSL lần hai trên cả tệp; trạng thái ẩn XLS-R đầy đủ làm đặc trưng verifier | CNN front-end 0,13–0,20; 0,58–0,68, ghép vào làm giảm | h09 |
| Bất ngờ theo đầu tiền huấn luyện XLS-R (quantizer + InfoNCE) | z trong tệp 0,51 | h10 |
| Phần dư / bất ngờ token codec neural (EnCodec, Mimi) | 0,55–0,64 < flux 0,665; RTF 0,55 | h11 |
| Vân thiết bị LTAS / cepstral; nhúng người nói cho lời của **chính** người nói | LTAS mù 0,52–0,55; cùng bản ghi 0,52 | h12 |
| Phép thử vùng A\|B\|A (mức, LTAS, F0, tốc độ, vang, sàn nhiễu, XLS-R) | 0,69 / 0,63 với biên cho đúng; Δ AUC +0,005 | h13 |
| Thanh điệu tiếng Việt (thuận / nghịch chiều, kéo dài cuối) | +0,004–0,007 AUC | h14 |
| Đồng cấu âm: formant, VC / CV, VOT | 0,54 | h15 |
| Học trên dữ liệu ngoài (HQ-MPSD, SPADE, PartialEdit, AiEdit, MIST, LlamaPartialSpoof, PartialSpoof) | đoạn sửa đều là TTS; chuyển miền 34–57 % EER | h17 |
| Tự tham chiếu trong tệp: z LOO, conformal, top1 − top2, hai mẫu | luôn ≤ điểm thô; sàn p = 1/(n+1) | h18 |
| Audio-LLM làm kiểm chứng tầng hai / trọng tài; Whisper / BEATs / CLAP làm đặc trưng | dùng nội dung, RTF ×50–1 000; Whisper ≈ XLS-R, ghép vào hại | h19 |
| Bước DC tại mối; lược lượng tử cho cột điểm | DC 0,42–0,59; lược chết khi dither / AAC 64k | h20 |
| Lưới AAC làm **trọng tài VSS** hoặc làm **phủ quyết** | không thấy cắt trước khi đăng; phủ quyết giấu ca `tay_aac` | phản biện h05 (§1.1) |

---

## 7. Sửa khuyến nghị cũ và ghi chú dữ liệu

- **VietMed** (`NGHIEN_CUU_2510` §2.6, §4.5, trục 5 việc 2): toàn bộ 366 câu là **8 kHz**, mép phổ 99,5 % năng lượng 2,3–3,1 kHz. Đây là nhóm «băng hẹp» ngoài phạm vi. **Bỏ** khuyến nghị dùng VietMed cho ghép khác người tiếng Việt (h17).
- **«Thống kê khoảng dừng / hơi thở — ô trống P4 có thể lấp»** (`NGHIEN_CUU_2510` §2.2 mục 3): đã đo, **đóng** (h04, h18).
- **`lanes/P4/CLAUDE.md` §4** mô tả mức «thường — cắt giữa khoảng lặng», trong khi đo được 0 % mối xoá vi nằm trong lặng theo tiêu chí chặt (h16). P4 không tự sửa tệp lane; báo P0 kèm E2.
- **`lanes/DE_XUAT/0711_P4_bac-noi-khop.md`**: nên bổ sung hai bằng chứng mới, là lệch vị trí (P2) và phân rã «hại ở đuôi» của kpcombo (P1, h16).
- **Mã thăm dò** của 20 agent nằm trong scratchpad tạm của phiên. Nếu muốn giữ để tái lập, chép vào `experts/P4/nc0711/` trước khi thư mục đó bị dọn (việc của Long; bước tổng hợp không ghi ra ngoài tệp này).
