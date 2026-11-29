# h07 — T4.5 kênh ứng dụng và ồn: điểm xoá rơi ở đâu, cái gì sống sót, cách nâng

09/11/2026 · lane P4 · agent nghiên cứu (chỉ CPU, không học mô hình lớn). Mọi số ở §4 là **thăm dò**: OOF theo fold người nói, n = 120 / 119 mối xoá mỗi ô (vi / en). Riêng p1, p5 dùng ngưỡng 0,5 %/kênh và giải mã chính thức (`do_dieu_kien.cham_tep`). Mã và bảng thô ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h07/` (`p1_phan_ra.py` … `p7_mo_phong_bat_bien.py`, các `*.md`). Tổng CPU ≈ 13 phút.

**Kết luận một dòng: đáng thử, nhưng chỉ có một hướng.** Toàn bộ phần mất ở cột xoá qua kênh / ồn đi vào qua **điểm XLS-R (p6 / thành viên FT)**. 44 đặc trưng tay của verify gần như bất biến qua kênh, nhưng yếu. Vì vậy tầng verify của P4 **không thể** bù được (điều này giải thích vì sao kcombo, m1, z, NS-chuẩn hoá thua). Đòn bẩy duy nhất còn lại là làm **điểm FT bất biến kênh** bằng cách học có **ràng buộc nhất quán theo cặp** (gốc ↔ kênh / ồn). Để mọi ô hụt vượt ×0,60 cần xoá được khoảng 75 % độ dịch logit.

---

## 1. Chẩn đoán từ số có sẵn (lỗ nằm ở đâu, bao nhiêu điểm)

**1a. Phân rã cột xoá verify_v1** (p1, tái lập đúng bảng chính thức: gốc 17 / 31, ns2 12 / 17, zalo 5 / 8, gọi 10 / 13, volte 8 / 13, on10 9 / 13):

| ô (vi / en) | phủ đề cử fuse1 ±100 ms | p6 tại đỉnh trúng (tv) | Δlogit tại đỉnh, ghép đôi: p6 · HGB · điểm cuối (en) | tệp thật vmax p95 en · ≥ ngưỡng |
|---|---|---|---|---|
| gốc | 63 / 74 % | 0,59 / 0,72 | — | 0,15 · 1/118 |
| ns2_agc_only | 62 / 65 % | 0,30 / 0,50 | −0,79 · −0,85 · −0,82 | 0,26 · 3 |
| zalo | 52 / 58 % | 0,19 / 0,35 | −1,79 · −1,13 · −1,33 | 0,51 · 3 |
| gọi ghi lại | 56 / 61 % | 0,27 / 0,39 | −1,57 · −1,82 · −1,71 | 0,36 · 2 |
| volte | 52 / 58 % | 0,27 / 0,50 | −0,89 · −1,00 · −0,92 | 0,16 · 1 |
| on10 | 55 / 62 % | 0,47 / 0,29 | −1,39 · −1,55 · −1,51 | 0,53 · 4 |

**1b. Hoán đổi thành phần** (p1b): lấy lại thành phần của bản gốc tại đỉnh trúng rồi đếm số mối bắt được, vi / en.

| ô | kênh | + HGB gốc | + p6 gốc | + cả hai (giữ phủ của kênh) | gốc | cần (×0,60) |
|---|---|---|---|---|---|---|
| zalo | 5 / 8 | 7 / 12 | 10 / 16 | **15 / 28** | 17 / 31 | 11 / 19 |
| gọi ghi lại | 10 / 13 | 10 / 16 | 9 / 19 | **16 / 30** | 17 / 31 | 11 / 19 |
| volte | 8 / 13 | 7 / 16 | 11 / 19 | **15 / 26** | 17 / 31 | 11 / 19 |
| on10 | 9 / 13 | 10 / 18 | 10 / 19 | **16 / 27** | 17 / 31 | 11 / 19 |

Đọc bảng:
- Mất đề cử chỉ chiếm 2–5 mối (so cột «+ cả hai» với cột «gốc»).
- Phần lớn mất mát nằm ở **điểm tại đỉnh**, và chỉ hồi phục khi đổi lại **cả p6 lẫn HGB**.
- Vu oan không phải chỗ nghẽn: số tệp thật vượt ngưỡng chỉ đi từ 1 lên 1–4 trên 118.

**1c. HGB mất điểm vì đâu** (p4; HGB cột xoá học lại OOF theo công thức verify_v1, bỏ 2 cột «bất ngờ»; đặc trưng tính lại tại **cùng vị trí** trên bản gốc và bản kênh):

| AUC vi / en | ns2_agc | zalo | on10 |
|---|---|---|---|
| gốc | 0,68 / 0,79 | 0,72 / 0,85 | 0,75 / 0,84 |
| kênh | 0,59 / 0,66 | 0,50 / 0,57 | 0,55 / 0,58 |
| kênh + **10 cột p6** lấy từ gốc | **0,68 / 0,80** | **0,72 / 0,86** | **0,74 / 0,82** |
| kênh + **mọi đặc trưng tay** lấy từ gốc | 0,59 / 0,65 | 0,51 / 0,57 | 0,55 / 0,59 |

Δlogit HGB tại mối (trung vị) theo cùng ba bản trên, lần lượt ns2 / zalo / on10:
- bản kênh: −0,19 / −0,79 / −0,34;
- khi đổi lại p6: +0,03 / +0,09 / −0,02;
- khi đổi lại đặc trưng tay: −0,13 / −0,81 / −0,28.

→ **Toàn bộ phần HGB mất là phần p6 ở bên trong HGB.** Riêng cột p6 tụt AUC en 0,73 → 0,52 (ns2), 0,85 → 0,56 (zalo), 0,88 → 0,55 (on10). Vì thế học lại tầng verify (kcombo), bỏ trộn (m1) hay thêm đề cử (z) đều không thể gỡ lỗ.

**1d. Bản tốt nhất t5 trên T4.5** (p5; cột xoá của t5 = trung bình 7 bản verify = t4):

| ô | ×vi | ×en | so với verify_v1 (vi / en) |
|---|---|---|---|
| ns2_agc | 0,79 | **0,67 ✅** | 0,71 / 0,55 |
| aac32 | 0,79 | 0,79 | — |
| amrwb_dtx | 0,79 | **0,58 ✘** | 0,76 / 0,65 (en lùi) |
| on10 | **0,53 ✘** | **0,52 ✘** | 0,53 / 0,42 |

Ghi chú:
- **T4.5 kênh ứng dụng (zalo / gọi / volte) của t5 chưa từng được đo**, vì các thành viên FT chưa chấm `p4_dieukien_kenh`. Số ×0,26–0,59 trong BRIEF là của verify_v1.
- Mỗi ô n ≈ 120, nên sai số chuẩn của tỉ lệ ≈ ±0,12 quanh 0,6. Các ô nằm sát ngưỡng là trong nhiễu.

## 2. Ý tưởng (xếp hạng)

1. **FT-3c — tinh chỉnh XLS-R (công thức B, L7–12) với cặp nhìn (x, K(x)) và loss nhất quán theo khung**, nhánh gốc làm thầy (dừng gradient), áp lên **cả mối lẫn khung tệp thật**. K lấy từ một ngân hàng kênh **khác tham số** bộ chấm:
   - WebRTC NS 1 / 3 ± AGC;
   - AAC 24 / 48;
   - AMR-WB 8,85 / 15,85 / 23,85, có và không DTX;
   - Opus voip 12 / 20 + mất gói 1–5 %;
   - ồn MUSAN, tập tệp khác on10, 5–20 dB.

   → **đáng thử (hướng chính).**
2. **Đo T4.5 kênh ứng dụng cho t5** (chấm 5 thành viên FT trên `p4_dieukien_kenh`, rồi vfdt5 / 7 bản verify). Việc này không nâng điểm, nhưng là **số nền bắt buộc**. Theo phép nhân ×ns2 · ×aac32 thì t5 zalo en ước ×0,40–0,50, vẫn hụt. → **làm ngay (đo).**
3. **Trọng số ensemble theo kênh ước lượng** (ước SNR / dải tần / dấu NS → chọn tập con bền trong 7 bản verify; ví dụ vft3b on10 en 20 / 35 so với t4 17 / 33). Mức lãi ±2–3 mối, trong nhiễu; chọn trên bộ chấm thì quá khớp. → **thấp.**

Đóng mới trong đợt này (thăm dò ở §4): NS-chuẩn hoá ở tầng verify (cổng h06 §7.2); HGB «p6 tương đối» / chỉ đặc trưng tay; 3 đặc trưng tay tự chuẩn hoá mới (f0 ngắn, nhảy log-mel 300–3400 Hz, nhảy năng lượng); vết AGC / musical noise làm dấu mối.

## 3. Cơ chế

- **Kênh / ồn làm hỏng thứ hạng của điểm FT, nhưng tín hiệu ở mối vẫn còn.** Đặc trưng tay tại mối giữ tương quan Spearman 0,84–0,98 giữa bản gốc và bản kênh. h06 đo gai cao tần ở mối sống qua NS (0,72 → 0,77). Nhưng mô hình FT học chủ yếu trên miền sạch, nên logit tại mối tụt 0,8–1,8.
- Học thêm dữ liệu kênh chỉ bằng CE (FT-2 có 4 cấu hình kênh; D′ có NS 2 + AGC) cho bất biến **hẹp và lệch**:
  - dưới ns2_agc, D′ thu độ dịch logit tại mối en từ −1,44 (B) về **−0,16**, nhưng vi giữ nguyên (−0,58 → −0,57);
  - dưới on10, D′ **tệ hơn** (en −2,29 so với −1,75); D3 (vang sau) lại bền nhất với ồn (−0,69).
- Loss nhất quán theo cặp ép **cùng một mối** (và cùng một khung tệp thật) có cùng điểm qua mọi K. Đây đúng là đại lượng mà 1b / 1c chỉ ra là cần sửa. Nhánh thầy là bản gốc nên điểm trên dữ liệu sạch được neo lại. H2 LoRA + tăng cường không có cái neo này nên đã sập trên sạch.
- Vết của chính kênh (gain AGC, musical noise, gating của NS) **không thể** đánh dấu mối khi kênh đặt **sau** khi sửa, vì bộ xử lý không biết mối nằm đâu. Số đo xác nhận: rmsL − R có Spearman 0,96, dịch 0; AGC không làm phẳng bước nhảy âm lượng; VAD sau NS-chuẩn hoá trùng 100 %. Những vết này chỉ dùng được để **ước lượng kênh**, hoặc cho thứ tự «kênh → sửa» (h06 §7.3, dễ hơn).

## 4. Bằng chứng

**Thăm dò (CPU):**
- **p2 — từng thành viên, độ dịch logit tại mối (trung vị, ghép đôi):**
  - ns2_agc en: fuse1 −0,87 · FT-2 −1,51 · B −1,44 · **D′ −0,16** · D3 −0,41 · e5 −1,01;
  - ns2_agc vi: −0,55 · −0,60 · −0,58 · −0,57 · −0,43;
  - on10 en: −1,42 · −2,10 · −1,75 · **−2,29** · **−0,69** · −1,59.

  Ngưỡng của từng FT riêng bão hoà ở 1,000 (float16), nên tỉ lệ × chỉ thô (`p2_thanh_vien_*.md`).
- **p4 — từng đặc trưng (ns2 / zalo / on10):**
  - NS hạ sàn nhiễu −0,25 IQR, nhưng hiệu sàn L − R giữ nguyên (Spearman 0,92–0,96). AUC của sàn nhiễu ≈ 0,5–0,69 cả trước lẫn sau kênh (xoá trong cùng bản ghi → hai phía cùng sàn).
  - Dải > 3,4 kHz không mất ở ns2 (NS không lọc thông thấp). Chỉ AAC 32 ở 16 kHz cắt.
  - 3 đặc trưng mới tự chuẩn hoá: AUC 0,50–0,64, bất biến (Spearman 0,57–0,92) nhưng yếu.
- **Cổng NS-chuẩn hoá (h06 §7.2):** cho cả hai phía qua NS 2 + AGC.
  - Khoảng cách ghép đôi của đặc trưng tay chỉ co còn 0,51–0,80 (flux tăng 1,13–1,16). Với on10 khoảng cách còn **tăng** 1,3–1,9×.
  - AUC HGB khi NS-chuẩn hoá: 0,58 / 0,67 · 0,49 / 0,59 · 0,55 / 0,59, bằng bản kênh.
  - → **không qua cổng, đóng ở tầng P4.** Bản NS-chuẩn hoá ở tầng XLS-R chưa đo được trên CPU.
- **p6 — biến thể HGB:** bỏ mọi cột p6 (chỉ đặc trưng tay + L12) thì sạch tụt 0,84 / 0,86 → 0,70 / 0,70, còn dưới kênh lại cao hơn (ns2 0,71 / 0,69; zalo 0,64 / 0,67; on10 0,64 / 0,62). Nhưng TPR ở FPR 5 % sau khi trộn ½ logit p6 không hơn (0,11–0,34 so với 0,12–0,29). → bất biến mà yếu; **đóng.**
- **p7 — mô phỏng FT bất biến một phần r** (logit tại đỉnh trúng dịch về gốc theo tỉ lệ r; phủ đề cử giữ như kênh), ×vi / en:

| r | zalo | gọi | volte | on10 | ns2_agc | amrwb_dtx |
|---|---|---|---|---|---|---|
| 0 | 0,29 / 0,26 | 0,59 / 0,42 | 0,47 / 0,42 | 0,53 / 0,42 | 0,71 / 0,55 | 0,71 / 0,61 |
| 0,5 | 0,41 / 0,52 | 0,53 / 0,55 | 0,47 / 0,55 | **0,65 / 0,61** | 0,76 / 0,74 | 0,76 / 0,68 |
| 0,75 | 0,59 / **0,68** | **0,65 / 0,71** | **0,71 / 0,71** | 0,71 / 0,77 | 0,76 / 0,90 | 0,82 / 0,77 |
| 1 | 0,88 / 0,90 | 0,94 / 0,97 | 0,88 / 0,84 | 0,94 / 0,87 | 0,94 / 1,00 | 0,94 / 0,77 |

**Tài liệu (2023–2026):**

| nguồn | năm | kết quả chính | liên quan |
|---|---|---|---|
| Luong+, Robust Localization of Partially Fake Speech, [arXiv 2507.03468](https://arxiv.org/abs/2507.03468) | 2025 | CFPRF: EER 20 ms 7,61 % trong miền → 43,25 % / 27,59 % ngoài miền | định vị rất mong manh ngoài miền, khớp lỗ T4.5 |
| Li, Chen, Wei, Robustness of ADD under Real-World Corruption, [arXiv 2503.17577](https://arxiv.org/pdf/2503.17577) | 2025 | 18 kiểu hỏng; tăng cường đúng đích hoặc SE lúc suy luận giúp với ồn / MP3 | cấp câu; SE lúc suy luận ≈ khử vang trước detector (P4 đã đóng: hại) |
| Wang+ SECM-Joint, [IEICE 2025](https://www.jstage.jst.go.jp/article/transinf/advpub/0/advpub_2025EDP7044/_article/-char/en) | 2025 | SE độc lập với CM **không hiệu quả**; phải học chung | khớp thăm dò: NS-chuẩn hoá độc lập ở tầng verify không giúp |
| Anacin+, [arXiv 2603.14767](https://arxiv.org/abs/2603.14767) (CC BY-NC-SA) | 2026 | chất lượng SE cao ≠ EER thấp | như trên |
| ASVspoof 5, [arXiv 2408.08739](https://arxiv.org/pdf/2408.08739); Vicomtech-UGR [2408.10361](https://arxiv.org/pdf/2408.10361) | 2024 | C01–C11 (Opus, AMR, Speex 16 / 8 kHz, MP3 + Encodec); RawBoost chỉ đỡ một phần | cấp câu; không có NS / AGC |
| Kuhlmann+, [arXiv 2601.21886](https://arxiv.org/abs/2601.21886) | 2026 | ràng buộc nhất quán theo đoạn (kiểu huấn luyện codec) cho bộ dự đoán khung: precision PartialSpoof 31,7 → 62,3 % | cùng họ cơ chế «nhất quán giữa hai cách nhìn» ở cấp khung |
| Wav2code [arXiv 2304.04974](https://arxiv.org/pdf/2304.04974) (2023); HuBERT-VIC [arXiv 2508.12292](https://arxiv.org/abs/2508.12292) (2025) | 2023–25 | L2 / VICReg kéo biểu diễn SSL của bản ồn về bản sạch (thầy) → ASR bền với ồn | bằng chứng loss nhất quán cặp sạch ↔ hỏng tạo được bất biến trên SSL |
| CodecFake / CodecFake+ ([2406.07237](https://arxiv.org/abs/2406.07237), [2501.08238](https://arxiv.org/abs/2501.08238)) | 2024–25 | codec **neural** tổng hợp | không liên quan kênh điện thoại; không có partial |
| RTCFake ([2604.23742](https://arxiv.org/abs/2604.23742), đã nêu ở h06) | 2026 | 7 nền tảng RTC; nhất quán theo âm vị (PCL) 13,79 → 5,81 % EER | cấp câu; ủng hộ hướng nhất quán |

Chưa tìm thấy bài nào đo định vị ghép / xoá dưới WebRTC NS / AGC; đây vẫn là ô trống (giống kết luận h06).

## 5. Khác gì các hướng đã đóng

| hướng đã đóng | khác ở đâu |
|---|---|
| kcombo (thêm dữ liệu kênh vào HGB), m1, z | Nhắm tầng XLS-R, không nhắm tầng verify. 1c chứng minh tầng verify không có chỗ để bù. |
| FT-2 có 4 cấu hình kênh; D′ có NS 2 + AGC; D3 có vang | Những bản đó chỉ học CE trên mẫu độc lập, nên bất biến hẹp (D′ en ns2 có, vi không, on10 tệ hơn). Ở đây thêm **loss nhất quán theo cặp** với thầy là nhánh gốc, và phủ NS + codec + ồn cùng lúc. Cặp «kho ↔ ns2agc» đã có sẵn trong `p4_hoc_ft3` nhưng chưa từng được dùng làm cặp. |
| H2 LoRA + tăng cường (sập trên sạch) | Ở đây là FT toàn tầng L7–12 theo công thức B (đã chạy tốt), và nhánh sạch giữ CE gốc + làm thầy. |
| v2a (đầu L12 đóng băng + kênh) | Ở đây các tầng được học. L12 đóng băng bất biến nhưng yếu (zd: Spearman 0,86–0,94, AUC 0,50–0,62). |
| NS-chuẩn hoá (h06 §7.2), khử vang trước detector | Không có bộ tiền xử lý. Bất biến được học bên trong mô hình. |

## 6. Cách làm trong khung P4

- **Dữ liệu.**
  - Nguồn: natvi / naten của các fold học (như B), cộng `p4_hoc_ft3` (dùng cặp kho ↔ ns2agc có sẵn).
  - Mỗi mẫu học sinh thêm một cách nhìn K(x) **sau khi sửa**, xác suất 0,5.
  - K lấy từ ngân hàng kênh ở §2.1. **Không** dùng đúng 5 cấu hình app, `on10` / `on25` hay tệp ồn của bộ chấm.
  - Nhãn khung giữ nguyên, vì `channels.align` lệch ≤ 4 ms.
- **Học** (bọc `experts/P4/ft3.py`, không sửa mã P0):
  - loss = CE(x) + CE(K(x)) + λ · KL đối xứng của hậu nghiệm khung các cột 0 / 1 / 4, giữa sg(f(x)) và f(K(x)); λ = 1, không quét.
  - Thêm một biến thể có L2 ẩn tầng L9 nếu fold 0 hoà.
  - Seed và fold như ft3b.
- **OOF.** Fold k học trên người nói ≠ k. Chấm `p4_tachkenh`, `p4_dieukien`, **`p4_dieukien_kenh`** (chưa từng chấm bằng FT) cùng mọi bộ P4. Tiếp theo: `ft3_ghep` → fuse1‴ → `cham_bo_moi --ban vft3c --p6-tron ft3c` → thay `vft3d` trong trung bình 7 bản → 3 dòng + T4.5 + `bao_3_dong_en`.
- **RTF.** Cùng kiến trúc FT-3r. Muốn RTF không đổi thì phải **thay** một nhánh FT, không được thêm (chạy thêm nhánh 6 tầng sẽ vượt 0,06, CONTEXT §25). Đường nộp thật: đề xuất P0 dùng ft3c thay FT-2 trong p6, như FT-3r. Lúc suy luận không tốn gì thêm (ngân hàng kênh chỉ dùng khi học).

## 7. Ước lượng tăng điểm (có căn cứ)

- Trần (r = 1, p7 / 1b): T4.5 xoá ×0,84–0,97 ở mọi ô kênh ứng dụng và on10.
- **Kịch bản giữa (r ≈ 0,5):**
  - on10 vi / en ×0,53 / 0,42 → **0,65 / 0,61 (qua)**;
  - ns2_agc en 0,55 → 0,74; amrwb_dtx en → 0,68;
  - gọi / volte en → 0,55; zalo → 0,41 / 0,52 (vẫn hụt).
- **Kịch bản tốt (r ≈ 0,75):** mọi ô qua, trừ zalo vi (0,59, sát ngưỡng).
- Căn cứ cho r:
  - D′ đạt r ≈ 0,89 cho en / NS (so với B), nhưng 0 cho vi;
  - Wav2code / HuBERT-VIC cho thấy loss nhất quán thu hẹp khoảng cách sạch ↔ ồn rõ hơn tăng cường thuần (cấp ASR, không phải cấp mối).
- Ước tính của tôi:
  - P(r ≥ 0,5 cả vi lẫn en) ≈ 40–50 %; P(r ≥ 0,75) ≈ 20 %;
  - 7a / 7b sạch ≈ không đổi (±0,01), vì có nhánh thầy neo; không kỳ vọng lãi trên dữ liệu sạch.

## 8. Chi phí

- Sinh cặp: trên CPU, theo lô khi học. Cách khác là sinh trước ~2 h CPU (≈ 9 k tệp × 1 cách nhìn).
- Fold 0 pilot: ≈ 3 GPU-giờ (hai cách nhìn ≈ 2× B, mà B mất ~95 phút).
- 5 fold: ≈ 15 GPU-giờ (2 GPU → ~8 h thực).
- Chấm: thêm `p4_dieukien_kenh` cho các thành viên ≈ 0,5–1 GPU-giờ.
- Công P4: 1,5–2 ngày.
- Việc 2.2 riêng: ≈ 0,5–1 GPU-giờ + 1 h CPU.

## 9. Rủi ro

- **Sụp điểm** (nhất quán thoả mãn bằng cách làm phẳng đầu ra): thầy dừng gradient + CE trên cả hai nhánh giảm rủi ro này. Cổng A kiểm TPR sạch.
- **Quá khớp toán tử của bộ chấm:** `p4_dieukien_kenh` dùng đúng thư viện WebRTC / ffmpeg, nên lãi T4.5 có thể lớn hơn lãi ngoài đời. Cần tách tham số, và báo thêm một toán tử ngoài (ví dụ một bộ NS khác như RNNoise, giấy phép BSD).
- **Bất biến đặc thù điều kiện** (bài học từ D′ / D3): thiếu loại nào trong ngân hàng thì ô đó không lên.
- n ≈ 120 mỗi ô, sai số chuẩn của × ≈ ±0,12: một lần đo chỉ phân giải được bước ≥ 0,25.
- Đường nộp phụ thuộc P0 thay nhánh FT.

## 10. Cổng đo

- **Cổng A (fold 0).** Dùng **bộ dev cặp riêng**: sinh từ nguồn natvi / naten fold 0 bằng chính các toán tử kiểu T4.5 nhưng khác seed và khác tệp ồn; không dùng bộ chấm. Qua khi đạt đủ ba điều:
  - r = 1 − Δ_ft3c / Δ_B ≥ 0,5 ở **cả vi lẫn en**, cho cả nhóm NS + codec lẫn nhóm ồn;
  - TPR xoá / ghép của FT dùng riêng trên natvi / naten fold 0 không dưới B quá 1 SE;
  - vmax tệp thật qua kênh không tăng.

  Không qua → dừng.
- **Cổng B (5 fold, ghep_thu do Long / P0 chạy).** Qua khi:
  - T4.5 xoá: ≥ 6 / 8 ô hụt (zalo, gọi, volte, on10 × vi / en) đạt ≥ ×0,60, **hoặc** trung bình × của 8 ô tăng ≥ +0,15;
  - dòng (b) 7a / 7b không tụt quá nhiễu (±0,015); vu oan (b) ≤ +1 tệp; en thô không tăng.

## 11. Kết luận

- **Ý 1, FT-3c nhất quán theo cặp: đáng thử.** Đây là hướng duy nhất còn đánh đúng chỗ mất. Trần cao (×0,84–0,97), nhưng cần r ≥ 0,75 mới qua hết, và xác suất đạt mức đó thấp (≈ 20 %).
- **Ý 2, đo T4.5 kênh ứng dụng cho t5: làm ngay**, vì số hiện tại của bản tốt nhất chưa có.
- **Ý 3, trọng số theo kênh: thấp.**
- **Đóng:** mọi chỉnh sửa ở tầng verify / đặc trưng tay cho kênh và ồn (NS-chuẩn hoá, p6 tương đối, đặc trưng tay mới, vết AGC / NS làm dấu mối).
