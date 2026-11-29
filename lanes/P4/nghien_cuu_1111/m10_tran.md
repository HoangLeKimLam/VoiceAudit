# m10_tran: TRẦN và KHẢ THI của từng requirement P0 chưa đạt (11/11)

Khoá m10, đợt n1111. Chỉ nghiên cứu, 0 GPU, không học. Khoá này được phép kết luận «không khả thi trong khung».

**Thăm dò của khoá này:**
- Mã: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/m10_tran/m10.py`.
- Bảng thô: cùng thư mục, `oracle.md`.
- Chạy trực tiếp, mỗi lần < 60 s, 1 luồng, `taskset 33-39 nice 19`. Không xếp job: job `00_m10_tran_oracle` đã xếp rồi rút lại vì chạy tay đủ nhanh.
- Không dùng `run_serial` / `ghep_thu`.

**Thước:** lớp `Danh` của k10 (`experts/P4/n1011/k10_nguong/danh_gia.py`) = đúng đường `bao_3_dong` (b) vi / `bao_3_dong_en` (b1) en. Ctx9 nạp một lần rồi thay cột ghép / xoá trong bộ nhớ.
- Tái lập vft4v @ 0,4 %: 0,698 / 0,347, 6/570; en 0,853 / 0,368. Khớp 3 chữ số.
- Req 10 tính theo mẫu số [req_check] (bỏ tệp Constraint 04), giải mã P0 thường (`decode_file`), **không** dùng A1.
  - Xoá: khớp k07 (0,225 / 0,235).
  - Ghép: thấp hơn A1 khoảng 0,025 (vi) / 0,04 (en), vì A1 ghép lại mép.
- Mọi số là **OOF dev** natvi / naten, 3 seed (vft4v / vft4vs1 / vft4vs2), **@ 0,5 %/kênh (chính thức)** trừ khi ghi khác.
- Không dùng bộ nghe, `p4_suatay_claude`, lockbox.

## 1. Chẩn đoán từ số có sẵn

### 1.1 Nền @ 0,5 % (3 seed)
| | 7a vi F1 (R / P) | 7b vi | 7a en | 7b en | Req 10 ghép vi / en (giải mã thường) | Req 10 xoá vi / en | vu oan vi / en (g · x) |
|---|---|---|---|---|---|---|---|
| s0 | 0,706 (0,58 / 0,91) | 0,356 (0,23 / 0,75) | 0,854 | 0,383 | 0,507 / 0,721 | 0,233 / 0,248 | 6/570 (3 · 3) · 10/660 (6 · 4) |
| s1 | 0,701 (0,57 / 0,91) | 0,310 (0,19 / 0,81) | 0,855 | 0,467 | 0,498 / 0,693 | 0,191 / 0,336 | 8/570 (4 · 4) · 8/660 (5 · 3) |
| s2 | 0,684 (0,54 / 0,92) | 0,364 (0,24 / 0,75) | 0,841 | 0,508 | 0,459 / 0,656 | 0,241 / 0,381 | 8/570 (5 · 3) · 14/660 (9 · 5) |
| **TB** | **0,697** | **0,343** | 0,850 ✅ | **0,453** | 0,488 / 0,690 (A1 s0: 0,527 / 0,762) | **0,222 / 0,322** | 1,05–1,40 % · 1,2–2,1 % |

Nhận xét: @ 0,5 % hơn @ 0,4 % rất ít, Δ 7a vi chỉ +0,003 đến +0,03. **Ngân sách không phải đòn bẩy.**

### 1.2 Nới ngân sách cũng không tới đích (vft4v, 3 seed)
| f03 | 7a vi | 7b vi | 7b en | Req 10 ghép en | vu oan vi |
|---|---|---|---|---|---|
| 0,5 % | 0,68–0,71 | 0,31–0,36 | 0,38–0,51 | 0,66–0,72 | 6–8 |
| 1 % | 0,73–0,74 | 0,37–0,42 | 0,53–0,56 | 0,71–0,75 | 14–17 |
| 2 % | 0,75–0,77 | 0,42–0,45 | 0,58–0,62 | 0,76–0,77 | 22–28 |
| **5 %** | **0,77–0,79** | **0,47–0,50** | **0,62–0,64** | 0,76–0,78 | 51–59 |

Kể cả khi nới ngân sách gấp 10 lần (5 %/kênh), **7a vi < 0,80, 7b vi < 0,50, 7b en < 0,65**.

⇒ Thiếu hụt nằm ở **thứ hạng điểm của mốc thật so với đỉnh giả**, không nằm ở điểm vận hành.

### 1.3 Phân rã mốc (seed TB @ 0,5 %; R của O1 = phần có ứng viên đúng loại)
| | bắt được | có ứng viên nhưng chấm thấp | không có ứng viên đúng loại |
|---|---|---|---|
| ghép vi | 57 % | 39 % | 4 % |
| ghép en | 81 % | 18 % | 1–2 % |
| xoá vi | 22 % | 55 % | **23 %** (O2 hai cột: 15 %) |
| xoá en | 32 % | 55 % | 13 % (O2: 8 %) |

Cùng chiều với h01 (t5: lỗ đề cử xoá 22 % / 10 %).

## 2. Trần trong khung (oracle trên OOF có sẵn)

**Các oracle** (thay cột verify trong bộ nhớ; verify thưa: ứng viên = khối điểm > nền):
- **O1: verify hoàn hảo trên ứng viên hiện có.**
  - Khối gần mốc thật cùng loại → 0,999. Ngưỡng: ghép ≤ 0,5 s, xoá ≤ 0,75 s.
  - Mọi khối khác → nền, kể cả trên tệp thật. Ngưỡng vì thế sụp về nền.
- **O1r: chỉ cứu recall.** Khối đúng → 0,999, giữ nguyên khối sai, nên đuôi tệp thật không đổi.
- **O2:** O1 cộng phân loại hoàn hảo, tức khối ở cột nào cũng được chuyển về cột đúng loại.
- **O3: đề cử đủ + hoàn hảo.** Một đỉnh 1 khung tại mọi mốc thật. Đây là trần cấu trúc của giải mã P0 (cặp 5 s, 2 dòng / 14 s).
- **lift f:** cứu ngẫu nhiên một tỉ lệ f số ứng viên đúng (rng 7), giữ nguyên mọi thứ khác. Đây là đường cong «verify tốt hơn bao nhiêu thì đủ».
- **T-boN: gỡ đuôi.** Bỏ N tệp thật vi có max ghép cao nhất khỏi CẢ tập đặt ngưỡng LẪN tập chấm. Mô phỏng giả thuyết «các tệp đó có vết biên tập thật, nhãn sai».

| oracle @ 0,5 % (s0 / s1 / s2) | 7a vi | 7b vi | 7b en | Req 10 ghép vi | Req 10 ghép en | Req 10 xoá vi | Req 10 xoá en |
|---|---|---|---|---|---|---|---|
| nền | 0,706 / 0,701 / 0,684 | 0,356 / 0,310 / 0,364 | 0,383 / 0,467 / 0,508 | 0,507 / 0,498 / 0,459 | 0,721 / 0,693 / 0,656 | 0,233 / 0,191 / 0,241 | 0,248 / 0,336 / 0,381 |
| lift 0,20 | 0,778 / 0,785 / 0,764 | 0,464 / 0,472 / 0,499 | 0,523 / 0,586 / 0,613 | 0,574 / 0,569 / 0,541 | 0,762 / 0,736 / 0,700 | 0,32 / 0,32 / 0,36 | 0,37 / 0,45 / 0,49 |
| lift 0,35 | 0,828 / 0,833 / 0,814 | 0,554 / 0,586 / 0,575 | 0,600 / 0,656 / 0,678 | 0,628 / 0,631 / 0,610 | 0,790 / 0,776 / 0,735 | 0,41 / 0,43 / 0,43 | 0,44 / 0,52 / 0,56 |
| lift 0,50 | 0,865 / 0,867 / 0,859 | 0,648 / 0,672 / 0,661 | 0,684 / 0,721 / 0,746 | 0,694 / 0,697 / 0,682 | 0,812 / 0,802 / 0,770 | 0,50 / 0,52 / 0,52 | 0,54 / 0,60 / 0,64 |
| **O1r** (f = 1, giữ đuôi) | 0,935 / 0,934 / 0,939 | 0,855 / 0,861 / 0,863 | 0,91 | 0,892 / 0,895 / 0,893 | 0,903 / 0,913 / 0,910 | **0,767 / 0,767 / 0,783** | 0,850 / 0,865 / 0,867 |
| **O1** verify hoàn hảo | 0,943–0,946 | 0,868–0,878 | 0,92–0,93 | 0,894–0,897 | 0,913–0,922 | **0,767–0,783** | 0,856–0,872 |
| O2 (+ loại hoàn hảo) | 0,947–0,950 | 0,913–0,923 | 0,957 | 0,911–0,914 | 0,931–0,936 | 0,841–0,857 | 0,917–0,919 |
| O3 đề cử đủ | 0,982 | 1,000 | 1,000 | 0,988 | 0,993 | 1,000 | 1,000 |
| T-bo10 (gỡ 10 tệp đuôi) | 0,766 / 0,775 / 0,785 | không đổi | — | 0,607 / 0,640 / 0,624 | — | không đổi | — |
| **T-bo15** | **0,801 / 0,789 / 0,802** | không đổi | — | 0,687 / 0,658 / 0,669 | — | không đổi | — |
| T-bo15x (15 tệp đuôi cột xoá) | 0,70–0,71 | 0,472–0,483 | — | — | — | 0,37–0,38 | — |
| T-ng10 (chỉ khỏi ngưỡng, k10) | 0,760–0,780, vu oan **17–19/570** ✘ | | | | | | |

**Đọc bảng:**
1. **Lượng cần cứu f\*** để chạm ngưỡng, nội suy tuyến tính, 3 seed. f\* tính trên số mốc **đã có ứng viên** mà đang bị chấm thấp.

| chỉ tiêu | f\* | ghi chú |
|---|---|---|
| 7a vi | **0,25–0,31** | |
| 7b en | **0,29–0,44** | |
| 7b vi | **0,46–0,50** | |
| Req 10 ghép en | **0,10–0,37** | đã cộng phần A1 (+0,04) |
| Req 10 ghép vi | **≈ 0,65–0,75** | |
| Req 10 xoá en | **≈ 0,81–0,89** | |
| Req 10 xoá vi | **≈ 1,0** | O1 0,767–0,783: chỉ s2 chạm 0,78 |

2. **Req 10 xoá vi không đạt được trên tập ứng viên hiện có, dù verify hoàn hảo.**
   - 2 / 3 seed dừng ở 0,767; seed còn lại 0,783, sát ngưỡng.
   - Muốn vượt cần thêm hai thứ: phân xử loại hoàn hảo, và đề cử ở cả hai cột (O2 0,84–0,86).
   - Mà h01 đã cho thấy mốc chưa đề cử có bằng chứng ≈ 0 ở cả 8 nguồn.
3. **Đuôi tệp thật:**
   - Gỡ cả 15 tệp YouTube giữ ngưỡng thì 7a vi = **0,789–0,802**, vừa chạm ngưỡng ở 2 / 3 seed, vu oan vẫn 7–8/555.
   - Gỡ 10 tệp: 0,77–0,79.
   - ⇒ Kể cả khi m02 chứng minh **cả 15 tệp** có vết biên tập thật (nhãn sai), 7a vi chỉ tới **ngưỡng, không có lề**. Chỉ dời ngưỡng (k10) thì vu oan ×3, không hợp lệ.
   - Đuôi không giữ 7b: gỡ 15 tệp đuôi cột xoá chỉ đưa 7b vi lên 0,48.
4. **Đề cử không phải nút thắt của 7a, cũng không phải nút thắt chính của 7b.** Đó là trần O1 so với O3:
   - 7a vi: +0,04.
   - 7b vi: +0,13 (và O2 đã lấy +0,05 trong số đó).

### 2.1 Nhịp tiến của dự án (để quy f\* ra «khả thi»)
- **7a vi:** 0,598 (ngansach3, 20/10) → 0,662 (t5, 09/11) → 0,698 (vft4v, 10/11).
  - Cộng +0,10 trong 3 tuần.
  - Bước lớn nhất (FT-4v) ≈ +0,04–0,08, tương đương **lift ≈ 0,1–0,2**.
  - K2 (đang chạy, 1 seed) +0,03.
- **7b vi:** 0,197 → 0,401 (t5) → 0,343 (vft4v).
  - Từ t5 đến nay **0 hướng nào nâng 7b vi**. Đã đóng hơn 17 hướng: k01, k05, k09, S1, S3, S4, S6, E3, E6, D3, I1–I4…
  - k01 / k05: AUC ứng viên 0,864 → 0,865.
- **Cảnh báo:** f\* là cứu **ngẫu nhiên**. Bộ chấm thật sẽ cứu mốc dễ trước, nhưng cũng tạo thêm đỉnh giả trên tệp thật. Lift giữ đuôi nguyên, nên f\* là **cận dưới lạc quan** của lượng thông tin cần thêm.

## 3. Trần SOTA ngoài (tài liệu 2021–2026)

**Kết luận tài liệu:**
- Không bài nào đo đúng bài của ta. Bài của ta gồm: lời người thật ghép / xoá cùng người nói; F1 **theo thao tác**; dung sai 500 ms; ngưỡng đặt theo **vu oan cấp tệp 0,5 %** trên tệp thật; CPU RTF 0,06.
- Mọi số dưới đây là **F1 / EER cấp khung** trên đoạn chèn TTS / VC, ngưỡng tại EER hoặc 0,5. Vu oan cấp tệp ở đó cỡ 5–20 %. **Không so trực tiếp được.**

| nguồn | năm | bài | số chính | so được? |
|---|---|---|---|---|
| PartialSpoof ([2204.05177](https://arxiv.org/abs/2204.05177); CFPRF [2407.16554](https://arxiv.org/abs/2407.16554)) | 2023 / 2024 | chèn đoạn TTS / VC, en | EER 20 ms 1,7–7,6 % trong miền; F1 khung 90,5 % (CFPRF @ ngưỡng EER) | không: đoạn chèn là máy, khung, ngưỡng EER |
| Ye+ «Boundary and Intra-Segment Learning» ([2609.25822](https://arxiv.org/abs/2609.25822)) | 09/2026, preprint | PartialSpoof | EER 2,52 %, F1 97,4 % | không: như trên |
| HAD / Half-Truth ([2104.03617](https://arxiv.org/abs/2104.03617)) | 2021 | thay từ bằng TTS, zh | ngoài miền: CFPRF F1 khung 49,2 %, reCFPRF 67,6 % @ EER ([2507.03468](https://arxiv.org/abs/2507.03468) bảng 5) | không |
| ADD 2023 Track 2 ([2408.04967](https://arxiv.org/abs/2408.04967); hạng 1 DKU [2308.10281](https://arxiv.org/abs/2308.10281)) | 2023 | định vị vùng giả, zh | hạng 1: **F1 đoạn 60,66 %**, đúng câu 82,23 %, điểm 0,6713; hạng 2–5: F1 51,7–54,6 % | không: TTS, F1 khung đoạn |
| LlamaPartialSpoof ([2409.14743](https://arxiv.org/abs/2409.14743); [2507.03468](https://arxiv.org/abs/2507.03468)) | 2025 | partial TTS kiểu LLM, en | phát hiện EER tốt nhất 24,4 %; định vị CFPRF EER 20 ms 43,3 %, F1 khung 61–70 % | không |
| SigPointer, Moussa+ ([2307.05641](https://arxiv.org/abs/2307.05641), Interspeech 2023) | 2023 | **ghép / xoá / chép lời thật** (Hi-Fi TTS + mô phỏng phòng), en, 0–5 mối | khung 500 ms: Recall 0,57, Jaccard 0,52; gộp 2 s: J 0,73 (1 mối). **Không báo precision / vu oan** | **gần nhất về nội dung**, vẫn không so được (không ngưỡng vu oan) |
| PartialEdit ([2506.02958](https://arxiv.org/abs/2506.02958), Interspeech 2025) | 2025 | sửa bằng neural editing | detector học PartialSpoof hỏng; **tự nhận chưa định vị được xoá** | định tính: xoá chưa ai giải |
| HQ-MPSD ([2512.13012](https://arxiv.org/abs/2512.13012)) | 12/2025 | 8 ngôn ngữ, mối đặt theo căn chỉnh cưỡng bức (ít dấu biên) | SOTA tụt > 80 % | định tính: khớp bậc «kỹ» / cắt giữa lặng của ta |

**Đọc cho ta:**
- **7a en 0,85** ở vu oan tệp 0,5 % đã ngang hoặc hơn mọi số ngoài miền đã công bố. Các số đó là F1 khung 0,5–0,7, ở vu oan cao hơn nhiều.
- **7b 0,34–0,45:** tài liệu không có số định vị xoá nào; PartialEdit ghi đây là vấn đề mở.
  - ⇒ **Trần SOTA cho 7b, Req 10 xoá = «chưa có»**. Đích 0,65 / 0,78 không có tiền lệ công bố.
- Không bài nào báo hiệu năng dưới vang RT60 ≥ 0,6 s cho định vị mối nối; lý do đã có ở h06 / k02 / k03.

## 4. Bảng trần — xác suất đạt

Xác suất là **ước lượng chủ quan có căn cứ**: f\*, nhịp tiến §2.1, số hướng đã đóng. Khung = kiến trúc hiện tại: verify + FT LoRA, 1 GPU học, RTF 0,06, OOF dev.
- Đạt trên tập khoá còn cần lề cỡ +0,02. Lý do: SD seed 0,01–0,03; SE của R ở n ≈ 900 mối khoảng 0,017.

| requirement (6Muc) | ngưỡng | hiện tại @ 0,5 % (3 seed) | trần trong khung (oracle) | trần SOTA ngoài | khoảng cách | cần gì (f\* = phần mốc có ứng viên phải cứu) | P(đạt) |
|---|---|---|---|---|---|---|---|
| **7a ghép — vi** | F1 ≥ 0,80 | 0,684–0,706 (TB 0,697) | O1 0,945; gỡ 15 tệp đuôi 0,79–0,80 | không có số so được (ADD 23: F1 khung 0,61, TTS) | −0,10 | f\* 0,25–0,31 (≈ 2–3 bước cỡ FT-4v), HOẶC chứng minh ≥ 15 tệp đuôi là nhãn sai **và** thêm +0,01 | **15–25 %** |
| 7a — en | ≥ 0,80 | 0,841–0,855 ✅ | 0,975 | | +0,05 | giữ | ✅ (≈ 90 % trên khoá) |
| **7b xoá — vi** | F1 ≥ 0,65 | 0,310–0,364 (TB 0,343) | O1 0,868–0,878; O2 0,92 | **chưa có** (PartialEdit: chưa định vị được xoá) | −0,31 | f\* 0,46–0,50; 7b vi đứng yên từ t5, 17+ hướng đóng | **< 5 %** |
| **7b — en** | ≥ 0,65 | 0,383–0,508 (TB 0,453) | O1 0,92–0,93 | chưa có | −0,20 | f\* 0,29–0,44; nới tới 5 % vẫn 0,62–0,64 | **5–10 %** |
| **10 Mốc — ghép en** | ≥ 78 % | A1 s0 0,762 (thường 0,656–0,721) | O1 0,91–0,92; k07: giải mã hoàn hảo 0,810 | không báo | −0,02 (s0) đến −0,08 (s2, ước) | f\* 0,10–0,37 (A1); m05 đang đo A1 3 seed | **35–50 %** |
| 10 — ghép vi | ≥ 78 % | A1 s0 0,527 (thường 0,46–0,51) | O1 0,894–0,897; giải mã hoàn hảo 0,563 | | −0,25 | f\* ≈ 0,65–0,75: cần 7a vi ≈ 0,87 | **< 5 %** |
| **10 — xoá vi** | ≥ 78 % | 0,191–0,241 | **O1 0,767–0,783 (< hoặc ≈ ngưỡng)**; O2 0,84–0,86 | chưa có | −0,56 | verify hoàn hảo + phân loại hoàn hảo + đề cử 2 cột | **≈ 0 % — không khả thi trong khung** |
| 10 — xoá en | ≥ 78 % | 0,248–0,381 | O1 0,856–0,872 | chưa có | −0,46 | f\* 0,81–0,89 | **< 2 %** |
| 11 IoU | ≥ 0,80 | 0,830 / 0,860 ✅ (A1) | | | | giữ | ✅ |
| ngân sách 0,5 %/kênh | ≤ 0,5 % mỗi kênh | vi g 3–5 / x 3–4 trên 570 (0,5–0,9 %); en g 5–9 / x 3–5 trên 660 (0,8–1,4 %); tổng vi 1,05–1,40 %, en 1,2–2,1 % | O1: 0 (bộ chấm hoàn hảo) | — | vi: trong nhiễu; en s2: ngoài nhiễu | hiệu chuẩn / ổn định đuôi theo fold (m06) | vi **50–60 %**, en 30–40 % |
| ≥ 60 % mức gốc: vang | ×0,6 | vang03 ×0,12–0,43, vang06 / 10 ≈ 0 | k03 (ngưỡng oracle): en ×0,36–0,43, vi ×0,15–0,18; h06 trần cơ chế vang03 ×0,5–0,7 | không có bài | ×−0,2 … −0,6 | mô hình bền vang mới hoàn toàn | vang03 en 10 %; **vang06 / 10 / chồng ≈ 0 %** |
| ≥ 60 %: Zalo / gọi / VoLTE | ×0,6 | ×0,2–0,6 | h07 trần nhất quán cặp r = 1: ×0,84–0,97 | | ô sát / xa | m08 kiểm bitrate < 24 kbps (ô dưới 24 kbps thì chỉ báo riêng) | 10–20 % (cả 6 ô) |
| ≥ 60 %: ồn 10 dB | ×0,6 | ghép ×0,60–0,83, xoá en ×0,34–0,67 | | | sát | | ghép 50 %, xoá ≤ 20 % |
| sửa tay (báo riêng) | ≥ 60 % | chưa đo vft4v; FT-4v riêng ghép vi 19 % / en 38 %, xoá 0 / 22 % | (không đo trần: cấm chọn trên bộ này) | | −0,4 | | **< 5 %** |
| 4 vu oan hệ thống | ≤ 3 % | vi 6,5–7,1 %, en 3,0–3,6 % (gồm lane khác) | phần P4 ≤ 1,4 %; P4 = 0 vẫn để vi ≥ 5 % | | | việc của P0 / P2 | ngoài tầm P4 |

**Ghi chú cột ngân sách** (Wilson 95 %; nhị thức dưới H0 = đúng 1 %/tệp cho 2 kênh):
- **vi:**
  - 6/570 = 1,05 % [0,48; 2,28]; 8/570 = 1,40 % [0,71; 2,74].
  - P(≥ 8 | 1 %) = 0,22 ⇒ **không phân biệt được với đích 1 %.**
- **en:**
  - 14/660 = 2,12 % [1,27; 3,53]; P(≥ 14 | 1 %) = 0,008 ⇒ seed 2 vượt thật.
  - Cột ghép en riêng: 9/660, P(≥ 9 | 0,5 %) = 0,007.
  - Ngưỡng en fold 4 = 0,28 so với 0,64 các fold khác (k10 `duoi`) ⇒ **lệch phân bố theo fold**, không phải nhiễu.

## 5. Ý tưởng (xếp hạng theo giá trị quyết định)
1. **Dồn sức vào 7a vi và Req 10 ghép en.** Đây là hai chỉ tiêu duy nhất có f\* ≤ 0,3 và có hướng đang chạy: K2 cho 7a vi; m05 / A1 cho Req 10 ghép en.
   - Req 10 ghép en: đường ngắn nhất là thêm mép cho các mối ghép en đã bắt. k07 cho trần giải mã 0,810, nên cần ~40 % phần trần đó.
2. **Kiểm nhãn 15 tệp đuôi vi (m02) như MỘT tay đòn, không phải lời giải.** Gỡ cả 15 cũng chỉ tới 0,79–0,80.
   - Cộng với K2 (+0,03) thì đường **7a vi ≈ 0,82** là đường duy nhất có lề.
   - Điều kiện: P0 nhận gỡ tệp có bằng chứng biên tập, như đã làm với VSS.
3. **Đưa bằng chứng cho P0** (không đổi mục tiêu, chỉ trình số để Long quyết):
   - **Req 10 xoá vi:** không khả thi trong khung, vì verify hoàn hảo trên ứng viên hiện có = 0,767–0,783.
   - **7b vi / en:** chưa có tiền lệ công bố cho định vị xoá lời thật. Đích 0,65 nằm trên mọi đường cứu < 50 %.
   - **vang06 / 10 / chồng:** oracle ngưỡng của k03 ≤ ×0,43 en / ×0,18 vi.
   - **Ngân sách vi:** 1,05–1,40 % không tách được khỏi 1 % ở n = 570.
4. **Không đầu tư thêm vào đề cử hay điểm vận hành:**
   - O3 − O1 chỉ +0,04 cho 7a.
   - Nới 10× ngân sách vẫn trượt 7a vi / 7b.

## 6. Cơ chế (vì sao trần như vậy)
- **Ngưỡng tệp thật 0,5 % đòi mốc thật phải vượt đỉnh giả lớn nhất của ~99,5 % tệp thật.**
  - Trần O1 cao (0,87–0,95): khi đuôi tệp thật biến mất thì gần như mọi ứng viên đúng đều qua.
  - Vậy toàn bộ khoảng cách là **phân tách đỉnh thật ↔ đỉnh giả ở đuôi**, không phải thiếu ứng viên (trừ xoá).
- **Xoá bị chặn hai lớp:**
  - 23 % mốc vi không có ứng viên đúng cột, bằng chứng ≈ 0 (h01).
  - 55 % có ứng viên nhưng đỉnh giả trên tệp thật cao ngang. Lý do: mối xoá trong lặng giống chỗ ngừng tự nhiên (h09: khi quét, AUC của dấu trong lặng ≈ 0).
- **Req 10 xoá ≡ R(7b) có dung sai:** vì thế trần O1 (R 0,77) chính là trần Req 10 xoá vi.

## 7. Bằng chứng
- Thăm dò: §1–§2. Thước tái lập vft4v 3 chữ số; Req 10 xoá khớp k07.
- Tài liệu: §3, số trích từ abstract / bảng của bài.
  - Số F1 HAD / LlamaPartialSpoof lấy từ 2507.03468, bảng 4–5.
  - SigPointer lấy từ bảng 1 bản HTML v4.
  - ADD 2023 lấy từ bảng VII của 2408.04967.
- Giấy phép: chỉ trích số, không dùng dữ liệu. PartialSpoof CC BY 4.0 (h04); không đề xuất dùng dữ liệu nào.

## 8. Khác gì các hướng đã đóng
- Đây không phải hướng cải tiến. Đây là **thước đo trần chung** cho mọi hướng.
- Khác h01 / k07: tính trên **vft4v 3 seed @ 0,5 %**, và thêm các phần mới:
  - oracle O1 / O2 / O3 cho mọi chỉ tiêu cùng lúc, kể cả Req 10;
  - đường cong lift f;
  - T-bo (gỡ đuôi ở cả ngưỡng lẫn chấm). k10 chỉ gỡ khỏi ngưỡng, nên vu oan tăng.

## 9. Cách làm trong khung P4
- 0 GPU, CPU ≈ 6 phút tổng (15 lần chạy < 60 s).
- Chạy lại cho bản mới: `m10.py <oof> base|or|t1|t2|lift`. OOF `{id: (T, 2)}` trong `experts/P4/oof/`.

## 10. Cổng đo đặt trước (đề xuất dùng f\* làm thước tiến độ)
- **Bản ứng viên cho 7a vi:**
  - Đạt khi 7a vi @ 0,5 % ≥ 0,80 ở 3 / 3 seed, và vu oan vi ≤ 8/570.
  - Tiến độ hợp lệ khi Δ ≥ +0,03 (≈ lift 0,1) ở ≥ 2 seed **và** trên dải f03 0,2–2 %.
- **Req 10 ghép en:** đạt khi [req_check] A1 ≥ 0,79 ở 3 seed (lề +0,01).
- **Req 10 xoá vi:** mọi đề xuất phải trước hết nâng **O1** (tập ứng viên) lên ≥ 0,82. Nếu không thì loại ngay, không cần chấm.

## 11. Rủi ro
- **f\* là cận dưới lạc quan:** cứu ngẫu nhiên, đuôi giữ nguyên.
- **O1 hơi lạc quan về P:** ứng viên đúng được định nghĩa bằng dung sai 0,5 / 0,75 s.
- **Req 10 ghép:** tính bằng giải mã thường, thấp hơn A1 ≈ 0,025–0,04.
- **T-bo15 giả định cả 15 tệp đều nhãn sai.** Cần bằng chứng m02. Nếu chỉ một phần nhãn sai thì lợi tỉ lệ thuận (gỡ 10 tệp: +0,07).
- Mọi số là OOF dev. Tập khoá chấm một lần nên SD seed (0,01–0,03) vẫn còn.

## 12. Kết luận
- **Đáng dồn sức:**
  - 7a vi: P 15–25 %; đường có lề duy nhất = K2 + đuôi m02.
  - Req 10 ghép en: P 35–50 %.
  - Giữ 7a en, Req 11.
- **Thấp:** 7b en (5–10 %); ngân sách vu oan en (lệch fold 4).
- **Không khả thi trong khung, cần đưa bằng chứng cho P0:**
  - Req 10 xoá vi (≈ 0 %): trần verify hoàn hảo 0,77–0,78;
  - Req 10 xoá en, Req 10 ghép vi, 7b vi (< 5 %);
  - vang06 / 10 / chồng (≈ 0 %);
  - sửa tay ≥ 60 % (< 5 %).
- **Đưa bằng chứng thống kê:** ngân sách vi (1,05–1,40 %) không tách được khỏi đích.
