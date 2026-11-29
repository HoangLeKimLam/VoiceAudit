# h14 — Đặc thù tiếng Việt: thanh điệu, đồng cấu âm thanh điệu, nhịp âm tiết, kéo dài cuối ngữ đoạn

> Agent nghiên cứu P4, 07/11/2026. Kết luận: **đóng**. Phần riêng của tiếng có thanh điệu chỉ nâng AUC thêm +0,004 đến +0,007 so với dấu hiệu F0 không xét thanh. Dấu hiệu F0 không xét thanh thì đã đóng hai lần (CONTEXT §19.E).
> Mọi số thăm dò dưới đây chỉ là **thăm dò** (bộ tự sinh, CPU, ~9 phút), không phải số chính thức. Không đụng `p4_suatay_claude` hay bộ nghe mù.

## 1. Ý tưởng
Cắt một từ tiếng Việt ở chỗ lặng trước từ (kiểu người sửa) giữ nguyên dạng sóng hai bên, nên vết nối băng rộng mà fuse1 bắt hầu như không còn. Nhưng tiếng Việt có 6 thanh (miền Nam 5, hỏi ≡ ngã) với đường F0 và kiểu phát âm (ngã / nặng có thanh hầu hoá) gắn vào từng âm tiết. Giả thuyết: ba ràng buộc ngữ âm của lời tự nhiên sẽ bị phá tại mối xoá.
1. **Đồng cấu âm thanh điệu thuận chiều (carryover):** F0 đầu âm tiết n+1 kế thừa trạng thái F0 cuối âm tiết n. Sau khi xoá, âm tiết bên phải vẫn mang phần kế thừa từ âm tiết **đã bị xoá**, không khớp với âm tiết bên trái mới.
2. **Đồng cấu âm nghịch chiều (anticipatory):** đuôi F0 âm tiết bên trái đã được phát âm hướng tới thanh của từ bị xoá.
3. **Kéo dài cuối ngữ đoạn / nhịp âm tiết:** âm tiết cuối ngữ đoạn dài hơn, đường thanh đầy hơn (đặc biệt ở tiếng Việt miền Nam, nơi ngữ đoạn chủ yếu đánh dấu bằng trường độ). Mối xoá có thể để lại một âm tiết «dáng cuối câu» mà lời vẫn chạy tiếp, hoặc ngược lại.

Cả ba được mô hình hoá **theo thanh** (thanh lấy từ dấu chữ trong lời ASR: huyền / sắc / hỏi / ngã / nặng / ngang, kèm cờ âm tiết tắc -p/-t/-c/-ch). Mô hình học phân bố «lời tự nhiên» rồi chấm phần dư tại ứng viên.

## 2. Cơ chế: vì sao có thể bắt được cái verify_v1 bỏ sót
- verify_v1 / fuse1 bắt **bất liên tục băng rộng tại seam** (CONTEXT §19.A). Nối ở chỗ lặng hoặc nối khớp dạng sóng xoá mất dấu đó: xoá kỹ 6 %, xoá nối khớp vi 7 %, sửa kiểu người vi xoá 8 % (số trích từ BRIEF §3).
- F0 và trường độ là thông tin **cấp âm tiết**, không nằm ở mẫu tại seam, nên về nguyên tắc sống qua crossfade, nối khớp và codec băng hẹp. Bộ chọn mối nối kiểu người không tạo ra một mẫu lạ nào, nhưng vẫn để nguyên một chuỗi thanh «không ai nói ra».
- Điều kiện để cơ chế có hiệu lực: (i) mối rơi vào **lời liền** (khe hữu thanh ngắn). Qua khoảng ngừng thì F0 tự nhiên đã reset nên chẳng còn gì để so. (ii) Phần dư đồng cấu âm phải lớn hơn biến thiên tự nhiên ở biên âm tiết (ngữ điệu, nhấn, lỗi bắt F0).

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Nội dung chính | Liên quan |
|---|---|---|---|
| Xu, *J. Phonetics* 25 — [pdf](https://www.homepages.ucl.ac.uk/~uclyyix/yispapers/Xu_JP97.pdf) | 1997 | Ở tiếng có thanh, đồng cấu âm thuận chiều mạnh hơn nghịch chiều; tác giả dẫn tiếng Việt là trường hợp thuận chiều trội | cơ chế 1 có cơ sở, cơ chế 2 yếu |
| Brunelle, «Northern and Southern Vietnamese tone coarticulation», *JSEALS* 1:49–62 | 2009 | Chỉ đọc được trích dẫn thứ cấp: thuận chiều trội, có khác Bắc / Nam. **Chưa đọc toàn văn, chưa có số Hz / st** | như trên |
| Brunelle, Hạ, Grice, *J. Phonetics* 59:23–39 — [kups](https://kups.ub.uni-koeln.de/25082) | 2016 | Đồng cấu âm thanh điệu Hà Nội «khó thấy» (inconspicuous): hiệu ứng nhỏ, phức tạp | độ lớn hiệu ứng nhỏ |
| Đào & Nguyễn, *JSEALS* 11.2:19–41 — [pdf](https://evols.library.manoa.hawaii.edu/server/api/core/bitstreams/77f006cc-4583-4d29-a944-926f95127eb0/content) (đã đọc) | 2018 | Câu kể tiếng Việt miền Nam chỉ có **declination nhẹ**; ngữ điệu nằm ở F0 toàn cục, tốc độ, cường độ và **âm tiết cuối** (dài hơn, đường thanh đầy hơn) | giải thích vì sao «F0 reset so xu hướng» (§19.E) vô dụng ở tiếng Việt |
| Brunelle và cs., *J. IPA*, Southern Vietnamese stress — [pdf](https://cambridge.org/core/services/aop-cambridge-core/content/view/13F3BF93FCA2C9BD365B2AC012C35B7D/S0025100316000402a.pdf/stress_and_phrasal_prominence_in_tone_languages_the_case_of_southern_vietnamese.pdf) | 2017 | Không có trọng âm từ. Hiện tượng gọi là «trọng âm cuối» thực chất là kéo dài cuối ngữ đoạn | cơ chế 3 có cơ sở |
| Nguyễn T. T. Trang, d'Alessandro và cs., Interspeech — [pdf](https://groupeaa.lisn.upsaclay.fr/_media/membres:cda:interspeech-cda-2014.pdf) | 2014 | TTS tiếng Việt: kéo dài âm tiết cuối ngữ đoạn chuẩn hoá z theo cấu trúc âm tiết và thanh (thanh dài 1–4, 5a; thanh ngắn 5b, 6a, 6b); MOS 3,95 so với 3,61 | trường độ phải chuẩn hoá theo thanh |
| Schweitzer & Vu, Interspeech — [isca](https://www.isca-archive.org/interspeech_2016/schweitzer16_interspeech.html) | 2016 | Nhận dạng thanh tiếng Việt tụt mạnh khi khác phương ngữ | rủi ro: dữ liệu trộn Bắc / Nam |
| Lu, Chuang, Baayen, arXiv [2409.07891](https://arxiv.org/abs/2409.07891) | 2024 | Lời hội thoại tiếng Hoa (Đài Loan): **tác động của thanh lên đường F0 nhỏ, tác động của danh tính từ lớn**; sandhi T3 hoàn toàn | khớp số đo ở §4 (thanh chỉ giải thích 3 % phương sai) |
| Prom-On, Xu, Thipakorn, qTA / [PENTAtrainer](https://www.homepages.ucl.ac.uk/~uclyyix/PENTAtrainer/index.html) | 2009 | F0 = tiến dần tới đích theo từng âm tiết, **trạng thái liên tục** qua biên âm tiết | khung lý thuyết cho cơ chế 1. Chưa thấy ai áp cho tiếng Việt |
| Vepa & King, IEEE TSAP — [pdf](https://www.cstr.ed.ac.uk/downloads/publications/2005/vepa_king_ieee2005.pdf) | 2005 | Join cost trong TTS ghép đơn vị: đặc trưng phổ (LSF) dự báo chỗ nối nghe thấy tốt hơn | F0 không phải cue nối mạnh nhất, ngay cả với TTS |
| Survey He+ [2506.14396](https://arxiv.org/html/2506.14396v2); ADD 2023 (Vicomtech, DKU) | 2025 / 2023 | **Không tìm thấy bài định vị ghép / xoá nào dùng thanh điệu**, kể cả trên dữ liệu tiếng Hoa | ô trống, chưa có bằng chứng ủng hộ |
| AiEdit / PELM arXiv [2601.21463](https://arxiv.org/pdf/2601.21463); Yang+ [2505.13847](https://arxiv.org/html/2505.13847) | 2026 / 2025 | Xoá là ca khó nhất với detector cấp khung; đặc trưng ngữ âm cho pháp y diễn giải được hơn | bối cảnh |

**Suy luận của agent (chưa có bằng chứng trực tiếp):**
- Tiếng Việt **không có sandhi thanh điệu sinh sản**, khác tiếng Hoa (T3 + T3 → T2 + T3). Vì thế xoá từ không bao giờ tạo ra một chuỗi thanh «trái luật âm vị». Cơ chế thanh điệu mạnh nhất có ở tiếng Hoa không tồn tại ở tiếng Việt; chỉ còn hiệu ứng ngữ âm liên tục, nhỏ.
- Mã mở: không có detector dùng thanh. Công cụ thì đủ: parselmouth / pyworld (F0), sherpa-onnx Zipformer vi (lời + mốc từ, đã có trong kho), PENTAtrainer (Praat, GPL).

## 4. Thăm dò (CPU, `OMP_NUM_THREADS=2`, ~9 phút; mã + số: `scratchpad/nc0711/h14_thanh_dieu_vi/b1_asr.py`, `b2_dau.py`, `b3_phu.py`, `ket_qua.csv`)
**Dữ liệu:** 90 tệp thật `nguyen_ban` natvi, `cfg = goc`, vi, 6–20 s, 67 người nói (celeb 66 · vox 20 · vss 4 tệp). Đã loại cả 418 tệp gốc và nguồn của `goi_sua_tay` (nền của `p4_suatay_claude`) và loại lockbox. Lời và mốc âm tiết lấy bằng VietASR Zipformer (greedy, 2 luồng; 1 024 s âm thanh mất 171 s), 3 894 âm tiết.

**Bộ xoá tự sinh kiểu người:** mỗi tệp 4 bản xoá độc lập, mỗi bản xoá 1–3 âm tiết. Mép cắt đặt bằng đúng `claude_sua_tay.bien()` (RMS thấp nhất trước từ), nối bằng `ap_mot()`, 50 % ca có fade 10 ms. Tổng **349 mối xoá**. Đối chứng là **3 624 ranh giới âm tiết tự nhiên** trên tệp thật, định vị bằng cùng `bien()`, cộng đối chứng cặp «cùng vị trí trên tệp gốc». F0 đo bằng parselmouth AC 10 ms, tính bằng semitone so với trung vị của tệp, trên **wav đã sửa**.

**Đặc trưng tại mốc c:** off / on = trung vị F0 của 4 khung hữu thanh cuối âm tiết trái / đầu âm tiết phải; độ dốc 8 khung; khe hữu thanh; thời lượng hữu thanh của âm tiết chuẩn hoá theo tệp; thanh và cờ âm tiết tắc của hai âm tiết. Các mô hình dư (HGB) và mô hình có giám sát đều học trên GroupKFold 5 theo người nói, mô hình dư chỉ học trên ranh giới tự nhiên.

| Điểm | AUC | AUC khe < 80 ms (lời liền) | AUC khe ≥ 80 ms | TPR @ FPR 5 % / 1 % mỗi ranh giới | thắng cặp cùng vị trí |
|---|---|---|---|---|---|
| \|ΔF0\| thô, không xét thanh | 0,589 | 0,681 | 0,502 | 10 % / 1,7 % | 0,60 |
| dư on ~ off, độ dốc, khe (không thanh) | 0,592 | 0,644 | 0,511 | 11 % / 2,3 % | 0,61 |
| **dư on ~ + thanh trái / phải (thuận chiều có thanh)** | **0,596** | 0,641 | 0,525 | 12 % / 2,3 % | 0,64 |
| dư off ~ thanh phải (nghịch chiều có thanh) | 0,499 | 0,506 | 0,513 | 5 % / 0,6 % | 0,48 |
| dư thời lượng âm tiết trái ~ khe, thanh (kéo dài cuối) | 0,493 | 0,498 | 0,507 | 6 % / 0,9 % | 0,52 |
| dư khe ~ thời lượng, thanh | 0,468 | 0,426 | 0,505 | 5 % / 0,3 % | 0,44 |
| HGB giám sát: F0 không thanh | 0,579 | 0,615 | 0,493 | 7 % / 1,7 % | 0,57 |
| HGB giám sát: F0 + thanh | 0,575 | 0,603 | 0,503 | 7 % / 1,4 % | 0,61 |
| HGB giám sát: khe + thời lượng (cue khoảng ngừng, thuộc h01 / h04) | 0,642 | 0,676 | 0,564 | 9 % / 1,4 % | 0,66 |
| HGB giám sát: tất cả, không thanh | 0,654 | 0,708 | 0,527 | 11 % / 1,7 % | 0,64 |
| HGB giám sát: tất cả + thanh | 0,661 | 0,706 | 0,558 | 11 % / 2,6 % | 0,65 |

**Số phụ:**
- Thanh gần như không giúp dự đoán F0 đầu âm tiết tự nhiên. R² của on: chỉ từ off / độ dốc / khe là 0,253; thêm thanh lên 0,289; chỉ dùng thanh là **0,033**. SD của on trên ranh giới tự nhiên là 5,5 st.
- Lời liền (khe < 80 ms): trung vị \|ΔF0\| ở mối tự nhiên 1,28 st, ở mối xoá 3,91 st. Nhưng phân vị 90 của mối tự nhiên đã là **9,0 st** (đuôi do lỗi bắt F0 và thanh hầu hoá), nên AUC chỉ đạt 0,68.
- Bỏ các ranh giới có ngã / nặng: AUC lời liền 0,696, gập quãng tám thì 0,709. Có ngã / nặng: 0,653. Thanh hầu hoá **làm nhiễu** cue F0, không giúp.
- 42 % mối xoá rơi vào khe ≥ 80 ms; ở đó mọi cue F0 có AUC ≈ 0,50. Khe ở mối xoá có trung vị 50 ms, so với 20 ms ở mối tự nhiên. Đây là cue khoảng ngừng (h01 / h04), phụ thuộc người sửa có khép khe hay không.
- Fade 10 ms hay cắt cứng: 0,596 / 0,583. Xoá 1 / 2 / 3 âm tiết: 0,588 / 0,599 / 0,579. Không khác.

**Quy ra ngân sách vu oan:** một tệp có trung vị 42 ranh giới âm tiết. Vu oan 0,5 % mỗi tệp nghĩa là FPR ≈ 1,2 · 10⁻⁴ mỗi ranh giới; nếu chỉ chấm trên ≤ 8 đề cử của fuse1 thì cần ≈ 6 · 10⁻⁴. Ở FPR 1 % mỗi ranh giới, dấu hiệu tốt nhất mới bắt được **2,6 %**, nên ở 10⁻⁴ thì ≈ 0.

## 5. Khớp lỗ nào của P4
Hướng này nhắm vào **xoá kỹ** (6 %), **nối khớp dạng sóng** (xoá vi 7 %) và **sửa kiểu người** (vi xoá 8 %), về lý thuyết cả **vang / kênh ứng dụng** vì F0 bền hơn seam. Thăm dò cho thấy tín hiệu ở đúng các lỗ đó quá yếu (AUC 0,59–0,66). Hướng không giúp tệp dài và không giúp VSS.

## 6. Khác gì các hướng đã đóng
- **§19.E (ngôn điệu / nhịp nói, đóng lần 2):** dùng F0 reset so với xu hướng 1,5 s bên trái, độ dốc, cường độ, chuỗi nói, formant. Các đặc trưng đó không xét thanh, có tính toàn cục (declination) và được đo qua HGB trên đề cử fuse1 của bộ sinh nhóm. Hướng này khác ở ba chỗ:
  - **cục bộ ±40 ms**;
  - **có điều kiện theo thanh** (thuận chiều, nghịch chiều, trường độ chuẩn hoá theo thanh và âm tiết tắc);
  - đo **thẳng trên mối xoá kiểu người**, so với ranh giới tự nhiên cùng thủ tục.
- Kết quả: phần riêng của thanh điệu chỉ cộng **+0,004 đến +0,007 AUC**. Phần còn lại (\|ΔF0\| trong lời liền) chính là cue F0 reset cục bộ đã đóng. Tài liệu giải thích được: tiếng Việt chỉ có declination nhẹ, đồng cấu âm thanh điệu nhỏ và nghịch chiều yếu, không có sandhi.
- Không trùng h15 (đồng cấu âm **đoạn tính**, tức formant / chuyển tiếp phụ âm), h04 (thở / ngừng) hay h13 (lệch ngữ cảnh đoạn dán). Cue khe / thời lượng ở dòng «HGB khe + thời lượng» thuộc h01 / h04, ghi ở đây chỉ để đối chiếu.

## 7. Cách thử trong khung P4 (nếu vẫn muốn; **không khuyến nghị**)
1. Ba đặc trưng rẻ, **không ASR**: \|ΔF0\| ±40 ms đã gập quãng tám, cờ lời liền (khe hữu thanh < 80 ms), cờ thanh hầu hoá ước từ creak (tỉ lệ khung không hữu thanh giữa âm tiết, jitter) thay cho nhãn thanh ASR. Thêm vào 44 đặc trưng của verify_v1 tại đề cử fuse1, học y hệt fcombo (`cham_bo_moi.hoc_fold`), OOF 5 fold theo người nói trên natvi / naten.
2. Đánh giá ở ngansach3, 3 dòng (`bao_3_dong.py`), cộng `p4_xoakhop_mophong` và một bộ xoá kiểu người tự sinh (như §4, tệp gốc khác `goi_sua_tay`). **Không** dùng `p4_suatay_claude` để chọn.
3. Dừng nếu 7b dòng (b) không tăng ≥ +0,01 hoặc Req 4 tăng. Dự báo: giống §19.E, tức kém hoặc hoà, vì đề cử fuse1 trên xoá kiểu người chỉ ~8–10 % và cue yếu.
4. Dùng được **ngoài điểm**: dòng gợi ý trong hồ sơ `signs.py` («F0 nhảy X st trong lời liền tại mốc đã bị báo») cho người nghe. Không vào cột điểm.

## 8. Chi phí
- F0 parselmouth tốn RTF ≈ 0,005 (CPU 1 luồng), vừa ngân sách 0,06.
- Nhãn thanh qua Zipformer tốn RTF ≈ 0,17 ở 2 luồng trên máy đang tải (≈ 0,08 ở 4 nhân), **vượt ngân sách 0,06 một mình**, mà chỉ cộng ~0,005 AUC.
- Công: 0,5 ngày cho bước 7.1–7.3, 0 GPU.

## 9. Rủi ro
- **Nhãn thanh từ ASR có lỗi** (chưa đo; câu chữ natvi cũ còn nhiều lỗi dấu).
- Dữ liệu trộn Bắc / Nam (hỏi ≡ ngã ở miền Nam; Schweitzer & Vu 2016: khác phương ngữ thì tụt mạnh).
- Lỗi bắt F0 ở thanh hầu hoá (đuôi p90 9 st).
- Dùng danh tính từ / thanh tiến sát vùng «nội dung», gần ranh giới luật nhãn kỹ thuật.
- Vang làm nhoè khởi âm, nên cue F0 cục bộ cũng giảm dưới vang (chưa đo).
- Bộ thăm dò nhỏ (349 mối, 67 người), và cue khe phụ thuộc bộ sinh của agent.
- Có thể agent đánh giá thấp, nếu ước F0 tốt hơn (pyworld harvest, CREPE) cắt được đuôi lỗi. Nhưng ngay cả bỏ hẳn ngã / nặng và gập quãng tám thì AUC vẫn chỉ 0,71 trên lời liền, xa mức 10⁻⁴.

## 10. Kết luận: **đóng**
- Cơ chế thanh điệu riêng của tiếng Việt có cơ sở ngữ âm (thuận chiều trội, kéo dài cuối ngữ đoạn), nhưng hiệu ứng nhỏ so với biến thiên tự nhiên ở biên âm tiết.
- Tiếng Việt không có sandhi để tạo chuỗi thanh trái luật.
- Mối xoá kiểu người rơi vào khoảng ngừng 42 % số ca, nơi F0 vốn reset.
- Đo trực tiếp: thanh cộng +0,004–0,007 AUC; nghịch chiều và kéo dài cuối là 0,47–0,50, tức không có tín hiệu.
- Tốt nhất cả hướng chỉ AUC 0,66 (0,71 trên lời liền) với TPR 2,6 % ở FPR 1 % mỗi ranh giới, xa ngân sách 0,5 % mỗi tệp.
- Phần còn sống (\|ΔF0\| cục bộ trong lời liền) trùng hướng ngôn điệu đã đóng (§19.E).
- Chỉ nên giữ làm dòng gợi ý cho người nghe trong hồ sơ, không vào cột điểm.
