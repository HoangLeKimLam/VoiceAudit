# h15 — Đồng cấu âm (coarticulation) ở mép đoạn dán: chuyển tiếp formant, VOT, quá độ phụ âm–nguyên âm

*07/11/2026 · agent nghiên cứu lane P4 · đây là tài liệu đề xuất / thăm dò, không có số chính thức. Kết luận: **ĐÓNG**.*

## 1. Ý tưởng
Một từ được cắt ra khỏi ngữ cảnh gốc vẫn mang dấu đồng cấu của ngữ cảnh đó: quãng cuối nguyên âm bên trái (chuyển tiếp VC) "hướng" về vị trí cấu âm của phụ âm vốn đi sau, còn phần đầu bên phải (chuyển tiếp CV, VOT) mang dư âm của âm vốn đi trước. Sau khi xoá, thay hoặc chèn, hai mép mới gặp nhau không còn khớp hướng nữa. Dấu này nằm **cách seam vài chục ms**, nên về lý thuyết không bị crossfade 5–20 ms hay nối khớp dạng sóng xoá. Formant F1–F3 < 3,4 kHz nên cũng sống qua kênh băng hẹp.

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót) và giới hạn lý thuyết
- verify_v1 bắt **bất liên tục băng rộng tại seam**, phần lớn ở > 3,4 kHz (CONTEXT §19.A bis). Các lỗ (xoá kỹ 6–17 %, nối khớp 4–7 %, sửa tay vi 8–15 %) là những ca seam đã được làm mượt.
- Đồng cấu là **lệch ngữ cảnh ngoài seam**, nên nó là kênh độc lập với seam. Đó là lý do để thử.
- **Giới hạn đã biết trước:**
  - Người sửa cắt ở **chỗ năng lượng thấp nhất trước từ** (`bien()`), tức là có một khe trũng giữa hai mép. Đồng cấu qua ranh giới từ hoặc ngữ đoạn bị **giảm mạnh theo độ mạnh ranh giới và khoảng cách thời gian** (Cho 2004; Turco et al. 2016; luận án Edinburgh về pharyngeal hoá qua ranh giới IP).
  - Tiếng Việt đơn âm tiết, ranh giới âm tiết mạnh. Dấu vị trí của âm cuối nằm trong nửa sau nguyên âm **cùng âm tiết** (Phonetica 2019), tức là ở bên trái mối cắt và **được giữ nguyên** khi cắt ở ranh giới từ.
  - VOT phụ thuộc chủ yếu vào phụ âm, nguyên âm của chính từ và tốc độ nói (Theodore et al. 2009). Từ dán mang VOT hợp lệ của chính nó; muốn lệch thì phải lệch tốc độ, mà đó là trục nhịp nói đã đóng hai lần.

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Nội dung / số chính | Liên quan |
|---|---|---|---|
| Klabbers & Veldhuis; Vepa & King ([IEEE 2005 PDF](https://www.cstr.ed.ac.uk/downloads/publications/2005/vepa_king_ieee2005.pdf), [ICSLP 2002](https://www.cstr.ed.ac.uk/downloads/publications/2002/vepa_icslp02.pdf), [Eurospeech 2003 Kalman LSF](https://www.cstr.inf.ed.ac.uk/downloads/publications/2003/vepa_eurospeech03.pdf)) | 2001–05 | Join cost của TTS ghép đơn vị. KL trên phổ LPC dự báo mối nghe thấy tốt nhất. Nhị trùng âm (formant đang chuyển động) bị phát hiện nhiều nhất. | Mối nằm **giữa âm hữu thanh** (diphone), không phải cắt ở khe lặng |
| Miao, Kain, van Santen ([Interspeech 2009](https://www.isca-archive.org/interspeech_2009/miao09_interspeech.html)) | 2009 | Cảm nhận mối crossfade bám theo **đạo hàm** quỹ đạo formant, không chỉ khoảng cách | Đã nêu ở `nghien_cuu_2510/truc2` mục 4 và đã thử dưới dạng thô (§19.E) |
| Pantazis & Stylianou ([Interspeech 2005](https://www.isca-archive.org/interspeech_2005/pantazis05_interspeech.html)) | 2005 | AM-FM + LDA phát hiện mối nối TTS | như trên |
| Blue et al., «Who Are You…» ([USENIX Sec 2022](https://www.usenix.org/conference/usenixsecurity22/presentation/blue)), bằng sáng chế US 11694694 | 2022 | Dựng ống thanh từ cặp âm (bigram); TTS deepfake: precision 99,9 % / recall 99,5 % | Bắt **TTS phi giải phẫu**; lời thật ghép lời thật vẫn hợp giải phẫu nên không áp được |
| Yang et al., segmental FVC ([arXiv 2505.13847](https://arxiv.org/html/2505.13847v3)) | 2025 | Formant giữa nguyên âm [U]: EER 4,4–7,5 % (YouTube), MFCC toàn cục 27–35 % | Phát hiện TTS theo người nói; **không đo chuyển tiếp formant** |
| Zhang et al. ([arXiv 2412.12619](https://arxiv.org/abs/2412.12619)) | 2024 | Deepfake có bất nhất mức âm vị | TTS |
| PhonemeFake ([arXiv 2506.22783](https://arxiv.org/abs/2506.22783), Interspeech 2025; dữ liệu PhonemeFakeV2 trên HF, giấy phép chưa kiểm) | 2025 | Sửa đoạn ngắn theo ngữ nghĩa (đảo, chèn, **xoá**) bằng TTS; hạ độ chính xác benchmark tới 94 % | Đoạn chèn là TTS, không phải lời thật |
| PartialEdit ([arXiv 2506.02958](https://arxiv.org/pdf/2506.02958)) | 2025 | Sửa bằng VoiceCraft / SSR-Speech; định vị **chỉ cho thay thế**, xoá để ngỏ | Không có lời giải cho xoá |
| AiEdit / PELM ([arXiv 2601.21463](https://arxiv.org/abs/2601.21463)) | 2026 | 140 h song ngữ, thêm / xoá / sửa bằng hệ sửa thần kinh; **xoá khó nhất** | Không phải cắt dán lời thật |
| SAL ([arXiv 2601.21925](https://arxiv.org/abs/2601.21925)); TDAM ([arXiv 2507.15101](https://arxiv.org/abs/2507.15101)) | 2025–26 | Mô hình "nghiện" vết chuyển tiếp; học theo đoạn hoặc theo biến thiên thời gian | Đã có ở đợt 25/10 |
| Ngữ âm: Cho 2004 ([MPI](https://www.mpi.nl/publications/item57349/prosodically-conditioned-strengthening-and-vowel-vowel-coarticulation)); Turco, Fougeron, Audibert ([Interspeech 2016](https://www.isca-archive.org/interspeech_2016/turco16_interspeech.html)); ICPhS 2023 ([PDF](https://guarant.cz/icphs2023/511.pdf)); Vietnamese final consonants ([Phonetica 2019](https://doi.org/10.1159/000485103)); Theodore et al. JASA 2009 VOT ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC2806434)) | 2004–23 | Đồng cấu V-V **giảm** ở ranh giới ngôn điệu mạnh; độ trễ V-V qua ranh giới từ dài hơn trong từ; tiếng Việt: dấu vị trí âm cuối nằm trong nửa sau nguyên âm cùng âm tiết; VOT co giãn theo tốc độ, khác nhau theo người | Chống lưng cho giới hạn ở §2 |

**Khoảng trống:** không tìm thấy bài nào dùng đồng cấu hay chuyển tiếp formant để phát hiện **ghép / xoá lời thật–thật**. Mọi tác phẩm "âm vị / cấu âm" 2022–2026 đều nhắm TTS, nơi ống thanh hoặc âm vị *phi tự nhiên*. Lời thật dán lời thật thì từng mép đều tự nhiên. Không có mã mở nào dùng lại được trực tiếp; công cụ đủ dùng là Praat Burg (parselmouth, có sẵn trong `.venv`).

## 4. Thăm dò (CPU, 2 luồng, ≈ 11 phút tổng; số thăm dò, KHÔNG chính thức)
Mã ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h15_dong_cau_am/probe.py` và `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h15_dong_cau_am/analyse.py`; số thô ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h15_dong_cau_am/ketqua.txt`. Không dùng `p4_suatay_claude`, không dùng VSS, không có lockbox.

**Thiết kế.** Thiết kế này cô lập riêng tín hiệu ngữ cảnh. Seam không lọt vào cửa sổ đặc trưng nào, nên đây là **trần trên** của đồng cấu ở vị trí đã biết chính xác.
- **Điểm cắt kiểu người.** Lấy cực tiểu năng lượng cục bộ (±120 ms) thấp hơn mức p90 của tệp ≥ 15 dB, có lời trong vòng 300 ms ở cả hai bên, hai điểm cách nhau ≥ 250 ms. Cách này giống `bien()`, nhưng không cần ASR.
- **Mép.** Khe trũng là các khung dưới trung điểm (dB) giữa đáy và p90. Mép trái là 6 khung 10 ms **ngay trước khe**, mép phải là 6 khung **ngay sau khe**.
- **P1.** Cặp tự nhiên (L_i, R_i) đối với cặp ghép (L_i, R_j), với j cùng tệp, cách 0,5–5 s. Đây chính là hình học của xoá hoặc dán cắt ở khe lặng.
  - Dữ liệu: `nguyen_ban` gốc, vi 304 tệp (celeb + vox), en 320 tệp (lấy ngẫu nhiên trong voxp / edacc / ami).
  - Mô hình: HGB OOF theo `meta.fold`.
- **Nhóm đặc trưng.**
  - **B (14) — cơ sở, phần verify_v1 đã có dạng tương tự:** chênh MFCC 1–12 trung bình hai mép, chênh mức.
  - **C (46) — đồng cấu:** hướng quỹ đạo MFCC trái / phải so với bước nhảy (cos, tích), độ dốc; log F1–F3 (Burg) gồm bước nhảy, độ dốc hai mép và độ khớp hướng formant.
- **P2.** Tệp `xoa_loi`, `xoa_loi_ky` gốc của bộ sinh nhóm (không VSS). Mối thật được so với các cực tiểu tự nhiên khác trong cùng tệp. Mô hình học trên P1 của fold khác.

**P1 — cặp tự nhiên đối với cặp ghép (AUC OOF):**
| | vi (n 5 148 cặp) | en (n 8 878) |
|---|---|---|
| phân bố khe tự nhiên < 50 / 50–150 / 150–300 / > 300 ms | 1 / 66 / 23 / 11 % | 1 / 76 / 20 / 4 % |
| đơn lẻ không học: \|ΔMFCC\| · \|Δmức\| · hướng dốc trái · hướng dốc phải · hướng formant | 0,574 · 0,560 · 0,506 · 0,519 · 0,512 | 0,563 · 0,578 · 0,523 · 0,528 · 0,515 |
| HGB **B** | 0,570 | 0,598 |
| HGB **C** (chỉ đồng cấu) | **0,537** | **0,542** |
| HGB **B+C** | 0,583 (Δ +0,013) | 0,602 (Δ +0,004) |
| C theo khe < 50 / 50–150 / 150–300 / > 300 ms | 0,635 (n 50) / 0,539 / 0,522 / 0,543 | 0,679 (n 82) / 0,555 / **0,493 / 0,501** |
| B+C theo khe < 50 ms | 0,614 | 0,832 (n 82) |

- SE AUC ≈ 0,008 ở n này. Phần cộng thêm của C so với B (+0,004…+0,013) **nằm trong 1–2 SE**.
- Ước theo mô hình binormal (không đo): AUC 0,58 cho TPR ≈ 1 % ở FPR 0,5 %; AUC 0,54 cho ≈ 0,8 %. Đây là mức ngân sách vu oan của P4.
- Đúng như lý thuyết: đồng cấu chỉ còn rõ khi **không có khe** (< 50 ms, AUC 0,64–0,68). Nhưng loại này chỉ chiếm **1 %** điểm cắt kiểu người; đó là các ca "cắt lẹm vào từ", vốn đã là mức *vụng* mà verify_v1 bắt 56–88 %. Khi khe ≥ 150 ms (en) thì C bằng ngẫu nhiên.

**P2 — mối thật trong tệp xoá của bộ sinh nhóm:**
| bộ | số tệp · mối trùng cực tiểu ±60 ms | ứng viên / tệp (top-1 ngẫu nhiên) | B: AUC / top-1 | C | B+C |
|---|---|---|---|---|---|
| vi xoa_loi | 202 · 43 (21 %) | 8,8 (11 %) | 0,522 / 19 % | 0,538 / 23 % | 0,542 / 21 % |
| vi xoa_loi_ky | 104 · 34 (33 %) | 8,4 (12 %) | 0,527 / 29 % | 0,548 / 38 % | 0,602 / 24 % |
| en xoa_loi | 400 · 162 (40 %) | 11,5 (9 %) | 0,488 / 12 % | 0,563 / 14 % | 0,558 / 20 % |
| en xoa_loi_ky | 80 · 28 (35 %) | 10,8 (9 %) | 0,604 / 21 % | 0,580 / 29 % | 0,654 / 25 % |

- Số dương nhỏ (28–162), SE của top-1 ≈ 0,08.
- Trong tệp, xếp hạng có nhích trên ngẫu nhiên (top-1 gấp 2–3 lần ngẫu nhiên ở vi). Nhưng AUC chỉ 0,54–0,65, và phép đo này *không* phải thước ngân sách: ngân sách đòi điểm ở mối vượt **p99,5 % điểm max của tệp thật**.
- Chỉ 21–40 % mối thật trùng một cực tiểu năng lượng. Ở các mối còn lại, đặc trưng "mép quanh khe" không định nghĩa được.

**Đọc kết quả.** Tổng tín hiệu lệch ngữ cảnh ở 60 ms mép (phổ + mức + đồng cấu) chỉ đạt AUC 0,57–0,60. Riêng phần đồng cấu (động học, hướng formant) đạt 0,54, và về 0,50 khi có khe lặng thật. Đó là ở vị trí đã biết chính xác; trong hệ thật còn mất thêm ở khâu đề cử.

## 5. Khớp lỗ nào của P4
Trên lý thuyết: `xoa_ky`, `noi_khop`, `suatay_kieu_nguoi` (dấu nằm ngoài seam), `kenh_ung_dung` (formant < 3,4 kHz). Thăm dò cho thấy ở đúng các lỗ này (cắt ở khe lặng), tín hiệu gần như không còn. Chỉ còn ở ca không có khe, mà ca đó không phải lỗ. Vang (RT60 ≥ 0,3 s) làm nhoè chuyển tiếp 50 ms nên càng không giúp được.

## 6. Khác gì các hướng đã đóng
- **§19.E ngôn điệu** đã có `|ΔF1|, |ΔF2|` ±40 ms quanh đỉnh, chuẩn hoá theo trung vị bên trái (`experts/P4/do_ngon_dieu.py` [9:12]), và kém verify_v1 ở mọi ô.
  - Bản ở đây khác ba điểm: (a) **bỏ qua khe trũng**, lấy mép lời thật thay vì cửa sổ cố định quanh đỉnh; (b) đo **hướng** quỹ đạo (độ dốc so với bước nhảy) chứ không chỉ độ lớn bước nhảy; (c) thêm F3 và MFCC động.
  - Kết quả vẫn là AUC 0,54. Cùng kết cục, nên **không đủ khác để mở lại**.
- **H3 «độ bất ngờ» Ridge** và **HGB XLS-R** dự báo ngữ cảnh trên khung SSL, còn hướng này đo trên âm học tay ở mép. Cả hai nhánh đều cho thấy lệch ngữ cảnh hai bên là tín hiệu yếu.

## 7. Cách thử trong khung P4 (nếu vẫn muốn chốt bằng số chính thức — không khuyến nghị)
1. Ở mỗi đỉnh đề cử của verify_v1 (≤ 8 / kênh / tệp), tìm khe trũng trong ±150 ms rồi tính 46 đặc trưng C. Đỉnh không có khe thì gán NaN.
2. Ghép thành X = [44 | 46], học y hệt `do_ngon_dieu.py fit` (cùng fold người nói, HGB, 3 seed), chấm `bao_3_dong` ngansach3 trên natvi / naten và `cham_bo_moi` trên `p4_xoakhop_mophong`. Tiêu chí: vu oan (a) / (b) không tăng, 7b vi tăng có CI.
3. RTF: Burg trên ±200 ms × ≤ 16 đỉnh ≈ 0,1 s cho tệp 10 s CPU, tức RTF ≈ 0,01 (ước, trong ngân sách 0,06).

## 8. Chi phí
Đặc trưng khoảng 1–2 giờ CPU cho 9 010 tệp, fit khoảng 30 phút, không GPU. Rẻ, nhưng giá trị kỳ vọng ≈ 0: đã có hai lần thêm đặc trưng tay (35, rồi 12) đều hại, và thăm dò cho phần đồng cấu thuần AUC 0,54.

## 9. Rủi ro
- **Formant Burg trên mép 60 ms nhiễu** (tiếng thường, nữ, ồn), nên số đo C có thể là cận dưới.
  - Phản biện: phần MFCC động cũng không hơn. Một mô hình học phổ mép mạnh hơn thì lại chính là hướng HGB-XLS-R hai phía đã có trong 44 đặc trưng.
- **Ứng viên năng lượng không dùng ASR** có thể rơi vào khoảng đóng (closure) trong từ.
  - Thực tế 66–76 % khe dài 50–150 ms, chủ yếu là khoảng đóng / ranh giới từ không ngừng. Đây là trường hợp đồng cấu *mạnh nhất* có thể có; ngừng thật còn yếu hơn.
- **Thêm 46 cột vào HGB có thể làm vu oan tăng** như §19.E (8/570).

## 10. Kết luận — **ĐÓNG**
- **Cơ chế đúng về mặt ngữ âm nhưng gần như vô hiệu với cách cắt của người** (ở khe năng lượng thấp). Thiết kế thăm dò cố ý loại seam và biết trước vị trí, vậy mà phần đồng cấu chỉ đạt AUC 0,54 (vi, en), về ≈ 0,50 khi khe ≥ 150 ms, và chỉ cộng +0,004…+0,013 vào chênh phổ hai phía. Ở ngân sách 0,5 %, mức đó tương đương TPR ≈ 1 %.
- Tín hiệu chỉ rõ ở ca cắt không có khe (1 % điểm cắt), mà ca đó verify_v1 đã bắt được.
- Tài liệu cũng nói như vậy: đồng cấu suy giảm qua ranh giới ngôn điệu; tiếng Việt giữ dấu vị trí trong cùng âm tiết. Không có bài nào dùng đồng cấu cho ghép lời thật–thật.
- VOT không có cơ chế độc lập với tốc độ nói (trục đã đóng).
- Trùng phần lớn với đặc trưng formant của §19.E (đã đóng).
- Không đề xuất chạy.
