# h17 — Bộ dữ liệu ngoài có sửa / xoá lời hoặc ghép một phần (PartialSpoof, HQ-MPSD, SPADE, PartialEdit, AiEdit, ADD23 T2, các bộ 2025–2026)

> Agent h17, đợt nghiên cứu 07/11/2026. Số ở §4 là **thăm dò** (CPU, 2 luồng), không phải số chính thức. Không dùng `p4_suatay_claude`, không mở bộ nghe mù.
> Mã và số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h17/` (`tham_do.py`, `tham_do_numpy.py`, `ket_qua_numpy.json`, `log.txt`).
> Bản này tiếp `nghien_cuu_2510/truc5_du_lieu_cong_cu_ssl.md`: không chép lại bảng cũ. Bản này chỉ thêm (a) các bộ ra sau 25/10 hoặc trục 5 chưa có, (b) các chi tiết trục 5 chưa đọc: cắt ở đâu, nối thế nào, có xoá không, (c) một sửa sai (VietMed, §4.1).

**Kết luận một dòng: THẤP, nếu dùng dữ liệu ngoài để học.** Đến 11/2026, mọi bộ công khai lớn đều có **nội dung đoạn sửa là tổng hợp** (TTS hoặc sửa neural). Học trên chúng là học vết TTS (việc của cột AI của P0) và vết nối của chính bộ đó. Học trên bộ ngoài không dạy được mối nối thật–thật. Không bộ nào có tiếng Việt, và không bộ nào **cắt rồi nối lời người thật** quy mô lớn. Dữ liệu ngoài chỉ có ích ở ba việc nhỏ, đều là chấm: (1) kiểm vu oan trên tệp thật ngoài, (2) một con số OOD cho báo cáo (HQ-MPSD, chấm riêng khung «transition»), (3) xoá lời thật kiểu «lấp nền» của AV-Deepfake1M (NC, chỉ nghiên cứu). VietMed, thứ đợt 25/10 đề nghị dùng cho ghép khác người tiếng Việt, **toàn bộ là 8 kHz** (§4.1), nên không dùng được cho việc đó.

## 1. Ý tưởng
Tìm bộ dữ liệu ngoài để lấp ba lỗ của P4: xoá kỹ, nối khớp / cắt ở chỗ lặng như người, và tiếng Việt. Câu hỏi cho từng bộ:
1. Đoạn sửa là lời **thật** hay tổng hợp?
2. Có thao tác **xoá** không?
3. **Cắt ở đâu** (chỗ lặng / ranh giới từ / tuỳ ý) và **nối thế nào** (cắt cứng / crossfade bao nhiêu ms / khớp tương quan)?
4. Có tiếng Việt không?
5. Giấy phép là gì?

Từ đó xếp bộ nào **dùng học**, bộ nào **chỉ chấm**, bộ nào **bỏ**.

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót)
Dữ liệu ngoài không phải một cơ chế phát hiện, mà là đòn bẩy để đổi phân phối học. Có hai đường mà dữ liệu ngoài có thể giúp:
- **(a) Học:** mẫu dương «khó» với mối ở chỗ lặng, crossfade 15–30 ms, chuẩn hoá mức và phổ như HQ-MPSD / SPADE, sẽ ép mô hình bỏ vết seam băng rộng (H0, CONTEXT §19.A bis) để tìm vết khác. **Cả hai đường này đều đã bị dữ liệu nội bộ bác:** học thêm nối khớp dạng sóng làm ghép sạch tụt và xoá nối khớp không lên (kpcombo, v2k, §20.A). Học thêm kênh, tệp dài hay ca «giống người» cũng đều thua (kcombo, tvcombo, gcombo). Thêm vào đó, đoạn dương của bộ ngoài là TTS: mô hình nền `Gustking/…deepfake-audio-classification` đã là bộ phân loại deepfake, nên sẽ học «vùng TTS» thay vì «mối nối».
- **(b) Chấm:** P4 bị trói ở **ngân sách vu oan 0,5 %**, nên giới hạn là đuôi điểm max của tệp thật trên nguồn chưa gặp (VSS: 6,8 % tệp thật có điểm xoá ≥ 0,999). Tệp thật ngoài (cả phần bona fide của các bộ partial) là cách rẻ nhất để biết ngưỡng có trôi theo nguồn hay không. Đường này không làm tăng 7a / 7b, chỉ đo.

## 3. Bằng chứng (tài liệu + mã)

### 3.1 Bảng các bộ (✱ = mới so với trục 5 25/10, hoặc chi tiết mới)
| bộ | năm | ngôn ngữ | đoạn sửa | xoá? | cắt ở đâu / nối thế nào | giấy phép | P4 |
|---|---|---|---|---|---|---|---|
| **HQ-MPSD** ✱chi tiết — [arXiv 2512.13012](https://arxiv.org/abs/2512.13012), [Zenodo 17929533](https://zenodo.org/records/17929533) | 12/2025 | 8 ngôn ngữ châu Âu (MLS), 350,8 h, 155 145 câu, 550 người | TTS clone cùng câu, thay đoạn | không | MFA, **biên đặt ở giữa hai từ** (tức trong chỗ ngừng); **OLA cosine 30 ms**; trước đó chuẩn hoá RMS + pre-emphasis thích nghi; sau đó RIR OpenSLR-26 và / hoặc MUSAN 15 dB. Nhãn 30 ms gồm {thật, giả, **transition**}, transition chiếm ≈ 1 % khung | CC BY 4.0 | **chấm**: công thức gần «cắt ở chỗ lặng» của P4 nhất. TDAM / Nes2Net học trên PartialSpoof chỉ đạt EER **51,38 / 57,47 %** |
| **SPADE** ✱chi tiết — [arXiv 2609.25197](https://arxiv.org/abs/2609.25197), [HF](https://huggingface.co/datasets/rogertseng/spade) | 09/2026 (SLT 2026) | 12 ngôn ngữ, **không có vi** | F5-TTS, SSR-Speech, VoiceCraft(-X), XTTS v2; nửa giữ nguyên lời (sinh lại 1–3 cụm từ) | không | MFA ranh giới từ; **crossfade 15 ms** ở dạng sóng (TTS) hoặc ghép trong không gian ẩn (mô hình sửa) | gated, không ghi | **chấm**: định vị học PartialSpoof ≈ **46 % EER**; hệ chưa gặp 34–49 %; SNR −5 dB 2,7 → 28,3 % |
| **MIST** ✱ — [arXiv 2605.02223](https://arxiv.org/abs/2605.02223) | 05/2026 | 6 ngôn ngữ | inpainting từ do LLM chọn, nhân bản giọng; 1–3 vùng, giả 2–7 % câu | không | inpainting (không cắt–dán) | CC BY 4.0 | bỏ (TTS); chỉ đáng mượn thước SF1@τ (F1 đoạn theo IoU) |
| **PC-Mix** ✱ — [arXiv 2607.10345](https://arxiv.org/abs/2607.10345) | 07/2026 | — | thành phần âm thanh môi trường giả trộn với lời | không | trộn | không ghi | bỏ |
| **SINE** ✱ — [arXiv 2501.03805](https://arxiv.org/abs/2501.03805) | 2025 | en | infilling Voicebox | không | infilling | (chưa kiểm) | bỏ; tác giả nói detector cũ dựa vào bất liên tục cắt–dán |
| **AiEdit** ✱chi tiết — [arXiv 2601.21463](https://arxiv.org/abs/2601.21463), [HF](https://huggingface.co/datasets/JunXueTech/AiEdit) | 2026 | zh + en | 6 bộ sửa end-to-end | **có**: Delete 16 557 câu (en 17,9 h, zh 17,5 h) | xoá ở mức văn bản rồi bộ sửa neural **sinh lại**, không cắt dạng sóng; **không có mốc thời gian** | xung đột (Apache metadata / NC card) | bỏ: «baseline khung **không chấm được** phần có Delete»; chỉ PELM (audio-LLM dùng **lời**) đạt Det** EER 8,37 %. Dùng nội dung để kết luận là trái luật nhãn kỹ thuật của P4 |
| **AV-Deepfake1M(++)** ✱chi tiết — [arXiv 2311.15308](https://arxiv.org/abs/2311.15308) | 2024–25 | en (VoxCeleb2) | insert / replace bằng TTS; **delete = bỏ lời của từ, «only the background noise is retained»**, nền tách nguồn rồi trộn lại, chuẩn hoá mức | **có, trên lời thật** | giữ độ dài (lấp nền), không nối ngắn lại; mốc ở mức từ | EULA, chỉ nghiên cứu (NC) | **chấm phụ**: bộ công khai lớn duy nhất có «xoá lời thật» (kiểu «delete & replace with gap» của Descript). Khác xoá của P4, vốn rút ngắn tệp |
| **ADD 2023 T2** ✱chi tiết — [arXiv 2408.04967](https://arxiv.org/abs/2408.04967) | 2023 | zh | train / dev = HAD (TTS); test 30 000 giả (Once / Twice / Speech-edit, 10 000 mỗi loại): đoạn thay bằng TTS **hoặc «a different genuine recording of the same speaker»** | không | không công bố chỗ cắt; đoạn chọn theo **nội dung** (tên riêng / từ trái nghĩa), ≤ 2 vùng | theo trang BTC, không ghi giấy phép | **chấm** (zh): bộ công khai duy nhất có ghép **thật–thật cùng người**. Hạng 1: score 67,13, F1 đoạn 60,66 trong miền. Chưa rõ nhãn có tách được ca thật–thật với ca TTS không |
| **PartialSpoof** ✱chi tiết — [Zenodo 5766198](https://zenodo.org/records/5766198); [bài tổng quan Lin Zhang, IEEE SPS 11/2025](https://zlin0.github.io/files/talks/LinZhang_20251120_IEEESPS_PartialSpoof_survey.pdf) | 2021–23 | en | đoạn TTS / VC của ASVspoof19 LA, cùng người | không | biên VAD, giữ 50 % phần không lời, **tìm điểm nối tốt nhất bằng tương quan chéo + OLA** (khớp dạng sóng!) | CC BY 4.0 | chấm. Dù khớp tương quan, vẫn lộ rò phổ: Negroni đạt EER 6,2 % mà không cần học |
| LlamaPartialSpoof — [arXiv 2409.14743](https://arxiv.org/abs/2409.14743) | 2024–25 | en | LLM + TTS | không | hai nhánh crossfade / cắt–dán | CC BY 4.0 | chấm. EER tốt nhất 24,49 %; có thiên lệch theo cách nối |
| PartialEdit — [arXiv 2506.02958](https://arxiv.org/abs/2506.02958) | 2025 | en (VCTK) | VoiceCraft / SSR-Speech | không («deletion requires further methodological design») | sửa neural rồi dán lại | CC BY 4.0 | chấm |
| Müller+ — [arXiv 2402.06304](https://arxiv.org/abs/2402.06304) | 2024 | 8 ngôn ngữ (M-AILABS) | 21 kiểu sửa, có **Concatenation / Trimming lời thật** | cắt tuỳ ý | **hai điểm bất kỳ**, sinh online (librosa / sox); không thấy phát hành | — | công thức dễ. SSL đạt F1 92,8 % ở cửa 4,05 s; CNN đạt 0 % ở 0,35 s |
| Korean Mix Paste ✱ — [Data 8(12):183](https://www.mdpi.com/2306-5729/8/12/183) | 2023 | ko | **thật–thật**, Adobe Audition «Mix Paste»; 1 555 gốc / 15 224 sửa; 4 người, iPhone | không | thao tác trình biên tập | CC BY-NC-ND | **bỏ**: chỉ phát hành **ảnh phổ**, không có dạng sóng |
| KTUCengAudioForgerySet ✱ — [TSP 2024](https://acikerisim.omu.edu.tr/entities/publication/ef59438c-477c-4ea9-a18f-9a38f1e14872/full) | 2024 | tr | **copy-move thật–thật cùng bản ghi**, 100 người × 3 môi trường | không | (chưa đọc được) | (chưa kiểm) | theo dõi: gần «chèn cùng bản ghi» của P4; chưa rõ có mốc |
| SEA-Spoof ✱ — [arXiv 2509.19865](https://arxiv.org/abs/2509.19865) | 2025 | 6 ngôn ngữ ĐNA, **có vi** (bona fide từ VIVOS) | giả **toàn câu** | không | — | CC BY 4.0 (thấy trên bản mirror) | bỏ cho P4 (vi EER 0,01 %, quá dễ); để P0 dùng cho TTS |
| VietPrism — [arXiv 2609.30005](https://arxiv.org/abs/2609.30005) | 2026 | vi | giả toàn câu | không | — | chưa ghi | bỏ cho P4 |

### 3.2 Đọc chéo
1. **Không bộ nào có cả ba thứ** «lời thật + xoá rút ngắn + cắt ở chỗ lặng». Bộ gần nhất về cách nối là HQ-MPSD (giữa hai từ, OLA 30 ms, chuẩn hoá mức), nhưng đoạn dán là TTS. Bộ gần nhất về lời thật là ADD23 T2 (zh, có ca thật–thật cùng người), nhưng chỗ cắt không công bố và đoạn được chọn theo nội dung. Bộ gần nhất về xoá là AV-Deepfake1M, nhưng đó là lấp nền chứ không rút ngắn, và giấy phép NC.
2. **Cộng đồng giải «xoá» bằng nội dung.** Ở AiEdit, phương pháp khung không chấm được Delete; chỉ audio-LLM đọc lời mới làm được. P4 không được dùng nghĩa câu (Scope), nên hướng thắng duy nhất của ngành cho xoá bị cấm với P4. Điều này khớp với kết luận 25/10 (Signals 2026: xoá là yếu nhất).
3. **Chuyển miền giữa các bộ ngoài sụp gần ngẫu nhiên** (HQ-MPSD 51–57 %, SPADE 34–49 %, LlamaPartialSpoof 24,5 %). Vì vậy một con số OOD trên bộ ngoài chỉ có giá trị báo cáo, không chọn được phương pháp. Bài học này trùng với «bench không chọn được tham số» ở các dự án trước.
4. **PartialSpoof đã khớp tương quan + OLA mà vẫn lộ vết** (Negroni). Vậy «nối khớp dạng sóng» không đủ để xoá dấu. Thứ làm sụp detector ở HQ-MPSD là tổ hợp: biên giữa từ + OLA 30 ms + chuẩn hoá mức / phổ + RIR / ồn. Nhóm hiện chỉ có `sox` khớp dạng sóng + crossfade 5–20 ms (`p4_xoakhop_mophong`).

## 4. Thăm dò (CPU, 2 luồng; tổng ≈ 11 phút, hơi vượt trần ~10 phút; trong đó ≈ 9,8 phút là lần chạy fuse1 bị cắt)

### 4.1 VietMed (bộ tiếng Việt MIT duy nhất có sẵn trên đĩa, `data/real_pilot/vietmed`, không nằm trong natvi) là băng hẹp 8 kHz
Đọc header 366 câu (cứ 25 câu lấy 1, ở cả train / dev / test): **100 % là 8 000 Hz**. Lấy mép phổ chứa 99,5 % năng lượng (Welch) trên 93 câu:

| rec_condition | n | trung vị mép 99,5 % |
|---|---|---|
| Tel | 34 | 2,28 kHz |
| Consultation | 26 | 2,31 kHz |
| Talkshow | 9 | 2,56 kHz |
| Book | 8 | 2,78 kHz |
| News | 4 | 2,89 kHz |
| Podcast | 7 | 3,13 kHz |

→ Không có năng lượng > 3,4 kHz, đúng dải mà H0 nói mô hình dựa vào (§19.A bis). «Băng hẹp» lại nằm trong nhóm **ngoài phạm vi** (`DU_LIEU.md` dòng 15). **Sửa đề xuất 25/10** (`NGHIEN_CUU_2510` §2.6 / §4.5, trục 5 việc 2): VietMed **không** làm được ghép khác người tiếng Việt trong phạm vi. Dán một mẩu 8 kHz vào tệp 16 kHz tạo ra bậc băng thông hiển nhiên, tức là ca «khác thiết bị» dễ, không phải «khác người».

### 4.2 Vết «bậc năng lượng dải» tại mối, theo công thức cắt của bộ ngoài (không mô hình, 14 s CPU)
- **Cách đo:** xoá 0,3–2 s theo hai công thức:
  - **tho** (Müller / LENS-DF): cắt cứng giữa tiếng.
  - **ky** (HQ-MPSD): cắt ở hai cực tiểu năng lượng, tức giữa hai từ, rồi OLA cosine 30 ms.
- **Thống kê:** |Δ log năng lượng dải| giữa hai cửa Hann 20 ms ngay trước và ngay sau mối. Đối chứng là **cùng vị trí mẫu trên tệp thật**. AUC tính theo cặp.
- **Mẫu:** n = 150 tệp `nguyen_ban` natvi không VSS và 150 câu VietMed dev.

| nguồn | công thức | AUC 300–3 400 Hz | AUC > 3 400 Hz |
|---|---|---|---|
| natvi | tho | 0,748 | 0,685 |
| natvi | ky (HQ-MPSD) | 0,648 | **0,737** |
| VietMed | tho | 0,755 | **0,390** (dải trống, chỉ còn 3,4–4 kHz) |
| VietMed | ky | 0,699 | 0,678 |

**Đọc (thận trọng):**
- Đây là một thống kê thô ở **vị trí đã biết**, không phải độ bắt ở ngân sách 0,5 % trên cả tệp.
- Công thức HQ-MPSD **không xoá** bậc ở dải cao trên natvi (0,74). Lý do là hai chỗ ngừng khác nhau có sàn nhiễu khác nhau, và OLA 30 ms không che được bậc đó. Đây là việc của h02 sàn nhiễu.
- Trên VietMed, dải cao trống nên vết cắt cứng chỉ còn ở dải thoại (0,755 so với 0,390). Kết quả này nhất quán với H0: băng hẹp xoá phần vết mà mô hình dùng.
- Kết luận cho h17: công thức của bộ ngoài «khó» với detector học trên PartialSpoof, nhưng chưa chắc khó hơn bậc nối khớp mà P4 đã có (xoá 0–7 %, §19.D).

### 4.3 fuse1 trên VietMed: **không có số**
Chạy `trich_khung.cham` (fp32, fold 0, vì người VietMed không thuộc fold nào) trên 42 câu thật cộng 42 bản xoá tho / ky, rồi 30 bản xoá natvi. Lần chạy bị cắt ở 590 s, trước khi ghi kết quả. RTF CPU 2 luồng fp32 đo được ≈ 1,0 (≈ 12 s cho mỗi cặp câu ≈ 12 s âm thanh). Tôi không chạy lại để giữ trần ~10 phút. Ngưỡng 99,5 % điểm max fuse1 trên 800 tệp thật natvi (`boundary_oof_fuse1.pkl`, khung thô) đã tính sẵn để lần sau dùng: ghép 0,992; xoá 0,992 (có VSS) / **0,861** (bỏ 296 tệp VSS).

## 5. Khớp lỗ nào của P4
- **vu_oan_vss:** tệp thật ngoài cùng ngôn ngữ (bona fide của HQ-MPSD / PartialSpoof cho en; VIVOS / FOSD / Common Voice cho vi, *chưa kiểm tần số lấy mẫu và codec*) dùng để đo đuôi điểm tệp thật trên nguồn chưa gặp. Việc này trả lời được «ngưỡng vi bị VSS kéo hay mọi nguồn talk show đều thế» mà không đụng bộ nghe mù.
- **noi_khop / suatay_kieu_nguoi:** HQ-MPSD (khung transition) và SPADE (crossfade 15 ms) là thước OOD bên ngoài cho báo cáo, chỉ chấm.
- **xoa_ky:** chỉ AV-Deepfake1M (xoá lấp nền, NC). Không có bộ nào có xoá rút ngắn trên lời thật.
- **ghep_vi, vang, kenh_ung_dung, tep_dai:** không bộ ngoài nào giúp được. Riêng LENS-DF chỉ là công thức nối tệp dài, đoạn dán vẫn là TTS.

## 6. Khác gì các hướng đã đóng
- **kpcombo / v2k / kcombo / gcombo / tvcombo** (đều đóng) là học thêm dữ liệu **tự sinh**. Ở đây đổi nguồn sang dữ liệu ngoài, nhưng cơ chế giống hệt (thêm mẫu dương vào HGB / detector biên), lại thêm bất lợi là đoạn dương là TTS. Vì vậy tôi **không đề xuất học**: nó gần như y nguyên hướng đã đóng.
- Phần **chấm** (vu oan tệp thật ngoài, OOD HQ-MPSD) không trùng hướng nào đã đóng. Đợt 25/10 chỉ đề xuất mà chưa làm (trục 5 việc 3–4). Nó cũng khác h16: h16 dựng bộ mô phỏng, còn ở đây chỉ đo trên dữ liệu người khác dựng.

## 7. Cách thử trong khung P4 (nếu Long muốn làm phần chấm)
1. **`p4_that_ngoai_vi` / `_en` (vu oan, ưu tiên 1):**
   - Nguồn vi: 300–500 tệp 3–20 s từ VIVOS (16 kHz, NC-SA), FOSD (giấy phép FPT, cho thương mại) và Common Voice vi (CC0, mp3 → ghi rõ codec). Nguồn en: bona fide của HQ-MPSD-en / LlamaPartialSpoof.
   - Cách làm: `kiem_bo --moi` + `lockbox`, `trich_khung chay --gpu` (RTF 0,029), chấm `verify_v1` bằng **mô hình fold 0–4 lấy trung bình** (người ngoài không thuộc fold).
   - Báo: số tệp vượt ngưỡng ngansach3 của từng ngôn ngữ, so với α = 0,5 % (khoảng Wilson), tách theo nguồn. Không dùng để đặt ngưỡng, chỉ để kiểm.
2. **HQ-MPSD-en, 1–2 nghìn câu (OOD, ưu tiên 2):**
   - Cột ghép chấm **chỉ trên khung transition** (mốc = tâm vùng transition, dung sai 500 ms).
   - Cùng bảng, đặt cột AI của P0 trên vùng giả để tách «bắt TTS» khỏi «bắt mối nối».
   - Báo như T4.x, kèm ghi chú «nội dung TTS».
3. **AV-Deepfake1M, phần delete (ưu tiên 3, cần ký EULA):** lấy riêng audio các tệp có thao tác delete, mốc = hai mép từ bị bỏ, và chấm cột xoá.
- **OOF / ngân sách / RTF:** không đổi gói, không đổi RTF (chỉ chấm). Ngưỡng luôn lấy từ natvi / naten (fold khác) như ngansach3.

## 8. Chi phí
| việc | tải | GPU | công |
|---|---|---|---|
| (1) vu oan tệp thật ngoài | VIVOS ≈ 1 GB, FOSD ≈ 3 GB, CV vi < 1 GB | ≈ 0,5 h | 1 ngày |
| (2) HQ-MPSD-en | ≈ 5–8 GB (phần en của 41,9 GB; *ước*) | ≈ 1 h | 1 ngày |
| (3) AV-1M delete | EULA + vài chục GB | ≈ 1 h | 2 ngày |
| học trên bộ ngoài | — | — | **không đề xuất** |

## 9. Rủi ro
- **TTS làm nhiễu số chấm:** XLS-R nền là bộ phân loại deepfake, nên «bắt» trên HQ-MPSD / SPADE có thể là bắt TTS chứ không phải mối nối. Bắt buộc chấm theo khung transition và đặt cột AI bên cạnh.
- **Bộ ngoài không chọn được phương pháp:** chuyển miền sụp gần ngẫu nhiên (§3.2 ý 3). Một thay đổi tốt lên trên HQ-MPSD không nói gì về natvi hay sửa tay.
- **Giấy phép:** AiEdit (xung đột), AV-1M (EULA, NC), PodcastFillers (nhãn NC), VIVOS (NC-SA) chỉ dùng chấm nội bộ, không đưa vào trọng số của gói. ADD23 không ghi giấy phép và trang tải có thể đã đóng (*chưa kiểm*).
- **Vu oan tệp thật ngoài có thể nổ vì bản thân tệp đã bị biên tập** (talk show, podcast đều được cắt dựng). Khi đó số «vu oan» không phân biệt được «cắt thật» với «mô hình sai», giống câu hỏi VSS. Nên ưu tiên lời đọc thu một lượt (VIVOS, FOSD) và tách riêng nguồn phát thanh.
- Tra cứu bị cắt ở giới hạn tìm kiếm của phiên. Chưa kiểm được: giấy phép / mốc của KTUCengAudioForgerySet, cách gán mốc delete của AV-1M, tần số lấy mẫu của FOSD, trang tải ADD23 còn sống không.

## 10. Kết luận: **THẤP**
- **Dùng học: đóng.** Mọi bộ lớn đều có nội dung đoạn sửa là tổng hợp. Cơ chế «thêm mẫu dương» đã thua 5 lần với dữ liệu tự sinh. Tài liệu cho thấy chuyển miền giữa các bộ sụp về 34–57 % EER.
- **Dùng chấm: đáng làm nhưng nhỏ.** Việc (1), vu oan trên tệp thật ngoài, là việc duy nhất có thể đổi quyết định (ngưỡng vi / VSS), tốn khoảng 1 ngày và 0,5 h GPU. Việc (2) và (3) chỉ cho số báo cáo OOD.
- **Sửa một khuyến nghị cũ:** VietMed toàn 8 kHz, ngoài phạm vi, không dùng cho ghép khác người tiếng Việt.
- **Không có bộ ngoài nào thay được 150 ca sửa tay của người thật** (T4.7): đó vẫn là thước duy nhất cho «sửa kiểu người».
