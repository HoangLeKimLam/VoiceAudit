# Trục 2 — Pháp y âm thanh cho SPLICING và CUT/DELETION lời thật (agent tra cứu 25/10/2026; P4 tổng hợp ở `../NGHIEN_CUU_2510.md`)

Quy ước: **[P4-mới]** = tín hiệu chưa có trong 44 đặc trưng cơ bản và chưa nằm trong 35 đặc trưng đã thử; **[P4-đã thử]** = trùng với nhóm đã thất bại; **(ước đoán)** = suy luận của agent, không có trong tài liệu.

## (a) Phát hiện/định vị GHÉP

**A1. Moussa, Hirsch, Riess — "Towards Unconstrained Audio Splicing Detection and Localization with Neural Networks", ICPR-W MMFORWILD 2022 (v4 05/2024).** [arXiv 2207.14682](https://arxiv.org/abs/2207.14682v4)
- Ý chính: seq2seq Transformer (~7M tham số) dự đoán mốc nối theo bước 0,5 s. **Cùng người nói, cắt tại khoảng lặng** (chọn 2 điểm không-VAD), 1–5 đoạn, mỗi đoạn qua 1/14 RIR (7 thật + 7 tổng hợp, cho phép cùng môi trường), hậu xử lý: AWGN −10..50 dB, **MP3 10–128 kbps, AMR-NB 4,75–12,2 kbps**, tiếng ồn thật, nén 1–5 lần.
- Đặc trưng: Mel-256 + 20 MFCC + spectral centroid, cửa 500 ms, 16 kHz. Corpus ACE + Hi-Fi TTS (nguồn người thật).
- Số liệu: định vị đơn nối sau 5 lần nén J2s 43,4 %; ồn thật J 45,9 %/R 51,4 % (J2s 66,7 %). Baseline **Capoferri (RT60) chỉ 4,9 % (ACE)/6,8 % top-1 ở dung sai 0,5 s, ~7 % dưới ồn/nén**.
- Hạn chế tác giả thừa nhận: cắt tại khoảng lặng khó hơn; môi trường khan âm khó nhất; tụt mạnh khi nén nhiều lần; train TTS→ACE không chuyển giao.
- Áp dụng P4: xác nhận thiết lập của P4 (cùng người, cắt lặng, mốc 500 ms) là chuẩn cộng đồng; đặc trưng đầu vào không có gì mới so với 44 của P4. Giá trị là **pipeline sinh dữ liệu** (RIR + MP3/AMR-NB) có mã.

**A2. Moussa et al. — "Point to the Hidden: SigPointer", Interspeech 2023.** [arXiv 2307.05641](https://arxiv.org/html/2307.05641v4) · [ISCA PDF](https://www.isca-archive.org/interspeech_2023/moussa23_interspeech.pdf)
- Pointer-network trên chuỗi đặc trưng liên tục (dim 279, bước 500 ms), 3,4M tham số, curriculum 3 giai đoạn. Nguồn **ACE khan âm** để tránh học kênh môi trường.
- Số liệu (Hi-Fi TTS, 0–5 nối): J 0,518 bin=1, 0,698 bin=4; hơn A1 ~8,4 pp dưới đa-nén và ~9,1 pp dưới ồn thật. Nhạy khởi tạo trọng số; chỉ tìm nối trong dải độ dài đã train.
- Áp dụng P4: kiến trúc đầu ra "trỏ mốc" thay vì nhãn khung — thay thế cho cột điểm khung, không phải đặc trưng mới. CPU: 3,4M tham số, RTF rẻ (ước đoán).

**A3. Zhao, Chen, Wang, Malik — "Audio Splicing Detection and Localization Using Environmental Signature", 2014.** [arXiv 1411.7084](https://ar5iv.labs.arxiv.org/html/1411.7084)
- Chữ ký môi trường = hiệu log-phổ giữa STFT quan sát và phổ sạch ước lượng từ GMM-512 (RASTA-MFCC, TIMIT) → độ lớn **đáp ứng kênh (mic+phòng) + ồn nền**, tính trên khung lời. Định vị bằng NCC khung vs trung bình chạy, ngưỡng T≈0,33–0,4, lọc lân cận W=3–5.
- Số liệu: tổng hợp 100 % với khung ≥1 s; **MP3 ≥32 kbps mất <1 %** (khung 2 s: 0,91–0,93; 1 s: 0,83–0,85); 16 kbps 0,86–0,90. Thắng Pan 2012 khi hai nguồn có ồn khác (0,93 vs 0,60); 60 bản ghi thật 4 môi trường.
- Hạn chế: độ phân giải = ½ khung (≥0,5–1 s); ồn mạnh cần khung >5 s; sai số ước lượng IR → báo động giả; chỉ thử MP3.
- Áp dụng P4: **[P4-mới]** — 44 đặc trưng chỉ có sàn ồn 8 dải (đo trong lặng); đây là ước lượng **đáp ứng kênh trên khung LỜI**, khác bản chất. Chi phí: GMM posterior ~ms/khung, CPU được. Nhược: với **XOÁ trong cùng bản ghi** kênh không đổi → vô dụng, chỉ giúp GHÉP khác nguồn.

**A4. Pan, Zhang, Lyu — local noise level (kurtosis), ICASSP 2012.** [PDF](https://cse.buffalo.edu/~siweilyu/papers/icassp12.pdf) — ước lượng phương sai ồn qua kurtosis dải thông, đóng-form. Thất bại khi hai nguồn cùng mức ồn (theo Zhao). **[P4-đã thử]** về mặt ý tưởng (sàn ồn 8 dải); công thức kurtosis là biến thể, không kỳ vọng.

**A5. Capoferri et al. — RT60 cục bộ, WIFS 2020.** [PDF](https://re.public.polimi.it/bitstream/11311/1169879/1/camera_ready.pdf) — theo dõi RT60 mù theo cửa, phát hiện bất nhất. Số liệu độc lập (A1): 4,9–6,8 % top-1 @0,5 s. **[P4-mới nhưng thấp]**: không áp dụng cho XOÁ (cùng phòng); RT60 mù nhiễu lớn (Mascia 2015, [EUSIPCO](https://new.eurasip.org/Proceedings/Eusipco/Eusipco2015/papers/1570101293.pdf)).

**A6. Leonzio, Cuccovillo, Bestagini et al. — "Audio Splicing Detection and Localization Based on Acquisition Device Traces", IEEE TIFS 2023.** [PDF](https://re.public.polimi.it/bitstream/11311/1246218/1/TIFS_Audio_Device_Splicing-11.pdf) — CNN trích embedding thiết bị, gom cụm → ≥2 cụm = ghép; khoảng cách embedding định vị nhiều mối. Dữ liệu dựng từ MOBIPHONE, "~96 %" (chưa đọc được bảng, số chưa xác minh). Tiền thân: Cuccovillo 2013 phân loại mic qua ước lượng kênh mù, >95 % với AAC/MP3/PCM ([MMSP 2013](https://publica.fraunhofer.de/handle/publica/382722)); open-set 2016 Rand >93 %. **[P4-mới]** cho GHÉP khác máy; vô dụng cho XOÁ cùng máy. Tương quan với "giống người nói trái/phải" đã thất bại (ước đoán).

**A7. Lưới khung codec (frame-offset).** Yang, Qu, Huang MM&Sec 2008 → bản báo 2012 "Exposing MP3 audio forgeries using frame offsets": xoá/chèn/thay/ghép ở ≥32 kbps, >99 % ([tóm tắt](https://unpaywall.org/10.1145%2F2344436.2344441)). Korycki, Archives of Acoustics 2014 ([PDF](https://journals.pan.pl//Content/101430/PDF/07_paper.pdf)): mở rộng cho AAC/Ogg Vorbis, 4 loại cửa, histogram + gating giảm báo giả; thử 128 kbps; thừa nhận cắt đúng bội số cửa không để dấu. Xiang, Bestagini, Tubaro, Delp ICASSP 2022 ([arXiv 2203.16499](https://arxiv.org/pdf/2203.16499)): Transformer gán nhãn từng khung MP3 nén 1 lần/nhiều lần, 486.743 clip. **[P4-đã thử]** ("lưới MDCT"); lý do thất bại hợp lý: **AMR-WB (ACELP) và Opus-SILK không phải MDCT**, kênh ứng dụng tái mã hoá xoá lưới cũ; chỉ còn tác dụng cho tệp MP3/AAC gốc không qua ứng dụng.

**A8. ENF.** Mann, Cuccovillo, Aichroth, Dittmar INFORMATIK 2013: phase-only FP ≈55 %, +khớp CSDL tham chiếu → ≈10 % ([GI](https://dl.gi.de/items/0103a604-ff79-4d3a-b3b8-b33d9786b4ea/full)). Hài bậc cao EUSIPCO 2013; 1D-CNN không cần tham chiếu, 3 loại xoá/chèn/thay, >93 % 4 lớp (Zhao et al., Sci. Rep. 2024, [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11099188/)). Zhao 2014 nêu rõ: **thiết bị chạy pin/điện thoại thường không có ENF**. **[P4-đã thử]** — nên đóng.

**A9. Khe phổ do nối (induced splicing artifacts).** Negroni, Salvi, Bestagini, Tubaro, ASVspoof-5 workshop 2024 ([arXiv 2408.13784](https://arxiv.org/html/2408.13784v1)): nối tạo rò phổ "vệt" toàn dải; đo **dynamic range của trung bình dB-STFT trên 16 bin thấp nhất (<60 Hz, Hann 4096)** hoặc 5 bin >7.960 Hz; không train: AUC ~98 % PartialSpoof, EER 6,16 %/7,36 % HAD. **Bị giết bởi**: OLA-Hann ≥1024 mẫu (AUC 88,99 %), + ồn trắng lọc 80 Hz (70,5 %), **HPF 100 Hz bậc 8 → AUC ~56 %**. Phát hiện detector CQT/spectrogram overfit vệt này (MCG-Res2Net 0,6 % → 43,2 % EER khi lọc). **[P4-mới một phần]**: 8 dải sàn ồn của P4 không nhắm riêng <60 Hz/>7,9 kHz với thống kê max-min toàn tệp. Chi phí ~0. Mối nối "kỹ" (crossfade) + AMR-WB (băng 50 Hz–7 kHz) xoá sạch (ước đoán từ kết quả HPF).

**A10. Pha của tone ổn định.** Helffrich & Harrison 2012 (AES), tone nền ổn định bất kỳ (không chỉ ENF), TIMIT; không có số liệu công khai ([tóm tắt](https://labs.sonicfield.org/library/phase-discontinuity-detection-as-a-means-of-detecting-tampering-with-speech-reco)). **[P4-mới]** nhưng điều kiện (tone ổn định tồn tại) hiếm.

**A11. Recapture.** Không tìm thấy bài học thuật 2023–2024; 2017 MFCC+SVM 99,67 % ([Signal Processing CN](https://signal.ejournal.org.cn/en/article/doi/10.16798/j.issn.1003-0530.2017.01.012)); ENF kép khi tái ghi (UMD ICASSP 2013). Không ưu tiên.

**A12. Khác.** Su et al. Multimedia Systems 2024 (MFBSS trên ồn nền trong đoạn lời, decision fusion, nhiều mối, SNR gần nhau; chưa đọc số) ([x-mol](https://ma.x-mol.com/paper/1772655567575638016)). Zeng & Wu ISCSLP 2022 "Can we accurately locate the splicing tampering?" ResNet-18 trên chunk spectrogram cùng người nói — chỉ thấy qua trích dẫn [18] của survey, không tìm được bản gốc. Wang et al. ISCSLP 2022 SE-Res2Net-Conformer: đổi bài toán sang **phát hiện BIÊN** thay vì đoạn ([arXiv 2210.03581](https://arxiv.org/abs/2210.03581)).

## (b) Phát hiện ĐOẠN BỊ CẮT BỎ

**B1. "Frame-Level Audio Forgery Localization Using Handcrafted and Neural Features", Signals 7(3):42 (MDPI, 2026).** [DOI](https://doi.org/10.3390/signals7030042) (trang chặn bot, chỉ đọc được abstract/snippet). TIMIT, thao tác nguyên tử: copy, pitch, time-warp, shift, **deletion**; nhãn khung; so sánh anomaly tay vs wav2vec2 vs hybrid (fusion theo độ tin cậy + ràng buộc nhất quán thời gian). **Kết luận tác giả: deletion yếu nhất vì "thiếu dấu vết âm học mạnh"; cắt-dán tay/xoá khoảng lặng là việc tương lai.** Đây là bài duy nhất tách riêng deletion của lời thật.

**B2. Müller et al. — "A New Approach to Voice Authenticity", Interspeech 2024.** [arXiv 2402.06304](https://arxiv.org/html/2402.06304v1) — 21 loại chỉnh sửa, 6 nhóm; nhóm "Temporal": **Concatenation/Trimming (cắt-nối hai điểm tuỳ ý của tệp thật)** và Mixing. M-AILABS 8 ngôn ngữ, sinh on-the-fly. **F1 Concat/Trim: SSL wav2vec2 92,8 % (cửa 4,05 s), LCNN/ComplexNet/RawNet2 ≤16,1 %.** Độ chính xác tụt mạnh khi cửa 0,35 s (ComplexNet 51 %). Không link dữ liệu. Áp dụng: khẳng định SSL là kênh duy nhất bắt được cắt-nối thô — P4 đã dùng XLS-R; vấn đề của P4 là **cửa ngắn + mối kỹ**, đúng chỗ bài này cũng yếu.

**B3. DKU-DukeECE, ADD 2023 Track 2 (hạng 1).** [arXiv 2308.10281](https://arxiv.org/pdf/2308.10281) — wav2vec2-base-960h/WavLM-Large 20 ms **đóng băng** → ResNet-1D (2×1D-CNN + residual) → Transformer + BiLSTM → nhãn khung. **Nhãn biên = 1 cho 4 khung sát mối (±80 ms)**, 0 ở trong đoạn; kết hợp mô hình khung thật/giả + VAE chỉ train trên giọng thật (WavLM+PCA 98 %). Acc 82,23 %, F1 60,66 %. **[P4-mới]** về chiến lược nhãn + đầu ra VAE "độ lạ so với giọng thật" (P4 có "độ bất ngờ Ridge" — khác họ mô hình nhưng cùng ý). Chi phí: head ~2–2,6M tham số trên SSL đã có.

**B4. Ding & Ping, J. Computer Applications 2011 (TQ).** [link](https://www.joca.cn/EN/Y2011/V31/I05/1284) — tách lặng/lời; điểm đổi BIC trên đặc trưng ồn (lặng) và prosody+timbre (lời). Không số liệu. **[P4-đã thử]** một phần (pause, Praat); mới là **khung BIC change-point** thay cho hiệu trái/phải.

**B5. Phân loại mối nối từ TTS unit-selection (2003–2011)**: Pantazis & Stylianou AM-FM + Fisher LDA ([Interspeech 2005](https://www.csd.uoc.gr/~pantazis/source/papers/DiscontinuityDetection_Inter05.pdf)); Legát & Matoušek: SVM trên **đường F0 chi tiết sát điểm nối** ([WCECS 2011](https://www.iaeng.org/publication/WCECS2011/WCECS2011_pp525-529.pdf)); Miao Interspeech 2009: **đạo hàm quỹ đạo formant** ở 1/3 giữa nguyên âm lớn dù khoảng cách tuyệt đối nhỏ ([PDF](https://www.isca-archive.org/interspeech_2009/miao09_interspeech.pdf)). **[P4-mới]** (P4 có F0/Praat toàn cục, chưa có đạo hàm formant/F0 cục bộ ±20 ms quanh ứng viên). Chỉ hữu ích khi nối rơi vào đoạn hữu thanh — mối "kỹ" cắt ở lặng thì không.

**B6. Hơi thở/khoảng dừng**: chỉ có "Every Breath You Don't Take" (deepfake, 2024, [arXiv 2404.15143](https://arxiv.org/abs/2404.15143)); không bài nào dùng cho cắt. Trống.

**B7. Neural editing & nội dung** (ghi rõ: dựa nội dung, ngoài phạm vi nhãn kỹ thuật): PartialEdit Interspeech 2025 ([arXiv 2506.02958](https://arxiv.org/html/2506.02958v1)) — train PartialSpoof → test PartialEdit EER 23,7 %; "dấu cắt-dán khó phát hiện hơn dấu codec"; chưa có deletion. AiEdit/PELM 2026 ([arXiv 2601.21463](https://arxiv.org/html/2601.21463v1)) — 16.557 mẫu **delete** nhưng bằng SSR/VoiceCraft/FluentSpeech; audio-LLM Qwen2.5-Omni + prior xác suất cấp từ; "HumanEdit" trong bài thực ra = PartialSpoof. SINE/Voicebox SLT 2024 ([arXiv 2501.03805](https://arxiv.org/abs/2501.03805)). Transcript-only học "từ nào hay bị sửa" ([arXiv 2603.11205](https://arxiv.org/pdf/2603.11205)) — không chuyển giao.

## (c) Bộ dữ liệu có mối nối NGƯỜI THẬT

Theo bảng I của survey He, Yi, Tao et al. 2025 ([arXiv 2506.14396](https://arxiv.org/pdf/2506.14396)):
- **ADD 2023 Track 2** (tiếng Trung): vùng ghép gồm TTS **hoặc giọng thật của cùng người từ bản ghi khác**; 55.467 thật / 63.831 partial; [train-dev](https://zenodo.org/records/12176530), [eval](https://zenodo.org/records/12176904). ADD 2022 Track 2 tương tự ([eval](https://zenodo.org/records/12187997)). → bộ công khai duy nhất có ghép thật-thật, nhưng chỉ ghép, không XOÁ, không vi/en.
- Müller 2024 (B2): cắt-nối thật 8 ngôn ngữ, không thấy link tải.
- Moussa 2022/23: tự sinh từ ACE + Hi-Fi TTS bằng mã công khai (cắt lặng, RIR, MP3/AMR-NB).
- TIMIT-based tự dựng (Signals 2026, Helffrich 2012, copy-move); MOBIPHONE (Kotropoulos 2014, xin tác giả) cho thiết bị.
- TTS/neural (không phải người thật): HAD ([Zenodo](https://zenodo.org/records/10377492)), PartialSpoof ([Zenodo](https://zenodo.org/records/5766198)), LAV-DF (chỉ replace, SV2TTS), AV-Deepfake1M (có "delete" nhưng tái sinh TTS, [GitHub](https://github.com/ControlNet/AV-Deepfake1M)), LlamaPartialSpoof, PartialEdit, AiEdit ([HF](https://huggingface.co/datasets/JunXueTech/AiEdit)), Speech-Forensics IJCAI 2024 (LJSpeech). Fake-or-Real là TTS; "SPEAR" không phải bộ pháp y (ước đoán: bộ tăng cường tiếng nói AR).
- **Không tìm thấy bộ công khai nào chứa XOÁ lời người thật do người biên tập làm, không có tiếng Việt.**

## (d) Mã dùng được
- FAU GitLab: [audio-splicing-localization](https://faui1-gitlab.cs.fau.de/denise.moussa/audio-splicing-localization) (2022, kèm sinh dữ liệu RIR/MP3/AMR-NB) và [SigPointer](https://faui1-gitlab.cs.fau.de/mmsec/exposing-speech-audio-splicing-via-signal-pointer-nets) (2023); không ghi licence ([trang mã](https://www.cs1.tf.fau.de/research/multimedia-security/code)).
- [media-sec-lab/BAM](https://github.com/media-sec-lab/BAM) (Interspeech 2024, WavLM, EER 3,58 % @160 ms PartialSpoof).
- [nii-yamagishilab/PartialSpoof](https://github.com/nii-yamagishilab/PartialSpoof) (dữ liệu + baseline + metric EER cấp đoạn).
- [ControlNet/AV-Deepfake1M](https://github.com/ControlNet/AV-Deepfake1M).
- Không tìm thấy repo: DKU ADD2023, CFPRF/TDL (2507.03468 gọi CFPRF là "open-source" nhưng không có URL — *ghi chú P4: trục 1 tìm được [ItzJuny/CFPRF](https://github.com/ItzJuny/CFPRF) và [xieyuankun/TDL-ADD](https://github.com/xieyuankun/TDL-ADD)*), toolkit ENF Python, Speech-Forensics (link chưa xác minh). [ahmd-mohsin/Audio-Splicing](https://github.com/ahmd-mohsin/Audio-Splicing) là đồ án sinh viên.

## (1) 6–8 tín hiệu MỚI cho kiểm chứng viên XOÁ, xếp theo kỳ vọng/chi phí

1. **Head biên trên XLS-R đóng băng theo kiểu DKU**: nhãn 1 cho ±4 khung quanh mối, ResNet-1D tích chập theo thời gian + BiLSTM thay vì đặc trưng trái/phải từng khung; cộng cột **VAE/one-class trên khung giọng thật** (độ lạ). [P4-mới về nhãn/kiến trúc; XLS-R L/R đã có]. Chi phí: +2–3M tham số, CPU được. Kỳ vọng cao nhất vì B2 cho thấy chỉ SSL bắt được cắt-nối, và B3 là hệ hạng 1 trên bộ có ghép thật-thật.
2. **Vệt rò phổ Negroni**: max−min của trung bình dB trên <60 Hz và >7,9 kHz, cửa dài; cột toàn-tệp + cột cục bộ. [P4-mới một phần]. Chi phí ~0. Chỉ sống ở tệp thô/MP3/Opus full-band; chết dưới crossfade ≥1024 mẫu và AMR-WB.
3. **Chữ ký kênh mù kiểu Zhao** (log-spectral residual so GMM giọng sạch, NCC với trung bình chạy, khung 1–2 s) làm cột "ngữ cảnh dài" bổ sung cho sàn ồn 8 dải. [P4-mới]. Bền MP3 ≥32 kbps. Chỉ giúp GHÉP khác nguồn; với XOÁ cùng bản ghi không kỳ vọng.
4. **Đạo hàm quỹ đạo formant/F0 cục bộ ±20 ms quanh ứng viên** (Miao/Legát). [P4-mới; Praat/F0 toàn cục đã thử]. Rẻ. Chỉ khi mối rơi vào hữu thanh; vô dụng cho mối ở lặng; giữ làm cột phụ.
5. **Change-point BIC** trên chuỗi đặc trưng ồn (lặng) và prosody (lời) thay cho hiệu trái/phải (Ding & Ping). [P4-đã thử đặc trưng, mới cách gộp]. Rẻ; bằng chứng yếu (không số liệu).
6. **Theo dõi RT60 mù cục bộ** (Capoferri). [P4-mới]. Số độc lập 5–7 % @0,5 s; cho XOÁ cùng phòng ≈ 0. Xếp cuối.
7. **Embedding thiết bị + gom cụm** (Leonzio). [P4-mới]. Chỉ GHÉP khác máy; trùng ý "giống người nói trái/phải" đã chết (ước đoán). Xếp cuối.
8. Đã thử & tài liệu xác nhận nên đóng: **lưới MDCT** (không áp dụng cho ACELP/SILK), **ENF** (điện thoại không có ENF; phase-only FP 55 %), **pha tone ổn định** (điều kiện hiếm).

## (2) Tín hiệu nào sống qua codec/vang theo tài liệu
- MP3 ≥32 kbps: chữ ký kênh Zhao (<1 % tụt), frame-offset Yang (>99 %), seq2seq Moussa (tụt dần theo số lần nén; SigPointer +8–9 pp).
- AMR-NB 4,75–12,2 kbps: chỉ Moussa/SigPointer có thử (mạng học end-to-end sống, đặc trưng tay không báo cáo).
- **AMR-WB, Opus, VoLTE, ghi cuộc gọi: không tìm thấy bài định vị mối nối nào đánh giá**; chỉ có deepfake detection dưới Opus/AMR-WB + mất gói ([arXiv 2508.01467](https://arxiv.org/pdf/2508.01467)) — không chuyển giao.
- Vang: Moussa train với 14 RIR, "cùng môi trường được phép"; khan âm là ca khó nhất (ít dấu vết). Vệt rò phổ thấp tần không liên quan vang nhưng chết dưới HPF/băng hẹp.
- Crossfade/OLA ≥1024 mẫu + HPF: xoá vệt rò phổ (Negroni); PartialEdit: dấu cắt-dán khó hơn dấu codec.

## (3) Điều cộng đồng thừa nhận chưa làm được
- Deletion của lời thật để lại rất ít dấu; cắt-dán tay/xoá lặng chưa được nghiên cứu (Signals 2026).
- Cắt tại lặng, cùng người nói, khan âm là ca khó nhất; đa-nén làm tụt (Moussa 2022/23).
- Phương pháp dựa biên "có thể thất bại khi biên bị cố ý giấu"; thao tác "truth-for-truth" (thật-thật), smoothing biên, dịch phân phối môi trường trong tệp dài, và **thiếu bằng chứng vật lý giải thích "tại sao"** (survey 2506.14396 §VI).
- Sập ngoài miền: CFPRF 7,6 % → 43,3 % EER trên LlamaPartialSpoof, 27,6 % trên HAD; EER che giấu khả năng triển khai ([arXiv 2507.03468](https://arxiv.org/abs/2507.03468)); mô hình học lệ thuộc vệt chuyển tiếp ([arXiv 2601.21925](https://arxiv.org/pdf/2601.21925)).
- Detector tần số overfit khe nối do dataset dựng thô; OLA + chọn nguồn giàu phổ xoá được (Negroni 2024).
- RT60/ồn nền thất bại khi hai nguồn cùng môi trường; ENF vắng trên thiết bị pin; không có bộ chuẩn cắt-xoá người thật, không có tiếng Việt, không có đánh giá AMR-WB/Opus.
