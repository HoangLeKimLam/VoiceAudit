# h08 — Công thức tinh chỉnh SSL (WavLM / XLS-R / MMS / w2v-BERT 2.0) cho phát hiện biên ghép, có tăng cường thực tế

Agent nghiên cứu, 07/11/2026. Mã và số thô của phần thăm dò nằm ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h08_ssl_tinh_chinh/` (`probe.py`, `probe2.py`, `probe3.py`, `KET_QUA2.md`, `KET_QUA3_khong_ami.md`, `feats2.pkl`). Mọi số ở §4 là **số thăm dò**, không phải số chính thức.

**Kết luận một dòng: THẤP** nếu kỳ vọng tinh chỉnh SSL có tăng cường sẽ vá lỗ vang / kênh. Có một biến thể hẹp mà P0 có thể chạy thử trên một fold (§7): tinh chỉnh **toàn phần** tầng 7–12 (không dùng LoRA), học lâu hơn, thêm **loss đuôi trên cả tệp thật** kèm âm khó lấy từ các chỗ ngừng. Biến thể này không tốn thêm RTF. Nó nhắm vào nút thắt đo được (đuôi của điểm trên tệp thật), không nhắm vào vang.

## 1. Ý tưởng
Học lại nhánh FT của P0 thành «FT-3r»: cùng vị trí trong sản phẩm (XLS-R Gustking cắt còn 12 tầng, tầng 7–12 học được, int8, đầu TCN). Công thức đổi theo những gì các hệ dẫn đầu làm:

| Thành phần | FT-2 hiện tại (`v6/boundary/ft.py`) | FT-3r đề xuất |
|---|---|---|
| Tham số học | LoRA r16 (α 32) trên q, k, v, o, FFN của tầng 7–12 | **Tinh chỉnh toàn phần tầng 7–12** + LayerNorm cuối (`--rank 0` đã có sẵn trong `ft.py`); giảm lr theo tầng ×0,8 |
| lr | backbone 2e-4 (LoRA), đầu 1,5e-3, OneCycle | backbone **1e-5 → 3e-5**, đầu 1e-3; warmup 5 %, cosine |
| Lô / cửa sổ | batch 4, crop 4 s, giới hạn GPU 1,8 GB (máy Windows) | batch 16 (hoặc 8 × tích luỹ 2), crop 4 s; thêm 20 % số lô là cửa sổ 16 s (bằng khúc của sản phẩm) |
| Số lượt | 3–8 epoch cố định | 12 epoch cố định, **lấy trung bình trọng số 3 checkpoint cuối**. Không dừng sớm theo CE (FT-3 cũ thua: xoá en 55 → 16 %) |
| Nhãn | 7 lớp, biên ±60 ms (7 khung) | giữ nguyên. Nhãn đã nới bằng hoặc hơn DKU (±4 khung), nên đây không phải đòn bẩy |
| Loss | CE có trọng số lớp | CE + **loss đuôi**: λ 0,5 × softplus(m + top-k logit trên cửa sổ tệp thật − logit tại mốc), k 3, m 1. Âm khó là **mọi chỗ ngừng VAD của tệp thật** (bỏ VSS cho tới khi có kết quả nghe mù) |
| Tăng cường | không có. Dữ liệu học đã gồm 4 cfg kênh ứng dụng (≈ 10,7 k bản) | Online, p 0,5 cho mỗi cửa sổ. Ngân hàng RIR `rir_bank.npz` (~500 phòng, RT60 0,15–1,0 s, **bỏ 3 RIR chấm**), MUSAN SNR 5–30 dB, RawBoost (algo 1–3, p 0,3, **sau** băng hẹp 8 k). Codec và kênh dùng các bản offline sẵn có |
| Nhãn dưới tăng cường | — | Trọng số mẫu dương theo mức nặng: RT60 ≤ 0,3 s → 1; 0,6 s → 0,3; ≥ 0,9 s → 0,1. Mẫu âm luôn đủ trọng số |
| Ràng buộc cặp | — | Mỗi lô có cặp (x, aug(x)). Thêm KL(stop-grad p(x) ‖ p(aug x)) trên khung trong ±200 ms quanh mốc, λ 0,5 (Abdullah+ 2025: EER codec 28,7 → 12,8 %) |
| Chọn mô hình | — | Bộ dev điều kiện **riêng**, sinh với seed RIR / ồn khác, **không dùng** `p4_dieukien`. Chấm 7a / 7b ở ns3 trên fold giữ lại |

Mô hình nền khác (WavLM-L, MMS-300M, w2v-BERT 2.0) **không đưa vào sản phẩm**, lý do ở §5 và §8. Nếu muốn, chỉ dùng chúng làm thầy để chưng cất (việc của h09).

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót)
- verify_v1 chỉ chấm lại những gì fuse1 đã đề cử. Tầng đề cử FT-2 được học trong điều kiện bị ép: LoRA r16, batch 4, 1,8 GB VRAM, không có vang hay ồn. Các hệ dẫn đầu thì tinh chỉnh **toàn phần** SSL ở lr thấp, 50 epoch, có RawBoost (BAM, SAL, Tak, Wang & Yamagishi; §3). Công thức đó chưa từng được chạy trong dự án.
- Thăm dò §4 cho thấy nút thắt **không nằm ở thông tin cục bộ**: biết trước vị trí thì khung L12 đóng băng tách mốc xoá khỏi chỗ ngừng tự nhiên với AUC 0,85–0,92. Mốc **nối khớp dạng sóng** cũng tách được (0,83–0,96). Thế nhưng ở cấp tệp, ngân sách 0,5 % chỉ cho 7b 0,27, và nối khớp chỉ 0–7 %. Khoảng cách này nằm ở **đuôi**: mối nối phải cao hơn *mọi* chỗ ngừng của mọi tệp thật.
  - Minh hoạ (giả định hai phân bố chuẩn, suy đoán): ~500 khung mỗi tệp cần FPR khung ≈ 1e-5. Khi đó AUC 0,90 → TPR ≈ 1 %; AUC 0,99 → ≈ 17 %; AUC 0,999 → ≈ 54 %.
  - Loss CE trên khung không tối ưu đuôi này. Loss đuôi với âm khó lấy từ chỗ ngừng tối ưu đúng nó.
- Giải thích cùng cơ chế cho kpcombo: thêm mẫu dương trông giống chỗ ngừng thì điểm ở mọi chỗ ngừng tự nhiên tăng theo. Max của tệp thật tăng, ngưỡng tăng, nên ghép sạch tụt (vi 7a 0,644 → 0,561, đúng như đã đo). Muốn tránh thì phải học mẫu dương nối khớp **cùng lúc** với âm là các chỗ ngừng của chính tệp thật, trong cùng một loss xếp hạng.
- **Vang thì không**: dưới vang03, mọi tầng từ CNN đến L12 đều tụt về AUC 0,63–0,83, và readout học trên dữ liệu vang không lấy lại được (§4). Thông tin hỏng ngay từ đầu vào, nên mở băng thêm tầng không cứu được.

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Kết quả chính | Ý nghĩa cho P4 |
|---|---|---|---|
| **BAM** — Zhong, Li, Yi, Interspeech, [arXiv 2407.21611](https://arxiv.org/abs/2407.21611), [mã](https://github.com/media-sec-lab/BAM) | 2024 | **Tinh chỉnh** WavLM-L / XLS-R-300M cùng các mô-đun khác; Adam lr 1e-5, giảm nửa sau mỗi 10 epoch, 50 epoch, crop 4 s; không thấy tăng cường. PartialSpoof @160 ms: EER 3,58 / F1 96,09 (WavLM), 4,12 (XLS-R). **Biên @20 ms: EER 5,12, F1 82,97** | Mốc chuẩn của công thức «tinh chỉnh toàn phần, lr 1e-5». Trong miền, không tăng cường |
| **SAL** — Mao, Huang, Qian, [arXiv 2601.21925](https://arxiv.org/abs/2601.21925), [mã](https://github.com/SentryMao/SAL) | 2026 | lr 1e-5, batch 32, 50 epoch, StepLR ×0,1 sau mỗi 10 epoch. Ablation PS: Conformer 5,05 → **RawBoost (p 0,5) 3,95** (bước lợi lớn nhất), LPS 42,33 → 38,62; CSM (p 0,2, 2 vòng) chỉ 3,50 → 3,32, và LPS **kém đi** (35,33 → 35,52) | RawBoost có ích. CSM lợi nhỏ, không đáng ưu tiên. P4 đã thử nối hai tệp thật trong v2a, không có độ bền |
| **Wang & Yamagishi**, Odyssey, [arXiv 2111.07725](https://arxiv.org/abs/2111.07725) | 2022 | XLS-R + LLGF, so cố định với tinh chỉnh: 2015 LA 3,97 → **0,25**; 21LA eval 10,97 → **7,62**; 21DF eval 7,14 → 5,44; nhưng 19LA trong miền 1,47 → 2,31. Tinh chỉnh dùng **lr 1e-6**; lr 3e-4 bị quá khớp | Tinh chỉnh toàn phần giúp chủ yếu **ngoài miền**, và **lr phải thấp**. LoRA của P4 chạy lr 3e-4 |
| **Tak+** XLS-R + AASIST + RawBoost, [arXiv 2202.12233](https://arxiv.org/abs/2202.12233), [mã MIT](https://github.com/TakHemlata/SSL_Anti-spoofing) | 2022 | Tinh chỉnh XLS-R-300M lr 1e-6, batch 14: LA21 EER 0,82 %, DF21 2,85 % | Công thức tham chiếu cho lr |
| **Meta-LoRA** — Laakkonen+, [arXiv 2502.10838](https://arxiv.org/abs/2502.10838) | 2025 | LoRA trên mọi head attention, 3,6 M tham số (1,1 %). LoRA ERM 8–11 % ≈ tinh chỉnh toàn phần 8,84 %; MLDG-LoRA 5,30 % | **LoRA tự nó không kém**. Thất bại của P4 nằm ở *chỗ đặt* LoRA và cách học (§6) |
| **Reality Defender ASVspoof5**, [arXiv 2410.07379](https://arxiv.org/abs/2410.07379) | 2024 | Tinh chỉnh toàn phần trên ASV5 **khái quát kém hơn** backbone đóng băng; RawBoost 7,1 → 3,6 % | Tinh chỉnh toàn phần có thể hại ngoài miền → phải đo trên bộ dev điều kiện riêng |
| **ASVspoof5 USTC / BUT / XMU** ([2409.01695](https://arxiv.org/abs/2409.01695), [2408.11152](https://arxiv.org/abs/2408.11152), [2509.18102](https://arxiv.org/abs/2509.18102)) | 2024–25 | Codec online (MP3 / OGG / AAC / Opus / a-law / μ-law) + RIR + RawBoost; XMU: codec offline **không lợi** | Codec offline (như cfg app hiện có) không chắc đủ |
| **DKU ADD23-T2 hạng 1**, [arXiv 2308.10281](https://arxiv.org/abs/2308.10281) | 2023 | Detector biên WavLM / w2v2, MUSAN + RIR online, F1 60,66. Học trên nối thô khái quát sang nối tinh, **chiều ngược lại thì không** | Học trên nối khớp tinh (kpcombo) không phải đường tắt |
| **Abdullah+** cặp codec + nhất quán, [arXiv 2610.07216](https://arxiv.org/html/2610.07216v1) | 2025 | XLS-R-300M, L1 giữa embedding bản gốc và bản qua codec: EER codec 28,7 → 12,8 % | Nguồn của thành phần «ràng buộc cặp» |
| **Klein+ (Pindrop)**, Odyssey 2026 (đã trích trong NGHIEN_CUU_2510) | 2026 | Thứ tự tăng cường quan trọng: 8 k → RawBoost 13,8 % so với RawBoost → 8 k 19,2 % | Thứ tự trong §1 |
| **AntiDeepfake** (NII), [arXiv 2506.21090](https://arxiv.org/abs/2506.21090), [HF](https://huggingface.co/nii-yamagishilab/wav2vec-large-anti-deepfake-nda) | 2025 | Hậu huấn luyện XLS-R-1B/2B, **MMS-300M/1B**, w2v2-L trên 56 k giờ thật + 18 k giờ giả, > 100 ngôn ngữ. **Giấy phép CC BY-NC-SA 4.0** | Nền tốt hơn Gustking trên giấy, nhưng **không dùng thương mại được**; không có số định vị |
| **w2v-BERT 2.0** (Meta Seamless, MIT) | 2023 | Tra 07/11: **không tìm thấy** bài phát hiện giả / định vị nào dùng nó. 600 M tham số, đầu vào fbank 80 chiều (bỏ pha và gián đoạn mẫu) | Suy đoán: kênh fbank bỏ đúng loại vết «bất liên tục băng rộng» mà mô hình đang bắt; gấp ~2 lần XLS-R-300M → vượt RTF |
| **El Kheir+**, NAACL-F, [arXiv 2502.03559](https://arxiv.org/abs/2502.03559) | 2025 | Trên SSL đóng băng, tầng thấp / giữa phân biệt nhất; 10–12 tầng là đủ cho mô hình large | Khớp với việc sản phẩm cắt XLS-R còn 12 tầng |

**Mã nội bộ (đã đọc):**
- `VoiceAudit_dl/he_thong_p1/v6/boundary/ft.py` (FT-1 / FT-2): `encoder.layers[:12]`, LoRA trên tầng 7–12, `--rank 0` hỗ trợ học cả tầng (lr mặc định 3e-5). Ghi chú trong mã: học cả tầng làm máy Windows hết bộ nhớ cam kết, nên rất có thể **chưa từng chạy được**. Không có tăng cường.
- `experts/P4/arm_lora.py` (H2): **mô hình đủ 24 tầng**, LoRA chỉ trên q, v của **tầng 13–24**, đọc `last_hidden_state` của L24, đầu tuyến tính, lr 3e-4, 20–27 phút × 3 GPU.
- `experts/P4/tang_cuong.py`: 3 RIR **trùng** với bộ chấm (CONTEXT §19).

Số FT-2 theo `HUONG_PHUONG_PHAP.md` §4: ghép vi 0,861 → 0,921, nhưng **xoá kỹ vi 16 → 7 %** (tinh chỉnh LoRA làm hại ca kỹ).

## 4. Thăm dò (CPU, 2 luồng, 11 phút; không dùng `p4_suatay_claude`, không động tới VSS / lockbox)
**Câu hỏi:** biết trước vị trí, thông tin mối nối xoá có trong tầng nào của XLS-R (Gustking, 12 tầng như sản phẩm)? Thông tin đó còn sống dưới vang không? Nếu tầng thấp / CNN giữ được nhiều hơn L12 dưới vang, thì mở băng tầng thấp hoặc đọc tổng có trọng số nhiều tầng là có cơ sở.

**Dữ liệu** (seed 0, natvi / naten qua `p4_dieukien`):
- Mẫu dương: 30 `xoa_loi` + 30 `xoa_loi_ky` (vi / en mỗi bên một nửa). Mỗi mẫu có cửa sổ 1,6 s quanh mốc xoá thật, dùng cả bản gốc lẫn bản vang03 cùng nguồn.
- Mẫu âm A: 60 tệp `nguyen_ban`, cửa sổ quanh **chỗ ngừng tự nhiên** (cực tiểu RMS thấp hơn trung vị ≥ 6 dB, có lời hai bên).
- Mẫu âm B: cửa sổ ở **giữa lời, khớp năng lượng** (−6 … 0 dB so với trung vị). Mốc xoá của bộ sinh nhóm nằm ở −2 … −4 dB, tức giữa lời, còn chỗ ngừng tự nhiên ở −12,9 dB. Vì vậy bảng B mới là bảng sạch nhiễu năng lượng.
- Nối khớp: 40 mốc `p4_xoakhop_mophong`, nằm ở −11 dB, tức khớp năng lượng với bảng A.

**Đặc trưng và probe:**
- Đặc trưng: [trung bình 5 khung phải − 5 khung trái ; 3 khung tâm − nền ±10 khung].
- Probe: chuẩn hoá → PCA 32 → logistic (C 0,05), GroupKFold 5 theo người nói.
- Hàng v2a là điểm OOF thật của detector biên L12 PCA64 có tăng cường (§19.G), lấy max ±3 khung.
- Bỏ AMI (28/120 mẫu âm) để tránh lệch miền; số gần như không đổi so với bản giữ AMI (`KET_QUA2.md`).
- n = 58 dương / 46 âm mỗi điều kiện, nên sai số chuẩn AUC ≈ ±0,05.

| Tầng | **B** gốc→gốc | **B** gốc→vang03 | **B** vang→vang | **B** gốc+vang→vang | **A** gốc→gốc | **A** gốc→vang03 | **A** gốc+vang→vang | **A** gốc→nối khớp | **A** nối khớp CV |
|---|---|---|---|---|---|---|---|---|---|
| mel 64 | 0,525 | 0,497 | 0,551 | 0,508 | 0,669 | 0,696 | 0,737 | 0,693 | 0,701 |
| CNN | 0,726 | 0,658 | 0,584 | 0,658 | 0,799 | 0,733 | 0,679 | 0,853 | 0,895 |
| L1 | 0,689 | 0,626 | 0,648 | 0,640 | 0,851 | 0,796 | 0,835 | 0,883 | 0,919 |
| L3 | 0,840 | **0,709** | 0,655 | 0,716 | 0,900 | **0,825** | 0,837 | 0,907 | 0,949 |
| L6 (đầu vào của phần FT) | 0,821 | 0,632 | 0,673 | 0,700 | 0,865 | 0,816 | 0,786 | 0,912 | **0,958** |
| L9 | **0,859** | 0,668 | 0,675 | 0,687 | 0,910 | 0,813 | 0,798 | 0,920 | 0,944 |
| L12 | 0,850 | 0,658 | **0,730** | **0,735** | **0,916** | 0,817 | 0,830 | 0,920 | 0,943 |
| v2a (L12 PCA64 + đầu học, có tăng cường) | 0,931 | 0,815 | — | — | 0,890 | 0,760 | — | 0,787 | — |

**Đọc:**
1. **Sạch:** biết vị trí thì L9–L12 tách mốc xoá với AUC 0,85–0,92, CNN 0,73–0,80, mel 0,53–0,67. Tầng transformer chứa thông tin nhiều hơn tầng thấp.
2. **Vang03:** mọi tầng đều tụt (B 0,63–0,73; A 0,73–0,83). Học readout trên dữ liệu vang (vang→vang, gốc+vang→vang) chỉ nhích L12 thêm +0,07 ở bảng B, trần ≈ 0,73–0,84. **Không tầng thấp nào giữ thông tin tốt hơn L12 dưới vang** (CNN 0,58–0,73). Mở băng tầng 1–6 hay đổi tầng đọc vì thế không có cơ sở. Khớp với TRACE (§19.C) và với v2a: v2a đạt AUC cửa sổ 0,76–0,82 dưới vang mà cấp tệp vẫn chỉ ×0,08–0,14.
3. **Nối khớp:** probe học trên mốc xoá của bộ sinh nhóm chuyển sang mốc nối khớp với 0,85–0,92. Học thẳng trên nối khớp (CV) đạt 0,90–0,96, ngang mốc xoá thường. Thông tin cục bộ **có**, vậy mà cấp tệp chỉ 0–7 %. Lỗ nối khớp là lỗ **đuôi / xếp hạng trong tệp**, không phải lỗ biểu diễn.
4. **Đuôi:** v2a đạt AUC cửa sổ 0,93 khi sạch nhưng chỉ cho 7b vi 0,21 ở cấp tệp. Muốn chạm chỉ tiêu, phải đẩy chính phần đuôi đó, chứ không phải AUC trung bình.

Giới hạn của thăm dò: n nhỏ; probe tuyến tính chỉ nhìn ±10 khung, còn mô hình tinh chỉnh nhìn cả 4 s. Thăm dò chỉ chặn trên được chuyện «đọc từ tầng nào», không chặn trên được những gì tinh chỉnh toàn phần có thể học thêm.

## 5. Khớp lỗ nào của P4
| Lỗ | Kỳ vọng | Lý do |
|---|---|---|
| `noi_khop` (xoá 0–7 %, ghép 11–30 %) | **có thể** | Thông tin cục bộ có (§4.3); loss đuôi với âm khó từ chỗ ngừng nhắm đúng nút thắt |
| `xoa_ky` (vi 6 %, en 17 %) | có thể, ít | Cùng cơ chế; FT-2 LoRA từng làm xoá kỹ tụt 16 → 7 % |
| `kenh_ung_dung` (×0,26–0,80) | thấp | FT-2 **đã học** trên ≈ 10,7 k bản qua kênh mà vẫn hụt; ràng buộc cặp có cơ sở tài liệu nhưng chưa có bằng chứng ở cấp biên |
| `vang` (×0,0–0,14) | **rất thấp** | §4.2; LoRA học **ngay trên 3 RIR chấm** vẫn ×0,00–0,22; không bài nào cho thấy định vị 20 ms hồi phục dưới vang |
| `tep_dai`, `vu_oan_vss` | không trực tiếp | Loss đuôi có thể hạ max tệp thật, nhưng phải loại VSS khỏi âm khó |

## 6. Khác gì các hướng đã đóng
- **LoRA XLS-R của P4 (H2, 5 biến thể):** LoRA đặt trên q, v của **tầng 13–24** trong mô hình 24 tầng, đọc L24. TRACE đo xoá trên L21 / L24 cho AUC 0,46–0,48, tức đúng những tầng kém nhất cho tín hiệu cục bộ. Đầu tuyến tính, không trừ trung vị. lr 3e-4 là mức bình thường với LoRA, nhưng chỉ học 4 epoch trong 20 phút. Tăng cường p 0,6 với 3 RIR chấm, dương không giảm trọng số nên thành nhiễu nhãn, và cột ghép sập. FT-3r khác ở: vị trí tầng 7–12 của bản 12 tầng, tinh chỉnh toàn phần, lr 1e-5–3e-5, đầu TCN như FT-2, 12 epoch, trọng số dương theo mức nặng, RIR tách khỏi bộ chấm, loss đuôi trên cả tệp.
- **kpcombo / v2k:** học thêm nối khớp ở **tầng kiểm chứng viên / mạng nhỏ trên khung đóng băng**, và mẫu dương không đi kèm âm khó là chỗ ngừng trong cùng tệp. FT-3r đưa nối khớp vào trong tinh chỉnh SSL, *ghép cặp* với các chỗ ngừng tự nhiên của tệp thật qua loss xếp hạng. Đây chính là cơ chế được nêu để giải thích vì sao kpcombo hại.
- **Detector biên v2g / v2a (L12 đóng băng ± tăng cường):** biểu diễn bị đóng băng. FT-3r học trong SSL, nhưng §4 cho thấy với vang thì khác biệt đó **không** đủ.
- **H1 `--aug`, kcombo:** tăng cường / dữ liệu kênh ở verifier. Không liên quan đến tầng đề cử.

## 7. Cách thử trong khung P4 / P0
1. **(P0 làm, hoặc P4 làm với sự đồng ý của P0, vì đổi p6 thì mọi lane đổi theo.)** Bước 0: chạy lại FT-2 r16 fold 0 trên máy chủ 2080 Ti bằng `ft.py`, xác nhận OOF khớp số cũ (chênh do môi trường).
2. **Thử 1 fold (fold 0)**, cùng dữ liệu học của FT-2 (goc + 4 cfg kênh):
   - A: FT-2 tái lập;
   - B: `--rank 0`, tầng 7–12, lr 3e-5, 12 epoch, trung bình 3 checkpoint;
   - C: B + loss đuôi (âm khó là chỗ ngừng VAD của tệp thật, không VSS);
   - D: C + tăng cường (§1) + ràng buộc cặp;
   - E: D + `p4_hoc_khop` làm mẫu dương (chỉ chạy khi C > B).
   Chấm sau `fuse1' = FT ⊕ TCN` ở ns3 (ngưỡng = phân vị 99,5 % max tệp thật fold 0, cùng ngôn ngữ), trên:
   - (i) natvi / naten fold 0 với 3 dòng;
   - (ii) bộ dev điều kiện **mới** (RIR seed khác, không dùng `p4_dieukien`);
   - (iii) `p4_xoakhop_mophong` (chỉ những người thuộc fold 0).
3. **Cổng sang 5 fold.** Phải đạt **cả hai** điều kiện. Một fold có sai số chuẩn ≈ ±0,04 nên cổng phải rộng.
   - C hoặc D hơn A ≥ +0,04 ở 7a hoặc 7b (vi hoặc en), vu oan không tăng.
   - Nối khớp xoá ≥ 15 %, hoặc dev vang03 ≥ ×0,3.
   Không qua thì đóng.
4. **5 fold:** OOF theo người → học lại verify_v1 trên p6 mới (`cham_bo_moi --p6-tron`) → 3 dòng, T4.5, kênh, nối khớp, tệp dài, bootstrap người nói 1 000 lần. Tiêu chí ghép gói như CHUNG §3.3.
5. **RTF:** B–E giữ nguyên số tầng, nên `fthead.py` vẫn chạy 6 tầng int8, **phần thêm = 0**. Chỉ nếu mở tầng 1–6 thì phải chạy một chồng thấp thứ hai, ≈ +50 % chi phí nhánh FT. Không khuyến nghị (§4.2).

## 8. Chi phí
- Thử 1 fold: 4–5 cấu hình × ≈ 2 GPU-giờ (2080 Ti fp16, batch 8 × 4 s, ~20 k tệp × 12 epoch; ước lượng chưa đo) ≈ 10 GPU-giờ, chạy song song 4 GPU thì ≈ 3 giờ. Cộng chấm fold 0 và dev ≈ 30 phút GPU. Dựng bộ dev điều kiện mới bằng `sinh_dieu_kien.py` (CPU) ≈ 1 giờ. Viết loss đuôi + bộ nạp tăng cường ≈ 0,5 ngày.
- 5 fold: ≈ 10–15 GPU-giờ, chấm lại ~25 k tệp ≈ 2 giờ, học lại verify_v1 ≈ 1 giờ CPU. Tổng ≈ 2 ngày người (P0) nếu qua cổng.
- Mô hình nền khác: WavLM-L / MMS-300M cần chồng encoder thứ hai, ≈ RTF ×2 phần SSL, vượt ngân sách. w2v-BERT 2.0 (600 M) vượt xa hơn nữa. MMS và AntiDeepfake vướng giấy phép NC.

## 9. Rủi ro
- **Vang / kênh gần như chắc chắn không đạt ×0,6** (§4.2, §5). Đừng bán hướng này như lời giải độ bền.
- Đổi p6 thì mọi lane phải chấm lại. Đây là quyết định của P0.
- Loss đuôi có hai rủi ro:
  - Nếu tệp «thật» chứa vết cắt thật (VSS) mà vẫn được dùng làm âm khó, mô hình học cách bỏ qua vết cắt thật. Phải loại VSS cho tới khi có kết quả nghe mù.
  - Có thể kéo ghép sạch xuống như kpcombo. Cổng §7.3 bắt được trường hợp này.
- Tinh chỉnh toàn phần có thể khái quát kém hơn LoRA hoặc đóng băng (Reality Defender ASV5) → phải chấm trên dev điều kiện riêng.
- Pilot một fold nằm gần sàn phân giải (±0,04), nên nhiều khả năng ra «hoà».
- Giấy phép: MMS và AntiDeepfake là CC BY-NC; w2v-BERT 2.0 MIT; XLS-R gốc Apache 2.0; giấy phép của `Gustking/...` **chưa kiểm**.

## 10. Kết luận: **THẤP**
- Kỳ vọng gốc của hướng («tinh chỉnh SSL với tăng cường thực tế sẽ vá vang / kênh / nối khớp») **không có cơ sở cho vang và kênh**:
  - thông tin mối nối dưới vang03 hỏng ở mọi tầng, kể cả CNN (AUC 0,58–0,83, readout học trên vang cũng không lên);
  - LoRA đã học ngay trên RIR chấm mà vẫn thất bại;
  - FT-2 đã có dữ liệu kênh mà vẫn hụt;
  - không có tài liệu nào cho thấy định vị 20 ms hồi phục dưới vang.
- Phần duy nhất còn đáng một lần thử của P0 (fold 0, ≈ 10 GPU-giờ, 0 RTF thêm) là **FT-3r B / C**: tinh chỉnh toàn phần tầng 7–12 ở lr thấp, kèm loss đuôi với âm khó là chỗ ngừng của tệp thật, nhắm vào lỗ nối khớp / xoá kỹ. Lý do: thăm dò cho thấy thông tin cục bộ có sẵn (AUC 0,85–0,96) nhưng bị mất ở đuôi cấp tệp. Đó là một giả thuyết về **mục tiêu học**, không phải về tăng cường.
- Cổng §7.3 không qua thì đóng hẳn trục tinh chỉnh SSL.
