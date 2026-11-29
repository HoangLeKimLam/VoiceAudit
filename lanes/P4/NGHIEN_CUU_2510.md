# P4 — Nghiên cứu & brainstorm 25/10/2026: tài liệu, mã mở, và tri thức tổng hợp cho bài «03 lời thật»

**Nhật ký cập nhật** (giờ máy UTC+7; mỗi lần sửa thêm một dòng):

| # | Ngày giờ | Mục | Nội dung |
|---|---|---|---|
| 1 | 25/10 09:05 | toàn tệp | bản đầu: 5 trục tra cứu (agent, có link) + tổng hợp của P4 + kế hoạch đề xuất (chưa chạy) |
| 2 | 25/10 12:36 | §8 (mới) | Long duyệt «test toàn bộ» → kết quả kiểm 7 hướng (chi tiết CONTEXT §19) |
| 3 | 25/10 15:21 | §8 | thêm hướng (b): học trên dữ liệu nối khớp — làm hại, đóng |

> Đây là tài liệu **đề xuất**, không có job nào được chạy. Năm báo cáo tra cứu gốc (có link từng bài / repo) nằm ở `lanes/P4/nghien_cuu_2510/truc{1..5}_*.md`. Số nội bộ lấy từ `CONTEXT.md` §12–§16 và `experts/P4/dem/`.

---

## 0. Kết luận ngắn (đọc 2 phút)

1. **Cột xoá của P4 không có mốc so sánh nào trong cộng đồng.** Không benchmark âm thanh nào chấm *xoá lời người thật*; bài duy nhất tách riêng deletion (Signals 2026) kết luận «yếu nhất vì thiếu dấu vết âm học». Hệ thắng ADD 2023 track 2 (ghép thật-thật cùng người, tiếng Trung, có TTS trộn) chỉ đạt F1 đoạn 0,61–0,74 **trong miền**. Chỉ tiêu 7b ≥ 0,65 ở vu oan 0,5 %/kênh cho «xoá kỹ» nằm **trên trần hiện tại của cả ngành**; cần nói rõ với P0 (mục 6).
2. **Giả thuyết thống nhất cho 3 lỗ của P4** (xoá kỹ 7 %, kênh ứng dụng ×0,3–0,6, vang ×0,0): fuse1 và cả kiểm chứng viên đang dựa vào **vết nối** (rò phổ < 80 Hz, bất liên tục biên độ tại seam — Negroni 2024, HQ-MPSD 2025, SAL 2026). Crossfade 20 ms, AMR-WB/Opus (cắt < 100 Hz, ACELP), vang (làm mượt seam) đều **xoá đúng tín hiệu đó**. Kiểm được trong 1 ngày, 0 GPU (mục 4.1).
3. **Đòn bẩy rẻ nhất chưa thử: giải mã theo cặp + hiệu chuẩn cực trị theo độ dài** cho GHÉP (trục 4): xác suất trùng hợp hai đỉnh cách ≤ 5 s giảm ~√(T/(αW)) lần → ngưỡng mỗi biên hạ 4–5 β logit, hệ số theo ln T còn nửa. 0 GPU, đo được trên dữ liệu đang có, P4 tự làm trong cột điểm của mình hoặc đề xuất K7.
4. **Cho xoá, con đường duy nhất tài liệu cho thấy có kết quả thật là detector *chỉ biên* trên SSL đóng băng, nhãn nới ±4 khung, học bằng nối thật-thật tự tạo + Cross-Segment Mixing + RIR/codec online** (DKU hạng 1 ADD23; TDL; SAL). Khác hẳn công thức LoRA đã thất bại của P4 (fine-tune XLS-R, nhãn hẹp, ít RIR). Đáng thử một lần đúng cách (mục 4.4).
5. **Dữ liệu là đòn bẩy số 1 của cả ngành** (thêm partially-fake đa nguồn kéo OOD 44 → 11 %); với P4 nghĩa là **xoá kiểu thật** (xoá «ừm/à», thở, lặng — thao tác xoá phổ biến nhất ngoài đời) từ PodcastFillers (en, nhãn tay 85 k sự kiện) + bộ sinh bằng `auto-editor`/`sox splice`, và **ghép khác người cùng kênh** từ VietMed (MIT). Không có bộ nào có xoá người thật hay tiếng Việt → tự dựng là bắt buộc.
6. **Đóng hẳn theo tài liệu**: khử vang trước detector (luôn hại), ENF (điện thoại không có), lưới MDCT (AMR/Opus không phải MDCT), RT60-consistency cho xoá cùng phòng, trộn thô dữ liệu kênh vào verifier (kcombo đã chứng minh; tài liệu nói phải ràng buộc theo cặp), z-score theo bulk tệp.

---

## 1. Bài toán của P4 nhìn từ số đo (giải phẫu tổn thất)

| Vấn đề | Số đo nội bộ | Nguồn |
|---|---|---|
| Ghép | 7a vi **0,648** / en 0,828 (chỉ tiêu 0,80). Vi thấp vì: ghép **kỹ** 32–37 %, cùng bản ghi 48 % (khác bản ghi 59 %), ngưỡng vi bị VSS đẩy cao. IoU ghép 0,60 → **0,79** với G2 τ 0,15 (hysteresis). Req 10 ghép 0,47 / 0,68 (chỉ tiêu 0,78). | CONTEXT §12.4–12.5, §14.3, `ghep_thu_p4_fcombo.md` |
| Xoá | 7b vi **0,272** / en 0,390 (chỉ tiêu 0,65). Xoá kỹ 7 % / 20 %; xoá sát mép ≤ 0,55 s **0 %**; xoá dài > 3 tiếng 9 %. fuse1 đề cử phủ 68 % mốc xoá; thêm `nominate_z` phủ 83 % nhưng F1 ở ngân sách **giảm** (fz). Bỏ trộn p6 (`m1`) hạ vu oan VSS 30 → 12 nhưng 7b tụt. | `DINH_VI_fcombo_v_vbal.md`, §16.A–16.C |
| Vang | RT60 ≥ 0,3 s: ×0,00–0,14 **cả fuse1 lẫn verify**; nguyên nhân: fuse1 không còn đỉnh (max < 0,02). LoRA aug (p 0,6 / 0,25) vẫn 0 %. | §12.1, §14.5 |
| Kênh ứng dụng | xoá Zalo / gọi / VoLTE ×0,26–0,59; fuse1 chỉ đề cử 55 % mốc xoá, p6 tại đỉnh 0,69 → 0,27–0,36; WhatsApp / AMR-WB qua ×0,6. Học thêm dữ liệu kênh ở verifier (`kcombo`) **thua** mọi ô. | §14.2, §16.A–C |
| Tệp dài | vi: xoá AUC ≈ 0,5 (fuse1 lẫn verify), ghép AUC 0,74 nhưng điểm tại mối ≈ 0,4–0,6 × ngưỡng (hiệu chuẩn); en: verify ghép 71 % so fuse1 21 %; amilong (họp micro xa): xoá yếu cả hai. | §15.B |
| VSS | 33/37 tệp thật vi bị báo là VSS; P0: gốc ở điểm xoá FT-2 ≥ 0,999. Bỏ trộn p6 trong cột xoá hạ (c) 30 → 9–12. | §5.1, §16.C |

**Đã đóng ở P4** (không thử lại y nguyên): LoRA XLS-R tự học (4 biến thể), tăng cường vang/ồn ở kiểm chứng viên, HGB khung PCA64, stack khung, tự chuẩn hoá điểm theo tệp (vu oan 23 %), 35 đặc trưng tay thêm (Praat/WORLD/MDCT/ENF/lặng/giống người nói), học thêm 2 957 ca «giống người» (gcombo: lợi mô phỏng, hại sạch), học thêm 5 960 bản qua kênh (kcombo), đổi ứng viên / bỏ trộn cột xoá (6 biến thể).

---

## 2. Tài liệu nói gì về đúng những lỗ này

### 2.1 Vết nối là thứ mô hình học — và là thứ bị xoá đầu tiên
- **Negroni+ 2024** (ASVspoof-5 WS): mối nối trong PartialSpoof để lại rò phổ «vệt» ở **< 80 Hz** và > 7,9 kHz; một phép đo dynamic-range **không huấn luyện** cho EER 6,2 %; OLA ≥ 1 024 mẫu hoặc **HPF 100 Hz → AUC ~56 %**; detector CQT/spectrogram EER 0,6 → **43 %** khi test bị HPF. 
- **HQ-MPSD 2025**: crossfade 30 ms + RIR + MUSAN → mọi SOTA train PartialSpoof **tụt dưới ngẫu nhiên** (51–57 % EER).
- **SAL 2026 / Mao**: Grad-CAM — baseline chỉ «bắn» ở biên chuyển tiếp, bỏ nội dung; **Cross-Segment Mixing** (nối hai câu thật on-the-fly) + nhãn vị trí S/M/E giảm phụ thuộc này, OOD 42,6 → 35,5 %.
- **PartialEdit 2025**: «dấu cắt-dán khó phát hiện hơn dấu codec»; train PartialSpoof → test neural editing EER 23,7 %.

→ **Giả thuyết H0 cho P4:** fuse1 (FT-2 + TCN, học trên bộ sinh crossfade 0/5/20 ms, cắt tại khoảng lặng) và HGB 44 đặc trưng (sàn ồn 8 dải, gián đoạn mẫu, flux) phần lớn đang bắt **seam**. Nó giải thích cùng lúc: xoá kỹ (fade 20 ms) 7 %, kênh AMR-WB/Opus (HPF ~50–100 Hz + ACELP/SILK tái tổng hợp) làm p6 tụt còn ⅓, vang làm mượt seam → 0 %. Kiểm chứng rẻ: mục 4.1.

### 2.2 Xoá lời người thật: chưa ai làm được, và vì sao
- **Signals 2026** (TIMIT, copy/pitch/warp/**deletion**): deletion yếu nhất, «thiếu dấu vết âm học mạnh»; cắt-dán tay và xoá lặng là «việc tương lai».
- **Müller+ Interspeech 2024** (21 kiểu sửa, 8 ngôn ngữ): Concatenation/Trimming của tệp thật — **chỉ SSL (wav2vec2) bắt được** (F1 92,8 % với cửa 4 s; LCNN/RawNet2 ≤ 16 %), và tụt mạnh khi cửa 0,35 s. Đúng chỗ P4 yếu: cửa ngắn + mối kỹ.
- **Moussa+ 2022–24** (ghép thật, pointer-net 7 M, có MP3/AMR-NB): ca **cùng phòng / khan âm chỉ 17–21 %** ≈ ngẫu nhiên — tức khi hai mảnh cùng kênh/cùng phòng (chính là *xoá*), đặc trưng phổ không còn gì.
- **Survey He+ 2025 §VI**: hạn chế mở = «truth-for-truth», biên bị làm mượt, tệp dài, thiếu bằng chứng vật lý.

→ **Tri thức tổng hợp của P4 — tín hiệu còn lại sau một vết xoá «sạch» (cắt ở khoảng lặng, crossfade, cùng bản ghi):**
1. *Bất liên tục vi mô của nền* (pha/mức sàn ồn ngay tại seam): bị crossfade ≥ 5 ms và mọi codec triệt gần hết — đây là thứ fuse1 đang bắt và mất.
2. *Liên tục ngôn điệu* (prosody): F0 reset so với đường xuống tự nhiên của câu, nhảy cường độ, nhịp nói, co-articulation (quỹ đạo formant) hai bên — **sống qua codec và vang**, nhưng chỉ khi mối rơi vào/giữa đoạn hữu thanh; mối ở lặng thì chỉ còn (3).
3. *Thống kê thời gian của khoảng dừng và hơi thở*: xoá «ừm», thở, lặng tạo chuỗi nói **quá dài không hít**, khoảng dừng **quá ngắn / quá đều** so với phân bố của chính người nói trong tệp. Tín hiệu toàn-tệp, cần tệp đủ dài (≥ 20–30 s) — hợp với tệp dài (chỗ đang AUC 0,5), vô ích với clip 3–10 s. **Chưa có bài nào dùng cho cắt** (trục 2 B6) → ô trống P4 có thể lấp.
4. *Mạch ngôn ngữ* (từ bị thiếu → câu cụt, cú pháp gãy): là **nội dung**, trái luật «nhãn theo dấu vết kỹ thuật» nếu dùng để chấm; chỉ nên dùng làm gợi ý cho người nghe (hồ sơ), không vào cột điểm.
5. *Bước nhảy quỹ đạo embedding SSL* (TRACE 2026, training-free: khoảng cách chord khung kề, PartialSpoof EER 8 %, OOD ngang supervised): là bản tổng quát của (1)+(2); P4 đã có `nominate_z`/`surprise` nhưng chỉ dùng làm đặc trưng/đề cử phụ; TRACE dùng **tầng khác** (XLS-R tầng 20, WavLM-L 18) và thống kê đạo hàm nhiều bậc trong cửa 500 ms.

### 2.3 Đề cử (nomination) là nút thắt dưới điều kiện — và cách người khác tránh ngưỡng tuyệt đối
- **Split and Conquer 2026**: ngưỡng **theo câu** bằng histogram (mép trên của bin thưa nhất) thay ngưỡng tuyệt đối → mAP 55 → 71 trên PartialSpoof. 0 GPU.
- **Luong+ 2025**: «EER ổn mà F1 sụp» là lỗi ngưỡng không chuyển miền (0,088 → 0,88) — đúng triệu chứng «AUC khung ok, F1 ở ngân sách thấp» của LoRA P4 và của fuse1 dưới kênh.
- **DKU ADD23 (hạng 1)**: detector *chỉ biên*, nhãn ±4 khung, học trên **nối hai câu thật** (strategy II); train nối thô → generalise nối tinh (15 %), **không ngược lại**; SSL đóng băng + ResNet-1D + Transformer/BiLSTM; VAE chỉ-genuine để chấm lại tệp 0 biên.
- **TDL 2023**: XLS-R-300M **đóng băng**, back-end 8,7 M, loss «khung t giống hàng xóm cùng lớp, khác lớp thì đẩy» — detector biên cạnh tranh mà không fine-tune SSL.
- **CFPRF 2024**: PRN 129 K tham số chấm lại proposal + hồi quy offset + Soft-NMS → mAP +6; **ActionFormer-style head** (Pindrop 2025): hồi quy offset start/end, không cần ngưỡng điểm.

### 2.4 Hiệu chuẩn theo độ dài & giải mã (trục 4 — toán cụ thể)
- Max của T khung ~ Gumbel; ngưỡng giữ vu oan α/tệp **bắt buộc** tăng ~β·ln(T/T₀) trên logit (đuôi mũ); lencal của P0 là bản thực nghiệm của luật này; phát hiện tụt trên tệp dài là **hệ quả tất yếu**, không phải lỗi. 
- Lối ra: (i) **cặp đỉnh cho ghép**: số cặp trùng hợp cách ≤ W ≈ ρ²TW → ngưỡng mỗi biên hạ √(T/(αW)) lần (T = 3 000, W = 250 → ×49) và hệ số theo ln T còn β/2 — **đòn bẩy lớn nhất cho ghép mà không học lại**; (ii) **p-value theo đuôi GPD của chính tệp** (DSPOT: trừ median trượt rồi POT, decluster, bỏ top-2 cụm) thay z-score bulk (đã nổ 23 %); (iii) chỉ chấm tại ứng viên (giảm T hữu hiệu); (iv) ngưỡng tham số (GEV/GPD) thay phân vị thực nghiệm 99,5 % (chỉ ~8 tệp quyết định ở n ≈ 1 600 → VSS một fold đẩy được).
- G2 τ 0,15 của P4 = **hysteresis / double-threshold** (Dinkel & Yu 2020) — có chỗ dựa; Ebbers 2023: hậu xử lý phải tune *tại* điểm vận hành 0,5 %.

### 2.5 Độ bền: điều gì thật sự có bằng chứng
- Vang: **khử vang trước detector luôn hại** (TL-SEJ 2024, kể cả joint); cái cứu là **aug RIR lớn, đa dạng, online** (hàng nghìn phòng; ít RIR → overfit) ở *tầng khung*; mô hình pretrained tụt mạnh hơn ở RT60 cao. **Không bài nào chứng minh định vị biên 20 ms phục hồi dưới vang**; sau vang chung chỉ còn cue liên tục (2.2 mục 2–5).
- Kênh app: **mô phỏng codec không đủ** (RealComm: aug 40 → 38,7 %, cuộc gọi thật → 22–35 %); codec hại hơn băng thông; thứ tự aug quan trọng (8k → RawBoost); **cặp (gốc, qua-codec) + consistency loss** (28,7 → 12,8 %) thay trộn thô; sụt chủ yếu từ **phía bona fide** trôi sang vùng giả (Seo 2026) → tái cân bằng mẫu bona fide-qua-codec; **phase perturbation** aug (codec chỉ giữ magnitude); LFCC bền vang hơn raw-waveform.
- Kênh app cho **định vị mối nối**: không bài nào đo AMR-WB/Opus/VoLTE — ô trống P4 đang đứng.

### 2.6 Dữ liệu & công cụ
- Không bộ công khai nào có **xoá lời người thật** hay **tiếng Việt**; ADD23 track 2 (zh) là bộ duy nhất có ghép thật-thật; LlamaPartialSpoof gắn nhãn *kiểu nối* (crossfade vs cut/paste); HQ-MPSD có lớp «transition» 30 ms.
- **PodcastFillers** (en, 145 h, **85 803 sự kiện ừm/à/thở có mốc tay**, audio CC, nhãn NC): nguyên liệu cho «xoá kiểu thật» và ghép khác người cùng kênh thu.
- **VietMed** (MIT): call-in nhiều người cùng chương trình → ghép **khác người** tiếng Việt (lỗ T4.1).
- Công cụ: `sox splice` (so khớp dạng sóng trong leeway = «cắt tại zero-crossing» của editor), `auto-editor` (Unlicense; xoá lặng chuẩn podcast), CrisperWhisper (filler timestamps, weights NC), PhoWhisper (Apache 2.0) + whisper-timestamped cho mốc từ vi.
- SSL: tầng **thấp/giữa** phân biệt hơn tầng cao (El Kheir 2025); TRACE: tầng tối ưu XLS-R **20**, WavLM-L 18; WavLM > XLS-R cho localization (BAM/BISL); DistilHuBERT 23,5 M nếu cần RTF. Lớp 12 PCA64 của hệ thống **chưa từng được so** với tầng khác cho biên.

---

## 3. Ma trận «ai làm được gì» (ràng buộc: P4 không sửa fuse1/K7, gói CPU RTF ≤ 0,06, hợp đồng H3)

| Hướng | P4 tự làm trong cột điểm | Đề xuất P0 (fuse1 / K7 / lencal) |
|---|---|---|
| Giải mã cặp + EVT theo T | ✅ xuất cột điểm đã hiệu chuẩn / p-value; `giai_ma_v2` thêm thống kê cặp để đo | K7 giải mã cặp cho ghép; lencal hệ số β·ln T có lý thuyết |
| Đề cử theo câu (histogram / TRACE / CPD) | ✅ bộ đề cử riêng, 0 GPU | fuse1 head offset (ActionFormer) |
| Detector chỉ biên, SSL đóng băng, nối thật-thật, CSM, RIR lớn | ✅ (GPU được phép) — là «bộ đề cử v2» của P4 | fuse1 học lại với cùng công thức (nhãn ±4 khung, CSM, RIR online, codec-aug đúng thứ tự, consistency pairs) |
| Dữ liệu xoá kiểu thật / ghép khác người | ✅ | đưa vào bộ chấm chung (T4.7 mở rộng) |
| Cue ngôn điệu / nhịp thở / khoảng dừng | ✅ đặc trưng verifier + cột toàn-tệp cho tệp dài | — |
| Kênh thật (ghi qua Zalo/VoLTE) | ✅ vài giờ thu nhỏ cho verifier | fuse1 fine-tune với dữ liệu kênh thật |
| Vang | ✗ (không có đề cử thì verifier bất lực) | **bắt buộc ở fuse1**: aug RIR lớn online |

---

## 4. Hướng đề xuất, xếp hạng (mỗi hướng: giả thuyết · cách đo · kỳ vọng · tiêu chí dừng · chi phí)

### 4.1 [0 GPU, ~1 ngày] **Kiểm H0 «mô hình bắt seam»** — làm TRƯỚC mọi thứ
- *Giả thuyết:* fuse1 + HGB dựa vào rò phổ tần thấp/cao và bất liên tục biên độ tại seam.
- *Đo:* (a) phép Negroni (dynamic-range dB trung bình < 60 Hz / > 7,9 kHz, Hann 4096) **không huấn luyện** trên natvi/naten gốc: nếu AUC phân biệt sửa/thật > 0,7 → bộ sinh để lộ vệt; (b) **ablation HPF 100 Hz bậc 8** và **OLA 1 024 mẫu** áp lên tệp *sau* khi sinh, chạy lại fuse1 (trích khung GPU đã có) → đo xoá/ghép ở ngân sách; (c) phân tích theo `fade_ms` 0/5/20 trong manifest: F1 theo fade.
- *Kỳ vọng:* nếu (b) làm fuse1 tụt như AMR-WB thì H0 đúng → mọi hướng «thêm dữ liệu kênh» ở verifier là vô ích (đã thấy), và lời khuyên cho P0 là **aug HPF/OLA/codec + CSM ở fuse1**; nếu không tụt, H0 sai → lỗ kênh app là ACELP/PLC, chuyển sang 4.4 với codec-aug đúng codec.
- *Dừng:* kết quả nào cũng có ích (chẩn đoán). Đây cũng là bằng chứng gửi P0 kèm đề xuất VSS.

### 4.2 [0 GPU, 1–2 ngày] **Giải mã cặp cho ghép + cột p-value theo T cho tệp dài** (trục 4 đề xuất 1–3)
- *Giả thuyết:* với ghép, ràng buộc hai biên cách 0,3–5 s + cột `doan_ghep` giữa hai biên hạ xác suất trùng hợp ~√(T/(αW)); với tệp dài, p-value theo đuôi GPD của chính tệp (trừ median trượt, decluster, bỏ top-2) giữ vu oan phẳng mà không nổ như z-score.
- *Đo:* (a) ước β (GEV với μ(T) = μ₀ + β ln T) và θ (Ferro–Segers) trên tệp thật natvi/naten + dev dài; kiểm luật ln T bằng số tệp dài thật vượt ngưỡng dự báo so với α·n; (b) thống kê cặp max_{15≤j−i≤250} min(sᵢ,sⱼ) (+λ·mean doan_ghep) → ngưỡng 99,5 % trên tệp thật → 7a / Req 10 / vu oan trên natvi/naten + dev dài, 3 dòng; (c) cột p-value cho tệp > 30 s → lặp `do_tach_dai`.
- *Kỳ vọng:* en ghép tăng rõ (AUC 0,92 đang bị hiệu chuẩn kìm), vi +10–15 điểm ghép trên dev dài; xoá **không** hưởng. Hệ số theo ln T còn ~β/2 là dự báo kiểm được.
- *Dừng:* vu oan (a)/(b) tăng hoặc 7a vi giảm → bỏ. Nếu đạt → đề xuất P0 đổi K7 (cột ghép giải mã cặp) + lencal có lý thuyết; P4 có thể tự xuất cột ghép «đã cặp hoá» trong hợp đồng H3.

### 4.3 [0 GPU, 1 ngày] **Đề cử theo câu không ngưỡng tuyệt đối** (Split&Conquer histogram, TRACE tầng 20, `ruptures` KernelCPD) — **kèm bài học fz**
- *Giả thuyết:* fuse1 dưới kênh/vang vẫn còn **thứ hạng** đúng (AUC) nhưng mất **mức** (max < 0,02) → lấy top-K đỉnh *tương đối* trong câu lấy lại đề cử.
- *Bài học đã có:* `fz` (thêm `nominate_z`) nâng phủ 68 → 83 % nhưng F1 ở ngân sách **giảm** → thêm ứng viên mà verifier không tách được = thêm vu oan. Vậy 4.3 chỉ có giá trị khi đo **phủ đề cử + độ tách tại ứng viên** trên **bộ điều kiện** (kênh, vang), không phải trên sạch; và phải đi cùng 4.4/4.5.
- *Đo:* phủ mốc xoá/ghép và AUC tại ứng viên trên `p4_dieukien`, `p4_dieukien_kenh` theo từng bộ đề cử; so TRACE tầng 20 vs lớp 12 PCA64 hiện có (cần trích thêm tầng — GPU vài phút/bộ).
- *Dừng:* nếu dưới vang không bộ đề cử nào phủ > 40 % mốc → vang là việc của fuse1, đóng ở P4.

### 4.4 [GPU, 2–3 ngày] **Bộ đề cử v2 của P4: detector *chỉ biên* trên XLS-R đóng băng** (công thức DKU/TDL/SAL — khác hẳn LoRA đã thất bại)
- *Công thức:* XLS-R đóng băng (thử tầng 12 vs 20, hoặc weighted-sum vài tầng) → ResNet-1D + BiLSTM/Transformer nhỏ (≤ 10 M, CPU được) → 1 cột «biên» 20 ms; **nhãn ±4 khung**; dữ liệu học = nối **thật-thật** tự tạo (xoá/ghép của bộ sinh **+ Cross-Segment Mixing** nối hai câu thật ngẫu nhiên, p 0,2–0,5) + **tăng cường online**: RIR lớn (FRA-RIR / pyroomacoustics hàng nghìn phòng, RT60 0,2–1,0), MUSAN, codec đúng thứ tự (8k → RawBoost), phase perturbation, HPF/OLA ngẫu nhiên (để không học seam); checkpoint TB top-5; loss BCE biên + contrastive cosine kiểu TDL (tùy chọn).
- *Vì sao không phải «LoRA lần 5»:* LoRA cũ fine-tune XLS-R (dễ học seam, overfit RIR ít), nhãn hẹp, pos_weight, không CSM, không HPF-aug, không codec-aug; tài liệu nói chính các điểm này quyết định.
- *Đo:* AUC khung biên và **F1 ở ngân sách** trên natvi/naten (OOF theo fold) so fuse1 cột xoá (vi 0,789); phủ đề cử + T4.5 (vang, kênh) + dev dài; rồi làm bộ đề cử cho verifier (hợp với fuse1 bằng OR / max).
- *Dừng:* không vượt fuse1 cột xoá ở AUC khung **và** không bền hơn dưới vang/kênh sau 2 cấu hình → đóng, chuyển toàn bộ sang đề xuất P0.

### 4.5 [CPU, 2–3 ngày] **Dữ liệu xoá kiểu thật + ghép khác người** (trục 5 việc 1–2, 5)
- Bộ sinh «xoá kiểu thật» bằng công cụ mở: um-removal (danh sách «ừm/à/ờ» khớp transcript vi; CrisperWhisper cho en), breath removal/reduction (−12 dB + room tone), silence trim (`auto-editor --margin 0.2s`), nối bằng `sox splice -h/-q` (so khớp dạng sóng), lưu EDL → nhãn 20 ms. Nguồn: tệp thật natvi/naten có transcript + 112 đoạn dài vi tự cào + hosts_long_en; **PodcastFillers** (en, nhãn tay) làm bộ **chấm** (NC → nội bộ).
- Ghép **khác người cùng kênh** từ VietMed (MIT) → lấp trục T4.1 «khác người».
- Chạy phép Negroni trên **bộ sinh của nhóm** (4.1a) trước khi học để không tiếp tục học seam.
- *Đo:* tầng «xoá kiểu thật» là **bậc khó mới** trong T4.5/T4.7; học thêm chỉ khi 4.1 cho thấy bộ sinh cũ lộ artefact.

### 4.6 [CPU, 1–2 ngày] **Đặc trưng verifier cho xoá «sạch»** (kỳ vọng vừa; 35 đặc trưng cũ đã thất bại nên chỉ thêm thứ có cơ chế rõ)
- Liên tục ngôn điệu *cục bộ* (±20–50 ms quanh ứng viên, khác Praat toàn cục đã thử): F0 reset so với declination dự đoán của câu, đạo hàm quỹ đạo formant (Miao 2009), nhảy cường độ chuẩn hoá theo khung lời.
- **Thống kê khoảng dừng & hơi thở toàn tệp** cho tệp dài: độ dài chuỗi nói liên tục không hít (detector thở CNN nhỏ hoặc proxy năng lượng dải 500–2 000 Hz), phân bố độ dài khoảng dừng (lặng quá ngắn/quá đều sau xoá). Cột **cấp tệp**, không phải cấp khung — có thể vào hồ sơ (`signs.py`) kể cả khi không vào điểm khung.
- Negroni dynamic-range cục bộ (< 60 Hz, > 7,9 kHz) — chỉ còn tác dụng với tệp thô/MP3/Opus; LFCC trái/phải (bền vang hơn); chữ ký kênh Zhao (chỉ cho ghép khác nguồn).
- *Dừng:* không tăng 7b (b) → bỏ, như 35 đặc trưng.

### 4.7 [thu dữ liệu, 0,5 ngày + điện thoại thật] **Kênh thật nhỏ**: ghi 1–2 h tệp thật + sửa qua Zalo/WhatsApp/VoLTE thật (phát loa–ghi hoặc gọi vòng) → bộ chấm kênh thật cho verifier và bằng chứng cho P0 (RealComm: mô phỏng không đủ). Cần Long/P2 phối hợp thiết bị.

### Không làm (đóng theo tài liệu + số nội bộ)
Khử vang (WPE/DNN) trước detector · ENF · lưới MDCT · RT60-consistency cho xoá · trộn thô dữ liệu kênh vào verifier · z-score theo bulk tệp · LLM/nội dung để chấm (vi phạm luật nhãn kỹ thuật, RTF) · fine-tune XLS-R kiểu LoRA như cũ.

---

## 5. Kế hoạch đề nghị (chờ Long duyệt; không chạy khi chưa duyệt)

| Thứ tự | Việc | GPU | Công | Quyết định sau |
|---|---|---|---|---|
| 1 | 4.1 kiểm H0 (Negroni + HPF/OLA ablation + F1 theo fade) | trích lại ~15 k tệp (có GPU: ~30 phút) | 1 ngày | định hình 4.4 và thư cho P0 |
| 2 | 4.2 giải mã cặp + EVT (β, θ, p-value) | 0 | 1–2 ngày | đề xuất K7/lencal; cột ghép mới |
| 3 | 4.3 đề cử theo câu + so tầng 20 vs 12 | vài phút | 1 ngày | vang ở P4 hay P0 |
| 4 | 4.5 dữ liệu xoá kiểu thật + VietMed khác người | 0 | 2–3 ngày | bậc khó mới cho T4.5/T4.7 |
| 5 | 4.4 bộ đề cử v2 (chỉ biên, SSL đóng băng) | 1–2 GPU × vài giờ | 2–3 ngày | verify_v2 hay đóng |
| 6 | 4.6 đặc trưng verifier xoá sạch + cột nhịp thở/khoảng dừng | 0 | 1–2 ngày | vào gói / `signs.py` |
| 7 | 4.7 kênh thật | 0 | cần thiết bị | bằng chứng P0 |

Mọi bước đo cùng thước: OOF 5 fold theo người, ngansach3, 3 dòng; biến thể chọn trên dev (`p4_dieukien*`, dev dài), không chạm `longvi/longen`.

---

## 6. Điều cần nói với P0 (có bằng chứng tài liệu)

1. **7b ≥ 0,65 cho xoá kỹ ở 0,5 %/kênh có lẽ không đạt được với kỹ thuật hiện có của ngành**: không benchmark nào chấm xoá người thật; ghép thật-thật trong miền tốt nhất F1 đoạn 0,61–0,74 (ADD23); deletion được bài duy nhất nghiên cứu kết luận «yếu nhất». Đề nghị **báo 7b theo mức** (thường / kỹ / vụng) và theo kênh, đặt chỉ tiêu riêng cho «xoá kỹ».
2. **Vang là việc của fuse1**: aug RIR lớn, đa dạng, online ở tầng khung; khử vang trước detector luôn hại; verifier không cứu được khi không có đề cử.
3. **fuse1 nên học lại theo công thức chống-seam**: nhãn ±4 khung, Cross-Segment Mixing, HPF/OLA ngẫu nhiên, codec-aug đúng codec và đúng thứ tự (8k → RawBoost), phase perturbation, cặp gốc↔codec + consistency, head offset start/end; kiểm bằng phép Negroni trước/sau.
4. **K7**: giải mã cặp cho ghép (toán √(T/(αW))) và lencal hệ số β·ln T với β, θ ước từ dữ liệu; hậu xử lý tune tại 0,5 %.
5. **VSS**: bỏ trộn p6 ở cột xoá hạ vu oan VSS 30 → 9–12 (bằng chứng (c) tụt mà (b) không đổi) → gốc nằm ở điểm xoá FT-2 trên VSS, khớp chẩn đoán của P0; đề xuất ngưỡng tham số (GEV/GPD) theo nguồn thay phân vị thực nghiệm.
6. **Dữ liệu chung**: không có bộ công khai nào cho xoá người thật / tiếng Việt → nhóm phải tự dựng «xoá kiểu thật» (ừm/thở/lặng) và ghép khác người (VietMed MIT); PodcastFillers (en) là bộ chấm có nhãn tay duy nhất gần bài này.

---

## 7. Danh mục nguồn chính (chi tiết + link trong `nghien_cuu_2510/`)
PartialSpoof (TASLP 2023) · ADD 2023 overview & DKU hạng 1 (2308.10281) · Waveform Boundary Detection (ICASSP 2023) · TDL (2309.03036, code) · BAM (Interspeech 2024, code) · CFPRF (ACM MM 2024, code) · SAL (2601.21925, code) · BISL (2609.25822) · TDAM (2507.15101) · Split and Conquer (2604.02913, code) · TRACE (2604.01083) · LlamaPartialSpoof · PartialEdit · HQ-MPSD · LENS-DF · SPADE · AiEdit · Survey He+ (2506.14396) · Luong+ metrics (2507.03468, code) · Negroni+ (2408.13784) · Moussa+ (2207.14682, 2307.05641, mã FAU) · Zhao+ 2014 (1411.7084) · Leonzio+ TIFS 2023 · Müller+ (2402.06304) · Signals 7(3):42 2026 · Ali+ laundering (2408.14712, code) · TL-SEJ (2407.20111) · Zang+ phase perturbation (2306.03389) · Abdullah+ consistency (2610.07216) · RealComm (2610.27459) · ADD-C/MGAA (2504.12423) · Klein+ Odyssey 2026 · El Kheir layer-wise (2502.03559, code) · SPOT/DSPOT (KDD 2017) · Ferro–Segers 2003 · Scheirer W-score (TPAMI 2011) · QMF/Ferrer (2102.01760) · Dinkel & Yu hysteresis (1904.03841) · Ebbers 2023 (2306.15440) · BMN (1907.09702) · PodcastFillers (Zenodo 7121457) · VietMed (HF) · auto-editor · sox splice · CrisperWhisper · PhoWhisper.

---

## 8. [#2 · 25/10 12:36] Kết quả kiểm 7 hướng (Long duyệt 25/10; chi tiết + bảng: `CONTEXT.md` §19.A–19.Z)

| Hướng (§4) | Kết quả | Kết luận |
|---|---|---|
| 4.1 H0 «bắt vết nối» | phát hiện giảm đơn điệu theo độ dài fade (vi xoá 26 → 20 → 13 %); **HPF 100 / 200 Hz không hại** (×0,85–1,04) — khác Negroni; dải 300–3 400 Hz hại ×0,4–0,5 | H0 đúng, cơ chế là **bất liên tục băng rộng tại seam** (nhiều ở > 3,4 kHz), không phải rò < 100 Hz |
| 4.2 Giải mã cặp + EVT | cặp làm bắt ghép **giảm** 16 điểm (IoU tăng); β ≈ 1,5–2,3 / ln T; khống chế vu oan đúng trên tệp dài → ghép 5–37 %, xoá ≈ 0 | **bác** cặp; EVT xác nhận lencal và giới hạn tệp dài |
| 4.3 Đề cử tương đối + tầng SSL | còn thứ hạng dưới vang nhưng không tách được tệp; TRACE mọi tầng yếu xa fuse1 | **đóng** |
| 4.4 Detector chỉ biên (L12 đóng băng, ±4 khung, RIR ~500 phòng, kênh, lọc, nối hai tệp thật) | riêng yếu hơn fuse1; tăng cường không cho độ bền; trộn fuse1 nâng nền (b) 7a +0,057; H1 trên nền đó ghép +0,035 nhưng vu oan tăng | **không thay verify_v1**; độ bền cần học ở tầng SSL |
| 4.5 Dữ liệu chấm mới | **xoá nối khớp dạng sóng 0–7 %**; ghép 11–30 %; khác người en 42–56 % | bộ sinh nhóm dễ hơn sửa thật → số OOF lạc quan |
| 4.6 Ngôn điệu / nhịp nói | kém mọi ô | **đóng** |
| 4.7 Kênh thật | — | cần thiết bị |

**Điều tài liệu dự báo đúng:** xoá lời người thật gần như không để lại dấu khi nối «sạch» (Signals 2026, Moussa) — đo được 0–7 %. **Điều tài liệu dự báo sai cho ta:** rò phổ tần thấp (Negroni) không phải cơ chế; tăng cường + Cross-Segment Mixing (SAL/DKU) không cho độ bền khi biểu diễn SSL đóng băng; giải mã cặp (lý thuyết Poisson) thua vì nhiều mối ghép chỉ có một biên đủ mạnh.

**[#3 · 25/10 15:21] Hướng (b) — học trên dữ liệu «nối khớp dạng sóng» (CONTEXT §20):** H1 + 4 361 ca nối khớp: ghép sạch vi 7a 0,644 → 0,561 (dòng b), xoá nối khớp không lên (7 % / 3 %); detector biên + nối khớp: ghép vi 7a 0,49 → 0,20. → Mối nối khớp **không học được** với biểu diễn hiện có; đưa vào làm mẫu dương như thêm nhãn nhiễu. **Đóng.**
