# h06 — Kênh điện thoại / ứng dụng biến đổi khoảng lặng thế nào (DTX, comfort noise, WebRTC NS / AGC); dấu hiệu nào còn sống

07/11/2026 · lane P4 · agent nghiên cứu (chỉ CPU, không học mô hình). Số thăm dò ở §4 là **thăm dò**, không phải số chính thức. Mã + bảng thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h06_kenh_dtx/` (`probe.py`, `strat.py`, `calib.py`, `filelevel.py`, các bảng `*.md`).

**Kết luận một dòng:** **thấp**. Nhánh DTX / comfort noise **đóng**: trong clip 3–28 s, DTX gần như không bật (0–2,5 % khung là SID / NO_DATA, 0 / 69 mối xoá rơi vào vùng DTX) nên nó không xoá dấu vết, cũng không để lại dấu vết mới. Tác nhân chính của lỗ T4.5 là **WebRTC NS**. Ở mức tín hiệu, NS **không** xoá gai cao tần tại seam, nhưng nó làm hỏng **thứ hạng** của mô hình (AUC xoá en 0,82 → 0,63–0,68). Đặt ngưỡng riêng cho từng kênh không cứu được. Chưa tìm ra dấu hiệu nào vừa bền với kênh vừa đủ mạnh ở ngân sách 0,5 %.

---

## 1. Ý tưởng
Kênh ứng dụng đều xử lý khoảng lặng trước khi mã hoá: WebRTC NS ép nền về mức sàn, AGC kéo mức, còn DTX / CNG thay khoảng lặng bằng nhiễu tổng hợp. Người sửa tay lại cắt đúng ở khoảng lặng. Giả thuyết: (a) kênh **xoá** dấu vết ở khoảng lặng, mà P4 cần biết đó là bước nào; (b) chính các bước xử lý có trạng thái này (bộ ước lượng nhiễu của NS, hangover của DTX, lưới SID) có thể để lại **dấu hiệu mới bền với kênh** tại mối nối, ví dụ một cú click ở seam làm VAD bật một khung speech lẻ giữa vùng CN.

## 2. Cơ chế (vì sao có thể bắt cái verify_v1 bỏ sót) và kết quả kiểm
- Ba kênh hụt chỉ tiêu (`app_zalo_tin_nhan`, `app_goi_ghi_lai`, `app_volte_ghi_cuoc_goi`) **đều có bước WebRTC NS**. Hai kênh qua chỉ tiêu (`app_whatsapp_telegram`, `amrwb_12`) **không có NS** (`v6/phone/channels.py`). Ta có một cặp ghép đôi tự nhiên: `amrwb_12` → `app_volte` chỉ thêm NS k12dB và AAC 128 (gần trong suốt). Qua cặp này, xoá vi giảm 14 → 8 / 120 (×0,82 → ×0,47), xoá en 19 → 13 / 119 (×0,61 → ×0,42), thay vi 45 → 35 (`DIEU_KIEN_verify_v1_kenh.md`). Suy ra: **NS là thủ phạm chính**. Đây là suy luận từ số có sẵn; AAC 128 chưa được tách riêng.
- Mô phỏng kênh của nhóm **không bật DTX**: `libvo_amrwbenc -dtx` mặc định 0, còn libopus trong ffmpeg 7.0.2 không lộ tuỳ chọn DTX. Ngoài đời VoLTE thường chạy DTX, nên trước khi đo tôi nghi đây là một lỗ của bộ đo. Thăm dò cho thấy lỗ đó **không quan trọng** với clip trong bộ (§4.B).
- Vì sao NS không xoá gai seam mà mô hình vẫn hỏng (giải thích, có một phần bằng chứng): WebRTC NS là một mặt nạ Wiener có sàn `minimum_attenuating_gain` (0,25 với k12dB, 0,125 với k18dB). Nó nén nhiễu **dừng**, còn transient không dừng (click ở seam) thì phần lớn đi qua. Hệ quả là nền xung quanh bị đổi: sàn bị nén cỡ 12–18 dB, có musical noise, có chuyển trạng thái mở / đóng ở đầu và cuối lời. Mô hình học trên nền chưa qua NS nên mất thứ hạng, và mô hình cũng **báo vu oan nhiều hơn** trên tệp thật qua NS: ở en, FPR theo ngưỡng gốc tăng 5 → 12–14 % (§4.C).

## 3. Bằng chứng (tài liệu + mã)
| nguồn | năm | kết quả chính | liên quan |
|---|---|---|---|
| RTCFake, [arXiv 2604.23742](https://arxiv.org/abs/2604.23742), ACL Findings 2026; dữ liệu [HF JunXueTech/RTCFake](https://huggingface.co/datasets/JunXueTech/RTCFake) (giấy phép chưa ghi) | 2026 | 7 nền tảng RTC (Zoom, QQ, WeChat, DingTalk, Lark, VooV, Telegram), ~600 h, en + zh, mỗi clip có cặp offline ↔ online. Mô hình học offline: EER 5,42 % offline → **13,79 %** online. PCL (nhất quán theo âm vị) đạt TB 5,81 %. Tác giả nói NS / AGC «xoá hoặc làm méo vết giả» nhưng **không có ablation NS** | chỉ cấp câu, **không định vị**, không nói DTX; mới so với đợt 25/10 |
| RealComm (2610.27459), ADD-C / MGAA (2504.12423; [2508.01467](https://arxiv.org/abs/2508.01467)) | 2025–26 | (đã có ở 25/10) cuộc gọi thật kéo EER lên 22–35 %; 6 codec × 5 mức mất gói | cấp câu |
| ASVspoof 5, [arXiv 2408.08739](https://arxiv.org/pdf/2408.08739) | 2024 | 11 điều kiện codec; khó nhất là Encodec (+MP3) và băng hẹp 8 kHz (Opus / Speex 8k); **không có DTX / NS** | cấp câu |
| Zhang+ «Impact of Silence on Speech Anti-Spoofing», [arXiv 2309.11827](https://arxiv.org/pdf/2309.11827) | 2023 | tỷ lệ và nội dung khoảng lặng là lối tắt; cắt lặng bằng VAD làm CM sụp; đề xuất che lặng lúc học | cho thấy dấu hiệu nằm trong khoảng lặng rất dễ vỡ, mà NS / DTX viết lại chính khoảng lặng |
| WebRTC NS, [`suppression_params.cc`](https://webrtc.googlesource.com/src/+/HEAD/modules/audio_processing/ns/suppression_params.cc) (BSD) | mã | k6/12/18/21 dB, sàn gain 0,5 / 0,25 / 0,125 / 0,09 | `ns_level` 1 / 2 của `channels.py` ≈ k12 / k18 dB (suy theo enum) |
| 3GPP TS 26.193 / 26.192 (AMR-WB SCR / CN), [tóm tắt](https://itecspec.com/3gpp/26.193/s/contents) | chuẩn | trong khoảng ngừng gửi SID khoảng 160 ms một lần; SID đầu tiên sau cụm lời khởi động CNG ở phía thu | chỉ khoảng ngừng **dài** bị thay |
| RFC 7874 (WebRTC audio); WebRTC [`opus_unittest.cc`](https://webrtc.googlesource.com/src/webrtc/+/master%5E/modules/audio_coding/codecs/opus/opus_unittest.cc) | 2016 / mã | DTX / CN là **tuỳ chọn** với bên gửi; Opus DTX gửi gói 1 byte, tối đa 400 ms một gói, bộ giải mã phát CNG | WebRTC mặc định không ép DTX |
| Pan, Zhang, Lyu ICASSP 2012 ([pdf](https://cse.buffalo.edu/~siweilyu/papers/icassp12.pdf)): phát hiện ghép bằng mức nhiễu cục bộ; Moussa+ ([2207.14682](https://arxiv.org/abs/2207.14682v4)) có AMR-NB; Mittag & Möller Interspeech 2018 (phát hiện PLC); bằng sáng chế Pindrop «call provenance» | 2012–24 | dấu hiệu dựa vào nền nhiễu là thứ NS tấn công trực tiếp. Theo tìm kiếm của tôi, **không bài nào đo định vị ghép / xoá dưới NS hay DTX** | ô trống của ngành, giống kết luận 25/10 |

## 4. Thăm dò (CPU, OMP 2, tổng ≈ 6 phút; chỉ đọc dữ liệu)
**Dữ liệu:** 140 tệp nguồn natvi / naten của `p4_dieukien_kenh` (35 tệp mỗi ô {vi, en} × {xoá, `nguyen_ban`}, seed 0, bỏ lockbox): 69 mối xoá thật và 316 «chỗ ngừng tự nhiên» trên tệp thật (cực tiểu năng lượng, hai phía có lời). Mỗi tệp có 10 biến thể. Năm biến thể là kênh có sẵn trong `p4_dieukien_kenh`. Năm biến thể tôi tự sinh bằng chính `v6.phone.channels`: `ns1` = NS k12, `ns2_agc` = NS k18 + AGC, `aac32`, `amrwb_dtx` = AMR-WB 12,65 bật `-dtx 1` rồi giải mã bằng `libopencore_amrwb`, và `goc`.
**Dấu hiệu tay:** gai năng lượng 3,4–7 kHz tại mối nối (±30 ms) so với ±40 ms hai bên; flux phổ dương; bước nhảy sàn nhiễu P10 giữa hai phía.

**A. AUC «mối xoá so với chỗ ngừng thật», ghép đôi cùng vị trí qua các biến thể** (`report.md`):
| biến thể | vi gai HF | en gai HF | vi flux | en flux | bước sàn vi / en |
|---|---|---|---|---|---|
| goc | 0,72 | 0,78 | 0,52 | 0,61 | 0,39 / 0,50 |
| ns1 | **0,77** | **0,81** | 0,58 | 0,65 | 0,41 / 0,52 |
| ns2_agc | 0,76 | 0,80 | 0,58 | 0,62 | 0,43 / 0,51 |
| aac32 | 0,68 | 0,74 | 0,47 | 0,56 | 0,39 / 0,50 |
| amrwb_12 / amrwb_dtx | 0,73 / 0,73 | 0,79 / 0,79 | 0,50 / 0,48 | 0,61 / 0,61 | ≈ 0,40 / 0,50 |
| volte / gọi ghi lại / zalo | 0,79 / 0,78 / 0,70 | 0,83 / 0,79 / 0,74 | 0,51–0,56 | 0,57–0,67 | ≈ 0,42 / 0,51 |

Đọc: ở mức tín hiệu, gai seam **sống** qua NS, AGC và AMR-WB (NS còn làm nó nổi hơn: +0,03–0,05), và chỉ giảm nhẹ với AAC 32 (−0,04). Bước sàn ≈ 0,5 ở mọi biến thể, đúng kỳ vọng với xoá trong cùng bản ghi. **Nhưng** ở cấp tệp, gai HF tay bắt **0 / 70** mối xoá tại ngưỡng P95 max tệp thật, ở mọi kênh (`filelevel.md`): tệp thật có nhiều gai tự nhiên (âm tắc, âm xát) hơn. Dấu hiệu này sống qua kênh nhưng **không dùng được làm detector**.

**B. DTX AMR-WB 12,65 (đọc trực tiếp loại khung trong bitstream .amr):** tỷ lệ khung SID / NO_DATA mỗi tệp là 0–2,5 % (20 tệp). Đối chứng tổng hợp (2 s ồn −40 dBFS + 2 s lặng) cho 72 %, tức DTX có chạy. Mối xoá có khung speech trong ±20 ms: 69 / 69. Chỗ ngừng thật: 97–100 %. Mối xoá nằm trong vùng DTX (> 50 % khung trong ±200 ms là SID): **0 / 69**. Lý do: khoảng ngừng giữa các từ (100–300 ms) nằm gọn trong hangover của VAD, nên CNG không bao giờ thay chúng. Hệ quả: DTX **không làm hỏng** seam, và cũng **không** có cơ hội để lại dấu «khung speech lẻ giữa vùng CN».

**C. Điểm cache verify_v1 (`fcombo`) / fuse1 cột xoá trên đủ `p4_dieukien_kenh`** (`calib.md`). Dương = max trong ±0,5 s quanh mối; âm = max tệp thật cùng kênh; n ≈ 120 / 120 mỗi ô:
| verify_v1 | AUC vi | AUC en | en: FPR / TPR theo ngưỡng gốc | en: TPR với ngưỡng riêng kênh (FPR 5 %) |
|---|---|---|---|---|
| goc | 0,66 | 0,82 | 5 % / 60 % | 60 % |
| amrwb_12 | 0,59 | 0,72 | 7 % / 55 % | 50 % |
| whatsapp | 0,59 | 0,77 | 10 % / 53 % | 50 % |
| gọi ghi lại | 0,53 | 0,67 | 12 % / 41 % | 30 % |
| volte | 0,53 | 0,68 | 6 % / 42 % | 42 % |
| zalo | 0,54 | 0,63 | 14 % / 39 % | 25 % |

Đọc: thứ hạng hỏng thật. Ngưỡng riêng theo kênh **không** cứu được (zalo en 25 % so với 60 %), nên đây không chỉ là lệch thang điểm. Với en, ở các kênh có NS, tệp thật bị đẩy điểm lên (FPR 5 → 12–14 %), tức NS **tạo ra sự kiện giống seam trên tệp thật**. fuse1 cho cùng xu hướng (en 0,80 → 0,59–0,64).

**D. Tách theo vị trí mối** (`strat.md`, đủ 239 mối, phân loại bằng năng lượng tệp gốc < P95 − 30 dB). Chỉ 14 / 120 mối vi và 57 / 119 mối en nằm ở khoảng lặng. Ngay trên bản gốc, mối ở lặng đã khó: vi 0 %, en 19 % (mối trong lời en 32 %). Qua kênh có NS, cả hai nhóm đều tụt, xuống 4–9 % và 8–15 %. Bộ sinh của nhóm hiếm khi cắt ở lặng, nên số T4.5 hiện tại **chưa nói được** gì về kiểu sửa «cắt ở chỗ lặng như người» qua kênh. Tôi không đo kiểu này vì luật cấm dùng `p4_suatay_claude`.

Giới hạn: n nhỏ (69 mối ở A–B; chỉ 13 mối ở lặng trong mẫu A, vi chỉ 2), dấu hiệu tay yếu, ngưỡng cấp tệp ở D là P95 chứ không phải 99,5 %, và «bắt» ở `strat.md` chỉ xấp xỉ bộ giải mã chính thức (vi gốc 9 % so với 14 % trong báo cáo, en 26 % khớp).

## 5. Khớp lỗ nào của P4
`kenh_ung_dung` (T4.5: zalo ×0,26–0,47, gọi / volte ×0,42–0,59 ở cột xoá) — phần chẩn đoán. Không gỡ được lỗ nào ở mức chỉ tiêu.

## 6. Khác gì các hướng đã đóng
- `kcombo` (thêm dữ liệu kênh vào HGB) và các biến thể cột xoá đã đóng mà chưa biết **bước nào** của kênh gây hại. Ở đây tôi tách được từng bước: NS là thủ phạm, DTX vô can, AAC 32 hại nhẹ. Tôi cũng chỉ ra lỗi nằm ở **mô hình** (thứ hạng, vu oan do NS) chứ không phải mất thông tin ở seam. «Lưới MDCT cho AMR / Opus» và ENF không dính dáng.
- «Tự chuẩn hoá điểm theo nền tệp» và EVT / lencal đã đóng. Phép thử ngưỡng riêng theo kênh ở 4.C cũng âm, khớp với kết quả đó.

## 7. Cách thử trong khung P4 (nếu muốn đi tiếp; giá trị kỳ vọng thấp)
1. **(Chẩn đoán, rẻ) Thêm ô tách bước vào bộ đo kênh:** `ns1_only`, `ns2_agc_only`, `aac32_only`, `amrwb_dtx`, sinh bằng `v6.phone.channels` từ cùng nguồn `p4_dieukien_kenh` (≈ 4 × 239 xoá + 4 × 238 thật), trích khung XLS-R (GPU khoảng 5 phút), chấm verify_v1, báo T4.5. Mục đích: xác nhận ở mức mô hình rằng NS gây ×0,4–0,6 và DTX ×1,0, để gửi P0. Không chọn phương pháp trên bộ này.
2. **(Phương pháp, suy đoán) «Chuẩn hoá kênh bằng NS»:** cho mọi đầu vào qua WebRTC NS k18dB trước XLS-R, cả lúc học (natvi / naten H1) lẫn lúc chấm, để bản gốc và bản qua kênh NS cùng miền. Cơ sở là NS gần như luỹ đẳng (NS(NS(x)) ≈ NS(x)) và 4.A cho thấy gai seam sống qua NS. Khác «khử vang trước detector» (đã đóng) ở chỗ NS **chính là** toán tử của kênh, không phải một mạng DNN tạo hiện vật mới. Cổng trước, trên CPU: đo khoảng cách đặc trưng khoảng ngừng (phổ sàn, gai HF) giữa NS(goc) và NS(zalo) so với giữa goc và zalo; nếu không thu hẹp ≥ 50 % thì dừng. Nếu qua cổng: OOF 5 fold theo người nói, ngưỡng 0,5 % / kênh từ tệp thật **cũng đã qua NS**, đo cả 3 dòng (a), (b), (c) và T4.5. Dừng nếu 7a / 7b dòng (b) tụt quá nhiễu, hoặc xoá zalo / gọi / volte không đạt ≥ ×0,60. Rào chặn lớn: FT-2 (đề cử của fuse1) là mô hình của P0, học trên audio chưa qua NS. Nếu FT-2 không học lại thì đề cử vẫn lệch miền, nên P4 tự làm chỉ thử được phần TCN / HGB.
3. **(Bộ đo) Thứ tự «kênh → sửa»** (sửa bản ghi cuộc gọi rồi gửi Zalo) chưa có trong T4.5. Ca này nhiều khả năng *dễ* hơn, vì seam nằm trên audio đã giải mã và còn cắt ngang lưới khung 20 ms cùng sàn đã bị NS nén. Nên đo một lần để báo cáo; đây không phải lỗ chỉ tiêu.

## 8. Chi phí
Mục 7.1: khoảng 0,5 ngày + 5 phút GPU. Mục 7.2: cổng CPU mất 1 giờ; nếu qua cổng thì trích lại khung natvi / naten + kênh (≈ 14 k tệp, khoảng 30–40 phút GPU) + học H1 (CPU). RTF thêm của WebRTC NS ≈ 0,002 (C++), trong ngân sách 0,06.

## 9. Rủi ro
- 7.2 có thể làm tụt bản gốc (NS xoá thêm dấu vết ở mối nằm trong lặng; đã thấy dấu hiệu ngược chiều ở `aac32`). Một phép tương tự (khử vang trước detector) đã luôn hại. Đề cử FT-2 vẫn lệch miền.
- Kết luận «NS là thủ phạm» dựa trên một cặp ghép đôi (`amrwb_12` → `volte`) và n ≈ 120 / ô. Chưa tách được ảnh hưởng của AAC 128.
- Dấu hiệu tay ở §4 yếu: nó cho biết thông tin còn ở seam, nhưng không đo được việc XLS-R thấy gì.
- Ngoài đời, cuộc gọi có khoảng ngừng dài (lượt nghe) sẽ bị DTX / CNG thay hoàn toàn. Nếu xoá trọn một khoảng ngừng dài (xoá lặng, xoá «ừm» dài) thì seam nằm trong CN và **không thể khôi phục** từ audio. Nên ghi điều này vào giới hạn của hồ sơ (`signs.py` / thẻ mô hình) thay vì cố bắt.

## 10. Kết luận: **thấp**
- **DTX / comfort noise: đóng.** DTX không bật trong khoảng ngừng giữa từ (0 / 69 mối, 0–2,5 % khung), nên không xoá dấu vết, không để lại dấu hiệu mới; `amrwb_dtx` ≈ `amrwb_12` ở mọi dấu hiệu. Thêm DTX vào bộ đo sẽ không đổi số.
- **NS / AGC:** là nguyên nhân chính của lỗ T4.5 (suy luận ghép đôi). Ở mức tín hiệu, gai seam sống qua NS (AUC 0,72 → 0,77 vi, 0,78 → 0,81 en), nhưng mô hình mất thứ hạng (AUC xoá en 0,82 → 0,63–0,68) và bị vu oan thêm trên tệp thật qua NS. Ngưỡng riêng theo kênh không cứu được. Hướng duy nhất còn lại là chuẩn hoá đầu vào bằng NS (7.2): suy đoán, phụ thuộc việc FT-2 có học lại không (việc của P0), nên kỳ vọng thấp.
- Thông điệp gửi P0: lỗ kênh ứng dụng nằm ở **miền của mô hình dưới NS**, không phải ở codec hay DTX. Nếu fuse1 / FT-2 học lại thì tăng cường phải có WebRTC NS / AGC thật (`aec_audio_processing`), cùng cặp gốc ↔ NS + ràng buộc nhất quán (như đề xuất 25/10, nay biết cụ thể toán tử cần đưa vào).
