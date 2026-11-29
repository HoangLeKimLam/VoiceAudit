# h11 — Phần dư tái tạo / độ bất ngờ token của codec neural tại mối nối

07/11/2026 · agent h11 (workflow `p4-research-0711`) · thăm dò CPU 2 luồng, ~9 phút · **Kết luận: ĐÓNG** (xem mục cuối)

## Ý tưởng
Codec neural (EnCodec, DAC, SpeechTokenizer, Mimi) được huấn luyện để tái tạo tiếng nói tự nhiên. Có hai cách biến nó thành detector mối nối mà không cần nhãn:
1. **Phần dư tái tạo** r(t) = |log-mel(x) − log-mel(decode(encode(x)))| theo khung. Giả thuyết: đoạn «không tự nhiên» ở mối nối nằm ngoài phân bố mà codec học, nên tái tạo kém.
2. **Độ bất ngờ token** −log P(c_t | c_<t) dưới một LM trên token codec. Giả thuyết: mối nối làm chuỗi token khó đoán.
Phụ: phần dư lượng tử hoá trong không gian latent ‖z − Q_k(z)‖/‖z‖ và bước nhảy của nó Δq (rẻ, không phải giải mã).

## Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót) và vì sao trên thực tế không bắt được
- *Kỳ vọng:* tín hiệu này là «độ lệch khỏi tiếng nói tự nhiên» do một mô hình sinh đã học sẵn, không phải đặc trưng tay. Vì thế nó có thể sống sót khi crossfade đã xoá vết click băng rộng.
- *Phản biện cơ chế (suy luận của tôi, khớp với thăm dò):* codec được huấn luyện để tái tạo **mọi** âm thanh, kể cả nhạc, ồn và chuyển tiếp nhanh. Một mối nối khớp dạng sóng nối hai đoạn tiếng nói thật tại biên lặng/lời, và về cục bộ nó vẫn là một tín hiệu nằm trong phân bố. Phần dư tái tạo chủ yếu đo **độ phức tạp nội dung**: onset, âm xát, chuyển tiếp năng lượng. Đó chính là thứ nằm ở mọi biên VAD tự nhiên, nơi người sửa cắt. Codec xoá đúng phần khác biệt nhỏ mà ta cần, giống codec kênh (CONTEXT §5.4 / H0).
- LM token thật cho codec speech (Moshi 7B trên Mimi, VALL-E/USLM trên EnCodec/SpeechTokenizer) đắt hơn ngân sách RTF 0,06 hàng chục đến hàng trăm lần. LM nhỏ thì về bản chất là «độ bất ngờ dự báo khung», tức họ «bất ngờ Ridge» đã đóng, chỉ đổi biểu diễn.

## Bằng chứng (tài liệu + mã)
**Không tìm thấy bài nào dùng phần dư tái tạo hay perplexity token codec để định vị ghép / xoá lời người thật** (đã tìm 6 lượt, 2023–2026). Những gì có:
| Tài liệu | Năm | Kết quả chính | Liên quan P4 |
|---|---|---|---|
| CodecFake+ (Chen, Du, Wu… Hung-yi Lee) [arXiv 2501.08238](https://arxiv.org/html/2501.08238) · [mã](https://github.com/ResponsibleGenAI/CodecFake-Plus-Dataset) · [HF](https://huggingface.co/datasets/CodecFake/CodecFake_Plus_Dataset), CC BY 4.0 | 2025–26 | 31 codec / 21 họ; dùng **phổ phần dư** (gốc − tái tạo) để phân tích vết codec; CM học CoRS + ASVspoof5 EER 8,07–8,40 % trên CoSG | Phần dư dùng để nhận ra **âm thanh đã qua codec neural** (TTS/codec-LM), không dùng cho mối nối người thật |
| Codecfake (Wu, Xie…) [arXiv 2405.04880](https://arxiv.org/pdf/2405.04880), [2406.08112](https://arxiv.org/pdf/2406.08112) | 2024 | CM học dữ liệu codec giảm EER TB 41,4 % so với học vocoder | Cùng hướng: phát hiện tiếng nói *sinh*, ngoài phạm vi P4 |
| Moussa, Bergmann, Riess — Unmasking Neural Codecs, [Interspeech 2024](https://www.isca-archive.org/interspeech_2024/moussa24_interspeech.pdf) | 2024 | Codec neural (Lyra-V2, EnCodec, DAC) để lại đỉnh phổ tần cao → nhận diện / điểm danh codec; định vị thao tác chỉ được *trích* từ MP3 (stacked AE) | Chỉ có ích nếu đoạn dán từng qua codec neural; tệp P4 thì không |
| FP-NAC (Kim, Park, Koh, Lee) [arXiv 2609.39651](https://arxiv.org/abs/2609.39651) · [mã](https://github.com/kjungwoo03/FP-NAC) | 09/2026 | DAC / EnCodec bitrate thấp **chủ yếu làm hại phía bona fide** (tiếng thật bị báo giả); tinh chỉnh codec giảm EER tới 49,8 điểm so với DAC 0,5 kbps | Ngược hướng: tái tạo codec phá tín hiệu pháp y của tiếng thật, không làm lộ chỗ bất thường |
| PartialEdit [arXiv 2506.02958](https://arxiv.org/html/2506.02958v1), CC BY 4.0 | 2025 | Thiếu vùng thật đã qua codec trong tập học thì EER định vị ≈ 50 % (vết codec đánh lừa) | Phần dư codec là **nhiễu gây nhầm**, không phải tín hiệu |
| Fallacy of Global Token Perplexity (Hsu… Lee, Busso) [arXiv 2601.06329](https://arxiv.org/abs/2601.06329) | 01/2026 | Perplexity toàn cục trên token speech là thước đo tồi; đề xuất thước đo cục bộ, tương quan MOS tốt hơn. Không có thí nghiệm mối nối | Ý «đỉnh perplexity cục bộ» có trong tài liệu đánh giá SLM, chưa ai dùng cho pháp y |
| LLM-Codec (Chung, Chen, Lee) [arXiv 2604.17852](https://arxiv.org/abs/2604.17852), ACL Findings 2026 | 2026 | Codec tối ưu cho tái tạo cho token khó đoán với LM; thêm mục tiêu LM giúp SALMon 61,6 % (+12,1) | Token của codec tái tạo (EnCodec/DAC) vốn có perplexity cao, ồn nên mối nối khó nổi lên |
| AudioCodecBench [arXiv 2509.02349](https://arxiv.org/pdf/2509.02349); Ashihara+ [Interspeech 2025](https://www.isca-archive.org/interspeech_2025/ashihara25_interspeech.pdf) | 2025 | Perplexity theo codebook / theo tầng để so codec, phân loại miền | Không có số cho mối nối |
| TRACE [arXiv 2604.01083](https://arxiv.org/abs/2604.01083) | 2026 | Bước nhảy quỹ đạo embedding SSL, không huấn luyện; PartialSpoof EER 8,08 % | Gần nhất về «độ bất ngờ không cần nhãn» nhưng đã **đóng** ở P4 |
| Mã codec: EnCodec [2210.13438](https://arxiv.org/abs/2210.13438) (MIT theo repo), DAC [2306.06546](https://arxiv.org/abs/2306.06546) (MIT theo repo), SpeechTokenizer [2308.16692](https://arxiv.org/abs/2308.16692), Mimi/Moshi [2410.00037](https://arxiv.org/abs/2410.00037) (`kyutai/mimi` CC-BY-4.0); cả bốn có trong `transformers` 4.57 (`EncodecModel`, `DacModel`, `MimiModel`) | 2022–24 | — | Dùng được, tải ~460 MB |

Tóm lại: trong tài liệu, phần dư / token codec là **dấu vân tay của việc đi qua codec neural**. Đó là bài toán TTS / codec-LM, không phải mối nối giữa hai đoạn lời thật.

## Thăm dò (số thăm dò, không phải số chính thức)
- **Bộ:** `p4_xoakhop_mophong` (nối khớp dạng sóng = lỗ «nối khớp» của P4), lấy mẫu seed 0, mỗi kiểu 18 tệp. Ngân sách dừng ở **43 tệp sửa** (xoá 18, thay 18, chèn 7) cộng **43 tệp gốc** (`host_file`, `nguyen_ban` natvi / naten). Tổng 807 s âm thanh, **68 mối nối**.
- **Âm (hard negative):** **470 biên VAD** của tệp gốc. Đây là đúng hàm `mo_phong_tay.ranh_gioi` mà bộ sinh dùng để chọn chỗ cắt, tức chỗ ngừng tự nhiên cùng loại với chỗ người sửa cắt. Thêm phép so cặp «cùng thời điểm trên tệp gốc» (bên trái giống hệt).
- **Tín hiệu (EnCodec 24 kHz, 75 Hz):** `r2` = phần dư log-mel ở 1,5 kbps; `r2h` = phần dư đó trên dải > 3,4 kHz; `q2` / `q8` = phần dư lượng tử latent với 2 / 8 codebook; `dq` = |Δq2|; `sup` = bất ngờ bigram trên codebook 0 (LM học trên tệp gốc của người khác, làm mượt Dirichlet về unigram). Mốc so sánh: `flux` = flux log-mel dải cao (DSP thường, đã có trong 44 đặc trưng verify_v1); `f1` = fuse1 OOF (max cột ghép / xoá trong ±100 ms). Điểm vị trí là max trong ±40 ms.
- Mã: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h11_codec_neural/code/run.py`, `ana.py` và `boot.py`; số thô ở `out/ana.txt` và `out/boot.txt` cùng thư mục đó.

**A. AUC vị trí: mối nối so với biên VAD tệp thật** (CI 95 % bootstrap theo tệp)
| tín hiệu | tất cả (68 / 470) | xoá | thay + chèn | chuẩn hoá trong tệp |
|---|---|---|---|---|
| r2 phần dư 1,5 kbps | 0,602 [0,54–0,67] | 0,592 | 0,605 | 0,610 |
| r2h phần dư > 3,4 kHz | 0,549 | 0,556 | 0,546 | 0,538 |
| q2 / q8 latent | 0,590 / 0,583 | 0,537 / 0,530 | 0,609 / 0,603 | 0,587 / 0,598 |
| dq bước nhảy latent | 0,639 [0,59–0,69] | 0,608 | 0,650 | 0,633 |
| sup bigram token | 0,620 [0,55–0,69] | **0,487** | 0,668 | 0,593 |
| *flux dải cao (DSP)* | *0,665 [0,61–0,73]* | *0,592* | *0,692* | *0,666* |
| *fuse1* | ***0,859 [0,81–0,91]*** | *0,774* | *0,890* | — |

**B. Cặp cùng thời điểm (tệp sửa so với tệp gốc, bên trái giống hệt), P(sửa > gốc), n = 43:** r2 0,605 (xoá 0,50) · q2 0,605 (xoá 0,50) · sup 0,558 (xoá 0,44) · r2h 0,698 · flux 0,721 · fuse1 0,814.

**C. Có bù cho fuse1 không?** Spearman(codec, fuse1) trên mối nối từ +0,24 đến +0,44 (trừ r2 −0,05), tức codec phần lớn bắt **cùng** những mối fuse1 đã bắt. Ở nhóm mối nối fuse1 thấp (15/68, so với 346/470 âm thấp), AUC là 0,50–0,56, riêng dq 0,63 (n = 15, nằm trong nhiễu).

**D. Mức tệp (max cả tệp, tệp sửa so với tệp gốc, n = 43 / 43):** r2 **0,410** · r2h 0,447 · q2 0,486 · q8 0,474 · dq 0,509 · sup 0,534 · flux 0,555 · fuse1 0,745. Mọi tín hiệu codec ở mức ngẫu nhiên hoặc dưới. Đỉnh phần dư của một tệp do nội dung quyết định (âm xát, onset mạnh), không do mối nối, nên ở ngân sách vu oan 0,5 % thì bắt được ≈ 0.

**E. RTF:** EnCodec encode cộng một lần decode 1,5 kbps cho **RTF 0,55 với 2 luồng** (máy đang tải ~20/40 nhân). Mimi encode + decode 8 codebook RTF ≈ 0,38 (1 tệp, gồm khởi động). Encoder-only ước ~½ (chưa đo). Ước trên 4 nhân vẫn ~0,15–0,3, tức **gấp 3–5 lần ngân sách 0,06** cho toàn bộ phần thêm của P4, chưa tính LM token.

Đọc kết quả: tín hiệu codec có tồn tại nhưng yếu (0,59–0,64). Nó **thua flux DSP thường (0,665)**, vốn đã có trong verify_v1, và thua xa fuse1 (0,859). Với xoá, lỗ lớn nhất, bất ngờ token về mức ngẫu nhiên (0,49) và phần dư cặp 0,50. Giới hạn của thăm dò: một codec (EnCodec), một bitrate, LM bigram (không phải LM token thật), chèn chỉ có 7 tệp, chỉ bộ nối khớp. Không thử Mimi / DAC / SpeechTokenizer vì hết ngân sách CPU.

Quan sát phụ, ngoài hướng này: fuse1 xếp hạng mối nối khớp rất tốt ở mức vị trí (AUC 0,86 so với biên VAD), nhưng mức tệp chỉ 0,745 và bắt 0–26 % ở ngân sách 0,5 %. Lỗ nối khớp vì vậy nằm phần lớn ở **đỉnh nhiễu khác trong tệp và ngưỡng**, không phải ở việc thiếu tín hiệu tại mối. Đây là gợi ý cho h18 (tự tham chiếu trong tệp) / h01, không phải cho codec.

## Khớp lỗ nào của P4
Nhắm vào `noi_khop` (nối khớp dạng sóng) và `xoa_ky`; về lý thuyết còn `tep_dai` (không cần nhãn). Thăm dò cho thấy **không lấp được lỗ nào**: xoá ≈ 0,5–0,6, mức tệp ≈ 0,5. Với `kenh_ung_dung` và `vang`, tài liệu (FP-NAC, PartialEdit, ASVspoof5) cho thấy codec neural và kênh làm phần dư của tiếng thật tăng. Nghĩa là hướng này **làm nặng thêm** vu oan, không đỡ.

## Khác gì các hướng đã đóng
- «Độ bất ngờ Ridge trên khung XLS-R» (đóng): độ bất ngờ token là cùng cơ chế (dự báo khung kế tiếp từ ngữ cảnh), chỉ đổi biểu diễn sang token RVQ. Thăm dò cho thấy đổi biểu diễn không cứu được (sup 0,62, xoá 0,49).
- TRACE / đề cử tương đối (đóng): `dq` là bước nhảy quỹ đạo trên latent codec thay vì trên SSL. Nó tốt nhất trong nhóm codec (0,64) nhưng vẫn dưới flux.
- Phần dư tái tạo là cơ chế *mới* duy nhất (mô hình sinh làm mốc «tự nhiên»). Nó đo độ phức tạp nội dung nhiều hơn độ bất thường, và mức tệp 0,41 tệ hơn ngẫu nhiên.

## Cách thử trong khung P4 (nếu vẫn muốn mở lại)
Chỉ đáng làm nếu có lý do mới, ví dụ một LM token speech nhỏ chạy CPU được. Khi đó:
1. Cột `codec_*` (r2, dq, sup ±40 ms) đưa vào **verify_v1 như đặc trưng HGB thêm** tại các đỉnh fuse1 đề cử, không làm bộ đề cử riêng (mức tệp ≈ 0,5 nên đề cử riêng chắc chắn nổ vu oan).
2. OOF 5 fold theo người nói trên natvi / naten; LM token học trên `nguyen_ban` của fold khác. Ngưỡng = phân vị 99,5 % điểm max tệp thật fold khác; báo thêm `p4_xoakhop_mophong`, `p4_dieukien`, `p4_dieukien_kenh`.
3. Cổng: Δ7b ≥ +0,02 trên cả vi và en và không tụt kênh ứng dụng. Kỳ vọng của tôi: Δ ≈ 0, vì Spearman với fuse1 +0,24…+0,44 và AUC trong nhóm fuse1 thấp ≈ 0,5.
4. RTF: phải đo encoder-only trên 4 nhân. Nếu > 0,03 thì loại ngay.

## Chi phí
Tải 460 MB (EnCodec + Mimi). Trích toàn bộ natvi / naten (9 010 tệp × ~9 s ≈ 22 giờ âm thanh) mất ~12 giờ CPU 2 luồng với RTF 0,55, hoặc ~1 giờ GPU. HGB thêm cột: vài phút. LM token thật (Moshi / USLM) không chạy được trong RTF đã cho.

## Rủi ro
- RTF vượt 3–5 lần chỉ riêng codec. Đây là điều kiện loại cứng, không phụ thuộc chất lượng tín hiệu.
- Vu oan: phần dư phụ thuộc nội dung và kênh. Tài liệu cho thấy codec bitrate thấp và kênh làm tiếng thật trông «bất thường» hơn. Nguồn VSS (talk show, nhạc nền) gần như chắc sẽ có phần dư cao.
- Trùng lặp: tương quan với fuse1 / flux nên không bổ sung thông tin. Học thêm cột sẽ chỉ thêm nhiễu cho HGB (giống «thêm 35 đặc trưng tay», đã đóng).

## Kết luận: **ĐÓNG**
Lý do, theo thứ tự nặng nhẹ:
1. Thăm dò trên bộ nối khớp (68 mối nối, 470 biên VAD thật): phần dư / bất ngờ codec cho AUC 0,55–0,64, **thua flux DSP đã có trong verify_v1 (0,665)** và fuse1 (0,859). Với xoá: bất ngờ token 0,49, cặp phần dư 0,50. Mức tệp 0,41–0,53.
2. Không có tài liệu nào dùng tín hiệu này cho mối nối lời thật. Tài liệu codec-forensics đều nói nó là dấu của *việc đi qua codec*, và nó làm hại phía bona fide.
3. RTF 0,55 (2 luồng) so với ngân sách 0,06; LM token thật còn đắt hơn nhiều.
4. Về cơ chế, phần «bất ngờ» trùng họ «bất ngờ Ridge» / TRACE đã đóng.
Cửa duy nhất còn hé là một LM token speech nhỏ, nhanh trên CPU, trên token ngữ nghĩa (Mimi codebook 0, 12,5 Hz). Hiện chưa có mô hình như vậy được phát hành, và thăm dò bigram cho thấy trần thấp. Không đề nghị dùng GPU cho hướng này.
