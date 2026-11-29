# h01 — Đặt lại bài toán quanh khoảng lặng: mọi khoảng ngừng là ứng viên, phân loại ngừng tự nhiên / ngừng bị cắt

Agent nghiên cứu, 07/11/2026. Mã + số thô của phần thăm dò: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h01_khoang_lang/` (`probe.py`, `report.py`, `dip.py`, `own_hgb.py`, `report.txt`, `dip.txt`, `own_hgb.txt`). Mọi số dưới đây là **số thăm dò**, không phải số chính thức.

**Kết luận một dòng: THẤP.** Phần đề cử thì được: khoảng lặng phủ 93–99 % mốc của các bộ cắt kiểu người, trong khi fuse1 chỉ phủ 38–67 %. Phần phân loại thì không: đặc trưng của chính vùng ngừng chỉ đạt AUC 0,6–0,86 cho từng chỗ ngừng, và ở ngân sách 0,5 % chỉ bắt được **0–10 %** mốc. Riêng bộ fade-ra–fade-vào (`p4_suatay_mophong`) dùng một luật đơn bắt được 38 % ở vi.

## 1. Ý tưởng
- Đổi bước đề cử: thay vì chỉ lấy ≤ 8 đỉnh fuse1 mỗi kênh, lấy **mọi khoảng ngừng giữa hai từ** làm ứng viên. Khoảng ngừng lấy từ VAD năng lượng hoặc khe giữa hai từ của ASR.
- Gộp tập ứng viên đó với đỉnh fuse1.
- Chấm mỗi khoảng ngừng là «tự nhiên» hay «có mối cắt bên trong». Đặc trưng lấy từ **chính vùng ngừng**: độ dài (tuyệt đối và so với trung vị của tệp), chỗ trũng năng lượng, sàn nhiễu theo 8 dải của nửa trái so với nửa phải (tách tại điểm năng lượng thấp nhất, đúng nơi người sẽ cắt), gián đoạn mẫu so với nhiễu của chính vùng ngừng, flux tại điểm tách, mức nền.

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót)
- Người sửa (Audacity, kiểu `claude_sua_tay.bien()`) cắt ở chỗ năng lượng thấp nhất trước một từ. Mối vì thế nằm trong một vùng gần như chỉ còn nền, và vết «bất liên tục băng rộng» mà fuse1 học được (H0, CONTEXT §19.A bis) gần như không còn. Hậu quả là fuse1 **không đề cử**, và verify_v1 không cứu được ca không có đề cử.
- Có ứng viên khoảng lặng thì vấn đề đề cử hết (số ở §4.1). Còn lại câu hỏi: vùng ngừng có mối cắt có khác vùng ngừng tự nhiên không? Các dấu vết có thể có:
  - (a) chỗ trũng về 0 nếu người dùng fade-ra rồi fade-vào;
  - (b) nền hai nửa lệch nhau, nhất là khi đoạn dán lấy từ bản ghi khác;
  - (c) vùng ngừng dài hoặc ngắn bất thường so với các vùng ngừng khác của tệp;
  - (d) gián đoạn mẫu hoặc flux tính theo mức nhiễu của chính vùng ngừng, thay vì theo cửa ±300 ms lẫn cả lời như verify_v1.

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Nội dung chính | Liên quan |
|---|---|---|---|
| Moussa, Hirsch, Riess, *Towards Unconstrained Audio Splicing Detection and Localization with Neural Networks*, ICPR-W, [arXiv 2207.14682](https://arxiv.org/abs/2207.14682) | 2022 | Chỉ nối tại **vị trí lặng do VAD chọn**. Bậc *intersplicing* (cùng bản ghi, không hậu xử lý) đạt J_w 17,2 / 19,0 / 21,3 % (w = 0,5 / 1 / 2 s), trong khi ngẫu nhiên là 16,7 %. Khi các mảnh khác môi trường (ồn thật) thì J 45,9 %. Tác giả viết rằng cắt tại chỗ lặng làm bài «considerably more difficult». | **Bằng chứng trực tiếp chống lại hướng này:** cắt tại chỗ lặng trong cùng một bản ghi ≈ không còn dấu vết, kể cả với Transformer học có giám sát |
| Moussa và cộng sự, *Point to the Hidden* (pointer net), Interspeech, [arXiv 2307.05641](https://arxiv.org/abs/2307.05641) | 2023–24 | Cùng nhóm tác giả, cùng kết luận: ca cùng phòng / khan âm ≈ ngẫu nhiên (đã trích ở NGHIEN_CUU_2510 §2.2) | như trên |
| Zhang Y. và cộng sự, *The Impact of Silence on Speech Anti-Spoofing*, IEEE/ACM TASLP 31:3374–3389, [arXiv 2309.11827](https://arxiv.org/abs/2309.11827) | 2023 | Bộ chống giả mạo học **phân bố lặng** như một đường tắt; bỏ lặng bằng VAD thì tụt mạnh; che lặng giúp tổng quát hoá | **Rủi ro:** bộ phân loại vùng ngừng dễ học đặc thù nguồn / kênh thay vì học mối cắt → nguy cơ vu oan kiểu VSS |
| Pan, Zhang, Lyu, *Detecting splicing in digital audios using local noise level estimation*, ICASSP, [pdf](https://cse.buffalo.edu/~siweilyu/papers/icassp12.pdf) | 2012 | Mức nhiễu cục bộ (kurtosis dải) thay đổi bất thường ⇒ có mối nối; chỉ hiệu quả khi hai nguồn có nền khác nhau | Cơ sở cho đặc trưng (b); không giúp gì với xoá trong cùng bản ghi |
| Su, Fang, Lian, Zhang, Li, *MFBSS*, Multimedia Systems 30(2), [x-mol](https://ma.x-mol.com/paper/1772655567575638016) | 2024 | **Bỏ** vùng lặng (vì «thừa»), ước nền từ vùng có lời, rồi gộp quyết định để định vị nhiều mối nối | Nhóm này coi vùng lặng là không có thông tin, ngược với giả thuyết h01 |
| Zjalic, *Detection of In-App Apple Voice Memos Edits through Extrapolation Artifacts*, AES, [e-lib 20463](https://www.aes.org/e-lib/browse.cfm?elib=20463) | 2019 | Sửa ngay trong ứng dụng (xoá / thay / **ngừng dài**) để lại «vết ngoại suy» do ứng dụng tự lấp | Gợi ý: dấu vết nằm ở **cách công cụ lấp chỗ cắt**, không nằm ở bản thân vùng ngừng. Bài trả phí, chưa đọc toàn văn |
| Huang và cộng sự, *Detecting the Undetectable* (bộ SINE), [arXiv 2501.03805](https://arxiv.org/abs/2501.03805) | 2025 | Sửa liền mạch (Voicebox điền từ): detector SSL vẫn bền | Thuộc trục SSL (h08 / h10), không phải trục khoảng lặng |
| Zhu và cộng sự, *PodcastFillers*, Interspeech, [arXiv 2203.15135](https://arxiv.org/abs/2203.15135) | 2022 | Pipeline VAD + ASR để lấy ứng viên filler, rồi phân loại | Cùng kiểu «ứng viên từ VAD / ASR rồi phân loại», nhưng để tìm filler chứ không để tìm mối cắt |
| Opus Clip Speech Cleanup, [docs](https://help.opus.pro/docs/article/speech-cleanup) | 2025 | Xoá ngừng tự động, mặc định 0,5 s, ngưỡng lặng chỉnh được | Mô hình đe doạ có thật: công cụ tự cắt **đúng trong vùng ngừng** và để lại khe chuẩn hoá. Dấu vết khi đó ở cấp tệp (ngừng đều bất thường) — thuộc h04, đã đóng 2 lần ở P4 |
| Mã có sẵn trong venv | — | `webrtcvad` (đang dùng ở `mo_phong_tay.ranh_gioi`, `arm_verify._vad`); sherpa-onnx Zipformer vi cho khe giữa hai từ; Silero VAD (MIT, theo README chạy CPU < 1 ms / khúc 30 ms — chưa kiểm) | Đề cử bằng VAD năng lượng tốn RTF ≪ 0,001 |

**Đã có bằng chứng:** cắt tại chỗ lặng trong cùng bản ghi gần như không để lại dấu vết vật lý (Moussa 2022, và P4 §19.D / §20.A). **Suy đoán của tôi:** dấu vết còn lại nếu có nằm ở thao tác của công cụ (fade, lấp, room tone), không nằm ở bản thân vùng ngừng.

## 4. Thăm dò (CPU, 2 tiến trình, tổng ≈ 4,5 phút; không dùng `p4_suatay_claude`, không mở bộ nghe)
Dữ liệu dùng:
- natvi / naten cfg `goc`: 600 + 600 tệp thật `nguyen_ban` và các tệp xoá / ghép (mọi mức), có fuse1 OOF.
- `p4_xoakhop_mophong` (**xk**, 445 tệp: nối khớp dạng sóng tại biên VAD).
- `p4_suatay_mophong` (**mt**, 428 tệp: cắt tại biên VAD, fade-ra / fade-vào 10–50 ms).
- **own**: bộ tôi tự sinh, 400 tệp, từ `nguyen_ban` không VSS. Cắt đúng **điểm năng lượng thấp nhất trong khoảng lặng** (kiểu `bien()`); xoá là từ khoảng lặng i tới khoảng lặng j (0,15–2,5 s); chèn là đoạn [lặng → lặng] lấy từ tệp khác **cùng người**; 50 % có fade 10 ms. Bộ này chưa có fuse1 (cần trích XLS-R).

Cách đo khoảng lặng: năng lượng khung 10 ms dưới mức nền + 0,25 × (p95 − p10), kéo dài ≥ 30 ms, bỏ 0,3 s ở hai đầu tệp. Tệp thật có **1,5–1,6 khoảng lặng / s**, trung vị 12–15 / tệp.

### 4.1 Phủ mốc (± 100 ms)
| nhóm | n mốc | mốc nằm trong khoảng lặng | fuse1 top-8 phủ | fuse1 phủ: mốc trong lặng / ngoài lặng | phủ hợp (fuse1 ∪ lặng) |
|---|---|---|---|---|---|
| natvi xoá thường | 400 | 31 % | 70 % | **57 % / 76 %** | 88 % |
| natvi xoá kỹ | 200 | 60 % | 42 % | **33 % / 56 %** | 85 % |
| natvi ghép thường | 1 400 | 32 % | 79 % | 78 % / 80 % | 89 % |
| naten xoá thường | 400 | 45 % | 86 % | 83 % / 89 % | 95 % |
| naten xoá kỹ | 80 | 61 % | 65 % | 57 % / 77 % | 94 % |
| xk vi xoá / en xoá | 46 / 103 | 87 / 91 % | **41 / 39 %** | 42 / 38 % (trong lặng) | **93 / 97 %** |
| xk vi ghép / en ghép | 158 / 434 | 85 / 84 % | 56 / 55 % | 57 / 55 % | 94 / 95 % |
| mt vi ghép / en ghép | 212 / 546 | 97 / 95 % | 67 / 48 % | 68 / 48 % | 99 / 99 % |
| own (4 nhóm) | 75–236 | 93–97 % | — | — | — |

Đọc bảng:
1. Bộ sinh của nhóm chỉ đặt 31–45 % mốc «thường» vào khoảng lặng. Các bộ kiểu người đặt 84–97 %. Đây là một khác biệt phân phối giữa tập học và thực tế mà trước giờ chưa ai đo.
2. Với **xoá**, fuse1 bỏ sót nhiều hơn hẳn khi mốc nằm trong lặng: vi −19 điểm (mức thường) và −23 điểm (mức kỹ), en −6 và −20 điểm. Với ghép thì không có chênh lệch.
3. Thêm ứng viên khoảng lặng đưa độ phủ lên 85–99 %, tức **lỗ đề cử được lấp**.

### 4.2 Phân loại vùng ngừng
AUC từng đặc trưng, so khoảng lặng chứa mốc với khoảng lặng của tệp thật cùng ngôn ngữ (không VSS). Giá trị > 0,5 nghĩa là đặc trưng lớn hơn ở mốc. `dip` âm hơn nghĩa là trũng sâu hơn.
| nhóm | n | dur | dur_rel | dip | fdiff | fdiff_hi | disc | flux | level |
|---|---|---|---|---|---|---|---|---|---|
| natvi xoá / ghép | 297 / 1 062 | 0,53 / 0,56 | 0,52 / 0,55 | 0,45 / 0,45 | 0,54 / 0,51 | 0,52 / 0,48 | 0,47 / 0,43 | 0,61 / 0,60 | 0,40 / 0,37 |
| naten xoá / ghép | 251 / 798 | 0,57 / 0,60 | 0,55 / 0,59 | 0,46 / 0,43 | 0,44 / 0,47 | 0,45 / 0,47 | 0,47 / 0,45 | 0,51 / 0,51 | 0,43 / 0,43 |
| xk vi xoá / en xoá | 41 / 95 | 0,79 / 0,76 | 0,79 / 0,73 | 0,29 / 0,33 | 0,55 / 0,51 | 0,50 / 0,48 | 0,48 / 0,31 | 0,55 / 0,43 | 0,30 / 0,32 |
| mt vi xoá / en xoá | 12 / 33 | 0,83 / 0,81 | 0,76 / 0,74 | **0,00 / 0,07** | 0,76 / 0,58 | 0,68 / 0,48 | 0,02 / 0,18 | 0,89 / 0,69 | 0,27 / 0,29 |
| own vi xoá / en xoá | 73 / 137 | 0,63 / 0,55 | 0,63 / 0,51 | 0,18 / 0,20 | 0,65 / 0,61 | 0,62 / 0,60 | 0,29 / 0,32 | 0,72 / 0,66 | 0,45 / 0,42 |
| own vi ghép / en ghép (khác bản ghi, cùng người) | 127 / 230 | 0,55 / 0,58 | 0,52 / 0,55 | 0,20 / 0,17 | **0,71** / 0,61 | 0,69 / 0,57 | 0,26 / 0,23 | 0,76 / 0,70 | 0,39 / 0,38 |

Đọc bảng:
- Trên bộ sinh của nhóm, mọi đặc trưng vùng ngừng gần ngẫu nhiên (0,37–0,61).
- `dur` 0,75–0,83 trên xk / mt là **lệch của bộ sinh**: hai biên VAD chọn ngẫu nhiên, nên khoảng ¼ số ca thành «lặng i trọn + lặng j trọn» (hai khoảng lặng chồng lên nhau). Ở own, nơi cắt ngay giữa khoảng lặng, `dur` chỉ còn 0,51–0,63.
- Tín hiệu duy nhất mạnh là **`dip` (vết fade)**: mt gần như tách hoàn toàn; own (50 % fade) cho 1 − AUC ≈ 0,8.
- Nền hai nửa khi đoạn dán lấy từ bản ghi khác cùng người chỉ đạt 0,57–0,71.

**Ở ngân sách 0,5 % / tệp thật** (ngưỡng = phân vị 99,5 % của điểm max / tệp thật cùng ngôn ngữ, không VSS, gộp fold):
| bộ phân loại | vi | en |
|---|---|---|
| HGB 9 đặc trưng, học natvi / naten, OOF theo người | AUC 0,63–0,90; **bắt 0–1 %** mọi nhóm; trong số mốc fuse1 bỏ sót, cứu được 0 % (n 8–258) | AUC 0,64–0,83; bắt 0–1 % |
| HGB học trên **own** + lặng tệp thật, OOF theo người | own AUC 0,82, bắt **10 %**; xk AUC 0,61, bắt 0 %; mt AUC 0,99, bắt 5 % | own 0,86 / 10 %; xk 0,65 / 0 %; mt 0,96 / 3 % |
| Luật một đặc trưng: min `dip` / tệp ≤ phân vị 0,5 % của tệp thật (vi −30,2 dB, en −47,1 dB) | mt 38 %; own fade 6–10 %; own cắt cứng 0 %; xk 0–1 %; natvi 0–1 % | mọi nhóm 0–3 % |
| Vu oan VSS ở các ngưỡng trên (ngưỡng đặt không có VSS) | HGB-nat 1,4 % / 296; luật dip 0,7 % | — |

**Vì sao AUC 0,8–0,99 mà vẫn bắt 0–10 %:** mỗi tệp có 12–15 khoảng lặng, nên ngân sách 0,5 % / tệp đòi tỉ lệ báo sai mỗi khoảng lặng cỡ **0,03–0,04 %**. Muốn vậy bộ phân loại phải tách gần tuyệt đối. Thêm vào đó, đuôi của tệp thật có chỗ trũng thật (mất mẫu, về 0 số), khiến ngưỡng `dip` của en tụt tới −47 dB. Đây là cùng một vấn đề cấu trúc với bài học `fz` (phủ 68 → 83 % mà F1 giảm), nhưng với số ứng viên gấp 1,5–2 lần.

## 5. Khớp lỗ nào của P4
- **suatay_kieu_nguoi**: đúng lỗ đề cử; số ở §4.1 xác nhận fuse1 bỏ sót ~60 % mốc kiểu người.
- **xoa_ky**: fuse1 trong lặng 33 % so với ngoài lặng 56 % ở vi.
- **noi_khop**: phủ được nhưng không phân loại được (xk AUC 0,61–0,65, bắt 0 %).
- Không chạm tới: vang, kênh ứng dụng, tệp dài. Kênh ứng dụng còn có thể **hại** hướng này, vì DTX / comfort noise tạo trũng và gián đoạn nhân tạo trong vùng ngừng.

## 6. Khác gì các hướng đã đóng
- Khác «35 đặc trưng tay (có lặng)» và «ngôn điệu / nhịp nói» (2 lần) ở chỗ: h01 **đổi tập ứng viên**, còn các hướng kia chỉ thêm đặc trưng tại đỉnh fuse1. Đặc trưng ở đây cũng được căn theo chính vùng ngừng (tách tại điểm lặng nhất) thay vì cửa ±300 ms cố định.
- Khác «đề cử tương đối / TRACE» ở chỗ ứng viên đến từ tín hiệu vật lý (năng lượng / VAD / ASR), không đến từ điểm mô hình.
- **Nhưng** kết cục giống `fz` và giống §20.A: lỗ đề cử lấp được, còn tầng phân loại không tách được mối nằm trong lặng khỏi lặng tự nhiên. Phần «phân loại» của hướng này vì thế trùng cơ chế với các hướng đã đóng, chỉ đo ở góc khác.
- Chồng lấn với h02 (sàn nhiễu), h04 (hơi thở / ngừng ở cấp tệp), h18 (tự tham chiếu trong tệp). h01 nên được coi là **hạ tầng đề cử** cho các hướng đó, không phải một detector riêng.

## 7. Cách thử trong khung P4 (nếu vẫn muốn)
1. **Đề cử:** khoảng lặng VAD năng lượng (hoặc khe từ Zipformer / whisper), điểm cắt giả định = khung năng lượng thấp nhất. Hợp với top-8 fuse1, giới hạn ≤ 2 ứng viên / s. RTF ≪ 0,001.
2. **Chấm lại:** HGB của verify_v1 (44 đặc trưng, tính tại điểm tách của khoảng lặng) cộng 9 đặc trưng vùng ngừng. Thêm một detector «chữ V» ở độ phân giải mẫu, khớp mẫu ramp-về-0-rồi-lên, phân biệt với mất mẫu phẳng. Nhãn = mốc nằm trong khoảng lặng. OOF 5 fold theo người.
   - **Cần XLS-R / fuse1** cho bộ tự sinh mới: bước GPU, hoặc CPU chậm.
3. **Ngân sách:** ngưỡng = phân vị 99,5 % điểm max / tệp thật theo kênh. Phải **dùng chung** ngân sách với verify_v1 (max của hai nguồn) và đo 3 dòng (a) / (b) / (c) cùng `p4_dieukien_kenh`, vì kênh có DTX là rủi ro chính.
4. **Bộ chọn:** natvi / naten, xk, mt, một bộ own **seed khác** (chọn trên seed A, báo trên seed B). Tuyệt đối không dùng `p4_suatay_claude`.
5. **Tiêu chí dừng:**
   - xoá trên xk / own tăng ≥ +5 điểm ở ngân sách;
   - 7a / 7b trên natvi (b) không giảm;
   - vu oan (a) không tăng.
   - Với số ở §4.2, tôi dự báo **không qua**.

## 8. Chi phí
- Thăm dò thêm: 0,5 ngày CPU.
- Bản đầy đủ với verify features tại ứng viên lặng: 1–2 ngày, cộng trích XLS-R cho bộ own (GPU ~1 h).
- RTF thêm: đề cử ~0,0005. Verify tại 1,5 ứng viên / s ≈ RTF 0,002–0,004 (ước từ RTF verify_v1 0,0013–0,0025 với 16 ứng viên / tệp). Nằm trong ngân sách 0,06.

## 9. Rủi ro
- **Vu oan:** số ứng viên gấp 1,5–2 lần, nên ngưỡng phải lên cao. Chỗ trũng / gián đoạn tự nhiên (mất mẫu, noise gate của podcast / talk show, DTX / comfort noise của Zalo / VoLTE) bị đọc thành mối cắt. VSS đã vượt ngưỡng 1,4 % (HGB) so với mục tiêu 0,5 %.
- **Đánh giá vòng tròn:** đặc trưng `dur` / `dip` phụ thuộc bộ sinh (xk có lặng chồng lặng, mt và own có fade). Học trên bộ sinh rồi chấm trên chính bộ sinh đó cho số lạc quan (như gcombo / kpcombo).
- **Đường tắt lặng** (Zhang 2023): mô hình học phân bố lặng theo nguồn / kênh thay vì học mối cắt.
- **Đối kháng rẻ:** cắt cứng không fade, hoặc lấp room tone (Ambience Match của iZotope RX, Descript), là xoá sạch tín hiệu `dip` duy nhất còn lại.

## 10. Kết luận — **THẤP**
- **Được:** đo được rằng fuse1 bỏ sót mốc nằm trong lặng. Xoá vi trong lặng chỉ được phủ 33–57 %, trong khi xoá vi ngoài lặng được phủ 56–76 %; trên bộ nối khớp chỉ phủ ~40 %. Ứng viên khoảng lặng lấp lỗ đó (phủ 85–99 %) với RTF gần 0.
- **Không được:**
  - Đặc trưng của chính vùng ngừng chỉ đạt AUC 0,6–0,86 cho từng chỗ ngừng; ở 0,5 % / tệp bắt **0–10 %** (own, xk, natvi).
  - Ngoại lệ duy nhất là kiểu fade-ra–fade-vào (mt vi 38 % với luật `dip`).
  - Tài liệu khớp với số đo: cắt tại chỗ lặng trong cùng bản ghi ≈ ngẫu nhiên (Moussa 2022, intersplicing 17–21 % so với 16,7 %).
- **Đề nghị:**
  - Không mở hướng riêng.
  - Giữ «ứng viên khoảng lặng» như **hạ tầng đề cử dùng chung**, chỉ bật khi một hướng khác (h02 sàn nhiễu khác bản ghi, h03 đuôi vang) đưa ra được phân biệt mạnh tại vùng ngừng.
  - Riêng detector chữ V (vết fade-ra / fade-vào) có thể vào `signs.py` làm **dấu hiệu cho hồ sơ**, không vào cột điểm.
  - Báo P0 khác biệt phân phối: bộ sinh của nhóm chỉ đặt 31–45 % mốc vào khoảng lặng, sửa kiểu người đặt 84–97 %.
