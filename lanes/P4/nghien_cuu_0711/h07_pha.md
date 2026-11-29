# h07 — Đặc trưng pha: group delay, MGD, tần số tức thời, bất liên tục pha ở vùng năng lượng thấp

*Agent h07, 07/11/2026. Thăm dò CPU 2 luồng, tổng ≈ 9,5 phút. Không dùng `p4_suatay_claude`, không mở bộ nghe mù. Mã + số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h07_pha/` (`probe.py`, `probe2.py`, `auc.md`, `auc2.md`, `auc2_ablation.md`).*

## Ý tưởng
Crossfade và nối khớp dạng sóng làm mượt **biên độ** tại mối nối. Mối nối vẫn có thể để lại vết ở **pha**:
- (a) **TPE**: thành phần ổn định (ù điện, tiếng quạt, tone thiết bị, rung tần thấp) mang pha tiến đều. Xoá một đoạn có độ dài không phải bội chu kỳ thì pha nhảy một lượng ngẫu nhiên. Crossfade 5–50 ms ngắn hơn nhiều so với thời gian kết hợp (coherence time) của tone nên không che được bước nhảy này. Đo bằng sai số ngoại suy pha qua mối, bỏ ±30 ms quanh mối.
- (b) **MGD** (modified group delay): độ biến thiên khung–khung, khung 32 ms.
- (c) **PA**: gia tốc pha có trọng số biên độ (complex-domain onset), khung 32 ms.

## Cơ chế (vì sao có thể bắt được thứ verify_v1 bỏ sót)
- verify_v1 có 44 đặc trưng, **không có đặc trưng pha phổ nào**. «Lệch pha» trong 35 đặc trưng thêm là pha lưới khung MDCT, không phải pha phổ.
- Đợt trước đã chẩn đoán: mô hình bắt **bất liên tục băng rộng** tại seam (CONTEXT §19.A bis), và crossfade xoá đúng tín hiệu đó. Về lý thuyết chỉ (a) miễn nhiễm với crossfade: vết nằm ở thông tin «trí nhớ dài» của tone, không ở thoáng qua.
- (b) và (c) là thông tin pha **của chính thoáng qua đó**. Ở vùng lặng, pha của nhiễu là ngẫu nhiên nên không có «pha kỳ vọng» để vi phạm. Vậy (b) và (c) dự kiến chỉ trùng hoặc bổ sung nhẹ cho flux biên độ.
- **Điều kiện cần của (a):** tệp phải có tone ổn định ở chỗ cắt. Trên điện thoại có khử ồn / AGC thì hiếm (giống lý do ENF bị đóng).

## Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Nội dung / số chính | Ghi chú |
|---|---|---|---|
| Helffrich & Harrison, *Phase discontinuity detection as a means of detecting tampering with speech recordings*, JASA | 2012 | Bám pha của **tone ổn định ngẫu nhiên có trong bản ghi**, tìm bước nhảy pha. Thử trên TIMIT, có phân tích nhiễu và nén. | Đúng cơ chế (a). Chưa lấy được số chi tiết (không có toàn văn). |
| Dòng ENF-pha: Nicolalde Rodríguez+ (TIFS 2010); Wagner, EUSIPCO 2013 ([pdf](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2013/papers/1569728299.pdf), hài bậc 3 của ENF); Mann+ 2013 ([GI](https://dl.gi.de/items/0103a604-ff79-4d3a-b3b8-b33d9786b4ea/full)); Reis+ TIFS 2017 ESPRIT-Hilbert ([UnB](https://repositorio.unb.br/handle/10482/51453)); Lin & Kang, *Exposing speech tampering via spectral phase analysis*, DSP 60:63–74 ([dblp](https://dblp.org/rec/journals/dsp/LinK17.html)); 1D-CNN ENF, Sci Rep 2024 ([PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11099188/)) | 2010–2024 | Mann+: kiểm pha **một mình vu oan ≈ 55 %**, ghép với khớp mẫu ENF còn ≈ 10 %. Sci Rep 2024: > 93 % (4 lớp), > 96 % (2 lớp) trên dữ liệu có ENF. | Moussa+ 2022 ([2207.14682](https://arxiv.org/abs/2207.14682)) xác nhận phương pháp «phase» của Lin & Kang dựa trên ENF. **ENF đã đóng** (điện thoại không có). |
| Bằng sáng chế CAS US11521629B1 (Tao, Liang, Nie, Yi) ([link](https://patents.google.com/patent/US11521629)) | cấp 2022 | Lấy trung bình group delay trên 256 dải, làm mượt giữa các khung, ngưỡng động theo 20 khung trước. EER ASVspoof2019 khoảng 0,48 / 0,72 % (bảng trong bằng bị lỗi). | Chấm giọng giả cả câu, **không phải định vị mối nối**. Không có mã. |
| Pha trong chống giả mạo: Wang+ Interspeech 2015 ([link](https://www.isca-archive.org/interspeech_2015/wang15f_interspeech.html)); Tom+ Interspeech 2018 GD-gram + ResNet (replay) ([pdf](https://www.isca-archive.org/interspeech_2018/tom18_interspeech.pdf)); khảo sát 2308.14970 | 2015–2023 | EER ASVspoof2015: MGD 0,83 % vs MFCC 1,74 %, RPS 0,013 %. Khảo sát: pha thô không ổn định, phải dùng dạng GD. | Toàn câu, TTS / VC. Không chuyển giao sang mối nối người–người. |
| Zang+ phase perturbation ([2306.03389](https://arxiv.org/abs/2306.03389)) | 2023 | Tăng cường bằng nhiễu pha. | Đã có trong 2510. |
| Định vị partial spoof 2023–2026 (SAL 2601.21925, Split&Conquer 2604.02913, Luong 2507.03468, survey 2506.14396, SigPointer 2307.05641) | 2023–2026 | Đều dùng biên độ / SSL. | **Không bài nào định vị mối nối 20 ms bằng pha.** Khớp với kết luận trục 5 đợt 2510; tra lại lần này vẫn không thấy. |
| Nội bộ: `pha_gay_moc` (group delay) | trước 10/2026 | AUC **0,55–0,79 khi biết vị trí** (`lanes/HUONG_PHUONG_PHAP.md` §2). | Mã `criteria.py` không có trong kho. |

Mã mở: không có mã nào cho định vị bằng pha. MGD / PA / TPE tự viết khoảng 60 dòng numpy (`probe.py`). Giấy phép: không áp dụng.

## Thăm dò (số thăm dò, không phải số chính thức)
**Kiểm tổng hợp** (tone 100 / 317 Hz + nhiễu, xoá 0,4123 s):

| crossfade | TPE tại mối | TPE đối chứng | MGD (z) | HF (z) |
|---|---|---|---|---|
| 0 ms | 1,48 | 0,00 | 1,8 | 0,94 |
| 20 ms | 1,50 | 0,00 | 1,0 | 0,97 |
| 50 ms | 1,48 | 0,00 | 0,37 | 0,81 |

TPE đúng như lý thuyết, miễn nhiễm crossfade, còn MGD tụt theo fade. Nhiễu trắng thuần: 0 bin tone, TPE trung tính.

**Vòng 1 — dữ liệu nhóm.** Khoảng 2 170 tệp: natvi / naten cfg goc, `p4_xoakhop_mophong`, 13 điều kiện của `p4_dieukien(_kenh)` × 30 tệp. Dương = mốc thật. Âm = chỗ ngừng sâu trên tệp thật cùng ngôn ngữ (`auc.md`).
- **Tỉ lệ điểm có tone ổn định** (≥ 1 bin nổi ≥ 8 dB, IF ổn định cả hai phía): vi 10 % mốc / 12 % chỗ ngừng; en 2 % / 3 %. Trên tệp chỉ có tone thì vi xoa_loi TPE AUC 0,71, nhưng n chỉ 12 / 67.
- TPE AUC trên toàn bộ: **0,48–0,57 mọi ô** (natvi, naten, xoá kỹ, nối khớp, 13 điều kiện).
- **Bẫy:** MGD có AUC 0,82–0,94 ở mọi ô, kể cả vang 1 s (0,89) và Zalo (0,86). Đây là **lệch năng lượng**: mốc ở −10…−30 dB so p90, chỗ ngừng ở −26…−57 dB. Số vòng 1 cho MGD / PA **không dùng được**.

**Vòng 2 — âm khớp năng lượng** (±1,5 dB, lấy từ lưới 100 ms trên 100 tệp thật mỗi ngôn ngữ, 5 âm / 1 dương) và đối chứng **cùng vị trí trên tệp gốc** cho nối khớp (`auc2.md`):

| tập dương | n | TPE | MGD | PA | HF > 3,4 kHz (biên độ) |
|---|---|---|---|---|---|
| vi xoa_loi (mọi fade) | 100 | 0,53 | 0,64 | **0,74** | 0,76 |
| vi xoa_loi fade 0 / 20 ms | 40 / 27 | 0,53 / 0,58 | 0,67 / 0,61 | **0,74 / 0,72** | 0,84 / 0,69 |
| vi xoa_loi_ky | 60 | 0,50 | 0,67 | 0,65 | 0,60 |
| vi xoakhop xoá (âm khớp / cùng vị trí) | 44 | 0,51 / 0,54 | 0,50 / 0,54 | 0,62 / 0,67 | 0,64 / 0,70 |
| en xoa_loi fade 0 / 20 ms | 33 / 38 | 0,51 / 0,50 | 0,69 / 0,60 | 0,73 / 0,66 | 0,90 / 0,75 |
| en xoa_loi_ky | 60 | 0,49 | 0,55 | 0,68 | 0,71 |
| en xoakhop xoá (âm khớp / cùng vị trí) | 98 | 0,52 / 0,51 | 0,59 / 0,69 | 0,67 / 0,70 | 0,69 / 0,79 |

**Giá trị thêm trên nền biên độ** (logistic, CV 5 fold theo tệp, 3 lần rút âm; `auc2_ablation.md`):

| tập | edb + HF | + PA | + MGD | + TPE | + cả bốn |
|---|---|---|---|---|---|
| vi xoa_loi | 0,728 | **0,799** | 0,737 | 0,734 | 0,804 |
| vi xoa_loi_ky | 0,496 ± 0,04 | 0,655 | 0,660 | 0,492 | 0,697 |
| vi xoakhop xoá | 0,495 | **0,587** | 0,525 | 0,476 | 0,591 |
| en xoa_loi | 0,761 | 0,789 | 0,753 | 0,753 | 0,778 |
| en xoa_loi_ky | 0,655 ± 0,04 | 0,714 | 0,617 | 0,644 | 0,694 |
| en xoakhop xoá | 0,621 | 0,636 | 0,585 | 0,602 | 0,606 |

**Đọc kết quả:**
1. **TPE (cơ chế miễn nhiễm crossfade) không có tín hiệu** trên dữ liệu nhóm, vì gần như không có tone: 2–16 % điểm có, en ≤ 5 %. Dưới vang, «tone» giả tăng lên 17–33 % (đuôi vang tạo đỉnh phổ ổn định) mà TPE vẫn 0,45–0,55.
2. **MGD yếu hơn flux biên độ và tụt theo fade như nó.** vi 0,67 → 0,61, en 0,69 → 0,60, khớp với `pha_gay_moc` 0,55–0,79. MGD chỉ thêm được giá trị ở vi xoá kỹ, nơi nền edb + HF không ổn định.
3. **PA là phần duy nhất có ích:**
   - Ngang HF về AUC.
   - Ít tụt theo fade ở vi: 0,74 → 0,72, trong khi HF 0,84 → 0,69.
   - Cộng được +0,03…+0,16 AUC trên nền **2 đặc trưng**. Trên nối khớp vi: 0,50 → 0,59.
   - Nhưng trên nối khớp, PA không hơn HF (0,62 so với 0,64, 0,67 so với 0,69), và nền 2 đặc trưng yếu hơn nhiều so với 44 đặc trưng của verify_v1.
   - Vòng 1 (chưa khớp năng lượng) cho PA dưới vang chỉ 0,26–0,39, dưới Zalo 0,47 → pha không sống qua vang / kênh.

## Khớp lỗ nào của P4
- **xoá kỹ / xoá fade 20 ms** (vi): có thể khớp yếu, qua PA và MGD làm đặc trưng kiểm chứng viên.
- **nối khớp dạng sóng:** rất yếu. AUC tốt nhất 0,59–0,70, trong khi ở ngân sách 0,5 % cần tách đuôi gần tuyệt đối.
- **Không** khớp vang, kênh ứng dụng, tệp dài.
- Không giải quyết được đề cử: verify_v1 chỉ chấm lại đỉnh fuse1. Mà nối khớp và vang hụt chính ở chỗ fuse1 không đề cử.

## Khác gì các hướng đã đóng
- **ENF (đóng):** TPE tổng quát hoá ENF ra mọi tone ổn định, không cần tần số lưới. Nhưng đo được: chất nền tone cũng thiếu như ENF. Vậy về kết cục **trùng ENF**.
- **35 / 12 đặc trưng tay (đóng):** chưa có đặc trưng pha phổ nào (MDCT «lệch pha» là lưới khung). PA / MGD là thông tin mới về hình thức, nhưng cùng họ «thêm đặc trưng tay vào HGB», mà họ này đã thua hai lần.
- **Negroni / HPF (đóng):** TPE < 150 Hz là pha chứ không phải năng lượng rò, nhưng cũng ≈ 0,5.
- **Tăng cường phase perturbation (2510):** là thao tác học ở fuse1, không phải dấu hiệu. Hai thứ không trùng nhau.

## Cách thử trong khung P4 (nếu muốn khép hẳn)
1. Thêm 4 đặc trưng tại mỗi ứng viên fuse1 (≤ 8 / kênh / tệp): PA max ±30 ms, PA chuẩn hoá theo tệp, MGD flux, TPE + số bin tone. Theo kiểu `arm_verify --extra` (`dac_trung_them.py`), giữ nguyên 44 đặc trưng.
2. Học HGB y hệt `fcombo`, OOF 5 fold theo người trên natvi / naten.
3. Chấm `ghep_thu --f03 0.005 --freg 0.005 --fh 0.0025`, đủ 3 dòng (a) / (b) / en, ngưỡng = phân vị 99,5 % tệp thật cùng ngôn ngữ, fold khác.
4. Chấm thêm `p4_xoakhop_mophong` và `p4_dieukien(_kenh)`.
5. **Dừng nếu** 7b vi dòng (b) không tăng ≥ +0,01, hoặc vu oan 03 tăng, hoặc 7a tụt (CHUNG §3.3).

RTF: chỉ tính STFT 512 / 160 và 2048 / 512 trong ±0,7 s quanh ≤ 16 ứng viên, ≪ 0,001. Đo cả tệp cho cả bốn đặc trưng ≈ 0,019 một luồng.

## Chi phí
0,5–1 ngày công, 0 GPU (đặc trưng tính từ wav, HGB vài phút / fold). Không cần dữ liệu mới.

## Rủi ro
- PA trùng thông tin với «gián đoạn mẫu» và flux đã có trong 44 đặc trưng. Phần cộng thêm đo trên nền 2 đặc trưng gần như chắc chắn co lại, tiền lệ là 35 và 12 đặc trưng đều làm kém đi.
- PA / MGD đều nhạy với thoáng qua cắt cứng nên có thể chỉ học lại artefact của bộ sinh.
- Pha chết dưới vang / codec: CELP / Opus tổng hợp nhiễu ở vùng lặng.
- TPE dễ vu oan khi tone thật đổi (quạt bật / tắt). Mann+ 2013 cho thấy kiểm pha một mình vu oan ≈ 55 %.
- Lệch năng lượng làm số vòng 1 trông rất đẹp (0,82–0,94). Mọi phép đo pha sau này phải khớp năng lượng.

## Kết luận: **thấp**
Lời hứa riêng của hướng pha («pha còn khi biên độ bị crossfade xoá») chỉ đúng với TPE. TPE đúng trên tín hiệu tổng hợp nhưng **không có chất nền** trên dữ liệu nhóm: tone ổn định ở 2–16 % điểm, AUC 0,48–0,58 mọi ô, nên về kết cục trùng với ENF đã đóng. MGD yếu hơn flux biên độ và tụt theo fade giống nó. PA là thứ duy nhất có tín hiệu: AUC 0,62–0,74 khi khớp năng lượng, +0,07 AUC trên nền 2 đặc trưng ở vi. Nhưng PA không hơn biên độ trên nối khớp, không sống qua vang / kênh, và không giải quyết được đề cử. Chỉ đáng một phép thử rẻ (mục «Cách thử», ≤ 1 ngày CPU) nếu nhóm muốn khép hẳn ô «gãy pha» trong `Y_TUONG.md`. Không nên xếp ưu tiên.
