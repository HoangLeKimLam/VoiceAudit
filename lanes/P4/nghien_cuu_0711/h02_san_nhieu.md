# h02 — Tính liên tục của tiếng nền / room tone qua mối cắt nằm trong khoảng lặng

Agent nghiên cứu, 07/11/2026. Mã và số thô của phần thăm dò nằm ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h02_san_nhieu/` (`probe.py` + `analyze.py` → `analyze.log`, `probe2.py` → `probe2.log`, `probe3.py` → `probe3.log`). Mọi số dưới đây là **số thăm dò**, không phải số chính thức. Không dùng `p4_suatay_claude`, không mở bộ nghe mù.

**Kết luận một dòng: THẤP.** So hai nửa của khoảng lặng (mức nền, hình dạng PSD, độ phẳng phổ, khoảng cách LPC) chỉ đạt AUC 0,52–0,70 cho từng chỗ ngừng. Ở tỉ lệ báo sai 0,1 % mỗi chỗ ngừng, nó bắt **0–2,4 %** mối cắt. Lý do: nền của cùng một bản ghi gần như dừng trong vài giây, còn hai nửa của một chỗ ngừng tự nhiên vốn đã khác nhau (đuôi từ trước, hơi trước từ sau). Tín hiệu mạnh duy nhất là **«lỗ» chữ V trong nền** do fade-ra rồi fade-vào. Tín hiệu này trùng với `dip` của h01, chỉ có ở một kiểu thao tác, và mất dưới ồn (×0,07–0,33) cũng như dưới vang (×0,00–0,01).

## 1. Ý tưởng
Khi mối cắt rơi vào khoảng lặng, nửa trái và nửa phải của khoảng lặng đó đến từ hai thời điểm khác nhau (xoá), hoặc từ hai bản ghi khác nhau (chèn). Nếu tiếng nền không dừng tuyệt đối, sẽ có bước nhảy ở một trong các đại lượng sau:
- (a) mức và hình dạng PSD của nền, độ phẳng phổ, khoảng cách phổ LPC (kiểu Itakura–Saito) giữa hai nửa;
- (b) độ dự đoán được của mẫu nhiễu. Với nhiễu có màu, mẫu kề nhau tương quan; mối cắt cứng phá tương quan đó, nên phần dư LPC có gai tại mối;
- (c) dấu vết của công cụ trên nền: fade-ra / fade-vào để lại một «lỗ» chữ V, crossfade tuyến tính tụt khoảng −3 dB;
- (d) pha của thành phần tone dừng (hum, quạt) nhảy tại mối (Helffrich & Harrison 2012).

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót)
- verify_v1 đo sàn nhiễu bằng phân vị 10 % theo 8 dải trên cửa sổ 300 ms mỗi phía, tức là có lẫn lời. Gián đoạn mẫu `disc` của nó so với trung vị ±300 ms. Cả hai bất biến theo mức nền cục bộ, nên **không nhìn riêng phần lặng**. Một lỗ −30 dB trong nền −55 dBFS là quá nhỏ so với mức lời.
- Đề cử bằng fuse1 bỏ sót phần lớn mối trong lặng (h01: fuse1 phủ 38–67 % mốc kiểu người). Hướng này phải tự đề cử, lấy điểm năng lượng thấp nhất của mỗi khoảng lặng.
- **Giới hạn cơ chế (đã kiểm):** với xoá trong cùng bản ghi, nền hai bên là **cùng một quá trình dừng**. (a) chỉ còn phần nền trôi chậm, (b) chỉ còn khi nhiễu có màu và mối cắt cứng, còn (c) chỉ có nếu người sửa dùng fade-ra / fade-vào.

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Kết quả chính | Ý nghĩa cho P4 |
|---|---|---|---|
| Pan, Zhang, Lyu, *Detecting splicing in digital audios using local noise level estimation*, ICASSP — [pdf](https://cse.buffalo.edu/~siweilyu/papers/icassp12.pdf) | 2012 | Mức nhiễu cục bộ (kurtosis dải gần hằng) đổi bất thường ⇒ có mối ghép | Giả định hai nguồn có SNR khác nhau; không áp cho xoá cùng bản ghi |
| Zhao, Chen, Wang, Malik, *Audio splicing detection and localization using environmental signature* — [arXiv 1411.7084](https://arxiv.org/abs/1411.7084) | 2014 / 2017 | Chữ ký môi trường = biên độ RIR + nhiễu nền; định vị «gần hoàn hảo», bền với MP3 trên TIMIT và 4 phòng thật | Chỉ cho ghép **khác môi trường** |
| Su et al., *Audio splicing detection and localization using multistage filterbank spectral sketches and decision fusion*, Multimedia Systems 30(2), DOI 10.1007/s00530-024-01288-x — [x-mol](https://ma.x-mol.com/paper/1772655567575638016) | 2024 | **Bỏ** vùng lặng, ước nền trong vùng có lời, gộp quyết định; nhắm ghép khác thiết bị / cảnh, kể cả khi chênh SNR nhỏ; tự nhận chống anti-forensics | Ghép dị nguồn; không có mã; chưa đọc được số đầy đủ |
| Moussa, Hirsch, Riess, *Towards unconstrained audio splicing detection and localization* — [arXiv 2207.14682v4](https://arxiv.org/abs/2207.14682v4) | 2022, sửa 2024 | Nêu rõ: phương pháp dựa vào thiết bị / nền **không báo được ghép nếu cùng thiết bị**; ca cùng môi trường / khan âm là khó nhất | Đúng ca xoá của P4 |
| Leonzio et al., IEEE TIFS — [aminer](https://www.aminer.org/pub/64c78b973fda6d7f06db3bd2/audio-splicing-detection-and-localization-based-on-acquisition-device-traces) | 2023 | Vết thiết bị (CNN) + gom cụm để định vị | Chỉ khi **khác model thiết bị** |
| Helffrich & Harrison, *Phase discontinuity detection as a means of detecting tampering with speech recordings* — [link](https://labs.sonicfield.org/library/phase-discontinuity-detection-as-a-means-of-detecting-tampering-with-speech-reco); Mann et al., GI 2013 — [link](https://dl.gi.de/items/0103a604-ff79-4d3a-b3b8-b33d9786b4ea/full) | 2012 / 2013 | Pha của tone dừng ngẫu nhiên nhảy tại mối; dùng pha một mình cho ≈ 55 % báo sai, ghép với tham chiếu ENF còn ≈ 10 % | Cùng họ với ENF (đã đóng: điện thoại không có hum); tệp của nhóm hiếm tone dừng (suy đoán, chưa đo) |
| He et al., survey định vị giả một phần — [arXiv 2506.14396](https://arxiv.org/abs/2506.14396) | 2025 | Nêu «bất nhất giữa vùng sửa và vùng thật» là xu hướng tương lai; bằng chứng vật lý vẫn còn mở | Chưa có phương pháp nền-liên-tục cho xoá |
| *Unifying speech editing detection and content localization via prior-enhanced audio LLMs* — [arXiv 2601.21463](https://arxiv.org/abs/2601.21463) | 2026 | Phương pháp cấp khung «bị giới hạn về bản chất» với xoá vì nội dung đã mất; EER định vị 9,28 % trên AiEdit | Cùng kết luận: xoá không để lại đoạn lạ |
| Bài giảng pháp y (DSU DAD-498, tuần 5) — [link](https://dsu-digital-sound-design.github.io/dad-498-audio-forensics/lectures/week-5/splices-and-edit-detection) | — | Thực hành: soi sàn nhiễu trên ảnh phổ; crossfade ngắn che được vết xoá | Thực hành thủ công, không có số |

**Đã có bằng chứng:** mọi phương pháp «nhất quán nhiễu nền» đã công bố đều nhắm ghép **dị nguồn** (khác thiết bị, phòng hay SNR). Moussa (2022/24) nói thẳng rằng cùng thiết bị thì không báo được. Tôi không tìm thấy bài 2023–2026 nào dùng tính liên tục của room tone cho **xoá trong cùng bản ghi**, cũng không có mã mở cho Su 2024. **Suy đoán của tôi:** chỗ còn lại là dấu vết của công cụ (fade, lấp room tone), không phải bản thân quá trình nền.

## 4. Thăm dò (CPU, `OMP_NUM_THREADS=2`, tổng ≈ 5 phút)
**Dữ liệu và cách làm**
- Âm (chỗ ngừng tự nhiên): 300 tệp `nguyen_ban` goc mỗi ngôn ngữ (vi gồm cả VSS). Khoảng lặng là đoạn ≥ 80 ms có năng lượng 10 ms < min(p10 + 6 dB, p95 − 25 dB). Điểm thử là điểm năng lượng thấp nhất (trượt 5 ms), giống `bien()`. Cần ≥ 30 ms mỗi bên sau khi bỏ ±12 ms quanh mối. Kết quả: vi 676 chỗ ngừng / 204 tệp, en 946 / 278; 52–65 % số khoảng lặng đủ điều kiện.
- Dương, bộ tự sinh: xoá từ điểm thấp nhất của khoảng lặng A tới điểm thấp nhất của khoảng lặng B, cách nhau 0,3–4 s, trong cùng tệp. Có 4 kiểu nối: `cung` (cắt cứng), `xf10` (crossfade tuyến tính 10 ms), `fio10` (fade-ra rồi fade-vào 10 ms), `khop` (tìm b' trong ±5 ms có tương quan dạng sóng cao nhất, rồi xf10). Thêm `khacbanghi` (lặng tệp này → lặng tệp khác cùng `speaker`). Mỗi kiểu được vi 83–111, en 125–169 ca.
- Dương, bộ có sẵn: mốc xoá natvi / naten `xoa_loi(_ky)`, `p4_xoakhop_mophong`, `p4_suatay_mophong`, `p4_khacnguoi_mophong`.
- Đặc trưng tính trên phần lặng, hai bên cùng độ dài: `|lvl|` (mức), `|hb|` (mức > 3,4 kHz), `dpsd` (hình dạng log-PSD đã bỏ mức, chuẩn hoá theo số đoạn Welch), `|dflat|` (độ phẳng phổ), `dIS` (khoảng cách LPC đối xứng), `spike` (phần dư LPC bậc 12 lớn nhất trong ±5 ms, chia cho σ robust của chính vùng lặng), `dip` (RMS 2,5 ms nhỏ nhất trong ±15 ms, so với trung vị của vùng lặng). Đối chứng là `vdisc`, tức `disc` của verify_v1 (`arm_verify.peak_feats`).

**4.1 Mối có nằm trong khoảng lặng không** (theo bộ dò trên): natvi / naten `xoa_loi(_ky)` chỉ **0–11 %**, `xoakhop` xoá 7 % (vi) / 20 % (en), `suatay_mophong` 0–33 %, `khacnguoi` 0–15 %. Bộ dò này chặt hơn của h01 (h01 phủ 93–99 %), nên mọi tỉ lệ «bắt» dưới đây đều bị giới hạn bởi độ phủ này.

**4.2 AUC từng chỗ ngừng** (dương so với chỗ ngừng tự nhiên cùng ngôn ngữ). LR là hồi quy logistic trên 7 đặc trưng + `vdisc`, 5 fold theo tệp. TPR tính ở tỉ lệ báo sai mỗi chỗ ngừng.

| bộ (vi / en) | `|lvl|` | `dpsd` | `dIS` | `spike` | `dip` | `vdisc` | LR | TPR @1 % | TPR @0,1 % |
|---|---|---|---|---|---|---|---|---|---|
| tự sinh `cung` | 0,60 / 0,62 | 0,65 / 0,59 | 0,62 / 0,58 | 0,61 / **0,71** | 0,57 / 0,66 | 0,56 / 0,59 | 0,71 / 0,65 | 11,8 / 3,6 % | 0,0 / 0,6 % |
| tự sinh `khop` | 0,61 / 0,62 | 0,66 / 0,59 | 0,63 / 0,58 | 0,45 / 0,57 | 0,65 / 0,67 | 0,54 / 0,57 | 0,68 / 0,63 | 3,6 / 3,7 % | 0,9 / 0,6 % |
| tự sinh `xf10` | 0,60 / 0,62 | 0,65 / 0,59 | 0,62 / 0,58 | 0,44 / 0,57 | 0,73 / 0,70 | 0,54 / 0,57 | 0,74 / 0,65 | 5,5 / 3,6 % | 0,9 / 0,6 % |
| tự sinh `fio10` | 0,60 / 0,62 | 0,65 / 0,59 | 0,62 / 0,59 | 0,05 / 0,16 | **0,997 / 0,94** | 0,48 / 0,52 | 0,998 / 0,95 | 99 / 4,2 % | 0,9 / 1,2 % |
| tự sinh `khacbanghi` | 0,62 / 0,65 | 0,70 / 0,64 | 0,66 / 0,64 | 0,59 / 0,69 | 0,65 / 0,66 | 0,52 / 0,51 | 0,75 / 0,67 | 9,6 / 2,4 % | 2,4 / 0,0 % |
| `xoakhop` en (n = 21) | 0,68 | 0,69 | 0,64 | 0,78 | 0,42 | 0,54 | 0,68 | 4,8 % | 0,0 % |

Đọc bảng:
- Các đặc trưng so hai nửa (mức, PSD, độ phẳng, IS) dừng ở **0,52–0,70**, kể cả khi hai nửa đến từ hai bản ghi khác nhau. Ở `khacbanghi`, «cùng `speaker`» trong VSS nghĩa là cùng video, nên thường cùng phòng.
- Chia theo mức nền (ba phần ba, −63 / −53 dBFS), AUC không đổi nhiều (0,53–0,65). Nền cao không cứu được.
- `spike` (LPC) thấy cắt cứng tốt hơn `disc` của verify_v1 (0,61–0,71 so với 0,56–0,59; 19 ca `xoakhop` en mà verify_v1 bỏ sót: 0,76). Vẫn quá yếu cho ngân sách.
- Mỗi tệp có khoảng 3–5 chỗ ngừng đủ điều kiện, nên 0,5 % / tệp đòi tỉ lệ báo sai mỗi chỗ ngừng ≤ 0,1–0,2 %. Ở mức đó TPR chỉ **0–2,4 %**.
- `dip` mạnh với `fio10`, nhưng đuôi của âm làm hỏng: chỗ ngừng tự nhiên có lúc về 0 số (edacc en: dip tới −65 dB; vss / celeb vi: vài ca −50 … −83 dB).

**4.3 Luật «lỗ chữ V» không học, so với verify_v1** (`probe2`). Điểm bằng −dip, chỉ tính khi chỗ trũng hẹp (< 40 ms dưới trung vị −15 dB) và không có chuỗi số 0 dài > 1 ms; điều kiện thứ hai dùng để loại noise gate. Ngưỡng là p99,5 của điểm max mỗi tệp thật: vi 24,2 dB, en 21,4 dB. Ngưỡng verify_v1 xấp xỉ bằng p99,5 của max cột trên tệp thật gộp fold (ghép / xoá: vi 0,881 / 0,985, en 0,559 / 0,895). Đếm theo **mốc**.

| bộ | mốc | trong lặng | verify_v1 bắt | luật V bắt | trong đó verify_v1 bỏ sót |
|---|---|---|---|---|---|
| `suatay_mophong` en chèn | 266 | 26 % | 9 % | 39 (15 %) | **+36** |
| `suatay_mophong` en thay | 280 | 23 % | 10 % | 35 (13 %) | **+33** |
| `suatay_mophong` en xoá | 36 | 33 % | 3 % | 6 (17 %) | +6 |
| `suatay_mophong` vi thay / chèn / xoá | 102 / 110 / 13 | 10 / 7 / 0 % | 6 / 15 / 0 % | 9 / 6 / 0 | +9 / +6 / 0 |
| `xoakhop`, `khacnguoi` (crossfade, khớp dạng sóng) | 1 341 | 0–20 % | 4–43 % | **0** | 0 |

h01 dùng bộ dò lặng rộng hơn và báo cùng luật `dip` bắt 38 % `suatay_mophong` vi. Hai kết quả cùng chiều.

**4.4 Độ bền của luật V** (`probe3`). Ngưỡng tính lại trên 150 tệp thật mỗi ngôn ngữ đã qua cùng biến đổi; dương là mọi mốc `suatay_mophong`.

| | gốc | băng 8 kHz (xuống 8 k rồi lên lại) | ồn hồng SNR 30 dB | vang RT60 0,3 s (RIR tổng hợp) |
|---|---|---|---|---|
| en (582 mốc) | 14,1 % | 10,5 % (×0,75) | 1,0 % (×0,07) | 0,2 % (×0,01) |
| vi (225 mốc) | 6,7 % | 6,2 % (×0,93) | 2,2 % (×0,33) | 0,0 % (×0,00) |

## 5. Khớp lỗ nào của P4
- **suatay_kieu_nguoi**: chỉ phần có fade-ra / fade-vào (quy trình Claude T4.7 có khoảng 50 % ca fade 10 ms hai mép, nhưng không được dùng bộ đó để chọn). Trên `suatay_mophong`, luật V thêm 12–17 điểm mốc ở en và 5–9 điểm ở vi so với verify_v1.
- **ghep_vi**: có thêm nhưng nhỏ (+6 / +9 mốc trên khoảng 210).
- **Không** chạm: `noi_khop` (0 %), `xoa_ky` (bộ sinh nhóm phủ room tone cả tệp, và mốc hầu như không nằm trong lặng theo bộ dò này), `vang` (×0), ồn (×0,07–0,33), `tep_dai`, `vu_oan_vss`. Kênh có DTX / comfort noise có thể **hại**, vì tự tạo trũng (suy đoán; h06 xem kỹ).

## 6. Khác gì các hướng đã đóng
- Khác «sàn nhiễu theo dải» của verify_v1 và «35 đặc trưng tay» (có `silence`: độ dài lặng): ở đây chỉ đo trên mẫu của khoảng lặng, hai nửa cùng độ dài, chuẩn hoá theo nền của chính chỗ ngừng. Kết quả vẫn yếu, nên **phần so hai nửa thực chất cùng cơ chế với cái đã đóng**, chỉ đo sạch hơn.
- Khác ENF: không cần hum; pha tone dừng (d) chưa đo, và tài liệu cho thấy báo sai rất cao khi không có tham chiếu.
- Khác `kpcombo` / `v2k` (học nối khớp): không học gì, chỉ một luật. Luật này cũng **không** bắt nối khớp.
- Trùng h01 ở `dip` và ở cách đề cử bằng khoảng lặng. Phần riêng của h02: thêm lọc chữ V (bề rộng + chuỗi số 0) để chặn đuôi noise gate, đo độ bền, và thêm `spike` LPC.

## 7. Cách thử trong khung P4 (nếu P0 muốn giữ phần luật V)
1. Đề cử: điểm năng lượng thấp nhất của mỗi khoảng lặng (dùng chung bộ đề cử với h01, tránh hai bộ).
2. Chấm: điểm V = −dip (có lọc chữ V). Hoặc thêm 3 cột (`dip`, `dip_w`, `zrun`) cùng `spike` vào HGB 44 đặc trưng, tại ứng viên là hợp của đỉnh fuse1 và điểm lặng.
3. Cột ra: `xoa` tại khung mốc. Nếu hai mốc V cách nhau ≤ 5 s thì đưa thêm vào `ghep`.
4. Ngưỡng: kiểu ngansach3, tức p99,5 điểm max tệp thật cùng ngôn ngữ, **fold khác**. Phải chia ngân sách với verify_v1 (ví dụ mỗi bên 0,25 %) hoặc gộp bằng max sau hiệu chuẩn, rồi chạy `ghep_thu` để kiểm 7a, 7b, Req 4 và vu oan dòng (b) / (c) VSS.
5. Chấm thêm trên `p4_suatay_mophong`, `p4_dieukien` (để thấy mức tụt ×), `p4_dieukien_kenh`, tệp dài dev. T4.7 `p4_suatay_claude` chỉ báo cáo sau cùng.
6. RTF: dò lặng + LPC + Welch trên 3–15 ứng viên / tệp ≈ **0,005–0,01** (ước theo thời gian thăm dò, Python một luồng), nằm trong 0,06.

## 8. Chi phí
0,5 ngày CPU để thành mô-đun, chấm OOF, chạy `ghep_thu` và bảng điều kiện. Không cần GPU (luật không học). Nếu thêm vào HGB thì cần trích lại đặc trưng verify cho ứng viên lặng, thêm khoảng 0,5–1 ngày, như h01.

## 9. Rủi ro
- **Phụ thuộc thói quen của người sửa:** crossfade (Reaper / Audition), khớp dạng sóng (`sox splice`), cắt cứng, hay lấp room tone (iZotope Ambience Match, Descript) đều xoá sạch tín hiệu. Lợi chỉ thật nếu người sửa thật hay dùng fade-ra / fade-vào; 150 ca sửa tay người thật sẽ trả lời.
- **Không bền:** chỉ cần ồn nhẹ SNR 30 dB hoặc vang 0,3 s đặt sau khi sửa là mất. Hướng này không giúp được điều kiện «không nhóm điều kiện nào < 60 % mức gốc».
- **Vu oan:** noise gate, mất mẫu và về 0 số trong tệp thật (edacc, VSS) tạo trũng tự nhiên. Lọc chữ V giảm được, nhưng p99,5 ước trên 150–300 tệp là ước lượng nhiễu (≈ 1–2 tệp ở đuôi). Chưa đo riêng VSS.
- **Đánh giá vòng tròn:** `suatay_mophong` và `fio10` đều do máy sinh với fade tuyến tính chính xác; fade của người thật có thể khác (cong, dài hơn, không về đúng 0).

## 10. Kết luận — **THẤP**
- Phần cốt lõi của hướng, tức tính dừng / liên tục của room tone giữa hai nửa khoảng lặng (mức, PSD, độ phẳng, LPC, IS), là **thấp, gần như đóng**. AUC chỉ 0,52–0,70, và ở ngân sách thật bắt 0–2,4 %. Tài liệu cũng xác nhận: các phương pháp nhất quán nền chỉ chạy với ghép dị nguồn.
- Phần còn dùng được là **luật «lỗ chữ V»** (trùng `dip` của h01, cộng thêm lọc noise gate). Nó rẻ, không học, và thêm khoảng 12–17 điểm mốc en / 5–9 điểm vi trên `suatay_mophong` so với verify_v1. Đổi lại, nó chỉ ứng với kiểu fade-ra / fade-vào, bằng 0 với crossfade / nối khớp, và mất dưới ồn / vang.
- Đề xuất: **gộp vào thử nghiệm của h01** như một ứng viên + một dấu hiệu `signs.py` («lỗ trong tiếng nền tại …, sâu X dB, rộng Y ms»). Không mở một nhánh riêng cho h02.
