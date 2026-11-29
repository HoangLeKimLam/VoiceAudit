# h12 — Nhúng người nói / kênh theo cửa sổ (CAM++/ECAPA, LTAS, vân thiết bị) để tìm đoạn lấy từ bản ghi khác

*07/11/2026 · lane P4 · đợt nghiên cứu 0711. Số thăm dò là **thăm dò** (CPU 2 luồng, mẫu nhỏ, vị trí biết trước trừ khi ghi «quét mù»), không phải số chính thức. Mã + số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h12/` (`probe.py`, `phan_tich.py`, `quet_mu.py`, `ket_qua.txt`).*

**Kết luận một dòng: THẤP.** Nhúng người nói thật (CAM++) có tín hiệu mạnh và **bền dưới vang / kênh** khi đoạn chèn là **người khác** hoặc **thiết bị khác (mô phỏng)**. Trường hợp chính của P4 là cùng người: cùng bản ghi (≈ 77 % ghép vi, 96 % ghép en), xoá lời, hoặc khác buổi mà cùng thiết bị. Ở đó hướng này gần như mù (AUC 0,52 / 0,58). Hướng còn tốn RTF gấp nhiều lần ngân sách, và chưa có cách đề cử mù.

---

## 1. Ý tưởng
Đoạn ghép lấy từ **bản ghi khác** mang theo «danh tính» của bản ghi đó: hàm truyền micro / thiết bị, phòng, sàn ồn, phiên nói (giọng hôm đó), hoặc chính người khác. So nhúng của **đoạn nghi** với **phần còn lại của tệp**: dùng nhúng người nói học sẵn (CAM++ / ECAPA / WavLM-SV) và vân kênh (LTAS, trung bình cepstral). Bản mù là quét cửa sổ trượt rồi tìm điểm đổi (change-point) hoặc cửa sổ «lạc loài».

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót)
- verify_v1 / fuse1 bắt **bất liên tục băng rộng tại mối nối** (CONTEXT §19.A). Fade, nối khớp dạng sóng, vang và codec băng hẹp xoá đúng tín hiệu đó.
- Nhúng đoạn đo một **thuộc tính của cả đoạn**, không đo mối nối. Làm mượt mép không đổi được kênh hay người của đoạn chèn. Một kênh tuyến tính áp **sau khi sửa** (vang ngắn, EQ của ứng dụng) nhân cả hai phần với cùng H, nên hiệu log-phổ trong / ngoài về lý thuyết vẫn còn.
- Giới hạn cứng, suy từ cơ chế và đã được thăm dò xác nhận: **xoá lời** và **ghép cùng bản ghi** không có «đoạn lạ», nên tín hiệu bằng 0. Ghép khác buổi mà **cùng thiết bị / cùng phòng** cũng gần 0, đúng như Moussa+ 2022/24 nhận xét về phương pháp dựa trên thiết bị.

## 3. Bằng chứng (tài liệu + mã)
| nguồn | năm | nội dung chính | ghi chú |
|---|---|---|---|
| Leonzio, Bestagini, Marcon, Tubaro, *Audio Splicing Detection and Localization Based on Acquisition Device Traces*, IEEE TIFS, doi 10.1109/TIFS.2023.3293415 — https://re.public.polimi.it/handle/11311/1246218 | 2023 | CNN trích nhúng **mẫu thiết bị** theo cửa sổ → phân cụm để quyết định có ghép → khoảng cách nhúng để định vị nhiều mối nối; dữ liệu dựng từ MOBIPHONE (21 mẫu máy, TIMIT phát lại); bản tóm tắt nêu ≈ 96 % | không tải được toàn văn (mất kết nối 3 lần) nên chưa kiểm số; ghép là **khác mẫu máy**, phòng yên tĩnh |
| Moussa, Hirsch, Riess, arXiv 2207.14682 (v4 2024) | 2022–24 | phương pháp dựa trên thiết bị **bỏ sót ghép cùng thiết bị**, phương pháp dựa trên môi trường bỏ sót cùng phòng; ca khó nhất là cùng môi trường / phòng câm | khớp đúng kết quả AMI bên dưới |
| Moussa+ SigPointer, Interspeech 2023, arXiv 2307.05641 | 2023 | ghép cùng người, 0–5 mối, có AMR-NB / MP3: Jaccard 0,52 (bin 1) / 0,70 (bin 4), 3,4 M tham số; mã: https://www.cs1.tf.fau.de/research/multimedia-security (không ghi giấy phép) | học có giám sát, không phải nhúng người nói |
| Zhao+ arXiv 1411.7084 | 2014 | chữ ký môi trường (đáp ứng xung kênh + ồn nền) cho ghép khác nguồn | đã ghi ở NGHIEN_CUU_2510 §4.6 |
| Capoferri+ (polimi 11311/1169879) | 2020 | ghép khác phòng qua bất nhất vang | hướng h03 lo |
| Mobile device recognition, arXiv 2411.03668 | 2024 | 45 máy, đoạn 10 s, phòng thu: 99,6 %; chuyển sang MOBIPHONE 87,9 %; **không đo codec, không đo đoạn ngắn** | điều kiện xa bài của ta (đoạn ≤ 5 s, phần lớn < 1 s) |
| Short-segment SV, arXiv 2509.19721 (ICASSP 2026) | 2025 | SV đoạn ngắn tụt mạnh dưới 2 s; tiền huấn luyện + đa phân giải giúp | — |
| VAM-ECAPA (Interspeech 2026, kết quả tìm kiếm) | 2026 | EER 8,3 % ở 1 s (SOTA SV đoạn ngắn) | chưa kiểm bài gốc |
| SpeakerSleuth, arXiv 2601.04029 | 2026 | audio-LLM không phát hiện nổi bất nhất người nói giữa các lượt | gợi ý h19 không thay được nhúng |
| Spoof diarization, arXiv 2406.07816 | 2024 | định vị + gom cụm vùng giả; bỏ ngỏ tệp nhiều người nói | — |
| IDMT audio provenance dataset, Zenodo 10.5281/zenodo.10960056 (CC BY 4.0), CVPRW 2024 | 2024 | ghép nhiều nguồn (Multi-Source Composition) | bộ chấm ngoài khả dĩ cho ghép khác nguồn |
| Mã nhúng: sherpa-onnx (đã có trong `.venv`) + mô hình `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx` (28 MB, 3D-Speaker, Apache-2.0 theo repo — cần kiểm lại), `wespeaker_en_voxceleb_resnet34_LM.onnx` (26 MB, giấy phép cần kiểm) | — | tải từ k2-fsa/sherpa-onnx releases `speaker-recongition-models` | tải vào scratchpad, không ghi vào kho |

**Không tìm thấy** bài 2023–2026 nào dùng nhúng người nói để định vị ghép **cùng người**. Bài gần nhất (Leonzio 2023) cần **khác mẫu thiết bị**.

## 4. Thăm dò (CPU 2 luồng, ~8 phút xử lý + 4 phút quét mù bị cắt)
**Thiết kế.** Ghép một thao tác, `cfg = goc`, không lockbox, không dùng `p4_suatay_claude`. Dương:
- `nat_khac`: natvi / naten có `donor_where = ban_ghi_khac`, lấy hết (294 vi / 51 en).
- `nat_cung`: cùng bản ghi (50 / 50), làm đối chứng.
- `p4_khacthietbi_mophong` (80) và `p4_khacnguoi_mophong` (50).
- `p4_dieukien(_kenh)` ghép khác bản ghi ở 6 điều kiện (20 dương + 20 âm mỗi điều kiện).

Âm: `nguyen_ban` cùng ngôn ngữ (120 / 120). Trên mỗi tệp âm đặt một **đoạn giả** có độ dài và vị trí lấy từ phân bố đoạn thật. Thước đo «trong đoạn vs ngữ cảnh ≤ 4 s mỗi phía»:
- `spk` = 1 − cos(CAM++(đoạn), CAM++(ngữ cảnh));
- `ltas` = hiệu log-mel 40 dải trên khung có tiếng, chuẩn hoá theo độ lệch chuẩn trong tệp;
- `xlsr` = cosine trung bình khung XLS-R L12 PCA64 có sẵn.

`spk` tương quan mạnh với độ dài đoạn trên tệp thật (r = 0,83 với −log độ dài), nên **phải hiệu chuẩn theo độ dài**: z so với null học trên nửa A tệp thật, rồi chấm âm trên nửa B. Ngưỡng 1 % / 5 % lấy trên tệp thật (n 120, nên **không đo được 0,5 %**).

### 4.1 Vị trí biết trước (cận trên)
| nhóm | n | `spk` z: AUC · TPR@5 % · @1 % | `ltas` z: AUC · @5 % · @1 % | `xlsr`: AUC · @1 % |
|---|---|---|---|---|
| ghép khác bản ghi vi (100 % VSS) | 294 | **0,84 · 48 % · 30 %** | 0,67 · 13 % · 2 % | 0,59 · 4 % |
| ghép khác bản ghi en (100 % AMI) | 51 | 0,58 · 12 % · 4 % | 0,59 · 12 % · 6 % | 0,79 · 14 % |
| ghép **cùng** bản ghi vi / en (đối chứng) | 50 / 50 | 0,61 / **0,43** | 0,57 / 0,50 | 0,57 / 0,59 |
| ghép **khác người** (mô phỏng) | 50 | **0,98 · 84 % · 68 %** | 0,88 · 46 % · 30 % | 0,60–0,73 |
| ghép **khác thiết bị** (mô phỏng: băng 300–3 400 Hz + nghiêng + RIR + Opus) | 80 | 0,96 · 79 % · 56 % | 0,97 · 89 % · 44 % | 0,67–0,70 |

- **Theo độ dài** (ghép khác bản ghi, 2 ngôn ngữ, `spk` thô so với âm cùng dải độ dài): < 0,5 s AUC 0,68 · 0,5–1,5 s 0,88 · ≥ 1,5 s 0,91. Với đoạn ≥ 1 s: TPR@5 % 79 %, và 69 % vượt **max của cả 92 tệp âm**. **Trung vị độ dài đoạn ghép là 0,52 s; 48 % ngắn hơn 0,5 s.**
- **Theo mức** (`spk`): thường 0,78 · kỹ 0,80 · vụng 0,77, tức «khớp âm sắc» của mức kỹ không xoá được `spk`. Mức kỹ lại hạ `ltas` 0,70 → 0,57.
- **Bù cho verify_v1** (ngưỡng ghép 99,5 % max tệp thật: vi 0,881, en 0,559; «bắt» = điểm vượt ngưỡng trong ±0,5 s quanh một biên). Ghép khác bản ghi: verify_v1 bắt 223/345, bỏ sót 122. Trong 122 ca bỏ sót, `spk` z vượt p99 tệp thật ở **34 %**, và ở **70 % với đoạn ≥ 1 s** (n 37). Trong ca verify bắt, tỉ lệ này là 22 %. Vậy tín hiệu **độc lập** với verify_v1, không trùng. Với ghép cùng bản ghi: 4–6 % (ngẫu nhiên).

### 4.2 Độ bền (ghép khác bản ghi, VSS 440 + AMI 128 trong bộ điều kiện; 20 / 20 mỗi ô; AUC `spk` z với âm **cùng điều kiện**)
| gốc (2 ngôn ngữ) | vang 0,3 | vang 0,6 | MP3 32k | AMR-WB 12,65 | Zalo | ghi cuộc gọi |
|---|---|---|---|---|---|---|
| 0,80 | 0,67 | 0,75 | 0,84 | 0,78 | 0,73 | 0,80 |

Tỉ lệ so mức gốc là ×0,84–1,05, trong khi verify_v1 dưới vang chỉ còn ×0,00–0,14. Đây là **điểm sáng duy nhất**: tín hiệu cấp đoạn sống qua vang / codec như cơ chế dự báo. Nhưng **null dịch theo điều kiện**: ở ngưỡng p95 của tệp gốc, tệp thật qua vang 0,3 s bị báo 20 %. Vậy cần hiệu chuẩn theo điều kiện. `ltas` thì **không bền**: vang 0,3 cho 0,50, Zalo 0,32.

### 4.3 Quét mù
- **LTAS quét mù** (mọi đoạn 0,3–5 s trên lưới 100 ms, max z): AUC tệp ghép khác bản ghi 0,55 / 0,52, cùng bản ghi 0,44 / 0,55, khác thiết bị mô phỏng 0,78–0,80. Biên argmax cách biên thật ≤ 0,5 s chỉ ở 26 % ca (cả hai biên 12 %). **Vô dụng làm bộ đề cử.**
- **CAM++ quét mù** (cửa sổ 1 s, bước 0,25 s, «cửa sổ lạc loài so với tâm các cửa sổ cách > 1,5 s», ≈ 250 tệp): **bị cắt sau 240 s, không ra số**. Đo riêng tốc độ: CAM++ sherpa-onnx 2 luồng mất 138 ms cho mỗi cửa sổ 1 s (RTF 0,14) và 707 ms cho 10 s (RTF 0,07). Máy 40 nhân đang chia sẻ, nên số có thể cao hơn máy sạch 2–5 lần. **Riêng một lượt nhúng đã chạm hoặc vượt ngân sách RTF 0,06 của P4**; quét trượt cần khoảng 0,5.

### 4.4 Đọc kết quả
1. AUC 0,84 ở vi **không phải** «cùng người, khác bản ghi». Toàn bộ 294 ca vi là **VSS**, nơi `person` = kênh talk show và donor lấy từ **tập khác** (khách mời khác). Rất có thể phần lớn là **khác người thật**, nhãn dữ liệu không phân biệt được. Bằng chứng: khác người mô phỏng cho 0,98, còn en (AMI: cùng người, khác buổi họp, **cùng phòng / thiết bị**) chỉ 0,58.
2. Với trường hợp đúng phạm vi P4 (lời **của chính người nói**), dữ liệu của nhóm cho tín hiệu ≈ 0: cùng bản ghi 0,52 (gộp), AMI khác buổi 0,58, xoá = 0 theo định nghĩa.
3. «Vân thiết bị» kiểu LTAS / trung bình cepstral chỉ thắng trên bộ **mô phỏng khác thiết bị**, và điều đó vòng tròn: bộ sinh lọc 300–3 400 Hz, nên LTAS bắt lại đúng thứ bộ sinh đã cài. Trên dữ liệu thật LTAS yếu (0,59–0,67) và không bền.
4. Khung XLS-R L12 PCA64 sẵn có **không mang** thông tin người nói (`xlsr` 0,59 vi, 0,60–0,73 khác người; tương quan với `spk` −0,19). Điều này giải thích vì sao `speaker_sim` trong 35 đặc trưng (đã đóng) không giúp: hỏng ở biểu diễn, không phải ở ý tưởng.

## 5. Khớp lỗ nào của P4
- **Nối khớp dạng sóng / sửa kiểu người**: chỉ phần **ghép khác bản ghi khác thiết bị, hoặc khác người**. Mối nối được làm mượt thế nào thì danh tính đoạn vẫn còn.
- **Vang, kênh ứng dụng**: tín hiệu `spk` giữ ×0,84–1,05, nhưng lại chỉ cho phần ghép khác nguồn.
- **Ghép vi**: trần lạc quan +≈ 0,01–0,015 7a. Tính: 22,6 % ghép vi là khác bản ghi × 35 % verify bỏ sót × 34 % bắt ở 1 % FPR, khi biết vị trí. Ở ngân sách 0,5 % và đề cử mù thì nhỏ hơn. en ≈ 0.
- **Không** khớp: xoá kỹ, ghép cùng bản ghi, tệp dài (nhiều lượt người nói tự nhiên làm null phình), vu oan VSS. VSS là talk show MC + khách, đổi người nói tự nhiên **chính là** dương giả của thước đo này.

## 6. Khác gì các hướng đã đóng
- `speaker_sim` trong «35 đặc trưng thêm» (đóng): cosine / Mahalanobis của **khung XLS-R PCA64** ±1 s trái / phải một đỉnh, không hiệu chuẩn độ dài. Ở đây dùng **nhúng SV học sẵn** (CAM++), so **trong đoạn vs ngữ cảnh**, hiệu chuẩn theo độ dài. Thăm dò cho thấy khác biệt thật: AUC 0,84 so với 0,59 trên cùng tệp.
- MFCC trung bình / sàn ồn 8 dải ±300 ms trong 44 đặc trưng verify_v1 là «vân kênh» cục bộ tại mối nối. LTAS cấp đoạn ở đây **không hơn**, nên phần vân thiết bị coi như đóng luôn.
- TRACE / đề cử tương đối (đóng): bước nhảy SSL khung kề. Đây là thống kê cấp đoạn trên nhúng người nói, nhưng bản quét mù chưa đo được.

## 7. Cách thử trong khung P4 (nếu vẫn muốn thử)
1. **Sửa dữ liệu trước, 0 GPU, 0,5 ngày.** Tách `ban_ghi_khac` VSS thành *cùng người* và *khác người*: gom cụm CAM++ trong từng tập VSS, hoặc lấy nhãn MC / khách nếu có. Nếu phần lớn là khác người thì 03 «lời chính người nói» đang lẫn ca ngoài giả định. Báo P0 qua `lanes/DE_XUAT/`.
2. **Ghi thật 1 người × 2 thiết bị** (việc người thật đã nêu trong CONTEXT: «ghi 1 người × 2 thiết bị»): phép thử duy nhất cho «cùng người khác thiết bị», vì bộ mô phỏng vòng tròn. Chỉ tiếp tục nếu `spk` z trên bộ này đạt AUC ≥ 0,8 ở đoạn ≥ 1 s.
3. Nếu qua (2), thêm **đặc trưng kiểm chứng viên một phía** tại đỉnh đề cử của fuse1. Tại đỉnh t, so CAM++([t, t+L]) và CAM++([t−L, t]) với nhúng tham chiếu của cả tệp, L ∈ {0,5; 1; 2} s, rồi z theo độ dài + điều kiện. Học HGB như verify_v1, **OOF 5 fold theo người nói**, ngưỡng 99,5 % tệp thật fold khác, chấm `ghep_thu` ngansach3 3 dòng (a / b / c VSS). Chỉ giới hạn top-2 đỉnh / tệp vì RTF.
4. Cột `doan_ghep` (cột 4) là chỗ hợp lý cho tín hiệu cấp đoạn. Hiện `fspl = 0`, muốn bật phải đề xuất P0.
5. Tiêu chí dừng: (b) 7a vi không tăng ≥ 0,01 hoặc vu oan (b) tăng → đóng.

## 8. Chi phí
- (1): 0,5 ngày CPU. (2): cần người + 2 thiết bị (Long / P2). (3): 1–2 ngày CPU, trích CAM++ cho khoảng 9 000 tệp × 2 đỉnh × 3 L. Ở RTF đo được thì khoảng 3–6 giờ CPU 2 luồng; GPU làm nhanh hơn.
- **RTF sản phẩm**: một lượt CAM++ đo được 0,07 trên 2 luồng (máy chia sẻ). Top-2 đỉnh × 2 phía × 1 s + 1 tham chiếu cho tệp 10 s cho khoảng 0,1–0,3. Nghĩa là **vượt ngân sách 0,06** trừ khi dùng mô hình nhỏ hơn (ECAPA c512 / ERes2Net-tiny, int8), lấy nhúng tầng khung một lần rồi pool theo đoạn (phải cắt đồ thị ONNX), hoặc chỉ chạy khi verify_v1 lưỡng lự.

## 9. Rủi ro
- **Đổi người nói tự nhiên** (talk show, họp, cuộc gọi) cho cùng chữ ký với ghép khác người. Phải có diarization hoặc chỉ dùng cho tệp một người, nếu không vu oan tăng đúng nguồn VSS.
- Đoạn chèn ngắn (trung vị 0,52 s) nằm dưới vùng SV tin được (≈ 1 s). Nửa số ca gần như mù.
- Bộ mô phỏng khác thiết bị vòng tròn. Số «khác người» nằm ngoài giả định 03 (lời của chính người nói), nên có thể không được tính vào 7a.
- Null dịch theo điều kiện (vang 0,3: 20 % dương giả ở ngưỡng gốc). Cần hiệu chuẩn theo kênh, mà K1 / P0 phải cho biết điều kiện.

## 10. Kết luận — **THẤP**
Nhúng người nói thật **có** tín hiệu cấp đoạn, độc lập với verify_v1 và bền dưới vang / codec (×0,84–1,05). Nhưng tín hiệu chỉ đáng kể khi đoạn chèn là **người khác** (0,98) hoặc **thiết bị khác mô phỏng** (0,96). Với lời của chính người nói (cùng bản ghi 0,52; khác buổi cùng thiết bị AMI 0,58; xoá = 0) thì không có. Thêm vào đó: nửa số đoạn ngắn hơn 0,5 s, quét mù chưa có cách rẻ (LTAS mù 0,55; CAM++ mù vượt ngân sách CPU), RTF một lượt ≈ 0,07 > 0,06, và đổi người nói tự nhiên gây vu oan. Trần lạc quan cho 7a vi ≈ +0,01. «Vân thiết bị» LTAS / cepstral trên dữ liệu thật: **đóng** (yếu, không bền, đã có dạng cục bộ trong 44 đặc trưng). Nên giữ lại hai việc: (a) kiểm nhãn `ban_ghi_khac` VSS (khả năng lẫn khác người — vấn đề dữ liệu, có ích kể cả khi bỏ hướng); (b) dùng `spk` z làm **dấu hiệu hồ sơ** (`signs.py`) cho ca khác người / khác thiết bị khi đã có đỉnh. Chỉ mở lại làm đặc trưng kiểm chứng viên nếu bộ ghi thật 1 người × 2 thiết bị cho AUC ≥ 0,8.
