# h09 — Sửa kiểu người: mối cắt TRONG khoảng lặng (T4.7, bậc «cắt giữa lặng» / «nối khớp»)

Agent nghiên cứu, 09/11/2026. Mã, log và số thô nằm ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h09/`: `p1_lang_xlsr.py` + `p1_model.py` (→ `p1_model.log`), `p2_dsp.py` + `p2_phan_tich.py` (→ `p2.log`), `p3_v.py` (→ `p3.log`), `p4_gop.py` (→ `p4.log`), `p5_nguong_tach.py` (→ `p5.log`), `p6_hop.py` (→ `p6.log`).

Mọi số «thăm dò» trong tệp này đều đo cùng một cách: CPU, `nice 19`, `OMP_NUM_THREADS=2`, tổng ≈ 13 phút. Dương lấy từ **`p4_catlang_A` (dev)**: 328 mối (xoá 112, ghép 216); 310 mối nằm trong lặng. Âm là **904 tệp thật nguyen_ban natvi / naten không VSS** (vi 304, en 600). Ngưỡng = p99,5 điểm max-cả-tệp trên tệp thật cùng ngôn ngữ, gộp fold, nên chỉ xấp xỉ `ghep_thu`. Mô hình học đều chạy GroupKFold 5 theo người nói. Tôi **không** dùng `p4_suatay_claude` hay catlang B. Lặng = chuỗi khung 10 ms dưới `nguong_lang`, dài ≥ 80 ms (cùng định nghĩa với `e2_sua_thuoc`).

**Kết luận một dòng.** Cắt giữa lặng chỉ còn để lại **dấu công cụ** (lỗ chữ V của fade: AUC 0,95; bước mẫu của cắt cứng: 0,83). Nó không để lại dấu vật lý của nền. Thông tin trong L12 không thành điểm vì mỗi tệp 9 s có **N ≈ 6–9 chỗ ngừng độc lập** (N hiệu dụng đo được 6,3–6,6). Muốn bắt 50 % ở 0,5 %/tệp thì AUC mỗi chỗ ngừng phải đạt **≈ 0,99**, trong khi probe L12 chỉ đạt 0,80 (quét) – 0,89 (biết vị trí). Hướng duy nhất có số dương là một **bộ dò chữ V chỉ chạy trong lặng, gộp với verify**. Trên catlang A, nó đưa xoá S3 từ 0 lên 30–33 %, toàn bậc xoá vi 0 → 8 %, en 11 → 18 %. Kết luận: **đáng thử (hẹp)**; các ý còn lại: **thấp**.

---

## 1. Chẩn đoán từ số có sẵn (lỗ nằm ở đâu, bao nhiêu điểm)

| quan sát | số | nguồn |
|---|---|---|
| T4.7 sửa tay vi / en | 0,16 / 0,43 (cần 0,60) | BRIEF §3 (chỉ trích) |
| catlang B xoá (verify_v1) | 0–12 %; S3 / S4 (điểm im nhất / crossfade) xoá 0 % ở seed A | `E2_SUA_THUOC.md` |
| xoakhop xoá | 4–7 % | BRIEF §3 |
| **verify_v1 trên mốc xoá natvi / naten, tách theo vị trí** (thăm dò `p5`: 700 tệp sửa không VSS, OOF `fcombo`, ngưỡng 0,5 %) | mối **trong lặng** chiếm 22 % (vi) / 25 % (en) và chỉ bắt được **7 % / 17 %**; mối **trong lời** bắt được **30 % / 30 %** | thăm dò |
| người sửa thật đặt mối trong lặng | 84–97 % | h01 / h16 |

Nghĩa là gì: verify_v1 yếu đi 2–4 lần khi mối rơi vào lặng. Người sửa thật lại gần như luôn cắt ở lặng. Riêng chỗ này đủ giải thích vì sao T4.7 thấp, nhất là vi. Bộ học natvi / naten đặt 75–78 % mối xoá trong lời, nên điểm OOF chính thức gần như không phản ánh chế độ «cắt trong lặng».

## 2. Mối cắt nằm trong lặng còn để lại gì (việc 1)

Thăm dò `p2`: đo **ở đúng vị trí mối**. Âm là tâm chỗ ngừng tự nhiên, lấy theo hai cách: (A) cùng tệp đã sửa (1 567 chỗ ngừng), (B) tệp thật cùng nguồn (6 422). AUC > 0,5 nghĩa là ở mối lớn hơn.

| kiểu nối (catlang) | n | lỗ V `dip` | gai LPC 12 `spike` | **liên tục tần thấp** (20–300 Hz, AR 6 ở 1 kHz) | bước mức −60 dB (GLR 5 ms) | bước DC (< 20 Hz) | độ dài lặng | độ dài / trung vị tệp |
|---|---|---|---|---|---|---|---|---|
| S1 cắt cứng ở tâm | 81 | 0,58 / 0,57 | **0,83 / 0,83** | 0,70 / 0,71 | 0,64 / 0,62 | 0,56 / 0,57 | 0,64 | 0,58 / 0,54 |
| S2 tâm + qua 0 + fade 64 mẫu | 80 | **0,95 / 0,94** | 0,58 | 0,62 / 0,64 | 0,66 | 0,57 | 0,65 | 0,59 |
| S3 điểm im nhất + fade 64 | 75 | **0,95 / 0,95** | 0,34 | 0,53 | 0,58 | 0,62 | 0,67 | 0,61 |
| S4 crossfade công suất 10 ms | 74 | 0,72 / 0,71 | 0,50 | 0,65 | 0,59 | 0,60 | 0,66 | 0,60 |
| mọi kiểu | 310 | 0,80 / 0,79 | 0,57 | 0,62 / 0,64 | 0,62 / 0,59 | 0,59 | 0,66 | 0,59 / 0,56 |

Ba đại lượng khác không mang tín hiệu: mức nền ở mối (0,41–0,47), tỉ lệ năng lượng 20–300 Hz trong lặng (0,53–0,55), và tone dừng / hum. Với tone, chỉ **2 %** số tệp thật có tone nổi ≥ 20 dB trên trung vị PSD của lặng (23 % ≥ 12 dB), nên pha hum gần như không có vật liệu để đo. Khớp với việc ENF đã đóng.

**Quét cả chỗ ngừng** (không biết vị trí; ngưỡng max-cả-tệp 0,5 %): mọi đặc trưng trên chỉ bắt được **0–3 %**, kể cả `dip` dù nó đạt 0,95 khi biết vị trí. Logistic gộp 8 đặc trưng cũng chỉ 0–2 %. Lý do là chỗ ngừng tự nhiên có đuôi: về 0 số, cổng nhiễu, tiếng tặc lưỡi. Ở 0,5 %/tệp, các đuôi đó vượt mọi mối.

Đọc tổng hợp:
- **Nền phòng (mức, phổ, DC, tần thấp, hum) không mang tín hiệu hữu dụng** khi xoá trong cùng bản ghi. Điều này khớp h02 (0,52–0,70) và Moussa 2022/24.
- Cái còn lại là **dấu công cụ**: lỗ V của fade (S2 / S3) và bước mẫu của cắt cứng (S1). Crossfade công suất (S4) và nối khớp dạng sóng gần như không để lại gì trong lặng (0,65–0,72 khi biết vị trí, ≈ 0 khi quét).
- Độ dài lặng: mối nằm trong chỗ ngừng dài hơn (0,64–0,67), nhưng phần lớn đến từ cách bộ sinh chọn lặng ≥ 80 ms ở cả hai đầu. Chuẩn hoá theo tệp thì chỉ còn 0,54–0,61. «Ghép hai nửa lặng» **không** tạo ra độ dài bất thường.
- Hơi thở bị cắt: không đo lại (h04 đã đóng, trần 11–20 %). Mối S1 / S2 cắt ở tâm lặng, còn hơi thở thường nằm ở nửa phải, trước câu mới, nên hơi thở thường **được giữ nguyên** (suy luận từ cách sinh).

## 3. Vì sao thông tin có ở L9 / L12 mà không thành điểm (việc 2)

**N (chỗ ngừng tự nhiên / tệp)**, thăm dò `p1`, 904 tệp thật không VSS, trung bình 9,3 s:

| | vi | en |
|---|---|---|
| chỗ ngừng / tệp: trung bình (trung vị, p90) | 8,7 (7, 18) | 6,3 (5, 12) |
| chỗ ngừng / phút | 56 | 40 |
| khung 20 ms trong lặng / tệp; mọi khung / tệp | 80 ; 465 | 67 ; 470 |
| α mỗi chỗ ngừng ở ngưỡng tệp 0,5 % (probe L12 chỉ lặng) | 0,076 % | 0,079 % |
| **N hiệu dụng = 0,5 % / α** | **6,6** | **6,3** |

N hiệu dụng xấp xỉ số chỗ ngừng. Như vậy các chỗ ngừng là những phép thử gần như độc lập, còn các khung trong cùng một chỗ ngừng thì tương quan với nhau. Với tệp 10 phút, N ≈ 400–560.

**AUC mỗi chỗ ngừng cần có** (binormal, phương sai bằng nhau; TPR ở FPR tệp 0,5 %):

| AUC chỗ ngừng | N = 7 (tệp 9 s) | N = 50 (1 phút) | N = 500 (10 phút) |
|---|---|---|---|
| 0,89 (E3 L9 / L12, đã khớp âm) | 7 % | 2 % | 1 % |
| 0,94 (E3 ghép L12) | 16 % | 6 % | 2 % |
| 0,97 | 30 % | 14 % | 5 % |
| 0,99 | **54 %** | 33 % | 16 % |
| 0,995 | 68 % | 47 % | 27 % |

**Kiểm bằng số thật** (`p1`, `p4`): probe L12 PCA 64 dạng E3 (ctx 5 phải − 5 trái; tâm − nền ±10), PCA 32, logistic, OOF theo người.

| bộ phát hiện | AUC (biết vị trí / quét) | xoá vi / en @0,5 % | ghép vi / en @0,5 % | xoá vi / en @5 % |
|---|---|---|---|---|
| mọi khung (đề cử cả lời) | 0,907 / — | 0 / 6 % | 2 / 6 % | 2 / 10 % |
| **chỉ lặng** (ứng viên = khung trong lặng) | 0,885 / **0,80** | 0 / 6 % | 5 / 7 % | 12 / 22 % |
| chỉ lặng + **đặc trưng hai nửa lặng** L12 (trung bình nửa trái − nửa phải trong lặng) | 0,865 / — | 0 / 3 % | 1 / 3 % | 0 / 7 % |
| chỉ lặng L12 + 6 đặc trưng DSP lặng (logistic) | — / 0,825 | 0 / 0 % | 1 / 0 % | 10 / 1 % |

Năm nguyên nhân, xếp theo độ lớn:
1. **Tỉ lệ nền** (đo được): mỗi tệp cần α mỗi chỗ ngừng ≈ 0,08 %. Mức này đòi AUC ≈ 0,99 để bắt được một nửa, nhưng probe đóng băng chỉ đạt 0,80–0,89. Đây là khoảng cách «giảm lỗi 10 lần», không phải «học thêm một chút».
2. **Mất vị trí:** AUC 0,885 khi biết vị trí tụt xuống 0,80 khi phải quét cả chỗ ngừng. Bộ phát hiện phải tự chọn khung, và khung xấu nhất của chỗ ngừng tự nhiên được tính vào âm.
3. **Đuôi âm cụ thể** (tệp vượt p99): en: voxp 4, edacc 2; chỗ ngừng gây báo dài **0,30 s** so với trung vị 0,15 s. vi: vox 2, celeb 1. Đuôi nằm ở các chỗ ngừng dài, ranh giới câu, đúng nơi người sửa hay cắt.
4. **«Chỉ lặng» giúp ở FPR 5 % nhưng không giúp ở 0,5 %:** xoá vi 2 → 12 %, en 10 → 22 % ở 5 %, nhưng 0–6 % ở 0,5 %. Thu hẹp ứng viên từ 465 xuống ≈ 7 phép thử độc lập không bù nổi việc mất ngữ cảnh lời.
5. **Đặc trưng hai nửa lặng làm hại** (xoá en @0,5 % 6 → 3 %). Hai nửa của cùng một bản ghi gần như cùng một quá trình nền (mục 2). Thêm chiều chỉ thêm phương sai.

**Ngưỡng tách lặng / lời trên verify_v1 hiện có** (`p5`, chi phí 0): en xoá, chia 0,25 % / 0,25 %. Mối catlang A tăng 11 → 18 %, mối natvi / naten trong lặng tăng 17 → 32 %, nhưng mối trong lời giảm 30 → 21 %. Tổng 7b en (373 mối) giảm **26,8 → 23,9 %**. vi: catlang 0 → 0 %. → **đổi chác, không lãi**.

## 4. Tài liệu (việc 3)

| nguồn | năm | kết quả chính | ý nghĩa / giấy phép |
|---|---|---|---|
| Moussa, Hirsch, Riess, [arXiv 2207.14682v4](https://arxiv.org/abs/2207.14682v4) | 2022, sửa 2024 | Nói thẳng: phân loại môi trường / thiết bị không tìm được mối khi nền tĩnh hoặc cùng thiết bị; dùng Capoferri làm baseline | Khớp mục 2: xoá trong cùng bản ghi không có dấu nền |
| Leonzio et al., *Audio splicing detection and localization based on acquisition device traces*, IEEE TIFS ([pdf](https://re.public.polimi.it/bitstream/11311/1246218/1/TIFS_Audio_Device_Splicing-11.pdf)) | 2023 | Vết model thiết bị (CNN) + gom cụm, định vị được nhiều mối | Chỉ dùng được khi khác model thiết bị; vô dụng cho xoá |
| Capoferri et al., theo dõi RT60 ([pdf](https://re.public.polimi.it/bitstream/11311/1169879/1/camera_ready.pdf)) | 2020 | RT60 đổi đột ngột ⇒ có mối | Cùng phòng thì không có gì để đo |
| Su et al., multistage filterbank spectral sketches, Multimedia Systems 30(2) ([x-mol](https://ma.x-mol.com/paper/1772655567575638016)) | 2024 | Ước nền trong vùng có lời, gộp quyết định; nhắm ghép dị nguồn kể cả khi SNR gần nhau | Dị nguồn; không có mã |
| Pan, Zhang, Lyu, local noise level ([pdf](https://cse.buffalo.edu/~siweilyu/papers/icassp12.pdf)) | 2012 | Mức nhiễu cục bộ đổi ⇒ mối | Nền tảng của mọi phương pháp «nhất quán nhiễu»; cần hai SNR khác nhau |
| Helffrich & Harrison, phase discontinuity ([link](https://labs.sonicfield.org/library/phase-discontinuity-detection-as-a-means-of-detecting-tampering-with-speech-reco)); AAFS 2011 / 2012 ([B18](https://www.aafs.org/sites/default/files/media/documents/AAFS-2011-B18.pdf), [B11](https://www.aafs.org/sites/default/files/media/documents/AAFS-2012-B11.pdf)) | 2011–2013 | Pha của tone dừng nhảy tại mối; AAFS: chưa có tiêu chí tách mối khỏi sự kiện tự nhiên | Cần tone: chỉ 2 % tệp của nhóm có (thăm dò) |
| PELM / AiEdit, [arXiv 2601.21463](https://arxiv.org/abs/2601.21463) | 2026 | Bộ phát hiện cấp khung bị giới hạn bản chất với xoá, vì nội dung đã mất | Cùng chẩn đoán; dùng audio-LLM (h19 đã đóng vì RTF) |
| WAFL, word-anchored temporal forgery localization, [arXiv 2603.06220](https://arxiv.org/abs/2603.06220) | 2026 | Đổi định vị từ hồi quy sang **phân loại cấp từ** + loss bất đối xứng cho mất cân bằng lớp | Ủng hộ ý «ứng viên = đơn vị ngôn ngữ / chỗ ngừng»; trang abstract không có số; giấy phép arXiv 1.0 (chỉ đọc) |
| HQ-MPSD, [arXiv 2512.13012](https://arxiv.org/abs/2512.13012) ([Zenodo](https://zenodo.org/records/17929533)) | 2025 | Mối đặt theo căn chỉnh cưỡng bức, có thêm nền; mọi detector SOTA tụt > 80 % khi chéo bộ | **CC BY 4.0**, nhưng là deepfake một phần (đoạn TTS), thuộc miền P5, không phải xoá lời thật |
| PartialEdit, [arXiv 2506.02958](https://arxiv.org/abs/2506.02958) | 2025 | Chỉ định vị thay thế; nói rằng định vị xoá «cần thiết kế riêng» | Không có lời giải cho xoá |
| Descript «match room tone» ([blog](https://descript.com/blog/article/match-room-tone)); DSU DAD-498 ([bài giảng](https://dsu-digital-sound-design.github.io/dad-498-audio-forensics/lectures/week-5/splices-and-edit-detection)) | — | Công cụ thương mại tự lấp room tone; chuyên gia soi sàn nhiễu, click, nhưng «không kỹ thuật nào chắc chắn» | Người sửa có công cụ thì xoá luôn dấu nền |

**Bằng chứng (tài liệu):** tôi không tìm thấy bài 2023–2026 nào phát hiện được **xoá trong cùng bản ghi** bằng tính nhất quán của room tone / nền / micro. Mọi phương pháp nhất quán nhiễu, thiết bị hay phòng đều cần hai nguồn khác nhau. ENF đã đóng. **Suy đoán của tôi:** với sửa kiểu người, trong lặng chỉ còn dấu công cụ (fade, cắt cứng); crossfade / lấp room tone xoá luôn cả dấu đó.

## 5. Ý tưởng (xếp hạng)

| # | ý | kết luận |
|---|---|---|
| **A** | **Kênh «dấu công cụ trong lặng»**: bộ dò chữ V tuyến tính chỉ trong lặng, lọc chuỗi số 0, gộp với verify | **đáng thử (hẹp)** |
| B | Đầu MIL «chỉ lặng» trên biểu diễn FT-3r D′ (không phải L12 đóng băng), loss max-trên-chỗ-ngừng cấp tệp | thấp |
| C | Ngưỡng tách lặng / lời | thấp (đã đo: đổi chác) |
| D | Liên tục tần thấp, độ dài / hai nửa lặng, pha hum, bước DC | thấp (đã đo) |

### A — Kênh dấu công cụ trong lặng
**Cơ chế.** Fade-ra / fade-vào (4–20 ms) để lại một lỗ hình chữ V **tuyến tính** trong bao năng lượng nền. Chỗ trũng tự nhiên thì ngắn và không tuyến tính. Bộ dò: bao |x| 1 ms; đáy cục bộ ở 3 độ rộng L ∈ {4, 10, 20 ms}; nhận khi tương quan giữa bao và |t − t₀| trên ±L ≥ 0,8. Loại cửa sổ có chuỗi số 0 ≥ 1 ms (cổng nhiễu / im số). Điểm = độ sâu (dB) so với trung vị của chỗ ngừng. Chỉ quét bên trong lặng.

**Bằng chứng (thăm dò `p3`, `p6`)**, catlang A, ngưỡng tệp thật p99,5 (vi 24,8 dB, en 25,6 dB):
- V một mình @0,5 %: S1 3 / 0 %, S2 12 / 6 %, **S3 34 / 22 %**, S4 3 / 0 % (vi / en). Định vị ±100 ms, mỗi kiểu n = 32 / 50 mối.
- **Gộp OR với verify_v1 (`fcombo`), chia ngân sách 0,25 % + 0,25 %:**

| | verify_v1 0,5 % | verify 0,25 % + V 0,25 % |
|---|---|---|
| xoá vi: S3 / toàn bậc (n 40) | 0 % / 0 % | **30 % / 8 %** |
| xoá en: S3 / toàn bậc (n 72) | 0 % / 11 % | **33 % / 18 %** |
| ghép vi / en (n 88 / 128) | 18 % / 19 % | 19 % / 20 % |
| FPR tệp thật (hợp) | 0,66 % / 0,50 % | 0,66 % / 0,67 % |

FPR hợp hơi vượt 0,5 % là do lượng tử hoá với n = 304 / 600 (lệch 1 tệp). Muốn chính xác phải chỉnh lại trong `ghep_thu`.

**Khác h01 / h02 / E5.** h02 dùng luật V (bề rộng < 40 ms, lọc chuỗi 0), cho vào `signs.py`, không vào cột. Ở đây thêm **kiểm hình dạng tuyến tính** (r ≥ 0,8, 3 độ rộng). Chỉ riêng `dip` mà không kiểm hình dạng thì khi quét chỉ bắt 0–3 % (bảng mục 2); có kiểm hình dạng thì S3 lên 22–34 %. Đây cũng là lần đầu **đo gộp với verify ở ngân sách cấp tệp** trên bậc cắt-giữa-lặng.

**Cách làm trong khung P4.**
- (1) Mô-đun `experts/P4/v_lang.py` gồm dò lặng của `e2_sua_thuoc` + vscore. Ra cột điểm khung (xoá; với ghép thì đưa vào khi hai đỉnh V cách nhau ≤ 5 s). Không học gì, nên OOF chính là điểm. Ngưỡng do `ghep_thu` tính theo fold.
- (2) Gộp, theo một trong hai cách:
  - (a) max sau hiệu chuẩn, chia ngân sách f03 thành verify 0,3 / 0,25 % + V phần còn lại;
  - (b) tốt hơn: thêm đáy V làm ứng viên (hợp với đỉnh fuse1) và thêm 2 cột (độ sâu V, r) vào HGB của verify, giữ nguyên một ngân sách. Cách này giống `--ft-dt`, là đường ensemble-as-features đã thắng.
- (3) Mở rộng bank hình fade (tuyến tính / cos / log, 4–40 ms), vì Audition / Reaper mặc định fade cong. Thêm nhánh «gai mẫu cô lập» cho S1 cắt cứng: `spike` đạt 0,83 khi biết vị trí nhưng 0 % khi quét do lẫn tiếng tặc lưỡi. Có thể loại click bằng điều kiện «bao ±2 ms quanh gai không tăng». Chưa đo.
- RTF: `p3` xử lý ≈ 10 400 s âm thanh trong 70 s, kể cả đọc wav và dò lặng, Python một tiến trình → **RTF ≈ 0,007** (≤ 0,06).

**Ước lượng tăng.**
- Có căn cứ (catlang A dev, n nhỏ, CI ± 8–10 điểm): bậc cắt giữa lặng, xoá vi **+8**, en **+7** điểm; riêng kiểu fade-điểm-im (S3) **+30** điểm. Ghép +1.
- Suy đoán: T4.7. Theo h02, quy trình Claude có khoảng 50 % ca fade 10 ms hai mép. Nếu các ca đó giống S3 thì T4.7 có thể +5…+15 điểm; nếu fade cong / crossfade thì ≈ 0. Không đo được theo luật §6.2.
- 7a / 7b natvi / naten: nếu chia ngân sách (a), 7b vi (b) có thể giảm khoảng 0,01–0,02. Đây là ngoại suy từ `NGANSACH_CHAT.md`: f03 0,5 → 0,4 % làm 7b (b) giảm −0,009. Cách (b) có thể ≈ 0 nhưng chưa đo.

**Chi phí:** 1 ngày CPU (mô-đun, OOF natvi / naten + 15 bộ P4, `ghep_thu`, 3 dòng vi + en thô), **0 GPU**. Cách (b) thêm 0,5 ngày: trích lại đặc trưng verify cho ứng viên V.

**Rủi ro.**
- Khớp bộ sinh: catlang dùng fade `linspace` đúng tuyến tính, nên kết quả có thể lạc quan so với người thật.
- Chết khi có ồn ≥ 30 dB hoặc vang (h02: ×0,07 / ×0). Không giúp T4.5.
- Âm giả: noise gate có ramp, DTX / comfort noise của kênh ứng dụng. Phải chấm `p4_dieukien_kenh` và YODAS2 / ICSI.
- Bằng 0 với crossfade / nối khớp (S4, xoakhop).

**Cổng đo.**
1. catlang A (dev): xoá S2 + S3 ≥ +15 điểm ở FPR hợp ≤ 0,5 % trên tệp thật không VSS.
2. natvi / naten: 7a / 7b dòng (b) và en không giảm quá 0,005; vu oan vi (b) ≤ 5 / 570, en thô 0 / 53.
3. xoakhop / khacnguoi: không đổi (kiểm chéo, V phải ≈ 0).
4. Sau cùng mới báo `p4_dieukien` (×), catlang B, T4.7.

Trượt 1 hoặc 2 thì chỉ giữ cho `signs.py`.

### B — Đầu MIL «chỉ lặng» trên FT-3r D′
**Cơ chế.** Mục 3 cho thấy AUC mỗi chỗ ngừng cần 0,99. Probe L12 đóng băng chỉ đạt 0,80–0,89. Lần duy nhất thông tin trong lặng biến thành điểm là khi **học lại cả SSL** với dữ liệu cắt-giữa-lặng: D′ đưa catlang B ghép vi 10 → 25 % (5 fold, `FT3_SO_5F.md`), và ở pilot fold 0 xoá vi 17 → 33 %. Đề xuất: lấy biểu diễn D′ (hoặc ensemble 5 thành viên), ứng viên = các chỗ ngừng. Loss = max điểm trên mọi chỗ ngừng của một tệp thật phải thấp hơn điểm ở mối (MIL / ranking cấp tệp), học trên tập sinh **không giới hạn** (S1–S4 + `rut_lang` làm âm khó, người nói nhóm H). Đầu ra dùng làm cột đặc trưng cho verify.

**Khác E3 bước 2:** E3 bước 2 là loss đuôi trên L12 đóng băng, quét mọi khung. Ở đây ứng viên chỉ là chỗ ngừng (N ≈ 7), biểu diễn đã tinh chỉnh, và mục tiêu khớp đúng phép thử max-cả-tệp.

**Chống lại:** probe «chỉ lặng» của tôi trên L12 đóng băng chỉ cho 0–7 % ở 0,5 %; thêm hai nửa lặng còn hại. Cần GPU ≈ 2–4 giờ (trích biểu diễn D′ ở chỗ ngừng; đầu nhỏ). Ước lượng tăng: không có căn cứ trực tiếp, binormal cho thấy cần nhảy AUC +0,1. → **thấp**. Chỉ làm nếu A qua cổng và còn ngân sách GPU.

### C — Ngưỡng tách lặng / lời (đã đo, `p5`)
Đổi 7b trong lời lấy catlang (7b en 26,8 → 23,9 %). **Đóng.**

### D — Nền phòng (đã đo, `p2`)
- Liên tục tần thấp: AUC 0,62–0,71 khi biết vị trí, 0 % khi quét.
- Bước mức −60 dB: 0,55–0,66.
- DC: 0,56–0,62.
- Độ dài / hai nửa lặng: 0,54–0,67.
- Hum: 2 % tệp có tone.

Cùng kết luận với h02 và tài liệu. **Đóng**, không mở nhánh.

## 6. Khác gì các hướng đã đóng
- h01 / h02 (khoảng lặng, sàn nhiễu): tôi đo lại cùng họ đặc trưng nhưng có thêm (i) **N hiệu dụng** và bảng AUC → TPR, giải thích bằng số vì sao AUC 0,8–0,9 vẫn cho 0 %; (ii) tần thấp, DC, GLR −60 dB, tone, độ dài tương đối (mới, đều thấp); (iii) bộ V **có kiểm hình dạng**, gộp với verify ở ngân sách tệp (mới, dương).
- E3 bước 1 / 2: lần đầu đo probe L12 **ở ngân sách cấp tệp** với âm = mọi chỗ ngừng (E3 chỉ đo AUC với âm khớp). Kết quả: chỉ-lặng ≈ mọi-khung ở 0,5 %.
- «Siết ngưỡng (chỉ đổi điểm vận hành)»: ý C khác ở chỗ ngưỡng phân tầng theo vị trí. Đã đo, cũng chỉ là đổi chác.

## 7. Kết luận
- **Rất hứa hẹn:** không có.
- **Đáng thử (hẹp): A**, kênh dấu công cụ chữ V trong lặng gộp với verify. +7–8 điểm bậc xoá cắt-giữa-lặng, +30 điểm kiểu fade-điểm-im; T4.7 có thể +5…+15 nếu người sửa dùng fade tuyến tính; 0 GPU, RTF 0,007.
- **Thấp:** B (MIL chỉ lặng trên FT-3r). **Đóng:** C, D.
- Trần cần nói rõ: với crossfade công suất / nối khớp dạng sóng / lấp room tone đặt trong lặng, tôi không tìm thấy dấu vật lý nào đo được trong lặng (0,65–0,72 khi biết vị trí, ≈ 0 khi quét). Thông tin ngữ cảnh L12 chỉ đạt AUC 0,8–0,9, trong khi ngân sách cấp tệp đòi ≈ 0,99. Bậc xoá «nối khớp» 4–7 % sẽ khó nhích bằng cách làm việc trong khung hiện tại.

## 8. Pha C1 (09/11, chạy thật) — bộ dò chữ V thành cột, gộp t5

**Làm gì.** Viết module mới `experts/P4/lo_chu_v.py` (`tinh | gop | do | selftest`; không sửa tệp có sẵn). Cấu hình **khoá trước** theo thăm dò `p3` trên catlang A (dev):
- lặng: `nguong_lang`, ≥ 80 ms;
- dò V: L = 4 / 10 / 20 ms, r ≥ 0,8, loại chuỗi 0 ≥ 1 ms; mỗi chỗ ngừng giữ đáy sâu nhất, ghi vào khung đáy ±1;
- gộp: xoá = max(t5_xoá, thr_t5 · V / thr_V), mỗi nguồn ngưỡng p99,8 (0,2 %) max-cả-tệp trên tệp thật goc (vi không VSS).

Điểm khung tính cho 9 010 tệp natvi / naten goc và 16 bộ, CPU 4 tiến trình, nice 19. Kết quả ghi ra:
- `experts/P4/oof/lo_chu_v.pkl`, `lo_chu_v_<bo>.pkl` ({id: (T,)}, đơn vị dB);
- `t5v.pkl` (cột 0 = ghép t5 nguyên, cột 1 = xoá gộp);
- `t5v_<bo>.pkl` và `t5x_<bo>.pkl` (đối chứng). Ở bộ báo, cột 0 = ghép fcombo, vì không có `vfdt5_<bo>`; cột xoá = tb 7 bản verify = xoá t5;
- ngưỡng ở `oof/t5v_nguong.json`.

**Số thăm dò proxy** (`experts/P4/dem/LO_CHU_V.md`). Ngưỡng 0,4 % max-cả-tệp, gộp fold, nên chưa phải `ghep_thu`. Mỗi ô là t5 → t5v.

| phép đo | vi | en |
|---|---|---|
| bắt mốc xoá natvi / naten (proxy 7b) | 29,5 → **24,7 %** (không VSS 29,2 → 23,8) | 24,6 → **18,4 %** |
| vu oan VSS dòng (c) / nguồn en thô | 9,5 → 7,5 % | ami 0 → 0; edacc 0 → 0,5 % |
| catlang B xoá: toàn bậc; S3 | 28 → 25 %; 50 → 38 % (n 8) | 0 → 7,5 %; 0 → 30 % (n 10) |
| xoakhop xoá | 6,5 → 4,3 % | 4,9 → 4,9 % |
| suatay_mophong xoá | 0 → **38 %** (n 13) | 3 → **19 %** (n 36) |
| vangtruoc xoá (fade 20 ms) | 0 → 50 % (n 4) | 14 → 29 % (n 14) |
| tệp dài dev xoá / vu oan (ngưỡng clip, không lencal) | 8 → 16 % / 3,8 → 7,7 % | 5 → 5 % / 0 → 0 |
| vu oan khác | dieukien 3,0 → 1,9 %; datahive 0,9 → 1,7 % | dieukien 0,2 → **1,8 %**; ICSI 0 → 2 %; catlang B rut_lang 0 → 13 % |
| **T4.7 `p4_suatay_claude`** (chỉ báo, sau khi khoá) | 19 → 15 % (n 26) | 22 → 22 % (n 27) |

**Đọc số.**
- Gộp max làm ngưỡng 0,4 % của cột gộp nâng lên đúng mức 0,2 % của t5 (vi 0,617 → 0,709, en 0,834 → 0,882). Nửa ngân sách nhường cho V gần như bị phí, vì mốc natvi / naten nằm trong lời, không có chữ V. Kết quả: 7b proxy **−5…−6 điểm**.
- Phần lợi chỉ có ở sửa kiểu fade tuyến tính (suatay_mophong, catlang S3, vangtruoc F). T4.7 không nhích, nên sửa tay của Claude không chứa nhiều fade tuyến tính trong lặng mà bộ dò bắt được. Ước lượng «+5…+15» ở §5 là **sai**.
- Vu oan tăng ở kênh / điều kiện (dieukien en, ICSI) và ở bản sinh đôi rút lặng.

**Kết luận pha C1: KHÔNG QUA cổng** (7b giảm > 0,005, vu oan en tăng). Không đề xuất thay t5. Chữ V chỉ giữ làm dấu hiệu `signs.py`. Hướng A chuyển thành **thấp / đóng như một cột điểm**. Không dò lại tỉ lệ ngân sách (0,1 + 0,3 …) trên các số này, vì như vậy là chọn trên bộ báo.

**Lệnh xác nhận chính thức (người điều phối chạy):**
```
bash .tmp_v6/wf/run_serial.sh .venv/bin/python -m v6.product.ghep_thu --name p4_t5v --col ghep=experts/P4/oof/t5v.pkl:0 --col xoa=experts/P4/oof/t5v.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025
.venv/bin/python -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_t5v --f03 0.004 --out experts/P4/dem/bao_3_dong_p4_t5v_ns004.md
.venv/bin/python -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_p4_t5v --f03 0.004
```
So với `ghep_thu_p4_t5_ns004` (vi (b) 0,662 / 0,401, en 0,825 / 0,408).
