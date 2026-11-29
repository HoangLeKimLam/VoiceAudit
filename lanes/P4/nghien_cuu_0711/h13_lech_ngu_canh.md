# h13 — Lệch giữa đoạn dán và ngữ cảnh hai bên (mức, LTAS, tốc độ nói, quãng cao độ, độ vang)

> Agent h13, đợt nghiên cứu 07/11/2026. Số thăm dò ở §4 là **thăm dò** (CPU, 2 luồng, ≈ 7 phút), không phải số chính thức. Không dùng `p4_suatay_claude`, không mở bộ nghe mù.
> Mã + số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h13/` (`feat.py`, `ana.py`, `ana2.py`, `ana_1000.txt`, `ana2_1000.txt`).

**Kết luận một dòng: THẤP.** Kể cả khi cho biết trước đúng hai biên của đoạn dán, dấu hiệu «đoạn giữa khác cả hai bên» chỉ đạt AUC 0,69 (vi) / 0,63 (en). Ở FPR 1 % trên đoạn giả, nó bắt 5 % / 4 %. Trong các ca `verify_v1` trượt, nó bắt 2 %. Ghép kỹ (vi), đúng chỗ đang hụt, chỉ đạt AUC 0,63.

## 1. Ý tưởng
Với thay / chèn (đoạn ≤ 5 s lấy từ chỗ khác), dùng **phép thử vùng kiểu A|B|A**: đo đoạn giữa hai biên ứng viên M = [s, t] và hai bên L = [s − 2 s, s], R = [t, t + 2 s] trên 8 trục. Các trục gồm mức lời (P90 dB), LTAS 40 mel đã trừ trung bình, độ nghiêng phổ, trung vị và quãng F0 (bán cung), tốc độ âm tiết, độ dốc tắt sau đỉnh năng lượng (đại diện cho vang), sàn nhiễu P10, và trung bình khung XLS-R L12. Tín hiệu cần tìm là M khác cả L lẫn R, trong khi L và R giống nhau. Điểm này là **điểm vùng** (cột `doan_ghep`, cột 4 đang tắt), không phải điểm biên.

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót)
- `verify_v1` so **trái và phải của từng biên riêng lẻ** (44 đặc trưng hai phía, cửa ngắn). Một chỗ ngừng tự nhiên, như hết câu hay đổi ngữ điệu, cũng tạo chênh trái/phải, nên biên yếu bị chìm.
- Phép A|B|A thêm hai ràng buộc mà một biên đơn không có. (i) Hai bên phải **giống nhau**: thay đổi tự nhiên thường đi một chiều A→B, còn ít khi A→B→A trong ≤ 5 s. (ii) Thống kê lấy trên **cả đoạn** chứ không chỉ cửa 20–50 ms quanh mối.
- Kỳ vọng tài liệu: khi donor đến từ phòng hoặc thiết bị khác (`ban_ghi_khac`), mức, LTAS và vang khác nhau theo cả vùng, và tín hiệu này sống qua codec vì là thống kê dài (Zhao 2014, Leonzio 2023). Tốc độ nói và quãng F0 thì đổi theo ngữ cảnh câu ngay cả khi cùng bản ghi.
- **Điểm yếu cơ chế (đã kiểm ở §4):** trong natvi, 79 % đoạn dán tiếng Việt là `cung_ban_ghi` (446/568 ở mẫu thăm dò), tức cùng phòng, cùng micro, cùng phiên. Mức «kỹ» còn chủ động `khop_am_sac`, `khop_am_luong_lan_can`, `room_tone_ca_tep`, nghĩa là bộ sinh đã xoá đúng các trục này. Như vậy phép thử vùng chỉ còn ăn vào ca dễ (vụng, khác bản ghi), mà ca dễ thì `verify_v1` đã bắt được.

## 3. Bằng chứng (tài liệu + mã)
| nguồn | năm | nội dung, số chính | liên quan |
|---|---|---|---|
| Capoferri, Borrelli, Bestagini… «Speech audio splicing detection and localization exploiting reverberation cues», WIFS — [PDF](https://re.public.polimi.it/bitstream/11311/1169879/1/camera_ready.pdf) | 2020 | Ước RT60 mù theo cửa, bất nhất RT60 → nối. Moussa đo lại trên dữ liệu không ràng buộc: **top-1 chỉ 4,9–6,8 % @ 0,5 s** (`nghien_cuu_2510/truc2` A5) | Trục vang theo vùng; số độc lập rất thấp |
| Zhao, Chen, Wang, Malik — [arXiv 1411.7084](https://arxiv.org/abs/1411.7084) (bản MTAP 2017) | 2014 | Chữ ký môi trường (độ lớn CIR + nhiễu nền) theo khung, so với trung bình chạy; 60 bản ghi; bền MP3 ≥ 32 kbps | Bản «so với ngữ cảnh» của LTAS / sàn nhiễu; chỉ cho donor **khác môi trường** |
| Pan, Zhang, Lyu, ICASSP — [PDF](https://cse.buffalo.edu/~siweilyu/papers/icassp12.pdf) | 2012 | Mức ồn cục bộ (kurtosis dải); thất bại khi hai nguồn cùng mức ồn | Sàn nhiễu theo vùng; `verify_v1` đã có sàn nhiễu 8 dải theo biên |
| Leonzio, Cuccovillo, Bestagini… TIFS — [PDF](https://re.public.polimi.it/bitstream/11311/1246218/1/TIFS_Audio_Device_Splicing-11.pdf) | 2023 | Vết thiết bị theo cửa → định vị nhiều điểm nối; bộ dữ liệu không công bố | Chỉ cho donor **khác thiết bị** |
| Moussa, Hirsch, Riess — [arXiv 2207.14682](https://arxiv.org/abs/2207.14682) | 2022–24 | Ca cùng phòng / khan âm khó nhất, ≈ 17–21 % | Xác nhận: cùng môi trường thì trục môi trường không còn gì |
| Maciejewski — «Single-microphone… localization from reverberation late tail», [arXiv 2605.09627](https://arxiv.org/abs/2605.09627) | 2026 | Bộ lọc WPE (đuôi vang muộn) theo đoạn → LLR «cùng vị trí». DER WHAMR! 7,8 % (x-vector 3,6 %); AMI cửa 30 s 33,4 % (x-vector 23,6 %); lỗi gần như không tương quan với x-vector | Đây là «vân tay phòng theo đoạn» hiện đại nhất tôi tìm được, nhưng cần đoạn **dài hàng giây** và **khác vị trí**. Đoạn dán P4 dài trung vị 0,6 s, đa số cùng bản ghi |
| DKU-DukeECE, ADD 2023 track 2 — [arXiv 2308.10281](https://arxiv.org/abs/2308.10281) | 2023 | Dò biên + bộ phân loại khung chấm lại **vùng đã định vị**; F1 60,7 %, sentence acc 82,2 % | Công thức «biên rồi chấm vùng» thắng ADD23, nhưng phần chấm vùng bắt **nội dung giả (TTS)**, không bắt lệch ngữ cảnh thật–thật |
| Survey He+ — [arXiv 2506.14396](https://arxiv.org/abs/2506.14396) | 2025 | Bốn họ: xác thực khung, nhận biên, bất nhất khung (PET: tương đồng khung–khung của thành phần cao tần), đa phương thức | Không họ nào dùng phép thử vùng A\|B\|A tường minh cho thật–thật |
| Xue+ PELM / AiEdit — [arXiv 2601.21463](https://arxiv.org/abs/2601.21463) | 2026 | Loss «nhất quán âm học» đẩy đoạn thường / đoạn lạ xa nhau; nói rõ sửa end-to-end giữ nhất quán âm học cao | Sửa neural, không phải cắt–dán thật |
| Ngữ âm pháp y (so sánh người nói) | 2016–2023 | Articulation rate phân biệt kém vì biến thiên trong cùng người (một nghiên cứu báo EER ≈ 0,35, Cllr ≈ 0,97 — *tóm tắt từ kết quả tìm kiếm, chưa đọc toàn văn*); LTAS ổn định trong phiên, đổi giữa phiên | Giải thích vì sao tốc độ nói và F0 vô dụng trong cùng bản ghi |

**Mã mở:** không có repo nào làm đúng phép thử A|B|A cho ghép thật–thật. Công cụ đủ dùng đã có trong `.venv`: `pyworld`, `librosa`, `parselmouth`. Nếu muốn thử vân tay WPE thì có `nara_wpe` (MIT, chưa cài).

*Phân biệt:* các số ở bảng trên là của tài liệu. Phần nói «lệch ngữ cảnh sẽ bắt được ca `verify_v1` trượt» là **suy đoán của tôi**, và §4 bác nó trên dữ liệu nhóm.

## 4. Thăm dò (CPU, `OMP_NUM_THREADS=2`, ≈ 7 phút; thăm dò, không phải số chính thức)
**Dữ liệu:** natvi / naten, `cfg = goc`. Lấy ngẫu nhiên (seed 0) 1 000 tệp ghép thuộc 6 loại `ghep_{thay,chen}{,_ky,_vung}` và 500 tệp `nguyen_ban`.
- **Dương:** đoạn dán thật [start, end] từ manifest (**biên đúng, cho trước = cận trên**).
- **Âm:** 3 đoạn giả mỗi tệp thật. Hai biên đặt tại cực tiểu năng lượng (chỗ ngừng tự nhiên, như người cắt ở chỗ lặng). Độ dài lấy theo phân bố đoạn dán cùng ngôn ngữ.
- Sau khi bỏ đoạn thiếu lời: 568 / 753 (vi), 413 / 718 (en). Trung vị độ dài 0,61 s / 0,68 s; riêng độ dài cho AUC 0,44 / 0,47, nên độ dài không làm lộ nhãn.
- **Bắt:** điểm vượt phân vị 99 % hoặc 95 % của đoạn giả cùng ngôn ngữ. **verify bắt:** max cột ghép `oof_verify_v1.pkl` trong [s − 0,5; t + 0,5] ≥ ngưỡng 0,5 % tệp thật cùng ngôn ngữ, fold khác.

**AUC từng dấu hiệu** (dạng `min` = min(d(M,L), d(M,R)); dạng `aba` = min − d(L,R)):

| dấu hiệu | vi `min` / `aba` | en `min` / `aba` |
|---|---|---|
| mức lời P90 | 0,568 / 0,543 | 0,564 / 0,555 |
| LTAS 40 mel | 0,633 / **0,665** | 0,570 / **0,599** |
| độ nghiêng phổ | 0,584 / 0,600 | 0,497 / 0,547 |
| trung vị F0 | **0,672** / 0,613 | 0,556 / 0,570 |
| quãng F0 (P90 − P10) | 0,519 / 0,507 | 0,533 / 0,554 |
| tốc độ âm tiết | 0,575 / 0,568 | 0,521 / 0,535 |
| vang (độ dốc tắt) | **0,481 / 0,515** | 0,493 / 0,504 |
| sàn nhiễu P10 | 0,579 / 0,596 | 0,564 / 0,531 |
| XLS-R L12 trung bình (cos) | **0,667** / 0,602 | 0,586 / 0,557 |

**Kết hợp** (hồi quy logistic, OOF theo fold người nói):

| nhóm | vi AUC · bắt@FPR 1 % · @5 % | en AUC · @1 % · @5 % |
|---|---|---|
| mức + LTAS + sàn | 0,639 · 0,04 · 0,12 | 0,612 · 0,01 · 0,14 |
| F0 + tốc độ + vang | 0,633 · 0,02 · 0,14 | 0,589 · 0,03 · 0,09 |
| XLS-R | 0,670 · 0,03 · 0,12 | 0,588 · 0,03 · 0,10 |
| **tất cả** | **0,694 · 0,05 · 0,15** | **0,632 · 0,04 · 0,14** |

**Theo nhóm** (vi, LR «tất cả»):

| nhóm | n | AUC | bắt @1 % / @5 % | verify bắt | trong ca verify trượt: bắt @1 % / @5 % |
|---|---|---|---|---|---|
| thường | 313 | 0,697 | 0,04 / 0,16 | 0,58 | 0,02 / 0,15 (n 130) |
| **kỹ** | 151 | **0,631** | 0,01 / 0,09 | 0,25 | **0,01 / 0,09** (n 114) |
| vụng | 104 | 0,779 | 0,11 / 0,19 | 0,68 | 0,03 / 0,09 (n 33) |
| cùng bản ghi | 446 | 0,684 | 0,03 / 0,12 | 0,48 | 0,02 / 0,09 (n 232) |
| khác bản ghi | 122 | 0,731 | 0,11 / 0,26 | 0,63 | 0,02 / 0,22 (n 45) |
| đoạn < 0,5 s | 286 | 0,739 | 0,06 / 0,17 | 0,58 | 0,04 / 0,15 |
| đoạn ≥ 1,5 s | 74 | 0,625 | 0,03 / 0,12 | 0,32 | 0,00 / 0,06 |

Tiếng Anh tương tự: kỹ 0,615; trong 93 ca verify trượt bắt 0,02 / 0,08.

**Giá trị cộng thêm trên verify_v1** (cùng tập đoạn thật / giả; LR [logit verify] so với LR [logit verify + 19 dấu hiệu]):
- vi: AUC 0,964 → 0,969. Bắt @FPR 1 %: 0,676 → 0,720, nhưng 1 % chỉ là ≈ 7 đoạn giả nên số này nhiễu. Bắt @5 %: 0,864 → **0,852**.
- en: AUC 0,987 → 0,991. Bắt @1 % giữ nguyên 0,923.
- → Phần cộng thêm nằm trong nhiễu, và đây vẫn là **biên đã cho đúng**.

**Đọc:**
1. **Vang theo vùng: không có tín hiệu** (AUC 0,48–0,52). Hợp với 79 % donor cùng bản ghi.
2. Trục mạnh nhất là **LTAS dạng A|B|A** (0,665 vi) và **trung vị F0** (0,672 vi). F0 có thể chỉ phản ánh thanh điệu của 1–2 âm tiết dán (đoạn < 0,5 s lại có AUC *cao hơn*). Mặt khác, fade 20–50 ms chiếm phần lớn một đoạn ngắn, nên một phần tín hiệu ở đoạn ngắn có lẽ là **dư vết mối** chứ không phải lệch ngữ cảnh. Cả hai cách giải thích đều không phải cơ chế mới.
3. Kỹ chỉ đạt 0,63 / 0,62 vì bộ sinh đã khớp âm sắc và âm lượng lân cận, đúng như dự báo ở §2.
4. Ở điểm vận hành, thăm dò cho 1–5 % @1 %. Trên thực tế còn tệ hơn: biên phải lấy từ đề cử. Với ≤ 8 đỉnh mỗi tệp sẽ có tới 28 cặp, nên FPR mỗi cặp phải ≲ 0,02–0,05 % mới giữ được 0,5 % mỗi tệp.

## 5. Khớp lỗ nào của P4
Trên giấy, hướng này nhắm vào **ghép kỹ vi** (`ghep_vi`; 25–31 %, kiểu người 15–29 %) và **kênh ứng dụng** (thống kê vùng dài, có thể sống qua codec). Đo được thì không khớp lỗ nào: kỹ AUC 0,63, và trong ca verify trượt chỉ bắt 1–2 % @1 %. Hướng không giúp **xoá** vì xoá không có đoạn giữa. Nó cũng không giúp **vang**, vì vang chung phủ cả ba cửa như nhau.

## 6. Khác gì các hướng đã đóng
- *Ngôn điệu / nhịp nói (§19.E, 12 đặc trưng):* các đặc trưng đó là **hai phía của một biên**. Ở đây là phép thử **vùng ba cửa** có ràng buộc L ≈ R. Cơ chế khác, nhưng các trục F0 và tốc độ trùng nhau, và kết quả cũng yếu như vậy.
- *35 đặc trưng tay (giống người nói, sàn nhiễu…) và 44 đặc trưng `verify_v1`:* cũng là thống kê theo biên. Phép thử A|B|A chưa từng được đo. Số trên cho thấy nó không mang thông tin mới đáng kể so với `verify_v1` (Δ AUC +0,005 / +0,004).
- *Chữ ký kênh Zhao / RT60 Capoferri (đề xuất 2510, xếp cuối, chưa chạy):* thăm dò này là bản đo thực cho chúng trên dữ liệu nhóm. Vang theo vùng ≈ 0,5; LTAS / sàn nhiễu 0,60–0,67.
- *Giải mã cặp (đã bác):* bác vì nhiều mối ghép chỉ có một biên mạnh. Phép thử vùng cần cặp biên giống hệt, nên chịu cùng điểm yếu đề cử.

## 7. Cách thử trong khung P4 (nếu vẫn muốn đóng hẳn bằng số chính thức)
1. **Đặc trưng cặp cho verifier.** Với mỗi đỉnh ghép đề cử, chọn đỉnh đối tác (trong ≤ 8 đỉnh, cách 0,1–5 s) cho điểm A|B|A cao nhất, rồi thêm ≈ 8 cột: LTAS `aba`, F0, XLS-R `min`, sàn nhiễu `aba`, log độ dài, cờ «không có đối tác». Học lại HGB kiểu `fcombo` (44 + 8) trên natvi / naten, OOF 5 fold theo người.
2. Chấm `ghep_thu` ngansach3, vi 3 dòng (`bao_3_dong.py`), thêm `p4_dieukien_kenh` và `p4_khacnguoi_mophong`. Không chấm hay chọn trên `p4_suatay_claude`.
3. **Qua** khi 7a vi dòng (b) tăng ≥ +0,01 với CI bootstrap dương, vu oan 03 không tăng và Req 4 không tăng. Nếu không qua thì đóng. **Chỉ bật cột `doan_ghep`** (vùng = max điểm A|B|A trên các cặp bao khung; đề xuất P0 bật `fspl`) khi bước 1 qua.
4. RTF: chỉ tính quanh các đỉnh. Thăm dò đo thô **≈ 0,019** cả I/O NAS (288 s cho 15 263 s âm thanh); làm riêng trong cửa ≤ 9 s quanh đỉnh thì ước ≈ 0,005–0,01. Tổng với `verify_v1` (0,0025) vẫn ≤ 0,06.

## 8. Chi phí
0,5–1 ngày CPU, 0 GPU. Đặc trưng là STFT + pyworld dio; khung XLS-R đã có.

## 9. Rủi ro
- **Kết quả thăm dò là cận trên** (biên cho đúng). Với biên từ đề cử, số cặp mỗi tệp làm vu oan tăng nhiều lần, nên kỳ vọng 7a gần như không đổi. Vết cũ cho thấy thêm đặc trưng vào verifier dễ làm vu oan tăng (35 đặc trưng, ngôn điệu, `fz`).
- Tín hiệu ở đoạn ngắn có thể là dư vết fade của bộ sinh, chứ không phải lệch ngữ cảnh. Nếu vậy nó không chuyển sang sửa nối khớp hay sửa thật.
- Tín hiệu F0 tiếng Việt có thể chỉ là thanh điệu của từ dán (nội dung). Dùng nó để kết luận thì sát ranh giới luật «không dùng nội dung».
- Nguồn VSS (một kênh talk show) đồng nhất bản ghi, nên ca cùng bản ghi càng khó.

## 10. Kết luận: **THẤP**
Phép thử vùng A|B|A có tín hiệu thật nhưng yếu: AUC 0,69 vi / 0,63 en với biên cho đúng. Vang theo vùng ≈ 0,5. Kỹ 0,63, và trong ca `verify_v1` trượt chỉ bắt 1–2 % @FPR 1 %. Cộng vào `verify_v1` cho Δ AUC +0,005 trong nhiễu. Lý do nằm ở dữ liệu: 79 % donor vi là cùng bản ghi, và mức kỹ chủ động khớp âm sắc và âm lượng lân cận, nên chính các trục của hướng này đã bị xoá. Hướng chỉ có lý khi donor **khác phòng / thiết bị**, và ở đó `verify_v1` đã bắt 63 % (vi) / 85 % (en). Không đề xuất làm tiếp. Nếu cần đóng bằng số chính thức thì chạy §7 bước 1–3 (≤ 1 ngày CPU) với tiêu chí dừng ở bước 3.
